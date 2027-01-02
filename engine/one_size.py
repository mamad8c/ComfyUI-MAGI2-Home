"""Model files with fixed bits per layer from Alisson's MAGI-2-ComfyUI and mesmertech/MAGI-2-INT4-ConvRot.

    ConvRot      signed nibbles [E, R, K / 2], one scale per row
    4 bits       codes [E, R, K / 2], a scale per 16 weights, a scale per row, a table of 16 values
    QTIP         codes [E, R, K / 4], 2 bits, a scale per 64 weights, a scale per row, a trellis table [1024, 2]
    QTIP Mix     the same scales and table, with codes [E, R, 3 * K / 16] for the layers in 1.5 bits

Further forms: forms.py.

One file or a folder with parts. Both hold the whole model, with the trunk in 4 bits. The weights are rotated as ours are, so the card makes
INT8 weights of them while it reads, and nothing is written. Every step reads every expert: there is nothing to choose, and no 1-bit first step.
An expert's pieces need not start at whole pages of the SSD. The loader reads the pages around them, and the copies to the card leave the rest behind."""
import ctypes
import json
import math
import os
import threading

import torch

from . import fewer, forms, partial
from .files import SafeFile, Tensors, check_full
from .loader import CARD_SLOTS, UNIT, Loader
from .pieces import FILE, PAGE

LAYERS_WITH = range(2, 38)
MATRICES = (("W_gate_up", 4096, 512), ("W_down", 512, 2048))
PART, TABLE = 4 << 20, 8192                                              # one read, unless the SSD's test found a better size: 5.1 GB/s on an NVMe SSD that gave 3.6 with 1 MB; room for a table
# Bytes per weight -> bits, weights per scale, table name and shape.
FORMS = {(1, 2): (4., 16, "weight_codebook", [16]),
         (1, 4): (2., 64, "weight_codebook_qtip", [1024, 2]),
         (3, 16): (1.5, 64, "weight_codebook_qtip", [1024, 2])}


def _name(layer, w, rest):
    return f"block.layers.{layer}.mlp.moe_mlp.{w}.{rest}"


def parts(path):
    """The files of a model: itself, with those of partial.py that complete it, or those that the folder's index names."""
    path = str(path)
    if not os.path.isdir(path):
        return partial.files(path)
    with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as f:
        names = sorted(set(json.load(f)["weight_map"].values()))
    return [os.path.join(path, os.path.basename(name)) for name in names]


class Files:
    """The tensors of all parts. In `at`, the number of the part stands above the 40 bits of the place in it."""
    def __init__(self, path):
        self.path, self.at, self.parts = str(path), {}, []
        for i, part in enumerate(parts(path)):
            if not os.path.isfile(part):
                raise ValueError(f"{part} is missing. Download the missing part of the model.")
            file = SafeFile(part)
            if not file.complete:
                raise ValueError(f"{part} is incomplete: {os.path.getsize(part) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
            self.parts.append(file)
            self.at.update({key: (dtype, shape, i * FILE + at, size) for key, (dtype, shape, at, size) in file.at.items()})

    def tensor(self, key):
        return self.parts[self.at[key][2] // FILE].tensor(key)

    def load(self, device, check, keys):
        result = {}
        for i, file in enumerate(self.parts):
            here = [key for key in keys if self.at[key][2] // FILE == i]
            if here:
                got = file.load(device, check, keys=here)
                result.update({key: got.tensor(key) for key in here})
        return result


def _convrot(file, name):
    """ConvRot INT4 shares the 256-column rotation of the engine. Check the actual tag, since INT8 also uses weight_scale."""
    key = name + ".comfy_quant"
    if key not in file.at:
        return False
    dtype, shape, _, size = file.at[key]
    if dtype != "U8" or shape != [size] or not 0 < size <= 4096:
        return False
    try:
        info = json.loads(bytes(file.tensor(key).tolist()))
    except (ValueError, UnicodeError):
        return False
    return (isinstance(info, dict) and info.get("format") == "convrot_w4a4"
            and info.get("convrot", True) is True and info.get("convrot_groupsize", 256) == 256)


def _check_convrot(file, name, packed):
    weight, scale = file.at.get(name + ".weight"), file.at.get(name + ".weight_scale")
    if not (isinstance(packed, list) and len(packed) in (2, 3) and all(type(n) is int and n > 0 for n in packed) and packed[-1] % 128 == 0
            and weight and weight[0] == "I8" and weight[1] == packed and weight[3] == math.prod(packed)
            and scale and scale[0] == "F32" and scale[1] == packed[:-1] and scale[3] == 4 * math.prod(packed[:-1])
            and _convrot(file, name)):
        raise ValueError(f"{name} needs INT4 ConvRot weights with one scale per row, and this file has others. Choose another model in 'Load Model'.")


def is_one(path):
    """True for such a file or folder. Reads headers and at most one small tag per part."""
    try:
        name = _name(2, "W_gate_up", "weight").removesuffix(".weight")
        for p in parts(path):
            if os.path.isfile(p):
                f = SafeFile(p)
                if name + ".weight_s_rel" in f.at or _convrot(f, name) or forms.is_form(f):
                    return True
        return False
    except (OSError, ValueError, KeyError):
        return False


def is_since_290(path):
    """True for a form of forms.py, which 2.8.8 could not run."""
    try:
        return any(forms.is_form(SafeFile(p)) for p in parts(path) if os.path.isfile(p))
    except (OSError, ValueError, KeyError):
        return False


def is_older(path):
    """True for a file or folder of MAGI-2-preview."""
    try:
        return any(forms.is_older(SafeFile(p)) for p in parts(path) if os.path.isfile(p))
    except (OSError, ValueError, KeyError):
        return False


# ---- the experts

def read_index(path):
    """Where the pieces of every head lie. The keys that pieces.read_index gives, and besides
        segments   [head] -> (place in the file, place in RAM, bytes before the piece, bytes to read, place on the card, bytes of the piece) of each piece
        forms      [head] -> (bits, weights per scale, name of the table) of its two matrices
        gb, bits   what a step reads, and the bits per weight
    And for the files of partial.py:
        held       the part of the experts that is there
        stock      [head][piece] -> [(place in the file, which experts lie there)] of every file
        rows       [head, 256]: where the scales of each expert lie on the card, see OneSizeLoader._pieces()"""
    file = Files(path)
    here = _held(file)
    for part in file.parts:
        check_full(part.path, {key: place[2:] for key, place in part.at.items() if ".moe_mlp.W_" in key and key.endswith(("W_gate_up", "W_down", ".weight", ".weight_idx", ".qweight"))})
    if forms.is_form(file):
        return _other_index(path, file)
    segments, kinds, codes, weights, stock = [], [], 0, 0, []
    convrot = _name(2, "W_gate_up", "weight_scale") in file.at and _name(2, "W_gate_up", "weight_s_rel") not in file.at
    for layer in LAYERS_WITH:
        places, form, there = [], [], []
        for w, rows, width in MATRICES:
            if convrot:
                stem = _name(layer, w, "weight").removesuffix(".weight")
                _check_convrot(file, stem, [4096, rows, width // 2])
                places.extend(file.at[stem + suffix][2:] for suffix in (".weight", ".weight_scale"))
                form.append((4., width, None))
                codes, weights = codes + places[-2][1], weights + 4096 * rows * width
                continue
            try:
                find = lambda k: _whole(file, _name(layer, w, k), here)
                dtype, shape, at, size = find("weight")
                bits, group, table, table_shape = next(f for (a, b), f in FORMS.items() if list(shape) == [4096, rows, width * a // b])
                if bits < 4 and (dtype != "U8" or size != 4096 * rows * shape[-1]):
                    raise KeyError
                want = {"weight_s_rel": ("F8_E4M3", [4096, rows, width // group]), "weight_s_channel": ("F32", [4096, rows]), table: ("F32", table_shape)}
                if any((find(k)[0], list(find(k)[1])) != v for k, v in want.items()):
                    raise KeyError
            except (KeyError, StopIteration):
                raise ValueError(f"{path} holds experts in a form that this version cannot read (layer {layer}, {w}). Update these nodes, or choose another model in Load Model.") from None
            places += [(at, size), *(find(k)[2:] for k in ("weight_s_rel", "weight_s_channel"))]
            there += [[file.at[_name(layer, w, k) + end][2:] for end, _ in here] for k in ("weight", "weight_s_rel", "weight_s_channel")]
            form.append((bits, group, table))
            codes, weights = codes + size, weights + 4096 * rows * width
        if form[0][0] != form[1][0]:
            raise ValueError(f"Layer {layer} has different bit widths for gate/up and down. These nodes cannot read that: choose another model in 'Load Model'.")
        for h in range(16):
            segments.append(_segments([(0 if here else at + h * (size // 16), size // 16) for at, size in places]))
            kinds.append(form)
            if here:
                stock.append([[(at + h * (size // 16), ids[layer - LAYERS_WITH[0], h]) for (at, size), (_, ids) in zip(piece, here)] for piece in there])
    index = _index(path, file, segments, kinds, codes * 8 / weights, convrot=convrot)
    if here:
        rows = torch.cat([ids for _, ids in here], -1).reshape(-1, sum(ids.shape[-1] for _, ids in here))
        index.update(held=rows.shape[-1] / 256, stock=stock, rows=torch.zeros(len(rows), 256, dtype=torch.int64).scatter_(1, rows, torch.arange(rows.shape[-1]).expand_as(rows)))
        index["ram_sizes"] = [ram + span for *_, (_, ram, _, span, *_) in (_stocked(index, k, None) for k in range(len(segments)))]
        index["slots"] = [-(-max(pair) // UNIT) * UNIT for pair in zip(index["ram_sizes"], index["card_sizes"])]
        index["slot"] = max(index["slots"])
        index["pieces"] = [index["slot"]]
    return index


def _held(file):
    """[(ending of the names, which experts [36, 16, n])] of the files of partial.py, or []."""
    ends = [end for end in ("", f"{partial.MORE}2", f"{partial.MORE}3") if partial.HELD + end in file.at]
    return [(end, file.tensor(partial.HELD + end).long()) for end in ends]


def _whole(file, key, here):
    """What the header says about a tensor, for a file of partial.py as if all experts were there."""
    dtype, shape, at, size = file.at[key]
    return (dtype, [4096, *shape[1:]], 0, size // shape[0] * 4096) if here and shape[0] == 16 * here[0][1].shape[-1] else (dtype, shape, at, size)


SMALL = 64 << 10                                                         # bytes per expert: such pieces come whole and in the file's order, and the card puts them into the right one


def _stocked(index, k, mask, large=None):
    """The pieces of head k in the files of partial.py that hold experts of `mask`, as in OneSizeLoader._pieces(). A seventh number: where its experts go, [(first byte, place on the card, bytes)].
    large: only the codes (True) or only the scales (False)."""
    ram, pieces = 0, []
    for (*_, card, size), stock in zip(index["segments"][k], index["stock"][k]):
        each, before_it = size // 256, 0
        if large is not None and large != (each > SMALL):
            continue
        for at, ids in stock:
            used = torch.ones(len(ids), dtype=torch.bool) if mask is None else mask[ids]
            if each <= SMALL:
                parts = [(0, len(ids))] if used.any() else []
            else:
                parts = fewer.runs(used, each)
            for a, b in parts:
                begin, n = at + a * each, (b - a) * each
                skip = begin % PAGE
                span = -(-(skip + n) // PAGE) * PAGE
                where = [(0, card + (before_it + a) * each, n)]
                if each > SMALL:
                    where = []
                    for i, e in enumerate(ids[a:b].tolist()):
                        if where and where[-1][1] + where[-1][2] == card + e * each:
                            where[-1] = *where[-1][:2], where[-1][2] + each
                        else:
                            where.append((i * each, card + e * each, each))
                pieces.append((begin - skip, ram, skip, span, card, n, where))
                ram += span
            before_it += len(ids)
    return pieces


def _segments(places):
    """The pieces of a head, (place in the file, bytes) each, as whole pages in RAM and one after the other on the card."""
    ram, card, pieces = 0, 0, []
    for start, size in places:
        skip = start % PAGE                                                 # FILE is a multiple of a page
        span = -(-(skip + size) // PAGE) * PAGE
        pieces.append((start - skip, ram, skip, span, card, size))
        ram, card = ram + span, -(-(card + size) // 256) * 256
    return pieces


def _layout(index, k, mask, large=None):
    """The pieces of head k with the experts of `mask`, one after the other in RAM. On the card everything keeps its place."""
    if "stock" in index:
        return _stocked(index, k, mask, large)
    ram, pieces = 0, []
    for at, _, skip, _, card, size in index["segments"][k]:
        each = size // 256
        if large is not None and large != (each > SMALL):
            continue
        for a, b in fewer.runs(mask, each) if mask is not None and each >= PAGE and size % 256 == 0 else [(0, 256)]:
            n = size if (a, b) == (0, 256) else (b - a) * each
            begin = at + skip + a * each
            before = begin % PAGE
            span = -(-(before + n) // PAGE) * PAGE
            pieces.append((begin - before, ram, before, span, card + a * each, n))
            ram += span
    return pieces


def _index(path, file, segments, kinds, bits, **more):
    ram = [p[-1][1] + p[-1][3] for p in segments]
    card = [-(-(p[-1][4] + p[-1][5]) // 256) * 256 for p in segments]
    slots = [-(-max(pair) // UNIT) * UNIT for pair in zip(ram, card)]
    slot = max(slots)
    bits, files = round(bits, 3), [f.path for f in file.parts]
    return {**dict(name=str(path), files=files, pieces=[slot], slot=slot, slots=slots, ram_sizes=ram, card_sizes=card, side_bytes=2 * TABLE, side=None, folder=None, error={}, levels={f"{bits:g}": [0]}, bits=bits, segments=segments, forms=kinds,
                   file=file, convrot=False, gb=sum(p[5] for s in segments for p in s) / 1e9, id=str([(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in files])), **more}


def _other_index(path, file):
    """The index of a file in one of the forms of forms.py. Besides:
        others    [head] -> the Form of its two matrices
        tables    [head] -> for each matrix [(begin, end, type, shape)] of its tables in the side block
        source    the format's name"""
    segments, kinds, others, tables, total, side_bytes = [], [], [], [], 0, PAGE
    each = sum(rows * width for _, rows, width in MATRICES)
    for number in LAYERS_WITH:
        pair, heads = forms.layer(file, number, _name)
        at, places = 0, []
        for form in pair:
            places.append([])
            for key in form.keys:
                dtype, shape, _, n = file.at[key]
                places[-1].append((at, at + n, dtype, shape))
                at = -(-(at + n) // 256) * 256
        bits = sum(form.codes for form in pair) * 8 / each
        side_bytes, total = max(side_bytes, -(-at // PAGE) * PAGE), total + 16 * bits
        for head in heads:
            segments.append(_segments(head))
            kinds.append([(round(bits, 2), width, None) for _, _, width in MATRICES])
            others.append(pair)
            tables.append(places)
    return _index(path, file, segments, kinds, total / len(segments), side_bytes=side_bytes, others=others, tables=tables, source=forms.NAMES.get(others[0][0].kind, others[0][0].kind))


def _waterfill_ram(left, spans, arena_bytes):
    """Assign PAGE-aligned RAM slices in [0, arena_bytes] that equalize remaining SSD bytes (span - kept) across heads."""
    avail = arena_bytes // PAGE
    if not left or avail <= 0:
        return {}
    pages = [spans[k] // PAGE for k in left]
    total = sum(pages)
    if avail >= total:
        kept_pages = pages
    else:
        active, rem_ssd, kept_pages = list(range(len(left))), total - avail, [0] * len(left)
        while active:
            n, keep, drop = len(active), [], 0
            for i in active:
                if pages[i] * n <= rem_ssd:
                    drop += pages[i]
                else:
                    keep.append(i)
            if len(keep) == n:
                break
            rem_ssd -= drop
            active = keep
        if active:
            n = len(active)
            q, r = divmod(rem_ssd, n)
            for pos, i in enumerate(active):
                kept_pages[i] = pages[i] - (q + ((pos + 1) * r // n > pos * r // n))
    regions, start = {}, 0
    for k, p in zip(left, kept_pages):
        if p > 0:
            size = p * PAGE
            regions[k] = (start, size)
            start += size
    return regions


class Region:
    """What stays of one head: the first bytes of it in RAM, or all of it on the card."""
    def __init__(self, start, size, on_card):
        self.start, self.size, self.on_card, self.there, self.idle = start, size, on_card, False, threading.Event()
        self.pieces = self.mask = None                                      # what lies there: OneSizeLoader._pieces(), and which experts these are. None: all
        self.shelf = None                                                   # {expert: number of its place} instead, see OneSizeLoader._shelf()
        self.idle.set()

    def clear(self):
        self.there = False


class OneSizeLoader(Loader):
    """Nothing changes from step to step: some heads stay on the card, of all others the same part stays in RAM, and the rest is read again.
    With fewer experts, see fewer.py, the RAM holds only those that are used."""
    rows = None                                                             # index["rows"] on the card
    places = {}                                                             # [head] -> see _places()
    chosen = {}                                                             # [head] -> (which experts, their pieces), see _pieces()

    def _fill_side(self):
        self.side.zero_()
        for k in range(0, self.N, 16):                                      # a broken download can be zeros in the middle
            for m in (0, len(self.index["segments"][k]) // 2):
                at, _, skip, _, _, size = self.index["segments"][k][m]
                if "stock" in self.index:
                    (at, ids), skip = self.index["stock"][k][m][0], 0
                    size = size // 256 * len(ids)
                with open(self.index["files"][at // FILE], "rb") as f:
                    f.seek(at % FILE + skip + size // 2)
                    if not any(f.read(PAGE)):
                        raise ValueError(f"{self.index['files'][at // FILE]}: the experts of layer {k // 16 + 2} are missing. Download the file again.")
        if "others" in self.index:
            for k in range(0, self.N, 16):
                for form, places in zip(self.index["others"][k], self.index["tables"][k]):
                    for key, (a, b, *_) in zip(form.keys, places):
                        self.side[k:k + 16, a:b] = self.index["file"].tensor(key).contiguous().view(-1).view(torch.uint8)
            return self._file_tails()
        for k in range(self.N):
            for m, (w, *_) in enumerate(MATRICES):
                if k % 16 == 0 and self.index["forms"][k][m][2] is not None:
                    table = self.index["file"].tensor(_name(k // 16 + 2, w, self.index["forms"][k][m][2])).contiguous().view(-1).view(torch.uint8)
                    self.side[k:k + 16, m * TABLE:m * TABLE + len(table)] = table
        self._file_tails()

    def _file_tails(self):
        self.ends = [os.path.getsize(p) // PAGE * PAGE for p in self.index["files"]]
        tails = sorted((k, i) for k in range(self.N) for i, (at, _, _, span, _, _) in enumerate(self.index["segments"][k]) if at % FILE + span > self.ends[at // FILE])
        self.tails = {}                                                     # the last bytes of a file, less than a page: direct reads cannot bring them
        if tails:
            room = self._memory(len(tails) * PAGE)
            for n, (k, i) in enumerate(tails):
                at, _, skip, _, card, size = self.index["segments"][k][i]
                place, end = at % FILE + skip, self.ends[at // FILE]
                first = max(place, end)
                with open(self.index["files"][at // FILE], "rb") as f:
                    f.seek(first)
                    data = f.read(place + size - first)
                    if len(data) != place + size - first:
                        raise OSError("The experts file ends too early. Press Download in 'Load Model': it completes the file.")
                room[n * PAGE:n * PAGE + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                self.tails.setdefault(k, []).append((room, n * PAGE, len(data), card + first - place))

    def _useful(self):
        return sum(region.size for region in self.regions.values() if (region.there or region.shelf) and not region.on_card)

    def _ram_size(self, k):
        if "ram_sizes" in self.index:
            return self.index["ram_sizes"][k]
        segs = self.index["segments"][k]
        return segs[-1][1] + segs[-1][3] if segs else self.slot_bytes

    def _card_size(self, k):
        if "card_sizes" in self.index:
            return self.index["card_sizes"][k]
        segs = self.index["segments"][k]
        return -(-(segs[-1][4] + segs[-1][5]) // 256) * 256 if segs else self.slot_bytes

    def _length(self, k):
        """Bytes that this clip reads of head k."""
        if getattr(getattr(self, "plan", None), "active", None) is None:
            return self._ram_size(k)
        *_, (_, ram, _, span, *_) = self._pieces(k)
        return ram + span

    def _share_for(self):
        part = getattr(getattr(self, "plan", None), "part", 1.)             # another number of experts divides the RAM anew
        key = self.card_start, self.card_bytes, *([part] if part < 1 else [])
        if self.shared_for == key or self.shared_for is not None and self.shared_for[2:] == key[2:] and self._same_rooms():
            self.shared_for = key
            return
        for region in self.regions.values():
            region.idle.wait()
        self.regions = {}
        card_sizes = [self._card_size(k) for k in range(self.N)]
        start, seen, left = self.card_start, 0, []
        total_card = sum(card_sizes)
        budget = min(self.card_bytes, total_card)
        if budget > 0 and total_card > 0:
            for k, size in enumerate(card_sizes):
                seen += size
                if start + size - self.card_start <= budget * seen // total_card:
                    self.regions[k] = Region(start, size, True)
                    start += size
                else:
                    left.append(k)
        else:
            left = list(range(self.N))
        if self.arena is not None and left:
            ram_sizes = {k: self._length(k) for k in left}
            for k, (pos, size) in _waterfill_ram(left, ram_sizes, len(self.arena)).items():
                self.regions[k] = Region(pos, size, False)
        self.shared_for = key

    def _whole_in_ram(self, k):
        region = self.regions.get(k)
        return region is not None and not region.on_card and region.size >= self._ram_size(k)

    def _pieces(self, k):
        """The pieces of head k that this clip reads: index["segments"], or with fewer experts (fewer.py) only theirs, one after the other in RAM. On the card everything keeps its place."""
        active = getattr(getattr(self, "plan", None), "active", None)
        whole = active is None or getattr(self.plan, "own", None) and self._whole_in_ram(k)     # there nothing is read anyway, and the next clip's first step needs all
        if whole and "stock" not in self.index:
            return self.index["segments"][k]
        mask = None if whole else active[k // 16, k % 16]
        mark, (known, pieces) = None if whole else mask.numpy().tobytes(), self.chosen.get(k, (0, None))
        if known != mark:
            self.chosen = self.chosen or {}                                 # one of its own
            pieces = _layout(self.index, k, mask)
            self.chosen[k] = mark, pieces
        return pieces

    def _places(self, k):
        """(bytes of a place on the shelf, [(where each expert's codes begin in the file, bytes per expert, place on the card, place within its place on the shelf)] of the large pieces)"""
        if k not in self.places:
            self.places = self.places or {}
            size, rows = 0, []
            for i, (at, _, skip, _, card, n) in enumerate(self.index["segments"][k]):
                each = n // 256
                if each <= SMALL:
                    continue
                if "stock" in self.index:
                    begin = {e: a + j * each for a, ids in self.index["stock"][k][i] for j, e in enumerate(ids.tolist())}
                else:
                    begin = {e: at + skip + e * each for e in range(256)}
                rows.append((begin, each, card, size))
                size += -(-each // PAGE) * PAGE + PAGE
            self.places[k] = size, rows
        return self.places[k]

    def _shelf(self, k, region, mask):
        """For a clip that chooses its experts anew in every step: the RAM has a place for each of so many experts. Those that are still needed stay, the best new ones take the places of the others.
        Returns (which experts lie there, what to read into it, what to copy from it)."""
        region.idle.wait()
        size, rows = self._places(k)
        shelf = region.shelf or {}
        region.there, region.pieces = False, None
        needed, worth = mask.tolist(), self.plan.worth.get(k // 16)
        worth = (fewer.usual()[k // 16, k % 16] if worth is None else worth[k % 16]).tolist()
        kept = {e: n for e, n in shelf.items() if needed[e]}
        free = sorted(set(range(region.size // size)) - set(kept.values()))
        new = sorted((e for e in range(256) if needed[e] and e not in kept and e in rows[0][0]), key=lambda e: -worth[e])[:len(free)]
        spare = [(e, n) for e, n in shelf.items() if not needed[e]]          # whoever isn't needed now stays as long as nobody takes the place
        used, base, reads, copies = dict(kept), self.arena.data_ptr() + region.start, [], []
        taken = {n for _, n in spare}
        for e, n in zip(new, sorted(free, key=lambda n: n in taken)):
            used[e] = n
            for begin, each, _, inside in rows:
                at = begin[e] - begin[e] % PAGE
                end = min(at + -(-(begin[e] % PAGE + each) // PAGE) * PAGE, at // FILE * FILE + self.ends[at // FILE])
                reads.append((at, end - at, base + n * size + inside))
        for e in sorted(used):
            for begin, each, card, inside in rows:
                skip = begin[e] % PAGE
                length = min(each, self.ends[begin[e] // FILE] - begin[e] % FILE)
                if length > 0:
                    copies.append((self.arena, region.start + used[e] * size + inside + skip, length, card + e * each))
        there = set(used.values())
        region.shelf = {**{e: n for e, n in spare if n not in there}, **used}
        lies = torch.zeros(256, dtype=torch.bool)
        lies[list(used)] = True
        return lies, [r for r in reads if r[1] > 0], copies

    def _fill(self, k, region, kept):
        """What to read so that the first `kept` bytes of head k lie in its room in RAM. Another choice of experts than the one that lies there: what both need only moves."""
        region.idle.wait()
        pieces, base, have = self._pieces(k), self.arena.data_ptr() + region.start, 0
        if region.there:
            have = kept if region.pieces is pieces else self._move(region.pieces, pieces, base, region.size, kept)
        region.pieces, region.there, region.shelf = pieces, True, None
        return self._reads(k, have, kept, base + have)

    @staticmethod
    def _move(old, new, base, size, kept):
        """Closes the gaps that experts leave which are not needed any more. Returns how many bytes of the new order are then there: up to the first that isn't."""
        rows, i = [(at, ram, span) for at, ram, _, span, *_ in old], 0
        for at, ram, _, span, *_ in new:
            if ram >= kept:
                break
            has = lambda j: j < len(rows) and rows[j][0] <= at < rows[j][0] + rows[j][2]
            while i < len(rows) and (not has(i) or has(i + 1) and rows[i + 1][1] < size):      # a page with the end of one piece and the beginning of the next lies there twice: what follows it stands behind the second one
                i += 1
            if i == len(rows):
                return ram
            begin = rows[i][1] + at - rows[i][0]
            there = max(0, min(span, rows[i][0] + rows[i][2] - at, size - begin))
            if begin < ram:                                                 # it would write over what is still to move
                return ram
            if begin > ram and there:
                ctypes.memmove(base + ram, base + begin, there)
            if there < span:
                return min(kept, ram + there)
        return kept

    def _reads(self, k, a, b, address, pieces=None):
        """Brings the bytes from a to b of head k to `address`. pieces: None: those of _pieces()."""
        result, part = [], getattr(self, "way", (0, PART))[1]
        for at, ram, _, span, *_ in pieces or self._pieces(k):
            low, high = max(a, ram), min(b, ram + span, ram + self.ends[at // FILE] - at % FILE)
            result += [(at + p - ram, min(part, high - p), address + p - a) for p in range(low, high, part)]
        return result

    def _copies(self, k, a, b, source, start, to=0, pieces=None):
        """Takes the pieces in the bytes from a to b, which lie at `start` in `source`, to their places on the card."""
        result = []
        for at, ram, skip, _, card, size, *where in pieces or self._pieces(k):
            for inside, card, size in where[0] if where else [(0, card, size)]:
                first = ram + skip + inside
                low, high = max(a, first), min(b, first + size, ram + self.ends[at // FILE] - at % FILE)
                if low < high:
                    src_off, length, dst_off = start + low - a, high - low, to + card + low - first
                    if result and result[-1][0] is source and result[-1][1] + result[-1][2] == src_off and result[-1][3] + result[-1][2] == dst_off:
                        prev_s, prev_a, prev_n, prev_to = result[-1]
                        result[-1] = (prev_s, prev_a, prev_n + length, prev_to)
                    else:
                        result.append((source, src_off, length, dst_off))
        return result

    def warm(self, plan, card_gb, go_on, extra_slots=0):
        if self.running or self.arena is None:
            return 0
        self.plan, total = plan, 0
        self.stream_slots, self.card_bytes, self.card_start = self._card_layout(card_gb, extra_slots)
        try:
            self._share_for()
            for k, region in sorted(self.regions.items()):
                if not go_on():
                    break
                if not region.on_card and (self._shelved(k) or not (region.there and region.pieces is self._pieces(k))):
                    total += self.reads.submit(self._shelf(k, region, self.plan.active[k // 16, k % 16])[1] if self._shelved(k) else self._fill(k, region, min(region.size, self._length(k))))
                    if len(self.reads.flying) > 4:
                        self.reads.wait()
            while self.reads.flying:
                self.reads.wait()
        except BaseException:
            self.reads.drain()
            self.regions, self.shared_for = {}, None                        # a read may have failed halfway
            raise
        finally:
            self.plan = None
        return total

    def _request(self, r, k):
        if k == 0:
            self.plan.begin(r)
            self._share_for()
        if k % 16 == 0:
            self.plan.layer(k // 16)
        region, active = self.regions.get(k), getattr(self.plan, "active", None)
        mask = None if active is None else active[k // 16, k % 16].clone()
        if self._shelved(k):
            return self._from_shelf(k, region, mask)
        size = self._length(k)
        on_card, reads, copies = region is not None and region.on_card, [], []
        if on_card and region.there and region.mask is not None and (mask is None or bool((mask & ~region.mask).any())):
            region.there = False                                                      # this clip needs experts that are not there
        kept = size if (on_card and region.there) else (min(region.size, size) if (region and not on_card) else 0)      # of the first bytes, nothing passes through the ring
        need = max(0, size - kept)
        at, back = self.ring.take(need) if need else (0, 0)
        if self.stopping:
            return None
        if region and not on_card:
            reads += self._fill(k, region, kept)
            copies += self._copies(k, 0, kept, self.arena, region.start)
            region.idle.clear()
        to = region.start if on_card else 0
        if kept < size:
            reads += self._reads(k, kept, size, self.ring.data.data_ptr() + at)
            copies += self._copies(k, kept, size, self.ring.data, at, to)
        if not (on_card and region.there):
            copies += [(room, a, n, to + p) for room, a, n, p in self.tails.get(k, ())]
        if on_card and not region.there:
            region.there, region.mask = True, mask
        self._ended(k)
        return None, None, reads, copies, region, back

    def _shelved(self, k):
        """True if the RAM holds single experts of this head, see _shelf()."""
        region = self.regions.get(k)
        return bool(getattr(self.plan, "own", None)) and region is not None and not region.on_card and not self._whole_in_ram(k) and region.size >= self._places(k)[0] > 0

    def _from_shelf(self, k, region, mask):
        lies, reads, copies = self._shelf(k, region, mask)
        others, small = _layout(self.index, k, mask & ~lies, True), _layout(self.index, k, mask, False)
        size = others[-1][1] + others[-1][3] if others else 0
        pieces = others + [(at, ram + size, *more) for at, ram, *more in small]
        size = pieces[-1][1] + pieces[-1][3] if pieces else 0
        at, back = self.ring.take(size) if size else (0, 0)
        if self.stopping:
            region.shelf = None                                               # what _shelf() planned for it will not be read any more
            return None
        if pieces:
            reads += self._reads(k, 0, size, self.ring.data.data_ptr() + at, pieces)
            copies += self._copies(k, 0, size, self.ring.data, at, 0, pieces)
        copies += [(room, a, n, p) for room, a, n, p in self.tails.get(k, ())]
        region.idle.clear()
        self._ended(k)
        return None, None, reads, copies, region, back

    def _ended(self, k):
        if k == self.N - 1:
            self.plan.end()
            if hasattr(self.plan, "rows_of"):                                 # several generations: one choice for all of them
                self.plan.means[-1] = self.index["bits"]

    def get(self, key, check=lambda: None):
        bank = super().get(key, check)
        k = (key[0] - 2) * 16 + key[1]
        region = self.regions.get(k)
        start = region.start if region and region.on_card else self.held
        data, side, segments, kinds = bank["data"], bank["side"], self.index["segments"][k], self.index["forms"][k]
        if "rows" in self.index and self.rows is None:
            self.rows = self.index["rows"].to(data.device)
        rows = None if self.rows is None else self.rows[k]
        bank["decode"] = lambda: decode(data, start, segments, kinds, side, rows)          # must not name `bank`: it would keep itself, and the card's memory, alive
        if "others" in self.index:
            pair, tables = self.index["others"][k], self.index["tables"][k]
            bank["decode"] = lambda: forms.decode(data, start, segments, pair, side, tables)
        return bank


def decode_convrot(gate, gate_scale, down, down_scale):
    """Reuse the card's INT4 unpacker and its row layout. Each nibble is signed, with no group scaling."""
    from .experts import decode as unpack
    table = torch.arange(-8, 8, device=gate.device, dtype=torch.float32).roll(8)
    one = torch.ones(1, device=gate.device).to(torch.float8_e4m3fn)

    def parts(codes, scale):
        return codes, one.expand(*codes.shape[:-1], codes.shape[-1] // 8), scale, table
    return unpack(parts(gate, gate_scale), parts(down, down_scale))


def decode(card, start, segments, kinds, tables, order=None):
    """The weights of one head in INT8, as experts.decode_planes gives them. order: where the scales of each expert lie, None: in the order of the experts."""
    given = []
    if kinds[0][2] is None:
        for m, (_, rows, _) in enumerate(MATRICES):
            codes, row = (card[start + p[4]:start + p[4] + p[5]] for p in segments[2 * m:2 * m + 2])
            given.extend((codes.view(256, rows, -1), row.view(torch.float32).view(256, rows)))
        return decode_convrot(*given)
    for m, ((_, rows, _), (bits, _, _)) in enumerate(zip(MATRICES, kinds)):
        codes, scales, row = (card[start + p[4]:start + p[4] + p[5]] for p in segments[3 * m:3 * m + 3])
        table = tables[m * TABLE:(m + 1) * TABLE].view(torch.float32)
        scales, row = scales.view(torch.float8_e4m3fn).view(256, rows, -1), row.view(torch.float32).view(256, rows)
        if order is not None:
            scales, row = scales.view(torch.uint8)[order].view(torch.float8_e4m3fn), row[order]
        given.append([codes.view(256, rows, -1), scales, row, table[:16] if bits == 4 else table.view(1024, 2)])
    gate, down = (f[0] for f in kinds)
    if gate != down:
        raise ValueError("The two matrices of an expert have different numbers of bits. This version cannot read that: choose another model in Load Model.")
    if gate == 4:
        from .experts import decode as unpack
        return unpack(*given)
    from .qtip import decode_qtip
    return decode_qtip(*given, rate=gate)


# ---- the trunk

def int8(codes, scales, table):
    """4-bit codes [R, K / 2] -> the INT8 weights [R, K], which the row scales belong to."""
    out = torch.empty((len(codes), 2 * codes.shape[1]), dtype=torch.int8, device=codes.device)
    for i in range(0, len(codes), 4096):
        c, s = codes[i:i + 4096].view(torch.uint8).int(), scales[i:i + 4096].float()
        w = table.float()[torch.stack((c & 15, c >> 4), -1).flatten(1)]
        out[i:i + 4096] = (w.unflatten(1, (s.shape[1], -1)) * s[:, :, None]).flatten(1).round_().clamp_(-127, 127)
    return out


def signed_int4(packed):
    """Two signed values per byte, even column first. The row scales apply unchanged."""
    packed = packed.view(torch.int8)
    out = torch.empty((len(packed), 2 * packed.shape[1]), dtype=torch.int8, device=packed.device)
    for i in range(0, len(packed), 4096):
        rows = packed[i:i + 4096]
        out[i:i + 4096, 0::2] = (rows << 4) >> 4
        out[i:i + 4096, 1::2] = rows >> 4
    return out


class OneSizeTrunk:
    """The trunk of such a file under the names and in the form of ours: INT8 matrices with a scale per row. others: those that forms.py turns into it."""
    PARTS = ("weight", "weight_s_rel", "weight_codebook")

    def __init__(self, path):
        from .settings import ZEROS
        self.path, self.file, self.complete, self.at, self.quantised = str(path), Files(path), True, {}, set()
        self.convrot, self.others = set(), {}
        ours = partial.HELD, partial.END
        given = {key: place for key, place in self.file.at.items() if ".moe_mlp.W_" not in key and not key.endswith("comfy_quant") and key.partition(partial.MORE)[0] not in ours}
        for key, (dtype, shape, at, size) in given.items():
            name, _, rest = key.rpartition(".")
            other = forms.trunk_form(self.file, name)
            if other:
                if rest == "weight":
                    self.others[name] = other
                    self.at[key] = "I8", other.shape, at, math.prod(other.shape)
                    self.at[key + "_scale"] = "F32", other.shape[:1], at, 4 * other.shape[0]
            elif rest == "weight" and f"{name}.weight_scale" in given and f"{name}.weight_s_rel" not in given:
                _check_convrot(self.file, name, shape)
                if len(shape) != 2:
                    raise ValueError(f"{name} needs a matrix.")
                self.convrot.add(name)
                self.at[key] = "I8", [shape[0], 2 * shape[1]], at, 2 * size
            elif f"{name}.weight_s_rel" not in given:
                self.at[key] = dtype, shape, at, size
            elif rest == "weight":
                if f"{name}.weight_codebook" not in given or given[f"{name}.weight_s_rel"][1][1] * 8 != shape[1]:
                    raise ValueError(f"{path} holds {name} in a form that this version cannot read. Update these nodes, or choose another model in Load Model.")
                self.quantised.add(name)
                self.at[key] = "I8", [shape[0], 2 * shape[1]], at, 2 * size
                self.at[key + "_scale"] = "F32", [shape[0]], at, 4 * shape[0]

        for part in self.file.parts:
            places = {key: place[2:] for key, place in part.at.items() if key in given}
            # Only signed ConvRot stores the unused text rows as zero bytes.
            # QTIP and W4A8 also use I8, but their codebook stores zeros as 0x33.
            if ZEROS in places and (ZEROS.removesuffix(".weight") in self.convrot or ZEROS.removesuffix(".weight") in self.others):
                at, size = places[ZEROS]
                places[ZEROS] = at, size * 5 // 6
            check_full(part.path, places)

    def _sources(self, key):
        name, _, rest = key.rpartition(".")
        if name in self.others:
            return self.others[name].keys
        if name not in self.quantised:
            return [key]
        return [f"{name}.{p}" for p in self.PARTS] if rest == "weight" else [f"{name}.weight_s_channel"]

    def _make(self, key, got):
        name, _, rest = key.rpartition(".")
        if name in self.others:
            return forms.trunk_matrix(self.others[name], [got[k] for k in self.others[name].keys])[rest == "weight_scale"]
        if key.endswith(".weight") and key[:-7] in self.convrot:
            return signed_int4(got[key])
        found = [got[s] for s in self._sources(key)]
        return int8(*found) if len(found) > 1 else found[0]

    def tensor(self, key):
        return self._make(key, {s: self.file.tensor(s) for s in self._sources(key)})

    def load(self, device, check=lambda: None, keys=None, place=None, most=2 << 30):
        """As SafeFile.load: on the card, or where place(key) says. The INT8 weights are always made on the card."""
        order, tensors, size, group = sorted(self.at if keys is None else keys, key=lambda key: self.at[key][2]), {}, 0, []
        worker = "cuda" if place is not None and torch.cuda.is_available() else device
        for i, key in enumerate(order):
            group.append(key)
            size += sum(self.file.at[s][3] for s in self._sources(key))
            if size < most and i + 1 < len(order):
                continue
            got = self.file.load(worker, check, dict.fromkeys(s for g in group for s in self._sources(g)))
            for g in group:
                made = self._make(g, got)
                if place is None:
                    tensors[g] = made
                else:
                    place(g).copy_(made.contiguous().view(-1).view(torch.uint8))
                    tensors[g] = place(g)
            del got, made
            size, group = 0, []
        return Tensors(tensors)
