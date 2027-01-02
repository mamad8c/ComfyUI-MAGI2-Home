"""LatentFlow weights from Alisson's MAGI-2-ComfyUI (folder lf_progressive): the experts in planes, the rest of the model in a file of its own.

    lf_experts_ternary_sharded        five weights of -1, 0 or 1 in a byte, 1.6 bits per weight
    lf_experts_1bit_sharded           a sign per weight
    lf_experts_2bit_sharded           four levels
    lf_experts_2bit_to_4bit_sharded   four more levels on top of the 2 bits: together 4
    magi2_lf_non_moe_w6a8 or _bf16    everything but the experts

Every plane has a file per layer, with codes [4096, R, bytes], an FP8 scale per 64 weights and a scale per row, rotated as ours are. One plane is the
base: all of it is read in every step, what fits stays in RAM and on the card. Of the finer planes, only the experts that did the most in the step
before are read. The first step of a clip knows none yet and takes the base alone.
Codes of 1 and 2 bits go through the QTIP decoder: with a table that looks at the newest code only, it gives four plain levels. The rest is PyTorch."""
import json
import math
import os

import torch

from . import entropack, one_size as fixed
from .files import SafeFile, check_full
from .loader import UNIT
from .loader import Loader as Base
from .pieces import FILE, PAGE

FOLDERS = {"ternary": "lf_experts_ternary_sharded", "1bit": "lf_experts_1bit_sharded", "2bit": "lf_experts_2bit_sharded", "res2bit": "lf_experts_2bit_to_4bit_sharded"}
RATE = {"ternary": 1.6, "1bit": 1., "2bit": 2.}
FOUR = -1.5104176, -.45278, .45278, 1.5104176                             # Alisson's numbers, from progressive_experts.py
LEVELS = {"ternary": (-1.224, 0., 1.224, 0.), "1bit": (-.7978845608028654, .7978845608028654, 0., 0.), "2bit": FOUR}
SOURCE, INDEX = "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI", "model.safetensors.index.json"
TRUNKS = "magi2_lf_non_moe_bf16.safetensors", "magi2_lf_non_moe_w6a8.safetensors"      # the better one first


def _planes(path):
    """Plane -> its folder. path: the folder around the planes, that of one plane, or the file with the rest of the model beside them."""
    path = os.path.normpath(str(path))
    if os.path.isfile(path) or os.path.basename(path) in FOLDERS.values():
        path = os.path.dirname(path)
    return {plane: os.path.join(path, name) for plane, name in FOLDERS.items() if os.path.isfile(os.path.join(path, name, INDEX))}


def is_latentflow(path):
    """True for a folder with a plane that can stand alone, for the folder of such a plane, and for the file with the rest of the model if planes lie beside it."""
    if os.path.isfile(path):
        return any(plane in RATE for plane in _planes(path)) and _format(path).startswith("lf_non_moe")
    if not os.path.isdir(path):
        return False
    name = os.path.basename(os.path.normpath(str(path)))
    if name in FOLDERS.values():
        return name != FOLDERS["res2bit"] and os.path.isfile(os.path.join(path, INDEX))
    return any(plane in RATE for plane in _planes(path))


def choose(there, bits=None, folder=None):
    """(base plane, experts per head with 2 bits instead, experts per head with 4). there: the planes. bits: the mean, None for the most common choice."""
    if bits is None:
        named = next((plane for plane, name in FOLDERS.items() if name == folder and plane in there), None)
        bits = RATE[named] if named else 2.25 if "2bit" in there and "res2bit" in there else 2. if "2bit" in there else 1.6
    low = next((p for p in ("ternary", "1bit") if p in there), None)
    if "2bit" in there and (bits >= 1.99 or low is None):
        return "2bit", 0, min(256, max(0, round(128 * (bits - 2)))) if "res2bit" in there else 0
    more = 256 * max(0., bits - RATE[low]) if "2bit" in there else 0.
    four = round(.25 * more / (4 - RATE[low])) if "res2bit" in there else 0                                 # a quarter of the extra bits, as in Alisson's pack
    return low, min(256 - four, round((more - four * (4 - RATE[low])) / (2 - RATE[low]))), four


def _shapes(plane):
    bytes_ = {"ternary": lambda k: -(-k // 5), "1bit": lambda k: k // 8}.get(plane, lambda k: k // 4)
    return {f"{w}.{part}_{plane}": (kind, [4096, rows, *last], size) for w, rows, k in fixed.MATRICES
            for part, kind, last, size in (("codes", "U8", [bytes_(k)], rows * bytes_(k)), ("s_rel", "F8_E4M3", [k // 64], rows * k // 64), ("s_channel", "F32", [], 4 * rows))}


def _open(folder, plane):
    """The file of each layer and [layer][tensor] -> (place, bytes of one expert)."""
    with open(os.path.join(folder, INDEX), encoding="utf-8") as f:
        names, files, places = json.load(f)["weight_map"], [], []
    for layer in fixed.LAYERS_WITH:
        want = {fixed._name(layer, *rest.split(".", 1)): v for rest, v in _shapes(plane).items()}
        path = os.path.join(folder, os.path.basename(names.get(next(iter(want)), f"layer_{layer:02d}.safetensors")))
        if not os.path.isfile(path):
            raise ValueError(f"{path} is missing. Download it from {SOURCE}.")
        try:
            file = SafeFile(path)
        except (KeyError, OSError) as e:
            raise ValueError(f"{path} cannot be read as a safetensors file: {e}. Delete it and download it again.") from None
        for key, (kind, shape, size) in want.items():
            if key not in file.at or (file.at[key][0], list(file.at[key][1]), file.at[key][3]) != (kind, shape, 4096 * size):
                raise ValueError(f"{path} holds experts in a form that this version cannot read ({key}). Update these nodes, or choose another model in Load Model.")
        if not file.complete:
            raise ValueError(f"{path} is incomplete: {os.path.getsize(path) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
        check_full(path, {key: file.at[key][2:] for key in want if ".codes_" in key})
        files.append(path)
        places.append([(file.at[key][2], size) for key, (_, _, size) in want.items()])
    return files, places


def read_index(path, bits=None):
    """As one_size.read_index, for the mean number of bits per weight that is wanted. Besides:
        base    the plane that every expert has
        more    (plane, experts per head, [layer][tensor] -> (number of the file, place, bytes of one expert)) of the finer planes
        tensors [plane in more][tensor] -> (rows, bytes of one, bytes from one to the next, place behind the base)"""
    there = _planes(path)
    base, two, four = choose(there, bits, os.path.basename(os.path.normpath(str(path))))
    files, places = _open(there[base], base)
    segments = []
    for layer, some in enumerate(places):
        for h in range(16):
            ram, card, pieces = 0, 0, []
            for at, one in some:
                size, start = 256 * one, layer * FILE + at + h * 256 * one
                skip = start % PAGE
                span = -(-(skip + size) // PAGE) * PAGE
                pieces.append((start - skip, ram, skip, span, card, size))
                ram, card = ram + span, -(-(card + size) // 256) * 256
            segments.append(pieces)
    own = -(-max(max(p[-1][1] + p[-1][3], p[-1][4] + p[-1][5]) for p in segments) // UNIT) * UNIT
    more, tensors, end, extra = [], [], own, 0
    for plane, n in (("2bit", two + four if base != "2bit" else 0), ("res2bit", four)):
        if n:
            new, places = _open(there[plane], plane)
            more.append((plane, n, [[(len(files) + layer, at, one) for at, one in some] for layer, some in enumerate(places)]))
            files += new
            row = []
            for _, one in places[0]:
                rows, size = (1, 256 * one) if n == 256 or one % PAGE else (n, one)                          # one read per expert, or the whole head at once
                row.append((rows, size, size + PAGE, end))
                end += rows * (size + PAGE)
                extra += rows * size
            tensors.append(row)
    mean = round(((256 - two - four) * RATE[base] + 2 * two + 4 * four) / 256, 3)
    slot = -(-end // UNIT) * UNIT
    return dict(name=str(path), files=files, pieces=[slot], slot=slot, slots=[own] * len(segments), side_bytes=2 * fixed.TABLE, side=None, folder=None, error={}, levels={f"{mean:g}": [0]}, bits=mean,
                segments=segments, forms=[[(mean, 64, None)] * 2] * len(segments), base=base, two=two, four=four, more=more, tensors=tensors, latentflow=True, planes=list(there),
                gb=(sum(p[5] for s in segments for p in s) + extra * len(segments)) / 1e9, id=str((mean, [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in files])))


def at_bits(index, bits):
    """The same files at the number of bits that the user typed. bits: a list with one for each step, of which the highest counts. Other files stay as they are."""
    if not index.get("latentflow") or not isinstance(bits, (list, tuple)) or not bits:
        return index
    return read_index(index["name"], max(map(float, bits)))


def stamp(path, bits=None):
    """Changes when a plane comes or goes, or another mix is wanted."""
    return tuple(sorted((plane, os.stat(folder).st_mtime_ns) for plane, folder in _planes(path).items())), tuple(bits) if isinstance(bits, (list, tuple)) else None


def line(index):
    """For the report: which mix of planes runs."""
    parts = [f"{256 - index['two'] - index['four']} of 256 at {RATE[index['base']]:g} bits"] * (index["four"] < 256) + [f"{n} at {b}" for n, b in ((index["two"], 2), (index["four"], 4)) if n]
    most = "2bit" in index["planes"] or len(index["planes"]) > 1
    return (f"LatentFlow weights: {index['bits']:g} bits on average" + (f" ({', '.join(parts)}; the first step takes the {RATE[index['base']]:g} bits alone)" if index["two"] or 0 < index["four"] < 256 else "")
            + ". Quality and min_bits have no effect" + (", bits chooses another mix: 1.6 to 4, as far as the planes are installed." if most else "."))


# ---- decoding

def table(plane, device="cpu"):
    """For the QTIP decoder: its 1024 pairs hang on the 4 newest bits only, which are two codes of 2 bits, the first one low."""
    levels, at = torch.tensor(LEVELS[plane], device=device), torch.arange(1024, device=device)
    return torch.stack((levels[at & 3], levels[at >> 2 & 3]), -1)


def two_bits(codes, plane, width):
    """The codes of any base plane [E, R, bytes] as 2 bits each [E, R, width / 4], the first one lowest."""
    if plane == "2bit":
        return codes
    if plane == "1bit":
        x = codes.to(torch.int16)
        for by, mask in ((4, 0x0f0f), (2, 0x3333), (1, 0x5555)):
            x = (x | x << by) & mask
        return x.view(torch.uint8)
    digits = torch.arange(256, device=codes.device)[:, None] // torch.tensor([1, 3, 9, 27, 81], device=codes.device) % 3
    five = (digits << torch.tensor([0, 2, 4, 6, 8], device=codes.device)).sum(-1)                             # a byte -> its five codes in 10 bits
    out = torch.empty((*codes.shape[:-1], width // 4), dtype=torch.uint8, device=codes.device)
    for i in range(0, len(codes), 32):
        x = torch.nn.functional.pad(codes[i:i + 32], (0, -codes.shape[-1] % 4))
        ten = five.index_select(0, x.reshape(-1).int()).view(*x.shape[:-1], -1, 4)                            # four bytes with 20 weights -> five bytes
        forty = ten[..., 0] | ten[..., 1] << 10 | ten[..., 2] << 20 | ten[..., 3] << 30
        out[i:i + 32] = forty[..., None].view(torch.uint8)[..., :5].flatten(-2)[..., :width // 4]
    return out


def weights(parts, plane="2bit", levels=None):
    """The weights of a plane in float32, still rotated. parts: codes with 2 bits each, scales per 64 weights, scales per row."""
    codes, rel, channel = parts
    levels = torch.tensor(LEVELS[plane] if levels is None else levels, device=codes.device)
    at = (codes[..., None].int() >> torch.tensor([0, 2, 4, 6], device=codes.device, dtype=torch.int32) & 3).flatten(-2)
    scale = channel.float()[..., None] * rel.float().repeat_interleave(64, -1)
    return levels.take(at.long()) * scale


def _four(low, high, rows, width):
    """2 bits and 2 more -> INT8 in the order of experts.apply, with a scale per row."""
    n, dev = len(low[0]), low[0].device
    out, scales = torch.empty((n, rows, width), dtype=torch.int8, device=dev), torch.empty((n, rows), device=dev)
    for i in range(0, n, 8):
        w = weights([t[i:i + 8] for t in low]) + weights([t[i:i + 8] for t in high])
        scales[i:i + 8] = step = w.abs().amax(-1).clamp_min(1e-30) / 127
        entropack.store_codes(out[i:i + 8], (w / step[..., None]).round_().clamp_(-127, 127).to(torch.int8))
    return out, scales


def find(card, start, slot, index, k, ids):
    """The parts of head k on the card: [codes, scales per 64 weights, scales per row] of both matrices, for the base with all its experts, and by plane for the experts in ids."""
    segments, plain, finer = index["segments"][k], [], {}
    for m, (_, rows, width) in enumerate(fixed.MATRICES):
        codes, rel, channel = (card[start + p[4]:start + p[4] + p[5]] for p in segments[3 * m:3 * m + 3])
        plain.append([codes.view(256, rows, -1), rel.view(torch.float8_e4m3fn).view(256, rows, -1), channel.view(torch.float32).view(256, rows)])
    for (plane, n, places), tensors in zip(index["more"], index["tensors"]) if len(ids) else ():
        found = []
        for t, ((_, at, one), (rows, size, step, place)) in enumerate(zip(places[k // 16], tensors)):
            raw = card[slot + place:slot + place + rows * step].view(rows, step)[:, at % PAGE:at % PAGE + size]
            raw = raw.contiguous().view(-1, one)
            raw = raw if size == one else raw.index_select(0, ids[:n])
            high = fixed.MATRICES[t // 3][1]
            found.append(raw.view(torch.float32).view(n, high) if t % 3 == 2 else raw.view(torch.float8_e4m3fn if t % 3 else torch.uint8).view(n, high, -1))
        finer[plane] = found[:3], found[3:]
    return plain, finer


@torch.inference_mode()
def decode(card, start, slot, index, k, ids, tables):
    """The bank of head k. start: its base plane on the card. slot: where the finer planes lie behind room for one. ids: the experts that got them, the busiest first."""
    plain, finer = find(card, start, slot, index, k, ids)
    return bank_of(plain, finer, ids, index, tables)


def bank_of(plain, finer, ids, index, tables):
    from .qtip import decode_qtip
    base, two, four = index["base"], index["two"], index["four"]
    for m, (_, _, width) in enumerate(fixed.MATRICES):
        plain[m][0] = two_bits(plain[m][0], base, width)
    bank = decode_qtip(*([*p, tables[:fixed.TABLE].view(torch.float32).view(1024, 2)] for p in plain))
    if not len(ids):
        return bank
    low = finer.get("2bit")
    if two:                                                                 # the first `four` of them get two more bits below
        some = decode_qtip(*([t[four:] for t in p] + [tables[fixed.TABLE:].view(torch.float32).view(1024, 2)] for p in low))
        for whole, part in zip(bank, some):
            whole.index_copy_(0, ids[four:four + two], part)
    if four:
        for m, (_, rows, width) in enumerate(fixed.MATRICES):
            under = [t[:four] for t in low[m]] if low else [t.index_select(0, ids[:four]) for t in plain[m]]
            for whole, part in zip(bank[2 * m:2 * m + 2], _four(under, finer["res2bit"][m], rows, width)):
                whole.index_copy_(0, ids[:four], part)
    return bank


# ---- on the way from the SSD

def busiest(plan, k, n):
    """The n experts of head k that did the most in the step before, or none if there was no step."""
    i, h = divmod(k, 16)
    score = sum(g.plan.score[i, h] for g in plan.rounds[plan.r]) if hasattr(plan, "rounds") else plan.score[i, h]
    if n == 256:
        return list(range(256))
    return score.sort(descending=True, stable=True).indices[:n].tolist() if score.max() > score.min() else []


class Loader(entropack.Loader):
    """The base plane stays where it fits. The finer planes of the chosen experts travel behind it in every step."""
    def _fill_side(self):
        self.side.zero_()
        for i, plane in enumerate((self.index["base"], "2bit")):
            self.side[:, i * fixed.TABLE:(i + 1) * fixed.TABLE] = table(plane).view(-1).view(torch.uint8)
        self._file_tails()
        last = [some[0][0] for _, _, places in self.index["more"] for some in places]
        self.last, room = {}, self._memory(len(last) * PAGE) if last else None                        # less than a page at the end of a file: direct reads cannot bring it
        for i, f in enumerate(last):
            with open(self.index["files"][f], "rb") as file:
                file.seek(self.ends[f])
                data = file.read(PAGE)
            if data:
                room[i * PAGE:i * PAGE + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            self.last[f] = room, i * PAGE, len(data)

    def _finer(self, k, ids, at):
        """Reads into the ring from `at` on, and the copies to the slot, which lie in the same order there."""
        first, reads, late, part = self.index["slots"][k], [], [], self.way[1]
        address = self.ring.data.data_ptr() + at - first
        for (_, n, places), tensors in zip(self.index["more"], self.index["tensors"]):
            for (f, start, one), (rows, size, step, place) in zip(places[k // 16], tensors):
                for i, e in enumerate(ids[:n] if size == one else [0]):
                    begin = start + (k % 16 * 256 + e) * one
                    a, b, to = begin // PAGE * PAGE, -(-(begin + size) // PAGE) * PAGE, place + i * step
                    reads += [(f * FILE + p, min(part, min(b, self.ends[f]) - p), address + to + p - a) for p in range(a, min(b, self.ends[f]), part)]
                    if begin + size > self.ends[f]:
                        room, where, there = self.last[f]
                        late.append((room, where, min(there, begin + size - self.ends[f]), to + self.ends[f] - a))
        return reads, [(self.ring.data, at, self.index["slot"] - first, first), *late]

    def _request(self, r, k):
        size, more = self.index["slot"] - self.index["slots"][k], self.index["more"]
        at, extra = self.ring.take(size) if more else (0, 0)                # before the base takes its own: a head that was begun must be read
        job = None if self.stopping else super()._request(r, k)
        if job is None:
            return None
        level, _, reads, copies, region, back = job
        ids = busiest(self.plan, k, max(n for _, n, _ in more)) if more else []
        if ids:
            new, there = self._finer(k, ids, at)
            reads, copies = reads + new, copies + there
        return level, torch.tensor([-2 - e for e in ids] + [-1]), reads, copies, region, back + extra       # negative: the loader moves places only

    def get(self, key, check=lambda: None):
        bank = Base.get(self, key, check)
        k = (key[0] - 2) * 16 + key[1]
        region, slot, index = self.regions.get(k), self.held, self.index
        start = region.start if region and region.on_card else slot
        card, tables, ids = bank["data"], bank["side"], -2 - bank["where"][:-1]
        bank["decode"] = lambda: decode(card, start, slot, index, k, ids, tables)
        return bank


# ---- everything but the experts

def six_bits(codes, scales):
    """Low 4 bits of all weights, then their high 2 bits, less 32, times a scale per 16 weights -> INT8, which the row scales belong to."""
    width = scales.shape[1] * 16
    out = torch.empty((len(codes), width), dtype=torch.int8, device=codes.device)
    for i in range(0, len(codes), 4096):
        c, s = codes[i:i + 4096].view(torch.uint8).int(), scales[i:i + 4096].float()
        low, high = c[:, :width // 2], c[:, width // 2:]
        w = torch.stack((low & 15, low >> 4), -1).flatten(1) | torch.stack([high >> n & 3 for n in (0, 2, 4, 6)], -1).flatten(1) << 4
        out[i:i + 4096] = ((w - 32).float().unflatten(1, (s.shape[1], 16)) * s[:, :, None]).flatten(1).round_().clamp_(-127, 127)
    return out


def _format(path):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read(min(int.from_bytes(f.read(8), "little"), 100 << 20))).get("__metadata__", {}).get("format", "")
    except (OSError, ValueError, AttributeError):
        return ""


def trunk_of(path):
    """The file with the rest of the model: `path` itself, or the one beside the planes. None if it is no LatentFlow."""
    path = str(path)
    if os.path.isfile(path):
        return path if _format(path).startswith("lf_non_moe") else None
    if not is_latentflow(path):
        return None
    around = os.path.dirname(next(iter(_planes(path).values())))
    found = next((p for name in TRUNKS for p in [os.path.join(around, name)] if os.path.isfile(p)), None)
    if not found:
        raise ValueError(f"{around} holds only the experts. Download {TRUNKS[1]} from {SOURCE} into it, or choose another file as trunk in 'Load Model'.")
    return found


class Trunk(fixed.OneSizeTrunk):
    """Under the names and in the form of ours: INT8 matrices with a scale per row, from 6 bits or from BF16."""
    def __init__(self, path):
        from .settings import ZEROS
        self.path, self.file, self.complete, self.at, self.quantised, self.convrot, self.dense = str(path), fixed.Files(path), True, {}, set(), set(), set()
        given = {key: place for key, place in self.file.at.items() if not key.endswith("comfy_quant")}
        for key, (dtype, shape, at, size) in given.items():
            name, _, rest = key.rpartition(".")
            six = f"{name}.weight_s_rel" in given
            if six and rest == "weight":
                tag = self.file.at.get(f"{name}.comfy_quant")
                info = json.loads(bytes(self.file.tensor(f"{name}.comfy_quant").tolist())) if tag else {}
                if info != {"format": "w6a8_int8", "group_size": 16, "convrot_groupsize": 256} or given[f"{name}.weight_s_rel"][1][1] * 12 != shape[1]:
                    raise ValueError(f"{path} holds {name} in a form that this version cannot read. Update these nodes, or choose another file as trunk in 'Load Model'.")
                self.quantised.add(name)
                self.at[key], self.at[key + "_scale"] = ("I8", [shape[0], shape[1] * 4 // 3], at, size * 4 // 3), ("F32", [shape[0]], at, 4 * shape[0])
            elif rest == "weight" and dtype == "BF16" and name.endswith(("_proj", "linear_qkv")):
                self.dense.add(name)
                self.at[key], self.at[key + "_scale"] = ("I8", shape, at, math.prod(shape)), ("F32", [shape[0]], at, 4 * shape[0])
            elif not six:
                self.at[key] = dtype, shape, at, size
        check_full(path, {key: (at, size * 5 // 6 if key == ZEROS else size) for key, (_, _, at, size) in given.items()})

    def _sources(self, key):
        name, _, rest = key.rpartition(".")
        if name in self.dense:
            return [f"{name}.weight"]
        if name in self.quantised:
            return [f"{name}.weight", f"{name}.weight_s_rel"] if rest == "weight" else [f"{name}.weight_s_channel"]
        return [key]

    def _make(self, key, got):
        name, _, rest = key.rpartition(".")
        found = [got[s] for s in self._sources(key)]
        if name in self.dense:
            return entropack.rotate_int8(found[0])[rest != "weight"]
        return six_bits(*found) if len(found) > 1 else found[0]
