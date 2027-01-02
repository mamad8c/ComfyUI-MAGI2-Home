"""EntroPack MAGI-2. Keep the slabs compressed on disk, in RAM and on the way to the GPU."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch

from . import one_size as fixed, order
from .entropack_trunk import rotate_int8
from .files import check_full
from .loader import UNIT
from .pieces import FILE, PAGE

FORMATS = {"magi2_entropack_v1", "magi2_entropack_v2"}
_SPEC = object()  # a file's JSON cannot supply a prevalidated decoder descriptor
_MARK = "block.layers.2.mlp.moe_mlp.W_gate_up.ep_slab_000"


def _header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 2 <= n <= 100 << 20:
            raise ValueError(f"{path} is damaged at its beginning. Delete it and download it again.")
        value = json.loads(f.read(n))
        if not isinstance(value, dict):
            raise ValueError(f"{path} is damaged at its beginning. Delete it and download it again.")
        return value


def is_entropack(path):
    try:
        if os.path.isdir(path):
            with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as f:
                index = json.load(f)
            return index.get("metadata", {}).get("format") in FORMATS or _MARK in index["weight_map"]
        if not str(path).lower().endswith(".safetensors"):
            return False
        header = _header(path)
        meta = header.get("__metadata__", {})
        return "entropack_meta" in meta and (meta.get("entropack_format") in FORMATS or _MARK in header)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


class Files(fixed.Files):
    """Each shard supplies its own shapes and rate. A mixed pack can use a different rate per layer."""
    def __init__(self, path):
        super().__init__(path)
        self.meta = {}
        for part in self.parts:
            try:
                meta = json.loads(_header(part.path)["__metadata__"]["entropack_meta"])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{part.path} has no readable EntroPack metadata.") from e
            if not isinstance(meta, dict) or self.meta.keys() & meta.keys() or not all(isinstance(d, dict) for d in meta.values()):
                raise ValueError(f"Invalid or duplicate EntroPack layers in {part.path}.")
            end = 0
            for _, _, start, size in sorted(part.at.values(), key=lambda t: t[2]):
                if start < end or size <= 0 or start + size > FILE:
                    raise ValueError(f"Invalid or overlapping tensors in {part.path}.")
                end = start + size
            self.meta.update(meta)
        if sum(len(p.at) for p in self.parts) != len(self.at):
            raise ValueError(f"{path} contains duplicate EntroPack tensors.")


def slabs(files, name, rows, width):
    """[(where, size, info)], in the order of the experts. A slab holds 64 experts, or 32 in the EntroPacks per expert."""
    desc = files.meta.get(name, {})
    chunks = desc.get("chunks", [])
    each = desc.get("chunk_experts")
    if (desc.get("kind") != "moe_entropack" or desc.get("orig_shape") != [4096, rows, width]
            or type(each) is not int or each not in (32, 64) or not isinstance(chunks, list) or len(chunks) != 4096 // each):
        raise ValueError(f"{name} needs 64 slabs of 64 experts, or 128 of 32.")
    result = []
    for i, info in enumerate(chunks):
        key = f"{name}.ep_slab_{i:03d}"
        dtype, shape, at, size = files.at.get(key, (None, None, 0, 0))
        rate = info.get("target_bpp") if isinstance(info, dict) else None
        if (type(rate) not in (int, float) or not 0 < rate <= 16
                or dtype != "U8" or shape != [size] or size != info.get("bytes") or size < 8
                or info.get("dtype") != "bfloat16" or info.get("orig_shape") != [each, rows, width]
                or info.get("shape") != [each * rows, width] or info.get("experts") != [each * i, each * (i + 1)]):
            raise ValueError(f"{key} is missing or has the wrong size.")
        result.append((at, size, info))
    return result


def read_index(path):
    files = Files(path)
    for part in files.parts:
        check_full(part.path, {k: v[2:] for k, v in part.at.items() if ".moe_mlp.W_" in k})
    order.of(dict(file=files))                                      # weights whose order nobody knows are refused here, not in the middle of a clip
    heads, slots, forms, chunks = [], [], [], []
    total = 0
    for layer in fixed.LAYERS_WITH:
        banks = [slabs(files, f"block.layers.{layer}.mlp.moe_mlp.{w}", rows, width) for w, rows, width in fixed.MATRICES]
        moved = {bool(files.meta.get(f"block.layers.{layer}.mlp.moe_mlp.{w}", {}).get("permuted")) for w in ("W_gate_up", "W_down", "router.weight", "router.expert_bias")}
        if len(moved) > 1:
            raise ValueError(f"Layer {layer} in {path} has its experts in another order than its router. Download the weights again, or choose others in Load Model.")
        for h in range(16):
            parts, info, ram, card = [], [], 0, 0
            for bank in banks:
                n = len(bank) // 16
                for at, size, chunk in bank[n*h:n*h+n]:
                    skip = at % PAGE
                    span = -(-(skip + size) // PAGE) * PAGE
                    parts.append((at - skip, ram, skip, span, card, size))
                    info.append(chunk)
                    ram += span
                    card += -(-size // 256) * 256
                    total += size
            slots.append(-(-max(ram, card) // UNIT) * UNIT)
            heads.append(parts)
            chunks.append(info)
            half = len(banks[0]) // 16
            forms.append([(sum(x["target_bpp"] for x in some) / len(some), 0, None) for some in (info[:half], info[half:])])
    bits = round(total * 8 / (len(heads) * 256 * sum(r * w for _, r, w in fixed.MATRICES)), 3)
    names = [p.path for p in files.parts]
    return dict(name=str(path), files=names, segments=heads, chunks=chunks, forms=forms, slots=slots, slot=max(slots),
                pieces=[max(slots)], side_bytes=16, side=None, folder=None, error={}, levels={f"{bits:g}": [0]},
                bits=bits, entropack=True, file=files, gb=total / 1e9,
                id=str([(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in names]))


DAMAGED = "An EntroPack weights file is damaged. Download it again, or choose another model in 'Load Model'."


def _read_spec(f, at, info, read):
    """Validate the small inner header against the outer slab before launching a kernel."""
    f.seek(at)
    size = info["bytes"]
    prefix = f.read(min(1024, size))
    if len(prefix) < 8:
        raise ValueError(DAMAGED)
    stop = 8 + int.from_bytes(prefix[:8], "little")
    if not 8 < stop <= min(size, 64 << 10):
        raise ValueError(DAMAGED)
    if stop > len(prefix):
        prefix += f.read(stop - len(prefix))
    if len(prefix) < stop:
        raise ValueError(DAMAGED)
    what = read(prefix[:stop])
    if (list(what["shape"]) != info["shape"] or getattr(what, "total_bytes", size) != size
            or what["dtype"] not in ("bfloat16", torch.bfloat16)):
        raise ValueError(DAMAGED)
    return what


def prepare(files, requests):
    """Read each slab header once on the CPU. The sampling loop never copies it back from CUDA."""
    by_file = {}
    for at, info in requests:
        if _SPEC not in info:
            by_file.setdefault(at // FILE, []).append((at % FILE, info))
    if not by_file:
        return
    from .entropack_decode import read

    def batch(job):
        path, items = job
        with open(path, "rb", buffering=0) as f:
            for at, info in items:
                info[_SPEC] = _read_spec(f, at, info, read)

    jobs = []
    for part, items in by_file.items():
        items.sort(key=lambda t: t[0])
        step = max(32, -(-len(items) // 16))
        jobs.extend((files[part], items[i:i + step]) for i in range(0, len(items), step))
    if len(jobs) == 1:
        batch(jobs[0])
    else:
        with ThreadPoolExecutor(min(16, len(jobs))) as pool:
            list(pool.map(batch, jobs))


def decode_matrix(payload, shape, info):
    from . import entropack_decode as codec
    if _SPEC in info and hasattr(codec, "decode"):
        dense = codec.decode(payload, info[_SPEC], None)
    else:
        dense = codec.decompress(payload)
    if list(dense.shape) != list(shape):
        raise ValueError(f"EntroPack returned {tuple(dense.shape)}, expected {tuple(shape)}.")
    return rotate_int8(dense)


@lru_cache(8)
def _layout(rows, device):
    """Row and quarter positions for the engine's INT8 kernels, inverse of experts.plain."""
    r = torch.arange(rows, device=device)
    low, wc, q = r & 1, (r >> 6) & 3, (r >> 4) & 3
    if rows == 4096:
        z = (r >> 11) * 128 + wc * 32 + ((r >> 1) & 3) * 8 + q * 2 + low
        group = ((r >> 8) & 7) * 2 + ((r >> 3) & 1)
    else:
        z = wc * 64 + (q * 2 + ((r >> 1) & 1)) * 8 + ((r >> 2) & 3) * 2 + low
        group = r >> 8
    quarter = torch.arange(4, device=device)[None] ^ ((z[:, None] >> 1) & 3)
    return group[:, None], z[:, None], quarter


def store_codes(out, codes):
    count, rows, width = out.shape
    group, z, quarter = _layout(rows, out.device)
    dest = out.view(count, -1, width // 64, 256, 4, 16)
    dest[:, group, :, z, quarter] = codes.view(count, rows, width // 64, 4, 16).permute(1, 3, 0, 2, 4)


def decode_head(card, start, segments, chunks):
    from . import entropack_decode as codec
    if hasattr(codec, "decode_experts"):
        from .experts import decode_entropack
        slabs = [card.narrow(0, start + p, n) for *_, p, n in segments]
        specs = [info[_SPEC] for info in chunks]
        n = len(slabs) // 2
        return decode_entropack(slabs[:n], slabs[n:], specs[:n], specs[n:])
    # Reference decoder for comparison with the native kernel.
    result, n = [], len(segments) // 2
    each = 256 // n
    for m, (_, rows, width) in enumerate(fixed.MATRICES):
        out = torch.empty((256, rows, width), device=card.device, dtype=torch.int8)
        scales = torch.empty((256, rows), device=card.device, dtype=torch.float32)
        for j in range(n):
            i, a = n * m + j, each * j
            p, size = segments[i][4:]
            codes, scale = decode_matrix(card.narrow(0, start + p, size), (each * rows, width), chunks[i])
            store_codes(out[a:a+each], codes)
            scales[a:a+each].copy_(scale.view(each, rows))
            del codes, scale
        result.extend((out, scales))
    return result


class Loader(fixed.OneSizeLoader):
    def _fill_side(self):
        self.side.zero_()
        prepare(self.index["files"], ((piece[0] + piece[2], info)
                for k in range(self.N) for piece, info in zip(self.index["segments"][k], self.index["chunks"][k])))
        self._file_tails()

    def _share_for(self):
        key = self.card_start, self.card_bytes
        if self.shared_for == key or self.shared_for is not None and self._same_rooms():
            self.shared_for = key
            return
        for region in self.regions.values():
            region.idle.wait()
        self.regions = {}
        slots = self.index["slots"][:self.N]
        # Spread full heads on the card and equalize SSD reads across the remaining heads in RAM.
        start, seen, left = self.card_start, 0, []
        total = sum(slots)
        budget = min(self.card_bytes, total)
        if budget > 0 and total > 0:
            for k, size in enumerate(slots):
                seen += size
                if start + size - self.card_start <= budget * seen // total:
                    self.regions[k] = fixed.Region(start, size, True)
                    start += size
                else:
                    left.append(k)
        else:
            left = list(range(self.N))
        if self.arena is not None and left:
            ram_sizes = {k: self._ram_size(k) for k in left}
            for k, (pos, size) in fixed._waterfill_ram(left, ram_sizes, len(self.arena)).items():
                self.regions[k] = fixed.Region(pos, size, False)
        self.shared_for = key

    def get(self, key, check=lambda: None):
        bank = fixed.Loader.get(self, key, check)
        k = (key[0] - 2) * 16 + key[1]
        region = self.regions.get(k)
        start = region.start if region and region.on_card else self.held
        payload, segments, chunks = bank["data"], self.index["segments"][k], self.index["chunks"][k]
        bank["decode"] = lambda: decode_head(payload, start, segments, chunks)
        return bank
