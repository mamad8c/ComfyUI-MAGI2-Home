"""Weights whose experts are moved within their head, such as Alissonerdx's EntroPacks per expert: those with more bits come first.
Everything else counts the experts as MAGI-2 does: the router of another trunk, a LoRA for single experts. So this finds out which expert lies where.

expert_marks.safetensors: a CRC-32 of every expert's row of MAGI-2's own router, in bfloat16. [36 layers, 16 heads, 256 experts, 4 bytes]. A row says for sure which expert it belongs to."""
import functools
import os
import zlib

import torch

from .files import SafeFile
from .layout import EXPERT_LAYERS

MARKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expert_marks.safetensors")
HEADS, EXPERTS = 16, 256
KEY = "block.layers.{}.mlp.moe_mlp.router.weight"


def marks(router):
    """[4096, 512] -> [16][256] numbers."""
    rows = memoryview(router.bfloat16().contiguous().view(torch.uint8).numpy()).cast("B")
    size = len(rows) // (HEADS * EXPERTS)
    return [[zlib.crc32(rows[(h * EXPERTS + e) * size:(h * EXPERTS + e + 1) * size]) for e in range(EXPERTS)] for h in range(HEADS)]


@functools.lru_cache(maxsize=1)
def _known():
    x = SafeFile(MARKS).tensor("marks").contiguous().view(torch.int32).view(len(EXPERT_LAYERS), HEADS, EXPERTS)
    return (x.long() & 0xFFFFFFFF).tolist()


def _files(source):
    """The EntroPack files behind an index or a trunk, if there are any."""
    files = source.get("file") if isinstance(source, dict) else getattr(source, "file", None)
    return files if isinstance(getattr(files, "meta", None), dict) else None


def moved_files(source):
    """The files of these weights if their experts are moved, or ()."""
    files = _files(source)
    return files.parts if files is not None and any(files.meta.get(KEY.format(i), {}).get("permuted") for i in EXPERT_LAYERS) else ()


_found = {}


def of(source):
    """[36, 16, 256]: which of MAGI-2's experts lies at each place of these weights. None: every one at its own. source: the index of experts, or a trunk."""
    if not moved_files(source):
        return None
    files = _files(source)
    stamp = tuple((p.path, os.path.getsize(p.path), os.stat(p.path).st_mtime_ns) for p in files.parts)
    if stamp not in _found:
        result = torch.arange(EXPERTS).repeat(len(EXPERT_LAYERS), HEADS, 1)
        for n, i in enumerate(EXPERT_LAYERS):
            if files.meta.get(KEY.format(i), {}).get("permuted"):
                for h, (here, own) in enumerate(zip(marks(files.tensor(KEY.format(i))), _known()[n])):
                    at = {mark: e for e, mark in enumerate(own)}
                    if sorted(here) != sorted(at):
                        raise ValueError(f"The experts of layer {i} in {os.path.dirname(files.parts[0].path)} lie in an order that these nodes cannot find out. Download the weights again, or choose others in Load Model.")
                    result[n, h] = torch.tensor([at[mark] for mark in here])
        _found.clear()
        _found[stamp] = result
    return _found[stamp]


def given(index, trunk):
    """For the model of a clip: {}, or its `order` (moved, place).
    moved [36, 16, 256]: which row of the trunk's router belongs to each place of the experts. None: the same.  place [36, 16, 256]: where each of MAGI-2's experts lies."""
    experts, own = of(index), None if _same(index, trunk) else of(trunk)
    if experts is None and own is None:
        return {}
    plain = torch.arange(EXPERTS).repeat(len(EXPERT_LAYERS), HEADS, 1)
    place = plain if experts is None else experts.argsort(-1)
    if _same(index, trunk) or experts is not None and own is not None and torch.equal(experts, own):
        return {"order": (None, place)}
    return {"order": ((plain if own is None else own.argsort(-1)).gather(-1, plain if experts is None else experts), place)}


def follow(moved, *tensors):
    """The router's rows and bias of one layer, [4096, ..], in the order of the experts. moved: [16, 256] of given()."""
    rows = (moved + torch.arange(HEADS)[:, None] * EXPERTS).view(-1).to(tensors[0].device)
    return [x[rows] for x in tensors]


def places(layer, head):
    """For ExpertLora.add: ([expert] -> where it lies in this head,), or () if each lies at its own place."""
    found = getattr(layer, "place", None)
    return (found[head],) if found else ()


def _same(index, trunk):
    a, b = _files(index), _files(trunk)
    return a is not None and b is not None and [p.path for p in a.parts] == [p.path for p in b.parts]
