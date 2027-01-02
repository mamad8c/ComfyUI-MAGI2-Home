"""Pure CUDA-cubin EntroPack (`lattice_rans` + `raw`) decoder and H256 expert packer.

Zero `cupy`, zero `entropack` package, and zero CPU-GPU synchronization inside
:func:`decode`, :func:`pack_experts_h256`, and :func:`decode_experts`.

Module binaries: ``engine/entropack.cubin`` (SM >= 10) and ``engine/entropack.sm86.cubin``
(SM < 10), compiled from ``kernels/entropack.cu``.
"""
from __future__ import annotations

from collections.abc import Mapping
import ctypes
from dataclasses import dataclass
import json
import math
import os
import struct
from typing import Any

import torch

from .cu import Module, _ck, _d, file_for

HERE = os.path.dirname(os.path.abspath(__file__))

# Packed CompressedTensor framing
_ALIGN = 16
_LENGTH_PREFIX_BYTES = 8
_MAX_HEADER_BYTES = 64 << 20
_REQUIRED_FIELDS = frozenset({
    "compress_method",
    "dtype",
    "shape",
    "buffer_names",
    "buffer_dtypes",
    "buffer_shapes",
    "header",
})

# lattice_rans format invariants
LATTICE_DIM = 8
NUM_STREAMS = 17
NUM_STATES = 32
SHLUT_MAX_FREQ_LEN = 3072
SUPPORTED_PROB_BITS = frozenset({9, 10, 11, 12, 13, 14, 15})
_LATTICE_BUFFER_DTYPES = {
    "payload": torch.uint16,
    "offsets": torch.uint32,
    "states": torch.uint32,
    "stream_meta": torch.int32,
    "freq_tables": torch.uint16,
    "scales": torch.float32,
    "layout": torch.int64,
}

# Shared scratch buffer ABI (byte offsets inside flat uint8 CUDA scratch tensor)
PLAN_OFFSET = 0
PLAN_BYTES = 64                                  # int32[16]
SHLUT_SYM_OFFSET = 64
SHLUT_SYM_BYTES = NUM_STREAMS * 2048             # 34,816 B (uint8)
SHLUT_FB_OFFSET = 34_880
SHLUT_FB_BYTES = SHLUT_MAX_FREQ_LEN * 4          # 12,288 B (uint32)
WIDE_LUT_OFFSET = 47_168
WIDE_LUT_ENTRIES = NUM_STREAMS * 32_768          # 557,056 uint64 entries
WIDE_LUT_BYTES = WIDE_LUT_ENTRIES * 8            # 4,456,448 B (uint64)
ERROR_OFFSET = 4_503_616                         # 4 B int32 status word, padded to 64 B
FULL_SINGLE_SCRATCH_BYTES = 4_503_680            # 4,503,616 + 64 B (single-slab full)
BATCH_SLOTS = 8
BATCH_SCRATCH_OFFSET = 4_503_680
BATCH_SLOT_BYTES = 47_232                        # 64 + 34,816 + 12,288 + 64 B per slot
BATCH_SCRATCH_BYTES = BATCH_SLOTS * BATCH_SLOT_BYTES  # 377,856 B
SMALL_SCRATCH_BYTES = 47_232                     # 47,168 + 64 B (shlut8-only, max_wide_entries=0, error at 47,168)
SCRATCH_BYTES = 4_881_536                        # 4,503,680 + 377,856 B (4.66 MiB persistent per device)
MAX_SHLUT_SHARED = 47_104                        # 17 * 2048 + 3072 * 4 (< 48 KiB default cap)
FUSED_GATE_WARP_BYTES = 1024                     # 512 int16 per warp (1 KB)
FUSED_DOWN_WARP_BYTES = 4096                     # 2048 int16 per warp (4 KB)
MAX_FUSED_GATE_SHARED = MAX_SHLUT_SHARED + 8 * FUSED_GATE_WARP_BYTES  # 55,296 B
MAX_FUSED_DOWN_SHARED = MAX_SHLUT_SHARED + 8 * FUSED_DOWN_WARP_BYTES  # 79,872 B

AUTO_INT8_MAX_BPP = 4.5
BATCH_MIN_FREE_VRAM = 2_000_000_000              # 2 GB free VRAM threshold for 256 MiB batched stage

_modules: dict[int, Any] = {}
_scratches: dict[int, torch.Tensor] = {}
_last_errors: dict[int, torch.Tensor] = {}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _aligned(size: int) -> int:
    return (size + (_ALIGN - 1)) & ~(_ALIGN - 1)


def _device_index(device: torch.device | int | str | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    idx = torch.device(device).index
    return torch.cuda.current_device() if idx is None else idx


def _parse_dtype(name: Any) -> torch.dtype:
    if not isinstance(name, str) or not name:
        raise ValueError("EntroPack serialized dtype must be a non-empty string")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported EntroPack torch dtype {name!r}")
    return dtype


def _check_int_seq(values: Any, label: str, *, positive: bool = False) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"EntroPack {label} must be a list of integers")
    out: list[int] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"EntroPack {label} entries must be integers, got {v!r}")
        if positive and v <= 0:
            raise ValueError(f"EntroPack {label} entries must be positive, got {v}")
        if not positive and v < 0:
            raise ValueError(f"EntroPack {label} entries must be non-negative, got {v}")
        out.append(v)
    return tuple(out)


def _optional_int(mapping: Mapping[str, Any], key: str) -> int | None:
    if key not in mapping or mapping[key] is None:
        return None
    v = mapping[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"EntroPack header field {key!r} must be an integer, got {v!r}")
    return v


def _compute_shared_bytes(compress_method: str, prob_bits: int | None, freq_len: int) -> int:
    if compress_method != "lattice_rans":
        return 0
    if freq_len > SHLUT_MAX_FREQ_LEN:
        return 0
    if prob_bits is not None:
        if prob_bits > 11:
            return 0
        return min(NUM_STREAMS * (1 << prob_bits) + freq_len * 4, MAX_SHLUT_SHARED)
    return min(NUM_STREAMS * 2048 + freq_len * 4, MAX_SHLUT_SHARED)


def _compute_scratch_bytes(
    compress_method: str,
    prob_bits: int | None,
    freq_len: int,
    max_alpha: int | None,
) -> int:
    if compress_method == "raw":
        return 0
    if compress_method == "lattice_rans":
        if prob_bits is not None and prob_bits <= 11 and freq_len <= SHLUT_MAX_FREQ_LEN:
            if (max_alpha is not None and max_alpha <= 255) or (max_alpha is None and freq_len <= 255):
                return SMALL_SCRATCH_BYTES
        return SCRATCH_BYTES
    raise ValueError(f"Unsupported EntroPack compress_method: {compress_method!r}")


_SLAB_DICT_FIELDS = (
    "shape",
    "dtype",
    "compress_method",
    "rows",
    "cols",
    "padded_cols",
    "vecs_per_row",
    "num_vectors",
    "prob_bits",
    "table_size",
    "tile_elements",
    "tile_vectors",
    "num_tiles",
    "freq_len",
    "max_alpha",
    "offsets",
    "buffer_dtypes",
    "buffer_shapes",
    "header_bytes",
    "total_bytes",
    "scratch_bytes",
    "shared_bytes",
    "header",
    "raw",
)
_SLAB_DICT_FIELD_SET = frozenset(_SLAB_DICT_FIELDS)


@dataclass(frozen=True)
class SlabInfo(Mapping[str, Any]):
    """Parsed metadata and exact 16-byte-aligned buffer offsets for one EntroPack slab.

    Supports both attribute access (``what.shape``) and mapping access (``what["shape"]``,
    ``what.get(...)``, ``"shape" in what``).
    """

    shape: tuple[int, ...]
    dtype: torch.dtype
    compress_method: str
    rows: int
    cols: int
    padded_cols: int
    vecs_per_row: int
    num_vectors: int
    prob_bits: int | None
    table_size: int | None
    tile_elements: int | None
    tile_vectors: int | None
    num_tiles: int
    freq_len: int
    max_alpha: int | None
    offsets: dict[str, tuple[int, int]]
    buffer_dtypes: dict[str, torch.dtype]
    buffer_shapes: dict[str, tuple[int, ...]]
    header_bytes: int
    total_bytes: int
    scratch_bytes: int
    shared_bytes: int
    header: dict[str, Any]
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        if key in _SLAB_DICT_FIELD_SET:
            return getattr(self, key)
        if key in self.raw:
            return self.raw[key]
        raise KeyError(key)

    def __iter__(self):
        return iter(_SLAB_DICT_FIELDS)

    def __len__(self) -> int:
        return len(_SLAB_DICT_FIELDS)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in _SLAB_DICT_FIELD_SET or key in self.raw)


def scratch_bytes(what: SlabInfo | Mapping[str, Any] | None = None) -> int:
    """Required byte size of the flat uint8 CUDA scratch tensor for :func:`decode`.

    Returns ``4,881,536`` (``4.66 MiB``) by default (supports all ``prob_bits`` 9..15
    plus 8-slot batched LUTs), ``47,232`` when ``what`` is known ``shlut8``-eligible
    (``max_wide_entries=0``), or ``0`` for ``"raw"`` slabs.
    """
    if what is None:
        return SCRATCH_BYTES
    if isinstance(what, SlabInfo):
        return what.scratch_bytes
    if isinstance(what, Mapping):
        if "scratch_bytes" in what and isinstance(what["scratch_bytes"], int):
            return what["scratch_bytes"]
        return _compute_scratch_bytes(
            what["compress_method"],
            what.get("prob_bits"),
            int(what.get("freq_len", 0)),
            what.get("max_alpha"),
        )
    raise TypeError(f"Expected SlabInfo, mapping, or None; got {type(what).__name__}")


def _to_cpu_memoryview(header: bytes | bytearray | memoryview | torch.Tensor) -> memoryview:
    if isinstance(header, (bytes, bytearray, memoryview)):
        mv = memoryview(header)
        return mv.cast("B") if mv.format != "B" or mv.ndim != 1 else mv
    if torch.is_tensor(header):
        if header.device.type != "cpu":
            raise TypeError("read() expects CPU header bytes, not a CUDA tensor")
        if header.dtype != torch.uint8 or header.ndim != 1:
            raise TypeError(f"read() tensor must be 1-D uint8, got {header.dtype} with shape {tuple(header.shape)}")
        contig = header.contiguous()
        return memoryview(ctypes.string_at(contig.data_ptr(), contig.numel()))
    raise TypeError(f"read() expects bytes-like header, got {type(header).__name__}")


def read(header: bytes | bytearray | memoryview | torch.Tensor) -> SlabInfo:
    """Parse an EntroPack slab header purely on CPU (zero CUDA calls).

    Parses the 8-byte little-endian uint64 length prefix and UTF-8 JSON metadata,
    validates all required fields, and computes exact 16-byte-aligned ``(start, size)``
    byte offsets for every buffer.
    """
    buf = _to_cpu_memoryview(header)
    if len(buf) < _LENGTH_PREFIX_BYTES:
        raise ValueError(f"Need {_LENGTH_PREFIX_BYTES} bytes for EntroPack header length prefix, got {len(buf)}")
    (header_len,) = struct.unpack_from("<Q", buf, 0)
    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid EntroPack header length: {header_len}")
    stop = _LENGTH_PREFIX_BYTES + header_len
    if len(buf) < stop:
        raise ValueError(f"Need {stop} bytes for EntroPack header, got {len(buf)}")

    try:
        meta = json.loads(bytes(buf[_LENGTH_PREFIX_BYTES:stop]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid EntroPack header JSON") from exc
    if not isinstance(meta, dict):
        raise ValueError("EntroPack header must be a JSON object")

    missing = _REQUIRED_FIELDS - meta.keys()
    if missing:
        raise ValueError(f"EntroPack header missing fields: {sorted(missing)}")

    compress_method = meta["compress_method"]
    if not isinstance(compress_method, str) or compress_method not in ("lattice_rans", "raw"):
        raise ValueError(f"Unsupported EntroPack compress_method: {compress_method!r}")

    inner_header = meta["header"]
    if not isinstance(inner_header, dict):
        raise ValueError("EntroPack 'header' field must be a JSON object")
    if "compress_method" in inner_header and inner_header["compress_method"] != compress_method:
        raise ValueError(
            f"EntroPack header compress_method mismatch: {inner_header['compress_method']!r} != {compress_method!r}"
        )

    dtype = _parse_dtype(meta["dtype"])
    shape = _check_int_seq(meta["shape"], "shape", positive=True)
    if not shape:
        raise ValueError("EntroPack shape must be non-empty")

    names = meta["buffer_names"]
    dtype_names = meta["buffer_dtypes"]
    raw_shapes = meta["buffer_shapes"]
    if (
        not isinstance(names, list)
        or not isinstance(dtype_names, list)
        or not isinstance(raw_shapes, list)
        or not (len(names) == len(dtype_names) == len(raw_shapes))
    ):
        raise ValueError("EntroPack buffer_names, buffer_dtypes, and buffer_shapes must be lists of equal length")
    if any(not isinstance(n, str) or not n for n in names):
        raise ValueError("EntroPack buffer_names must contain non-empty strings")
    if len(set(names)) != len(names):
        repeated = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"EntroPack header repeats buffer names: {repeated}")

    header_bytes = _aligned(stop)
    cursor = header_bytes
    offsets: dict[str, tuple[int, int]] = {}
    buffer_dtypes: dict[str, torch.dtype] = {}
    buffer_shapes: dict[str, tuple[int, ...]] = {}
    for name, bdtype_name, bshape_raw in zip(names, dtype_names, raw_shapes):
        bdtype = _parse_dtype(bdtype_name)
        bshape = _check_int_seq(bshape_raw, f"buffer_shapes[{name!r}]", positive=False)
        size = math.prod(bshape) * bdtype.itemsize
        offsets[name] = (cursor, size)
        buffer_dtypes[name] = bdtype
        buffer_shapes[name] = bshape
        cursor = _aligned(cursor + size)
    total_bytes = cursor

    if compress_method == "lattice_rans":
        if len(shape) != 2:
            raise ValueError(f"lattice_rans expects a 2-D shape, got {shape}")
        expected_names = set(_LATTICE_BUFFER_DTYPES)
        if set(names) != expected_names:
            raise ValueError(f"lattice_rans buffers must be {sorted(expected_names)}, got {sorted(names)}")
        for bname, want_dt in _LATTICE_BUFFER_DTYPES.items():
            if buffer_dtypes[bname] != want_dt:
                raise ValueError(f"lattice_rans buffer {bname!r} must have dtype {want_dt}, got {buffer_dtypes[bname]}")

        rows, cols = shape
        padded_cols = (cols + (LATTICE_DIM - 1)) & ~(LATTICE_DIM - 1)
        vecs_per_row = padded_cols // LATTICE_DIM
        num_vectors = rows * vecs_per_row

        if len(buffer_shapes["payload"]) != 1:
            raise ValueError(f"lattice_rans payload must be 1-D, got {buffer_shapes['payload']}")
        off_shape = buffer_shapes["offsets"]
        if len(off_shape) != 1 or off_shape[0] < 1:
            raise ValueError(f"lattice_rans offsets must be 1-D with length >= 1, got {off_shape}")
        num_tiles = off_shape[0] - 1
        if buffer_shapes["states"] != (num_tiles, NUM_STATES):
            raise ValueError(
                f"lattice_rans states must be {(num_tiles, NUM_STATES)}, got {buffer_shapes['states']}"
            )
        if buffer_shapes["stream_meta"] != (NUM_STREAMS, 4):
            raise ValueError(
                f"lattice_rans stream_meta must be {(NUM_STREAMS, 4)}, got {buffer_shapes['stream_meta']}"
            )
        freq_shape = buffer_shapes["freq_tables"]
        if len(freq_shape) != 1:
            raise ValueError(f"lattice_rans freq_tables must be 1-D, got {freq_shape}")
        freq_len = freq_shape[0]
        if buffer_shapes["scales"] != (rows,):
            raise ValueError(f"lattice_rans scales must be {(rows,)}, got {buffer_shapes['scales']}")
        if buffer_shapes["layout"] != (3,):
            raise ValueError(f"lattice_rans layout must be (3,), got {buffer_shapes['layout']}")

        prob_bits = _optional_int(inner_header, "prob_bits")
        if prob_bits is None:
            prob_bits = _optional_int(meta, "prob_bits")
        if prob_bits is not None and prob_bits not in SUPPORTED_PROB_BITS:
            raise ValueError(f"Unsupported lattice_rans prob_bits: {prob_bits}")
        table_size = (1 << prob_bits) if prob_bits is not None else None

        tile_elements = _optional_int(inner_header, "tile_elements")
        if tile_elements is None:
            tile_elements = _optional_int(meta, "tile_elements")
        if tile_elements is not None and tile_elements <= 0:
            raise ValueError(f"lattice_rans tile_elements must be positive, got {tile_elements}")
        tile_vectors = max(32, tile_elements // 9) if tile_elements is not None else None

        max_alpha = _optional_int(inner_header, "max_alpha")
        if max_alpha is None:
            max_alpha = _optional_int(meta, "max_alpha")
        if max_alpha is not None and max_alpha < 0:
            raise ValueError(f"lattice_rans max_alpha must be non-negative, got {max_alpha}")
    else:
        if set(names) != {"data"}:
            raise ValueError(f"raw buffers must be ['data'], got {names}")
        if buffer_dtypes["data"] != dtype or buffer_shapes["data"] != shape:
            raise ValueError(
                f"raw buffer 'data' must be {shape} {dtype}, got {buffer_shapes['data']} {buffer_dtypes['data']}"
            )
        rows = shape[0]
        cols = shape[1] if len(shape) == 2 else (math.prod(shape[1:]) if len(shape) > 1 else 1)
        padded_cols = cols
        vecs_per_row = 0
        num_vectors = 0
        num_tiles = 0
        freq_len = 0
        prob_bits = None
        table_size = None
        tile_elements = None
        tile_vectors = None
        max_alpha = None

    shared = _compute_shared_bytes(compress_method, prob_bits, freq_len)
    scratch_req = _compute_scratch_bytes(compress_method, prob_bits, freq_len, max_alpha)

    return SlabInfo(
        shape=shape,
        dtype=dtype,
        compress_method=compress_method,
        rows=rows,
        cols=cols,
        padded_cols=padded_cols,
        vecs_per_row=vecs_per_row,
        num_vectors=num_vectors,
        prob_bits=prob_bits,
        table_size=table_size,
        tile_elements=tile_elements,
        tile_vectors=tile_vectors,
        num_tiles=num_tiles,
        freq_len=freq_len,
        max_alpha=max_alpha,
        offsets=offsets,
        buffer_dtypes=buffer_dtypes,
        buffer_shapes=buffer_shapes,
        header_bytes=header_bytes,
        total_bytes=total_bytes,
        scratch_bytes=scratch_req,
        shared_bytes=shared,
        header=inner_header,
        raw=meta,
    )


def _marshal_arg(arg: Any) -> Any:
    if torch.is_tensor(arg):
        return ctypes.c_void_p(arg.data_ptr())
    if arg is None:
        return ctypes.c_void_p()
    if isinstance(arg, ctypes._SimpleCData):
        return arg
    if isinstance(arg, float):
        return ctypes.c_float(arg)
    return ctypes.c_int(arg)


def _normalize_grid(grid: int | tuple[int, ...]) -> tuple[int, int, int]:
    if isinstance(grid, tuple):
        if not (1 <= len(grid) <= 3):
            raise ValueError(f"CUDA grid tuple must have 1..3 dims, got {grid!r}")
        return (int(grid[0]), int(grid[1]) if len(grid) > 1 else 1, int(grid[2]) if len(grid) > 2 else 1)
    return (int(grid), 1, 1)


def _launch(mod: Any, name: str, grid: int | tuple[int, ...], threads: int, smem: int, *args: Any) -> None:
    if not isinstance(mod, Module):
        mod(name, grid, threads, smem, *args)
        return
    if smem > mod.sm.get(name, 0):
        mod.smem(name, smem)
    vals = [_marshal_arg(a) for a in args]
    ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    gx, gy, gz = _normalize_grid(grid)
    _ck(
        _d().cuLaunchKernel(
            mod.fn(name),
            gx,
            gy,
            gz,
            threads,
            1,
            1,
            smem,
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
            ptrs,
            None,
        ),
        name,
    )


def _module(device: torch.device | int | str | None) -> Module:
    idx = _device_index(device)
    mod = _modules.get(idx)
    if mod is None:
        major, _ = torch.cuda.get_device_capability(idx)
        name = "entropack.cubin" if major >= 10 else file_for("entropack.sm86.cubin", idx)
        with open(os.path.join(HERE, name), "rb") as f, torch.cuda.device(idx):
            mod = Module(f.read())
            mod.smem("ep_decode_bf16", MAX_SHLUT_SHARED)
            mod.smem("ep_decode_int8", MAX_SHLUT_SHARED)
            mod.smem("ep_decode_int8_batch", MAX_SHLUT_SHARED)
            mod.smem("ep_decode_pack_gate_fused", MAX_FUSED_GATE_SHARED)
            mod.smem("ep_decode_pack_down_fused", MAX_FUSED_DOWN_SHARED)
            _modules[idx] = mod
    return mod


def _get_scratch(device: torch.device, need: int = SCRATCH_BYTES) -> torch.Tensor:
    idx = _device_index(device)
    buf = _scratches.get(idx)
    size = max(need, SCRATCH_BYTES)
    if buf is None or buf.numel() < size:
        buf = torch.empty(size, dtype=torch.uint8, device=device)
        _scratches[idx] = buf
    return buf


def _validate_custom_scratch(scratch: torch.Tensor, device: torch.device, min_need: int) -> torch.Tensor:
    if not torch.is_tensor(scratch) or scratch.dtype != torch.uint8 or scratch.ndim != 1:
        raise TypeError("scratch must be a 1-D uint8 CUDA tensor")
    if not scratch.is_cuda or scratch.device != device:
        raise ValueError(f"scratch must reside on {device}, got {scratch.device}")
    if not scratch.is_contiguous() or (scratch.data_ptr() % _ALIGN) != 0:
        raise ValueError("scratch must be contiguous and 16-byte aligned")
    if scratch.numel() < min_need:
        raise ValueError(f"scratch has {scratch.numel()} bytes, need at least {min_need}")
    return scratch


def _resolve_scratch(
    device: torch.device,
    what: SlabInfo,
    scratch: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, torch.Tensor]:
    if scratch is None:
        buf = _get_scratch(device, max(what.scratch_bytes, SCRATCH_BYTES))
    else:
        min_need = max(SMALL_SCRATCH_BYTES, FULL_SINGLE_SCRATCH_BYTES if what.scratch_bytes > SMALL_SCRATCH_BYTES else what.scratch_bytes)
        buf = _validate_custom_scratch(scratch, device, min_need)

    plan_hdr = buf.narrow(0, PLAN_OFFSET, PLAN_BYTES)
    sym_lut = buf.narrow(0, SHLUT_SYM_OFFSET, SHLUT_SYM_BYTES)
    fb_lut = buf.narrow(0, SHLUT_FB_OFFSET, SHLUT_FB_BYTES)
    if buf.numel() >= FULL_SINGLE_SCRATCH_BYTES:
        wide_lut: torch.Tensor | None = buf.narrow(0, WIDE_LUT_OFFSET, WIDE_LUT_BYTES)
        max_wide_entries = WIDE_LUT_ENTRIES
        err = buf.narrow(0, ERROR_OFFSET, 4).view(torch.int32)
    else:
        wide_entries = max(0, (buf.numel() - 64 - WIDE_LUT_OFFSET) // 8)
        wide_entries = min(wide_entries, WIDE_LUT_ENTRIES)
        wide_lut = buf.narrow(0, WIDE_LUT_OFFSET, wide_entries * 8) if wide_entries > 0 else None
        max_wide_entries = wide_entries
        err_offset = (buf.numel() - 64) & ~3
        err = buf.narrow(0, err_offset, 4).view(torch.int32)
    return plan_hdr, sym_lut, fb_lut, wide_lut, max_wide_entries, err


def _prepare_slab(slab: torch.Tensor, what: SlabInfo) -> torch.Tensor:
    if not torch.is_tensor(slab) or slab.dtype != torch.uint8 or slab.ndim != 1:
        raise TypeError("slab must be a 1-D uint8 torch.Tensor")
    if slab.numel() < what.total_bytes:
        raise ValueError(f"slab has {slab.numel()} bytes, need at least {what.total_bytes}")
    if not slab.is_contiguous() or (slab.data_ptr() % _ALIGN) != 0:
        return slab.contiguous().clone()
    return slab


def _resolve_int8_stage(use_int8_stage: bool | str, whats: tuple[SlabInfo, ...]) -> bool:
    if isinstance(use_int8_stage, bool):
        return use_int8_stage
    if use_int8_stage == "auto":
        return all((w.total_bytes * 8.0) / (w.rows * w.cols) <= AUTO_INT8_MAX_BPP for w in whats)
    raise ValueError(f"use_int8_stage must be bool or 'auto', got {use_int8_stage!r}")


def _has_batch_vram(device: torch.device) -> bool:
    return torch.cuda.mem_get_info(device)[0] >= BATCH_MIN_FREE_VRAM


def warmup(device: torch.device | int | str | None = None) -> None:
    """Pre-load the CUDA cubin module and allocate the per-device scratch buffer."""
    idx = _device_index(device)
    dev = torch.device("cuda", idx)
    _module(dev)
    _get_scratch(dev, SCRATCH_BYTES)


def last_error(device: torch.device | int | str | None = None) -> int:
    """Read the last decode status word for ``device`` on CPU (syncs; for tests/debug only)."""
    idx = _device_index(device)
    err = _last_errors.get(idx)
    if err is None:
        return 0
    return int(err.item())


@torch.inference_mode()
def decode(
    slab: torch.Tensor,
    what: SlabInfo,
    out: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Decode one EntroPack slab asynchronously on the current CUDA stream (zero CPU sync).

    Args:
        slab: Flat 1-D uint8 tensor holding the packed slab bytes. Fast path requires
            contiguous 16-byte-aligned storage; unaligned inputs are copied once.
        what: :class:`SlabInfo` parsed ahead of time on CPU via :func:`read`.
        out: Optional output destination:
            - ``None``: allocates a new contiguous ``bfloat16`` tensor of ``what.shape``.
            - ``Tensor``: writes BF16 output into a contiguous ``bfloat16`` tensor.
            - ``(out_i8, out_scales)``: writes INT8 lattice codes ``[rows, cols]`` and
              ``float32`` row scales ``[rows]`` via ``ep_decode_int8``.
        scratch: Optional flat 1-D uint8 CUDA scratch tensor (size >= :func:`scratch_bytes`).
            Defaults to a persistent per-device cache.
    """
    if not isinstance(what, SlabInfo):
        raise TypeError(f"what must be a SlabInfo from read(), got {type(what).__name__}")
    slab = _prepare_slab(slab, what)

    if what.compress_method == "raw":
        start, size = what.offsets["data"]
        src = slab.narrow(0, start, size).view(what.dtype).view(what.shape)
        if out is None:
            return src.clone()
        if torch.is_tensor(out):
            if tuple(out.shape) != what.shape or out.device != slab.device:
                raise ValueError(f"raw out must have shape {what.shape} on {slab.device}, got {tuple(out.shape)} on {out.device}")
            out.copy_(src)
            return out
        if isinstance(out, tuple) and len(out) == 2:
            out_i8, out_scales = out
            if (
                not torch.is_tensor(out_i8)
                or not torch.is_tensor(out_scales)
                or out_i8.dtype != torch.int8
                or out_scales.dtype != torch.float32
                or tuple(out_i8.shape) != (what.rows, what.cols)
                or tuple(out_scales.shape) != (what.rows,)
                or out_i8.device != slab.device
                or out_scales.device != slab.device
            ):
                raise ValueError("INT8 out must be (int8[rows, cols], float32[rows]) on the slab's device")
            f = src.reshape(what.rows, what.cols).float()
            scale = f.abs().amax(1).clamp_min_(1e-30).div_(127.0)
            out_scales.copy_(scale)
            out_i8.copy_(f.div_(scale[:, None]).round_().clamp_(-127, 127).to(torch.int8))
            return out
        raise TypeError("out must be None, a Tensor, or a (codes_i8, scales_f32) tuple")

    if not slab.is_cuda:
        raise ValueError("lattice_rans decode requires a CUDA slab tensor")
    dev = slab.device

    if out is None:
        if what.dtype != torch.bfloat16:
            raise ValueError(f"ep_decode_bf16 outputs bfloat16, got slab dtype {what.dtype}")
        out = torch.empty((what.rows, what.cols), dtype=torch.bfloat16, device=dev)
        int8_mode = False
    elif torch.is_tensor(out):
        if (
            not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or tuple(out.shape) != (what.rows, what.cols)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"BF16 out must be contiguous bfloat16{(what.rows, what.cols)} on {dev}, "
                f"got {out.dtype}{tuple(out.shape)} on {out.device}"
            )
        int8_mode = False
    elif isinstance(out, tuple) and len(out) == 2:
        out_i8, out_scales = out
        if (
            not torch.is_tensor(out_i8)
            or not torch.is_tensor(out_scales)
            or not out_i8.is_cuda
            or not out_scales.is_cuda
            or out_i8.device != dev
            or out_scales.device != dev
            or out_i8.dtype != torch.int8
            or out_scales.dtype != torch.float32
            or tuple(out_i8.shape) != (what.rows, what.cols)
            or tuple(out_scales.shape) != (what.rows,)
            or not out_i8.is_contiguous()
            or not out_scales.is_contiguous()
        ):
            raise ValueError(
                f"INT8 out must be contiguous (int8{(what.rows, what.cols)}, float32{(what.rows,)}) on {dev}"
            )
        int8_mode = True
    else:
        raise TypeError("out must be None, a bfloat16 Tensor, or a (int8, float32) tuple")

    offs = what.offsets
    payload = slab.narrow(0, *offs["payload"])
    offsets = slab.narrow(0, *offs["offsets"])
    states = slab.narrow(0, *offs["states"])
    stream_meta = slab.narrow(0, *offs["stream_meta"])
    freq_tables = slab.narrow(0, *offs["freq_tables"])
    scales = slab.narrow(0, *offs["scales"])
    layout = slab.narrow(0, *offs["layout"])

    with torch.cuda.device(dev):
        plan_hdr, sym_lut, fb_lut, wide_lut, max_wide_entries, err = _resolve_scratch(dev, what, scratch)
        _last_errors[_device_index(dev)] = err
        err.zero_()
        mod = _module(dev)
        _launch(
            mod,
            "ep_build_lut",
            1,
            544,
            0,
            layout,
            stream_meta,
            freq_tables,
            plan_hdr,
            sym_lut,
            fb_lut,
            wide_lut,
            what.freq_len,
            max_wide_entries,
        )
        if what.num_tiles > 0:
            grid = _cdiv(what.num_tiles, 8)
            smem = what.shared_bytes
            num_vectors_arg = ctypes.c_int64(what.num_vectors)
            if int8_mode:
                out_i8, out_scales = out
                _launch(
                    mod,
                    "ep_decode_int8",
                    grid,
                    256,
                    smem,
                    payload,
                    offsets,
                    states,
                    stream_meta,
                    scales,
                    plan_hdr,
                    sym_lut,
                    fb_lut,
                    wide_lut,
                    out_i8,
                    out_scales,
                    what.cols,
                    what.padded_cols,
                    num_vectors_arg,
                    what.num_tiles,
                    err,
                )
            else:
                _launch(
                    mod,
                    "ep_decode_bf16",
                    grid,
                    256,
                    smem,
                    payload,
                    offsets,
                    states,
                    stream_meta,
                    scales,
                    plan_hdr,
                    sym_lut,
                    fb_lut,
                    wide_lut,
                    out,
                    what.cols,
                    what.padded_cols,
                    num_vectors_arg,
                    what.num_tiles,
                    err,
                )
    return out


def _copy_prefix_cpu(payload: torch.Tensor, count: int) -> bytes:
    chunk = payload.narrow(0, 0, count).detach().cpu().contiguous()
    return ctypes.string_at(chunk.data_ptr(), chunk.numel())


@torch.inference_mode()
def decompress(
    payload: torch.Tensor,
    *,
    out: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compatibility shim: parse the header prefix on CPU and call :func:`decode`.

    Copies only the length prefix + JSON header to CPU (typically one 1 KiB transfer).
    Hot paths should call :func:`read` once on CPU metadata and :func:`decode` directly
    on GPU for zero CPU synchronization.
    """
    if not torch.is_tensor(payload) or payload.dtype != torch.uint8 or payload.ndim != 1:
        raise TypeError("decompress() expects a 1-D uint8 torch.Tensor")
    total = payload.numel()
    if total < _LENGTH_PREFIX_BYTES:
        raise ValueError(f"Need {_LENGTH_PREFIX_BYTES} bytes for EntroPack header length prefix, got {total}")
    probe = min(total, 1024)
    head = _copy_prefix_cpu(payload, probe)
    (header_len,) = struct.unpack_from("<Q", head, 0)
    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid EntroPack header length: {header_len}")
    stop = _LENGTH_PREFIX_BYTES + header_len
    if stop > total:
        raise ValueError(f"Need {stop} bytes for EntroPack header, got {total}")
    if stop > probe:
        head = _copy_prefix_cpu(payload, stop)
    what = read(head)
    return decode(payload, what, out=out, scratch=scratch)


@torch.inference_mode()
def pack_experts_h256(
    src: torch.Tensor,
    in_scales: torch.Tensor | None,
    down: bool | int,
    out_bank: torch.Tensor,
    out_scales: torch.Tensor,
    expert_offset: int = 0,
    *,
    scale_mul: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply H256 rotation, per-row INT8 quantization, and swizzled bank packing for ``experts.apply``.

    Uses the fast split ``ep_h256_pack_{gate,down}_{bf16,i8}`` kernels with zero CPU synchronization.

    Args:
        src: Contiguous CUDA tensor in ``bfloat16`` or ``int8``, shape ``[E * R, K]`` or ``[E, R, K]``,
            where ``(R, K) = (4096, 512)`` for gate/up (``down=False``) or ``(512, 2048)`` (``down=True``).
        in_scales: Contiguous ``float32`` row scales ``[E * R]`` or ``[E, R]`` when ``src`` is ``int8``;
            ignored (may be ``None``) when ``src`` is ``bfloat16``.
        down: ``0`` / ``False`` for gate/up, ``1`` / ``True`` for down projection.
        out_bank: Contiguous CUDA ``int8`` tensor ``[total_E, R, K]``.
        out_scales: Contiguous CUDA ``float32`` tensor ``[total_E, R]``.
        expert_offset: Starting expert index inside ``out_bank`` and ``out_scales``.
        scale_mul: Multiplier applied to ``in_scales`` in INT8 mode (``1.0`` when already halved by
            :func:`decode`, ``0.5`` when reading raw slab scales directly).
    """
    down_flag = 1 if down else 0
    rows_per_expert, cols = (512, 2048) if down_flag else (4096, 512)
    if not torch.is_tensor(src) or not src.is_cuda or not src.is_contiguous():
        raise ValueError("pack_experts_h256 src must be a contiguous CUDA tensor")
    if src.ndim == 2:
        if src.shape[1] != cols or (src.shape[0] % rows_per_expert) != 0:
            raise ValueError(
                f"pack_experts_h256 src shape {tuple(src.shape)} incompatible with (E*{rows_per_expert}, {cols})"
            )
        num_experts = src.shape[0] // rows_per_expert
    elif src.ndim == 3:
        if tuple(src.shape[1:]) != (rows_per_expert, cols):
            raise ValueError(
                f"pack_experts_h256 src shape {tuple(src.shape)} incompatible with (E, {rows_per_expert}, {cols})"
            )
        num_experts = src.shape[0]
    else:
        raise ValueError(f"pack_experts_h256 src must be 2-D or 3-D, got {src.ndim}-D")

    dev = src.device
    if src.dtype == torch.bfloat16:
        is_bf16 = True
    elif src.dtype == torch.int8:
        is_bf16 = False
        if (
            in_scales is None
            or not torch.is_tensor(in_scales)
            or not in_scales.is_cuda
            or in_scales.device != dev
            or in_scales.dtype != torch.float32
            or not in_scales.is_contiguous()
            or in_scales.numel() != num_experts * rows_per_expert
        ):
            raise ValueError(
                f"pack_experts_h256 INT8 mode requires contiguous float32 in_scales of {num_experts * rows_per_expert} elements on {dev}"
            )
    else:
        raise ValueError(f"pack_experts_h256 src must be bfloat16 or int8, got {src.dtype}")

    if (
        not torch.is_tensor(out_bank)
        or not out_bank.is_cuda
        or out_bank.device != dev
        or out_bank.dtype != torch.int8
        or out_bank.ndim != 3
        or tuple(out_bank.shape[1:]) != (rows_per_expert, cols)
        or not out_bank.is_contiguous()
    ):
        raise ValueError(
            f"out_bank must be contiguous int8[total_E, {rows_per_expert}, {cols}] on {dev}"
        )
    if (
        not torch.is_tensor(out_scales)
        or not out_scales.is_cuda
        or out_scales.device != dev
        or out_scales.dtype != torch.float32
        or tuple(out_scales.shape) != (out_bank.shape[0], rows_per_expert)
        or not out_scales.is_contiguous()
    ):
        raise ValueError(
            f"out_scales must be contiguous float32[{out_bank.shape[0]}, {rows_per_expert}] on {dev}"
        )
    offset = int(expert_offset)
    if offset < 0 or offset + num_experts > out_bank.shape[0]:
        raise ValueError(
            f"expert_offset={offset} with E={num_experts} exceeds out_bank capacity {out_bank.shape[0]}"
        )
    if num_experts == 0:
        return out_bank, out_scales

    with torch.cuda.device(dev):
        mod = _module(dev)
        if is_bf16:
            if down_flag:
                _launch(mod, "ep_h256_pack_down_bf16", num_experts * 4, 128, 0, src, out_bank, out_scales, num_experts, offset)
            else:
                _launch(mod, "ep_h256_pack_gate_bf16", num_experts * 8, 256, 0, src, out_bank, out_scales, num_experts, offset)
        else:
            flat_src = src.reshape(num_experts, rows_per_expert, cols)
            flat_s = in_scales.reshape(-1)
            slab_stride = 64 * rows_per_expert
            kernel_name = "ep_h256_pack_down_i8" if down_flag else "ep_h256_pack_gate_i8"
            grid_mul, threads = (4, 128) if down_flag else (8, 256)
            mul_arg = ctypes.c_float(float(scale_mul))
            for base in range(0, num_experts, 256):
                chunk_e = min(256, num_experts - base)
                src_chunk = flat_src.narrow(0, base, chunk_e)
                s_base = base * rows_per_expert
                s_ptrs = []
                for slot in range(4):
                    if slot * 64 < chunk_e:
                        start_s = s_base + slot * slab_stride
                        s_ptrs.append(flat_s.narrow(0, start_s, min(slab_stride, flat_s.numel() - start_s)))
                    else:
                        s_ptrs.append(None)
                _launch(
                    mod,
                    kernel_name,
                    chunk_e * grid_mul,
                    threads,
                    0,
                    src_chunk,
                    s_ptrs[0],
                    s_ptrs[1],
                    s_ptrs[2],
                    s_ptrs[3],
                    out_bank,
                    out_scales,
                    chunk_e,
                    offset + base,
                    mul_arg,
                )
    return out_bank, out_scales


def _launch_build_lut_batch(
    mod: Any,
    slabs: tuple[torch.Tensor, ...],
    whats: tuple[SlabInfo, ...],
    batch_buf: torch.Tensor,
    err: torch.Tensor,
) -> None:
    num_slabs = len(slabs)
    args: list[Any] = []
    for k in range(BATCH_SLOTS):
        if k < num_slabs:
            s, w = slabs[k], whats[k]
            offs = w.offsets
            args.extend((
                s.narrow(0, *offs["layout"]),
                s.narrow(0, *offs["stream_meta"]),
                s.narrow(0, *offs["freq_tables"]),
                w.freq_len,
            ))
        else:
            args.extend((None, None, None, 0))
    args.extend((batch_buf, num_slabs, err))
    _launch(mod, "ep_build_lut_batch", num_slabs, 544, 0, *args)


def _launch_decode_int8_batch(
    mod: Any,
    slabs: tuple[torch.Tensor, ...],
    whats: tuple[SlabInfo, ...],
    batch_buf: torch.Tensor,
    slot_offset: int,
    out_i8: torch.Tensor,
    err: torch.Tensor,
) -> None:
    num_slabs = len(slabs)
    max_tiles = max(w.num_tiles for w in whats)
    if max_tiles <= 0:
        return
    args: list[Any] = []
    for k in range(4):
        if k < num_slabs:
            s, w = slabs[k], whats[k]
            offs = w.offsets
            args.extend((
                s.narrow(0, *offs["payload"]),
                s.narrow(0, *offs["offsets"]),
                s.narrow(0, *offs["states"]),
                s.narrow(0, *offs["stream_meta"]),
                w.num_tiles,
            ))
        else:
            args.extend((None, None, None, None, 0))
    w0 = whats[0]
    args.extend((
        batch_buf,
        slot_offset,
        out_i8,
        w0.cols,
        w0.padded_cols,
        ctypes.c_int64(w0.num_vectors),
        num_slabs,
        err,
    ))
    _launch(mod, "ep_decode_int8_batch", (_cdiv(max_tiles, 8), num_slabs), 256, MAX_SHLUT_SHARED, *args)


def _fused_shared_bytes(whats: tuple[SlabInfo, ...], down: bool) -> int:
    max_pb = max((11 if w.prob_bits is None else w.prob_bits) for w in whats)
    max_fl = max(w.freq_len for w in whats)
    shlut_bytes = _aligned(NUM_STREAMS * (1 << max_pb) + max_fl * 4)
    warp_bytes = FUSED_DOWN_WARP_BYTES if down else FUSED_GATE_WARP_BYTES
    return shlut_bytes + 8 * warp_bytes


def _slab_supports_fused(w: SlabInfo) -> bool:
    return (
        w.compress_method == "lattice_rans"
        and w.freq_len <= SHLUT_MAX_FREQ_LEN
        and w.prob_bits in (None, 9, 10, 11)
        and w.num_tiles > 0
        and (w.num_tiles == 1 or _cdiv(w.num_vectors, w.num_tiles) >= w.vecs_per_row)
    )


def _launch_decode_pack_fused(
    mod: Any,
    down: bool,
    slabs: tuple[torch.Tensor, ...],
    whats: tuple[SlabInfo, ...],
    batch_buf: torch.Tensor,
    slot_offset: int,
    out_bank: torch.Tensor,
    out_scales: torch.Tensor,
    boundary_buf: torch.Tensor | None,
    bstride_rows: int,
    experts_per_slab: int,
    expert_offset: int,
    err: torch.Tensor,
) -> None:
    num_slabs = len(slabs)
    max_tiles = max(w.num_tiles for w in whats)
    if max_tiles <= 0:
        return
    args: list[Any] = []
    for k in range(4):
        if k < num_slabs:
            s, w = slabs[k], whats[k]
            offs = w.offsets
            args.extend((
                s.narrow(0, *offs["payload"]),
                s.narrow(0, *offs["offsets"]),
                s.narrow(0, *offs["states"]),
                s.narrow(0, *offs["stream_meta"]),
                s.narrow(0, *offs["scales"]),
                w.num_tiles,
            ))
        else:
            args.extend((None, None, None, None, None, 0))
    args.extend((
        batch_buf,
        slot_offset,
        out_bank,
        out_scales,
        boundary_buf,
        bstride_rows,
        experts_per_slab,
        expert_offset,
        num_slabs,
        err,
    ))
    kname = "ep_decode_pack_down_fused" if down else "ep_decode_pack_gate_fused"
    smem = _fused_shared_bytes(whats, down)
    _launch(mod, kname, (_cdiv(max_tiles, 8), num_slabs), 256, smem, *args)


def _launch_pack_boundary(
    mod: Any,
    down: bool,
    boundary_buf: torch.Tensor,
    bstride_rows: int,
    slabs: tuple[torch.Tensor, ...],
    whats: tuple[SlabInfo, ...],
    batch_buf: torch.Tensor,
    slot_offset: int,
    out_bank: torch.Tensor,
    out_scales: torch.Tensor,
    experts_per_slab: int,
    expert_offset: int,
    err: torch.Tensor,
) -> None:
    num_slabs = len(slabs)
    max_brows = max(0, max(w.num_tiles for w in whats) - 1)
    if max_brows <= 0:
        return
    args: list[Any] = [boundary_buf, bstride_rows]
    for k in range(4):
        if k < num_slabs:
            s, w = slabs[k], whats[k]
            args.extend((s.narrow(0, *w.offsets["scales"]), w.num_tiles))
        else:
            args.extend((None, 0))
    args.extend((
        batch_buf,
        slot_offset,
        out_bank,
        out_scales,
        experts_per_slab,
        expert_offset,
        num_slabs,
        err,
    ))
    kname = "ep_pack_boundary_down" if down else "ep_pack_boundary_gate"
    _launch(mod, kname, (_cdiv(max_brows, 8), num_slabs), 256, 0, *args)


@torch.inference_mode()
def decode_experts(
    gate_slabs,
    down_slabs,
    gate_whats,
    down_whats,
    *,
    use_int8_stage: bool | str = "auto",
    fused: bool | str = "auto",
    scratch: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Decode one head's EntroPack expert slabs into the H256-rotated INT8 bank for ``experts.apply``.

    With default ``use_int8_stage="auto"`` and ``fused="auto"`` on standard shlut8 <= 4.5 bpp
    slabs, runs the 5-launch fused ``rANS -> int16 H256 -> swizzled bank-pack`` path using only
    a ~19 MB L2-resident boundary buffer (eliminating the 256 MiB intermediate stage and 1.6 GB/head
    HBM traffic) with zero CPU synchronization. Pass ``fused=False`` to select the 21b batched INT8
    path; falls back cleanly to single-slab INT8 or BF16 staging for high-bitrate or non-standard slabs.
    """
    gate_slabs = tuple(gate_slabs)
    down_slabs = tuple(down_slabs)
    gate_whats = tuple(gate_whats)
    down_whats = tuple(down_whats)
    if not gate_slabs or not down_slabs:
        raise ValueError("decode_experts requires at least one gate slab and one down slab")
    if len(gate_slabs) != len(gate_whats) or len(down_slabs) != len(down_whats):
        raise ValueError("slab and SlabInfo counts must match for both gate and down")
    if not isinstance(fused, bool) and fused != "auto":
        raise ValueError(f"fused must be bool or 'auto', got {fused!r}")

    gate_counts = []
    for w in gate_whats:
        if not isinstance(w, SlabInfo) or w.cols != 512 or (w.rows % 4096) != 0:
            raise ValueError(f"Invalid gate expert slab shape: {getattr(w, 'shape', w)}")
        gate_counts.append(w.rows // 4096)
    down_counts = []
    for w in down_whats:
        if not isinstance(w, SlabInfo) or w.cols != 2048 or (w.rows % 512) != 0:
            raise ValueError(f"Invalid down expert slab shape: {getattr(w, 'shape', w)}")
        down_counts.append(w.rows // 512)

    total_experts = sum(gate_counts)
    if total_experts != sum(down_counts):
        raise ValueError(f"Gate experts ({total_experts}) != down experts ({sum(down_counts)})")

    dev = gate_slabs[0].device
    if not gate_slabs[0].is_cuda:
        raise ValueError("decode_experts requires CUDA slabs")

    all_whats = (*gate_whats, *down_whats)
    int8_stage = _resolve_int8_stage(use_int8_stage, all_whats)

    with torch.cuda.device(dev):
        work_scratch = (
            _get_scratch(dev, SCRATCH_BYTES)
            if scratch is None
            else _validate_custom_scratch(scratch, dev, SMALL_SCRATCH_BYTES)
        )
        gate_bank = torch.empty((total_experts, 4096, 512), dtype=torch.int8, device=dev)
        gate_scales = torch.empty((total_experts, 4096), dtype=torch.float32, device=dev)
        down_bank = torch.empty((total_experts, 512, 2048), dtype=torch.int8, device=dev)
        down_scales = torch.empty((total_experts, 512), dtype=torch.float32, device=dev)

        can_fuse = (
            int8_stage
            and (len(gate_slabs) <= 4 and len(down_slabs) <= 4 or len(gate_slabs) == len(down_slabs))
            and len(set(gate_counts)) == 1
            and len(set(down_counts)) == 1
            and work_scratch.numel() >= SCRATCH_BYTES
            and all(_slab_supports_fused(w) for w in all_whats)
        )
        if fused is True and not can_fuse:
            raise ValueError(
                "Requested fused=True, but slabs or options do not satisfy fused shlut8 INT8 preconditions"
            )
        use_fused = can_fuse if fused == "auto" else bool(fused)

        if use_fused:
            g_slabs = tuple(_prepare_slab(s, w) for s, w in zip(gate_slabs, gate_whats))
            d_slabs = tuple(_prepare_slab(s, w) for s, w in zip(down_slabs, down_whats))
            batch_buf = work_scratch.narrow(0, BATCH_SCRATCH_OFFSET, BATCH_SCRATCH_BYTES)
            err = work_scratch.narrow(0, ERROR_OFFSET, 4).view(torch.int32)
            _last_errors[_device_index(dev)] = err
            mod = _module(dev)

            # Single L2-resident boundary buffer (~18.9 MB for 4x64E vs 256 MiB stage_i8)
            gate_brows = max(0, max(w.num_tiles for w in gate_whats) - 1)
            down_brows = max(0, max(w.num_tiles for w in down_whats) - 1)
            max_bbytes = max(min(4, len(g_slabs)) * gate_brows * 512, min(4, len(d_slabs)) * down_brows * 2048)
            boundary_buf = torch.empty(max_bbytes, dtype=torch.int8, device=dev) if max_bbytes > 0 else None

            # The kernels take four slabs per matrix. A file with 32 experts per slab has eight: two rounds
            for n in range(0, max(len(g_slabs), len(d_slabs)), 4):
                gs, gw, ds, dw = g_slabs[n:n + 4], gate_whats[n:n + 4], d_slabs[n:n + 4], down_whats[n:n + 4]
                # The tables' launch sets its error word to 0: a later round has its own, added below
                word = err if n == 0 else work_scratch.narrow(0, ERROR_OFFSET + 16, 4).view(torch.int32)

                # 1) Build all shlut8 tables in one launch (clears word[0] = 0 internally)
                _launch_build_lut_batch(mod, (*gs, *ds), (*gw, *dw), batch_buf, word)

                # 2-3) All gate slabs fused rANS -> int16 H256 -> gate_bank + boundary rows
                # 4-5) All down slabs fused rANS -> int16 H256 -> down_bank + boundary rows
                for down, some, whats, slot, bank, scales, brows, count in (
                    (False, gs, gw, 0, gate_bank, gate_scales, gate_brows, gate_counts[0]),
                    (True, ds, dw, len(gs), down_bank, down_scales, down_brows, down_counts[0]),
                ):
                    _launch_decode_pack_fused(
                        mod, down, some, whats, batch_buf, slot,
                        bank, scales, boundary_buf, brows, count, n * count, word,
                    )
                    if brows > 0 and boundary_buf is not None:
                        _launch_pack_boundary(
                            mod, down, boundary_buf, brows, some, whats, batch_buf, slot,
                            bank, scales, count, n * count, word,
                        )
                if n:
                    err.bitwise_or_(word)
            return [gate_bank, gate_scales, down_bank, down_scales]

        can_batch = (
            int8_stage
            and len(gate_slabs) == 4
            and len(down_slabs) == 4
            and gate_counts == [64, 64, 64, 64]
            and down_counts == [64, 64, 64, 64]
            and work_scratch.numel() >= SCRATCH_BYTES
            and all(
                w.compress_method == "lattice_rans"
                and w.freq_len <= SHLUT_MAX_FREQ_LEN
                and w.prob_bits in (None, 9, 10, 11)
                for w in all_whats
            )
            and _has_batch_vram(dev)
        )

        if can_batch:
            g_slabs = tuple(_prepare_slab(s, w) for s, w in zip(gate_slabs, gate_whats))
            d_slabs = tuple(_prepare_slab(s, w) for s, w in zip(down_slabs, down_whats))
            all_slabs = (*g_slabs, *d_slabs)
            batch_buf = work_scratch.narrow(0, BATCH_SCRATCH_OFFSET, BATCH_SCRATCH_BYTES)
            err = work_scratch.narrow(0, ERROR_OFFSET, 4).view(torch.int32)
            _last_errors[_device_index(dev)] = err
            mod = _module(dev)

            # 1) Build all 8 shlut8 tables in one launch (clears err[0] = 0 internally)
            _launch_build_lut_batch(mod, all_slabs, all_whats, batch_buf, err)

            # Single transient 256 MiB INT8 stage reused across all 3 batches
            stage_i8 = torch.empty(268_435_456, dtype=torch.int8, device=dev)
            half = ctypes.c_float(0.5)

            g_scales = tuple(s.narrow(0, *w.offsets["scales"]) for s, w in zip(g_slabs, gate_whats))
            d_scales = tuple(s.narrow(0, *w.offsets["scales"]) for s, w in zip(d_slabs, down_whats))

            # 2-3) Batch 1: gate[0:2] (128E = 256 MiB)
            _launch_decode_int8_batch(mod, g_slabs[0:2], gate_whats[0:2], batch_buf, 0, stage_i8, err)
            _launch(
                mod,
                "ep_h256_pack_gate_i8",
                128 * 8,
                256,
                0,
                stage_i8,
                g_scales[0],
                g_scales[1],
                None,
                None,
                gate_bank,
                gate_scales,
                128,
                0,
                half,
            )

            # 4-5) Batch 2: gate[2:4] (128E = 256 MiB)
            _launch_decode_int8_batch(mod, g_slabs[2:4], gate_whats[2:4], batch_buf, 2, stage_i8, err)
            _launch(
                mod,
                "ep_h256_pack_gate_i8",
                128 * 8,
                256,
                0,
                stage_i8,
                g_scales[2],
                g_scales[3],
                None,
                None,
                gate_bank,
                gate_scales,
                128,
                128,
                half,
            )

            # 6-7) Batch 3: down[0:4] (256E = 256 MiB)
            _launch_decode_int8_batch(mod, d_slabs, down_whats, batch_buf, 4, stage_i8, err)
            _launch(
                mod,
                "ep_h256_pack_down_i8",
                256 * 4,
                128,
                0,
                stage_i8,
                d_scales[0],
                d_scales[1],
                d_scales[2],
                d_scales[3],
                down_bank,
                down_scales,
                256,
                0,
                half,
            )
            return [gate_bank, gate_scales, down_bank, down_scales]

        # Graceful single-slab fallback (low-VRAM 134 MiB INT8 or 268 MiB BF16 stage)
        max_elems = max(w.rows * w.cols for w in all_whats)
        max_rows = max(w.rows for w in all_whats)
        if int8_stage:
            stage_i8 = torch.empty(max_elems, dtype=torch.int8, device=dev)
            stage_scales = torch.empty(max_rows, dtype=torch.float32, device=dev)
            stage_bf16 = None
        else:
            stage_bf16 = torch.empty(max_elems, dtype=torch.bfloat16, device=dev)
            stage_i8 = None
            stage_scales = None

        for down_flag, slabs_seq, whats_seq, counts_seq, bank, scales in (
            (0, gate_slabs, gate_whats, gate_counts, gate_bank, gate_scales),
            (1, down_slabs, down_whats, down_counts, down_bank, down_scales),
        ):
            expert_offset = 0
            for slab, what, count in zip(slabs_seq, whats_seq, counts_seq):
                n_elems = what.rows * what.cols
                if int8_stage:
                    buf_i8 = stage_i8.narrow(0, 0, n_elems).view(what.rows, what.cols)
                    buf_s = stage_scales.narrow(0, 0, what.rows)
                    decode(slab, what, (buf_i8, buf_s), scratch=work_scratch)
                    pack_experts_h256(buf_i8, buf_s, down_flag, bank, scales, expert_offset=expert_offset, scale_mul=1.0)
                else:
                    buf_bf16 = stage_bf16.narrow(0, 0, n_elems).view(what.rows, what.cols)
                    decode(slab, what, buf_bf16, scratch=work_scratch)
                    pack_experts_h256(buf_bf16, None, down_flag, bank, scales, expert_offset=expert_offset)
                expert_offset += count

    return [gate_bank, gate_scales, down_bank, down_scales]
