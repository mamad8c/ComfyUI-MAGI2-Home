"""The GPU kernels around the experts: routing, residual mixing, INT8 matrix products and attention.

attn.cubin and mix.cubin are machine code for the RTX 50 cards, *.sm86.cubin for RTX 30 and 40, *.sm80.cubin for the A100, *.sm90.cubin for H100 and H200, compiled from kernels/*.cu. The others are
written in Triton (kernels/triton_src.py) and come compiled in triton.zip, for RTX 30 and 40
in triton.sm86.zip, for the A100 in triton.sm80.zip, for H100 and H200 in triton.sm90.zip: PyTorch for Windows has no Triton, and nobody has to wait for a compiler."""
import importlib.util
import json
import os
import zipfile

import torch

from .cu import Module, file_for

HERE = os.path.dirname(os.path.abspath(__file__))
_modules = {}
OLDER_READY = True                        # triton.sm86.zip passed the self-test on an RTX 4090, an RTX 4000 Ada and an A40 (chip 8.6, as RTX 30); a clip on the 4090 has the same bits. False: PyTorch compiles the Triton kernels for RTX 30 and 40, which needs Linux and gcc
cdiv = lambda a, b: -(-a // b)


def cards():
    """The cards that the kernels in use are made for. A card that is none of them gets the nearest."""
    return "RTX 50" if torch.cuda.get_device_capability()[0] >= 10 else "RTX 30 and 40"


def named():
    """The same for the report."""
    return {(8, 0): "the A100", (9, 0): "the H100 and H200"}.get(tuple(torch.cuda.get_device_capability()), cards())


def zipped():
    """The Triton kernels compiled for this card."""
    return "triton.zip" if cards() == "RTX 50" else file_for("triton.sm86.zip")


ROWS = None                               # only for tests: overrides most_rows()


def most_rows():
    """Largest number of rows for which one block of a matrix kernel works. With 256, what the compiler makes for RTX 30 and 40 is 6 to 16 times slower. The matrices give the same bits in every size; the queries of attention may differ in the last bit, because their norm is a sum of floats."""
    return ROWS or (256 if cards() == "RTX 50" else 128)


def cuda(name):
    """The compiled kernels of name.cu, loaded once."""
    if name not in _modules:
        with open(os.path.join(HERE, file_for(name + ("" if cards() == "RTX 50" else ".sm86") + ".cubin")), "rb") as f:
            _modules[name] = Module(f.read())
    return _modules[name]


def ready():
    """Whether this card takes the Triton kernels compiled, from triton.zip."""
    return OLDER_READY or cards() == "RTX 50"


class Ready:
    """A Triton kernel that was compiled before: Ready(name)[grid](the arguments, num_warps=...) as in Triton. Where ready() says no, Triton does it. One entry of triton.zip per
    set of types and fixed numbers. Two each: one for tensors that start at a multiple of 16 bytes, one for all others."""
    index = source = None

    def __init__(self, name):
        self.name, self.made = name, {}

    def __getitem__(self, grid):
        return lambda *args, num_warps=4, num_stages=3: self.launch(grid, args, num_warps, num_stages)

    def launch(self, grid, args, warps, stages):
        if not ready():
            if Ready.source is None:
                spec = importlib.util.spec_from_file_location("magi2_triton_src", os.path.join(HERE, "..", "kernels", "triton_src.py"))
                Ready.source = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(Ready.source)
            return getattr(Ready.source, self.name)[grid](*args, num_warps=warps, num_stages=stages)
        file = os.path.join(HERE, zipped())
        if Ready.index is None:
            with zipfile.ZipFile(file) as z:
                Ready.index = json.loads(z.read("index.json"))
        roles = Ready.index["roles"].get(self.name)
        if roles is None:
            raise RuntimeError(f"{os.path.basename(file)} has no kernel {self.name}. Build it with kernels/build_triton.py.")
        key, given = triton_key(self.name, roles, args, warps, stages)
        if key not in self.made:
            entry = Ready.index["kernels"].get(key)
            if entry is None:
                raise RuntimeError(f"{os.path.basename(file)} has no kernel {key}. Build it with kernels/build_triton.py.")
            with zipfile.ZipFile(file) as z:
                self.made[key] = Module(z.read(entry["file"])), entry["entry"], entry["shared"]
        module, name, shared = self.made[key]
        module(name, grid, 32 * warps, shared, *given, None, None)        # Triton adds two addresses for scratch memory, unused here


def triton_key(name, roles, args, warps, stages):
    """The entry in triton.zip for these arguments, and those that the kernel takes. Roles: p a tensor, c fixed in the code, s fixed but passed,
    i and f numbers that may change."""
    if len(roles) != len(args):
        raise TypeError(f"{name} takes {len(roles)} arguments, not {len(args)}")
    types = ".".join(str(a.dtype)[6:] for a, r in zip(args, roles) if r == "p")
    fixed = ".".join(str(int(a)) for a, r in zip(args, roles) if r in "cs")
    even = all(a.data_ptr() % 16 == 0 for a, r in zip(args, roles) if r == "p")
    given = [float(a) if r == "f" else a for a, r in zip(args, roles) if r != "c"]
    return f"{name}|{types}|{fixed}|{warps}.{stages}|{'even' if even else 'any'}", given


_route_k, _hist_k, _scatter_k, _route_tk_k, _hist_tk_k, _scatter_tk_k, _quant_in_k, _quant_blocks_k, _mm_k, _up_k, _up2_k, _down_k, _quant_k, _pack_k, _qk_k, _gates_k, _qk, _lora_in_k, _lora_out_k, _up_lora_k, _qk_lora_k = map(Ready, ["_route_k", "_hist_k", "_scatter_k", "_route_tk_k", "_hist_tk_k", "_scatter_tk_k", "_quant_in_k", "_quant_blocks_k", "_mm_k", "_up_k", "_up2_k", "_down_k", "_quant_k", "_pack_k", "_qk_k", "_gates_k", "_qk", "_lora_in_k", "_lora_out_k", "_up_lora_k", "_qk_lora_k"])


def _route_ref(src, router, bias, scale, top_k):
    """Exact PyTorch reference for route_all on CPU (matches Triton _route_k / _route_tk_k)."""
    T, H, _ = src.shape
    r = router.view(H, 256, 512)
    s = torch.sigmoid(torch.einsum("thk,hek->the", src.float(), r.float()))
    key = s + bias.float().view(H, 256)
    at = key.topk(top_k, dim=2, largest=True, sorted=True).indices
    w_sel = s.gather(2, at)
    w_sel = w_sel / w_sel.sum(dim=2, keepdim=True).clamp_min(1e-12) * float(scale)
    flat_ids = at.permute(1, 0, 2).reshape(H, -1)
    flat_wt = w_sel.permute(1, 0, 2).reshape(H, -1)
    tok_src = torch.arange(T, device=src.device, dtype=torch.int64).repeat_interleave(top_k).expand(H, -1)
    order = flat_ids.argsort(dim=1, stable=True)
    tok = tok_src.gather(1, order)
    w = flat_wt.gather(1, order)
    counts = torch.zeros((H, 256), dtype=torch.int64, device=src.device)
    counts.scatter_add_(1, flat_ids, torch.ones_like(flat_ids, dtype=torch.int64))
    return tok, w, counts


def route_all(src, router, bias, scale, top_k=8):
    """src [T, 16, 512] -> per head: tokens [top_k*T] and weights [top_k*T] grouped by expert (stable), and rows per expert [16, 256]."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 8:
        raise ValueError(f"top_k must be an integer from 1 to 8, not {top_k!r}")
    if src.device.type == "cpu":
        return _route_ref(src, router, bias, scale, top_k)
    T, H, _ = src.shape
    d, B = src.device, 32
    ids = torch.empty((H, T, top_k), dtype=torch.uint8, device=d)
    wt = torch.empty((H, T, top_k), device=d)
    if top_k == 8:
        _route_k[(cdiv(T, 16), H)](src, router, bias, ids, wt, T, H, float(scale), 16, 64, num_warps=4)
    else:
        _route_tk_k[(cdiv(T, 16), H)](src, router, bias, ids, wt, T, H, float(scale), top_k, 16, 64, num_warps=4)
    nb = cdiv(T, B)
    c = torch.empty((H, 256, nb), dtype=torch.int32, device=d)
    if top_k == 8:
        _hist_k[(nb, H)](ids, c, T, nb, B, num_warps=4)
    else:
        _hist_tk_k[(nb, H)](ids, c, T, nb, top_k, B, num_warps=4)
    flat = c.view(H, -1)
    off = flat.cumsum(1, dtype=torch.int32).sub_(flat)
    counts = c.sum(2)
    tok = torch.empty((H, T * top_k), dtype=torch.int64, device=d)
    w = torch.empty((H, T * top_k), device=d)
    if top_k == 8:
        _scatter_k[(nb, H)](ids, wt, off, tok, w, T, nb, B, num_warps=4)
    else:
        _scatter_tk_k[(nb, H)](ids, wt, off, tok, w, T, nb, top_k, B, num_warps=4)
    return tok, w, counts


def mix(s, last=None, nxt=None, sizes=None, first=None):
    """last = (branch result, post, res) to add to the streams s, in place. nxt = (proj [kinds, 24, 4D], bias) of the next
    branch, in 32 bits: returns its input x and its (post, res). The weights are rounded to BF16 as in the reference and
    must be right before that, because they multiply the whole state.
    first = (result, post, res) of an earlier branch that is not in s yet. With `last` both are added. Without it s is only
    read: x is what it would be with `first` added, and `first` stays to be added later. That saves writing s once a layer."""
    T, D = len(s), s.shape[1] // 4
    e = torch.empty(0)
    out, post, res = last or (e, e, e)
    out0, post0, res0 = first or (e, e, e)
    proj, bias = nxt or (e, e)
    x = post2 = res2 = e
    if nxt:
        x, post2, res2 = s.new_empty((T, D)), s.new_empty((T, 4)), s.new_empty((T, 16))
    mod, start = cuda("mix"), 0
    name = "mix_peek" if first and not last else ("mix_first_" if first else "mix_") + ("both" if last and nxt else "in" if nxt else "out")
    for kind, n in enumerate(sizes if nxt and len(proj) > 1 else [T]):
        if n:
            at = lambda a: a[start:start + n] if a.numel() else a
            mod(name, -(-n // (8 * MIX_ROWS)), 256, 49152 if nxt else 0, at(out0), at(post0), at(res0), at(s), at(out), at(post), at(res), proj[kind] if nxt else e, bias, at(x), at(post2), at(res2), n, D)
        start += n
    return x, post2, res2


MIX_ROWS = 1  # rows per warp, RW in mix.cu


def quant_in(x, norm=None, sizes=None):
    T, D = x.shape
    xq, sx = torch.empty((T, D), dtype=torch.int8, device=x.device), torch.empty(T, device=x.device)
    if T:
        V, VA = (sizes[0], sizes[0] + sizes[1]) if sizes else (0, 0)
        _quant_in_k[(T,)](x, norm if norm is not None else sx, xq, sx, V, VA, D, norm is not None,
                          norm is not None and len(norm) > 1, num_warps=8)
    return xq, sx


def quant_blocks(x, G=1024):
    """Rotation and INT8 with one scale per token and G features (256 to 2048): for inputs made of heads of very different sizes."""
    T, D = x.shape
    xq, sx = torch.empty((T, D), dtype=torch.int8, device=x.device), torch.empty((T, D // G), device=x.device)
    if T:
        _quant_blocks_k[(T,)](x, xq, sx, D, G, num_warps=8)
    return xq, sx


def mm8(xq, sx, w, sw, out=None, warps=8, stages=3, band=16, bm=128, bn=128, dst=None, bk=64):
    """xq [T, K] INT8 @ w [N, K].T -> BF16 [T, N], added to `out` or written to `dst` or to new memory. sx: [T] or [T, groups]."""
    T, N, add, bm = len(xq), len(w), out is not None, min(bm, most_rows())
    out = out if add else dst if dst is not None else torch.empty((T, N), dtype=torch.bfloat16, device=xq.device)
    if T:
        nr = cdiv(T, bm)
        _mm_k[(nr * (N // bn),)](xq, sx, w, sw, out, T, N, nr, band, xq.shape[1], xq.shape[1] // (sx.shape[1] if sx.ndim > 1 else 1), add, bm, bn, bk, num_warps=warps, num_stages=stages)
    return out


def lora_in(x, a, norm=None):
    """x [T, K] BF16 @ a [R, K].T -> [T, R] in 32 bits, R a multiple of 32. norm [K]: x still needs its RMS norm and these weights."""
    (T, K), R = x.shape, len(a)
    if x.device.type == "cpu":                                       # without a card, for the tests
        y = x.float() if norm is None else x.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-6) * norm.float()
        return y @ a.float().T
    h = torch.empty((T, R), device=x.device)
    if T:
        _lora_in_k[(cdiv(T, 64) * (R // 32),)](x, h if norm is None else norm, a, h, T, R, x.stride(0) if T > 1 else K, K, norm is not None, 64, 64, num_warps=4)
    return h


def lora_out(h, b, out):
    """out [T, N] BF16 += h [T, R] @ b [N, R].T, in place."""
    T, N = out.shape
    if out.device.type == "cpu":
        return out.add_((h @ b.float().T).to(out.dtype))
    if T:
        _lora_out_k[(cdiv(T, 128) * (N // 128),)](h, b, out, T, N, h.shape[1], out.stride(0) if T > 1 else N, 128, 128, num_warps=8)
    return out


def gated_up_lora(xq, sx, w, sw, lora=None, after=None):
    """gated_up with what a LoRA adds before the SwiGLU, lora = (h, b), and with after = a, the LoRA of the next matrix, also a(the result) [T, R], else None."""
    (T, K), N, d = xq.shape, len(w), xq.device
    blocks, (h, b) = N // 512, lora or (sx, sx)
    hid, sh, low = torch.empty((T, N // 2), dtype=torch.int8, device=d), torch.empty((T, blocks), device=d), None if after is None else torch.empty((T, len(after)), device=d)
    band, step = min((8 if cards() == "RTX 50" else 4) if N > 16384 else blocks, blocks), T if N <= 16384 else 16384      # the shares of the blocks take 8 KB per token in the large matrices
    if lora is None:
        b = w[:0].bfloat16()
    for i in range(0, T, step):
        sl = slice(i, i + step)
        n = len(xq[sl])
        part = torch.empty((n, blocks, 0 if after is None else len(after)), device=d)
        _up_lora_k[(cdiv(n, 64) * blocks,)](xq[sl], sx[sl], w, sw, hid[sl], sh[sl], h[sl], b, b if after is None else after, part, n, cdiv(n, 64), h.shape[1] if lora else 0, part.shape[2], N, K, 64, 64, band, num_warps=8)
        if after is not None:
            low[sl] = part.sum(1)
    return (hid, sh), low


def gated_up(xq, sx, w, sw, warps=8, stages=3, bm=64, bk=64, band=None):
    (T, K), N = xq.shape, len(w)
    hid, sh = torch.empty((T, N // 2), dtype=torch.int8, device=xq.device), torch.empty((T, N // 512), device=xq.device)
    nr = cdiv(T, bm)
    if band is None:                              # the large matrices (200 MB) do not fit in the card's cache: all tokens meet `band` * 256 outputs before the next ones
        band = (8 if cards() == "RTX 50" else 4) if N > 16384 and T > 2048 else 0
    if band:
        _up2_k[(nr * (N // 512),)](xq, sx, w, sw, hid, sh, T, nr, N, K, bm, bk, min(band, N // 512), num_warps=warps, num_stages=stages)
    else:
        _up_k[(nr * (N // 512),)](xq, sx, w, sw, hid, sh, T, nr, N, K, bm, bk, num_warps=warps, num_stages=stages)
    return hid, sh


def down(a, wa, sa, b=None, wb=None, sb=None, out=None, warps=8, stages=3, bm=128, bn=None, bk=64):
    bn = bn or most_rows() // 2
    (ha, sha), (hb, shb) = a, b or a
    (T, K), N = ha.shape, len(wa)
    out = out if out is not None else torch.empty((T, N), dtype=torch.bfloat16, device=ha.device)
    _down_k[(cdiv(T, bm) * (N // bn),)](ha, sha, wa, sa, hb, shb, wb if b else wa, sb if b else sa, out, T, N, K, b is not None, bm, bn, bk,
                                               num_warps=warps, num_stages=stages)
    return out


def quantise(x, mode):
    H, T, _ = x.shape
    n = cdiv(T, 128)
    q = torch.empty((H, n * 128, 128), dtype=torch.int8, device=x.device)
    s = torch.empty((H, n * (128 if mode != 1 else 1)), device=x.device)
    _quant_k[(n, H)](x, q, s, T, mode, num_warps=8)
    return q, s


def pack(x, values):
    G, T, _ = x.shape
    n = cdiv(T, 128)
    q = torch.empty((G, n, 128, 128), dtype=torch.int8, device=x.device)
    s = x.abs().amax(1).float().clamp_(min=1e-30).div_(127) if values else torch.empty((G, n), device=x.device)
    _pack_k[(n, G)](x, q, s, s, T, n, values, num_warps=8)
    return q, s


def attend8(packed, sinks, T, gate=None):
    """packed = (q, sq, k, sk, v, sv) in INT8 -> [H, T, 128] BF16, or [T, H*128] times sigmoid(gate [T, H])."""
    H, G = len(packed[0]), len(packed[2])
    out = torch.empty((T, H * 128) if gate is not None else (H, T, 128), dtype=torch.bfloat16, device=sinks.device)
    kernel, threads, shared = ("attend", 256, 100160) if cards() == "RTX 50" else ("attend2", 512, 99840)      # the same bits
    cuda("attn")(kernel, H * cdiv(T, 128), threads, shared, *packed, sinks, gate if gate is not None else torch.empty(0), out, T, H, H // G)
    return out


def attention8(q, k, v, sinks, gate=None):
    """q [H, T, 128], k and v [G, T, 128] BF16, sinks [H]."""
    return attend8((*quantise(q, 0), *pack(k, False), *pack(v, True)), sinks, q.shape[1], gate)


def gates(x, p, out):
    """Logits of the 64 output gates of attention. p = linear_g * norm weights."""
    if len(x):
        _gates_k[(cdiv(len(x), 32),)](x, p, out, len(x), x.shape[1], 32, 64, num_warps=4)
    return out


def qkv8(xq, sx, w, sw, q_norm, k_norm, rope, warps=8, stages=3, bm=256, lora=None):
    """Quantised queries, keys and values straight from the quantised input: what attn.cu takes. lora = (h, b): what it adds is h @ b.T."""
    if lora:
        return *queries8(xq, sx, w, sw, q_norm, rope, lora), *keys8(xq, sx, w, sw, k_norm, rope, lora), *pack(values16(xq, sx, w, sw, lora).view(len(xq), 8, 128).transpose(0, 1).contiguous(), True)
    (T, K), d = xq.shape, xq.device
    bm = min(bm, most_rows())
    n, nr = cdiv(T, 128), cdiv(T, bm)
    q, sq = torch.empty((64, n * 128, 128), dtype=torch.int8, device=d), torch.empty((64, n * 128), device=d)
    k, sk = torch.empty((8, n, 128, 128), dtype=torch.int8, device=d), torch.empty((8, n), device=d)
    _qk_k[(nr * 64,)](xq, sx, w, sw, q_norm, rope, q, sq, T, n, 64, False, K, 16, bm, 64, num_warps=warps, num_stages=stages)
    _qk_k[(n * 8,)](xq, sx, w[8192:], sw[8192:], k_norm, rope, k, sk, T, n, 8, True, K, 8, 128, 64, num_warps=8, num_stages=stages)
    v = mm8(xq, sx, w[9216:], sw[9216:]).view(T, 8, 128).transpose(0, 1).contiguous()
    return q, sq, k, sk, *pack(v, True)


def values16(xq, sx, w, sw, lora=None):
    """The values, [T, 1024] BF16."""
    v = mm8(xq, sx, w[9216:], sw[9216:])
    return lora_out(lora[0], lora[1][9216:], v) if lora else v


def queries8(xq, sx, w, sw, q_norm, rope, lora=None):
    """The queries of qkv8 for some of the tokens."""
    (T, K), d, bm = xq.shape, xq.device, min(256, most_rows())
    n, nr = cdiv(T, 128), cdiv(T, bm)
    q, sq = torch.empty((64, n * 128, 128), dtype=torch.int8, device=d), torch.empty((64, n * 128), device=d)
    if lora:
        _qk_lora_k[(nr * 64,)](xq, sx, w, sw, q_norm, rope, q, sq, *lora, T, n, lora[0].shape[1], 64, False, K, 16, bm, 64, num_warps=8, num_stages=3)
    else:
        _qk_k[(nr * 64,)](xq, sx, w, sw, q_norm, rope, q, sq, T, n, 64, False, K, 16, bm, 64, num_warps=8, num_stages=3)
    return q, sq


def keys8(xq, sx, w, sw, k_norm, rope, lora=None):
    """The keys of qkv8 for some of the tokens, from a multiple of 128 on."""
    (T, K), d = xq.shape, xq.device
    n = cdiv(T, 128)
    k, sk = torch.empty((8, n, 128, 128), dtype=torch.int8, device=d), torch.empty((8, n), device=d)
    if lora:
        _qk_lora_k[(n * 8,)](xq, sx, w[8192:], sw[8192:], k_norm, rope, k, sk, lora[0], lora[1][8192:], T, n, lora[0].shape[1], 8, True, K, 8, 128, 64, num_warps=8, num_stages=3)
    else:
        _qk_k[(n * 8,)](xq, sx, w[8192:], sw[8192:], k_norm, rope, k, sk, T, n, 8, True, K, 8, 128, 64, num_warps=8, num_stages=3)
    return k, sk


def attend_part(q, sq, k, sk, v, sv, sinks, T, gate, whole=False):
    """attend8 for the queries of some tokens, with the keys and values of all T. gate [tokens, 64] -> [tokens, 64 * 128].
    whole: exactly the bits that attend8 gives these tokens. Without it, RTX 50 takes a faster kernel for pieces, which rounds its sums in another way."""
    rows, H, G = len(gate), len(q), len(k)
    out = torch.empty((rows, H * 128), dtype=torch.bfloat16, device=q.device)
    given = q, sq, k, sk, v, sv, sinks, gate, out, T, H, H // G, rows
    if cards() != "RTX 50":
        cuda("part")("attend2", H * cdiv(rows, 128), 512, 99840, *given)
    elif whole:
        cuda("part")("attend", H * cdiv(rows, 128), 256, 100160, *given)
    else:
        cuda("part512")("attend_512", (cdiv(rows, 128) * (H // G), G), 512, 100160, *given)
    return out


def norm_rope(raw, offset, heads, w, rope, out, start):
    """Heads [offset, offset + heads*128) of raw [n, stride]: normalise, rotate by position, write to out [heads, T, 128].
    rope [T, 96] holds sines, then cosines: only the first 96 features of a head turn."""
    if len(raw):
        T = out.shape[1]
        _qk[(len(raw),)](raw, w, rope[start:start + len(raw)], out[:, start:], T, raw.shape[1], heads, 128, offset, rope.shape[1],
                         num_warps=8 if heads > 8 else 4)
