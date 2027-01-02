"""Clips in pieces without a card: every layer runs on tensors without data, so wrong shapes, missing kernels and a wrong memory formula show. The bits are compared on a card, see card_check.py."""
import contextlib
import json
import sys
import weakref
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
torch.cuda.get_device_capability = lambda *a: (12, 0)
from engine import experts, files, kernels as k, model as M, nearby, parts as P, settings as S
from engine.layout import LAYERS, STREAMS, WIDTH

META = torch.device("meta")
READY = json.loads(zipfile.ZipFile(HERE / "engine/triton.zip").read("index.json"))


def launch(self, grid, args, warps, stages):
    key = k.triton_key(self.name, READY["roles"][self.name], args, warps, stages)[0].rsplit("|", 1)[0]
    assert key + "|any" in READY["kernels"] and key + "|even" in READY["kernels"], f"triton.zip has no {key}"


class Count(TorchDispatchMode):
    """Bytes of all tensors without data that exist at once."""
    def __init__(self):
        super().__init__()
        self.now, self.most, self.seen = 0, 0, set()

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if torch.is_tensor(t) and t.device == META and t.untyped_storage()._cdata not in self.seen:
                storage = t.untyped_storage()
                key, n = storage._cdata, storage.nbytes()
                self.seen.add(key)
                self.now += n
                self.most = max(self.most, self.now)
                weakref.finalize(storage, self.gone, key, n)
        return out

    def gone(self, key, n):
        self.seen.discard(key)
        self.now -= n


def copy(self, to, source):
    assert to.shape == source.shape
    self.copied += to.nbytes


def clip(tokens):
    video = (tokens - 428) // 920 * 920
    sizes = [video, 300, 128]
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=META)
    return NS(T=sum(sizes), V=video, A=300, S=video, sizes=sizes, grid=(video // 920, 23, 40), refs=[None, None], frames={}, text=empty(128, STREAMS * WIDTH, dtype=torch.bfloat16), rope=empty(sum(sizes), 96), sparse=None, soft=0.,
              video=empty(48, video // 920, 23, 40), audio=empty(300, 64))


def one_step(tokens, piece=0, waiting=0, trouble=None, dress=None):
    """(GB beside the trunk, bytes copied, the Parts). dress(layers, clip) gives them more before the step."""
    shapes = json.loads((HERE / "kernels/trunk_shapes.json").read_text())
    file = NS(tensor=lambda key: torch.empty(shapes[key][1], dtype=files.TYPES[shapes[key][0]], device=META))
    with Count() as count:
        parts = P.Parts(piece, waiting, META, lambda size: NS(data=torch.empty(size, dtype=torch.uint8), size=size, close=lambda: None)) if piece else None
        if trouble:
            parts.trouble = trouble
        m = object.__new__(M.Model)
        m.loras, m.device, m.text, m.energy, m.shuttle, m.parts = {}, META, {}, {}, None, parts
        m.embed = {n: tuple(file.tensor(f"pre_adapter.{n}_embedder.{x}") for x in ("weight", "bias")) for n in ("video", "audio")}
        m.final = [file.tensor(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
        m.layers, c = {i: M.Layer(file, i, META) for i in range(LAYERS)}, clip(tokens)
        if dress:
            dress(m.layers, c)
        before, seen, ticks = count.now, [], []
        bank = lambda key: dict(data=None, where=None, level=None, side=None)
        (video, audio, *second), = m.step([c], [(c.video, c.audio, *([c.audio] if dress else []))], 1., 1., NS(saw=lambda layer, e: seen.append((layer, e.shape))), NS(get=bank, release=lambda: None), lambda: ticks.append(1))
        assert video.shape == c.video.shape and audio.shape == c.audio.shape and [x.shape for x in second] == [audio.shape] * bool(dress) and len(ticks) == LAYERS and seen == [(i, (16, 3, 256)) for i in range(36)]
        return (count.most - before) / 1e9, parts.copied if parts else 0, parts


nothing = lambda *a, **kw: None
k.Ready.launch, k.cuda, experts._module, P.Parts.copy = launch, lambda name: nothing, lambda device: nothing, copy
torch.cuda.device, torch.cuda.empty_cache, torch.cuda.synchronize = (lambda *a: contextlib.nullcontext()), nothing, nothing
torch.cuda.get_device_properties = lambda *a: NS(name="Fake", multi_processor_count=170)
experts.decode_planes = lambda *a: [torch.empty(s, dtype=t, device=META) for s, t in (((256, 4096, 512), torch.int8), ((256, 4096), torch.float32), ((256, 512, 2048), torch.int8), ((256, 512), torch.float32))]

whole, _, _ = one_step(31000)
assert abs(whole - S.work_gb(31000)) < .3, whole
for tokens, piece, waiting in ((31000, 8192, 0), (31000, 8192, 16384), (31000, 4096, 31000), (120000, 43008, 0), (120000, 16384, 120000)):
    gb, copied, parts = one_step(tokens, piece, waiting)
    formula = S.parts_gb(tokens, piece, waiting)
    assert -.6 < formula - gb < .8, (tokens, piece, waiting, gb, formula)
    assert (copied > 0) == (waiting > 0)
    print(f"{tokens:,} tokens in pieces of {piece:,}, {waiting:,} wait: {gb:.2f} GB, by the formula {formula:.2f}")

# attention over nearby seconds, whole and in pieces: right shapes in every layer, hardly more memory
make = clip
clip = lambda tokens: nearby.give(make(tokens), nearby.Choice(4., whole=0.), 12.5)
for tokens, piece, waiting in ((31000, 0, 0), (120000, 16384, 120000)):
    calls = []
    near = nearby.attend
    nearby.attend = lambda *a: (calls.append(1), near(*a))[1]
    gb, _, _ = one_step(tokens, piece, waiting)
    nearby.attend = near
    assert len(calls) == LAYERS * (k.cdiv(tokens, piece) if piece else 1), len(calls)
    assert gb < (S.parts_gb(tokens, piece, waiting) + .8 if piece else whole + .3), gb
    print(f"{tokens:,} tokens{f' in pieces of {piece:,}' if piece else ''}, nearby seconds only: {gb:.2f} GB")
clip = make

# the card's memory runs out: only that piece again, and after the second time the streams of the last piece wait in RAM
failed = []
def trouble(layer, tries):
    if layer == 5 and len(failed) < 2:
        failed.append(tries)
        raise torch.cuda.OutOfMemoryError("on purpose")
_, copied, parts = one_step(31000, 8192, 0, trouble)
assert failed == [0, 1] and parts.repeated == 2 and parts.waiting == 8192 and len(parts.rooms) == 1 and copied, (failed, parts.repeated, parts.waiting)
parts.close()
assert parts.ram_bytes == 0
def always(layer, tries): raise torch.cuda.OutOfMemoryError("on purpose")
try:
    one_step(31000, 8192, 0, always)
    raise SystemExit("an error that never ends must be reported")
except torch.cuda.OutOfMemoryError:
    pass
print("pieces: OK")

# a second sound beside the picture: only kernels that the files of all cards have, in layers with a matrix for each kind of token and with one for all, with and without LoRAs of the clip, and hardly more memory
from engine import lora as L, second_sound
MATRICES = {"attention.linear_qkv": "qkv", "attention.linear_proj": "proj", "mlp.split_linear": "split", "mlp.merge_linear": "merge"}
def some_lora(f, rank, kinds):
    """For every matrix of this layer. kinds: 1, one A and B for all tokens, or 3."""
    there = {name: getattr(f, x) for name, x in MATRICES.items() if hasattr(f, x)}
    for prefix, pair in zip(("mlp.shared_", "mlp.modality_") if f.moe else ("mlp.",), f.ffn):
        there |= {prefix + "gate_up_proj": pair[0], prefix + "down_proj": pair[1]}
    new = lambda *shape: torch.empty(shape, dtype=torch.bfloat16, device=META)
    return {name: L.Lora([(new(rank, m(j)[0].shape[1]), new(m(j)[0].shape[0], rank)) for j in range(max(kinds, m.mods))]) for name, m in there.items()}
def dressed(usual, own):
    def dress(layers, c):
        for f in layers.values():
            f.lora = some_lora(f, *usual) if usual else {}
        c.second = second_sound.Second(c, {i: some_lora(f, own, 1) for i, f in layers.items()} if own else {})
    return dress
for name, chip in (("triton.zip", (12, 0)), ("triton.sm86.zip", (8, 6)), ("triton.sm80.zip", (8, 0)), ("triton.sm90.zip", (9, 0))):
    READY, torch.cuda.get_device_capability = json.loads(zipfile.ZipFile(HERE / "engine" / name).read("index.json")), lambda *a: chip
    for usual, own in ((None, 0), (None, 32), ((32, 1), 32), ((64, 3), 32)):
        for tokens, piece, waiting in ((31000, 0, 0), (31000, 8192, 16384)):
            gb = one_step(tokens, piece, waiting, dress=dressed(usual, own))[0]
            beside = gb - (S.parts_gb(tokens, piece, waiting) if piece else whole)
            print(f"{name}, {tokens:,} tokens{f' in pieces of {piece:,}' if piece else ''}, LoRA of the clip {usual}, of the second sound {own}: {beside:+.2f} GB")
READY, torch.cuda.get_device_capability = json.loads(zipfile.ZipFile(HERE / "engine/triton.zip").read("index.json")), lambda *a: (12, 0)
print("a second sound: OK")

# ---- Mamad-Attn in pieces: what happens when it cannot go on
from engine import mamad, mamad05, mamad_check, sparse
levels, calls, version = [1., .9, .7, 0.], [], "0.6"
def give(c, full_layers=(0, 1, 38, 39)):
    c.sparse = sparse.Sparse(sparse.Choice("mamad", version=version, first=1, full_layers=full_layers), levels, 7., c.rope, sum(c.sizes[1:]))
    c.sparse.error = .04                                                 # checked already
    return c
make, real = clip, mamad.run_ranges
clip = lambda tokens: give(make(tokens))
stub = lambda *shape, dtype=torch.int8: torch.empty(shape, dtype=dtype, device=META)
P.moved = lambda kept, device: kept                                       # tensors without data cannot go to RAM and back
mamad.value_matrix = lambda *a: stub(8, 128, 128)
mamad.pack_keys = lambda key, norm: (stub(8, 8, 128), stub(8, dtype=torch.float32))
mamad.pack_values = lambda v: (stub(8, 8, 128), stub(8, dtype=torch.float32))
mamad.value_sizes = lambda *a: stub(8, 8, dtype=torch.float32)
mamad.exact_rows = lambda *a: []
found = []
def ranges(fail):
    def run(safe, packed, sinks, T, V, gate, read, chosen, kept, level, take, first=0, rows=0, exact=None):
        calls.append(1)
        packed.clear()
        assert gate.shape == (T, 64) and first == 1024                   # 920 tokens in a latent frame
        fail(len(calls), take)
        take(torch.empty((T, 8192), dtype=torch.bfloat16, device=META))
        return torch.full((64,), .05)
    return run
def look(fail):
    calls.clear()
    keep = sparse.Sparse.report
    sparse.Sparse.report = lambda self, on: (found.append(self), keep(self, on))
    mamad.run_ranges = mamad05.run_ranges = ranges(fail)
    _, _, parts = one_step(31000, 8192)
    sparse.Sparse.report = keep
    return found.pop()
s = look(lambda n, take: None)
assert len(calls) == 36 and len(s.shares) == 36 and not s.notes and not s.full and not s.broken, (len(calls), s.notes)
usual, give.__defaults__ = give.__defaults__, ((),)                        # 0.7 computes all 40 layers, but not in pieces
version = "0.7"                                                           # computes only whole clips: 0.5 does it, and one line says so
old, mamad_check.exact_rows, mamad_check.judge = (mamad_check.exact_rows, mamad_check.judge), lambda *a: 1, lambda layer, c, want, have: setattr(c.sparse, "error", .04)
for name in ("value_matrix", "pack_keys", "pack_values", "value_sizes", "exact_rows"):
    setattr(mamad05, name, getattr(mamad, name))
s = look(lambda n, take: None)
assert len(calls) == 36 and len(s.shares) == 36 and not s.full and not s.broken and s.choice.version == "0.5" and s.error == .04 and len(s.notes) == 1 and "0.5 instead of 0.7, because this clip is computed in pieces" in s.notes[0], (len(calls), s.notes)
mamad_check.exact_rows, mamad_check.judge = old
version, give.__defaults__ = "0.6", usual

def full_card(n, take):
    if n == 4:
        raise torch.cuda.OutOfMemoryError("on purpose")
s = look(full_card)                                                      # only this layer gets full attention
assert len(calls) == 36 and len(s.shares) == 35 and s.full == 1 and s.failed == 0 and not s.broken and len(s.notes) == 1 and "no room" in s.notes[0], (len(calls), s.full, s.notes)

def wrong(n, take):
    raise mamad_check.WrongResult("error 55% in layer 2")
mamad_check.machine = sparse.machine = lambda: "a card"
s = look(wrong)                                                          # the rest of the clip gets it
assert len(calls) == 1 and not s.shares and s.failed == 36 and s.broken and not s.kept and "wrong result" in s.notes[0], (len(calls), s.failed, s.notes)
def broken(n, take):
    if n == 10:
        raise RuntimeError("CUDA error")
s = look(broken)
assert len(calls) == 10 and len(s.shares) == 9 and s.failed == 27 and s.broken and "failed in step 1, layer 11" in s.notes[0], (len(calls), s.failed, s.notes)

# the check itself, with numbers: right, wrong, not a number
one = NS(sparse=sparse.Sparse(sparse.Choice("mamad", version="0.6", first=1), levels, 7., torch.zeros(8, 96), 2))
want = torch.randn(256, 8192)
mamad_check.judge(NS(i=2), one, want, (want * 1.05).bfloat16())
assert .04 < one.sparse.error < .06 and "checked on this card: 5.0% error" in one.sparse.notes[-1], one.sparse.notes
for bad in (want * 1.5, want * float("nan")):
    try:
        mamad_check.judge(NS(i=2), one, want, bad)
        raise SystemExit("a wrong result must be found")
    except mamad_check.WrongResult:
        pass
T, V, h8 = 300, 256, torch.Generator().manual_seed(1)
q, key, v, gate, sinks = torch.randint(-127, 128, (64, 384, 128), dtype=torch.int8, generator=h8), torch.randn(8, T, 128, generator=h8), torch.randn(8, T, 128, generator=h8), torch.randn(T, 64, generator=h8), torch.randn(64, 1, generator=h8)
sq, rows = torch.full((64, 384), .01), torch.arange(0, 256, 5)
got = mamad_check.exact_rows(q, sq, key, v, sinks, gate, rows)
h, r = 37, 11
turn = mamad._against_outliers(q.device)
assert torch.allclose(turn @ turn.T, torch.eye(128), atol=1e-5)
weights = torch.cat([key[4] @ (turn @ (q[h, rows[r]] * .01)) / 128 ** .5, sinks[h]]).softmax(0)[:-1]           # q is stored turned: turned back, it meets the keys as they are
assert torch.allclose(got[r, h * 128:h * 128 + 128], weights @ v[4] * torch.sigmoid(gate[rows[r], h]), atol=1e-5)

# run_ranges(): smaller ranges where the card has no room, and every block exactly once
V, T = 342000 // 128 * 128, 343785
names = {n: torch.zeros(1) for n in "K V Kb Vb Sk Skb Bias Size SizeG Sink".split()}
n = -(-T // 128)
blocks, tried = [], []
swap = dict(_directions=lambda kept, *a: vars(kept).update(R=0, look=0), _tables=lambda *a: dict(t=mamad._struct(mamad.Tables, **names, T=T, Tn=n * 128, Vn=V, G=V // 32, n=n, nb=V // 128), q=0, sq=0, vs=0, mu=0),
            _queries=lambda *a: [torch.zeros(64, n * 128, dtype=torch.int32)] + [x for per in (1, 4) for x in (torch.zeros(1, 1, 1, dtype=torch.int8).expand(64, 24576 * per, 128), torch.zeros(1, 1).expand(64, 24576 * per), torch.zeros(1, 1).expand(64, V // 128 * per), 24576 * per)],
            _thresholds=lambda *a: (0, 0), card=lambda: 40, _choose=lambda *a: None, _exact=lambda tab, order, gate, out, first: blocks.extend((first, "rest")),
            _lists=lambda tt, d, room, groom: NS(room=1e9, groom=1e9, keep=dict(KCount=torch.ones(8, 4), Next=torch.zeros(2))), _marks=lambda *a: None,
            _go=lambda file, name, grid, threads, memory, tt, *a: a[-1] == 0 and blocks.append(tt.nb))
old = {k_: getattr(mamad, k_) for k_ in swap}
for k_, f in swap.items():
    setattr(mamad, k_, f)
def fits(limit):
    def safe(work):
        before = len(blocks)
        out = work()
        if len(blocks) > before and blocks[-1] != "rest" and blocks[-1] * 128 > limit:
            tried.append(blocks.pop())
            raise torch.cuda.OutOfMemoryError("on purpose")
        return out
    return safe
kept, half = NS(), torch.full((64,), .05)
empty_, torch.empty = torch.empty, lambda *a, **kw: empty_(1).expand(1) if a and a[0] == (T, 8192) else empty_(*a, **kw)
for limit, least in ((1e9, 4), (30000, 12)):
    blocks.clear()
    real(fits(limit), [0, 0, 0, 0], 0, T, V, torch.zeros(1), half, half, kept, .9, lambda out: blocks.append("taken"), 3712)
    assert blocks[-3:] == [3712, "rest", "taken"] and sum(blocks[:-3]) == V // 128 and len(blocks) - 3 >= least, blocks
assert tried and kept.step <= 30000
count = len(tried)
blocks.clear()
real(fits(30000), [0, 0, 0, 0], 0, T, V, torch.zeros(1), half, half, kept, .9, lambda out: None)
assert len(tried) == count                                               # the next step begins with what had room
try:
    real(fits(100), [0, 0, 0, 0], 0, T, V, torch.zeros(1), half, half, kept, .9, lambda out: None)
    raise SystemExit("an error that never ends must be reported")
except torch.cuda.OutOfMemoryError:
    pass
torch.empty = empty_
print("Mamad-Attn in pieces: OK")
