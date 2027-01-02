"""The refiner with small made-up weights: against the plain formula with a mask, in pieces, packed and unpacked, frames, several clips. Without a card.
python tests/test_refiner.py [COMFYUI]          with ComfyUI's folder also the node"""
import os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch, torch.nn.functional as F
from safetensors.torch import save_file
from engine import refiner as R

# ---- sizes
assert R.larger(896, 512) == (1920, 1088) and R.larger(512, 896) == (1088, 1920) and R.larger(640, 368, True) == (1280, 736)
for w, h in ((640, 368), (1280, 720), (768, 768), (400, 304)):
    a, b = R.larger(w, h); assert a % 16 == b % 16 == 0 and abs(a / w - 2.125) < .05 and abs(b / h - 2.125) < .05, (w, h, a, b)
for w, h, two, four in ((896, 512, (2560, 1440), (3840, 2160)), (512, 896, (1440, 2560), (2160, 3840)), (1280, 720, (2560, 1440), (3840, 2160)), (768, 768, (1440, 1440), (2160, 2160)), (1280, 544, (2560, 1088), (3840, 1632))):
    assert (R.sized(w, h, "2560 x 1440"), R.sized(w, h, "3840 x 2160")) == (two, four), (w, h, R.sized(w, h, "2560 x 1440"), R.sized(w, h, "3840 x 2160"))
assert R.sized(896, 512) == (1920, 1088) and R.sized(896, 512, "2 times") == (1792, 1024) and R.sized(896, 512, "same size") == (896, 512)
keep, add = R.levels(); assert abs(keep - .839) < .001 and abs(add - .544) < .001, (keep, add)
assert R.levels(999)[0] == 0
x = torch.randn(48, 5, 8, 14); big = R.start(x, 480, 272, 7); assert big.shape == (48, 9, 17, 30) and torch.equal(big, R.start(x, 480, 272, 7)) and not torch.equal(big, R.start(x, 480, 272, 8))
assert torch.allclose(R.start(x, 480, 272, 7, 1)[:, ::8, ::16, ::29], x[:, ::4, ::7, ::13], atol=.2)
split = lambda text, add_special_tokens: {"input_ids": [text]}
assert R.words(split, "A cat 猫咪 runs") == ["A cat ", "猫", "咪", " runs"] and R.words(split, "") == [" "]

# ---- a small model
R.LAYERS, R.WIDTH, R.HEADS, R.SHARED, R.MIXED = 3, 512, 4, 2, (0, 2)
torch.manual_seed(1); folder, HIDDEN = Path(tempfile.mkdtemp()), 300
shapes = {"attention.linear_qkv": (R.WIDTH + 2 * R.SHARED * 128, R.WIDTH), "attention.linear_g": (R.HEADS, R.WIDTH), "attention.linear_proj": (R.WIDTH, R.WIDTH), "mlp.up_gate_proj": (2 * HIDDEN, R.WIDTH), "mlp.down_proj": (R.WIDTH, HIDDEN)}
plain, packed, low = {}, {}, {}
for i in range(R.LAYERS):
    kinds = 3 if i in R.MIXED else 1
    for name, (rows, wide) in shapes.items():
        key = f"block.layers.{i}.{name}"
        w = plain[key + ".weight"] = (torch.randn(rows * kinds, wide) / wide ** .5).bfloat16()
        turned = (F.pad(w.float(), (0, -wide % 256)).view(-1, 256) @ R._turned("cpu")).view(len(w), -1, 64)
        s = packed[key + R.SCALE] = (turned.abs().amax(-1) / 127).half()
        packed[key + ".weight"] = (turned / s[..., None].float()).round().clamp(-127, 127).to(torch.int8).flatten(1)
        low[key + ".lora_A.student_low"], low[key + ".lora_B.student_low"] = torch.randn(kinds, 8, wide) * .05, torch.randn(kinds, rows, 8) * .05
    for name in R.NORMS:
        plain[f"block.layers.{i}.{name}.weight"] = packed[f"block.layers.{i}.{name}.weight"] = torch.randn((128 if name[-6:] in ("q_norm", "k_norm") else R.WIDTH) * kinds) * .1
ends = {"pre_adapter.video_embedder.weight": torch.randn(R.WIDTH, 48) * .1, "pre_adapter.video_embedder.bias": torch.randn(R.WIDTH) * .1, "pre_adapter.text_embedder.weight": torch.randn(R.WIDTH, 5120) * .02,
        "pre_adapter.text_embedder.bias": torch.randn(R.WIDTH) * .1, "pre_adapter.rope.bands": 1 / 10000 ** (torch.arange(16) / 16), "post_adapter.final_norm_video.weight": torch.randn(R.WIDTH) * .1, "post_adapter.final_linear_video.weight": torch.randn(48, R.WIDTH) * .05}
save_file({**plain, **ends}, folder / "magi2_refiner_bf16.safetensors"); save_file({**packed, **ends}, folder / "magi2_refiner_int8_convrot.safetensors"); torch.save(low, folder / "adapters.pt")
weights = R.Weights(folder / "magi2_refiner_bf16.safetensors", folder / "adapters.pt")


def formula(x, text):
    """The whole clip at once, one layer after the other, with a mask for what a token may see."""
    c, t, h, w = x.shape
    at = torch.stack(torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij"), -1).view(-1, 3)
    n, m = len(at), len(text)
    block = at // torch.tensor([8, 4, 4])
    see = torch.ones(n + m, n + m, dtype=torch.bool); see[:n, :n] = ((block[:, None] - block[None]).abs() <= 2).all(-1)
    angle = torch.cat([((at - torch.tensor([0, (h - 1) / 2, (w - 1) / 2]))[:, :, None] * ends["pre_adapter.rope.bands"]).flatten(1), torch.zeros(m, 48)])
    kind = torch.tensor([0] * n + [2] * m)
    rms = lambda x, s: x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * (s + 1)

    def rope(x):
        a, b = x[..., :48], x[..., 48:96]
        return torch.cat((a * angle.cos()[:, None] - b * angle.sin()[:, None], a * angle.sin()[:, None] + b * angle.cos()[:, None], x[..., 96:]), -1)
    y = torch.cat((F.linear(x.flatten(1).T, ends["pre_adapter.video_embedder.weight"], ends["pre_adapter.video_embedder.bias"]), F.linear(text, ends["pre_adapter.text_embedder.weight"], ends["pre_adapter.text_embedder.bias"])))
    for i in range(R.LAYERS):
        kinds = 3 if i in R.MIXED else 1
        pick = kind if kinds == 3 else torch.zeros_like(kind)
        matrix = lambda name: (plain[f"block.layers.{i}.{name}.weight"].float().view(kinds, *shapes[name]) + low[f"block.layers.{i}.{name}.lora_B.student_low"] @ low[f"block.layers.{i}.{name}.lora_A.student_low"]).bfloat16().float()

        def use(name, x):
            out = matrix(name) @ x.T                                 # [kinds, rows, tokens]
            return out[pick, :, torch.arange(n + m)]
        scale = lambda name: plain[f"block.layers.{i}.{name}.weight"].view(kinds, -1)[pick]
        z = rms(y, scale("attention.pre_norm"))
        q, k, v = use("attention.linear_qkv", z).split((R.WIDTH, R.SHARED * 128, R.SHARED * 128), -1)
        q, k = rope(rms(q.view(n + m, -1, 128), scale("attention.q_norm")[:, None])), rope(rms(k.view(n + m, -1, 128), scale("attention.k_norm")[:, None]))
        k, v = (x.view(n + m, -1, 128).repeat_interleave(R.HEADS // R.SHARED, 1) for x in (k, v))
        a = (torch.einsum("qhd,khd->hqk", q, k) / 128 ** .5).masked_fill(~see, -torch.inf).softmax(-1)
        y = y + use("attention.linear_proj", (torch.einsum("hqk,khd->qhd", a, v) * use("attention.linear_g", z).sigmoid()[..., None]).flatten(1))
        gate, line = use("mlp.up_gate_proj", rms(y, scale("mlp.pre_norm"))).view(n + m, -1, 2).unbind(-1)
        gate = gate.clamp(max=7); y = y + use("mlp.down_proj", gate * (1.702 * gate).sigmoid() * (line.clamp(-7, 7) + 1))
    return F.linear(rms(y[:n], ends["post_adapter.final_norm_video.weight"]), ends["post_adapter.final_linear_video.weight"]).T.view(c, t, h, w)


far = lambda a, b: ((a - b).norm() / b.norm()).item()
text = torch.randn(9, 5120)
for size in ((1, 6, 9), (9, 9, 22), (33, 5, 7)):                   # a still; borders that cut blocks; a clip longer than one window
    x = torch.randn(48, *size)
    way = (("cpu", torch.float32), "cpu", 32, 16384); one = R.predict(x, text, weights, "cpu", way); truth = formula(x, text)
    assert one.shape == x.shape and far(one, truth) < .02, (size, far(one, truth))
    small = R.predict(x, text, weights, "cpu", (("cpu", torch.float32), "cpu", 1, 64)); assert far(small, one) < 1e-3, (size, far(small, one))
    rows = R.predict(x, text, weights, "cpu", (("cpu", torch.float32), "rows", 2, 64)); assert far(rows, one) < 1e-3, (size, far(rows, one))       # the way for 3840 x 2160: only the keys of a few rows are on the card
    print(size, "against the formula:", f"{far(one, truth):.4f}, in small pieces against one pass: {far(small, one):.1e}")
int8 = R.predict(x, text, R.Weights(folder / "magi2_refiner_int8_convrot.safetensors", folder / "adapters.pt"), "cpu", way); assert far(int8, one) < .05, far(int8, one)
bare = R.predict(x, text, R.Weights(folder / "magi2_refiner_bf16.safetensors", None), "cpu", way); assert far(bare, one) > .1, "the LoRA does nothing"
print(f"INT8 against BF16: {far(int8, one):.4f}, without the LoRA: {far(bare, one):.2f}")

# ---- a part of the picture against the whole: exact 2 blocks from the cut for every layer. The text sees everything, so after the first layer it carries a little of the rest
x, layers = torch.randn(48, 9, 9, 48), R.LAYERS
whole, part = {}, {}
for R.LAYERS in (1, layers):
    whole[R.LAYERS] = R.predict(x, text, weights, "cpu", way); part[R.LAYERS] = R.predict(x[..., 16:], text, weights, "cpu", way, place=(0, 16, 9, 48))
assert far(part[1][..., 8:], whole[1][..., 24:]) < 1e-3 < 1e-2 < far(part[1][..., :8], whole[1][..., 16:24]), "a part differs from the whole in its inside"
wrong = R.predict(x[..., 16:], text, weights, "cpu", way); print("a part against the whole, 24 tokens from the cut:", f"{far(part[3][..., 24:], whole[3][..., 40:]):.4f}, next to it: {far(part[3][..., :4], whole[3][..., 16:20]):.4f}, without its place: {far(wrong[..., 24:], whole[3][..., 40:]):.4f}")
assert far(part[3][..., 24:], whole[3][..., 40:]) < .5 * far(part[3][..., :4], whole[3][..., 16:20]) and far(part[3][..., 24:], whole[3][..., 40:]) < far(wrong[..., 24:], whole[3][..., 40:])

# ---- the way for a card
R.WIDTH, R.SHARED, clip = 4096, 8, (33 * 68 * 120, 68 * 120)
where = lambda way: (way[0][0], way[1])
kinds = {gb: where(R.ways(*clip, gb * 1e9)[0]) for gb in (31, 23, 15, 11, 9.5, 7.2, 5)}; print("5 s at 1920 x 1088:", kinds)
assert R.ways(*clip, R.most(torch.empty(48, 17, 1, 1), 1920, 1088))[0] == (("card", torch.float32), "card", 32, 16384) and kinds[31] == kinds[23] == ("card", "card") and kinds[7.2] == ("cpu", "card") and kinds[5] == ("cpu", "cpu") and R.ways(*clip, 0) == [(("cpu", torch.float32), "cpu", 2, 2048)]

# ---- long clips in parts
plane = 68 * 120
for length in (1, 33, 41, 63, 65, 95, 129, 189, 375, 749):
    for gb, ram in ((31, 100), (23, 20), (15, 20), (11, 60), (7, 20), (5, 8)):
        for most in (0, 30, 64):
            spans = R.parts(length, plane, gb * 1e9, ram * 1e9, most); share = torch.zeros(length)
            for (a, b), w in zip(spans, R.shares(spans)): share[a:b] += w
            assert torch.allclose(share, torch.ones(length)) and spans[0][0] == 0 and spans[-1][1] == length and all(a % 8 == 0 for a, _ in spans), (length, gb, ram, most, spans)
            assert all(a < c < b < d and b - c == 16 for (a, b), (c, d) in zip(spans, spans[1:])) and all(b <= e for (_, b), (e, _) in zip(spans, spans[2:])), (length, gb, most, spans)
print("30 s at 1920 x 1088:", {gb: R.parts(189, plane, gb * 1e9, 20e9) for gb in (31, 23, 15, 7)})

# ---- the three older sizes: the same plan as in 2.8.9, for every size, card and RAM
def old_ways(tokens, plane, free):
    """[((where the tokens wait, their precision), where the keys wait, blocks at once, tokens at once)] from the best way that fits to the one that needs least. tokens: of the clip, plane: of one moment."""
    x, kv, near = R.sizes(tokens, plane)
    some = [(x + kv + near, ("card", torch.float32), "card"), (kv + near, ("cpu", torch.float32), "card"), (near, ("cpu", torch.float32), "cpu")]
    left = [(free - R.LAYER - R.NEAR - R.SPARE - need, *where) for need, *where in some]
    big = lambda room: (32, 16384) if room > 5e9 else (8, 4096)
    fit = [(*where, *big(room)) for room, *where in left if room >= 0]
    return [*fit, (("cpu", torch.float32), "cpu", 2, 2048)]


def old_parts(length, plane, free, ram, most=0):
    """[(from, to)]: the clip in one, or in parts that share R.OVERLAP moments. length: of the large clip, in latent frames. free, ram: bytes. most: latent frames of a part, 0: chosen here.
    In one if its tokens fit on the card, or if it is short and the RAM takes them. A long clip is quicker in parts than with its tokens on their way between RAM and card."""
    fits = lambda n: old_ways(n * plane, plane, free)[0][0][0] == "card" or n <= R.LONG and n * plane * R.WIDTH * 4 < .6 * ram
    if not most and fits(length):
        return [(0, length)]
    steps = range(R.LONG, R.LEAST - 1, -R.BLOCK[0])
    size = max(R.LEAST, -(-most // R.BLOCK[0]) * R.BLOCK[0]) if most else next((n for n in steps if old_ways(n * plane, plane, free)[0][0][0] == "card"), None) or next((n for n in steps if fits(n)), R.LEAST)
    if size >= length:
        return [(0, length)]
    count = -(-(length - R.OVERLAP) // (size - R.OVERLAP))               # parts of about the same length, which begin where a block begins
    size = -(-(length + (count - 1) * R.OVERLAP) // (count * R.BLOCK[0])) * R.BLOCK[0]
    return [(a, min(length, a + size)) for a in range(0, length - R.OVERLAP, size - R.OVERLAP)]


plans, R_one = 0, R._one
def planned(x, text, weights, device, free, check, progress, say, place, large): seen.append((x.shape[1], R.ways(x[0].numel(), x[0, 0].numel(), free, x.shape[3] if large else 0), place)); return torch.zeros_like(x)
R._one = planned; R_start = R.start; R.start = lambda video, w, h, seed, noise: torch.zeros(1, 1, 1, 1).expand(48, 2 * video.shape[1] - 1, h // 16, w // 16)
for w, h in ((896, 512), (1280, 720), (1280, 736), (720, 1280), (1920, 1088)):
    for choice in R.SIZES[:3]:
        a, b = R.sized(w, h, choice); p = a * b // 256
        for length in (1, 17, 48, 95):
            for gb in (0, 5, 7.2, 11, 15, 23, 31, 95):
                for ram in (-3, 4, 12, 20, 40, 100):
                    for most in (0, 63):
                        n = 2 * length - 1; assert R.parts(n, p, gb * 1e9, ram * 1e9, most) == old_parts(n, p, gb * 1e9, ram * 1e9, most) and R.ways(n * p, p, gb * 1e9) == old_ways(n * p, p, gb * 1e9), (w, h, choice, length, gb, ram, most); plans += 1
    seen = []; R.refine(torch.zeros(48, 9, 1, 1), text, weights, a, b, 1, "cpu", free=7e9, ram=5e9, say=lambda line: None)       # and refine() follows it
    spans = old_parts(17, p, 7e9, 5e9); assert seen == [(d - c, old_ways((d - c) * p, p, 7e9), (0, 0, b // 16, a // 16)) for c, d in spans], seen
R._one, R.start = R_one, R_start; print(plans, "plans as before")

# ---- large pictures: whole while the RAM has room, otherwise in parts on the grid of the blocks
for w, h in ((160, 90), (240, 135), (135, 240), (135, 135)):
    for length in (1, 33, 65, 189):
        for gb in (7, 11, 15, 23, 31):
            for ram in (6, 14, 24, 56, 120):
                for pieces in (0, 1, 2, 5, 64):
                    spans, rows, columns = R.cuts(length, h, w, gb * 1e9, ram * 1e9, 0, pieces); at = w, h, length, gb, ram, pieces, spans, rows, columns
                    assert all(a % 4 == 0 for a, _ in (*rows, *columns)) and all(a % 8 == 0 for a, _ in spans), at
                    for size, some, edge in ((length, spans, 0), (h, rows, R.EDGE), (w, columns, R.EDGE)):
                        share = torch.zeros(size)
                        for (a, b), one in zip(some, R.shares(some, edge)): share[a:b] += one
                        assert torch.allclose(share, torch.ones(size)) and some[-1][1] == size, at
                    assert len(rows) * len(columns) >= min(pieces, 12), at
                    plane = rows[0][1] * columns[0][1]; tokens = plane * (spans[0][1] - spans[0][0])
                    if not pieces and ram >= 14: assert R.in_ram(tokens, plane, gb * 1e9, columns[0][1]) < R.fill(plane, columns[0][1]) * ram * 1e9 and len(R.ways(tokens, plane, gb * 1e9, columns[0][1])) > 1, at
assert R.cuts(33, 68, 120, 0, 0) == (R.parts(33, 8160, 0, 0), [(0, 68)], [(0, 120)]), "1920 x 1088 is computed as before"
for name, w, h in (("2560 x 1440", 160, 90), ("3840 x 2160", 240, 135)):
    for gb in (7, 11, 15, 23, 31):
        print(name, f"5 s, {gb} GB of the card:", ", ".join(f"{ram} GB of RAM {len(c[0])} x {len(c[1]) * len(c[2])} {where(R.ways((c[0][0][1]) * (p := c[1][0][1] * c[2][0][1]), p, gb * 1e9, c[2][0][1])[0])}" for ram in (12, 24, 56) for c in [R.cuts(33, h, w, gb * 1e9, ram * 1e9)]))
R.WIDTH, R.SHARED = 512, 2

# ---- parts of a clip against the clip in one
R.LEAST = 16; x = torch.randn(48, 25, 4, 7); whole = R.refine(x, text, weights, 64, 48, 1, "cpu", most=0); some = []
cut = R.refine(x, text, weights, 64, 48, 1, "cpu", most=24, progress=lambda done, total: some.append((done, total))); R.LEAST = 40
assert some[-1] == (15, 15) and 0 < far(cut, whole) < .3, (some[-1], far(cut, whole))
print(f"in five parts against one, with random weights: {far(cut, whole):.4f}")

x = torch.randn(48, 1, 20, 36); whole = R.refine(x, text, weights, 36 * 32, 20 * 32, 1, "cpu"); some = []
tiled = R.refine(x, text, weights, 36 * 32, 20 * 32, 1, "cpu", pieces=4, progress=lambda done, total: some.append((done, total)))
assert some[-1][0] == some[-1][1] >= 12 and 0 < far(tiled, whole) < .3, (some[-1], far(tiled, whole))
print(f"the picture in parts against one, with random weights: {far(tiled, whole):.4f}")
still = torch.randn(48, 1, 4, 7); three = still.expand(-1, R.STILL, -1, -1)       # a still goes through as a clip of equal pictures: alone it comes out as dabs of paint
alone = R.refine(still, text, weights, 64, 48, 1, "cpu"); assert tuple(alone.shape) == (48, 1, 3, 4) and torch.equal(alone, R.refine(three, text, weights, 64, 48, 1, "cpu")[:, :1]) and R.most(still, 64, 48) == R.most(three, 64, 48)

real, sizes_, lines = R.predict, [], []                              # a card too small for the whole picture and for halves of it: smaller parts, never an end
def small_card(x, *a, **k):
    sizes_.append(tuple(x.shape[2:]))
    if x.shape[2] * x.shape[3] > 1100: raise torch.OutOfMemoryError("full")
    return real(x, *a, **k)
R.predict = small_card; again = R.refine(x, text, weights, 36 * 32, 20 * 32, 1, "cpu", say=lines.append)
assert sizes_[0] == (40, 72) and sizes_[-1][0] * sizes_[-1][1] <= 1100 and far(again, whole) < .3 and "again with the picture in" in lines[-1], (sizes_, lines, far(again, whole))
def full(*a, **k): raise torch.OutOfMemoryError("full")
R.predict = full
try: R.refine(x, text, weights, 36 * 32, 20 * 32, 1, "cpu", say=lines.append); raise SystemExit("a full card gave a clip")
except R.RefinerError as e: assert "too little free memory" in str(e)
R.predict = real

# ---- wrong files, stopping
for path, lora, says in ((folder / "magi2_refiner_bf16.safetensors", folder / "wrong.pt", "not the LoRA"), (folder / "wrong.safetensors", None, "not the refiner")):
    torch.save({"a": torch.zeros(1)}, folder / "wrong.pt"); save_file({"a": torch.zeros(1)}, folder / "wrong.safetensors")
    try: R.Weights(path, lora); raise SystemExit("a wrong file was taken")
    except R.RefinerError as e: assert says in str(e), e
class Stop(Exception): pass
def stop(calls=[]):
    calls.append(1)
    if len(calls) > 20: raise Stop
try: R.refine(torch.randn(48, 3, 4, 7), text, weights, 224, 128, 1, "cpu", check=stop); raise SystemExit("it did not stop")
except Stop: pass

# ---- the frames that Decode removes, and the sound
from engine.alisson import Samples
if len(sys.argv) > 1:
    root = HERE.parent
    comfy = str(Path(sys.argv[1]).resolve()); os.chdir(comfy); sys.path.insert(0, comfy); sys.argv = ["main.py", "--cpu"]
    import comfy.options; comfy.options.enable_args_parsing()
    import importlib, types; pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(root)]; sys.modules["magi2_pack"] = pack
    node = importlib.import_module("magi2_pack.refiner_node"); X = importlib.import_module("magi2_pack.engine.refiner"); S = importlib.import_module("magi2_pack.engine.alisson")
    for name in ("LAYERS", "WIDTH", "HEADS", "SHARED", "MIXED"): setattr(X, name, getattr(R, name))
    node._model, node._lora = lambda name: str(folder / "magi2_refiner_int8_convrot.safetensors"), lambda name="auto": used.append(name) or str(folder / "adapters.pt")
    used = []; asked = []; node.encode_prompts = lambda encoder, prompts, node_id: asked.append(prompts) or [torch.randn(4, 5120) for _ in prompts]
    given = [[]]; import magi2_pack.engine.give_back as G; G.give_back = lambda session=None: given[0].append(1)
    import magi2_pack.engine.settings as settings
    make = lambda t, fps, **k: S.Samples.of(torch.randn(48, t, 4, 7), torch.randn(20, 64), fps, **k)
    words = S.Text.of([[torch.randn(1, 5, 5120), {}]], ["A fox"])
    tool = node.MAGI2HomeRefiner(); wait = dict(refiner=["auto"], size=["about 2.1 times"], seed=[42])
    clips = [make(3, 12.5, still=2, lead=1), make(5, 25., still=2), make(1, 12.5, still=0)]
    class Tokenizer:
        def __init__(self, **k): self.tokenizer = lambda text, add_special_tokens: {"input_ids": [1, 2]}
    text_module = importlib.import_module("magi2_pack.engine.text"); text_module._qwen = lambda: [types.SimpleNamespace(Qwen35Tokenizer=Tokenizer)]
    free = 100.; settings.free_ram_gb = lambda: free
    out, = tool.refine(clips, [words], **wait)
    assert [tuple(c[0].shape) for c in out] == [(48, 5, 8, 15), (48, 9, 8, 15), (48, 1, 8, 15)] and [c[2] for c in out] == [25., 50., 12.5], [c[0].shape for c in out]
    assert [(c.still, c.lead) for c in out] == [(3, 2), (3, 0), (0, 0)] and all(torch.equal(a[1], b[1]) for a, b in zip(out, clips)) and asked == [[[1, 2]]] and not given[0]
    free = 1.; again, = tool.refine(clips, [words], **wait); assert given[0] and len(asked) == 1 and all(torch.equal(a[0], b[0]) for a, b in zip(out, again))        # a second run: RAM given back, no second encoding, the same clips
    alone, = tool.refine([clips[0]], [words], **wait); assert torch.equal(alone[0][0], out[0][0])
    still, = tool.refine([make(4, 12.5, still=12)], [words], **wait); assert still[0][0].shape[1] == 7 and 4 * 7 - 3 - still[0].still - still[0].lead == 1      # one picture, as 'Empty Latent' makes it, stays one picture
    plain, = tool.refine([{"samples": torch.randn(2, 48, 1, 4, 7)}], [words], **wait); assert len(plain) == 2 and tuple(plain[0][0].shape) == (48, 1, 8, 15) and tuple(plain[0][1].shape) == (0, 64) and plain[0].still == 0      # two pictures from ComfyUI's own latent: no sound
    theirs = dict(video_lat=clips[0][0], audio_lat=clips[0][1], fps=12.5); one, = tool.refine([theirs], [words], **wait); assert torch.equal(one[0][0], out[0][0]) and one[0].still == 0
    same, = tool.refine([clips[0]], [words], **{**wait, "size": ["same size"]}); assert tuple(same[0][0].shape) == (48, 5, 4, 7) and same[0][2] == 25.
    assert node.SIZES == X.SIZES
    box = X.BOXES["2560 x 1440"]; X.BOXES["2560 x 1440"] = 480, 272; X.LEARNED = 400; told = []; settings.not_tested = told.append
    wide, = tool.refine([clips[0]], [words], **{**wait, "size": ["2560 x 1440"], "picture_parts": [2]}); assert tuple(wide[0][0].shape) == (48, 5, 17, 30) and any("experimental" in x for x in told) and any("4.3 times" in x for x in told), told
    X.BOXES["2560 x 1440"], X.LEARNED = box, 8160
    used.clear(); tool.refine([clips[0]], [words], **wait, one_step_lora=["mine/adapters.pt"]); assert used == ["mine/adapters.pt"]
    off, = tool.refine(clips, [words], **wait, refine=[False]); assert len(used) == 1 and all(a is b for a, b in zip(off, clips)) and len(off) == 3      # passes through
    assert node.MAGI2HomeRefiner.VALIDATE_INPUTS(["gone.safetensors"], refine=[False]) is True and list(node.MAGI2HomeRefiner.INPUT_TYPES()["optional"])[-2:] == ["one_step_lora", "refine"]
    real, before = X.refine, node.MAGI2HomeRefiner.IS_CHANGED()
    for error in (X.TooLarge("The card has too little free memory for it."), X.Broken("The refiner gave values that are not numbers.")):      # the clip goes on as it was, and the next Run tries again
        def full(*a, **k): raise error
        X.refine, told[:] = full, []
        kept, = tool.refine(clips, [words], **wait); assert all(a is b for a, b in zip(kept, clips)) and len(kept) == 3 and any("not refined" in x and str(error) in x for x in told), told
    X.refine = real; assert node.MAGI2HomeRefiner.IS_CHANGED() == before + 2
    L = importlib.import_module("magi2_pack.engine.latent_file"); fresh = L.together([clips[0]]); L.write(fresh, str(folder / "saved.latent"))      # from 'Save Latent'
    kept, saved = (tool.refine([x], [words], **wait)[0][0] for x in (fresh, L.read(str(folder / "saved.latent"))))
    assert torch.equal(kept[0], saved[0]) and torch.equal(kept[1], saved[1]) and (saved[2], saved.still, saved.lead) == (25., 3, 2)
    print("node: several clips, frames, a second run with little RAM: all right")
print("all right")
