"""The refiner of MAGI-2 preview: one step that makes a finished clip about twice as large, with twice the frames. The sound stays.

A small model of its own: 30 layers, width 4096, no experts. The clip's latent is enlarged, gets a little noise, and the model says what to take away from it. A token of the video
looks at the blocks around its own, 5 x 5 x 5 blocks of 8 x 4 x 4 tokens, and at the text, so the time grows with the length of the clip and not with its square.

Every layer is used once per clip, so it comes from the SSD while the one before it is computed, and the weights never wait in RAM. Where the card is too small for the tokens of the whole clip, they
wait in RAM and the card gets those of one piece after the other. The result is the same, also at 3840 x 2160. A token can see 2 blocks further with every layer, 60 blocks or 240 tokens after 30, which is
the whole width of 3840: a part of the picture computed alone can never be exactly the whole. So the picture is cut only where the RAM can't hold its tokens.

The model is by Sand.ai, the LoRA for one step by gc558. How its layers compute follows MAGI-2-ComfyUI by Alissonerdx, backend/refiner.py, written anew here; the converted weights are from there too."""
import contextlib
import gc
import logging
import math
import re
from collections import defaultdict

import torch
import torch.nn.functional as F

from .files import SafeFile, check_full

log = logging.getLogger("MAGI-2 Home")
LAYERS, WIDTH, HEADS, SHARED, DIM = 30, 4096, 32, 8, 128              # four heads share the keys and values of one
MIXED = 0, 1, 28, 29                                                 # layers with weights of their own for video, sound and text
BLOCK, REACH = (8, 4, 4), 2                                          # tokens of a block in time, rows and columns, and how many blocks it sees to every side
NOISE, SCALE = 220, ".weight.convrot_scale"
STILL = 3                                                            # a still goes through as so many equal latent frames, and the first is kept: the refiner knows only clips, a frame alone comes out as dabs of paint
PARTS = "attention.linear_qkv", "attention.linear_g", "attention.linear_proj", "mlp.up_gate_proj", "mlp.down_proj"
NORMS = "attention.pre_norm", "attention.q_norm", "attention.k_norm", "mlp.pre_norm"
ENDS = [f"pre_adapter.{kind}_embedder.{part}" for kind in ("video", "text") for part in ("weight", "bias")] + ["pre_adapter.rope.bands", "post_adapter.final_norm_video.weight", "post_adapter.final_linear_video.weight"]


class RefinerError(RuntimeError):
    pass


class Broken(RefinerError):
    """Its result holds values that are not numbers."""


class TooLarge(RefinerError):
    """The card or the RAM has no room for a part of this size."""


# ---- the clip before and after

def levels(noise=NOISE):
    """(how much of the clip stays, how much noise it gets) at step `noise` of 1000, in the schedule of Stable Diffusion, moved so that its last step is noise alone."""
    left = (1 - torch.linspace(.00085 ** .5, .012 ** .5, 1000, dtype=torch.float64) ** 2).cumprod(0).sqrt()
    clip = ((left - left[-1]) * left[0] / (left[0] - left[-1]))[noise].item()
    return clip, (1 - clip * clip) ** .5


def larger(width, height, exactly_twice=False):
    """The size that comes out. The refiner learned from sides that were 15/7 or 17/8 of the small ones: 896 x 512 -> 1920 x 1088."""
    if exactly_twice:
        return width * 2, height * 2

    def side(n, long):
        for up, down in ((15, 7), (17, 8)) if long else ((17, 8), (15, 7)):
            if n % (16 * down) == 0:
                return n * up // down
        return round(n * 17 / 128) * 16
    return side(width, width > height), side(height, height > width)


def inside(width, height, box):
    """The size of a clip that fills `box`, upright for an upright clip. Sides that miss it by less than 3 % are stretched: 896 x 512 -> 2560 x 1440."""
    long, short = max(width, height), min(width, height)
    scale = min(max(box) / long, min(box) / short)
    a, b = (most if n * scale > .97 * most else max(1, round(n * scale / 16)) * 16 for n, most in ((long, max(box)), (short, min(box))))
    return (a, b) if width >= height else (b, a)


BOXES = {"2560 x 1440": (2560, 1440), "3840 x 2160": (3840, 2160)}
SIZES = "about 2.1 times", "2 times", "same size", *BOXES


def sized(width, height, choice=SIZES[0]):
    """The size that comes out for a choice of 'MAGI-2 Home Refiner'."""
    return (width, height) if choice == SIZES[2] else inside(width, height, BOXES[choice]) if choice in BOXES else larger(width, height, choice == SIZES[1])


def start(video, width, height, seed, noise=NOISE):
    """video [48, T, h, w] normalised -> [48, 2T - 1, height / 16, width / 16], enlarged and with noise."""
    big = F.interpolate(video[None].float(), size=(2 * video.shape[1] - 1, height // 16, width // 16), mode="trilinear", align_corners=True)[0]
    keep, add = levels(noise)
    return keep * big + add * torch.randn(big.shape, generator=torch.Generator("cpu").manual_seed(seed % 2 ** 63)).to(big.device)


def words(tokenizer, prompt):
    """The tokens of the prompt alone, as the refiner learned them: without the frame that MAGI-2 puts around it, and every Chinese character for itself."""
    pieces = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[^\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", prompt)
    return [i for piece in pieces for i in tokenizer(piece, add_special_tokens=False)["input_ids"]] or tokenizer(" ", add_special_tokens=False)["input_ids"]


# ---- the weights

class Weights:
    """The file of the refiner, in BF16 or INT8 ConvRot, and the LoRA with which one step is enough."""
    def __init__(self, path, lora):
        self.file = SafeFile(path)
        need = [*ENDS, *(f"block.layers.{i}.{name}.weight" for i in range(LAYERS) for name in (*PARTS, *NORMS))]
        missing = [key for key in need if key not in self.file.at]
        if missing or not self.file.complete:
            raise RefinerError(f"{path} is " + ("incomplete" if not self.file.complete else f"not the refiner of MAGI-2: {missing[0]} is missing") + ". Download it again.")
        self.packed = self.file.at[f"block.layers.0.{PARTS[0]}.weight"][0] == "I8"
        if self.packed and any(f"block.layers.{i}.{name}{SCALE}" not in self.file.at for i in range(LAYERS) for name in PARTS):
            raise RefinerError(f"{path} is packed in a way that these nodes don't know. Use magi2_refiner_int8_convrot.safetensors or magi2_refiner_bf16.safetensors.")
        check_full(path, {key: place[2:] for key, place in self.file.at.items()})
        self.lora = {}
        if lora:
            if str(lora).endswith(".safetensors"):
                from safetensors.torch import load_file
                self.lora = load_file(str(lora))
            else:
                self.lora = torch.load(str(lora), map_location="cpu", weights_only=True, mmap=True)
            if not all(self._low(i, name) for i in range(LAYERS) for name in PARTS):
                raise RefinerError(f"{lora} is not the LoRA of the refiner. Use refiner_w1t7_1step_r128/adapters.pt.")

    def _low(self, i, name):
        a, b = (self.lora.get(f"block.layers.{i}.{name}.lora_{x}.student_low") for x in "AB")
        return None if a is None or b is None else (a, b)

    def ends(self, device):
        return {key: self.file.tensor(key).to(device).float() for key in ENDS}

    def layers(self, device, check=lambda: None):
        """One Layer after the other. Close it, for example with contextlib.closing."""
        keys = lambda i: [f"block.layers.{i}.{name}" for name in (*(p + ".weight" for p in PARTS), *(n + ".weight" for n in NORMS), *((p + SCALE for p in PARTS) if self.packed else ()))]
        groups = [keys(i) for i in range(LAYERS)]
        with contextlib.closing(self.file.each(groups, device, check)) as each:
            for i, tensors in enumerate(each):
                raw = {key.split(".", 3)[3]: tensors.tensor(key) for key in groups[i]}
                yield Layer(raw, {name: self._low(i, name) for name in PARTS}, 3 if i in MIXED else 1, device)
                del raw, tensors


def _turned(device):
    """ConvRot's rotation of 256 numbers. It is its own inverse."""
    four = .5 - torch.eye(4, device=device).flip(1)
    sixteen = torch.kron(four, four)
    return torch.kron(sixteen, sixteen)


class Layer:
    """The weights of one layer in BF16 with the LoRA in them, for the video [0] and for the text [1]."""
    def __init__(self, raw, low, kinds, device, rows=4096):
        turn, self.of = _turned(device), []
        for kind in (0, 2) if kinds == 3 else (0,):
            w = {name: raw[name + ".weight"].float().view(kinds, -1)[kind] + 1 for name in NORMS}
            for name in PARTS:
                codes, scale = raw[name + ".weight"], raw.get(name + SCALE)
                many = len(codes) // kinds
                wide = codes.shape[1] if scale is None else len(raw["mlp.up_gate_proj.weight"]) // kinds // 2 if name == "mlp.down_proj" else WIDTH    # ConvRot fills rows up to a multiple of 256
                a, b = (x[kind].to(device).float() for x in low[name]) if low[name] else (None, None)
                w[name] = out = torch.empty(many, wide, dtype=torch.bfloat16, device=device)
                for i in range(0, many, rows):
                    part = codes[kind * many + i:kind * many + min(many, i + rows)].float()
                    if scale is not None:
                        s = scale[kind * many + i:kind * many + min(many, i + rows)].float()
                        part = ((part.view(*s.shape, -1) * s[..., None]).view(-1, 256) @ turn).view(len(part), -1)[:, :wide]
                    out[i:i + rows] = part if a is None else part + b[i:i + rows] @ a
            self.of.append(w)
        self.of = self.of * 2 if kinds == 1 else self.of


# ---- one layer's work

def norm(x, scale):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * scale


def turn(x, angle):
    """x [..., heads, 128], angle [..., 48]: the first 96 numbers of a head turn with the place of their token."""
    a, b, rest = x.split((48, 48, 32), -1)
    cos, sin = angle.cos()[..., None, :], angle.sin()[..., None, :]
    return torch.cat((a * cos - b * sin, a * sin + b * cos, rest), -1)


def windows(size, block):
    """[(from, to, the window's from, the window's to)] of the blocks along one side."""
    return [(a, min(size, a + block), max(0, a - REACH * block), min(size, a + (REACH + 1) * block)) for a in range(0, size, block)]


class Room:
    """Tensors in RAM that the card reads and writes directly, without a stop in between. In plain RAM where the system doesn't lock that much. close() gives it back."""
    def __init__(self, device):
        self.device, self.held = device, []

    def empty(self, shape, dtype, where):
        if where != "cpu" or torch.device(self.device).type != "cuda":
            return torch.empty(shape, dtype=dtype, device=where)
        from .loader import Memory
        try:
            self.held.append(Memory(math.prod(shape) * dtype.itemsize, self.device, locked=True))
        except (MemoryError, OSError, RuntimeError) as e:
            log.info("The refiner's tokens wait in RAM that is not locked, which is slower: %s", str(e))
        else:
            return self.held[-1].data.view(dtype).view(shape)
        # The traceback can hold the failed buffer until the exception handler exits.
        return torch.empty(shape, dtype=dtype)

    def close(self):
        for one in self.held:
            one.close()
        self.held = []


def fetch(x, times, rows, device):
    """x[times, rows] on the card. Moment by moment, because only pieces without gaps go there directly."""
    if x.device == torch.device(device) or x.device.type == torch.device(device).type:
        return x[times, rows]
    out = torch.empty(x[times, rows].shape, dtype=x.dtype, device=device)
    for i, one in enumerate(range(*times.indices(len(x)))):
        out[i].copy_(x[one, rows], non_blocking=True)                # the card does its copies in their order, so nobody has to wait for them
    return out


def store(x, times, rows, new):
    if x.device.type == new.device.type:
        x[times, rows] = new
        return
    for i, one in enumerate(range(*times.indices(len(x)))):
        x[one, rows].copy_(new[i], non_blocking=True)


class Work:
    """The tokens of one clip on their way through the layers. tokens: where the video's tokens wait and in which precision, keys: where their keys and values wait, the card or "cpu".
    columns: how many blocks are computed at once, piece: how many tokens. by_rows: the card gets the keys of the rows that are needed now, not of the whole picture.
    place: (first row, first column, rows, columns of the whole picture) if x is a part of it."""
    def __init__(self, x, text, ends, device, room, tokens, keys, columns=8, piece=4096, check=lambda: None, by_rows=False, place=None):
        self.by_rows = by_rows
        self.device, self.columns, self.piece, self.check, self.size = device, columns, piece, check, x.shape[1:]
        t, h, w = self.size
        self.video = room.empty((t, h, w, WIDTH), tokens[1], tokens[0])
        for i in range(t):
            store(self.video, slice(i, i + 1), slice(None), F.linear(x[:, i].movedim(0, -1).to(device).float(), ends["pre_adapter.video_embedder.weight"], ends["pre_adapter.video_embedder.bias"])[None])
        self.text = F.linear(text.to(device).float(), ends["pre_adapter.text_embedder.weight"], ends["pre_adapter.text_embedder.bias"])
        self.k, self.v = (room.empty((t, h, w, SHARED, DIM), torch.bfloat16, keys) for _ in range(2))
        top, left, high, wide = place or (0, 0, h, w)
        middle = lambda n, first, whole: torch.arange(n, device=device) + first - (whole - 1) / 2
        self.angles = [at.float()[:, None] * ends["pre_adapter.rope.bands"] for at in (torch.arange(t, device=device), middle(h, top, high), middle(w, left, wide))]
        self.blocks = [windows(n, b) for n, b in zip(self.size, BLOCK)]
        alike = defaultdict(list)
        for one in self.blocks[2]:                                   # columns with the same number of queries and keys can run together
            alike[one[1] - one[0], one[3] - one[2]].append(one)
        self.together = [some[i:i + columns] for some in alike.values() for i in range(0, len(some), columns)]

    def angle(self, t, h):
        a, b, c = self.angles[0][t], self.angles[1][h], self.angles[2]
        size = len(a), len(b), len(c), -1
        return torch.cat((a[:, None, None].expand(size), b[None, :, None].expand(size), c[None, None].expand(size)), -1)

    def layer(self, layer):
        """All keys first, from the tokens as they are before this layer. Then every row of blocks gets what it saw and what the layer makes of it, in one go."""
        w, for_text = layer.of
        name, (t, h, _) = "attention.", self.size

        def keys(x, w, angle=None):
            k, v = F.linear(norm(x, w[name + "pre_norm"]).bfloat16(), w[name + "linear_qkv"][WIDTH:]).unflatten(-1, (2, SHARED, DIM)).unbind(-3)
            k = norm(k, w[name + "k_norm"])
            return (k if angle is None else turn(k, angle)).bfloat16(), v

        def ask(x, w, angle=None):
            x = norm(x, w[name + "pre_norm"]).bfloat16()
            q = norm(F.linear(x, w[name + "linear_qkv"][:WIDTH]).unflatten(-1, (HEADS, DIM)), w[name + "q_norm"])
            return (q if angle is None else turn(q, angle)).bfloat16(), F.linear(x, w[name + "linear_g"]).float().sigmoid()

        answer = lambda y, gate, w: F.linear((y.float() * gate[..., None]).flatten(-2).bfloat16(), w[name + "linear_proj"]).float()
        rows = max(1, self.piece // self.size[2])
        for i in range(t):                                           # first all keys: they come from the tokens as they are before this layer
            self.check()
            for j in range(0, h, rows):
                at = slice(i, i + 1), slice(j, j + rows)
                for x, new in zip((self.k, self.v), keys(fetch(self.video, *at, self.device), w, self.angle(*at))):
                    store(x, *at, new)
        text_k, text_v = keys(self.text, for_text)
        for a, b, first, last in self.blocks[0]:
            near, held = None if self.by_rows else [x[first:last].to(self.device) for x in (self.k, self.v)], {}
            for c, d, up, down in self.blocks[1]:
                self.check()
                if self.by_rows:                                     # rows that this block row shares with the one before are there already
                    near = None
                    held = {i: held.get(i) or [fetch(x, slice(first, last), slice(i, min(i + BLOCK[1], down)), self.device) for x in (self.k, self.v)] for i in range(up, down, BLOCK[1])}
                    near = [torch.cat([one[i] for one in held.values()], 1) for i in range(2)]
                    up, down = 0, down - up
                at = slice(a, b), slice(c, d)
                x = fetch(self.video, *at, self.device)
                q, gate = ask(x, w, self.angle(*at))
                y = torch.empty_like(q)
                for some in self.together:
                    ask_ = torch.stack([q[:, :, l:r].flatten(0, 2) for l, r, _, _ in some])                      # [blocks, tokens, 32, 128]
                    n, m = ask_.shape[:2]
                    ask_ = ask_.view(n, m, SHARED, -1, DIM).transpose(1, 2).flatten(2, 3)                        # the four heads as more queries of one
                    k, v = (torch.stack([torch.cat((all_[:, up:down, l:r].flatten(0, 2), words)) for _, _, l, r in some]).transpose(1, 2) for all_, words in zip(near, (text_k, text_v)))
                    got = F.scaled_dot_product_attention(ask_, k, v).view(n, SHARED, m, -1, DIM).transpose(1, 2).flatten(2, 3)
                    for (l, r, _, _), one in zip(some, got):
                        y[:, :, l:r] = one.view(b - a, d - c, r - l, HEADS, DIM)
                    del ask_, k, v, got
                x = x + answer(y, gate, w)
                store(self.video, *at, self.feed(x, w))
            del near, held
        if self.k.device.type == "cpu" and self.text.is_cuda:
            torch.cuda.synchronize()                                 # the processor picks out the heads, so the card's copies must have arrived
        q, gate = ask(self.text, for_text)                           # the text sees everything
        q, y = q.view(len(q), SHARED, -1, DIM), []
        for s in range(SHARED):
            k, v = (torch.cat((x[..., s, :].flatten(0, 2).to(self.device), words[:, s])) for x, words in ((self.k, text_k), (self.v, text_v)))
            y.append(F.scaled_dot_product_attention(q[:, s].flatten(0, 1)[None, None], k[None, None], v[None, None]).view(len(q), -1, DIM))
        self.text = self.feed(self.text + answer(torch.cat(y, 1), gate, for_text), for_text)

    def feed(self, x, w):
        """x with the layer's second half, which looks at one token at a time. Changes x."""
        for part in x.flatten(0, -2).split(self.piece):
            gate, line = F.linear(norm(part, w["mlp.pre_norm"]).bfloat16(), w["mlp.up_gate_proj"]).float().unflatten(-1, (-1, 2)).unbind(-1)
            gate = gate.clamp(max=7)
            part += F.linear((gate * (1.702 * gate).sigmoid() * (line.clamp(-7, 7) + 1)).bfloat16(), w["mlp.down_proj"])
        return x

    def end(self, ends):
        out = [F.linear(norm(x.to(self.device), ends["post_adapter.final_norm_video.weight"] + 1), ends["post_adapter.final_linear_video.weight"]) for x in self.video]
        return torch.stack(out).movedim(-1, 0)


# ---- the whole step

LONG, LEAST, OVERLAP = 128, 40, 16                                    # latent frames of a part at the most (20 s of 25 fps) and at the least, and what two parts share
LEARNED = 1920 * 1088 // 256                                          # tokens of the largest picture that ran often. Above it: keys by rows, and the picture in parts
SHARED_SIDE, EDGE = 16, 4                                             # tokens that two parts of a picture share, and how many of them at a part's inner border don't count
LAYER, NEAR, SPARE = 2.4e9, 1.2e9, .8e9                               # bytes of the card: a layer as it comes and as it is used, the work at the least, what stays free


def sizes(tokens, plane):
    """Bytes of the clip's tokens, of their keys and values, and of those that one block row can see."""
    return tokens * WIDTH * 4, tokens * SHARED * DIM * 4, min(tokens, plane * BLOCK[0] * (2 * REACH + 1)) * SHARED * DIM * 4


def most(video, width, height):
    """Bytes of the card with which nothing has to wait in RAM. video: the latent that comes in."""
    plane = width * height // 256
    length = video.shape[1] if video.shape[1] > 1 else STILL
    return sum(sizes((2 * length - 1) * plane, plane)) + LAYER + NEAR + SPARE + 5.5e9


def ways(tokens, plane, free, row=0):
    """[((where the tokens wait, their precision), where the keys wait, blocks at once, tokens at once)] from the best way that fits to the one that needs least. tokens: of the clip, plane: of one moment, row: of one row."""
    x, kv, near = sizes(tokens, plane)
    some = [(x + kv + near, ("card", torch.float32), "card"), (kv + near, ("cpu", torch.float32), "card"), (near, ("cpu", torch.float32), "cpu")]
    if row and plane > LEARNED:
        some.append((2 * sizes(tokens, min(plane, row * BLOCK[1] * (2 * REACH + 1)))[2] + .3e9, ("cpu", torch.float32), "rows"))
    left = [(free - LAYER - NEAR - SPARE - need, *where) for need, *where in some]
    big = lambda room: (32, 16384) if room > 5e9 else (8, 4096)
    fit = [(*where, *big(room)) for room, *where in left if room >= 0]
    return [*fit, (("cpu", torch.float32), "cpu", 2, 2048)]


def in_ram(tokens, plane, free, row=0):
    """Bytes of RAM that the best way needs. row 0: without the keys."""
    (where, _), keys, *_ = ways(tokens, plane, free, row)[0]
    return 0 if where == "card" else tokens * WIDTH * 4 + (tokens * SHARED * DIM * 4 if row and keys != "card" and plane > LEARNED else 0)


def fill(plane, row):
    """The share of the free RAM that the tokens may take. Where their keys are not counted, it is smaller."""
    return .8 if row and plane > LEARNED else .6


def parts(length, plane, free, ram, most=0, row=0):
    """[(from, to)]: the clip in one, or in parts that share OVERLAP moments. length: of the large clip, in latent frames. free, ram: bytes. most: latent frames of a part, 0: chosen here.
    In one if its tokens fit on the card, or if it is short and the RAM takes them. A long clip is quicker in parts than with its tokens on their way between RAM and card."""
    fits = lambda n: ways(n * plane, plane, free)[0][0][0] == "card" or n <= LONG and in_ram(n * plane, plane, free, row) < fill(plane, row) * ram
    if not most and fits(length):
        return [(0, length)]
    steps = range(LONG, LEAST - 1, -BLOCK[0])
    size = max(LEAST, -(-most // BLOCK[0]) * BLOCK[0]) if most else next((n for n in steps if ways(n * plane, plane, free)[0][0][0] == "card"), None) or next((n for n in steps if fits(n)), LEAST)
    if size >= length:
        return [(0, length)]
    count = -(-(length - OVERLAP) // (size - OVERLAP))               # parts of about the same length, which begin where a block begins
    size = -(-(length + (count - 1) * OVERLAP) // (count * BLOCK[0])) * BLOCK[0]
    return [(a, min(length, a + size)) for a in range(0, length - OVERLAP, size - OVERLAP)]


def side(size, count, block=BLOCK[1]):
    """[(from, to)]: one side of the picture in at most `count` parts that share SHARED_SIDE tokens. They begin where a block begins, so every part has the blocks of the whole picture."""
    if count == 1 or size <= 2 * SHARED_SIDE:
        return [(0, size)]
    long = max(2 * SHARED_SIDE, -(-(size + (count - 1) * SHARED_SIDE) // (count * block)) * block)
    return [(a, min(size, a + long)) for a in range(0, size - SHARED_SIDE, long - SHARED_SIDE)]


def cuts(length, h, w, free, ram, most=0, pieces=0):
    """(moments, rows, columns), each [(from, to)], in which the clip is computed. pieces: parts of the picture, 0: chosen here, as few as card and RAM allow. The picture stays whole up to 1920 x 1088."""
    layout = 1, 1
    while True:
        rows, columns = side(h, layout[0]), side(w, layout[1])
        high, wide = rows[0][1], columns[0][1]
        now, plane = (parts(length, high * wide, free, ram, most, wide), rows, columns), high * wide
        if pieces:
            if len(rows) * len(columns) >= pieces or max(high, wide) <= 2 * SHARED_SIDE:
                return now
        else:
            tokens = plane * max(b - a for a, b in now[0])
            fits = in_ram(tokens, plane, free, wide) < fill(plane, wide) * ram and len(ways(tokens, plane, free, wide)) > 1
            if h * w <= LEARNED or fits or max(high, wide) <= 2 * SHARED_SIDE:
                return now
        layout = (layout[0], layout[1] + 1) if wide >= high else (layout[0] + 1, layout[1])


def shares(spans, edge=0):
    """The weight of every part for every moment. Where two overlap, one fades out while the other fades in; the outermost moments of a part, which miss their neighbours, count least.
    For the sides of a picture as well: there the outermost `edge` tokens don't count at all."""
    result = []
    fade = lambda n: ((torch.arange(n) + .5 - edge) / (n - 2 * edge)).clamp(0, 1)
    for i, (a, b) in enumerate(spans):
        w = torch.ones(b - a)
        if i:
            n = spans[i - 1][1] - a
            w[:n] = fade(n)
        if i + 1 < len(spans) and (n := b - spans[i + 1][0]) > 0:
            w[-n:] = 1 - fade(n)
        result.append(w)
    return result


def free_card(device):
    return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else float("inf")


@torch.inference_mode()
def predict(x, text, weights, device, way, check=lambda: None, progress=lambda layer: None, place=None):
    """x [48, T, h, w], text [tokens, 5120] -> what the model wants to take away from x."""
    tokens, keys, columns, piece = way
    ends, room = weights.ends(device), Room(device)
    with contextlib.closing(room), contextlib.closing(weights.layers(device, check)) as layers:
        work = Work(x, text, ends, device, room, (device if tokens[0] == "card" else "cpu", tokens[1]), device if keys == "card" else "cpu", columns, piece, check, keys == "rows", place)
        for i, layer in enumerate(layers):
            work.layer(layer)
            del layer
            progress(i + 1)
        out = work.end(ends)
        del work
        return out


@torch.inference_mode()
def refine(video, text, weights, width, height, seed, device, noise=NOISE, check=lambda: None, progress=lambda done, total: None, say=log.info, free=None, ram=float("inf"), most=0, pieces=0, large=False):
    """video [48, T, h, w] normalised -> [48, 2T - 1, height / 16, width / 16]. free, ram: bytes of the card and of the RAM that it may take. most: latent frames that are computed together, pieces: parts of
    the picture, 0: chosen here if `large`, for the sizes in BOXES. The other sizes keep the plan that they always had, so that a workflow gives the same clip again."""
    if video.shape[1] == 1:
        return refine(video.expand(-1, STILL, -1, -1), text, weights, width, height, seed, device, noise, check, progress, say, free, ram, most, pieces, large)[:, :1]
    x = start(video.cpu(), width, height, seed, noise)               # noise of the whole picture: its parts get their share of the same
    free, (t, h, w) = free_card(device) if free is None else free, x.shape[1:]
    large = large or pieces > 0
    spans, rows, columns = cuts(t, h, w, free, ram, most, pieces) if large else (parts(t, h * w, free, ram, most), [(0, h)], [(0, w)])
    if len(spans) > 1:
        say(f"The refiner computes this clip in {len(spans)} parts that overlap.")
    if (many := len(rows) * len(columns)) > 1:
        say(f"The refiner computes the picture in {many} parts that overlap{'' if pieces else ', because the RAM is too small for the whole picture'}.")
    while True:
        todo = [(*a, *b, *c) for a in zip(spans, shares(spans)) for b in zip(rows, shares(rows, EDGE)) for c in zip(columns, shares(columns, EDGE))]
        out, total = x.clone(), LAYERS * len(todo)
        try:
            for i, ((a, b), share, (up, down), high, (left, right), wide) in enumerate(todo):
                got = _one(x[:, a:b, up:down, left:right], text, weights, device, free, check, lambda layer: progress(i * LAYERS + layer, total), say, (up, left, h, w), large)
                out[:, a:b, up:down, left:right] -= got * share[:, None, None] * high[:, None] * wide
            break
        except TooLarge:
            many = len(rows) * len(columns)
            smaller = cuts(t, h, w, free, ram, most, many + 1)
            if len(smaller[1]) * len(smaller[2]) <= many:
                raise
            (spans, rows, columns), large = smaller, True
        say(f"Too little free memory for this part: again with the picture in {len(rows) * len(columns)} parts.")
    if not out.isfinite().all():
        raise Broken("The refiner gave values that are not numbers. Delete its files and press Download in 'MAGI-2 Home Refiner'.")
    return out


def _one(x, text, weights, device, free, check, progress, say, place=None, large=True):
    todo = ways(x[0].numel(), x[0, 0].numel(), free, x.shape[3] if large else 0)
    for i, way in enumerate(todo):
        try:
            return predict(x.to(device), text, weights, device, way, check, progress, place).float().cpu()
        except (torch.OutOfMemoryError, MemoryError):
            if i + 1 == len(todo):
                raise TooLarge("The card has too little free memory for it. Close other programs that use the card, or choose a smaller size, and press Run: only this is repeated.") from None
        gc.collect()                                                 # outside of `except`: the error held the tensors
        torch.cuda.empty_cache()
        say("The card is too full for this way: the refiner starts again in smaller pieces.")
