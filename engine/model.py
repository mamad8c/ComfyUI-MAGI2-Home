"""The full MAGI-2 on one card, for one clip or several of the same size.

The experts are 96% of the model. The loader (loader.py) brings them from the SSD, one head after the other, once for all clips. Everything else,
the trunk, is there in 8 bits: on the card, or in RAM as far as it does not fit (trunk.py)."""
import torch
import torch.nn.functional as F

from . import alike, experts, fewer, kernels as k, nearby, own_noise
from .trunk import Shuttle, layer_keys, layer_sizes
from .layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH, FPS, lengths, noise, rope, time_features, tokens
from .order import follow, places
from .when import forgets, hides, looks
from .sharper import sharper

CHUNK = 8192


class Matrix:
    """An INT8 matrix with one scale per output row. Four layers have one matrix each for video, sound and text."""
    def __init__(self, file, key, rows, device):
        w, s = file.tensor(key + ".weight").to(device), file.tensor(key + ".weight_scale").to(device)
        self.mods = len(w) // rows
        self.parts = [(w[i * rows:(i + 1) * rows], s[i * rows:(i + 1) * rows]) for i in range(self.mods)]

    def __call__(self, kind=0):
        return self.parts[kind if self.mods > 1 else 0]


def pick(w, kind):
    return w[kind if len(w) > 1 else 0]


class Layer:
    """lora: what LoRAs add to this layer's matrices, see lora.py. order: (moved, place), if the experts lie in another order, see order.py."""
    place = None                                                    # [head][expert] -> where it lies

    def __init__(self, file, i, device, lora=None, active=None, order=None):
        self.lora = lora or {}
        name = f"block.layers.{i}."
        get = lambda key, *shape: file.tensor(f"{name}{key}.weight").to(device).view(-1, *shape).contiguous()
        dense = lambda key, rows: Matrix(file, name + key, rows, device)
        self.i, self.moe = i, i in EXPERT_LAYERS
        self.norm, gate = get("attention.pre_norm", WIDTH), get("attention.linear_g", 64, WIDTH)
        self.gate = [(pick(gate, m) * pick(self.norm, m)).contiguous() for m in range(max(len(gate), len(self.norm)))]
        self.qkv, self.proj = dense("attention.linear_qkv", 10240), dense("attention.linear_proj", WIDTH)
        self.q_norm, self.k_norm = get("attention.q_norm", 128), get("attention.k_norm", 128)
        self.sinks = file.tensor(name + "attention.sinks").to(device)
        self.mixers = [(get(n + ".proj", 24, STREAMS * WIDTH), file.tensor(f"{name}{n}.bias").to(device).float().contiguous()) for n in ("mhc_attn", "mhc_mlp")]
        self.mlp_norm = get("mlp.pre_norm", WIDTH)
        if self.moe:
            self.split, self.merge = dense("mlp.split_linear", 8192), dense("mlp.merge_linear", WIDTH)
            self.ffn = [(dense("mlp.shared_gate_up_proj", 4096), dense("mlp.shared_down_proj", WIDTH)),
                        (dense("mlp.modality_gate_up_proj", 4096), dense("mlp.modality_down_proj", WIDTH))]
            self.router, bias = get("mlp.moe_mlp.router", 256, 512).bfloat16().contiguous().view(4096, 512), file.tensor(name + "mlp.moe_mlp.router.expert_bias").to(device).contiguous().view(-1)
            if order:
                moved, place = order
                self.place = place[i - EXPERT_LAYERS[0]].tolist()
                if moved is not None:
                    self.router, bias = follow(moved[i - EXPERT_LAYERS[0]], self.router, bias)
                if active is not None:
                    active = active.gather(-1, place.argsort(-1).to(active.device))
            self.bias = fewer.masked(bias, i, active)
        else:
            self.ffn = [(dense("mlp.gate_up_proj", 32768), dense("mlp.down_proj", WIDTH))]


def attention(layer, x, clip):
    """x [T, 6144] -> [T, 6144], in place."""
    T, sizes = len(x), clip.sizes
    g, start = torch.empty((T, 64), device=x.device), 0
    for kind, n in enumerate(sizes if len(layer.gate) > 1 else [T]):
        k.gates(x[start:start + n], layer.gate[kind], g[start:start + n])
        start += n
    xq, sx = k.quant_in(x, layer.norm, sizes)
    lora, lora_out = layer.lora.get("attention.linear_qkv"), layer.lora.get("attention.linear_proj")
    if layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1:
        packed = k.qkv8(xq, sx, *layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous(), clip.rope, lora=lora and (lora.down(x, sizes, layer.norm), lora.part()[1]))
        del xq, sx
        out = nearby.attend(k, packed, layer.sinks, T, g, clip.near) if getattr(clip, "close", False) else k.attend8(packed, layer.sinks, T, g)
        del packed
        more = lora_out and lora_out.down(out, sizes)
        xq, sx = k.quant_blocks(out)
        del out
        k.mm8(xq, sx, *layer.proj(), dst=x, bm=256)
        return lora_out.up(more, x, sizes) if lora_out else x
    more = lora and lora.down(x, sizes, layer.norm)
    q, key, v = x.new_empty((64, T, 128)), x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    start = 0
    for kind, n in enumerate([T] if layer.qkv.mods == 1 else sizes):
        if n:
            sl = slice(start, start + n)
            raw = k.mm8(xq[sl], sx[sl], *layer.qkv(kind))
            if lora:
                lora.up(more[sl], raw, sizes if layer.qkv.mods == 1 else [n if j == kind else 0 for j in range(3)])
            k.norm_rope(raw, 0, 64, pick(layer.q_norm, kind), clip.rope, q, start)
            k.norm_rope(raw, 8192, 8, pick(layer.k_norm, kind), clip.rope, key, start)
            v[:, sl] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
            del raw
        start += n
    del xq, sx, more
    if getattr(clip, "close", False):
        out = nearby.attend(k, (*k.quantise(q, 0), *k.pack(key, False), *k.pack(v, True)), layer.sinks, T, g, clip.near)
    else:
        out = k.attention8(q, key, v, layer.sinks, g)
    del q, key, v
    more = lora_out and lora_out.down(out, sizes)
    xq, sx = k.quant_blocks(out)
    del out
    start = 0
    for kind, n in enumerate([T] if layer.proj.mods == 1 else sizes):
        if n:
            k.mm8(xq[start:start + n], sx[start:start + n], *layer.proj(kind), dst=x[start:start + n], bm=256)
        start += n
    return lora_out.up(more, x, sizes) if lora_out else x


def gated_up(xq, sx, w, sw, part=None, kind=0, x=None, norm=None, keep=None):
    """k.gated_up for tokens of one kind, with a LoRA on this matrix (part) or on the next one (keep). Returns its result, and A(x) of the next one."""
    if part is None and keep is None:
        return k.gated_up(xq, sx, w, sw), None
    a, b = part.part(kind) if part else (None, None)
    return k.gated_up_lora(xq, sx, w, sw, part and (k.lora_in(x, a, norm[kind if len(norm) > 1 else 0]), b), keep and keep.part(kind)[0])


def feed_forward(layer, x, sizes, split=True):
    """x [T, 6144] -> the feed-forward result [T, 6144] and, in layers with experts, their input [T, 8192], unless split is False."""
    xq, sx = k.quant_in(x, layer.mlp_norm, sizes)
    ff, start = torch.empty_like(x), 0
    (up, down), extra = layer.ffn[0], layer.ffn[1] if layer.moe else None
    names = ("mlp.shared_gate_up_proj", "mlp.shared_down_proj", "mlp.modality_gate_up_proj", "mlp.modality_down_proj") if extra else ("mlp.gate_up_proj", "mlp.down_proj")
    lora = [layer.lora.get(name) for name in names]
    for kind, n in enumerate(sizes):
        if n:
            sl, only = slice(start, start + n), [n if j == kind else 0 for j in range(3)]
            a, after = gated_up(xq[sl], sx[sl], *up(kind), lora[0], kind, x[sl], layer.mlp_norm, lora[1])
            if extra:
                b, after_b = gated_up(xq[sl], sx[sl], *extra[0](kind), lora[2], kind, x[sl], layer.mlp_norm, lora[3])
                k.down(a, *down(kind), b, *extra[1](kind), out=ff[sl])
                if lora[3]:
                    lora[3].up(after_b, ff[sl], only)
            else:
                k.down(a, *down(kind), out=ff[sl])
            if lora[1]:
                lora[1].up(after, ff[sl], only)
        start += n
    if not layer.moe or not split:
        return ff, None
    src, lora = k.mm8(xq, sx, *layer.split(), bm=256), layer.lora.get("mlp.split_linear")
    return ff, lora.up(lora.down(x, sizes, layer.mlp_norm), src, sizes) if lora else src


def turn(clip, level):
    """Before a step: which LoRAs have started at this noise level. level: one number, or one per token."""
    some = getattr(clip, "stages", None)
    if some:
        level = float(level.max() if torch.is_tensor(level) else level)
        clip.loras = [loras for i, (at, loras) in enumerate(some) if not i or level <= at][-1]


class Clip:
    """One clip: its tokens, positions, text, references and first noise. Reference pictures and videos stand behind the video, reference
    sounds behind the sound: every kind stays together, as the layers want it."""
    sparse = None                                                    # what the attention node chose, sparse.Sparse
    loras = None                                                     # {layer: {part: Lora}} of this clip alone, instead of the model's: together.py
    stages = None                                                    # [(noise level, LoRAs)] if they change on the way: when.timed()
    hidden, pictures, pictures_after = False, 0, 0.                  # whether this step sees only noise in the place of the reference pictures: when.hides()
    near, close = None, False                                        # which keys the queries of a long clip see, and whether they do in this step: nearby.py
    against = None                                                   # its negative prompt, against.Against
    second = None                                                    # a second sound that the picture doesn't hear, second_sound.Second
    forgot = False                                                   # whether this step sees only noise in the place of the memory: when.forgets()
    look = None                                                      # what the sound's own steps need of a step, sound_steps.Look
    new = None                                                       # [T, H, W] cells that begin from pure noise, where the others begin from a given clip: steps.sample()

    def __init__(self, model, text, width, height, seconds, seed, fps=FPS, start=None, refs=None, frames=None, sound=None, new=None):
        """frames: given latent frames, {number: [48, 1, h, w]}. sound: the given one, [up to A, 64], NaN where there is none."""
        self.new, self.about = new, (text, seconds, seed, fps, refs, sound)
        t, a = lengths(seconds, fps)
        self.grid = t, height // 16, width // 16
        self.V, self.A = t * self.grid[1] * self.grid[2], a
        self.refs = [torch.cat(rows) if rows else None for rows in ((alike.rows(refs, tokens), refs.audios) if refs else ([], []))]
        more = [0 if rows is None else len(rows) for rows in self.refs]
        self.S = self.V + more[0]                                  # where the sound begins
        self.sizes, self.stretches = [self.S, a + more[1], len(text)], fewer.stretches(seconds)
        self.T = sum(self.sizes)
        self.rope = alike.positions(rope(self.grid, a, len(text), model.device, fps, refs), refs, self.V)
        self.words, self.text = text, model.project(text)
        if start is None:
            self.video, self.audio = own_noise.of_clip(self.grid, a, seed, refs, frames, sound, model.device)
        else:
            self.video, self.audio = (x.detach().to(model.device, torch.float32, copy=True) for x in start)
            if tuple(self.video.shape) != (48, *self.grid) or tuple(self.audio.shape) != (a, 64):
                raise ValueError(f"The noise must have the shapes {(48, *self.grid)} and {(a, 64)}, not {tuple(self.video.shape)} and {tuple(self.audio.shape)}.")
        self.frames, self.sound = frames or {}, sound
        if refs and refs.images and getattr(refs, "pictures_after", 0.):
            self.pictures_after = refs.pictures_after
            self.pictures = sum(len(rows) for rows in alike.rows(refs, tokens)[:len(refs.images)])
            self.dark = noise((48, self.pictures), seed, "hidden_pictures", model.device).T.to(self.refs[0])
        self.soft, self.until, self.past = *((getattr(refs, "soft", 0.), getattr(refs, "until", 1.)) if getattr(refs, "before", None) is not None else (0., 1.)), 0
        if self.soft or self.until < 1:
            self.past = alike.last(refs)
        if not self.past:                                          # it only hears the old clip
            self.until = 1.
        if self.until < 1:
            self.blank = torch.cat((self.refs[0][:-self.past], noise((48, self.past), seed, "memory_blank", model.device).T.to(self.refs[0])))
        self.loose = [i for i in self.frames if self.soft and i - 1 not in self.frames and i + 1 not in self.frames]      # given pictures that stand alone
        if self.soft:                                              # the old clip's memory is the last video, the given pictures follow in steps.py: with a little noise, contrast doesn't climb in the new part. Frames in a row stay as they are: there the noise left coloured patches in the first half second of the new part
            if self.past:
                rows = self.refs[0][-self.past:]
                rows.mul_(1 - self.soft).add_(noise((48, self.past), seed, "memory_video", rows.device).T.to(rows), alpha=self.soft)
            self.rough = {i: x * (1 - self.soft) + noise(tuple(x.shape), seed, f"given_video_{i}", x.device).to(x) * self.soft if i in self.loose else x for i, x in self.frames.items()}


class Model:
    look = staticmethod(lambda layer: None)                         # with several clips: called after each one's part of a layer, before the next one takes memory

    def __init__(self, file, device="cuda", check=lambda: None, trunk=None, loras=None, active=None, top_k=8, order=None):
        """trunk: the layers that wait in RAM, see trunk.py. All others stay on the card. loras: {layer: {part: Lora}}, always on the card. active: [36, 16, 256] bool mask from fewer.py, or None. top_k: experts per token (1..8). order: see order.py."""
        self.loras, self.active, self.top_k, self.order = loras or {}, active, top_k, order
        self.device, self.text, self.energy, away = torch.device(device), {}, {}, trunk.away if trunk else []
        keys, rest = layer_keys(file)
        sizes, file = layer_sizes(file), file.load(self.device, check, keys=rest + [key for i in range(LAYERS) if i not in away for key in keys[i]])
        f = lambda key: file.tensor(key).to(device)
        self.embed = {n: (f(f"pre_adapter.{n}_embedder.weight"), f(f"pre_adapter.{n}_embedder.bias")) for n in ("video", "audio", "text")}
        self.final = [f(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
        self.layers = {i: Layer(file, i, device, self.loras.get(i), self.active, self.order) for i in range(LAYERS) if i not in away}
        self.shuttle = Shuttle(trunk, sizes, self.device) if away else None

    def rest(self):
        """Between two clips: only the trunk stays on the card."""
        if self.short is not None:
            for c in getattr(self.short, "crew", ()):
                if getattr(c, "kept", None) is not None:
                    c.kept.clear()
            self.short = None
        self.text, self.energy, self.loras, self.stages, self.second, self.parts, self.known = {}, {}, {}, None, None, None, ()
        self.embed.pop("text", None)
        for name in ("look", "sets", "seconds"):
            self.__dict__.pop(name, None)
        for layer in self.layers.values():
            layer.lora = {}
        if self.shuttle is not None:
            self.shuttle.stream.synchronize()                        # the first layer of the next clip is on its way
        return self

    def again(self, file, check, loras=None, top_k=8):
        """For the next clip. Only the text's matrix is read, see project()."""
        self.top_k = top_k
        names = [f"pre_adapter.text_embedder.{n}" for n in ("weight", "bias")]
        read = file.load(self.device, check, keys=names)
        self.embed["text"], self.loras = tuple(read.tensor(name).to(self.device) for name in names), loras or {}
        for i, layer in self.layers.items():
            layer.lora = self.loras.get(i) or {}
        return self

    def bytes(self):
        """What it takes of the card, as PyTorch divides it: in blocks of 2 MB."""
        found, some = {}, [self.embed, self.final, self.layers, self.shuttle and self.shuttle.room]
        while some:
            x = some.pop()
            if torch.is_tensor(x):
                found[x.untyped_storage().data_ptr()] = x.untyped_storage().nbytes()
            else:
                some += x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else vars(x).values() if isinstance(x, (Layer, Matrix)) else ()
        return sum(-(-n // (2 << 20)) * (2 << 20) if n > 1 << 20 else n for n in found.values())

    def leave(self):
        """Gives the card back for a while. back() loads everything again."""
        self.embed, self.final, self.layers, self.shuttle, self.energy = {}, [], {}, None, {}                # the LoRAs stay: they are small

    def back(self, file, check, trunk):
        texts = self.known
        self.__init__(file, self.device, check, trunk, self.loras, **fewer.given(self), **({"top_k": self.top_k} if self.top_k != 8 else {}), **({"order": self.order} if self.order else {}))
        self.project(*texts)

    def project(self, *texts):
        """The text in the width of the model. Its matrix (0.5 GB) goes after the first call: give the texts of all clips together."""
        if "text" in self.embed:
            matrix, self.known = self.embed.pop("text"), texts
            self.text = {id(t): F.linear(t.to(self.device).float(), *matrix).bfloat16() for t in texts}
        return self.text[id(texts[0])]

    parts = None                                                    # parts.Parts for clips that are computed in pieces
    second = None                                                   # the LoRAs of a second sound, see second_sound.load()
    short = None                                                    # shortcuts.Shortcuts: steps that take results of an earlier one
    active = None                                                   # the experts that all clips use, see fewer.py. None: all
    top_k = 8                                                       # experts per token per head (8, 7 or 6)
    order = None                                                    # of experts that lie elsewhere in their head, see order.py

    def layer(self, i):
        return self.layers.get(i) or Layer(self.shuttle.get(i), i, self.device, self.loras.get(i), self.active, self.order)

    def layer_done(self, i):
        if i not in self.layers:
            self.shuttle.done(i)

    def note(self, plan, layer, head, found):
        """What each expert added in this step to each clip, for video, sound and text: the next step's plan follows it. All clips count the same."""
        self.energy[head] = found[0] if len(found) == 1 else sum(e / e.sum(-1, keepdim=True).clamp_min(1) for e in found)
        if len(self.energy) == HEADS:
            plan.saw(layer - 2, torch.stack([self.energy.pop(h) for h in range(HEADS)]))

    def embed_state(self, c, video, audio, tv, ta):
        """The four residual streams [T, 4 * 6144] at the start of a step. tv, ta: the noise levels, one number or one per token.
        References are clean, at time 0. Only a continued clip's memory may have a little noise, or be nothing but noise, as the pictures can be in the first steps."""
        s = torch.empty((c.T, STREAMS * WIDTH), device=self.device, dtype=torch.bfloat16)
        times = torch.zeros(c.T, device=self.device)
        times[:c.V], times[c.S:c.S + c.A] = tv, ta
        for name, rows, more, first in (("video", tokens(video), looks(c, times), 0), ("audio", audio, c.refs[1], c.S)):
            rows = (rows if more is None else torch.cat((rows, more))).float()
            for p in range(0, len(rows), CHUNK):
                part = rows[p:p + CHUNK]
                s[first + p:first + p + len(part)] = F.linear(part, *self.embed[name]).bfloat16()
        s[c.T - len(c.text):] = c.text
        s[:, :64] = time_features(64, times).bfloat16()
        return s

    def step(self, clips, states, tv, ta, plan, loader, tick, schedule_level=None):
        """One pass over the whole model: the velocities of video and sound of every clip, and of its second sound if it has one. The clips take turns in
        every layer and share each head of experts. `tick` runs after every layer and may raise. tv, ta: the noise levels of video and sound, or lists with those of
        every clip. schedule_level gives the generation's video noise level when given frames have noise of their own or cover the whole video.
        A plan with split() and note() gives every clip bits of its own."""
        each = lambda t: t if isinstance(t, list) else [t] * len(clips)
        for c, t, level in zip(clips, each(tv), each(schedule_level)):
            level = t if level is None else level
            turn(c, level)
            if getattr(c, "second", None):
                turn(c.second, level)
            c.forgot, c.hidden = forgets(c, level), hides(c, level)
            nearby.begin(c, level)
            if getattr(c, "look", None):
                c.look.begin(level)
            if c.sparse:
                c.sparse.begin(level, getattr(c, "close", False))
        if self.parts:
            return self.parts.step(self, clips, states, tv, ta, plan, loader, tick)
        streams = [self.embed_state(c, *state[:2], *t) for c, state, *t in zip(clips, states, each(tv), each(ta))]
        crew = [*clips, *(c.against for c, t in zip(clips, each(tv)) if getattr(c, "against", None) and c.against.on(t))]      # negative prompts go through the layers behind the clips
        streams += [c.streams() for c in crew[len(clips):]]
        more = {c.second: c.second.streams(self, c.second.begins(state), t) for c, state, t in zip(clips, states, each(ta)) if getattr(c, "second", None)}         # and second sounds
        crew, streams, more = [*crew, *more], [*streams, *more.values()], list(more)
        short = self.short and self.short.begin(clips, level, crew)  # all clips of one call are at the same step
        split, note, bias = getattr(plan, "split", None), getattr(plan, "note", None), getattr(plan, "bias", None)
        want = plan.want if getattr(plan, "own", None) else None     # auto of 'experts': see fewer.py
        done = [None] * len(crew)                                   # per clip, results of the last two branches with their mixing weights, not
        #                                                             yet in its streams: both are added together, so those are written once a layer
        for i in range(LAYERS):
            layer = self.layer(i)
            if short and layer.moe and (short.skip or i == short.layers[0] and short.look(streams)):
                del layer
                self.layer_done(i)
                tick()
                continue
            again = short and layer.moe and short.reuse              # the experts' results of an earlier step
            shared, waiting, asked = layer.lora, [], []
            has = lambda c: shared if getattr(c, "loras", None) is None else c.loras.get(i, {})
            own = [c.lora(i, has(c.clip)) if c in more else has(c) for c in crew]

            def mixed(j):
                last, done[j] = done[j] or (None, None), None
                if short and last[1]:
                    short.passed(j, last)
                x = k.mix(streams[j], last[1], layer.mixers[0], crew[j].sizes, last[0])
                if short and not layer.moe:
                    short.after(j, streams[j])
                return x
            for j, c in enumerate(crew):
                layer.lora, s = own[j], streams[j]
                if j < len(clips):
                    x, post, res = mixed(j)
                    if getattr(c, "look", None) and c.look.on:
                        c.look.see(layer, x)
                    seen = sharper(layer, c)
                    if more and c.second:
                        at = crew.index(c.second)
                        c.second.attention(seen, x, mixed(at), own[at])
                    usual = lambda: c.sparse(seen, x, c, attention) if c.sparse else attention(seen, x, c)
                    beside = crew.index(c.against) if getattr(c, "against", None) in crew[len(clips):] else None
                    usual() if beside is None else c.against.attention(seen, x, c, mixed(beside), usual)
                else:
                    (x, post, res), c.first = c.first, None
                first = x, post, res
                x, post, res = k.mix(s, None, layer.mixers[1], c.sizes, first)
                ff, src = feed_forward(layer, x, c.sizes, False) if again else feed_forward(layer, x, c.sizes)
                del x
                if again:
                    done[j] = first, (ff, post, res)
                elif layer.moe:
                    src = src.view(-1, HEADS, 512).contiguous()      # every head's rows are replaced by its result
                    waiting.append((src, *k.route_all(src, layer.router, bias(layer.i - 2, layer.bias) if bias else layer.bias, ROUTE_SCALE, *(() if self.top_k == 8 else (self.top_k,)))))
                    if want and j < len(clips):
                        asked.append(fewer.wanted(src, layer.router, layer.bias, ROUTE_SCALE, c.sizes, 0, self.top_k, c.stretches))
                    done[j] = first, (ff, post, res)
                else:
                    k.mix(s, (ff, post, res), first=first)
                del ff, post, res, first, src
                self.look(i)
            if asked:
                want(layer.i - 2, torch.stack(asked))
            if again:
                for j, c in enumerate(crew):
                    q, scale, low = short.again(c, i)
                    if low is not None:
                        own[j]["mlp.merge_linear"].up(low, done[j][1][0], c.sizes)
                    k.mm8(q, scale, *layer.merge(), out=done[j][1][0], bm=256)
                    del q, scale, low
                    self.look(i)
            elif layer.moe:
                for h in range(HEADS):
                    bank = loader.get((layer.i, h))
                    changed, found = [o["experts"] if "experts" in o and h in o["experts"].heads else None for o in own], [None] * len(crew)
                    for level, some in split(layer.i - 2, h, bank["level"]) if split and "decode" not in bank else [(bank["level"], range(len(crew)))]:
                        weights = bank["decode"]() if "decode" in bank else experts.decode_planes(bank["data"], bank["where"], level, bank["side"])
                        if more:                                      # a second sound gets the same bits as its clip
                            some = sorted({*some, *(crew.index(clips[j].second) for j in some if j < len(clips) and clips[j].second)})
                        before = {j: waiting[j][0][:, h].clone() for j in some if changed[j]}
                        for j in some:
                            src, tok, w, counts = waiting[j]
                            found[j] = experts.add_head(weights, src, h, tok[h], w[h], counts[h], crew[j].sizes)                      # in place
                        for j, x in before.items():
                            src, tok, w, counts = waiting[j]
                            changed[j].add(weights, x, h, tok[h], w[h], counts[h], src[:, h], *places(layer, h))
                        weights = src = tok = w = counts = before = x = None                    # else .5 GB would stay on the card through the next layer
                    del found[len(clips):]                                    # the plan for the next step follows the clips alone
                    note(layer.i - 2, h, found) if note else self.note(plan, layer.i, h, found)
                    loader.release()
                    del bank
                for j, c in enumerate(crew):
                    lora = own[j].get("mlp.merge_linear")
                    low = lora and lora.down(waiting[j][0].flatten(1), c.sizes)
                    if lora:
                        lora.up(low, done[j][1][0], c.sizes)
                    q, scale = k.quant_blocks(waiting[j][0].flatten(1))
                    waiting[j] = None
                    if short and short.keeping and short.choice.way == "balanced":
                        short.keep(c, i, q, scale, low)
                    k.mm8(q, scale, *layer.merge(), out=done[j][1][0], bm=256)
                    del q, scale, low
                    self.look(i)
            layer.lora = shared
            del layer
            self.layer_done(i)
            tick()
        if short:
            short.end()
        return [(*self.velocities(c, s), *([self.velocity(streams[crew.index(c.second)], 1)] if more and c.second else [])) for c, s in zip(clips, streams)]

    def velocities(self, c, s):
        return self.velocity(s[:c.V], 0).reshape(*c.grid, -1).permute(3, 0, 1, 2), self.velocity(s[c.S:c.S + c.A], 1)

    def velocity(self, s, kind):
        """From the streams of some tokens at the end of a step. kind: 0 for video, 1 for sound."""
        out = []
        for p in range(0, len(s), CHUNK):
            t = s[p:p + CHUNK].float()
            out.append(F.linear(t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6), self.final[kind]))
        return torch.cat(out)
