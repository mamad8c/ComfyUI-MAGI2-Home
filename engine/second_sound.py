"""A second sound in the same generation, for a LoRA that changes the sound: 'beside the picture' in 'Load LoRA'.

Picture and sound are made together, and the picture hears the sound: with another sound, a foot comes down at another moment. So here the picture goes on hearing MAGI-2's own sound, as it would without this LoRA,
and stays the same to the bit. Beside it, a second sound starts from the same noise and gets the LoRA. In attention it meets the picture, the references and the words as they are in this very pass, and itself,
but not the first sound. Nothing in the clip meets the second one. It is the one that comes out. It has as many tokens as the clip's sound, about one in a hundred of all.

A LoRA can also work on MAGI-2's own sound, if its file asks for that ("on_own_sound", see lora_sets.py). In its steps the second sound's tokens hold the clip's own sound as it is then, and what the step
changes in it, with the LoRA, goes to the second one. So the LoRA always finds the sound that fits this picture, and words stay at their moment however many steps there are and however strong it is."""
import copy

import torch
import torch.nn.functional as F

from . import experts, kernels as k
from .layout import HEADS, ROUTE_SCALE, STREAMS, WIDTH, time_features
from .lora import Lora, apart, stages, strengths
from .order import places
from .when import on_own, sets, timed

CHUNK, TILE = 8192, 128                                              # rows of one product, as in model.py, and keys that share one scale
KEYS, VALUES = slice(8192, 9216), slice(9216, 10240)                 # the rows of the matrix that make them. Kernels are compiled for these and for all rows, not for other parts
BLOCK = 256                                                          # tokens of one block of the kernels that make queries: a token gets its last digit by its place in the block
INSTEAD = ("Sound beside the picture: this LoRA works with the picture, so the picture changes a little. ComfyUI's own samplers and a cfg above 1 cannot make a second sound yet. "
           "euler, uni_pc, res_multistep and dpmpp_2m with cfg 1 can.")


class Own(dict):
    """{layer: {part: Lora}} that only the second sound gets in some steps. on_own: whether these steps work on MAGI-2's own sound."""
    on_own = False


def load(specs, trunk, device, log):
    """What lora.stages() gives for the LoRAs of the second sound, None if there are none. Only the sound's part of them stays on the card."""
    own, out = [dict(s, kinds=tuple(x * s["on_own"] for x in strengths(s))) if on_own(s) else s for s in apart(specs)[1]], []
    for (step, found), (_, some) in zip(stages(own, trunk, device, log), sets(own)) if own else ():
        out.append((step, Own({i: {name: Lora([x.part(1)]) for name, x in parts.items() if name != "experts"} for i, parts in found.items()})))
        out[-1][1].on_own = any(on_own(own[i]) for i in some)        # one that asks for it is enough
    return out or None


def give(clip, found, levels):
    """A second sound for this clip. found: from load(). levels: the video's noise levels, as for clip.stages."""
    if found:
        clip.second = Second(clip, found[0][1], timed(found, levels))


def with_picture(specs):
    """These LoRAs as if they had been loaded 'with the picture', for what cannot make a second sound."""
    return [{name: x for name, x in s.items() if name not in ("beside", "on_own")} for s in specs or ()]


class Second:
    """The second sound of one clip: its tokens travel through Model.step like a small clip, behind it."""
    sparse = against = second = first = None                         # first: the result of attention, until its turn in the layer

    def __init__(self, clip, loras, some=None):
        """loras: {layer: {part: Lora}} that only this sound gets, and some: [(noise level, such LoRAs)] if they change on the way, see when.turn()."""
        self.clip, self.T, self.sizes, self.loras, self.stages = clip, clip.A, [0, clip.A, 0], loras, some

    def begins(self, state):
        """The sound that these tokens hold in this step. state: video, the clip's own sound, the second one. What comes back is for the second one in any case, see steps.py."""
        return state[1 if getattr(self.loras, "on_own", False) else 2]

    def streams(self, model, sound, level):
        """Model.embed_state for these tokens. level: the noise level of the sound, one number or one per token."""
        more, times = self.clip.refs[1], torch.empty(self.T, device=sound.device)
        rows = (sound if more is None else torch.cat((sound, more))).float()                       # the same products as for the clip's sound
        s, times[:] = torch.cat([F.linear(rows[p:p + CHUNK], *model.embed["audio"]).bfloat16() for p in range(0, self.T, CHUNK)])[:self.T], level
        s[:, :64] = time_features(64, times).bfloat16()
        return s

    def lora(self, i, usual):
        """The LoRAs of layer i for these tokens: the sound's part of what the clip has there, and their own."""
        more = self.loras.get(i, {})
        out = {name: x for name, x in usual.items() if name == "experts"}
        for name in {**usual, **more}:
            if name != "experts":
                a, b = zip(*(x[name].part(1) for x in (usual, more) if name in x))
                out[name] = Lora([(a[0], b[0]) if len(a) == 1 else (torch.cat(a), torch.cat(b, 1))])
        return out

    def attention(self, layer, x, mixed, lora):
        """Before the clip's own attention. x [T, 6144]: the clip's input, which stays as it is. mixed: (input, post, res) of these tokens in this branch. lora: from lora(); layer.lora has the clip's."""
        (y, *rest), clip, a, b = mixed, self.clip, self.clip.S, self.clip.S + self.T
        was = x[a:b].clone()
        x[a:b] = y                                                   # these stand where the first sound does
        q, gate, key, v = products(layer, x, clip.sizes, clip.rope, a, b, lora)
        x[a:b] = was
        self.first = attend(layer, q, gate, key if isinstance(key, tuple) else k.pack(key, False), k.pack(v, True), clip.T, lora, True), *rest


def pick(w, kind):
    return w[kind if len(w) > 1 else 0]


def products(layer, x, sizes, rope, a, b, lora):
    """From x, the input of a layer's attention. For its tokens a to b, which are sound and have LoRAs of their own: queries in 8 bits, and gates. For all of x: keys, packed if the layer has one matrix for all kinds,
    else in 16 bits, and values in 16 bits. layer.lora: for the other tokens. The same arithmetic as in model.attention(), so without own LoRAs these are the same bits. x begins at a multiple of 128."""
    T, usual, own = len(x), layer.lora.get("attention.linear_qkv"), lora.get("attention.linear_qkv")
    gate, (xq, sx) = k.gates(x[a:b], pick(layer.gate, 1), torch.empty((b - a, 64), device=x.device)), k.quant_in(x, layer.norm, sizes)
    if layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1:
        (w, sw), low, n, s = layer.qkv(), None, b - a, a // BLOCK * BLOCK
        if own:                                                      # one low rank for all tokens: that of the clip, then that of these tokens alone, which is 0 for the others
            down, up = own.part()
            h = torch.zeros((T, len(down)), device=x.device)
            if usual:
                h[:, :len(usual.part()[0])] = usual.down(x, sizes, layer.norm)
            h[a:b] = k.lora_in(x[a:b], down, pick(layer.norm, 1))
            low = h, up
        q = []
        for near in k.queries8(xq[s:b], sx[s:b], w, sw, layer.q_norm[0].contiguous(), rope[s:b], low and (h[s:b], up)):          # from the beginning of the block, as in the clip
            q.append(near.new_zeros((64, k.cdiv(n, 128) * 128, *near.shape[2:])))
            q[-1][:, :n] = near[:, a - s:b - s]
        return q, gate, k.keys8(xq, sx, w, sw, layer.k_norm[0].contiguous(), rope, low), k.values16(xq, sx, w, sw, low).view(T, 8, 128).transpose(0, 1).contiguous()
    key, v, end = x.new_empty((8, T, 128)), x.new_empty((8, T, 128)), sizes[0] + sizes[1]
    for kind, first, last, some in ((0, 0, sizes[0], usual), (1, sizes[0], a, usual), (1, a, b, own), (1, b, end, usual), (2, end, T, usual)):
        if first < last:
            sl, (w, sw) = slice(first, last), layer.qkv(kind)
            low = some and k.lora_in(x[sl], some.part(kind)[0], pick(layer.norm, kind))

            def raw(rows=slice(None)):
                out = k.mm8(xq[sl], sx[sl], w[rows], sw[rows])
                return k.lora_out(low, some.part(kind)[1][rows], out) if some else out
            if first == a:
                q = x.new_empty((64, b - a, 128))
                k.norm_rope(raw(), 0, 64, pick(layer.q_norm, 1), rope[a:b], q, 0)
            k.norm_rope(raw(KEYS), 0, 8, pick(layer.k_norm, kind), rope, key, first)
            v[:, sl] = raw(VALUES).view(-1, 8, 128).transpose(0, 1)
    return k.quantise(q, 0), gate, key, v


def attend(layer, q, gate, key, v, T, lora, whole=False):
    """The rest of model.attention() for these queries. key, v: of all T tokens, packed. whole: the clip isn't computed in pieces, see k.attend_part()."""
    out, last = k.attend_part(*q, *key, *v, layer.sinks, T, gate, whole), lora.get("attention.linear_proj")
    y = k.mm8(*k.quant_blocks(out), *layer.proj(1), bm=256)
    return k.lora_out(k.lora_in(out, last.part()[0]), last.part()[1], y) if last else y


class InPieces:
    """The second sound of a clip that is computed in pieces, for one step: what Model.step does for its tokens, as parts.py goes through the layers. Every part of the work can be done again if the card is full."""
    def __init__(self, parts, model, second, sound, level):
        self.parts, self.model, self.second, self.clip, self.sizes = parts, model, second, second.clip, second.sizes
        self.s, self.last, self.x = parts.safe(lambda: second.streams(model, sound, level)), None, None
        a, b = self.clip.S, self.clip.S + second.T
        self.start, self.end = a // TILE * TILE, min(self.clip.T, k.cdiv(b, TILE) * TILE)       # the tokens whose keys share a scale with these
        self.a, self.b = a - self.start, b - self.start

    def begin(self, layer):
        """Before the clip's attention. layer.lora: the clip's LoRAs."""
        def work():
            first, last = self.last or (None, None)
            return self.second.lora(layer.i, layer.lora), self.s.new_empty((self.end - self.start, WIDTH)), *k.mix(self.s, last, layer.mixers[0], self.sizes, first)
        self.lora, self.near, self.x, self.post, self.res = self.parts.safe(work)
        self.last, self.near[self.a:self.b] = None, self.x

    def see(self, x, start):
        """x: the input of attention of the clip's tokens from `start` on."""
        if self.near is None:                                        # the clip's attention begins again: this one is done
            return
        for first, last in ((self.start, self.clip.S), (self.start + self.b, self.end)):            # all around the first sound
            i, j = max(start, first), min(start + len(x), last)
            if i < j:
                self.near[i - self.start:j - self.start] = x[i - start:j - start]

    def attention(self, layer, key, sk, v):
        """Once the clip's keys and values are there, which stay as they are. key, sk: packed, or 16 bits and None. v: 16 bits [8, T, 128]."""
        if self.near is not None:
            self.x, self.near = self.parts.safe(lambda: self._attention(layer, key, sk, v)), None

    def _attention(self, layer, key, sk, v):
        c, a, b, blocks = self.clip, self.clip.S, self.clip.S + self.second.T, slice(self.start // TILE, k.cdiv(self.end, TILE))
        sizes = [a - self.start, min(self.end, a + c.sizes[1]) - a]
        q, gate, own, values = products(layer, self.near, [*sizes, self.end - self.start - sum(sizes)], c.rope[self.start:self.end], self.a, self.b, self.lora)
        v = _packed(v, slice(a, b), values[:, self.a:self.b], True)
        if not isinstance(own, tuple):
            return attend(layer, q, gate, _packed(key, slice(a, b), own[:, self.a:self.b], False), v, c.T, self.lora)
        if sk is None:                                               # Mamad-Attn took them in 16 bits
            key, sk = k.pack(key, False)
        was = key[:, blocks].clone(), sk[:, blocks].clone()
        try:
            key[:, blocks], sk[:, blocks] = own
            return attend(layer, q, gate, (key, sk), v, c.T, self.lora)
        finally:
            key[:, blocks], sk[:, blocks] = was

    def forward(self, layer, bias):
        """After its attention: the rest of the layer, up to the experts."""
        from .model import feed_forward
        layer = copy.copy(layer)
        layer.lora = self.lora

        def work():
            first = self.x, self.post, self.res
            x, post, res = k.mix(self.s, None, layer.mixers[1], self.sizes, first)
            ff, src = feed_forward(layer, x, self.sizes)
            if src is None:
                k.mix(self.s, (ff, post, res), first=first)
                return None, None
            src, top_k = src.view(-1, HEADS, 512).contiguous(), self.model.top_k
            return (first, (ff, post, res)), (src, *k.route_all(src, layer.router, bias(layer.i - 2, layer.bias) if bias else layer.bias, ROUTE_SCALE, *(() if top_k == 8 else (top_k,))))
        self.last, self.waiting = self.parts.safe(work)
        self.x = self.post = self.res = None

    def head(self, layer, weights, h):
        """The experts of one head."""
        (src, tok, w, counts), extra, safe = self.waiting, self.lora.get("experts"), self.parts.safe
        was = safe(lambda: src[:, h].clone()) if extra and h in extra.heads else None
        safe(lambda: experts.add_head(weights, src, h, tok[h], w[h], counts[h], self.sizes))       # in place
        if was is not None:
            safe(lambda: extra.add(weights, was, h, tok[h], w[h], counts[h], src[:, h], *places(layer, h)))

    def merge(self, layer):
        """After all heads."""
        def work():
            x, lora, (ff, *rest) = self.waiting[0].flatten(1), self.lora.get("mlp.merge_linear"), self.last[1]
            low, (q, scale), ff = lora and lora.down(x, self.sizes), k.quant_blocks(x), ff.clone()
            if lora:
                lora.up(low, ff, self.sizes)
            k.mm8(q, scale, *layer.merge(), out=ff, bm=256)
            return ff, *rest
        self.last, self.waiting = (self.last[0], self.parts.safe(work)), None


def _packed(x, rows, own, values):
    """k.pack() of x [8, T, 128] with `own` in the place of some rows. x stays as it is."""
    was = x[:, rows].clone()
    try:
        x[:, rows] = own
        return k.pack(x, values)
    finally:
        x[:, rows] = was
