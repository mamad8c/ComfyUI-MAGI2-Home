"""More steps for the sound alone, after the clip's last step. The picture stays as it is, bit for bit.

In a step of the whole model nearly all the work is for the pictures. Here only the sound's rows run through the model, a few hundred instead of many thousands, with only the experts that the sound
uses. What attention needs of the pictures and words, their keys and values, comes from one look at them:

    "last"     the clip's own last step is the look. It costs nothing, and the pictures' rows are thinned out so that they need little room
    "small"    one more step of the whole model with a small copy of the finished picture

The experts mostly lie on the card and in RAM already, from the clip's steps. What is missing is read once. Only on a PC with little memory, some are read again in every step."""
import logging
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from . import experts as X, fewer, kernels as k, lora, own_noise, settings as S, when
from .layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, SOUND_SHIFT, noise, time_features
from .loader import UNIT, Loader, make_plan
from .pieces import FILE, PAGE

log = logging.getLogger("MAGI-2 Home")
WAYS = "last", "small"
DEFAULTS = dict(way="last", steps=4, strength=.571, loras=(), share=.99, most_gb=1.2)
WORK = 1.8, 3.5, 100.                                            # GB of the card beside the experts, and with which the steps are tried again if it was full
LONGEST = 448                                                    # pixels, of the small copy
PART = 4 << 20                                                    # bytes of one read
SIDE = 3616768                                                   # bytes of a head's tables, version 3


def choose(value):
    """options["sound_again"] with everything filled in, or None. strength: where the schedule begins, as in 'New Sound': .333 is noise .6, .571 is noise .8."""
    if not value:
        return None
    out = {**DEFAULTS, **value}
    if out["way"] not in WAYS or not out["steps"] >= 1 or not 0 < out["strength"] <= 1:
        raise ValueError(f"sound_again: way must be one of {', '.join(WAYS)}, steps at least 1, strength above 0 and at most 1.")
    return out


def levels(steps, strength):
    """The sound's noise before every step, and the 0 at the end."""
    even = [strength * (1 - i / steps) for i in range(steps + 1)]
    return [SOUND_SHIFT * t / (1 + (SOUND_SHIFT - 1) * t) for t in even]


def _pick(some, kind):
    return some[kind if len(some) > 1 else 0]


def _raw(layer, x, kind):
    """Queries, keys and values of rows of one kind, before the norm. Also the gates' input."""
    sizes = [len(x) if j == kind else 0 for j in range(3)]
    xq, sx = k.quant_in(x, layer.norm, sizes)
    raw, some = k.mm8(xq, sx, *layer.qkv(kind)), layer.lora.get("attention.linear_qkv")
    return some.up(some.down(x, sizes, layer.norm), raw, sizes) if some else raw


class Look:
    """The keys and values of everything but the sound that is made, layer by layer, in 8 bits. Of the pictures' cells, every n-th each way: the finest that fits into most_gb."""
    CHUNK = 2048

    def __init__(self, clip, level=None, most_gb=1.2):
        """level: the noise of the pictures in the step that is looked at. None: every step."""
        (frames, *size), V, S, A, T = clip.grid, clip.V, clip.S, clip.A, clip.T
        per_row, others = LAYERS * 2 * 8 * (128 + 4), T - V - A
        for n in range(1, max(size) + 1):
            h, w = (torch.arange(min(n // 2, a - 1), a, n) for a in size)
            if (frames * len(h) * len(w) + others) * per_row <= most_gb * 1e9:
                break
        cells = (torch.arange(frames)[:, None, None] * size[0] * size[1] + h[:, None] * size[1] + w).flatten()
        self.rows = torch.cat((cells, torch.arange(V, S), torch.arange(S + A, T)))
        self.ends = torch.searchsorted(self.rows, torch.tensor([0, S, S + clip.sizes[1], T])).tolist()                        # where each kind begins
        self.bias = torch.zeros(len(self.rows))
        self.bias[:len(cells)] = float(np.log(V / len(cells)))                                                               # a cell stands for its neighbours, too
        self.each, self.level, self.on, self.seen = n, level, False, set()
        self.numbers = self.rows.numpy()
        self.data, self.scale = torch.empty((LAYERS, 2, 8, len(self.rows), 128), dtype=torch.int8), torch.empty((LAYERS, 2, 8, len(self.rows)))
        self.at = self.rows.to(clip.rope.device)
        self.rope = clip.rope[self.at]

    def begin(self, level):
        level = float(level.max()) if torch.is_tensor(level) else level          # with given frames, every row has its own
        self.on = self.level is None or level <= self.level + 1e-6
        return self.on

    def see(self, layer, x, first=0):
        """x: the input of attention for the clip's rows from `first` on. It is only read."""
        lo, hi = np.searchsorted(self.numbers, (first, first + len(x))).tolist()
        for kind in range(3):
            a, end = max(lo, self.ends[kind]), min(hi, self.ends[kind + 1])
            while a < end:
                b = min(end, a + self.CHUNK)
                raw = _raw(layer, x.index_select(0, self.at[a:b] - first), kind)
                pair = raw.new_empty((2, 8, b - a, 128))
                k.norm_rope(raw, 8192, 8, _pick(layer.k_norm, kind), self.rope[a:b].contiguous(), pair[0], 0)
                pair[1] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
                pair = pair.float()
                scale = pair.abs().amax(-1).clamp_min(1e-30) / 127
                self.data[layer.i, :, :, a:b] = (pair / scale[..., None]).round_().to(torch.int8).cpu()
                self.scale[layer.i, :, :, a:b] = scale.cpu()
                a = b
        self.seen.add(layer.i)

    def ready(self, device):
        if len(self.seen) < LAYERS:
            raise RuntimeError("the look at the pictures is not complete")
        self.data, self.scale, self.bias = self.data.to(device), self.scale.to(device), self.bias.to(device)
        return self

    def get(self, i):
        return self.data[i].float() * self.scale[i][..., None]

    @property
    def gb(self):
        return (self.data.numel() + 4 * self.scale.numel()) / 1e9


def attention(layer, x, look, rope):
    """x: the sound's rows. They see the pictures, the words and themselves."""
    n, sizes = len(x), [0, len(x), 0]
    raw, g = _raw(layer, x, 1), torch.empty((n, 64), device=x.device)
    k.gates(x, _pick(layer.gate, 1), g)
    q, key = x.new_empty((64, n, 128)), x.new_empty((8, n, 128))
    k.norm_rope(raw, 0, 64, _pick(layer.q_norm, 1), rope, q, 0)
    k.norm_rope(raw, 8192, 8, _pick(layer.k_norm, 1), rope, key, 0)
    keys, values = look.get(layer.i)
    keys = torch.cat((keys, key.float()), 1)
    values = torch.cat((values, raw[:, 9216:].view(-1, 8, 128).transpose(0, 1).float()), 1)
    bias, out, g = F.pad(look.bias, (0, n)), x.new_empty((n, 64 * 128)), g.sigmoid()
    some = max(64, (1 << 26) // (8 * keys.shape[1]))                                       # at most .27 GB of pairs at once
    for h in range(8):
        sink = layer.sinks[8 * h:8 * h + 8].float().view(8, 1, 1)
        for a in range(0, n, some):
            part = q[8 * h:8 * h + 8, a:a + some].float()
            pairs = torch.cat((part @ keys[h].T * 128 ** -.5 + bias, sink.expand(8, part.shape[1], 1)), 2).softmax(-1)[..., :-1]
            out[a:a + some, 1024 * h:1024 * (h + 1)] = ((pairs @ values[h]).transpose(0, 1) * g[a:a + some, 8 * h:8 * h + 8, None]).flatten(1).to(out.dtype)
    some = layer.lora.get("attention.linear_proj")
    more = some and some.down(out, sizes)
    k.mm8(*k.quant_blocks(out), *layer.proj(1), dst=x, bm=256)
    return some.up(more, x, sizes) if some else x


def used(plans, noises, start, share, active=None):
    """[36, 16, 256]: the experts that bring `share` of what a head adds to the sound, in the steps with at most the noise of the new ones. noises: the sound's before each step of the clip."""
    heard = [steps for plan in plans for _, steps in sorted(plan.heard.items()) if len(steps) == len(EXPERT_LAYERS)]
    late = [x for x, level in zip(heard[::-1], noises[::-1]) if level <= start + 1e-6]     # the last ones
    total = 0.
    for steps in late or heard[-1:]:
        for _, event in steps.values():
            event.synchronize()
        e = torch.stack([steps[i][0][:, 1] for i in range(len(steps))]).double()
        total = total + e / e.sum(-1, keepdim=True).clamp_min(1e-30)
    if not heard:                                                  # nothing is read ahead, all when a layer asks for it
        total = torch.zeros((len(EXPERT_LAYERS), HEADS, 256), dtype=torch.double)
    score = total / total.sum(-1, keepdim=True).clamp_min(1e-30)
    if active is not None:                                         # partial files may not hold expert 0 in every head
        score = score.masked_fill(~active[:len(score)].to(score.device), -1.)
    rows, order = score.sort(-1, descending=True)
    keep = (rows.cumsum(-1) - rows < share) & (rows > 0)
    keep[..., 0] = True
    return torch.zeros(total.shape, dtype=torch.bool).scatter_(-1, order, keep)


class Whole:
    """All experts, through the loader: for weights that cannot be read one expert at a time."""
    def __init__(self, loader, plan, passes, card_gb, slots, check):
        loader.start(plan, passes, card_gb, **slots)
        self.loader, self.check = loader, check

    def want(self, i, counts):
        pass

    def head(self, i, h):
        bank = self.loader.get((i + 2, h), self.check)
        return (bank["decode"]() if "decode" in bank else X.decode_planes(bank["data"], bank["where"], bank["level"], bank["side"])), None

    def done(self):
        self.loader.release()

    def close(self):
        self.loader.stop()


def fits(loader):
    return type(loader) is Loader and loader.index["side_bytes"] == SIDE and (0,) in loader.levels and loader.sizes[0] == UNIT


class Line:
    """The reads on their way, which end one after the other. send() gives a number, until(number) waits for that one and all before it."""
    def __init__(self, reads):
        self.reads, self.sent, self.landed, self.waited = reads, 0, 0, 0.

    def send(self, jobs):
        self.reads.submit(jobs)
        self.sent += 1
        return self.sent

    def until(self, number):
        began = time.time()
        while self.landed < number:
            self.reads.wait()
            self.landed += 1
        self.waited += time.time() - began


class OnDemand:
    """What the router of a layer chooses and is not there yet is read at that moment, many experts at once, and stays for the next steps as long as there is room.
    What finds no room is read again in every step, a layer ahead. So every expert is the right one, as in the whole model."""
    def _open(self, use, free, late):
        """use: [heads, 256], what is there. free: page-aligned RAM that nobody needs until the end, for what comes later. late: RAM for what finds no place there."""
        third = len(late) // 3 // PAGE * PAGE
        self.here, self.free, self.late, self.slots = use.view(-1, 256).numpy().copy(), [[x, 0] for x in free if len(x)], late[2 * third:], (late[:third], late[third:2 * third])
        self.extra, self.short, self.moment, self.rest, self.ahead, self.asked_gb, self.again_gb = {}, {}, {}, {}, None, 0., 0.
        self.turn, self.layers = -1, len(self.here) // HEADS

    def _place(self, n, i):
        """Room for n bytes that stay. In the first step every layer gets its share of it, so that later no layer waits much longer than the others."""
        whole, used = sum(len(z[0]) for z in self.free) + self._more_room(False), sum(z[1] for z in self.free)
        if self.turn == 0 and used + n > whole * (i + 1) / self.layers:
            return None
        for _ in range(2):
            for zone in self.free:
                if zone[1] + n <= len(zone[0]):
                    zone[1] += n
                    return zone[0][zone[1] - n:zone[1]]
            if not self._more_room(True):
                return None

    def _more_room(self, take):
        """Bytes that could be free besides. take: adds them."""
        return 0

    def _together(self, keys, slot, used=0):
        """Reads experts of several heads into one slot, as many as fit: {head: (experts, bytes, where each begins)}, and the number of the last read."""
        out = {}
        for key, some in keys.items():
            n, spans, base = self._plan(key, some)
            if used + n > len(slot):
                continue
            self._fetch(key, spans, slot[used:used + n])
            out[key] = some, slot[used:used + n], base
            self.again_gb, used = self.again_gb + n / 1e9, used + n
        return out, self.line.sent, used

    def want(self, i, counts):
        """Before the heads of a layer. counts: [16, 256], the rows of the sound that each expert gets."""
        self.turn += i == 0
        self.need, self.rest, self.moment = counts.cpu().numpy() > 0, {}, {}
        used, slot = 0, self.slots[i % 2]
        if self.ahead and self.ahead[0] == i:
            _, self.moment, number, used = self.ahead
        self.ahead = None
        for h in range(HEADS):
            key = 16 * i + h
            new = self.need[h] & ~self.here[key]
            if key in self.moment:
                new[self.moment[key][0]] = False
            new = np.flatnonzero(new)
            if not len(new):
                continue
            n, spans, base = self._plan(key, new)
            to = self._place(n, i)
            if to is None:
                self.rest[key] = new
                old = self.short.get(key)
                self.short[key] = new if old is None else np.union1d(old, new)
                continue
            self._fetch(key, spans, to)
            self.extra.setdefault(key, []).append((new, to, base))
            self.here[key][new] = True
            if key in self.short:
                self.short[key] = np.setdiff1d(self.short[key], new)
            self.asked_gb += n / 1e9
        ready, _, _ = self._together(self.rest, slot, used)
        for key, row in ready.items():
            del self.rest[key]
            self.moment[key] = self.moment[key] + row if key in self.moment else row
        self.line.until(self.line.sent)
        following = {key: self.short[key] for key in range(16 * (i + 1), 16 * (i + 2)) if len(self.short.get(key, ()))}
        if following:                                                  # while the card computes this layer, with what the last step wanted
            self.ahead = i + 1, *self._together(following, self.slots[(i + 1) % 2])

    def _more(self, key):
        """(experts, their bytes on the card, where each begins) of all that came later."""
        for some, data, base in self.extra.get(key, ()):
            yield some, data.to(self.device, non_blocking=True), base
        row = self.moment.get(key, ())
        for a in range(0, len(row), 3):
            some, data, base = row[a:a + 3]
            yield some, data.to(self.device), base                     # waits, so the memory is free for the layer after the next
        waiting = [self.rest[key]] if key in self.rest else []
        while waiting:
            some = waiting.pop(0)
            n, spans, base = self._plan(key, some)
            if n > len(self.late):
                if len(some) == 1:
                    raise MemoryError("too little RAM to read one expert")
                waiting[:0] = np.array_split(some, 2)
                continue
            self._fetch(key, spans, self.late[:n])
            self.line.until(self.line.sent)
            self.again_gb += n / 1e9
            yield some, self.late[:n].to(self.device), base            # waits, so the memory is free for the next ones

    def _rank(self, order):
        """The number of each of the 256 in this order. Those that are not in it get the last one."""
        rank = np.full(256, len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        return torch.from_numpy(rank).to(self.device)

    def done(self):
        pass

    def close(self):
        self.loader.reads.drain()


def parted(ring, first):
    """The memory through which the experts come, in three parts: `first` bytes, what is free until the end, and what serves for single heads."""
    late = min(len(ring) // 3, 1200 << 20) // PAGE * PAGE
    first = min(-(-first // PAGE) * PAGE, len(ring) - late)
    return ring[:first], ring[first:len(ring) - late], ring[len(ring) - late:]


class Few(OnDemand):
    """Only the sound's experts, with 1 bit, or with 2 where the clip's last step left those. Nothing that a stopped loader keeps for the next clip is changed, unless the memory is too short."""
    def __init__(self, loader, use, device, spare_gb, check=lambda: None):
        self.loader, self.device, self.check = loader, device, check
        two = loader.levels.index((1,)) if (1,) in loader.levels and loader.sizes[1] == 2 * UNIT else None
        rows, tables = [], []                                          # rows: [head, expert, units, source, unit there, place in the file]
        CARD, RAM, SSD = range(3)
        for key in range(loader.N):
            region, file = loader.regions.get(key), loader._at(key)
            place = None if region is None else region.place
            source = RAM if region is None or not region.on_card else CARD
            for e in use[key // 16, key % 16].nonzero()[:, 0].tolist():
                p = next((p for p in ((1, 0) if two is not None else (0,)) if place is not None and place[256 * p + e] >= 0), None)
                if p is None:
                    rows.append((key, e, 1, SSD, 0, file[e]))
                else:
                    rows.append((key, e, 1 + p, source, region.start // UNIT + place[256 * p + e], file[256 * p + e]))
        rows = self.rows = np.array(rows, dtype=np.int64)
        head, expert, units, source, unit, file = rows.T
        self.first = np.searchsorted(head, np.arange(loader.N + 1))
        free, step_gb = torch.cuda.mem_get_info(device)[0] / 1e9, 0.
        room = max(0, int((free - spare_gb) * 1e9 // UNIT))
        self.read_gb = units[source == SSD].sum() * UNIT / 1e9

        def take(some, room):
            """As many of these rows as fit, and where each begins."""
            to = np.cumsum(units[some]) - units[some]
            fit = to + units[some] <= room
            return some[fit], to[fit], int(units[some[fit]].sum())
        late = np.flatnonzero(source == SSD)
        late, to_late, n = take(late[np.argsort(file[late], kind="stable")], room)
        near = np.flatnonzero(source == RAM)
        near, to_near, m = take(near[np.argsort(unit[near], kind="stable")], room - n)
        self.kept, self.arena = (None if x is None else x[:len(x) // UNIT * UNIT].view(-1, UNIT) for x in (loader.kept, loader.arena))
        self.block = torch.empty((n + m, UNIT), dtype=torch.uint8, device=device)
        self.staging = loader.ring.data[:len(loader.ring.data) // UNIT * UNIT].view(-1, UNIT)
        self._read(file[late], n)
        self._copy(unit[near], units[near], n + to_near)
        unit[late], unit[near] = to_late, n + to_near
        BLOCK = 3
        source[late] = source[near] = BLOCK
        left = np.flatnonzero(source == SSD)
        if len(left) and self.arena is not None:                       # into RAM, over what only the picture needed
            busy = np.zeros(len(self.arena), dtype=bool)
            for i in np.flatnonzero(source == RAM):
                busy[unit[i]:unit[i] + units[i]] = True
            there = np.flatnonzero(~busy)
            left = left[:len(there)]
            for region in loader.regions.values():
                if not region.on_card:
                    region.clear()
            unit[left] = there[:len(left)]
            reads, order = [], left[np.argsort(file[left], kind="stable")]
            loader._join(reads, file[order], np.full(len(order), UNIT), self.arena.data_ptr() + unit[order] * UNIT)
            for a in range(0, len(reads), 64):
                check()
                loader.reads.submit(reads[a:a + 64])
                loader.reads.wait()
            source[left] = RAM
        size = lambda *some: units[np.isin(source, some)].sum() * UNIT / 1e9
        self.gb = size(CARD, BLOCK), size(RAM), size(SSD)              # on the card, in RAM, read in every step
        # what decoding needs beside the weights
        self.tables = loader.side[:, :77824].to(device)
        side = loader.side[:, 77824:77824 + 2 * 256 * 4608].view(torch.int16)
        big, small = side[:, :256 * 4096].view(-1, 256, 4096), side[:, 256 * 4096:].view(-1, 256, 512)
        self.scales = [torch.cat([x[key][torch.from_numpy(expert[a:b])] for key, (a, b) in enumerate(zip(self.first, self.first[1:]))]).to(device) for x in (big, small)]
        self.experts = torch.from_numpy(expert).to(device)
        self.plans, self.levels = [self._lay(a, b) for a, b in zip(self.first, self.first[1:])], torch.from_numpy(units).to(device, torch.int32)
        self.count, self.places, self.big, self.small = len(rows), [loader._at(key) for key in range(loader.N)], big, small
        first, free, late = parted(loader.ring.data[:len(loader.ring.data) // PAGE * PAGE], 256 * UNIT)
        self.staging = first[:len(first) // UNIT * UNIT].view(-1, UNIT)
        self.line = Line(loader.reads)
        self._open(use, [free], late)

    def _plan(self, key, some):
        return len(some) * UNIT, self.places[key][some], None

    def _fetch(self, key, file, to):
        jobs, order = [], np.argsort(file, kind="stable")
        self.loader._join(jobs, file[order], np.full(len(file), UNIT), to.data_ptr() + order * UNIT)
        self.line.send(jobs)

    def _read(self, file, n):
        """Reads pieces of one unit, in the order of the file, to the first n places of the block."""
        half, reads, flying = len(self.staging) // 2, self.loader.reads, []

        def land():
            a, b, h = flying.pop(0)
            reads.wait()
            self.block[a:b].copy_(self.staging[h * half:h * half + b - a], non_blocking=True)
            torch.cuda.synchronize(self.device)
        for i, a in enumerate(range(0, n, half)):
            self.check()
            b, jobs = min(n, a + half), []
            if len(flying) == 2:
                land()
            self.loader._join(jobs, file[a:b], np.full(b - a, UNIT), self.staging.data_ptr() + (i % 2 * half + np.arange(b - a)) * UNIT)
            reads.submit(jobs)
            flying.append((a, b, i % 2))
        while flying:
            land()

    def _copy(self, unit, units, to):
        """From RAM to the block: neighbours together."""
        if not len(unit):
            return
        first = np.flatnonzero(np.concatenate(([True], unit[1:] != unit[:-1] + units[:-1])))
        for i, j in zip(first, np.append(first[1:], len(unit))):
            n = int(units[i:j].sum())
            self.block[to[i]:to[i] + n].copy_(self.arena[unit[i]:unit[i] + n], non_blocking=True)

    def _lay(self, a, b):
        """How the pieces of one head come together: rows on the card, in the block, in RAM, on the SSD, and where each expert then begins."""
        head, _, units, source, unit, file = self.rows[a:b].T
        order = np.argsort(np.array([0, 2, 3, 1])[source], kind="stable")
        at = np.empty(len(order), dtype=np.int64)
        at[order] = (np.cumsum(units[order]) - units[order]) * UNIT
        every = lambda s: torch.from_numpy(np.concatenate([np.arange(u, u + n) for u, n in zip(unit[source == s], units[source == s])] or [np.empty(0, dtype=np.int64)])).to(self.device)
        there = lambda s: list(zip(unit[source == s].tolist(), units[source == s].tolist()))
        return int(units.sum()), every(0), every(3), there(1), file[source == 2], torch.from_numpy(at).to(self.device)

    def head(self, i, h):
        """The decoded experts, numbered from 0, and the number of each of the 256."""
        key = 16 * i + h
        a, b = int(self.first[key]), int(self.first[key + 1])
        n, on_card, in_block, in_ram, on_ssd, at = self.plans[key]
        data, pos = torch.empty((n, UNIT), dtype=torch.uint8, device=self.device), 0
        for source, some in ((self.kept, on_card), (self.block, in_block)):
            if len(some):
                torch.index_select(source, 0, some, out=data[pos:pos + len(some)])
                pos += len(some)
        for u, m in in_ram:
            data[pos:pos + m].copy_(self.arena[u:u + m], non_blocking=True)
            pos += m
        for p in range(0, len(on_ssd), len(self.staging)):
            some, jobs = on_ssd[p:p + len(self.staging)], []
            self.loader._join(jobs, some, np.full(len(some), UNIT), self.staging.data_ptr() + np.arange(len(some)) * UNIT)
            self.line.until(self.line.send(jobs))
            data[pos:pos + len(some)] = self.staging[:len(some)].to(self.device)
            pos += len(some)
        data, order, level, scales = [data.flatten()], [self.rows[a:b, 1]], self.levels[a:b], [x[a:b] for x in self.scales]
        for some, more, _ in self._more(key):
            data.append(more)
            order.append(some)
            scales = [torch.cat((x, y[key][torch.from_numpy(some)].to(self.device))) for x, y in zip(scales, (self.big, self.small))]
        order = np.concatenate(order)
        extra = len(order) - (b - a)
        if extra:                                                      # each of these has 1 bit
            at, level = torch.cat((at, (n + torch.arange(extra, device=self.device)) * UNIT)), torch.cat((level, level.new_ones(extra)))
            by = np.argsort(order)                                     # in the order of the whole model, so that its sums come out to the bit
            order, move = order[by], torch.from_numpy(by).to(self.device)
            at, level, scales = at[move], level[move], [x[move] for x in scales]
        return self._decode(torch.cat(data) if extra else data[0], at, level, torch.from_numpy(order).to(self.device), self.tables[key], scales), self._rank(order)

    def _decode(self, data, at, level, some, table, scales):
        n, first, out = len(some), level == 1, []
        q, f = table[32:48].view(torch.float32), table[69632:69632 + 2 * 3 * 256 * 4].view(torch.float32)
        meta = torch.stack((torch.where(first, 1, 2), torch.where(first, 0, 1), torch.full_like(level, 255)), 1).to(torch.uint8)
        with torch.cuda.device(self.device):
            run = X._module(self.device)
            for d in (0, 1):
                pos = at + d * torch.where(first, 262144, 524288)
                size = torch.exp((scales[d].int() & 65535).float().mul_(q[2 * d + 1]).add_(q[2 * d])) * f[d * 768 + torch.where(first, 0, 256) + some][:, None]
                X._streams(run, out, n, data, pos[:, None].expand(n, 2), meta, table[4096 + d * 32768:4096 + (d + 1) * 32768].view(torch.int16), size, d)
        return out


class Turns:
    """The heads that fit nowhere: read again in every step, always a few ahead, in the memory through which the experts come anyway."""
    def __init__(self, line, staging, jobs, passes):
        """jobs: [(key, bytes, what fetch() takes)] in the order of a step. fetch() sends one read."""
        self.line, self.staging, self.jobs, self.left, self.flying = line, staging, jobs, passes * len(jobs), []
        self.each = max((n for _, n, _ in jobs), default=1)
        if jobs and len(staging) < self.each:
            raise MemoryError("too little RAM to read one head")
        self.slots, self.next = max(1, min(8, len(staging) // self.each)), 0
        while self.left and len(self.flying) < max(1, self.slots - 1):
            self._more()

    def _more(self):
        key, n, fetch = self.jobs[self.next % len(self.jobs)]
        slot = self.next % self.slots * self.each
        fetch(self.staging[slot:slot + n])
        self.flying.append((key, slot, n, self.line.sent))
        self.next, self.left = self.next + 1, self.left - 1

    def take(self, key, device):
        there, slot, n, number = self.flying.pop(0)
        if there != key:
            raise RuntimeError(f"expected head {key}, got {there}")
        self.line.until(number)
        data = self.staging[slot:slot + n].to(device)                  # waits, so the slot is free for the next one
        if self.left:
            self._more()
        return data


class FewFixed(OnDemand):
    """As Few, for the files of one_size.py: QTIP Mix, QTIP, 4 bits, ConvRot. The experts of a head lie together: on the card, in RAM, or they are read in every step.
    What the loader keeps in RAM for the next clip is only overwritten if the card has no room."""
    def __init__(self, loader, use, device, spare_gb, passes, check=lambda: None):
        self.loader, self.device, self.check, self.index = loader, device, check, loader.index
        self.count, here, self.heads, self.line = int(use.sum()), 0., {}, Line(loader.reads)
        self.staging = loader.ring.data[:len(loader.ring.data) // PAGE * PAGE]
        self.first = [x.nonzero()[:, 0].numpy() for x in use.view(-1, 256)[:loader.N]]
        self.tables, new = loader.side.to(device), []
        for key in range(loader.N):
            some, region = use[key // 16, key % 16].nonzero()[:, 0], loader.regions.get(key)
            if region is not None and region.on_card and region.there and loader.kept is not None and "stock" not in self.index and (region.mask is None or bool(region.mask[some].all())):
                self.heads[key] = region.start, some.to(device)
                here += len(some) * sum(p[5] // 256 for p in self.index["segments"][key]) / 1e9
            else:
                new.append((key, *self._plan(key, some.numpy())))
        room = int(max(0., torch.cuda.mem_get_info(device)[0] / 1e9 - spare_gb) * 1e9)
        ram = 0 if loader.arena is None else len(loader.arena)
        some, total = [], sum(n for _, n, *_ in new)
        sums, places, on_card, in_ram = [0, 0], {}, [], []
        for key, n, spans, base in new:                                # the card's heads lie evenly among the others, so that the next ones can come meanwhile
            sums[0] += n
            if sums[1] + n <= min(room, total) * sums[0] / max(1, total) + n * (total <= room):
                on_card.append((key, n, spans, base, sums[1]))
                sums[1] += n
            else:
                some.append((key, n, spans, base))
        self.block = torch.empty(sums[1], dtype=torch.uint8, device=device)
        self._to_card(on_card)
        at, left = 0, []
        for key, n, spans, base in some:
            if at + n <= ram:
                in_ram.append((key, n, spans, base, at))
                at += n
            else:
                left.append((key, n, spans, base))
        self.arena_free = None if loader.arena is None else loader.arena[at:len(loader.arena) // PAGE * PAGE]
        if in_ram:
            loader.reads.drain()
            self._claim()
            for key, n, spans, base, to in in_ram:
                check()
                self._fetch(key, spans, loader.arena[to:to + n])
                self.line.until(self.line.sent - 4)
            self.line.until(self.line.sent)
        for rows, where in ((on_card, self.block), (in_ram, loader.arena)):
            for key, n, spans, base, to in rows:
                self.heads[key] = where[to:to + n], n, base
        for key, n, _, base in left:
            self.heads[key] = None, n, base
        self.read_gb, self.gb = (sums[1] + at) / 1e9, (here + sums[1] / 1e9, at / 1e9, sum(n for _, n, *_ in left) / 1e9)
        first, free, late = parted(self.staging, 8 * max((n for _, n, *_ in left), default=0))
        self._open(use, [free], late)
        self.turns = Turns(self.line, first, [(key, n, lambda to, key=key, spans=spans: self._fetch(key, spans, to)) for key, n, spans, _ in left], passes)

    def _claim(self):
        """The RAM in which the loader keeps experts for the next clip."""
        for region in self.loader.regions.values():
            if not region.on_card:
                region.clear()
                region.pieces = region.shelf = None

    def _more_room(self, take):
        n = 0 if self.arena_free is None else len(self.arena_free)
        if take and n:
            self._claim()
            self.free.append([self.arena_free, 0])
            self.arena_free = None
        return n

    def _plan(self, key, some):
        """(bytes, [(places in the file, bytes, places in the block)], [(where each expert's part of a piece begins in the block, bytes per expert)] per piece) of these experts, page by page."""
        spans, base, at = [], [], 0
        for i, (place, _, skip, _, _, size) in enumerate(self.index["segments"][key]):
            each = size // 256
            if "stock" in self.index:
                begin = np.full(256, -1, dtype=np.int64)
                for a, ids in self.index["stock"][key][i]:
                    begin[ids.numpy()] = a + np.arange(len(ids)) * each
                begin = begin[some]
                if (begin < 0).any():
                    raise ValueError("an expert is not in this file")
            else:
                begin = place + skip + some * each
            first, end = begin // PAGE * PAGE, -(-(begin + each) // PAGE) * PAGE
            if each < PAGE or not (end - first == each).all():          # neighbours share pages
                new = np.concatenate(([True], first[1:] > end[:-1])) if (np.diff(begin) > 0).all() else np.ones(len(some), dtype=bool)
            else:
                new = np.concatenate(([True], first[1:] != end[:-1]))
            run = np.cumsum(new) - 1
            begins, ends = first[new], end[np.append(np.flatnonzero(new)[1:] - 1, len(some) - 1)]
            to = at + np.cumsum(ends - begins) - (ends - begins)
            spans += zip(begins.tolist(), (ends - begins).tolist(), to.tolist())
            where = to[run] + begin - begins[run]
            base.append((torch.from_numpy(where), each, next(u for u in (4, 2, 1) if each % u == 0 and not (where % u).any())))
            at += int((ends - begins).sum())
        return at, spans, [(x.to(self.device), *more) for x, *more in base]

    def _fetch(self, key, spans, to):
        """Starts the reads of one head. The last bytes of a file, less than a page, come the usual way."""
        base, jobs = to.data_ptr(), []
        for at, n, inside in spans:
            end = self.loader.ends[at // FILE]
            most = max(0, end - at % FILE)
            if n > most:
                with open(self.index["files"][at // FILE], "rb") as f:
                    f.seek(at % FILE + min(n, most))
                    rest = f.read(n - most)
                if rest:
                    to[inside + most:inside + most + len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)
                n = most
            jobs += [(at + p, min(PART, n - p), base + inside + p) for p in range(0, n, PART)]
        self.line.send(jobs)

    def _to_card(self, rows):
        """Reads heads into the block on the card, half of the staging memory at a time."""
        half, full, groups = len(self.staging) // 2 // PAGE * PAGE, len(self.staging), []

        def land(i):
            some, n, number = groups[i]
            self.line.until(number)
            to = some[0][0][4]
            self.block[to:to + n].copy_(self.staging[i % 2 * half:i % 2 * half + n])

        def flush():
            for i in range(max(0, len(groups) - 2), len(groups)):
                land(i)
            groups.clear()

        for row in rows:
            if row[1] > half:
                flush()
                key, n, spans, _, to = row
                if n <= full:
                    self.check()
                    self._fetch(key, spans, self.staging[:n])
                    self.line.until(self.line.sent)
                    self.block[to:to + n].copy_(self.staging[:n])
                else:
                    for at, size, inside in spans:
                        for p in range(0, size, full):
                            self.check()
                            chunk = min(full, size - p)
                            self._fetch(key, [(at + p, chunk, 0)], self.staging[:chunk])
                            self.line.until(self.line.sent)
                            self.block[to + inside + p:to + inside + p + chunk].copy_(self.staging[:chunk])
                continue
            if not groups or groups[-1][1] + row[1] > half:
                if len(groups) >= 2:
                    land(len(groups) - 2)
                groups.append([[], 0, 0])
            i, at = len(groups) - 1, groups[-1][1]
            self.check()
            self._fetch(row[0], row[2], self.staging[i % 2 * half + at:i % 2 * half + at + row[1]])
            groups[i][0].append((row, at))
            groups[i][1] += row[1]
            groups[i][2] = self.line.sent
        flush()

    def head(self, i, h):
        key = 16 * i + h
        row = self.heads[key]
        found = []                                                     # only what the layer wants now, from each place

        def wanted(some):
            pick = np.flatnonzero(self.need[h][some])
            return some[pick], torch.from_numpy(pick).to(self.device)
        some, pick = wanted(self.first[key])
        if len(row) == 2:                                              # all of the head is on the card
            start, there = row
            found.append((some, [self.loader.kept[start + p[4]:start + p[4] + p[5]].view(256, -1).index_select(0, there[pick]) for p in self.index["segments"][key]]))
        else:
            data, n, base = row
            data = self.turns.take(key, self.device) if data is None else data if data.is_cuda else data.to(self.device, non_blocking=True)
            found.append((some, [_gather(data, begin[pick], *more) for begin, *more in base]))
        for some, data, base in self._more(key):
            some, pick = wanted(some)
            if len(some):
                found.append((some, [_gather(data, begin[pick], *more) for begin, *more in base]))
        order, parts = np.concatenate([some for some, _ in found]), [torch.cat(x) if len(x) > 1 else x[0] for x in zip(*(parts for _, parts in found))]
        if len(found) > 1:                                             # in the order of the whole model, so that its sums come out to the bit
            by = np.argsort(order)
            order, parts = order[by], [x.index_select(0, torch.from_numpy(by).to(self.device)) for x in parts]
        return self._decode(key, parts), self._rank(order)

    def _decode(self, key, parts):
        from .one_size import MATRICES, TABLE, decode_convrot
        n, given, kinds = len(parts[0]), [], self.index["forms"][key]
        each = len(parts) // 2
        for m, ((_, rows, _), (bits, _, name)) in enumerate(zip(MATRICES, kinds)):
            codes, *scales, row = parts[each * m:each * (m + 1)]
            given.append([codes.view(n, rows, -1), *(x.view(torch.float8_e4m3fn).view(n, rows, -1) for x in scales), row.view(torch.float32).view(n, rows)])
            if name is not None:
                table = self.tables[key, m * TABLE:(m + 1) * TABLE].view(torch.float32)
                given[-1].append(table[:16] if bits == 4 else table.view(1024, 2))
        if kinds[0][2] is None:
            return decode_convrot(*given[0], *given[1])
        if kinds[0][0] == 4:
            return X.decode(*given)
        from .qtip import decode_qtip
        return decode_qtip(*given, rate=kinds[0][0])


def _gather(data, begin, each, unit):
    """[n, each]: the bytes from each of these places on. unit: 4, 2 or 1 bytes that all places are multiples of. A piece may begin anywhere in a file."""
    places = begin[:, None] // unit + torch.arange(each // unit, device=data.device)
    kind = {4: torch.int32, 2: torch.int16, 1: torch.uint8}[unit]
    return data[:len(data) // 4 * 4].view(kind).index_select(0, places.flatten()).view(torch.uint8).view(len(begin), each)


def few(loader, use, device, spare_gb, passes, check):
    """Only the sound's experts, or None if this file cannot be read one expert at a time."""
    from .one_size import OneSizeLoader
    if fits(loader):
        return Few(loader, use, device, spare_gb, check)
    if type(loader) is OneSizeLoader and "others" not in loader.index:
        return FewFixed(loader, use, device, spare_gb, passes, check)
    return None


class Pass:
    """step(sound, level) -> the sound's velocity [A, 64]."""
    def __init__(self, model, clip, look, experts, loras, check):
        self.model, self.clip, self.look, self.experts, self.loras, self.check = model, clip, look, experts, loras, check
        self.rope, self.lost = clip.rope[clip.S:clip.S + clip.A].contiguous(), []

    def head(self, i, h, src, tok, w, counts, sizes):
        weights, rank = self.experts.head(i, h)
        if rank is not None:                                           # weights holds only some of the experts: rank has their places
            some = len(weights[0])
            gone = rank == some
            self.lost.append((counts * gone).sum())
            counts = torch.zeros(some + 1, dtype=torch.int64, device=src.device).index_add_(0, rank, counts.long())[:some]
        X.add_head(weights, src, h, tok, w, counts, sizes)
        self.experts.done()

    def step(self, sound, times):
        """times: the noise of every row."""
        from .model import feed_forward
        m, n = self.model, len(sound)
        s, sizes, done = F.linear(sound.float(), *m.embed["audio"]).bfloat16(), [0, n, 0], None
        s[:, :64] = time_features(64, times).bfloat16()
        for i in range(LAYERS):
            layer = m.layer(i)
            own, layer.lora = layer.lora, self.loras.get(i, {})
            try:
                last, done = done or (None, None), None
                x, post, res = k.mix(s, last[1], layer.mixers[0], sizes, last[0])
                first = attention(layer, x, self.look, self.rope), post, res
                x, post, res = k.mix(s, None, layer.mixers[1], sizes, first)
                ff, src = feed_forward(layer, x, sizes)
                if layer.moe:
                    src = src.view(-1, HEADS, 512).contiguous()
                    tok, w, counts = k.route_all(src, layer.router, layer.bias, ROUTE_SCALE, *(() if m.top_k == 8 else (m.top_k,)))
                    self.experts.want(i - 2, counts)
                    for h in range(HEADS):
                        self.head(i - 2, h, src, tok[h], w[h], counts[h], sizes)
                    more = layer.lora.get("mlp.merge_linear")
                    if more:
                        more.up(more.down(src.flatten(1), sizes), ff, sizes)
                    k.mm8(*k.quant_blocks(src.flatten(1)), *layer.merge(), out=ff, bm=256)
                    done = first, (ff, post, res)
                else:
                    k.mix(s, (ff, post, res), first=first)
            finally:
                layer.lora = own
                del layer
                m.layer_done(i)
            self.check()
        t = s.float()
        return F.linear(t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6), m.final[1])


def small_copy(model, clip, video, sound):
    """The finished clip as a small one, longest side 448, made from its latents. None if it is no larger."""
    from .model import Clip
    text, seconds, seed, fps, refs, given = clip.about
    h, w = video.shape[2:]
    scale = LONGEST / 16 / max(h, w)
    if scale < 1:
        h, w = (max(2, round(a * scale)) for a in (h, w))
        video = F.interpolate(video.float().transpose(0, 1), (h, w), mode="bilinear", antialias=True).transpose(0, 1)
    return Clip(model, text, w * 16, h * 16, seconds, seed, fps, (video, sound), refs, None, given)


def again(c, wish, model, loader, plan, clips, made, cut, slots, say, check):
    """The sound of finished clips once more, from the noise at `strength` on. made: [(video, sound) or None], on the CPU. Returns them with their new sound, and a line for the report."""
    began, device = time.time(), c.device
    noises, plans, done, looks, first = levels(wish["steps"], wish["strength"]), [plan], list(made), {}, {}
    now = [c.loras[i] for i in when.sets(c.loras)[-1][1]]
    loras = lora.load([*now, *wish["loras"]], c.file, device, log.info)
    todo = [j for j, x in enumerate(made) if x is not None and (clips[j].sound is None or not clips[j].sound.isfinite().all() or len(clips[j].sound) < clips[j].A)]
    if not todo:
        return done, None
    state = {}
    for j in todo:
        clip, sound = clips[j], made[j][1].to(device)
        given = None if clip.sound is None else clip.sound.isfinite().all(1)
        times = torch.ones(clip.A, device=device)
        if given is not None:
            times[:len(given)][given] = 0                             # sound that the clip was given stays
        rough = own_noise.fresh(lambda name: [torch.zeros(1, 0), noise((clip.A, 64), clip.about[2], "sound_again" + name, device).T[None]], clip.about[4])[1][0].T.contiguous()
        t = (times * noises[0])[:, None]
        state[j] = sound, times, sound * (1 - t) + rough * t
    loader.stop(keep=True)
    if wish["way"] == "small":
        from types import SimpleNamespace
        own = make_plan(c.index, [c.budget[-1]] * len(todo), [c.least[-1]] * len(todo), **fewer.planned(c)).after(plan)
        own.heard = {}
        loader.start(own, len(todo), c.card_gb, **slots)
        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)
        try:
            for j in todo:
                say("Sound: a look at the finished picture")
                tiny = small_copy(model, clips[j], made[j][0].to(device), state[j][2])
                tiny.loras, tiny.look = loras, Look(tiny, None, wish["most_gb"] / len(todo))
                cut(tiny)
                v, = model.step([tiny], [(tiny.video, tiny.audio)], 0., state[j][1] * noises[0], own, view, check)
                looks[j], first[j], tiny.look = tiny.look, v[1], None
                clips[j] = tiny
        finally:
            loader.stop(keep=True)
        plans = [own]
    else:
        looks = {j: clips[j].look for j in todo}
    looked = time.time()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    for look in looks.values():
        look.ready(device)
    left = len(todo) * (wish["steps"] - bool(first))
    needed = left + len(first) * bool(wish.get("compare"))
    noises_seen = c.levels[1][:-1] if wish["way"] == "last" else [0.] * len(todo)
    allowed = c.active if getattr(c, "active", None) is not None else fewer.held(c.index)
    use, whole = used(plans, noises_seen, noises[0], wish["share"], allowed) if needed else None, False

    def steps_of(work):
        """Every step of every clip. work: GB of the card for unpacking and multiplying, all the rest takes experts. Returns the experts, whether only the sound's were read, and when they were ready."""
        nonlocal whole
        experts = None
        try:
            experts = few(loader, use, device, S.DRIVER + c.options["keep_free_gb"] + work, needed, check) if needed else None
            single = experts is not None
            if not experts and needed:
                whole = True
                experts = Whole(loader, make_plan(c.index, [c.budget[-1]] * needed, [c.least[-1]] * needed, **fewer.planned(c)).after(plans[-1]), needed, c.card_gb, slots, check)
            torch.cuda.synchronize(device)
            loaded = time.time()
            for j in todo:
                sound, times, x = state[j]
                run = Pass(model, clips[j], looks[j], experts, loras, check)
                if wish.get("compare") and j in first:                         # for tests: the look's own answer beside that of the sound alone
                    v = run.step(x, times * noises[0])
                    log.info("Sound alone beside the whole model: error %.4f, cosine %.5f", float((v - first[j]).norm() / first[j].norm()), float(F.cosine_similarity(v.flatten(), first[j].flatten(), 0)))
                for i, (t, following) in enumerate(zip(noises, noises[1:])):
                    say(f"Sound alone, step {i + 1} of {wish['steps']}")
                    v = first[j] if i == 0 and j in first else run.step(x, times * t)
                    clean = torch.where(times[:, None] > 0, x - v * t, sound)
                    x = clean + (x - clean) * (following / t)
                if not torch.isfinite(x).all():
                    raise FloatingPointError("the sound steps gave values that are not numbers")
                if run.lost and int(torch.stack(run.lost).sum()):
                    raise RuntimeError("some experts that the sound needs were not there")
                done[j] = made[j][0], torch.where(times[:, None] > 0, x, sound).cpu()
        except BaseException:
            shuttle = getattr(model, "shuttle", None)
            if shuttle is not None:
                shuttle.stream.synchronize()
                torch.cuda.synchronize(device)
                shuttle.held.clear()
                shuttle.ended.clear()
                shuttle.next = 0
            raise
        finally:
            if experts:
                experts.close()
            if getattr(loader, "reads", None) is not None:
                loader.reads.drain()
        return experts, single, loaded

    for work in WORK:
        try:
            experts, single, loaded = steps_of(work)
            break
        except torch.cuda.OutOfMemoryError as e:                       # with more room, some experts move from the card into RAM
            if work == WORK[-1] or whole:
                raise
            loader.reads.drain()
            traceback.clear_frames(e.__traceback__)
            log.info("Sound: the card was full, so it keeps fewer experts now.")
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    end = time.time()
    if single:
        about = ("Only the sound's experts: {:,} of {:,} ready before, {:.1f} GB on the card, {:.1f} in RAM, {:.1f} read in every step. {:.1f} GB were read for that, {:.1f} more when a layer asked for them, {:.1f} that found no room. {:.1f} s waiting for the SSD. "
                 "No expert was replaced by another").format(experts.count, loader.N * 256, *experts.gb, experts.read_gb, experts.asked_gb, experts.again_gb, experts.line.waited)
    else:
        about = "All experts were read in every step, because this file can't be read one expert at a time" if left else "No step was left"
    line = (f"Sound: {wish['steps']} more steps for the sound alone, from noise {noises[0]:.2f}, {'after a look at a small copy' if first else 'beside the last step'}: {end - began:.1f} s "
            f"(before them {loaded - began:.1f}, of it {looked - began:.1f} until the look was there, and {(end - loaded) / max(1, left):.2f} per step). The picture is unchanged. {about}. "
            f"Pictures seen: every {looks[todo[0]].each}. cell each way, {sum(x.gb for x in looks.values()):.2f} GB.")
    return done, line
