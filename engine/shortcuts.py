"""Steps that take results from an earlier step instead of computing them again. For those who want speed before quality.

balanced: the experts' results are used again in every second step; attention, sound and all other layers are computed. Nothing is read from the SSD in such a step.
fast, turbo: if the clip has hardly changed since the last whole step, the layers with experts are left out, and they do again what they did then. Every branch of a layer mixes a token's four streams and adds
its result to them: x -> M x + b. So do all these layers together, with one matrix of 4 x 4 numbers per token, the product of theirs, and one b. Adding only the difference between what came out and what went
in, as other packs do, leaves out M.
The first steps, which decide what happens, and the last ones are always computed. Which steps qualify follows the modes of Alisson's MAGI-2-ComfyUI
(backend/w4a8_ops.py: moe_reuse_schedule, _CACHE_PRESETS), see THIRD_PARTY_LICENSES.md. The calculation is our own."""
import dataclasses
import logging
from dataclasses import dataclass

import torch

from .layout import EXPERT_LAYERS, HEADS, STREAMS, WIDTH
from .when import border, forgets, hides

log = logging.getLogger("MAGI-2 Home")
# first: steps at the start that are always computed, last: steps at the end, row: steps one after the other that may take old results, change: how far the clip may have moved
WAYS = {"balanced": dict(first=4, last=1, row=1, change=0.), "fast": dict(first=4, last=3, row=1, change=.065), "turbo": dict(first=3, last=2, row=2, change=.08)}
SOUND = 1.15                                                         # the sound may move so much more than the picture
ROWS = 1024                                                          # rows of the picture that are compared, about
CHUNK = 1024                                                         # rows at once in 32 bits: .3 GB on the card


@dataclass(frozen=True)
class Choice:
    """What the node says, with every automatic value filled in. first: the first step, from 0, that may take old results. last: so many steps at the end are computed.
    until: or all steps after this one, counted from 1. texts: prompts that are computed for one clip, 2 with cfg."""
    way: str
    first: int
    last: int
    row: int
    change: float
    until: int = 0
    texts: int = 1
    breaks: tuple = ()                                               # steps that are always computed, see breaks()


def choose(shortcut="off", first_step=0, last_step=0, in_a_row=0, change=0., **_):
    """The inputs of the node as a Choice, or None. first_step, last_step: numbers of steps, from 1. 0: automatic."""
    if shortcut not in WAYS:
        return None
    best = WAYS[shortcut]
    return Choice(shortcut, int(first_step) - 1 if first_step else best["first"], best["last"], int(in_a_row) or best["row"], float(change) or best["change"], int(last_step))


def stop(choice, steps):
    """The steps from this one on, from 0, are always computed."""
    return min(choice.until, steps) if choice.until else steps - choice.last


def due(choice, i, steps):
    """Whether step i, from 0, may take results of an earlier step. With balanced it does so whenever they are there."""
    return i not in choice.breaks and choice.first <= i < stop(choice, steps) and (choice.way != "balanced" or (i - choice.first) % (choice.row + 1) < choice.row)


def reads(choice, steps, start=0, end=None):
    """The steps from start to end that use the experts, for a clip, or one size of it, that begins at start without older results. With fast and turbo the clip decides, so all of them."""
    out, there = [], False
    for i in range(start, steps if end is None else end):
        if choice is None or choice.way != "balanced" or not (there and due(choice, i, steps)):
            out.append(i)
            there = choice is not None and due(choice, i + 1, steps)
    return out


def likely(choice, steps, start=0, end=None):
    """The same for the time: fast and turbo as if the clip always moved little enough."""
    if choice is None or choice.way == "balanced":
        return reads(choice, steps, start, end)
    out, row = [], 0
    for i in range(start, steps if end is None else end):
        if i > start and row < choice.row and due(choice, i, steps):
            row += 1
        else:
            out.append(i)
            row = 0
    return out


def taken(choice, steps, ends=()):
    """The steps that take old results by likely(). ends: the step after the last one of every small size: a change of size begins without old results."""
    ends = [0, *(e for e in ends if 0 < e < steps), steps]
    return set(range(steps)) - {i for a, b in zip(ends, ends[1:]) for i in likely(choice, steps, a, b)}


def ram_gb(choice, tokens, clips=1):
    """RAM for what is kept of so many clips at once: per layer 8 bits per number with their scales, or the four streams."""
    if choice is None:
        return 0.
    each = len(EXPERT_LAYERS) * (HEADS * 512 + 160) * tokens if choice.way == "balanced" else 2 * STREAMS * WIDTH * (tokens + 3 * ROWS)
    return each * clips * choice.texts / 1e9


def seen(clip, level):
    """What this clip is computed with at this noise level, besides itself and its LoRAs: whether the memory and the reference pictures are hidden, only nearby seconds are seen, and a negative prompt works."""
    near, against = getattr(clip, "near", None), getattr(clip, "against", None)
    return bool(forgets(clip, level)), bool(hides(clip, level)), bool(near and level <= border(clip.whole)), bool(against and against.on(level))


def breaks(clip):
    """The steps, from 0, before which this clip gets other LoRAs or sees something else, see seen(): old results do not fit there.
    The plan for reading the experts must know them before the clip begins."""
    before, out = None, []
    for i, level in enumerate(sorted({round(float(v), 6): float(v) for v in clip.levels[:-1]}.values(), reverse=True)):
        now = [[j for j, (at, _) in enumerate(getattr(c, "stages", None) or ()) if not j or level <= at][-1:] for c in (clip, getattr(clip, "second", None))], seen(clip, level)
        if i and now != before:
            out.append(i)
        before = now
    return out


def known(choice, breaks):
    """The choice with the steps that breaks() found."""
    return choice and dataclasses.replace(choice, breaks=tuple(sorted(breaks)))


def own(clip):
    """Numbers of the tokens that this clip makes itself: some of the picture, about ROWS, and all of its sound. Given frames and given sound stand still, and would hide how far the rest moves."""
    one = clip.V // clip.grid[0]
    picture = [i for i in range(0, clip.V) if i // one not in clip.frames] if clip.frames else range(clip.V)
    heard = [] if clip.sound is None else clip.sound.isfinite().all(1).tolist()
    return torch.tensor([*picture[::max(1, len(picture) // ROWS)], *(clip.S + i for i in range(clip.A) if i >= len(heard) or not heard[i])], dtype=torch.int64), len(picture[::max(1, len(picture) // ROWS)])


def step_of(levels, level):
    """(step from 0, steps) at this noise level. A sampler may also ask between two steps."""
    known = sorted({round(float(v), 6) for v in levels[:-1]}, reverse=True)
    return max(0, sum(v >= level - 2e-6 for v in known) - 1), len(known)


class Room:
    """RAM for the results of one clip, reserved once. If the card may not use it directly, the usual RAM."""
    def __init__(self, size, device):
        from .loader import Memory
        try:
            self.memory = Memory(size, device)
            self.data = self.memory.data
        except (MemoryError, OSError) as e:
            log.info("Shortcuts: usual RAM, so copies take a little longer (%s).", e)
            self.memory, self.data = None, torch.empty(size, dtype=torch.uint8)
        self.at, self.end = {}, 0

    def put(self, key, x):
        old = self.at.get(key)
        if old is None or old.shape != x.shape or old.dtype != x.dtype:
            size = x.numel() * x.element_size()
            if self.end + size <= len(self.data):
                old = self.data[self.end:self.end + size].view(x.dtype).view(x.shape)
                self.end = -(-(self.end + size) // 64) * 64
            else:
                old = torch.empty(x.shape, dtype=x.dtype)
            self.at[key] = old
        old.copy_(x)

    def close(self):
        self.at, self.data = {}, None
        if self.memory is not None:
            self.memory.close()


class Kept:
    """What one clip, its negative prompt or its second sound has from its last whole step. layers: those whose experts' results are there. rest: whether what they did to the streams is there. turn: their mixing of the four streams."""
    room, under = None, None

    def __init__(self):
        self.forget()

    def forget(self):
        self.layers, self.rest, self.open, self.row, self.turn = set(), False, False, 0, None

    def clear(self):
        self.forget()
        if self.room is not None:
            self.room.close()
            self.room = None


def clear(clips):
    for c in [x for c in clips for x in (c, getattr(c, "against", None), getattr(c, "second", None)) if x is not None]:
        if getattr(c, "kept", None) is not None:
            c.kept.clear()


class Shortcuts:
    """The choice through one try of a session. Model.step asks it. Every clip needs its `levels`: the noise levels of the video before every step, and the one at the end."""
    def __init__(self, choice, layers, device, say=lambda line: None):
        """layers: the numbers of those with experts."""
        self.choice, self.layers, self.device, self.say = choice, list(layers), torch.device(device), say
        self.whole = True                                            # whether the last pass used the experts, and with them a pass of the loader
        self.reuse = self.keeping = self.may = self.skip = self.full = False
        self.last, self.used, self.steps = None, [], 0

    def begin(self, clips, level, crew=None):
        """Before every pass of the model. crew: the clips, and behind them the negative prompts and second sounds that go through the layers in this step. Returns itself."""
        level, choice = float(level.max()) if torch.is_tensor(level) else float(level), self.choice
        self.i, self.steps = step_of(clips[0].levels, level)
        self.level, self.clips, self.crew, self.skip, self.whole = level, clips, crew or clips, False, True
        for c in self.crew:
            if getattr(c, "kept", None) is None:
                c.kept = Kept()
            under = id(getattr(c, "loras", None)), seen(c, level) if c in clips else None
            if c.kept.under != under:                                # other LoRAs from this step on, or it sees something else
                c.kept.forget()
                c.kept.under = under
        now, later = due(choice, self.i, self.steps), any(due(choice, j, self.steps) for j in ([self.i + 1] if choice.way == "balanced" else range(self.i + 1, self.steps)))
        self.reuse = choice.way == "balanced" and now and all(len(c.kept.layers) == len(self.layers) for c in self.crew)
        self.may = choice.way != "balanced" and now and all(c.kept.rest and c.kept.row < choice.row for c in self.crew)
        self.keeping, self.whole = later and not self.reuse and not self.full, not self.reuse
        if self.keeping and choice.way != "balanced":
            self.keeping = due(choice, self.i + 1, self.steps)       # the next step may be the one
        if self.whole and choice.way == "balanced":
            for c in self.crew:
                c.kept.layers = set()                                # half of an old step and half of this one must never meet
        return self

    # ---- balanced: the experts' results of every layer, as the next matrix takes them

    def keep(self, c, i, q, scale, low):
        """q, scale: the results in 8 bits. low: what the LoRA of the next matrix takes from them, or None."""
        parts = {"q": q, "scale": scale, "low": low}
        if c.kept.room is None:
            self._reserve(c, len(self.layers) * sum(x.numel() * x.element_size() + 64 for x in parts.values() if x is not None))
        for name, x in parts.items():
            if x is None:
                c.kept.room.at.pop((i, name), None)
            else:
                c.kept.room.put((i, name), x)
        c.kept.layers.add(i)

    def again(self, c, i):
        at = c.kept.room.at
        return tuple(at[i, name].to(self.device) if (i, name) in at else None for name in ("q", "scale", "low"))

    def _reserve(self, c, size):
        if self.choice.way != "balanced" and not self.enough(size / 1e9, f"from step {self.i + 1} on"):
            self.full, self.keeping = True, False
            clear(self.crew)
            return False
        c.kept.room = Room(size, self.device)
        return True

    def enough(self, need, which=""):
        """Whether the RAM has room for so many GB, with a line if not. balanced asks before the clip, because its reading is planned for all steps then."""
        from . import settings as S
        free = S.free_ram_gb()
        if need + 2 <= free:
            return True
        self.say(f"Shortcuts: every step is computed{which and ' ' + which}, because the kept results need {need:.1f} GB of RAM and {free:.1f} GB are free. "
                 + ("'fast' and 'turbo' need less." if self.choice.way == "balanced" else "Close other programs, or make the clip smaller."))
        return False

    # ---- fast and turbo: what all layers with experts together did to the streams

    def look(self, streams):
        """At the first layer with experts. True: the streams have got what these layers did last time, and all of them are left out."""
        if self.choice.way == "balanced" or not (self.may or self.keeping):
            return False
        some = [self._some(c, s) for c, s in zip(self.clips, streams)]
        if self.may:
            other = self.last and self.last[0] == self.level and self.last[1] is not self.clips[0]                    # the second prompt of cfg does what the first one did
            self.skip = self.last[2] if other else all([self._near(c, x) for c, x in zip(self.clips, some)])
        self.last = self.level, self.clips[0], self.skip
        self.whole = not self.skip
        for c, s, x in zip(self.crew, streams, [*some, *[None] * (len(self.crew) - len(some))]):
            if self.skip:
                for part, rest, turn in self._parts(c, s):
                    part.copy_(torch.baddbmm(rest.to(s.device).float(), turn, part.float()))
                c.kept.row += 1
                continue
            c.kept.forget()
            if self.keeping and (c.kept.room or self._reserve(c, sum(y.numel() * y.element_size() + 64 for y in (s, x) if y is not None))):
                c.kept.room.put("rest", s)
                if x is not None:
                    c.kept.room.put("some", x)
                c.kept.open, c.kept.turn = True, torch.eye(4, device=s.device).expand(len(s), 4, 4)
        return self.skip

    def _parts(self, c, s):
        """The streams [T, 4 * width] of a clip, what is kept for them and the matrices, some rows at a time and with the four streams apart."""
        for p in range(0, len(s), CHUNK):
            yield *(x[p:p + CHUNK].view(-1, STREAMS, WIDTH) for x in (s, c.kept.room.at["rest"])), c.kept.turn[p:p + CHUNK]

    def _some(self, c, s):
        """Rows of what the clip makes itself. References and text always look the same here."""
        if getattr(c, "own", None) is None:
            c.own = own(c)
        return s[c.own[0].to(s.device)]

    def _near(self, c, x):
        old, n = c.kept.room.at["some"].to(x.device), c.own[1]
        moved = [float((a.float() - b.float()).abs().mean() / b.float().abs().mean().clamp_min(1e-6)) if len(a) else 0. for a, b in ((x[:n], old[:n]), (x[n:], old[n:]))]       # a still picture has no sound
        log.info("Shortcuts, step %d: the picture moved by %.3f, the sound by %.3f. Limits: %.3f and %.3f.", self.i + 1, *moved, self.choice.change, self.choice.change * SOUND)
        return moved[0] <= self.choice.change and moved[1] <= self.choice.change * SOUND

    def passed(self, j, branches):
        """Before the results of a layer with experts go into the streams of crew[j]. branches: (result, post, mixing [T, 16]) of its attention and its feed-forward part."""
        kept = self.crew[j].kept
        if kept.open:
            for _, _, mixing in branches:
                kept.turn = torch.bmm(mixing.view(-1, 4, 4).float(), kept.turn)

    def after(self, j, s):
        """At the first layer behind them, once the streams have everything that they did."""
        c = self.crew[j]
        if c.kept.open:
            for part, rest, turn in self._parts(c, s):
                rest.copy_(torch.baddbmm(part.float(), turn, rest.to(s.device).float(), alpha=-1))
            c.kept.open, c.kept.rest = False, True

    # ---- both

    def end(self):
        """After every pass. The RAM goes when no later step can use it."""
        if not self.whole and self.i + 1 not in self.used:
            self.used.append(self.i + 1)
        if self.i + 1 >= stop(self.choice, self.steps):
            clear(self.clips)

    def line(self, steps):
        """For the report."""
        name = f"Shortcuts, {self.choice.way}: "
        if not self.used:
            few = not any(due(self.choice, i, steps) for i in range(1, steps))
            return name + "every step was computed" + (", because the clip has too few steps for it." if few else "." if self.choice.way == "balanced" or self.full else ", because the clip changed too much from step to step.")
        n = [str(i) for i in self.used]
        what = "used the experts' results of an earlier step" if self.choice.way == "balanced" else "left out the layers with experts"
        return f"{name}step{'s' if len(n) > 1 else ''} {n[0] if len(n) == 1 else ', '.join(n[:-1]) + ' and ' + n[-1]} of {steps} {what}."
