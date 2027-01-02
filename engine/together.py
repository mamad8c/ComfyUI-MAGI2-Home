"""Several generations at once, each with its own size, length, steps, sampler and bits. They share only the reading of the experts.

Every generation runs its usual sampler in a thread of its own. When it asks for the model, it waits until all others have asked too; then one
round goes through the model, and every head of experts is read once for all. Only one thread works at a time, always in the same order."""
import contextlib
import contextvars
import copy
import gc
import logging
import threading
import time
import traceback
import weakref
from types import SimpleNamespace

import torch

from . import fewer, lora, nearby, precision, references as R, second_sound, settings as S, when
from . import cancel as C, order as places
from .layout import LAYERS, lengths, token_count
from .live import Pace
from .loader import UNIT, Plan, make_plan
from .model import HEADS, Clip, Model
from .preview import Place
from .small import sizes_of
from .steps import sample
from . import time_left

log = logging.getLogger("MAGI-2 Home")
FURTHER = 93e3                                      # bytes on the card per token of every clip but the largest, see settings.work_gb
ROOM = .25                                          # GB per further clip: PyTorch's pool finds fewer gaps that fit when the sizes differ. With four small clips .7 was missing
MEMORY = ("ram_gb", "trunk_layers", "card_gb", "ssd_gb_s")


# ---- the calculation, without a card

def joined_bits(bits, exact=True):
    """Bits per weight that one round reads for clips with these numbers of bits. exact: every clip gets its own choice, and what any of them
    needs is read. At 1 bit all choices are the same. Every further clip adds .7 of what the one before added above 1 bit. Measured in two runs,
    where each clip takes 1.58 bits: 2.04 with two clips, about 2.2 with three and 2.45 with four. This gives 1.99, 2.27 and 2.47."""
    most = max(bits)
    return min(5., 1 + (most - 1) * sum(.7 ** i for i in range(len(bits)))) if exact and most > 1 else most


def timetable(passes, at_once, begun=()):
    """Which clips take part in each round. passes: how often each one still asks for the model. Those that have begun go on first, then the
    longest start; when one ends, the next takes its place."""
    left, active, rounds = list(passes), [i for i in begun if passes[i]], []
    waiting = sorted((i for i in range(len(passes)) if left[i] and i not in active), key=lambda i: -left[i])
    while waiting or active:
        while waiting and len(active) < at_once:
            active.append(waiting.pop(0))
        rounds.append(sorted(active))
        for i in active:
            left[i] -= 1
        active = [i for i in active if left[i]]
    return rounds


def timeline(budgets, tokens, at_once, kept_gb, disk, slow=1., exact=True, whole=None):
    """What every round costs. budgets: per clip, the bits of each of its passes. tokens: per clip. kept_gb: experts that stay in RAM and on the
    card. disk: GB/s. whole: GB that a step reads of a file with the same bits for every expert. Returns a list of dict(clips, bits, read_gb, card_seconds, seconds)."""
    at, result = [0] * len(budgets), []
    for r, some in enumerate(timetable([len(b) for b in budgets], at_once)):
        bits = joined_bits([budgets[i][at[i]] for i in some], exact and not whole)
        for i in some:
            at[i] += 1
        need = whole or precision.SIZE * bits
        read, card = need - ((1. if whole else .9) * min(kept_gb, need) if r else 0.), slow * sum(S.gpu_seconds(tokens[i]) for i in some)
        result.append(dict(clips=some, bits=bits, read_gb=read, card_seconds=card, seconds=max(card, read / disk)))
    return result


def busiest(rounds, tokens):
    """(tokens of the largest clip, tokens of the others) in the round that needs the most card memory."""
    sums = [(max(tokens[i] for i in some), sum(tokens[i] for i in some)) for some in rounds]
    largest, every = max(sums, key=lambda pair: 116e3 * pair[0] + FURTHER * (pair[1] - pair[0]))
    return largest, every - largest


def bytes_for(rounds, tokens):
    """Card memory that the clips of the busiest round work in."""
    largest, others = busiest(rounds, tokens)
    return 116e3 * largest + FURTHER * others


# ---- the threads

class Stopped(BaseException):
    """Ends the thread of a generation when the run is over for another reason."""


class Worker:
    """A generation in its own thread. resume() lets it work until it asks for something, and returns what it said: ("ready", request),
    ("call", what the model gets), ("done", result) or ("failed", exception). ComfyUI's samplers draw random numbers from PyTorch's common
    source, so every thread keeps the state of its own."""
    def __init__(self, work, device):
        self.go, self.back, self.device = threading.Semaphore(0), threading.Semaphore(0), torch.device(device)
        self.random = self.answer = self.said = None
        self.over, self.modes = False, (torch.is_inference_mode_enabled(), torch.is_grad_enabled())
        self.thread = threading.Thread(target=contextvars.copy_context().run, args=(self._work, work), daemon=True, name="MAGI-2 generation")

    def _work(self, work):
        self.go.acquire()
        try:
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            if isinstance(self.answer, BaseException):
                raise self.answer
            with torch.inference_mode(self.modes[0]), torch.set_grad_enabled(self.modes[1]):
                said = "done", work(self)
        except BaseException as e:
            said = "failed", e
        self.said, self.over = said, True
        self.back.release()

    def ask(self, kind, what):
        """Called in the thread: hands over and waits for the answer."""
        self.said = kind, what
        self.back.release()
        self.go.acquire()
        answer, self.answer = self.answer, None
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def _state(self):
        return torch.get_rng_state(), torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None

    def _set(self, state):
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state(state[1], self.device)

    def resume(self, answer=None):
        if self.over:
            return self.said
        if not self.thread.ident:
            self.thread.start()
        common = self._state()
        if self.random:
            self._set(self.random)
        self.answer = answer
        self.go.release()
        self.back.acquire()
        self.random = self._state()
        self._set(common)
        return self.said

    def stop(self):
        while self.thread.ident and not self.over:                   # again if it asks for something on its way out
            self.resume(Stopped())
        if self.thread.ident:
            self.thread.join()


class Seat:
    """What a sampler finds in the place of its Session. run() takes the same settings and gives the same result."""
    reports, many, numbers = (), 1, None                             # many: generations of the run. numbers: no single clip can be stopped here

    def __init__(self, worker):
        self.worker, self.bar, self.notes = worker, (0, 1), []

    def run(self, text, width, height, seconds, seed, levels, fps, frames=None, sound=None, noise=None, refs=None, drive=None, progress=lambda done, total, clean: None, bits=None,
            min_bits=None, quality="balanced", check=None, say=None, device=None, small=None, solver="euler", new=None, **pc):
        from .session import STATS, given_parts
        from .sparse import give
        several = isinstance(text, list)
        texts = text if several else [text]
        if len(texts) > 1 and drive is None:
            raise S.SetupError(f"It holds {len(texts)} clips. Here every generation makes one: set batch_size to 1, and connect one generation per clip.")
        seeds, noises = (seed, noise or [None]) if several and drive is None else ([seed], [noise])
        if width % 16 or height % 16:
            raise S.SetupError(f"Width and height must be multiples of 16, not {width} x {height}.")
        if any(t.ndim != 2 or t.shape[1] != 5120 or not len(t) for t in texts):
            raise S.SetupError("The prompt was not encoded for MAGI-2. Connect 'MAGI-2 Home Text Encode'.")
        frames, sound = given_parts(frames, sound, width, height, seconds, fps)
        self.progress, passes, pc = progress, len(levels[0]) - 1, dict(pc, loras=when.placed(pc.get("loras") or (), levels[0], drive is None))
        if drive and lora.apart(pc["loras"])[1]:
            from .report import Changed
            self.notes.append(Changed(second_sound.INSTEAD))
            pc["loras"] = second_sound.with_picture(pc["loras"])
        with torch.inference_mode(False), torch.no_grad():
            texts = [t.detach().float().clone() for t in texts]
        if pc.get("options"):
            pc["options"] = nearby.fitted(pc["options"], token_count(width, height, seconds, S.TEXT, fps, refs), width, height, seconds, fps, R.count(refs))
        model = self.worker.ask("ready", SimpleNamespace(             # comes back when its first round begins
            texts=texts, passes=passes, levels=levels, bits=bits, quality=quality, pc=pc, tokens=token_count(width, height, seconds, S.TEXT, fps, refs), refs=R.count(refs), follows=fewer.follows(refs, frames, lengths(seconds, fps)[0]),
            least=S.least_bits(min_bits, levels[0], pc.get("loras") or (), bits not in (None, "rise")), pixels_gb=fps * seconds * width * height * 12 / 1e9, size=f"{width}x{height}"))
        with torch.inference_mode(False), torch.no_grad():
            put = lambda x: x.detach().to(model.device, torch.float32, copy=True)
            given = dict(refs=R.ready(refs, STATS, model.device) if R.count(refs) else None, frames={i: put(x) for i, x in frames.items()}, sound=None if sound is None else put(sound),
                         **({} if new is None else {"new": new.to(model.device)}))
            clips, choice, near = [], (pc.get("options") or {}).get("attention"), (pc.get("options") or {}).get("nearby")
            for i, t in enumerate(texts):
                clip, how = Clip(model, t, width, height, seconds, seeds[0], fps, noises[0], **given), (max(len(texts), self.many), f"Text {i + 1}: " if len(texts) > 1 else "", len(texts) > 1)
                if small:
                    tiny = [Clip(model, t, s.width, s.height, seconds, seeds[0], fps, s.states and s.states[0], **{**given, "frames": {i: put(x) for i, x in s.frames.items()}, **({} if s.new is None else {"new": s.new.to(model.device)})}) for s in small.chain()]
                    clips.append(small.dress(clip, tiny, choice, levels[0], give, *how))
                else:
                    clips.append(give(clip, choice, levels[0], *how))
            stages, second = model.sets[_loras(pc)], model.seconds[_loras(pc, True)]
            for clip, own in [x for y in clips for x in zip(sizes_of(y), [*(s.levels for s in (small.chain() if small else ())), levels[0]])]:
                clip.loras, clip.stages = stages[0][1] if len(model.sets) > 1 else None, when.timed(stages, own)
                second_sound.give(clip, second, own)
                nearby.give(clip, near, fps)
                if getattr(clip, "sparse", None):
                    clip.sparse.notes = self.notes
            self.notes += [x for x in when.lines(pc.get("loras") or (), levels[0]) if x not in self.notes]
            if (pc.get("options") or {}).get("against"):
                from .report import Changed
                self.notes.append(Changed("Negative prompt: not used, because 'MAGI-2 Home Run Together' cannot do it yet. A sampler alone can."))
            if (pc.get("options") or {}).get("sound_again"):
                self.notes.append(Changed("Sound: no extra steps at the end, because 'MAGI-2 Home Run Together' cannot make them yet. The clip has the sound of its normal steps. A sampler alone can."))
            self.notes += [x for x in (*(getattr(y, "attention_note", None) for y in sizes_of(clips[0])), nearby.line(clips[0], near, fps)) if x]

            def change(work, small=small):
                result, small.seconds = self.worker.ask("change", (small, work))
                self.notes.append(f"{'Step' if small.steps == 1 else 'The steps up to'} {small.steps} ran at {small.width} x {small.height}. The change to {small.full[1] * 16} x {small.full[0] * 16} took {small.seconds:.0f} s of the round before it.")
                return result
            if drive is None:
                show, begun = lambda i, clean: self._show(clean[0]), None
                chain = small.chain() if small else []
                for s, following in zip(chain, [*(s.levels for s in chain[1:]), levels[0]]):
                    ideas, k = [], s.steps

                    def seen(i, clean):
                        ideas[:] = clean
                        show(i, clean)
                    sounds = [x.cpu() for x in sample(self, None, None, [sizes_of(clips[0])[0]], (s.levels[:k + 1], levels[1][:k + 1]), after=seen, begin=begun, solver=solver)[0][1:]]
                    idea, sizes_of(clips[0])[1].small = ideas.pop().cpu(), None
                    begun = k, [[x.to(model.device) for x in (change(lambda: s.begin(idea, sounds[0], following[k], 0), s)[0], *sounds)]]
                states = sample(self, None, None, clips, levels, after=show, begin=begun, solver=solver)
                result = [(state[0].cpu(), state[-1].cpu()) for state in states]                      # the last one is the second sound, if there is one
                return result if several else result[0]
            count = 0

            def call(which, video, sound, video_level, sound_level):
                nonlocal count
                count += 1
                one = clips[which].small if small and tuple(video.shape[1:]) == small.grid else clips[which]
                v, = self.step([one], [(video, sound)], video_level, sound_level)
                if not (torch.isfinite(v[0]).all() & torch.isfinite(v[1]).all()).item():
                    raise FloatingPointError(f"Pass {count} gave values that are not numbers. Lower the strength of the LoRA. Without a LoRA, undo any overclocking and restart ComfyUI. If it happens again, a weights file is damaged: delete it and download it again.")
                self._show(None)
                return v
            call.change = change if small else None
            return drive(call)

    def _show(self, clean):
        self.progress(*self.bar, clean)

    def step(self, clips, states, video_level, sound_level, *rest, schedule_level=None):
        """In the place of Model.step."""
        out, self.bar = self.worker.ask("call", (clips[0], states[0], video_level, sound_level, schedule_level))
        return [out]


class Home:
    """What a sampler node finds in the place of its MAGI2HomeSampler: the settings come from the real one, the session is a Seat."""
    def __init__(self, home, seat, screen):
        self.home, self.seat, self.screen = home, seat, screen

    def _begin(self, *args, **kwargs):
        return self.seat, self.home._begin(*args, **kwargs)[1]

    def _end(self, session):
        return ""


class Generation:
    """One clip of the run."""
    def __init__(self, number, make, about, home, device, screen):
        self.number, self.about = number, about
        self.request = self.plan = self.call = self.result = self.error = None
        self.done, self.left, self.longer = 0, 0, False
        self.energy, self.rounds, self.share, self.seconds = {}, [], 0., 0.
        self.worker = Worker(lambda worker: make(Home(home, self.seat, screen)), device)
        self.seat = Seat(self.worker)

    def failed(self, e):
        return f"Generation {self.number}: {str(e).strip() or type(e).__name__}"


# ---- the bits

class OwnPlan(Plan):
    """The plan of one generation in a run with others. The reading may stop between two rounds and start again: what it learned until then stays."""
    fresh, solved = frozenset(), -1

    def learn(self, layer):
        super().learn(layer)
        self.fresh = self.fresh | {layer}

    def begin(self, r):
        """As Plan.begin(), but once per round."""
        if r == self.solved:
            return
        if not self.learns:
            self.low, self.solved, self.fresh = self.lows[r], r, frozenset()
            return
        for i in range(len(self.score) - self.late) if r else ():
            while i not in self.fresh and i not in self.coming and not self.cancelled:
                time.sleep(.0005)
            if self.cancelled:
                return
            if i not in self.fresh:
                self.learn(i)
        self.solve(self.budget[r], self.lows[r])
        self.solved, self.fresh = r, frozenset()


class Shared:
    """The plans of all generations as one, for the loader and for Model.step. rounds: the generations in every round of this stretch.
    exact: every generation keeps the choice of bits that it would have alone. Otherwise all share one choice. limit: 1-bit pieces that a head has room for."""
    def __init__(self, rounds, exact, limit):
        self.rounds, self.exact, self.limit, self.rows, self.bumped, self.means, self._cancelled, self._late, self.r = rounds, exact, limit, {}, 0, [], False, 0, 0
        self.at, seen = [], {}                                       # at: per round, which pass of its own it is for each generation
        for some in rounds:
            self.at.append({g: g.done + seen.get(g, 0) for g in some})
            seen.update({g: seen.get(g, 0) + 1 for g in some})
        self.every = list(seen)
        self.active, self.part = next(((g.plan.active, g.plan.part) for g in self.every if hasattr(g.plan, "part")), (None, 1.))       # the same for all: _run() saw to it
        self.budget = [joined_bits([g.plan.budget[self.at[r][g]] for g in some], exact) for r, some in enumerate(rounds)]
        for g in self.every:
            g.plan.cancelled, g.energy = False, {}

    late = property(lambda self: self._late)
    cancelled = property(lambda self: self._cancelled)

    @late.setter
    def late(self, n):
        self._late = n
        for g in self.every:
            g.plan.late = n

    @cancelled.setter
    def cancelled(self, yes):
        self._cancelled = yes
        for g in self.every:
            g.plan.cancelled = yes

    # the loader's side, up to a round ahead of the card

    def _collect(self, i):
        some = self.rounds[self.r]
        if self.exact:
            self.level[i] = torch.stack([g.plan.level[i] for g in some], 1)
        else:
            self.level[i] = self.joint.level[i][:, None]

    def begin(self, r):
        self.r, some = r, self.rounds[r]
        for g in some:
            g.plan.begin(self.at[r][g])
        if not self.exact:
            self.joint = copy.copy(some[0].plan)
            self.joint.score = sum(g.plan.score for g in some)       # all clips count the same
            self.joint.solve(self.budget[r], max(g.plan.low for g in some))
        layers = len(some[0].plan.level)
        self.level, self.used = torch.zeros(layers, HEADS, len(some), 256, dtype=torch.int64), 0
        for i in range(layers):
            self._collect(i)

    def layer(self, i):
        some = self.rounds[self.r]
        for g in some:
            g.plan.layer(i)
        if not self.exact:
            self.joint.score[i] = sum(g.plan.score[i] for g in some)
            self.joint.level[i] = self.joint.pick(self.joint.score[i], self.joint.harm[i])
        self._collect(i)

    def margins(self, i):
        every = [plan.margins(i) for plan in ([g.plan for g in self.rounds[self.r]] if self.exact else [self.joint])]
        return None if every[0] is None else torch.stack(every).amax(0)

    def rows_of(self, layer, head, pieces, units):
        """The different choices of bits for this head, [n, 256], and which pieces they need together, [256, pieces]. Remembers for the card which clip
        has which choice. pieces: those of every level. units: the size of every piece."""
        uses, units = torch.tensor([[p in some for p in range(len(units))] for some in pieces]), torch.tensor(units)
        level, which = self.level[layer, head].unique(dim=0, return_inverse=True)
        used = torch.ones(256, dtype=torch.bool) if self.active is None else self.active[layer, head]
        need = uses[level].any(0) & used[:, None]
        over = int((need.sum(0) * units).sum()) - self.limit
        if over > 0 and len(level) > 1:                              # no room for all pieces of so many experts: clips with 1 bit take the 2 bits that are there anyway
            both = ((level == 0).any(0) & (level > 0).any(0) & used).nonzero()[:over, 0]
            level[:, both] = level[:, both].clamp_min(1)
            need, self.bumped = uses[level].any(0) & used[:, None], self.bumped + len(both)
        self.rows[self.r, layer, head] = dict(zip(self.rounds[self.r], which.tolist()))
        self.used += int((need.sum(0) * units).sum())
        return level, need

    def end(self):
        self.means.append(self.used / (len(self.level) * HEADS * 256))
        for g in self.rounds[self.r]:
            g.plan.end()

    # the card's side

    def split(self, layer, head, level):
        """The clips of this round by the choice of bits that they share: [(levels [256], numbers of the clips)]. layer: counted from the first with experts."""
        rows = self.rows.pop((self.now, layer, head))
        return [(level[row], [j for j, g in enumerate(self.here) if rows[g] == row]) for row in sorted({rows[g] for g in self.here})]

    def note(self, layer, head, found):
        for g, e in zip(self.here, found):
            g.energy[head] = e
            if len(g.energy) == HEADS:
                g.plan.saw(layer, torch.stack([g.energy.pop(h) for h in range(HEADS)]))


# ---- the run

def _loras(pc, second=False):
    """What tells the LoRAs of one generation from those of another. second: those of its second sound."""
    return repr([sorted(spec.items()) for spec in lora.apart(pc.get("loras"))[second] if spec["strength"]])


def _setup(session, requests, exact, at_once, extra, say, check, device):
    """Files, memory, bits and the order. Fills what session._open() needs, and returns it."""
    again = extra > 0                                                # the card was full in the last try
    from . import session as sessions
    session.warming = False
    session._join(check)
    pc = requests[0].request.pc
    options = {**dict(retries=3, keep_free_gb=S.KEEP), **(pc.get("options") or {})}
    every = [g.request.pc.get("options") or {} for g in requests]
    options["keep_free_gb"], options["retries"] = max(o.get("keep_free_gb", S.KEEP) for o in every), max(o.get("retries", 3) for o in every)
    unused = [name for name, used in (("piece_tokens", lambda o: o.get("piece")), ("waiting_tokens", lambda o: o.get("piece") and o.get("waiting") is not None), ("read_ahead", lambda o: o.get("read_ahead") == "on"), ("shortcuts", lambda o: o.get("shortcuts"))) if any(map(used, every))]
    if unused:
        S.changed(f"{' and '.join(filter(None, (', '.join(unused[:-1]), unused[-1])))} {'have' if len(unused) > 1 else 'has'} no effect here, because 'MAGI-2 Home Run Together' computes whole clips and plans the reading itself.")
    index, file, slow, n = S.check_experts(pc["experts"]), S.check_trunk(pc["trunk"]), S.slower(device), len(requests)
    typed_ram, options["keep_experts"] = pc.get("ram_gb") or None, fewer.fitting(fewer.shared(options.get("keep_experts")), index)[0]
    read_gb = index["gb"] * fewer.part(options["keep_experts"]) if "gb" in index else None
    pc = {**pc, "ram_gb": S.ram_there(typed_ram, index)}
    gc.collect()
    torch.cuda.empty_cache()
    tokens, pixels = [g.request.tokens + 1000 for g in requests], [g.request.pixels_gb for g in requests]
    pictures, keep = (sum(pixels) + max(pixels)) / 2, list(session.key[-1]) if session.key else None
    room = session.card_room(device)
    held = ((session.loader.host_bytes if session.loader else 0) + (session.trunk.size if session.trunk else 0)) / 1e9
    if not S.speed_known(index):
        say("Testing the SSD")
    if pc.get("ssd_gb_s"):
        S.find_way(index)
    disk = pc.get("ssd_gb_s") or S.disk_speed(index)
    free = S.free_ram_gb()
    if pc.get("ram_gb") is None and not (held and free > S.leave_gb(pictures) - 2):
        free = S.settled_ram_gb(check)                               # another session may have given its RAM back a moment ago
    loras = [spec for second in (False, True) for some in {_loras(g.request.pc, second): lora.apart(g.request.pc.get("loras"))[second] for g in requests}.values() for spec in some]       # every set is loaded once
    tables = lambda g, clips=1: sessions.tables_gb(g.request.pc.get("options") or {}, g.request.tokens, clips, g.request.refs)       # for Mamad-Attn
    sizes, most = S.layer_sizes(file), max(float(b) for b in index["levels"])

    def budget(q, kept):
        """As the generation would have it alone."""
        if "bits" in index:
            return [index["bits"]] * q.passes
        bits = S.choose_bits(q.tokens, disk, kept, q.quality, slow, q.levels[0], q.bits == "rise") if q.bits in (None, "rise") else list(q.bits)
        return [min(max(b, m), most) for b, m in zip(bits, q.least)]

    def attempt(m, tight=False, typed=False):
        """The run with m clips at once, or None if they don't fit. tight: with the least that can be tried. typed: the user wants this number, so it is tried."""
        largest, others = busiest(timetable([g.request.passes for g in requests], m), tokens)
        try:
            card, away = S.choose_card(pc.get("card_gb"), largest, file, index, device,
                                       extra + lora.size_gb(loras) + max(tables(g, m) for g in requests) + ROOM * (m - 1) + FURTHER * others / 1e9 + S.fragments_gb(largest + .8 * others) - S.fragments_gb(largest), pc.get("trunk_layers"), keep, spare=options["keep_free_gb"], card=room)
        except S.CardFull as e:
            if not tight and not typed:
                return None
            card, away = e.plan
            g = max(requests, key=lambda g: g.request.tokens)
            if tight:
                S.not_tested(f"Generation {g.number} ({g.request.size}, {g.about['seconds']}) does not fit on the card by our calculation, not even alone. {e.line}")
        away_gb = sum(sizes[i] for i in away) / 1e9 + lora.size_gb(loras, True)
        stays = held and session.key[-1] == tuple(away) and free > S.leave_gb(pictures) - 2        # once chosen it stays, while the PC has room left
        ram = pc.get("ram_gb")
        if not ram:
            read = [r["bits"] for r in timeline([budget(g.request, 0.) for g in requests], [t - 1000 for t in tokens], m, 0., disk, slow, exact, read_gb)]
            ram = S.auto_ram(index, free, held, pictures, S.experts_gb(index, largest - 1000, disk, read, slow=slow, least=1 if "bits" in index else min(max(g.request.least) for g in requests), clips=m, on_card=card), away_gb, disk, m)
            if stays and session.key[2] > ram - 10:                    # unless these clips can use much more than the last ones
                ram = session.key[2]
        if m > 1 and not typed and S.host_gb(ram, index, away_gb) + S.RAM_RESERVE > free + held:
            return None
        stay, ring = S.split_ram(ram, disk, index, away_gb, m)
        budgets = [budget(g.request, stay + card) for g in requests]
        rounds = timeline(budgets, [t - 1000 for t in tokens], m, stay + card, disk, slow, exact, read_gb)
        return SimpleNamespace(together=m, card_gb=card, away=away, away_gb=away_gb, ram_gb=ram, stay=stay, ring=ring, work=bytes_for([x["clips"] for x in rounds], tokens), budgets=budgets, rounds=rounds, total=sum(r["seconds"] for r in rounds))

    c = None
    for m in range(min(at_once, n), 0, -1) if at_once else range(1, n + 1):
        new = attempt(m)
        if at_once and new:
            c = new
            break
        if not at_once and new is None:
            break
        if new and (c is None or new.total < .97 * c.total):
            c = new
    tight = c is None
    if tight:                                                        # not even one alone, by calculation: try it with the least on the card
        c = attempt(1, True)
    wanted = min(at_once, n)
    if at_once and c.together < wanted:
        if again:
            S.changed(f"at_once: {c.together} instead of {at_once}, because the card's memory ran out.")
        else:
            S.not_tested(f"at_once is {at_once}, but by our calculation there is not enough memory for {wanted} at once. Trying anyway.")
            c, tight = attempt(wanted, typed=True), False
    c.tight = tight
    if typed_ram != pc["ram_gb"]:
        S.changed(S.ram_line(typed_ram, c.ram_gb, index, c.away_gb))
    less = session._refused(c.ram_gb, c.away)
    if less:
        S.changed(sessions._less(c.ram_gb, c.ram_gb - less))
        c.ram_gb, c.stay = c.ram_gb - less, c.stay - less
    c.file, c.index, c.device, c.disk, c.slow, c.options, c.tokens, c.exact, c.passed = file, index, device, disk, slow, options, tokens, exact, 0
    c.disk_typed = bool(pc.get("ssd_gb_s"))
    c.disk_seen, c.disk_day, c.doubt = S.shown(index, disk, c.disk_typed), None if c.disk_typed else S.speed_day(index), None
    c.from_ssd = []                                                  # here every layer that is not on the card waits in RAM
    c.key = str(pc["experts"]), str(pc["trunk"]), c.ram_gb, pc.get("ssd_gb_s"), sessions._device(device), sessions.weights(file, index), c.together, lora.size_gb(loras, True), tuple(c.away)
    session.match(c.key, c.card_gb)
    if session.loader is None:
        S.check_ram(c.ram_gb, index, c.away_gb, pc.get("ram_gb") is None, check)
    c.alone = []
    for g in requests:                                               # what each would take by itself with the same RAM and SSD
        loras = g.request.pc.get("loras") or ()
        try:
            card, away = S.choose_card(pc.get("card_gb"), g.request.tokens + 1000, file, index, device, lora.size_gb(loras) + tables(g), pc.get("trunk_layers"), None, spare=options["keep_free_gb"], card=room)
        except S.CardFull:
            card, away = c.card_gb, c.away
        stay, _ = S.split_ram(c.ram_gb, disk, index, sum(sizes[i] for i in away) / 1e9 + lora.size_gb(loras, True))
        c.alone.append(sum(precision.seconds(budget(g.request, stay + card), stay + card, disk, slow * S.gpu_seconds(g.request.tokens), read_gb)))
    session.setup = c
    return c


def run(home, jobs, exact=True, at_once=0, node_id=None, check=lambda: None, progress=lambda done, total: None, player=None, cancel=None):
    """jobs: (number, make, about) per generation: make(home) runs its sampler, about holds seconds, steps and sampler for the report.
    Returns the results of those that did not fail, in their order, and the report."""
    if cancel is not None:
        with C.use(cancel, len(jobs)):
            return run(home, jobs, exact, at_once, node_id, check, progress, player)
    from . import session as sessions
    home.session = session = home.session or sessions.Session()
    other = sessions._holder()
    if other is not None and other is not session:
        other.close()
    return _batches(home, session, jobs, exact, at_once, node_id, check, progress, player, sessions)


def _batches(home, session, jobs, exact, at_once, node_id, check, progress, player, sessions):
    from comfy import model_management as mm
    tries = 0
    while True:
        crew, complete = [], False
        try:
            with S.L.fewer_threads(), contextlib.ExitStack() as held:
                result = _run(home, session, crew, jobs, exact, at_once, node_id, check, progress, 2.5 * tries, player, held)
                complete = session.setup is not None and not any(g.error for g in crew)
                return result
        except torch.cuda.OutOfMemoryError as e:
            traceback.clear_frames(e.__traceback__)
            if session.setup is None and session.yield_card(mm.get_torch_device(), 1e30):       # full before the first step, beside what the last clip left there
                continue
            if session.setup is None or tries >= session.setup.options["retries"] or session.setup.passed > 2 or session.setup.tight:
                now = getattr(session.setup, "together", 1)
                if now > 1:                                          # fewer side by side take longer and give the same clips
                    at_once = now // 2
                    S.changed(f"at_once: {at_once} instead of {now}, because the card's memory ran out.")
                    continue
                raise S.SetupError("The card ran out of memory. Set at_once to a smaller number, or choose smaller or shorter clips.") from None
            tries += 1
            log.info("The card is fuller than expected: starting again with %.1f GB more left free", 2.5 * tries)
        except RuntimeError as e:
            if session.setup is not None and session.setup.tight and S.card_was_full(e) and not isinstance(e, S.SetupError):
                raise S.SetupError("The card ran out of memory. Choose smaller or shorter clips.") from None
            raise
        finally:
            for g in crew:
                g.worker.stop()
            crew.clear()
            session.setup = None
            if session.loader is not None:
                session.loader.stop(keep=complete and sessions.give_back.can_keep_card())
            sessions._holder = weakref.ref(session)
            gc.collect()
            torch.cuda.empty_cache()


def _run(home, session, crew, jobs, exact, at_once, node_id, check, progress, extra, player, held):
    """held: gets session.working() when the generations are prepared. Until then, their VAE may take the place of what the last clip left on the card."""
    from comfy import model_management as mm
    start, device = time.time(), mm.get_torch_device()
    cancel = C.active_cancel() or getattr(player, "cancel", None)

    def say(line):
        log.info(line)
        try:
            from server import PromptServer
            PromptServer.instance.send_progress_text(line, node_id)
        except Exception:                                            # only a message under the node
            pass

    # every generation prepares itself: noise, noise levels, and for ComfyUI's samplers a rehearsal that counts the passes
    for number, make, about in jobs:
        g = Generation(number, make, about, home, device, Place(player, len(crew)) if player else None)
        g.seat.many = len(jobs)
        g.index, g.cancelled_after = len(crew), None
        crew.append(g)
        kind, what = g.worker.resume()
        if kind == "failed":
            if type(what).__name__ == "InterruptProcessingException" or isinstance(what, torch.cuda.OutOfMemoryError) or not isinstance(what, Exception):
                raise what
            raise S.SetupError(g.failed(what)) from what
        if kind == "done":                                           # no step to make
            g.result = what
        else:
            g.request, g.left = what, what.passes
    requests = [g for g in crew if g.request]
    if not requests:
        return [g.result for g in crew], "No step was made."
    first = requests[0].request.pc
    for g in requests[1:]:                                           # generations.py runs those with another file in a run of their own
        if any(str(g.request.pc.get(name)) != str(first.get(name)) for name in ("experts", "trunk")):
            raise S.SetupError(f"Generations {requests[0].number} and {g.number} differ in the model file.")
    for name in MEMORY:
        if any(g.request.pc.get(name) != first.get(name) for g in requests):
            S.changed(f"{name}: {'auto' if first.get(name) is None else first[name]} for all, as in generation {requests[0].number}, because the generations share the memory.")
    some = [fewer.label((g.request.pc.get("options") or {}).get("keep_experts")) for g in requests]
    if "auto" in some:
        S.changed("experts: auto is for one clip at a time. Generations that run together use the 75% that other clips needed most.")
    some = [fewer.shared(x) for x in some]
    if len(set(some)) > 1:
        S.changed(f"experts: {some[0]} for all, as in generation {requests[0].number}, because the generations share the model.")
    from .session import _top_k
    top_ks = [_top_k((g.request.pc.get("options") or {}).get("top_k", 8)) for g in requests]
    if len(set(top_ks)) > 1:
        S.changed(f"experts_per_token: {top_ks[0]} for all, as in generation {requests[0].number}, because the generations share the model.")

    held.enter_context(session.working())
    c = _setup(session, requests, exact, at_once, extra, say, check, device)
    c.top_k = top_ks[0]
    if c.top_k != 8:
        S.note(f"{c.top_k} experts instead of 8 compute each part of the clips (experts_per_token). The same seed gives another clip.")
    order = f"{len(requests)} generations, " + ("all at once" if c.together >= len(requests) else f"{c.together} at once; when one is finished, the next one starts")
    say(f"{order}. About {c.total:.0f} s for {len(c.rounds)} rounds; one after the other, about {sum(c.alone):.0f} s. Both calculated.")
    time_left.tell([c.total])
    c.active, unread = fewer.active(c.options["keep_experts"], c.index), fewer.fitting(some[0], c.index)[1]
    if unread:
        S.changed(unread)
    elif c.active is not None:
        S.note(fewer.line(c.options["keep_experts"]))
        if line := fewer.earlier(c.index):
            S.note(line)
        if line := fewer.goes_on(c.options["keep_experts"], any(g.request.follows for g in requests)):
            S.note(line)
    here = session.taken(c)
    with torch.inference_mode(False), torch.no_grad(), contextlib.nullcontext() if c.tight else S.CardLimit(device, c.options["keep_free_gb"]):       # the loader's threads must write into the plans
        for g, b in zip(requests, c.budgets):
            g.plan = make_plan(c.index, b, g.request.least, OwnPlan, **fewer.given(c))
        loader = session._open(say)
        check()
        if not here:
            say("Loading the trunk")
        sets = {_loras(pc): lora.stages(lora.apart(pc.get("loras"))[0], c.file, device, log.info) for pc in {_loras(g.request.pc): g.request.pc for g in requests}.values()}
        seconds = {_loras(pc, True): second_sound.load(pc.get("loras"), c.file, device, log.info) for pc in {_loras(g.request.pc, True): g.request.pc for g in requests}.values()}
        if len(sets) > 1:
            log.info("%d different choices of LoRAs in this run: every clip gets its own.", len(sets))
        only = next(iter(sets.values()))
        always = only[0][1] if len(sets) == 1 and len(only) == 1 else None
        if here:
            model, here = here.again(c.file, check, always, c.top_k), None
        else:
            model = Model(c.file, device, check, session.trunk, always, **fewer.given(c), **places.given(c.index, c.file), **({"top_k": c.top_k} if c.top_k != 8 else {}))
        model.sets, model.seconds = sets, seconds
        model.project(*(t for g in requests for t in g.request.texts))
        model.look = spare = S.Spare(device, c.options["keep_free_gb"], max(c.tokens))
        t0, ready, total, done = time.time(), time.time() - start, sum(g.left for g in requests), 0
        read, bits, clock, waited, bumped, resized = [], [], [0.], 0., 0, False
        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)

        def switch(g, small, work):
            """Between two rounds: a generation changes its size, on a card without the model if there is no room beside it. The others wait."""
            nonlocal resized
            began, resized = time.time(), True
            loader.stop()
            for i in list(g.plan.coming):                            # as alone: the first large step knows what all layers used
                g.plan.learn(i)
            g.plan.solved, g.plan.fresh = -1, frozenset(range(len(g.plan.score)))
            torch.cuda.empty_cache()
            stays = torch.cuda.mem_get_info(device)[0] / 1e9 - c.options["keep_free_gb"] > small.gb
            say(f"Enlarging a clip from {small.width} x {small.height}, with the model {'on' if stays else 'off'} the card")
            if not stays:
                model.leave()
                torch.cuda.empty_cache()
            try:
                result = work()
            finally:
                small.rest()
            check()
            if not stays:
                model.back(c.file, check, session.trunk)
            return result, time.time() - began

        def answer(g, what):
            """Lets a generation go on until it asks for the model again. True if it ends earlier or later than planned."""
            nonlocal resized
            kind, said = g.worker.resume(what)
            while kind == "change":
                try:
                    done_ = switch(g, *said)
                except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as e:
                    raise RuntimeError(g.failed(e)) from e
                kind, said = g.worker.resume(done_)
            g.call = said if kind == "call" else None
            if kind == "call" and g.left:
                return False
            if kind == "call":                                       # a sampler that chooses its own number of steps
                g.plan.budget, g.plan.lows = g.plan.budget + [g.plan.budget[-1]] * 8, g.plan.lows + [g.plan.lows[-1]] * 8
                g.left, g.longer = 8, True
                return True
            early, g.left, g.seconds = g.left > 0, 0, time.time() - t0
            if kind == "done":
                g.result = said
            elif type(said).__name__ == "InterruptProcessingException" or isinstance(said, torch.cuda.OutOfMemoryError) or not isinstance(said, Exception):
                raise said
            else:
                g.error = said
                log.error("%s The others go on.", g.failed(said), exc_info=said)
                traceback.clear_frames(said.__traceback__)           # they hold its tensors on the card
            if cancel and cancel.total:
                cancel.mark_done([g.index])
            return early

        def collect():
            nonlocal waited, read, bits, bumped
            waited, read, bits, bumped = waited + loader.waited(), read + list(loader.per_step)[:n], bits + plan.means[:n], bumped + plan.bumped
            loader.stop(keep=True)
        try:
            while any(g.left for g in requests):
                if cancel and (cancel.requested or cancel.cancelled):
                    C.drop_jobs(cancel, requests, crew, t0, say)
                alive = [g for g in requests if g.left]
                if not alive:
                    break
                left, begun, sizes, m = [g.left for g in alive], [i for i, g in enumerate(alive) if g.done], [g.request.tokens + 1000 for g in alive], c.together
                while m > 1 and bytes_for(timetable(left, m, begun), sizes) > c.work:       # one ended early, and larger clips would meet than the card has room for
                    m -= 1
                table = [[alive[i] for i in some] for some in timetable(left, m, begun)]
                plan = Shared(table, exact, loader.slot_bytes // UNIT)
                n, resized = 0, False
                loader.start(plan, len(table), c.card_gb)
                pace = Pace(loader, c.disk_seen, c.disk_typed)
                for r, some in enumerate(table):
                    changed = False
                    for g in some:
                        if g.call is None and not g.done:
                            changed |= answer(g, model)
                    plan.here, plan.now = [g for g in some if g.call], r
                    if len(plan.here) < len(some):                       # one failed before its first round
                        break
                    clips, states, video, sound, schedule_levels = map(list, zip(*(g.call for g in plan.here)))
                    count = 0

                    def tick():
                        nonlocal count
                        count += 1
                        check()
                        spare(count - 1)
                        progress(LAYERS * done + count * len(plan.here), LAYERS * total)
                    out = model.step(clips, states, video, sound, plan, view, tick, schedule_levels)
                    n, c.passed, done = r + 1, c.passed + 1, done + len(plan.here)
                    total = max(total, done)
                    del clips, states
                    clock.append(time.time() - t0)
                    if c.passed == 1:
                        c.doubt = S.doubt_speed(c.index, c.disk, clock[-1], loader.waited(), loader.per_step[0], sum(loader.per_step))
                    work = [S.gpu_seconds(g.request.tokens) for g in plan.here]
                    for g, v, w in zip(plan.here, out, work):
                        g.done, g.left, g.share = g.done + 1, g.left - 1, g.share + (clock[-1] - clock[-2]) * w / sum(work)
                        g.rounds.append(c.passed)
                        if cancel and cancel.requested and C.drop_jobs(cancel, [g], crew, t0, say):
                            changed = True
                        else:
                            changed |= answer(g, (v, (LAYERS * done, LAYERS * total)))
                    del out
                    if cancel and cancel.requested:
                        changed |= C.drop_jobs(cancel, requests, crew, t0, say)
                    say(f"Round {c.passed} of {c.passed + len(table) - n}, generations {', '.join(str(g.number) for g in some)}. {clock[-1] / c.passed:.1f} s per round. {pace.step()}, {plan.means[r]:.3g} bits read")
                    if changed or resized:
                        break
                collect()
        except Exception as e:                                       # the card or the SSD failed: what is finished must not be lost
            again = isinstance(e, torch.cuda.OutOfMemoryError) and c.passed <= 2 and extra < 2.5 * c.options["retries"]       # run() tries once more with more room
            if type(e).__name__ == "InterruptProcessingException" or again or not any(g.result is not None for g in requests):
                raise
            log.error("%s", e, exc_info=e)
            traceback.clear_frames(e.__traceback__)
            for g in requests:
                if g.result is None and g.error is None and g.cancelled_after is None:
                    g.error, g.left, g.seconds = S.SetupError("The card ran out of memory.") if isinstance(e, torch.cuda.OutOfMemoryError) else e, 0, time.time() - t0
            collect()
    ok = [g for g in crew if g.error is None and g.cancelled_after is None]
    if not ok:
        if any(g.error for g in crew):
            raise S.SetupError(" ".join(g.failed(g.error) for g in crew if g.error))
        C.stop()
    if not any(g.error for g in crew):
        session.stays(c, model)
    log.info("Generations finished: %d of %d, %.0f s. At least %.1f GB of the card stayed free.", len(ok), len(crew), time.time() - start, spare.least / 1e9)
    return [g.result for g in ok], _report(c, requests, order, ready, clock, read, bits, waited, bumped, spare)


def _report(c, requests, order, ready, clock, read, bits, waited, bumped, spare):
    from .report import Changed
    said = [(isinstance(note, Changed), f"Generation {g.number}: {note}") for g in requests for note in g.seat.notes]
    more = S.told()
    lines = [*(f"CHANGED: {line}" for line in [line for changed, line in said if changed] + [line for line in more if isinstance(line, Changed)]), order + ".", f"{ready:.0f} s to load, {clock[-1]:.0f} s for {len(clock) - 1} rounds. One after the other, the steps would take about {sum(c.alone):.0f} s (calculated).", ""]
    for g, alone in zip(requests, c.alone):
        if g.cancelled_after is not None:
            status = f"STOPPED after step {g.cancelled_after}."
        elif g.error:
            status = f"FAILED: {str(g.error).strip() or type(g.error).__name__}"
        else:
            status = f"{precision.text(g.plan.budget[:g.done])} bits. {g.share:.0f} s of the rounds, alone about {alone:.0f} s. Ready after {g.seconds:.0f} s."
        lines.append(f"Generation {g.number}: {g.request.size}, {g.about['seconds']}, {g.about['steps']}, {g.about['sampler']}, " + status)
    bits_note = ("The clips shared one choice of bits: each differs a little from the clip alone. For exact clips, set precision to 'as alone'." if not c.exact else
                 "bits is 'rise': it follows the room that the clips have together, so a clip alone can get other bits, and then differs a little." if any(g.request.bits == "rise" for g in requests) else
                 "Every clip got the bits that it would get alone." if not bumped else
                 f"Every clip got the bits that it would get alone, but {bumped} times an expert got 2 bits instead of 1 because the pieces for all clips did not fit. Clips can differ a little from those alone. Fewer at_once avoids it.")
    lines += ["", bits_note] + [f"Generation {g.number} asked for more steps than planned: it differs a little from the clip alone." for g in requests if g.longer]
    lines += [f"The card waited {waited:.0f} s for the SSD ({c.disk_seen:.1f} GB/s{f', measured on {c.disk_day} and remembered' if c.disk_day else ''}).",
              f"Card: at least {spare.least / 1e9:.1f} GB stayed free, {len(c.away)} of {LAYERS} trunk layers waited in RAM, {c.card_gb:g} GB of experts stayed on the card. RAM for this pack: {c.ram_gb:g} GB.",
              *([c.doubt] if c.doubt else []), "", "Round: generations | bits read per weight | GB read | seconds"]
    for r, (b, n) in enumerate(zip(bits, read)):
        lines.append(f"{r + 1}: {', '.join(str(g.number) for g in requests if r + 1 in g.rounds)} | {b:.2f} | {n / 1e9:.1f} | {clock[r + 1] - clock[r]:.1f}")
    notes = [line for changed, line in said if not changed] + [line for line in more if not isinstance(line, Changed)]
    return "\n".join(lines + [f"Note: {line}" for line in notes])
