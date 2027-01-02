"""One clip or several from the settings, and what stays in RAM until the next one.

prepare() runs before the text is encoded: it checks everything, then fetches a part of the first step in the background.
run() makes the clips: as many at once as fit and pay off, the others after them."""
import contextlib
import dataclasses
import functools
import gc
import logging
import os
import threading
import time
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch

from . import estimate, fewer, give_back, kernels, latentflow, lora, plan as whole_plan, precision, references as R, resume, settings as S, shortcuts as Sh, when
from . import against, cancel as C, early, order as places
from .clips import share_out
from .layout import EXPERT_LAYERS, FPS, LAYERS, first_step, lengths, token_count
from .live import Live, Pace
from .loader import HostPinLimit, Loader, beside_text, make_plan
from .one_size import OneSizeLoader
from .model import Clip, Model
from .parts import Parts
from . import sparse
from .report import Changed
from .small import sizes_of
from .sparse import give
from .steps import sample, schedule
from .system import names_the_test
from .trouble import cancelled
from . import nearby, second_sound, sound_steps, stream_int10 as S10, time_left
from .trunk import Trunk, can_read_each_step, written_first

log = logging.getLogger("MAGI-2 Home")
STATS = Path(__file__).parent / "audio_latent_stats.safetensors"
OPTIONS = dict(read_ahead="auto", retries=3, keep_free_gb=S.KEEP, attention=None, shortcuts=None, piece=None, waiting=None, disk=None, resume=False, nearby=None, keep_experts="all", top_k=8, sound_again=None)      # resume: see resume.folder(). attention: a sparse.Choice. shortcuts: a shortcuts.Choice. nearby: a nearby.Choice. piece: tokens at once, 0: never in pieces, None: auto. disk: False: no trunk layers from the SSD, "more": also with less RAM than usual, see trunk_from_ssd. keep_experts: see fewer.py. top_k: experts per token (8, 7 or 6)


def _top_k(value):
    if value is None:
        return 8
    if isinstance(value, bool):
        raise S.SetupError(f"experts_per_token (top_k): choose 8, 7 or 6, not {value!r}.")
    try:
        k = int(value)
    except (TypeError, ValueError):
        raise S.SetupError(f"experts_per_token (top_k): choose 8, 7 or 6, not {value!r}.") from None
    if not 1 <= k <= 8:
        raise S.SetupError(f"experts_per_token (top_k): choose 8, 7 or 6, not {value!r}.")
    return k
TRUNK_BESIDE_RAM = False                            # True: the trunk comes to the card while the RAM is still being reserved. Up to 3 s sooner by calculation, but it never ran on a card
_holder = lambda: None                              # weak: the session that holds RAM now. Two shares would not fit.


FULL = "The card ran out of memory in step {}. Choose a smaller or shorter clip, or close other programs that use the card. {}"


def _fit(e, width, height, seconds, fps, refs):
    """What would fit, after a CardFull."""
    def small_enough(w, h, s):
        return token_count(w, h, s, S.TEXT, fps, refs) + 1000 <= e.tokens - 100
    fits = max((i / 2 for i in range(2, int(2 * seconds) + 1) if small_enough(width, height, i / 2)), default=0)
    text = f"At {width} x {height}, " + (f"up to {fits:g} s should fit." if fits else "not even 1 s fits by our calculation.")
    if fits >= seconds:
        return text
    for h in range(height - height % 16 - 16, 255, -16):             # the same shape and length, the largest first
        w = max(16, round(width * h / height / 16) * 16)
        if w < width and small_enough(w, h, seconds):
            return f"{text} At {seconds:g} s, up to {w} x {h} should fit."        # web/what_now.js makes buttons of both
    return text


def _cheaper(options):
    return options["attention"] is not None and options["attention"].method != "full"


def tables_gb(options, tokens, clips=1, refs=0):
    """The card's memory that Mamad-Attn, nearby seconds and a negative prompt need beyond full attention."""
    more = options.get("near_gb", 0.) + against.room_gb(options, tokens)
    if options.get("attention") is None or options["attention"].method != "mamad":
        return more
    return more + sparse.tables_gb(tokens, clips, refs, bool(sparse._without_kernels("cuda")))


def _way_out(options):
    return " Or set 'MAGI-2 Home Attention' to full: then the clip can be computed in pieces." if _cheaper(options) and options["piece"] is None else ""


def _working(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with self.working():
            return method(self, *args, **kwargs)
    return call


def _device(device):
    d = torch.device("cuda" if device is None else device)
    return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d


def _parts(file):
    """The paths of the trunk's files."""
    return [getattr(part, "path", None) for part in getattr(getattr(file, "file", None), "parts", (file,))]


def stamps(*paths):
    """Tells files apart that were replaced atomically with the same length and date."""
    return tuple((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) for st in map(os.stat, filter(None, dict.fromkeys(paths))))


def weights(file, index):
    """Of the experts, and of a separate trunk."""
    side = [index["side"]] if isinstance(index.get("side"), (str, os.PathLike)) else []
    return index["id"], stamps(*index.get("files", ()), *side, *_parts(file))


def _current(c, device):
    """The model may have been replaced while the text was encoded."""
    try:
        return c is not None and c.key[4] == _device(device) and c.key[5] == weights(c.file, c.index)
    except OSError:
        return False


def _back_to_all():
    """PyTorch keeps what was freed for itself. This gives it to other programs, and to what counts the free memory of the card."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Session:
    """Belongs to the node. ComfyUI drops the node when another workflow runs or when the user frees the memory; the RAM goes with it."""

    def __init__(self):
        self.loader, self.trunk, self.key, self.setup, self.thread, self.failed, self.warming, self.planned, self.saved, self.keeper = None, None, None, None, None, None, False, None, None, None
        self._guard, self._active, self.less = threading.RLock(), 0, None                # less: (RAM and trunk layers of a clip, how many GB of it the system refused)
        self.rests = None                                                                # between two clips: (what the trunk on the card is, its model, its bytes there)

    @contextlib.contextmanager
    def working(self):
        """A size change can temporarily leave a card idle in the middle of a clip."""
        with self._guard:
            self._active += 1
        try:
            yield
        finally:
            with self._guard:
                self._active -= 1

    def _kept(self, device):
        data = getattr(self.loader, "kept", None)
        return len(data) if data is not None and data.device == _device(device) else 0

    def _resting(self, device):
        """Bytes of the trunk that stay on this card for the next clip."""
        return self.rests[2] if self.rests and self.rests[0][0] == _device(device) else 0

    def yield_card(self, device, needed_bytes):
        """Give up only idle GPU storage, and as little as is enough: the experts, the trunk, or both. Host regions survive a request from another model."""
        if self.thread is threading.current_thread():
            return 0
        with self._guard:
            if self._active or needed_bytes <= 0:
                return 0
            experts, trunk = 0 if self.loader is None or self.loader.running else self._kept(device), self._resting(device)
            ways = [way for way in ((experts, True, False), (trunk, False, True), (experts + trunk, True, True)) if way[0]]
            if not ways:
                return 0
            held, some, whole = min((way for way in ways if way[0] >= needed_bytes), default=ways[-1])
            if some and experts:
                self._join()
                self.loader.let_go()
            if whole:
                self.rests = None
            log.info("Gave back %.2f GB on the card for another model.", held / 1e9)
            return held

    def stays(self, c, model):
        """After a clip: its trunk stays on the card for the next one. Not if the clip was enlarged at the end, on a card without the model."""
        if model.embed and give_back.can_keep_card() and give_back.alone:
            self.rests = _place(c), model.rest(), model.bytes()

    def taken(self, c):
        """The model that the last clip left on the card, if it is right for this one. From here on it is this clip's: if anything goes wrong, it leaves the card."""
        rests, self.rests = self.rests, None
        if rests and rests[0] == _place(c):
            log.info("The trunk is still on the card.")
            return rests[1]
        if rests:
            del rests
            _back_to_all()

    def leave_card(self):
        """The trunk that stayed goes."""
        if self.rests and not self._active:
            self.rests = None
            _back_to_all()

    def card_room(self, device):
        """GB for planning. Reusing the same tensors avoids reserving their share of the card twice."""
        held = self._kept(device) + self._resting(device)
        if held:
            free, total = torch.cuda.mem_get_info(device)
            return min(free + held, total) / 1e9, total / 1e9

    def match(self, key, card):
        if self.key != key:
            self.close(card=False)
        elif self.loader is not None:
            self.loader.fit_card(card)

    def close(self, card=True):
        """card: also the trunk that stays on the card for the next clip. It always goes with the layers that wait in RAM."""
        with self._guard:
            self._join()
            gone = getattr(self.loader, "kept", None) is not None
            if self.loader is not None:
                self.loader.close()
            if self.trunk is not None:
                self.trunk.close()
            if self.rests and (card or self.trunk is not None):
                self.rests, gone = None, True
            self.loader = self.trunk = self.key = self.setup = self.less = None
            self.failed = None
            if gone:
                _back_to_all()

    def _join(self, check=lambda: None):
        """Ends the reading ahead after the head it is at. Everything that it brought stays. `check` may raise to stop the run."""
        self.warming = False
        if self.thread is not None:
            while self.thread.is_alive():
                self.thread.join(.2)
                check()
            self.thread = None

    def _opened(self, check=lambda: None):
        """Waits for the thread of prepare(). Raises what went wrong there."""
        self._join(check)
        if self.failed:
            failed, self.failed, self.setup = self.failed, None, None
            raise failed

    def _there(self, index):
        """GB that the first step finds in RAM already. With experts of several sizes, some of what the last step left is of no use to the first."""
        return getattr(self.loader, "there_gb", 0.) * (1. if "gb" in index else .6)

    def _say_the_time(self, c, small, width, height, seconds):
        """One line in the log: the seconds of all steps by calculation, at every size of the clip. Only a line, so nothing here may stop a clip."""
        try:
            steps, video, way = len(c.budget), lengths(seconds, c.fps)[0], c.options["attention"]
            way = way and dict(method=way.method, version=way.version, first=way.first or first_step(way.method, steps, any(x["strength"] for x in lora.apart(c.loras)[0]), way.short), last=way.last, tau=way.tau, tau_noise=way.tau_noise, keep=way.keep, extra=way.extra,
                               full_layers=len(way.full_layers), automatic=not way.first)
            loras, card, whole = [estimate.lora(x["path"], x["strength"], x["skip"], lora.mine(x)) for x in c.loras], torch.cuda.get_device_name(c.device), video * (width // 16) * (height // 16)
            loras = [x and dict(x, beside=spec.get("beside")) for x, spec in zip(loras, c.loras)]
            sizes, times = [*((s.steps, s.width, s.height) for s in (small.chain() if small else ())), (steps, width, height)], []
            short = Sh.taken(None if c.piece else c.options["shortcuts"], steps, [s.steps for s in (small.chain() if small else ())])
            for i, read in enumerate(c.reading):
                read = max(0., read - self._there(c.index) / c.disk) if i == 0 else read
                w, h = next((w, h) for until, w, h in sizes if i < until)
                own = video * (w // 16) * (h // 16)
                near = nearby.share(c.options["nearby"], c.tokens - 1000 - whole + own, own, video, c.fps, c.ref_tokens or 0) if nearby.works(c.options.get("nearby"), c.levels[0][i]) else 1.
                times.append(((w, h), max(0. if i in short else read, c.together * estimate.one_step(way, i, c.tokens - 1000 - whole + own, own, whole, card, c.plan, estimate.link_now(), loras, c.slow, near=near, top_k=c.top_k, short=c.options["shortcuts"] if i in short else None))))
            time_left.tell([s for _, s in times], -(-c.clips // c.together))
            each = [(size, [s for at, s in times if at == size]) for size in dict.fromkeys(at for at, _ in times)]
            log.info("About %.0f s for the %d steps%s.", sum(s for _, s in times), steps, "" if len(each) < 2 else ": " + ", ".join(f"{len(some)} at {w} x {h} with {sum(some) / len(some):.0f} s" for (w, h), some in each))
        except Exception as e:
            log.info("No time by calculation for these steps (%s: %s).", type(e).__name__, e)

    # ---- before the text is encoded

    @names_the_test
    @_working
    def prepare(self, experts, trunk, width, height, seconds, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None, fps=FPS, levels=None, refs=None, device=None,
                say=lambda text: None, ahead=True, check=lambda: None, options=None, clips=1, loras=(), min_bits=None, text_gb=S.TEXT_FILE):
        """Checks the files, the memory and the SSD, and chooses what is on auto. The prompt has no part in it: a seed and settings
        give the same clip whatever ran before. With `ahead`, a thread then reserves the RAM and starts to read. options: see OPTIONS.
        loras: [{"path", "strength", "skip"}]. min_bits: the fewest bits that an expert may get, see settings.least_bits.
        text_gb: RAM that the text encoder will need meanwhile."""
        global _holder
        began = time.time()
        self._join(check)
        self.failed = None                                                         # of a run that was stopped before it could say so
        levels, options, notes = levels or schedule(), {**OPTIONS, **(options or {})}, []
        wish = str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device), options, clips, _named(loras), min_bits
        loras = when.placed(loras, levels[0])
        steps = len(levels[0]) - 1
        S.check_card(device)
        index, file = latentflow.at_bits(S.check_experts(experts), bits), S.check_trunk(trunk)
        kept, unread = fewer.fitting(options["keep_experts"], index)
        options = {**options, "keep_experts": kept}                                # its own: `wish` must stay what the user asked for
        some, active, top_k = fewer.part(options["keep_experts"]), fewer.active(options["keep_experts"], index), _top_k(options.get("top_k", 8))
        typed_ram, ram_gb = ram_gb, S.ram_there(ram_gb, index)
        if width % 16 or height % 16:
            raise S.SetupError(f"Width and height must be multiples of 16, not {width} x {height}.")
        other = _holder()
        if other is not None and other is not self:
            other.close()
        gc.collect()
        torch.cuda.empty_cache()
        size, more = token_count(width, height, seconds, S.TEXT, fps, refs), R.count(refs)
        if more:
            say(f"The references add {more:,} tokens to the {size - more:,} of {'the' if clips == 1 else 'every'} clip: about {more / (size - more):.0%} more for the card to compute in every step")
        keep, slow = list(self.key[-1]) if self.key else None, S.slower(device)
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        pictures = fps * seconds * width * height * 12 / 1e9 * (clips + 1) / 2     # all clips are there as pictures, and one of them twice
        finished, pictures = pictures, max(pictures, Sh.ram_gb(options["shortcuts"], size) / 2)            # leave_gb() counts it twice. What shortcuts keep is gone before the pictures come
        if not S.speed_known(index):
            say("Testing the SSD")
        if ssd_gb_s:
            S.find_way(index)
        disk = ssd_gb_s or S.disk_speed(index)
        day = None if ssd_gb_s else S.speed_day(index)
        options = nearby.fitted(options, size, width, height, seconds, fps, more)
        tables = tables_gb(options, size, clips, more)
        room = self.card_room(device)
        together = 1 if clips == 1 or card_gb is not None else share_out(clips, size, file, index, device, disk, ram_gb, held, pictures, quality, bits, slow, levels[0], trunk_layers, keep, options["keep_free_gb"], loras=loras, min_bits=min_bits,
                                                                                    card=room, **({"lora_gb": lora.size_gb(loras) + tables} if tables else {}))
        tight = small = None
        try:
            card, away = S.choose_card(card_gb, size + 1000, file, index, device, lora.size_gb(loras) + tables, trunk_layers, keep, together, options["keep_free_gb"], card=room)
        except S.CardFull as e:
            (card, away), together, small = e.plan, 1, e
        pictures = max(pictures, Sh.ram_gb(options["shortcuts"], size, together) / 2)
        away_gb, asked = sum(S.layer_sizes(file)[i] for i in away) / 1e9 + lora.size_gb(loras, True), ram_gb
        if ram_gb is None:                                                         # auto: once chosen it stays, while the PC has room left
            stays = lambda free: held and self.key[-1] == tuple(away) and free > S.leave_gb(pictures) - 2
            free = S.free_ram_gb()
            if not stays(free):
                free = S.settled_ram_gb(check)
            useful = S.experts_gb(index, size, disk, bits, quality, slow, levels[0], max(S.least_bits(min_bits, levels[0], loras, bits not in (None, "rise"))), together, card)
            ram_gb = S.auto_ram(index, free, held, pictures, useful, away_gb, disk, together)
            if stays(free) and self.key[2] > ram_gb - 10:                          # unless this clip can use much more than the last one
                ram_gb = self.key[2]
        p, from_ssd = None, []
        clip, pc = self._ask(file, index, device, size, clips, disk, slow, held, pictures, loras, options, levels[0], bits, quality, min_bits)
        if small or options["piece"] or S.host_gb(ram_gb, index, away_gb) + S.RAM_RESERVE > S.free_ram_gb() + held or S.host_gb(ram_gb if asked is None else 0., index, away_gb) > S.lockable_gb(.5):            # today's way has no room: engine/plan.py looks for another
            cheaper = _cheaper(options)
            whole = SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + tables})                # in pieces there are no tables
            clip.lora_gb += options.get("near_gb", 0.)

            def look(way):
                """(plan, whether it needs full attention). way: trunk_from_ssd, see settings.by_hand()"""
                by_hand = dict(card_gb=card_gb, ram_gb=asked, trunk_layers=trunk_layers, piece=options["piece"], waiting=options["waiting"] if options["piece"] else None, disk=way)
                p = self._other_way(file, whole, pc, {**by_hand, "piece": 0} if cheaper else by_hand)
                if cheaper and (options["piece"] or not (p and p.fits)):                         # parts.py knows only full attention
                    mamad = options["attention"].method == "mamad" and not sparse._without_kernels("cuda")             # it can be computed in pieces, see parts.chosen_pairs()
                    q = self._other_way(file, SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + whole_plan.MAMAD_GB * size}) if mamad else clip, pc, by_hand)
                    if q and q.piece:
                        return q, not mamad
                return p, False

            (p, full), way = whole_plan.with_ssd(look, options["disk"], lambda: can_read_each_step(file, "more"))
            if way != options["disk"]:
                options = {**options, "disk": way}
            if full:
                was = options["attention"]
                options = {**options, "attention": None}
                notes.append(Changed(f"Attention: full instead of {sparse.named(was)}, because this clip is computed in pieces. " + ("There Mamad-Attn needs our kernels for RTX 30, 40 and 50 cards, and this card cannot run them." if was.method == "mamad" else "Only Mamad-Attn and full attention can do that.")))
                log.warning("%s", notes[-1])
            if p and not p.fits and not p.piece:
                p = None
        if p:
            log.info(p.why)
            say(p.why)
            card, from_ssd, away, together = p.share_gb, p.disk, sorted(p.away + p.disk), p.together
            away_gb = (sum(S.layer_sizes(file)[i] for i in p.away) + p.places * max((S.layer_sizes(file)[i] for i in p.disk), default=0)) / 1e9 + lora.size_gb(loras, True)
            ram_gb, options = away_gb + p.stay_gb + p.ring_gb, {**options, "keep_free_gb": p.keep_free_gb}
            beside = " and ".join(name for name, there in (("references", more), ("several clips", clips > 1)) if there)
            if p.piece and beside and options["attention"] and options["attention"].method == "mamad":
                S.not_tested(f"{sparse.named(options['attention'])} is not tested yet with {beside} in clips that are computed in pieces.")
        elif small:
            tight = _fit(small, width, height, seconds, fps, refs)
            S.not_tested(f"{small.line} {tight}")
        self.planned, less = p, self._refused(ram_gb, away)
        if less:
            notes.append(Changed(_less(ram_gb, ram_gb - less)))
            ram_gb -= less
            if p:
                p.stay_gb, p.ram_gb = p.stay_gb - less, p.ram_gb - less
        key = str(experts), str(trunk), ram_gb, ssd_gb_s, _device(device), weights(file, index), together, lora.size_gb(loras, True), tuple(from_ssd), tuple(away)
        self.match(key, card)
        if self.loader is None:
            S.check_ram(ram_gb, index, away_gb, asked is None, check, **({"ring": p.ring_gb} if p else {}))
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        early, why = S.ahead_now(options["read_ahead"], ram_gb, index, away_gb, held, text_gb=text_gb)
        stay, ring = (p.stay_gb, p.ring_gb) if p else S.split_ram(ram_gb, disk, index, away_gb, together)
        budget = S.choose_bits(size, disk, stay + card, quality, slow, levels[0], bits == "rise", together) if bits in (None, "rise") else list(bits)
        most = max(float(n) for n in index["levels"])
        if max(budget) > most:
            notes.append(f"{most:g} bits at most, because magi2_experts_2bit_to_4bit is missing.")
        least = S.least_bits(min_bits, levels[0], loras, bits not in (None, "rise"))
        if max(least) > 1:
            notes.append(f"No expert gets less than {max(least):g} bits" + (", because a LoRA is used with few steps: experts at 1 bit left coloured streaks there." if min_bits is None else ".") + " Setting: min_bits.")
        budget = [min(max(b, m), most) for b, m in zip(budget, least)]
        if "bits" in index:
            rates = {form[0][0] for form in index["forms"]}
            kind = "QTIP Mix" if len(rates) > 1 else "QTIP" if index["bits"] < 4 else "4-bit"
            scope = "on average across layers" if len(rates) > 1 else "for every expert"
            budget = [index["bits"]] * steps
            if index.get("entropack"):
                kind = "EntroPack"
                scope = "on average across experts"
            source = index.get("source") or ("INT4 ConvRot" if index.get("convrot") else f"Alisson's {kind} file")
            notes = [f"{source} uses {index['bits']:g} bits {scope}. The file fixes the precision, so quality, bits and min_bits have no effect."]
            if index.get("source", "").startswith("SN-") and lora.size_gb(loras, True):
                notes.append(f"A LoRA here also changes experts. {source} sorts their neurons, so that part of the LoRA doesn't fit: the picture can suffer. Other weights take it as it is.")
            if index.get("latentflow"):
                notes = [latentflow.line(index)]
        needs = S.host_gb(0., index, away_gb) - S.L.HEADS * index["side_bytes"] / 1e9
        if asked != typed_ram:
            notes.append(Changed(S.ram_line(typed_ram, ram_gb, index, away_gb)))
        if asked is not None and asked < needs - .5:
            notes.append(f"ram_gb is {asked:g}, but this clip needs at least {needs:.0f} GB of RAM.")
        if bits is None and len(budget) > 1 and budget[0] == budget[1] and max(least) == 1 and "bits" not in index:
            notes.append("The first step takes as many bits as the others: with this noise schedule it already shapes the clip.")
        if unread or options["keep_experts"] != "all":
            notes.append(unread or fewer.line(options["keep_experts"]))
            if line := fewer.earlier(index):
                notes.append(line)
        if top_k != 8:
            notes.append(f"{top_k} experts instead of 8 compute each part of the clip (experts_per_token). The same seed gives another clip.")
        for note in notes:
            log.info(note)
        again = sum(S.layer_sizes(file)[i] for i in from_ssd) / 1e9 / disk                            # seconds of every step for the layers that come from the SSD
        work = [slow * together * (S.gpu_seconds(size) if top_k == 8 else max(.1, S.gpu_seconds(size) - (1 - top_k / 8) * estimate.EXPERT_WORK * (size / 30814)))] * steps
        read = lambda n: precision.seconds([b * n for b in budget], stay + card * (n if "gb" in index else 1), disk, 0, index["gb"] * n if "gb" in index else None)                # on the card, the experts that are left out keep their place
        reading = [r + again for r in fewer.varied(read, options["keep_experts"], steps)]
        total = sum(max(w, r) for w, r in zip(work, [max(0., reading[0] - self._there(index) / disk), *reading[1:]]))
        chosen = precision.text(budget)
        if "4" not in index["levels"] and "bits" not in index:
            log.info("magi2_experts_2bit_to_4bit.safetensors is not there: no expert gets more than 2 bits. We judged clips only with all three files.")
        log.info("%d tokens, SSD %.1f GB/s, %.1f GB of experts in RAM (and %.1f GB on their way) and %.1f GB on the card. Bits per weight in the steps: %s.",
                 size, S.shown(index, disk, ssd_gb_s), stay, ring, card, chosen)
        if clips > 1:
            line = f"{clips} clips, {'all' if together == clips else together} at once{'' if together == clips else ', the others after them'}"
            log.info(line + ". Clips at once share one reading of the experts in every step.")
            say(line)
            if together == 1 and card_gb is not None:
                notes.append("The clips are computed one after the other, because card_gb is set by hand. With card_gb -1, as many run at once as fit.")
                log.info("%s", notes[-1])
        if len(away) > len(from_ssd):
            log.info("The card is too small for the whole trunk: %d of its %d layers, %.1f GB, wait in RAM and come to the card in every step.", len(away) - len(from_ssd), LAYERS, away_gb)
        if from_ssd:
            log.info("%d of the trunk's %d layers fit neither on the card nor in RAM: they are read from the SSD in every step, about %.1f s of it.", len(from_ssd), LAYERS, again)
        if total > 1.5 * sum(work) and disk < 3.4:                                # a good SSD that is merely slower than the card is no reason to warn
            time_ = lambda s: f"{s / 60:.0f} minutes" if s > 90 else f"{s:.0f} seconds"
            slow_ssd = (f"The SSD with the experts reads only {S.shown(index, disk, ssd_gb_s):.2g} GB/s, so the {steps} steps take about {time_(total)} instead of {time_(sum(work))}: "
                        "move the experts' files to a faster NVMe SSD, or give the node more RAM." + S.half_slot(disk))
            log.warning(slow_ssd)
            say(slow_ssd)
        self.setup = SimpleNamespace(began=began, wish=wish, file=file, index=index, key=key, device=device, ram_gb=ram_gb, stay=stay, ring=ring, card_gb=card,
                                     auto=card_gb is None and trunk_layers is None, ram_asked=asked, away=away, away_gb=away_gb, from_ssd=from_ssd, plan=p, piece=p.piece if p else 0, waiting=p.waiting if p else 0, clip=clip, pc=pc, pictures=finished, tokens=size + 1000, ref_tokens=more, ref_pictures=0 if refs is None else len(refs.images), together=together,
                                     budget=budget, least=least, chosen=chosen, disk=disk, disk_day=day, levels=levels, fps=fps, options=options, notes=notes, loras=list(loras), tight=tight, reading=reading, slow=slow, clips=clips,
                                     keep_experts=options["keep_experts"], active=active, given=bool(R.count(refs)), top_k=top_k,
                                     asked=dict(keep_experts=options["keep_experts"], top_k=top_k, attention=options["attention"].method if _cheaper(options) else None, quality=quality, asked_bits="file" if "bits" in index else bits if bits in (None, "rise") else "own", auto_ram=asked is None, auto_card=card_gb is None, auto_layers=trunk_layers is None, auto_disk=ssd_gb_s is None))
        _holder = weakref.ref(self)
        if self.rests and self.rests[0] != _place(self.setup):                    # this clip needs another part of the trunk on the card
            self.rests = None
            _back_to_all()
        if not ahead:
            early, why = False, "the text was there already"
        elif early and away and self.trunk is None and getattr(file, "entropack", False) and options["read_ahead"] == "auto":
            early, why = False, "decoding the EntroPack trunk needs the card after text encoding"
        self.setup.read_ahead = early, why
        if ahead:
            log.info("Reading the experts while the text is encoded: %s (%s). Setting: read_ahead.", "yes" if early else "no", why)
        if early:
            self.warming = True
            self._start()
        return self.setup

    def _ask(self, file, index, device, size, clips, disk, slow, held, pictures, loras, options, levels, bits, quality, min_bits):
        """This clip and this PC, as engine/plan.py wants them."""
        fixed, free = list(bits) if bits not in (None, "rise") else None, S.free_ram_gb() + held
        usual = [index["bits"]] * (len(levels) - 1) if "bits" in index else fixed or S.choose_bits(size, disk, 0., quality, slow, levels)
        least = 1 if "bits" in index else max(S.least_bits(min_bits, levels, loras, bool(fixed)))
        clip = whole_plan.clip_of(size, usual, clips, index.get("gb"), pictures, lora.size_gb(loras), lora.size_gb(loras, True), asked=bits, quality=quality, levels=levels, min_bits=least, keep_experts=fewer.part(options.get("keep_experts")))
        card = self.card_room(device) or [x / 1e9 for x in torch.cuda.mem_get_info(device)]
        return clip, whole_plan.pc_of(*card, free, disk, S.layer_sizes(file), index, estimate.link_now(), slow=slow, lock_gb=S.lockable_gb(), pin_gb=S.lockable_gb(.5), keep_free_gb=options["keep_free_gb"])

    def _other_way(self, file, clip, pc, by_hand):
        """The plan of engine/plan.py. Settings made by hand are kept. fits=False: by calculation nothing fits, and this lacks the least."""
        wish = {k: v for k, v in by_hand.items() if v is not None}
        if not can_read_each_step(file, *filter(None, [wish.get("disk")])):
            wish["disk"] = False
        p, last = whole_plan.choose(clip, pc, wish, self.planned), self.planned
        if last and self.loader and (last.away, last.disk, last.piece, last.waiting, getattr(last, 'stream_int10', False)) == (p.away, p.disk, p.piece, p.waiting, getattr(p, 'stream_int10', False)) and last.ram_gb + S.RAM_RESERVE <= pc.ram_free_gb and abs(last.ram_gb - p.ram_gb) < 3:
            p.stay_gb, p.ring_gb, p.ram_gb = last.stay_gb, last.ring_gb, last.ram_gb            # a small change of the free RAM is not worth reading everything again
        return p

    def _in_pieces(self, c):
        """The plan with at least 10% less of the card for the clip itself, for a clip that has started. None if there is none."""
        if c.options["piece"] is not None or _cheaper(c.options):
            return None
        now = c.plan or whole_plan.Plan(away=[i for i in c.away if i not in c.from_ssd], disk=c.from_ssd, together=c.together, keep_free_gb=c.options["keep_free_gb"], share_gb=c.card_gb, stay_gb=c.stay, ring_gb=c.ring, ram_gb=c.ram_gb)
        c.pc.ram_free_gb = S.free_ram_gb() - whole_plan.waiting_gb(now)                          # smaller() counts the waiting tokens' RAM as taken, but the last try gave it back
        return whole_plan.smaller(now, c.clip, c.pc)

    def _fewer_layers(self, c):
        """The same plan with 2.5 GB less of the trunk on the card, for a clip that has started. None if no layer is left there or the RAM has no room."""
        sizes, less = S.layer_sizes(c.file), 0.
        stay = [i for i in range(len(sizes)) if i not in c.away]
        n = len(stay)
        while n and less < 2.5:
            n, less = n - 1, less + min(sizes[i] for i in stay) / 1e9
        if not c.plan or not c.auto or n == len(stay):
            return None
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        pc = SimpleNamespace(**{**vars(c.pc), "card_free_gb": 1e3, "card_total_gb": 1e3, "ram_free_gb": S.free_ram_gb() + held})            # how full the card is was seen: only the RAM is a question
        wish = dict(trunk_layers=n, card_gb=0., piece=c.piece, together=c.together, **({"waiting": c.waiting} if c.piece else {}), **({"stream_int10": c.plan.stream_int10} if c.plan and c.plan.stream_int10 else {}), **({} if c.ram_asked is None else {"ram_gb": c.ram_asked}), **({"disk": False} if c.options["disk"] is False or not can_read_each_step(c.file, *filter(None, [c.options["disk"]])) else {"disk": "more"} if c.options["disk"] else {}))
        p = whole_plan.choose(c.clip, pc, wish)
        return p if p.fits else None

    def _take(self, c, p, say):
        """Another division of the trunk: everything that waits in RAM is loaded again."""
        self.close()
        sizes = S.layer_sizes(c.file)
        c.plan, c.from_ssd, c.away, c.card_gb, c.stay, c.ring = p, p.disk, sorted(p.away + p.disk), 0., p.stay_gb, p.ring_gb
        c.away_gb = (sum(sizes[i] for i in p.away) + p.places * max((sizes[i] for i in p.disk), default=0)) / 1e9 + lora.size_gb(c.loras, True)
        c.ram_gb = c.away_gb + c.stay + c.ring
        c.key = (*c.key[:2], c.ram_gb, *c.key[3:-2], tuple(c.from_ssd), tuple(c.away))
        text = f"The card's memory ran out in step {self.step + 1}. The clip goes on from there with {len(sizes) - len(c.away)} of the trunk's {len(sizes)} layers on the card"
        c.notes.append(text + ". It stays the same clip.")
        say(text)
        log.info(p.why)

    def _go_on(self, c, plan, say):
        """The clip goes on in the pieces of this plan."""
        c.plan, c.piece, c.waiting = plan, plan.piece, plan.waiting
        text = f"The card's memory ran out in step {self.step + 1}. The clip goes on from there " + (f"in pieces of {c.piece:,} tokens" if c.piece < c.clip.tokens else "with its data in RAM between the parts of the work" if c.waiting else "with less on the card")
        c.notes.append(text + ". It stays the same clip.")
        say(text)
        log.info(plan.why)

    def _start(self):
        """Reserves the RAM in a thread, and reads the first step as long as self.warming is true."""
        self.failed = None
        self.thread = threading.Thread(target=_ahead, args=(weakref.ref(self), self.setup), daemon=True, name="MAGI-2 ahead")
        self.thread.start()

    def _open(self, say=lambda text: None, c=None, ahead=False):
        """The loader with its RAM share, the same one as long as the settings did not change. If the system refuses that much RAM, the clip goes on with less for the experts.
        ahead: beside the text encoder. What is refused there is asked for again after the text, when ComfyUI can give back its part."""
        c = c or self.setup
        if self.loader is None:
            say(_reserving(c))
            if c.away and self.trunk is None:
                if c.from_ssd and written_first(c.file):
                    say(f"Writing the trunk to the SSD, only this once: {sum(S.layer_sizes(c.file)) / 1e9:.0f} GB in ComfyUI's user folder")
                self.trunk = Trunk(c.file, c.away, c.device, **({"disk": c.from_ssd, **({"places": 1} if c.plan and c.plan.places == 1 else {})} if c.from_ssd else {}))
            try:
                from .entropack import Loader as EntroLoader
                reader = latentflow.Loader if c.index.get("latentflow") else EntroLoader if c.index.get("entropack") else OneSizeLoader if "slot" in c.index else Loader
                loaded = reader(c.index, c.stay, c.device, ring_gb=c.ring, **({} if ahead else {"shrink_cache": True}))
                if not ahead and loaded.ram_gb < c.stay:
                    delta = c.stay - loaded.ram_gb
                    text = _less(c.ram_gb, c.ram_gb - delta)
                    self.less = (c.ram_gb, tuple(c.away)), delta
                    if hasattr(c, "notes"):
                        c.notes.append(Changed(text))
                        log.warning("%s", text)
                    else:                                                          # Run Together
                        S.changed(text)
                    c.stay, c.ram_gb = loaded.ram_gb, c.ram_gb - delta
                    c.key = (*c.key[:2], c.ram_gb, *c.key[3:])
                    if getattr(c, "plan", None) is not None:
                        c.plan.stay_gb, c.plan.ram_gb = c.stay, c.plan.ram_gb - delta
                    S.refused((loaded.host_bytes + (self.trunk.size if self.trunk else 0)) / 1e9)            # the next clips ask for no more
                self.loader, self.key = loaded, c.key
            except BaseException:
                if self.trunk is not None:
                    self.trunk.close()
                    self.trunk = None
                raise
        return self.loader

    def _refused(self, ram_gb, away):
        """GB of this that the system refused for the last clip. The loader that it got instead is still there."""
        return self.less[1] if self.less and self.less[0] == (ram_gb, tuple(away)) else 0.

    # ---- the clip

    @names_the_test
    @S.L.fewer_threads()
    @_working
    def run(self, text, experts, trunk, width, height, seconds, seed, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None,
            fps=FPS, levels=None, frames=None, sound=None, noise=None, refs=None, drive=None, device=None, say=lambda text: None, check=lambda: None, progress=lambda done, total, clean: None, options=None,
            loras=(), min_bits=None, small=None, cancel=None, solver="euler", new=None):
        """Video and sound latents on the CPU. ram_gb, card_gb, ssd_gb_s and bits: None chooses them. levels: from
        steps.schedule(), None is the model's own. frames: given latent frames, {number: normalised Wan 2.2 latent [48, 1, h, w]}, -1 is the
        last one. sound: the given sound from the clip's start on, normalised [n, 64], NaN where the model shall make it; what is longer than the clip is not used.
        noise: video [48, T, h, w] and sound [A, 64] to start from, None makes them from the seed. refs: latents of
        references.py. `check` may raise to stop the run.
        With lists of texts, seeds and noise (or None), one of each per clip, it returns a list of such pairs. They share frames, sound and refs.
        drive: another sampler leads. text is then a list of what that sampler asks for, levels has one entry per pass of the model, and drive(call) returns
        the result, with call(number of the text, video, sound, video's noise level, sound's noise level) -> their velocities.
        It keeps given frames and sound itself.
        small: small.Small, the first steps at a smaller size. A drive then calls call.change(work) once between both sizes, and gets what work() returns.
        solver: how the clip goes from step to step without a drive, see steps.SOLVERS.
        new: [T, h, w] cells whose noise is pure although levels begin below 1, because the other cells begin from a given clip. For all clips."""
        several, offer = isinstance(text, list) and drive is None, early.active()
        texts, seeds, noise = (text, seed, noise or [None] * len(text)) if several else (text if drive else [text], [seed], [noise])
        if not texts or (several and not len(texts) == len(seeds) == len(noise)) or any(t.ndim != 2 or t.shape[1] != 5120 or not len(t) for t in texts):
            raise S.SetupError("The prompt was not encoded for MAGI-2. Connect 'MAGI-2 Home Text Encode'.")
        given, sound = given_parts(frames, sound, width, height, seconds, fps)
        levels = levels or schedule()
        if drive and lora.apart(loras)[1]:
            S.changed(second_sound.INSTEAD)
            loras = second_sound.with_picture(loras)
        if drive and options and options.get("shortcuts"):
            options = {**options, "shortcuts": dataclasses.replace(options["shortcuts"], texts=len(texts))}
        clips, self.reports, self.numbers = len(texts) if several else 1, [], None          # numbers: of the clips that come out, if the user stopped some
        if not _current(self.setup, device) or self.setup.wish != (str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device),
                                                     {**OPTIONS, **(options or {})}, clips, _named(loras), min_bits):
            self.prepare(experts, trunk, width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, refs, device, say, ahead=False, check=check, options=options, clips=clips,
                         loras=loras, min_bits=min_bits)
        c = self.setup                                               # its thread may go on: _clips() waits for it as late as possible
        c.small, c.solver, c.given = small, solver, bool(R.count(refs) or given)
        if line := fewer.goes_on(c.keep_experts, fewer.follows(refs, given, lengths(seconds, fps)[0])):
            c.notes.append(line)
            log.info(line)
        self._say_the_time(c, small, width, height, seconds)
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device), C.use(cancel, len(texts), drive):    # the loader's threads must write into these tensors
            own = {id(t): t.detach().float().clone() for t in texts}                     # clips with the same text share it
            texts, made = [own[id(t)] for t in texts], []
            put = lambda x: x.detach().to(device, torch.float32, copy=True)
            given = dict(refs=R.ready(refs, STATS, device) if R.count(refs) else None, frames={i: put(x) for i, x in given.items()},
                         sound=None if sound is None else put(sound), **({} if new is None else {"new": new.to(device)}))
            if small:
                for s in small.chain():
                    s.frames, s.new = {i: put(x) for i, x in s.frames.items()}, None if s.new is None else s.new.to(device)
            tries, broke, self.saved, finished = 0, 0, None, False                        # saved: what a clip needs to go on after its last finished step
            went_on = broken = None                                                       # went_on: the step after which a kept clip goes on, and how many were finished then
            self.keeper = None if drive else resume.open_for(c.options["resume"], experts=experts, trunk=trunk, loras=c.loras, small=small, size=(width, height, seconds, fps), levels=c.levels, bits=bits, quality=quality,
                                                             min_bits=min_bits, attention=c.options["attention"], texts=texts, seeds=seeds, noise=noise, frames=frames, sound=sound, refs=refs, **({"soft": refs.soft} if getattr(refs, "soft", 0.) else {}), **({"until": refs.until} if getattr(refs, "until", 1.) < 1 else {}), **({"pictures_after": refs.pictures_after} if getattr(refs, "pictures_after", 0.) else {}),
                                                             **({"nearby": repr(c.options["nearby"])} if c.options.get("nearby") else {}), **({"solver": solver} if solver != "euler" else {}),
                                                             **({"against": [(x.text, x.prompt, x.strength, *([] if x.after is None else [x.after])) for x in c.options["against"]]} if c.options.get("against") else {}),
                                                             **({"keep_experts": c.keep_experts if c.active is None else (c.keep_experts, 2)} if c.keep_experts != "all" else {}),      # 2: the list of 2.9.7
                                                             **({"top_k": c.top_k} if c.top_k != 8 else {}), **({"new": new} if new is not None else {}), **({"shortcuts": repr(c.options["shortcuts"])} if c.options["shortcuts"] else {}))
            if self.keeper:
                self.saved, some = self.keeper.find(c, lambda a, b, breaks=(): _plan_for(c, Sh.known(None if c.piece else c.options["shortcuts"], breaks), a, b))
                made += some
                went_on = (self.saved.step, len(made)) if self.saved else None
                if self.saved or made:
                    c.chosen = precision.text(c.budget)
                    c.notes.append("Going on" + (f" with clip {len(made) + 1} of {clips}" if made else "") + (f" after step {self.saved.step} of {len(c.budget)}" if self.saved else "") + ".")
                    say(c.notes[-1])
                    log.info(c.notes[-1])
            while True:
                self.step, c.tries, again = self.saved.step if self.saved else 0, 0 if self.saved else tries, False
                complete = False
                try:
                    with S.CardLimit(device, c.options["keep_free_gb"]) if not c.tight else contextlib.nullcontext():       # by calculation it does not fit: PyTorch may take all there is
                        wanted = list(zip(texts, seeds, noise)) if drive is None else [(t, seeds[0], noise[0]) for t in texts]
                        result = self._clips(c, made, wanted, given, (width, height, seconds, fps), say, check, progress, drive)
                    if S.free_ram_gb() < 2 * c.pictures:
                        log.info("The finished pictures need up to %.1f GB of RAM, so the model's share of it is given back. The next clip loads it again.", 2 * c.pictures)
                        self.close(card=False)
                    if drive is None and any(x is None for x in result):         # clips that the user stopped
                        numbers = [i for i, x in enumerate(result) if x is not None]
                        result = [result[i] for i in numbers] or C.stop()
                        self.numbers = numbers
                        c.notes.append(C.stayed(numbers))
                        say(c.notes[-1])
                    complete = True
                    finished = not (offer and offer.taken)                              # ended early: its steps stay on the disk
                    return result if several or drive else result[0]
                except torch.cuda.OutOfMemoryError as e:
                    log.info("The card ran full in %s.", ", ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)[-3:]))
                    traceback.clear_frames(e.__traceback__)                              # they hold the model
                    kept, self.step = self.saved, self.saved.step if self.saved else 0
                    if kept and self.step != broke:                                      # it got further than the last time
                        tries, broke = 0, self.step
                    if c.tight and c.auto:
                        raise S.SetupError(FULL.format(self.step + 1, c.tight) + _way_out(c.options)) from None
                    share = kept and c.card_gb > 0                                           # experts on the card can still give way
                    pieces = self._in_pieces(c) if not share and (c.plan and c.card_gb <= 0 or not c.auto or tries >= c.options["retries"]) else None
                    lighter = self._fewer_layers(c) if not share and not pieces else None                  # last: more of the trunk leaves the card
                    if not pieces and not lighter and not share and (not c.auto or tries >= c.options["retries"]):
                        raise S.SetupError(f"The card ran out of memory in step {self.step + 1}. " + ("Another program probably took some of it during the clip: close it, or raise keep_free_gb, and start the clip again. " if self.step > 1 else "")
                                           + (("Or choose" if self.step > 1 else "Choose") + " a smaller or shorter clip." if c.auto else "Set trunk_layers and card_gb to -1, or lower them.") + _way_out(c.options)) from None
                    tries, again = tries + 1, True
                except BaseException as e:
                    traceback.clear_frames(e.__traceback__)
                    if (self.step, len(made)) == went_on and resume.at_fault(e):                      # else every further try would end like this one
                        broken = True
                        log.warning("The clip could not go on after step %d. Its kept steps are removed: run it again, and this clip starts from the beginning.", self.step)
                    if c.tight and isinstance(e, RuntimeError) and S.card_was_full(e):
                        raise S.SetupError(FULL.format(self.step + 1, c.tight) + _way_out(c.options)) from None
                    raise
                finally:
                    self.setup, self.warming = None, False                               # the next clip looks at the PC again
                    if self.loader is not None:                                          # None: still being reserved after Stop. The next prepare() or close() waits for it
                        self._join()
                        self.loader.stop(keep=complete and give_back.can_keep_card())
                    if not again:
                        self.saved = None
                        if self.keeper:
                            self.keeper.close(finished) if not broken else self.keeper.anew(c, made)
                            self.keeper = None
                    gc.collect()
                    torch.cuda.empty_cache()
                if lighter:
                    self._take(c, lighter, say)
                    self.setup = c
                    continue
                if pieces:
                    self._go_on(c, pieces, say)
                elif kept:
                    c.notes.append(f"The card's memory ran out in step {kept.step + 1}, so that step was computed again with less on the card. The clip is the same.")
                    say(f"The card's memory ran out in step {kept.step + 1}. The finished steps are kept, and this one is computed again with less on the card")
                else:
                    say("The card is fuller than expected: trying again with a smaller share for the experts")
                while True:
                    if c.plan or not c.auto or kept and c.card_gb > 0:                                                           # its layers stay where they are; only the experts' share gets smaller
                        card, away = c.card_gb, c.away
                        break
                    try:
                        card, away = S.choose_card(None, c.tokens, c.file, c.index, device, 2.5 * tries + lora.size_gb(c.loras) + tables_gb(c.options, c.tokens, c.together, c.ref_tokens), clips=c.together, spare=c.options["keep_free_gb"])
                        break
                    except S.CardFull as e:
                        pieces = self._in_pieces(c) if c.together == 1 or kept else None
                        if pieces:
                            self._go_on(c, pieces, say)
                            card, away = c.card_gb, c.away
                            break
                        if c.together == 1 or kept:                                      # the last try: the least that can be on the card, without a limit
                            (card, away), c.tight = e.plan, _fit(e, width, height, seconds, fps, refs)
                            S.not_tested(e.line)
                            break
                        c.together -= 1
                if away != c.away:                                                       # more of the trunk goes to RAM, so the shares change
                    self.close()
                    c.away, c.away_gb, c.key = away, sum(S.layer_sizes(c.file)[i] for i in away) / 1e9 + lora.size_gb(c.loras, True), (*c.key[:-1], tuple(away))
                    S.check_ram(c.ram_gb, c.index, c.away_gb, check=check)
                    c.stay, c.ring = S.split_ram(c.ram_gb, c.disk, c.index, c.away_gb, c.together)
                c.card_gb = card if pieces else min(card, max(0., c.card_gb - 2.5))                          # another program took some: try again with a smaller share
                self.setup = c

    def _clips(self, c, made, wanted, given, shape, say, check, progress, drive=None):
        """Appends the video and the sound of every clip that is not in `made` yet, and returns them all. With `drive`: what that returns.
        given: references, frames and sound, for all clips."""
        start, (*size, fps) = time.time(), shape
        if self.failed:
            self._opened()
        alone = not TRUNK_BESIDE_RAM or c.away or c.index.get("entropack")                      # the trunk needs the RAM, or the thread needs the card: one after the other
        if self.loader is None and self.thread is None and not alone:
            say(_reserving(c))
            self._start()
        try:
            check()
            here = self.taken(c)
            stages = lora.stages(lora.apart(c.loras)[0], c.file, c.device, log.info)         # the thread reads experts meanwhile
            second = second_sound.load(c.loras, c.file, c.device, log.info)
            self.warming = False                                        # now the SSD belongs to the trunk
            if alone:
                self._opened(check)
                self._open(say, c)
            always = stages[0][1] if len(stages) == 1 else None
            if here:
                model = here.again(c.file, check, always, c.top_k)
            else:
                say("Loading the trunk")
                model = Model(c.file, c.device, check, self.trunk, always, **fewer.given(c), **places.given(c.index, c.file), **({"top_k": c.top_k} if c.top_k != 8 else {}))
        except torch.cuda.OutOfMemoryError:
            self._opened(check)                                         # the next try counts the free RAM
            raise
        self._opened(check)
        self._open(say, c)
        model.stages, model.second = stages, second
        for line in when.lines(c.loras, c.levels[0]):
            if line not in c.notes:
                c.notes.append(line)
                (log.warning if isinstance(line, Changed) else log.info)("%s", line)
        model.parts, model.short, whole = _pieces_of(c) if c.piece else None, None, False
        if c.options["shortcuts"] and c.piece:
            line = Changed("Shortcuts: every step is computed, because this clip is computed in pieces.")
            if line not in c.notes:
                c.notes.append(line)
                say(line)
        elif c.options["shortcuts"]:
            model.short = Sh.Shortcuts(c.options["shortcuts"], EXPERT_LAYERS, c.device, lambda line: (c.notes.append(Changed(line)), say(line), log.warning("%s", line)))
        try:
            result = self._all(c, model, made, wanted, given, size, fps, start, say, check, progress, drive)
            whole = True
            return result
        except BaseException as e:
            whole = cancelled(e) and model.shuttle is None              # Stop: all its layers are there. Those that come from the RAM may be half-way
            raise
        finally:
            if model.short is not None:
                Sh.clear(getattr(model.short, "clips", ()))
                model.short = None
            if model.parts:
                model.parts.close()
            if whole:
                self.stays(c, model)

    def _all(self, c, model, made, wanted, given, size, fps, start, say, check, progress, drive):
        count = len(wanted)
        more = against.texts(c.options, [text for text, _, _ in wanted])
        if count > 1 or more:
            model.project(*(text for text, _, _ in wanted), *more)
        def clips(some, first=0):
            name = lambda i: "" if count == 1 else f"Text {i + 1}: " if drive else f"Clip {first + i + 1}: "
            out, small = [], c.small
            for i, (text, seed, noise) in enumerate(some):
                one, how = Clip(model, text, *size, seed, fps, noise, **given), (len(some), name(i), drive is not None)
                if small:
                    tiny = [Clip(model, text, s.width, s.height, size[2], seed, fps, s.states and s.states[first + i], **{**given, "frames": s.frames, **({} if s.new is None else {"new": s.new})}) for s in small.chain()]
                    out.append(small.dress(one, tiny, c.options["attention"], c.levels[0], give, *how))
                else:
                    out.append(give(one, c.options["attention"], c.levels[0], *how))
            for one, levels in [x for y in out for x in zip(sizes_of(y), [*(s.levels for s in (small.chain() if small else ())), c.levels[0]])]:
                one.stages, one.levels = when.timed(model.stages, levels), levels
                second_sound.give(one, model.second, levels)
                line = against.give(model, one, c.options, one.words, bool(c.piece)) if c.options.get("against") else None
                if line and line not in c.notes:
                    c.notes.append(line)
                    log.info(line)
                if getattr(one, "sparse", None):
                    one.sparse.notes = c.notes
            for one in [x for y in out for x in sizes_of(y)]:
                nearby.give(one, c.options.get("nearby"), fps)
            for note in [getattr(one, "attention_note", None) for one in sizes_of(out[0])] + [nearby.line(out[0], c.options.get("nearby"), fps)] if out else ():
                if note and note not in c.notes:
                    c.notes.append(note)
                    log.info(note)
            return out

        if drive is not None:
            some = clips(wanted)
            try:
                return self._group(c, model, some, size, fps, [seed for _, seed, _ in wanted[:1]], 0, 1, start, say, check, progress, drive)
            finally:
                Sh.clear([one for y in some for one in sizes_of(y)])
        while len(made) < count:
            left = count - len(made)
            at = slice(len(made), len(made) + ((getattr(self.saved, "size", 0) or len(self.saved.states)) if self.saved else -(-left // -(-left // c.together))))      # groups of nearly the same size
            some = clips(wanted[at], len(made))
            try:
                made += self._group(c, model, some, size, fps, [seed for _, seed, _ in wanted[at]], len(made), count, start, say, check, progress, made=made)
            finally:
                Sh.clear([one for y in some for one in sizes_of(y)])
            if (offer := early.active()) and offer.taken:                               # ended early: the clips after these are not begun
                return made + [None] * (count - len(made))
            if len(made) < count:
                self.loader.stop(keep=True)
                if self.keeper and all(made):
                    self.keeper.keep(c, None, made)
            start = time.time()
        return made

    def _group(self, c, model, clips, size, fps, seeds, before, count, start, say, check, progress, drive=None, made=()):
        """Clips that share one reading of the experts. before: how many are finished, of `count`. made: these."""
        loader, steps, old, self.saved, small = self.loader, len(c.budget), self.saved, None, c.small
        self.step = origin = old.step if old else 0                                 # origin: the step that the plan begins with
        chain = small.chain() if small else []
        ends = [*(s.steps for s in chain), steps]                                   # each size has a plan of its own
        end = next(k for k in ends if self.step < k or k == steps)
        for j, layers in getattr(old, "attention", {}).items() if old else ():
            j = (getattr(old, "active_pos", None) or range(len(clips)))[j]          # clips that the user stopped are still in the row here, see C.Group
            if (now := getattr(sizes_of(clips[j])[ends.index(end) - len(ends)], "sparse", None)):
                sparse.carry_on(now, layers, "cpu")
        short = model.short
        if short and short.choice.way == "balanced" and not short.enough(Sh.ram_gb(short.choice, clips[0].T, len(clips) if drive is None else 1)):       # with cfg, the choice counts its two prompts itself
            short = model.short = None
        if short and drive is None:
            short.choice = Sh.known(short.choice, {i for y in clips for one in sizes_of(y) for i in Sh.breaks(one)})
        known = short.choice if short and drive is None else None                   # with another sampler, the steps that need no experts show on the way
        plan, used = old.plan.again(old.plan_step) if old else _plan_for(c, known, 0, end), 0                # used: passes over the experts since step `origin`
        if old and len(Sh.reads(known, steps, self.step, end)) != len(plan.budget):  # going on without the shortcuts that this plan counted with
            rest = _plan_for(c, known, self.step, end)
            plan.budget, plan.lows = rest.budget, rest.lows
        torch.cuda.reset_peak_memory_stats()
        loader.start(plan, len(plan.budget), c.card_gb, **_slots(c))
        if not old and not before:
            log.info("The first step begins %.1f s after our sampler was asked, the text included.", time.time() - c.began)
        done, t0, clock, earlier = LAYERS * self.step, time.time(), [(0., 0.)], ([], [], 0.)        # earlier: what a plan before this one used
        if old and old.t0 is None:                                                 # from an earlier run, see resume.py: its time counts too
            old.t0, old.start = t0 - old.clock[-1][0], start - old.clock[-1][0]
            progress(LAYERS * steps * before + done * len(clips), LAYERS * steps * count, None)
        if old:                                                                    # the time that was lost counts for the step that is repeated
            start, t0, clock, earlier, self.saved = old.start, old.t0, list(old.clock), old.earlier, old
        total, some = LAYERS * steps * count, len(clips)                            # a layer counts once for every clip
        group = C.Group(C.active_cancel(), before, clips, seeds, count, old, c.notes, say) if drive is None else None
        spare = S.Spare(c.device, c.options["keep_free_gb"], 2 * c.piece or clips[0].T)           # looks after every clip's part, so one clip's growth is enough
        model.look = spare if some > 1 or c.piece else lambda layer: None           # one clip at once: tick() looks
        names = "" if count == 1 else f"Clip {before + 1}: " if some == 1 else f"Clips {before + 1} to {before + some}: "

        def which():
            return names if group is None or not group.pos else C.clips(group.indices()) + ": "

        live = Live(c, loader, lambda: earlier[2] + loader.waited(), steps, which, drive is not None)
        pace = Pace(loader, S.shown(c.index, c.disk, not c.asked["auto_disk"]), not c.asked["auto_disk"])

        def tick():
            nonlocal done
            done += 1
            check()
            spare((done - 1) % LAYERS)
            live.layer(self.step, (done - 1) % LAYERS + 1, LAYERS)
            progress(LAYERS * steps * before + done * some, total, None)

        def after(i, clean):
            nonlocal used
            read = not short or short.whole
            used += read
            if not read:                                                            # the step used no pass of the loader: its lines in the report are empty
                plan.means.insert(i - origin, 0.)
                loader.per_step.insert(i - origin, 0)
            self.step, passed = i + 1, time.time() - t0
            progress(LAYERS * steps * before + done * some, total, clean if count > 1 or clean is None else clean[0])
            waited = earlier[2] + loader.waited()
            clock.append((passed, waited))
            live.step(i)
            if i == 0 and before == 0:
                line = S.doubt_speed(c.index, c.disk, passed, waited, loader.per_step[0], sum(loader.per_step))
                if line:
                    c.notes.append(line)
                    log.info(line)
            note = f", {waited / (i + 1):.1f} s of it the card waited for the SSD" if waited > .1 * passed else ""
            say(f"{which()}{'Pass' if drive else 'Step'} {i + 1} of {max(steps, i + 1)}, {passed / (i + 1):.1f} s per {'pass' if drive else 'step'}{note}. {pace.step()}, {f'{(earlier[0] + plan.means)[i]:.3g} bits' if read else 'a shortcut'}, {c.card_gb:g} GB on the card")

        def keep(i, states):
            if short and i != origin and i not in Sh.reads(short.choice, steps, origin):          # this step needs what is not saved: the one before stays the place to go on from
                return
            self.saved = SimpleNamespace(step=i, states=[[x.to("cpu", copy=True) for x in state] for state in states], plan=plan, start=start, t0=t0, clock=list(clock),
                                         earlier=((earlier[0] + plan.means)[:i], (earlier[1] + list(loader.per_step))[:i], clock[-1][1]))
            self.saved.plan_step, self.saved.origin, self.saved.breaks = used, origin, short.choice.breaks if short else ()
            at = next((j for j, k in enumerate(ends) if i < k), len(ends) - 1) - len(ends)      # the size of this step, counted from the last: finished ones leave the clip
            now = {j: getattr(sizes_of(y)[at], "sparse", None) for j, y in enumerate(clips)}
            if any(s and s.kept for s in now.values()):
                torch.cuda.synchronize()                                                  # copies to RAM may still be on their way
            self.saved.attention = {j: found for j, s in now.items() if s and (found := sparse.carried(s))}
            if group and group.pos is not None:
                self.saved.active_pos, self.saved.size = list(group.pos), group.size
            elif self.keeper and all(made):                                         # after a stopped clip, the file stays at the step before: the next run makes all of them
                self.keeper.keep(c, self.saved, made, next(k for k in ends if i < k or k == steps))

        def cut(clip):
            """A clip in pieces: as many of its tokens stay on the card as of the full size."""
            if model.parts:
                was = model.parts
                model.parts = _pieces_of(c, clip.T)
                model.parts.copied, model.parts.copy_seconds, model.parts.repeated = was.copied, was.copy_seconds, was.repeated
                was.close()

        def change(work, at, small, clip):
            """Between two sizes, before step `at` of `clip`: makes room on the card, does the work, and goes on with what the experts' plan has learned."""
            nonlocal plan, earlier, t0, origin, used
            Sh.clear([one for y in clips for one in sizes_of(y)])
            began, last = time.time(), plan
            torch.cuda.synchronize()
            say(f"Enlarging the clip from {small.width} x {small.height} to {small.full[1] * 16} x {small.full[0] * 16}")
            earlier = (earlier[0] + last.means)[:at], (earlier[1] + list(loader.per_step))[:at], earlier[2] + loader.waited()
            loader.stop(keep=True)
            until = ends[chain.index(small) + 1]
            plan = _plan_for(c, known, small.steps, until).after(last)
            plan.heard = None if last.heard is None else {}
            cut(clip)                                                                # the streams of the last step are not needed any more
            torch.cuda.empty_cache()
            lack = small.gb + c.options["keep_free_gb"] - torch.cuda.mem_get_info(c.device)[0] / 1e9
            experts, trunk = 0 if loader.kept is None else len(loader.kept) / 1e9, sum(S.layer_sizes(c.file)) / 1e9 - c.away_gb
            ways = sorted([(0, True, True), (experts, False, True), (trunk, True, False), (experts + trunk, False, False)])
            _, stay, small.stayed = next((w for w in ways if w[0] > lack), ways[-1])       # as little as possible leaves the card
            if not stay:
                loader.let_go()
            if not small.stayed:
                model.leave()
            torch.cuda.empty_cache()
            log.info("The model %s during the change of size%s.", "stays on the card" if small.stayed else "leaves the card", f", {experts:.1f} GB of experts too" if stay and experts and small.stayed else f", {experts:.1f} GB of experts stay" if stay and experts else "")
            try:
                result = work()
            finally:
                small.rest()
            check()
            if not small.stayed:
                model.back(c.file, check, self.trunk)
            torch.cuda.synchronize()
            origin, used, small.seconds = at, 0, time.time() - began
            t0 += small.seconds                                                      # the steps' times are those of the steps
            loader.start(plan, len(plan.budget), c.card_gb, **_slots(c))
            live.begin()
            say(f"{which()}Step {at + 1} of {steps}")                                # else 'Enlarging the clip' would stand under the node until this step is over
            return result

        def whole(states, at):
            """Clips that the user took during the small steps `at`, at their own size."""
            Sh.clear([one for y in clips for one in sizes_of(y)])
            began = time.time()
            say(f"Enlarging the clip to {size[0]} x {size[1]}")
            states = [[x.cpu() for x in state] for state in states]
            torch.cuda.synchronize()
            loader.stop()
            cut(clips[0])
            model.leave()                                                            # no step follows
            torch.cuda.empty_cache()
            for s in chain[chain.index(at):]:
                try:
                    states = [[s.finish(video), *sounds] for video, *sounds in states]
                finally:
                    s.rest()
            for video, *_ in states:
                for i, frame in clips[0].frames.items():
                    video[:, i:i + 1] = frame.cpu()
            at.seconds, at.stayed = time.time() - began, False
            return states

        wish, row = sound_steps.choose(c.options["sound_again"]), list(clips)
        if wish and drive is not None:
            wish = None
            c.notes.append("Sound: no extra steps, because ComfyUI's own samplers can't make them yet. The clip has the sound of its normal steps. With 'MAGI-2 Home Sampler' they run.")
        if wish:                                                                    # the sound's own steps after the last one
            plan.heard = {}
            if wish["way"] == "last":
                for one in clips:
                    one.look = sound_steps.Look(one, c.levels[0][-2], wish["most_gb"] / len(clips))
        offer, taken = early.active(), None
        if offer:
            offer.kept = self.keeper is not None and not self.keeper.failed
        if chain and self.step < small.steps:
            cut(sizes_of(clips[0])[ends.index(end)])
        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)   # while it waits for a head, the user can stop the run
        if drive is None:
            begun = old and (old.step, old.states)
            for s, following in zip(chain, [*(s.levels for s in chain[1:]), c.levels[0]]):
                if s.steps <= self.step:                                             # done before the card was full
                    for one in clips:
                        sizes_of(one)[1].small = None
                    continue
                ideas = []

                def seen(i, clean):
                    ideas[:] = clean
                    after(i, clean)

                states = sample(model, view, plan, [sizes_of(one)[0] for one in clips], (s.levels[:s.steps + 1], c.levels[1][:s.steps + 1]), tick, seen, begun, keep, group.use(ideas), c.solver)
                if not states:
                    return group.finish(states, loader, self)
                if offer and offer.taken:
                    taken = whole(states, s)
                    break
                ideas, sounds, states = [x.cpu() for x in ideas], [[y.cpu() for y in x[1:]] for x in states], None
                begun = change(lambda: [(s.begin(x, y[0], following[s.steps], group.index(j))[0], *y) for j, (x, y) in enumerate(zip(ideas, sounds))], s.steps, s, sizes_of(clips[0])[1])
                begun = s.steps, [[x.to(c.device) for x in state] for state in begun]
                keep(*begun)
                for one in clips:
                    sizes_of(one)[1].small = None
            result = group.finish(taken or sample(model, view, plan, clips, c.levels, tick, after, begun, keep, group.use(), c.solver), loader, self)
            self.saved = None
            if not clips:
                return result
        else:
            passes, left = 0, end

            def call(which, video, sound, video_level, sound_level):
                nonlocal passes, left, plan, earlier, origin
                if not left:                                 # a sampler that chooses its own number of steps wants more of them
                    old, left = plan, 8
                    for i in list(old.coming):
                        old.learn(i)
                    torch.cuda.synchronize()
                    earlier = earlier[0] + old.means, earlier[1] + loader.per_step[:len(old.means)], earlier[2] + loader.waited()
                    loader.stop()
                    plan, origin = make_plan(c.index, [c.budget[-1]] * left, [c.least[-1]] * left, **fewer.planned(c)).after(old), passes
                    loader.start(plan, left, c.card_gb, **_slots(c))
                    live.begin()
                one = clips[which].small if small and tuple(video.shape[1:]) == small.grid else clips[which]
                v, = model.step([one], [(video, sound)], video_level, sound_level, plan, view, tick)
                if not (torch.isfinite(v[0]).all() & torch.isfinite(v[1]).all()).item():
                    raise FloatingPointError(f"Pass {passes + 1} gave values that are not numbers. Lower the strength of the LoRA. Without a LoRA, undo any overclocking and restart ComfyUI. If it happens again, a weights file is damaged: delete it and download it again.")
                after(passes, None)
                passes, left = passes + 1, left - (not short or short.whole)
                return v

            def larger(work):
                nonlocal left
                result = change(work, passes, small, clips[0])
                left = len(plan.budget)
                return result
            call.change = larger
            result = drive(call)
        if offer and offer.taken:
            offer.kept = offer.kept and (offer.taken > 1 or not chain or chain[0].steps > 1)   # the last small step is only kept once the clip is enlarged
            c.notes.append(offer.line())
            say(c.notes[-1])
        torch.cuda.synchronize()
        if short:
            line = names + short.line(short.steps or steps)
            c.notes.append(line)
            log.info(line)
            short.used = []
        rss, pinned, waited = *S.used_ram_gb(), earlier[2] + loader.waited()
        passes = len(clock) - 1
        means, read = (earlier[0] + plan.means)[:passes], (earlier[1] + list(loader.per_step))[:passes]
        clock[-1] = clock[-1][0], waited
        r = self.report = dict(load_seconds=t0 - start, step_seconds=(time.time() - t0) / passes, waited=waited, bits=means, card_gb=c.card_gb, disk=c.disk, disk_seen=S.shown(c.index, c.disk, not c.asked["auto_disk"]), disk_day=c.disk_day,
                               read_gb=[round(x / 1e9, 1) for x in read], card_used_gb=torch.cuda.max_memory_allocated() / 1e9,
                               card_taken_gb=torch.cuda.max_memory_reserved() / 1e9, card_least_free_gb=spare.least / 1e9, keep_free_gb=c.options["keep_free_gb"], emptied=spare.times,
                               emptied_seconds=spare.seconds, ram_gb=rss, torch_pinned_gb=pinned,
                               pinned_gb=(loader.host_bytes + (self.trunk.size if self.trunk else 0)) / 1e9, layers_in_ram=len(c.away) - len(c.from_ssd), layers_from_ssd=len(c.from_ssd), piece=c.piece, waiting_gb=model.parts.ram_bytes / 1e9 if model.parts else 0., copy_seconds=model.parts.copy_seconds if model.parts else 0., repeated=model.parts.repeated if model.parts else 0, plan=c.plan.why if c.plan else "The whole clip is computed at once" + (", because card and RAM have room for it." if not c.tight else ". By our calculation it does not fit."), layers=LAYERS, clips=len(clips), which=which(), numbers=[i + 1 for i in (range(before, before + some) if group is None else group.indices())],
                               width=size[0], height=size[1], frames=(clips[0].grid[0] - 1) * 4 + 1, fps=fps, seed=seeds, tokens=c.tokens - 1000, ref_tokens=c.ref_tokens, ref_pictures=c.ref_pictures, chosen=c.chosen, stay=c.stay, ring=c.ring,
                               side=S.L.HEADS * c.index["side_bytes"] / 1e9, away_gb=c.away_gb, threads=loader.way[0], part=loader.way[1], handles=loader.way[2], reader=S.L.library().name, torch_threads=(torch.get_num_threads(), torch.get_num_threads() == S.L.processor_limit()), direct=loader.direct, budget=c.budget, read_ahead=c.read_ahead, tries=c.tries, notes=c.notes,
                               kernels=kernels.named(), ram_whole=S.whole_ram_gb(), max_ram=S.max_ram, rows=[(b, n / 1e9, z[0] - a[0], z[1] - a[1]) for b, n, a, z in zip(means, read, clock, clock[1:])], **c.asked,
                               **({"small": [dict(steps=s.steps, width=s.width, height=s.height, tokens=clips[0].T - clips[0].V + s.grid[0] * s.grid[1] * s.grid[2], change_seconds=s.seconds, stayed=s.stayed) for s in chain]} if small else {}))
        r["lora_strengths"] = lora.said(c.loras)
        self.reports.append(r)
        log.info(which() + ("Done: " if count > 1 else "Clip done: ") + "%.0f s to load, %.1f s per step (%.1f s of it the card waited for the SSD). Read per step: %s GB. Card: PyTorch took %.1f GB, at least %.1f GB "
                 "stayed free; its pool was emptied %d times, %.1f s in all. RAM of this process: %.1f GB, of which this pack %.1f GB; %.2f GB more pinned by PyTorch. Kernels for %s.", r["load_seconds"], r["step_seconds"],
                 waited / passes, r["read_gb"], r["card_taken_gb"], r["card_least_free_gb"], spare.times, spare.seconds, rss, r["pinned_gb"], pinned, r["kernels"])
        if wish and not (offer and offer.taken) and len(row) == len(result):
            try:
                result, line = sound_steps.again(c, wish, model, loader, plan, row, result, cut, _slots(c), say, check)
            except Exception as e:                                                  # the finished clip is worth more than a better sound
                if cancelled(e):
                    raise
                traceback.clear_frames(e.__traceback__)
                log.warning("The extra steps for the sound failed.", exc_info=e)
                line = f"Sound: the extra steps failed, so the clip has the sound of its normal steps. {type(e).__name__}: {e}"
            if line:
                c.notes.append(line)
                log.info(line)
        return result


def _plan_for(c, choice, a, b):
    """The experts' plan for the steps from a to b, without those that will take the results of an earlier step."""
    use = Sh.reads(choice, len(c.budget), a, b)
    return make_plan(c.index, [c.budget[i] for i in use], [c.least[i] for i in use], **fewer.planned(c))


def given_parts(frames, sound, width, height, seconds, fps):
    """Checks the frames and the sound that run() was given. Returns the frames with numbers from 0 up, and the sound, no longer than the clip."""
    (length, sounds), given = lengths(seconds, fps), {}
    for i, frame in (frames or {}).items():
        if tuple(frame.shape) != (48, 1, height // 16, width // 16):
            name = {0: "first frame", -1: "last frame"}.get(i, f"latent frame {i}")
            size = f"{frame.shape[-1] * 16} x {frame.shape[-2] * 16}" if frame.ndim == 4 and tuple(frame.shape[:2]) == (48, 1) else f"a latent of shape {tuple(frame.shape)}"
            raise S.SetupError(f"The {name} is {size}, but the clip is {width} x {height}. Both must have the same size: set width and height to that of the picture, or encode it again.")
        if not -length <= i < length or i % length in given:
            raise S.SetupError("The clip is too short for a first and a last frame. Raise 'seconds'.")
        given[i % length] = frame
    if sound is not None and (sound.ndim != 2 or sound.shape[1] != 64 or not len(sound)):
        raise S.SetupError(f"The given sound is not a MAGI-2 sound latent: it has the shape {tuple(sound.shape)}. Connect the sound to guide_audio of 'MAGI-2 Home Empty Latent' instead.")
    return given, None if sound is None else sound[:sounds]


def _pieces_of(c, tokens=None):
    """What computes this clip in pieces. tokens: of the step's own size, with the prompt as long as it is. The plan keeps the card's memory for the full size with 1,000 tokens for the prompt:
    at a smaller size all data may lie on the card in 16 bits, and the experts may take more tokens at once."""
    less = max(0, c.tokens - 1000 - tokens) if tokens else 0              # never below 0: the full size would then keep more in RAM than the plan says, even with nothing waiting
    pool, size, waiting = c.pc.pool_gb if getattr(c, "pc", None) else whole_plan.POOL[whole_plan.allocator()], c.tokens - less, max(0, c.waiting - less)
    ten, parked = bool(c.plan and c.plan.stream_int10), c.plan.parked if c.plan else 0
    room = whole_plan.data_gb(c.tokens, c.piece, c.waiting, parked, pool, stream_int10=ten)
    if less:
        ten = ten and (S10.mode() == "on" or waiting > 0 or whole_plan.data_gb(size, c.piece, 0, 0, pool, stream_int10=False) > room)
    return Parts(c.piece, waiting, c.device, stream_int10=ten, together=whole_plan.expert_tokens(size, c.piece, waiting, room, pool, ten))


def _reserving(c):
    return f"Reserving {S.host_gb(c.ram_gb, c.index, c.away_gb, c.ring):.0f} GB of RAM. If ComfyUI closes now, another program needed the RAM too: lower ram_gb"


def _less(asked, given):
    return f"This PC did not let the card use {asked:.1f} GB of RAM directly. The clip goes on with {given:.1f} GB and reads more from the SSD. It stays the same clip."


def _slots(c):
    """For the loader's start() and warm(): more heads on their way to the card than usual, where copying sets the pace."""
    n = _extra_slots(c)
    return {"extra_slots": n} if n else {}


def _extra_slots(c):
    """Extra GPU streaming slots carved from existing card_gb (zero extra VRAM) to saturate PCIe H2D during attention/FFN when SSD has headroom."""
    if c.piece or c.card_gb <= 0:
        return 0
    slot_bytes = S.L.slot_size(c.index)
    card_bytes = int(c.card_gb * 1e9) // S.L.UNIT * S.L.UNIT
    max_fit = min(16 - S.L.CARD_SLOTS, card_bytes // slot_bytes)
    if max_fit <= 0:
        return 0
    fixed = "gb" in c.index
    heads = len(c.index["segments"]) if "segments" in c.index else (len(c.index["at"][0]) if c.index.get("at") else S.L.HEADS)
    need_gb = c.index["gb"] if fixed else heads * 256 * c.index["pieces"][0] * max(c.budget[1:] or c.budget) / 1e9
    if card_bytes / 1e9 >= need_gb:
        return 0                                                                     # whole model fits statically on the card
    h2d_gb_s = min(estimate.link_now(), 28.)                                         # conservative effective pinned H2D across PCIe 4 and 5
    h2d_s = (need_gb / max(1, heads)) / max(h2d_gb_s, 1.)
    tokens = max(1, c.tokens - 1000)
    head_compute_s = c.slow * c.together * (0.0009 + 0.0017 * tokens / 30814.)
    if h2d_s <= head_compute_s:
        return 0                                                                     # H2D already hides behind each head's compute
    live = int(16 * head_compute_s / h2d_s)
    want = min(max_fit, max(0, 16 - live + 1 - S.L.CARD_SLOTS))
    if want <= 0:
        return 0
    step_s = max(0.80 * c.slow * c.together * S.gpu_seconds(tokens), need_gb / max(h2d_gb_s, 1.))
    reuse = 1. if fixed else 0.9
    for extra in range(want, 0, -1):
        rem_card = (card_bytes - extra * slot_bytes) / 1e9
        ssd_gb = max(0., need_gb - reuse * min(need_gb, c.stay + rem_card))
        if ssd_gb / max(c.disk, 0.5) <= 0.85 * step_s:
            return extra
    return 0


def _place(c):
    """What of the trunk is on the card: the card, the weights, the layers that are not there, the experts that its layers leave out, and the experts whose order its routers follow."""
    return _device(c.device), stamps(*_parts(c.file)), tuple(getattr(c, "from_ssd", ())), tuple(c.away), None if c.active is None else str(c.options["keep_experts"]), stamps(*(p.path for p in places.moved_files(c.index)))


def _named(loras):
    return tuple((str(l["path"]), float(l["strength"]), tuple(l.get("skip", ())), *when.span(l), l.get("kinds"), l.get("shares"), *(l[k] for k in ("noise", "set", "beside", "most", "on_own") if k in l)) for l in loras)


@S.L.fewer_threads()
def _ahead(session, c):
    """The background thread of _start(). It holds the session only while it works, so that a dropped node can go."""
    s, beside_text.now = session(), True
    if s is None:
        return
    try:
        with torch.no_grad(), torch.cuda.device(c.device):
            t = time.time()
            loader = s._open(c=c, ahead=True)
            opened = time.time() - t
            read = loader.warm(make_plan(c.index, c.budget, c.least, **fewer.planned(c)), c.card_gb, lambda: s.warming, **_slots(c)) if s.warming else 0
            log.info("Before the first step: RAM reserved in %.1f s, %.0f GB of that step read in %.1f s", opened, read / 1e9, time.time() - t - opened)
    except HostPinLimit as e:
        s.warming = False
        log.info("No reading beside the text encoder. %s Trying again after the text.", str(e).split(" Lower ")[0])
    except BaseException as e:
        s.failed = e
