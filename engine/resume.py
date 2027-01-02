"""After a cancel, a crash or a restart of ComfyUI, a clip goes on after its last finished step.

A thread writes the newest step into one file per clip, in ComfyUI's user folder: the clip as it is then, and what the plan of the experts has learned, so that the next steps get the same bits.
The file's name is a checksum of everything that shapes the clip. It is removed when the clip is done."""
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import zlib
from types import SimpleNamespace

import torch

from . import when

log = logging.getLogger("MAGI-2 Home")
FORMAT = 1
DAYS, MOST = 7, 4e9                                                  # how long files stay, and how many bytes in all
START, END = "clip_", ".safetensors"
FREE = 1e9                                                           # bytes that stay free on the disk


class Full(OSError):
    """The disk has no room for this step. A later one may find some."""


def folder(choice):
    """choice: the setting. True: in ComfyUI's user folder. A text: this folder. None: nothing is kept."""
    if choice is not True:
        return choice or None
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "magi2_home", "resume")


# ---- which clip it is

def stamp(path):
    """Name, size and date of a file, or of the files in a folder. Only a checksum of it is written."""
    if isinstance(path, (list, tuple)):
        return [stamp(p) for p in path]
    if path is None:
        return None
    path = str(path)
    look = lambda p: (os.path.basename(p), os.stat(p).st_size, os.stat(p).st_mtime_ns)
    return look(path) if not os.path.isdir(path) else [os.path.basename(path), *(look(e.path) for e in sorted(os.scandir(path), key=lambda e: e.name) if e.is_file())]


def _raw(x):
    return memoryview(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def _feed(h, x):
    """Everything that is in x. An unknown kind is an error, so nothing is overlooked."""
    if isinstance(x, torch.Tensor):
        h.update(f"<{x.dtype} {tuple(x.shape)}>".encode())
        if x.numel():
            h.update(_raw(x))
    elif x is None or isinstance(x, (bool, int, float, str)):
        h.update(f"<{type(x).__name__} {x!r}>".encode())
    elif isinstance(x, os.PathLike):
        _feed(h, os.fspath(x))
    elif isinstance(x, (list, tuple)):
        h.update(f"<{len(x)}>".encode())
        for y in x:
            _feed(h, y)
        if getattr(x, "__dict__", None):                             # a tuple of our own that carries more
            _feed(h, vars(x))
    elif isinstance(x, dict):
        _feed(h, sorted(x.items(), key=lambda pair: str(pair[0])))
    elif dataclasses.is_dataclass(x):
        _feed(h, [(f.name, getattr(x, f.name)) for f in dataclasses.fields(x) if f.compare])
    elif hasattr(x, "__dict__") and not callable(x):
        _feed(h, vars(x))
    else:
        raise TypeError(f"{type(x).__name__} has no checksum")


def key(experts, trunk, loras, small, **more):
    """The checksum of a clip. RAM, card and pieces are not in it: the clip is the same with others."""
    h = hashlib.sha256(f"{FORMAT}".encode())
    _feed(h, [stamp(experts), stamp(trunk), [(stamp(l["path"]), float(l["strength"]), l.get("skip", ()), when.span(l), l.get("kinds"), l.get("shares"), *((l["set"],) if "set" in l else ()), *(("beside", *((l["on_own"],) if "on_own" in l else ())) if l.get("beside") else ())) for l in loras if l["strength"]]])
    _feed(h, [(s.steps, s.width, s.height, s.levels, s.states, s.frames, stamp(s.network), *((s.detail,) if s.detail else ()), *(("light", s.light) if s.light else ())) for s in small.chain()] if small else None)
    _feed(h, more)
    return h.hexdigest()[:32]


# ---- the files

def clean(where, own=None):
    """Removes what is older than a week, then the oldest files until the rest is small enough."""
    files = []
    for e in os.scandir(where):
        if e.name.startswith(START) and e.name.endswith((END, ".part")) and e.path != own and e.is_file(follow_symlinks=False):
            try:
                files.append((e.stat().st_mtime, e.stat().st_size, e.path))
            except OSError:                                          # another ComfyUI has just removed it
                pass
    left = sum(size for _, size, _ in files) + (os.path.getsize(own) if own and os.path.exists(own) else 0)
    for date, size, path in sorted(files):
        if date < time.time() - DAYS * 86400 or left > MOST:
            left -= size
            _remove(path)


def make_room(where, size, own=None):
    """Before `size` more bytes are written: older clips' files give way, the oldest first, but only if that is enough. False: the disk stays too full."""
    lack = size + FREE - shutil.disk_usage(where).free
    if lack <= 0:
        return True
    others = sorted((e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(where) if e.name.startswith(START) and e.name.endswith((END, ".part")) and e.path != own and e.is_file(follow_symlinks=False))
    if sum(size for _, size, _ in others) < lack:
        return False
    for _, size, path in others:
        if lack > 0:
            _remove(path)
            lack -= size
            log.info("The disk is nearly full, so the kept steps of an older clip were removed: %s. That clip starts again from its first step.", os.path.basename(path))
    return True


def _remove(path):
    try:
        os.remove(path)
    except OSError:                                                  # gone already, or open in another ComfyUI
        pass


def _replace(part, path):
    """On Windows, an antivirus program may hold a new file for a moment."""
    for wait in (.2, 1., 3., None):
        try:
            return os.replace(part, path)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def at_fault(error):
    """Whether the kept steps may be why a clip can't go on. Not if the user, a file, the memory or the card ended it."""
    from .cancel import ClipStopped
    from .settings import SetupError
    return isinstance(error, Exception) and not isinstance(error, (OSError, MemoryError, SetupError, ClipStopped)) and type(error).__name__ != "InterruptProcessingException" and "cuda" not in str(error).lower()


def _sum(tensors):
    n = 0
    for name in sorted(tensors):
        n = zlib.crc32(_raw(tensors[name]), zlib.crc32(name.encode(), n))
    return n


class _Done:
    """In the place of the card's event: these numbers are there."""
    def synchronize(self):
        pass


def open_for(choice, **what):
    """The Keeper of a clip, or None. It is an extra: whatever goes wrong here, the clip is made without it."""
    try:
        where = folder(choice)
        if not where:
            with contextlib.suppress(Exception):                     # switched off: what is there still goes after a week
                clean(folder(True))
            return None
        os.makedirs(where, exist_ok=True)
        path = os.path.join(where, START + key(**what) + END)
        clean(where, path)
        return Keeper(path)
    except Exception as e:
        log.warning("The finished steps of this clip will not be kept for later (%s: %s).", type(e).__name__, e)
        return None


class Keeper:
    """The file of one clip."""
    def __init__(self, path):
        self.path, self.lock, self.thread, self.next, self.failed, self.full, self.step = path, threading.Lock(), None, None, False, False, None

    # ---- reading

    def find(self, c, make_plan):
        """(what the session keeps between two tries, the finished clips of the same run), or (None, []). c: the session's setup, which gets the bits that the clip began with.
        make_plan(first step, step after the last) -> a new plan of the experts."""
        if not os.path.exists(self.path):
            return None, []
        try:
            from safetensors import safe_open
            with safe_open(self.path, "pt") as f:
                about = json.loads(f.metadata()["magi2"])
                x = {name: f.get_tensor(name).clone() for name in f.keys()}      # copies: Windows neither replaces nor removes a file that is still mapped
            if about["format"] != FORMAT or about["sum"] != _sum(x) or len(about["budget"]) != len(c.budget):
                raise ValueError("wrong checksum")
            made = [(x[f"made.{i}.video"], x[f"made.{i}.sound"]) for i in range(about["made"])]
            c.budget[:], c.least[:] = about["budget"], about["least"]                       # auto may choose others today
            saved = None
            if about["states"] and len(about["states"]) <= c.together:
                step, r, end = about["step"], about["plan_step"], about["end"]
                first = about.get("origin", step - r)
                plan = make_plan(first, end, *([about["breaks"]] if about.get("breaks") else []))
                plan.past = first
                if r:
                    plan.scores[r], plan.seen[r - 1] = x["plan.score"], {i: (energy, _Done()) for i, energy in enumerate(x.get("plan.energy", ()))}
                else:
                    plan.start = x["plan.score"]
                if "plan.wanted" in x:                               # what the clip chooses its experts with
                    asked = {i: (weights, _Done()) for i, weights in enumerate(x["plan.wanted"])}
                    if r:
                        plan.wants[r - 1] = asked
                    else:
                        plan.before = asked
                means, read, waited = about["earlier"]
                saved = SimpleNamespace(step=step, plan_step=r, plan=plan, start=None, t0=None, clock=[tuple(t) for t in about["clock"]], earlier=(means, read, waited),
                                        states=[[x[f"state.{i}.{j}"] for j in range(n)] for i, n in enumerate(about["states"])], attention={})
                for i, layer, level, names in about.get("attention", ()):
                    saved.attention.setdefault(i, {})[layer] = level, {n: x[f"attention.{i}.{layer}.{n}"] for n in names}
            return saved, made
        except Exception as e:
            log.info("The kept steps of this clip cannot be read (%s), so it starts from the beginning.", e)
            _remove(self.path)
            return None, []

    # ---- writing

    def keep(self, c, saved, made, end=0):
        """Writes a finished step beside the work. saved: as in session.py, None between two clips. end: the step after the last one of the plan."""
        if self.failed:
            return
        seen = saved.plan.seen.get(saved.plan_step - 1) if saved and saved.plan_step else None      # the plan itself keeps it for two steps only. Weights of one size for all experts have nothing to learn, so there is none
        asked = saved.plan.begins(saved.plan_step) if saved and getattr(saved.plan, "own", None) else None
        with self.lock:
            self.next = c, saved, list(made), end, seen, asked
            if self.thread is None:
                self.thread = threading.Thread(target=self._work, daemon=True, name="MAGI-2 resume")
                self.thread.start()

    def _work(self):
        while True:
            with self.lock:
                job, self.next = self.next, None
                if job is None:
                    self.thread = None
                    return
            try:
                self._write(*job)
            except Full as e:                                        # tried again after the next step
                if not self.full:
                    log.warning("%s", e)
                self.full = True
            except Exception as e:
                self.failed = True
                log.warning("The finished steps of this clip could not be kept for later (%s: %s).", type(e).__name__, e)

    def _score(self, plan, r):
        """What the plan knew before it began step r, or None if a newer step waits to be written."""
        if not r:
            return plan.start
        while True:
            score = plan.scores.get(r)
            if score is not None or self.next:
                return score
            if plan.cancelled:                                       # it may have begun in this moment, and then learns more
                score = plan.score.clone()
                return plan.scores.get(r, score)
            time.sleep(.005)

    def _write(self, c, saved, made, end, seen, asked=None):
        from safetensors.torch import save_file
        x = {f"made.{i}.{name}": y for i, clip in enumerate(made) for name, y in zip(("video", "sound"), clip)}
        about = dict(format=FORMAT, budget=list(c.budget), least=list(c.least), made=len(made), states=[])
        if saved:
            score = self._score(saved.plan, saved.plan_step)
            if score is None:
                return
            x.update({f"state.{i}.{j}": y for i, state in enumerate(saved.states) for j, y in enumerate(state)}, **{"plan.score": score})
            if asked:
                for _, event in asked.values():
                    event.synchronize()
                x["plan.wanted"] = torch.stack([asked[i][0] for i in sorted(asked)])
            if seen:
                for _, event in seen.values():
                    event.synchronize()
                x["plan.energy"] = torch.stack([seen[i][0] for i in sorted(seen)])
            carried = [(i, layer, level, tensors) for i, layers in getattr(saved, "attention", {}).items() for layer, (level, tensors) in layers.items()]
            x.update({f"attention.{i}.{layer}.{n}": t for i, layer, _, tensors in carried for n, t in tensors.items()})
            about["attention"] = [(i, layer, level, list(tensors)) for i, layer, level, tensors in carried]
            about.update(states=[len(state) for state in saved.states], step=saved.step, plan_step=saved.plan_step, origin=getattr(saved, "origin", saved.step - saved.plan_step), breaks=list(getattr(saved, "breaks", ())), end=end, clock=saved.clock, earlier=saved.earlier)
        x = {name: y.contiguous() for name, y in x.items()}
        size, where, part = sum(y.numel() * y.element_size() for y in x.values()), os.path.dirname(self.path), self.path + ".part"
        if not make_room(where, size, self.path):
            raise Full(f"The disk with {where} has less than {(size + FREE) / 1e9:.2g} GB free, so finished steps are not kept for a restart. The clip goes on. With more room, later steps are kept again.")
        try:
            save_file(x, part, metadata={"magi2": json.dumps(dict(about, sum=_sum(x)))})
            with open(part, "rb+") as f:
                os.fsync(f.fileno())
            _replace(part, self.path)
        finally:
            _remove(part)
        self.step = saved.step if saved else 0
        clean(where, self.path)

    def anew(self, c, made):
        """Takes the steps of a clip that can't go on out of the file. The finished clips of the run stay in it."""
        if made:
            self.keep(c, None, made)
        self.close(not made)

    def close(self, done):
        """After the last step, or when the run was stopped. The loader has stopped before."""
        thread = self.thread
        if thread is not None:
            thread.join()
        if done:
            _remove(self.path)
        elif self.step is not None:
            log.info("The finished steps are kept. Run the same settings again, and the clip goes on%s.", f" after step {self.step}" if self.step else "")
