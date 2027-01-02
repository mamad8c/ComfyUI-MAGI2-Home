"""Per-clip cancellation between steps: run registry, HTTP route, dimmed preview tiles, and zero-overhead hooks."""
import contextlib, logging, threading, time, uuid

log = logging.getLogger("MAGI-2 Home")
CANCEL_ROUTE = "/magi2_home/cancel_clip"
CLIPS_EVENT = "magi2_home_preview_clips"

_lock = threading.RLock()
_runs = {}
_local = threading.local()
_routed = set()


class _FallbackInterrupt(Exception):
    """Used when ComfyUI's comfy.model_management is not installed (standalone tests)."""


_FallbackInterrupt.__name__ = "InterruptProcessingException"


def note(index, step=None, more=False):
    """The line for the log and the report when a clip is stopped after `step`."""
    return f"Clip {index + 1} stopped" + ("." if step is None else f" after step {step}.") + (" The others go on." if more else "")


def clips(numbers):
    """[0, 2] -> "Clips 1 and 3"."""
    names = [str(i + 1) for i in numbers]
    return "Clip " + names[0] if len(names) == 1 else f"Clips {', '.join(names[:-1])} and {names[-1]}"


def stayed(numbers):
    """Which clips came out, by the numbers they had: a line for the report."""
    return "Finished: " + clips(numbers).lower() + (", in this order." if len(numbers) > 1 else ".")


def stop(message="All clips were stopped."):
    """Raise ComfyUI's InterruptProcessingException (or a fallback with the same name)."""
    try:
        from comfy.model_management import InterruptProcessingException
    except (ImportError, AttributeError):
        raise _FallbackInterrupt(message)
    raise InterruptProcessingException(message)


def _stack():
    """Per-thread stack of active ClipCancel handles (or None while a drive sub-session runs)."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = []
        _local.stack = stack
    return stack


def _pop(item):
    stack = getattr(_local, "stack", None)
    if not stack:
        return
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is item:
            stack.pop(i)
            return


class ClipCancel:
    """Thread-safe per-clip cancellation handle for one active multi-clip run."""

    def __init__(self, total=0, on_change=None, run_id=None):
        self.run_id, self._on_change = run_id or uuid.uuid4().hex, on_change
        self.total, self.slots, self.closed = max(0, int(total)), None, False
        self.requested, self.cancelled, self.finished, self._dimmed = set(), {}, set(), set()

    def pending(self):
        return bool(self.requested)

    @property
    def stopped(self):
        return bool(self.cancelled)

    @property
    def registered(self):
        return self.run_id in _runs

    def _notify(self):
        if self._on_change is None:
            return
        try:
            self._on_change()
        except Exception:
            pass

    def configure(self, total):
        with _lock:
            count = max(0, int(total))
            grew = count > self.total
            if grew:
                self.total = count
            # A Player started with many=1 stays unregistered until a batch > 1 appears.
            entered = any(item is self for item in getattr(_local, "stack", ()))
            newly_registered = entered and self.total > 1 and not self.registered and register_run(self)
        if grew or newly_registered:
            self._notify()

    def request(self, index):
        """Queue clip `index` to leave after its current step. Returns (http_status, payload)."""
        if isinstance(index, bool) or not isinstance(index, int):
            return 400, {"ok": False, "error": "clip_index must be an integer."}
        with _lock:
            if self.closed or not 0 <= index < self.total or index in self.finished:
                return 404, {"ok": False, "error": "Clip unavailable."}
            if index in self.cancelled or index in self.requested:
                status = "cancelled" if index in self.cancelled else "cancelling"
                return 200, {"ok": True, "already": True, "status": status, "run_id": self.run_id, "clip_index": index}
            self.requested.add(index)
        self._notify()
        return 200, {"ok": True, "status": "cancelling", "run_id": self.run_id, "clip_index": index}

    cancel = request

    def take(self, indices, step):
        """Consume requested cancellations among `indices` and mark them cancelled after `step`."""
        if not self.requested:
            return []
        with _lock:
            taken = [i for i in indices if i in self.requested and i not in self.cancelled]
            for i in taken:
                self.requested.discard(i)
                self.cancelled[i] = step
        if taken:
            self._notify()
        return taken

    def mark_done(self, indices):
        """Mark surviving clips finished so late cancel requests return 404 cleanly."""
        with _lock:
            done = [i for i in indices if i not in self.cancelled and i not in self.finished]
            self.finished.update(done)
            self.requested.difference_update(done)
        if done:
            self._notify()

    def _clip_status(self, index):
        if index in self.cancelled:
            return "cancelled"
        if index in self.requested:
            return "cancelling"
        if index in self.finished:
            return "done"
        return "active"

    def state(self, node_id=None, done=False):
        """Layout and per-clip status payload sent to the frontend over WebSocket."""
        with _lock:
            total = self.total
            columns = -(-total // round(total ** .5)) if total else 1
            rows = -(-total // columns) if total else 1
            clips = [{"index": i, "label": f"Clip {i + 1}", "status": self._clip_status(i)} for i in range(total)]
            return {
                "run_id": self.run_id,
                "node_id": None if node_id is None else str(node_id),
                "total": total,
                "columns": columns,
                "rows": rows,
                "done": bool(done or self.closed),
                "clips": clips,
            }

    def __enter__(self):
        if self.total > 0:
            register_run(self)
        _stack().append(self)
        return self

    def __exit__(self, *_):
        _pop(self)
        self.closed = True
        unregister_run(self.run_id)


# ---- run registry and HTTP route

def register_run(cancel):
    with _lock:
        is_new = cancel.run_id not in _runs
        _runs.setdefault(cancel.run_id, cancel)
        return is_new


def unregister_run(run_id):
    with _lock:
        cancel = _runs.pop(run_id, None)
    if cancel is not None:
        cancel.closed = True


def active_runs():
    with _lock:
        return dict(_runs)


def active_cancel():
    stack = getattr(_local, "stack", None)
    return stack[-1] if stack else None


def cancel_clip(run_id, clip_index):
    if not isinstance(run_id, str) or not run_id or isinstance(clip_index, bool) or not isinstance(clip_index, int):
        return 400, {"ok": False, "error": "Invalid input."}
    with _lock:
        cancel = _runs.get(run_id)
    if cancel is None:
        return 404, {"ok": False, "error": "Unknown run_id."}
    return cancel.request(clip_index)


def handle_cancel_request(body):
    if not isinstance(body, dict):
        return 400, {"ok": False, "error": "Invalid JSON."}
    return cancel_clip(body.get("run_id"), body.get("clip_index"))


def register_routes(server):
    """Register POST /magi2_home/cancel_clip once per PromptServer instance."""
    if not getattr(server, "routes", None) or id(server) in _routed:
        return False
    try:
        from aiohttp import web
    except ImportError:
        return False

    @server.routes.post(CANCEL_ROUTE)
    async def _cancel_route(request):
        try:
            body = await request.json()
        except Exception:
            body = None
        status, data = handle_cancel_request(body)
        return web.json_response(data, status=status)

    _routed.add(id(server))
    return True


# ---- preview hooks

def emit(player, done=False):
    """Dim newly cancelled preview tiles in place and push layout/status to the UI."""
    total = max(player.many, player.cancel.total)
    player.many = total
    if player.mode == "theirs" and total > 1:
        player.mode = "own"
    if player.cancel.stopped:
        # Split a multi-clip entry into per-slot entries once, so cancelled tiles freeze without shifting.
        if any(len(films) > 1 for films in player.films.values()):
            player.films = {
                slot + offset: [film]
                for slot, films in player.films.items()
                for offset, film in enumerate(films)
            }
        for slot in list(player.cancel.cancelled):
            if slot in player.films and slot not in player.cancel._dimmed:
                player.films[slot] = [(frames[:1] // 3, 1.) for frames, _ in player.films[slot]]
                player.cancel._dimmed.add(slot)
    should_send = player.many > 1 if not done else getattr(player, "_emitted", False)
    if player.server and should_send:
        try:
            player.server.send_sync(CLIPS_EVENT, player.cancel.state(player.node_id, done))
            player._emitted = not done
        except Exception:
            pass


def toggle(player, active):
    if active:
        register_routes(player.server)
        player.cancel.__enter__()
        emit(player)
    else:
        player.cancel.__exit__()
        emit(player, done=True)


def place(player, slot, films, count):
    player.many = max(player.many, count)
    if count > 1 and player.cancel.total < count:
        player.cancel.configure(count)
    slots = player.cancel.slots
    if slot == 0 and slots and len(slots) == len(films):
        for target, film in zip(slots, films):
            player.films[target] = [film]
    else:
        player.films[slot] = films
    if count > 1:                                                    # after every step, for a page that was opened later
        emit(player)


class ClipStopped(Exception):
    """Leaves the sampler of a clip that is computed alone, when the user stops it."""


@contextlib.contextmanager
def in_turn(node_id, count):
    """For clips that are computed one after the other. Gives the handle, whose buttons the page shows meanwhile."""
    server = None
    try:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
    except ImportError:
        pass

    def tell(done=False):
        if server is not None and node_id is not None:
            try:
                server.send_sync(CLIPS_EVENT, ctl.state(node_id, done))
            except Exception:
                pass
    ctl = ClipCancel(count, on_change=tell)
    register_routes(server)
    register_run(ctl)
    tell()
    try:
        yield ctl
    finally:
        unregister_run(ctl.run_id)
        tell(True)


# ---- sampler, session, and Run Together hooks

@contextlib.contextmanager
def use(cancel=None, count=0, drive=None):
    """Bind a ClipCancel for a run and unregister it in finally. Suppresses outer cancel during drive sub-sessions."""
    if drive is not None:
        ctl = None
    elif cancel is None:
        ctl = active_cancel()
    else:
        ctl = cancel

    owned = bool(ctl and cancel is not None and register_run(ctl))
    if ctl and (count > 1 or cancel is not None):
        ctl.configure(count)

    pushed = drive is not None or cancel is not None
    if pushed:
        _stack().append(ctl)
    try:
        yield ctl
    finally:
        if pushed:
            _pop(ctl)
        if owned:
            unregister_run(ctl.run_id)


class Group:
    """Tracks surviving clips within one Session._group; stays inert until a clip is actually dropped."""

    def __init__(self, cancel, before, clips, seeds, count, old, notes, say):
        self.ctl, self.before, self.size, self.count = cancel, before, len(clips), count
        self.clips, self.seeds, self.notes, self.say, self.ideas = clips, seeds, notes, say, None
        # Point directly to the live sets so steps.sample() checks `ctl.requested` with zero function calls.
        self.requested, self.cancelled = (cancel.requested, cancel.cancelled) if cancel is not None else ((), ())
        saved_pos = getattr(old, "active_pos", None)
        self.pos = list(saved_pos) if saved_pos is not None else None
        if self.pos is not None:
            clips[:] = [clips[p] for p in self.pos]
            seeds[:] = [seeds[p] for p in self.pos]
        if cancel is not None and (before or cancel.stopped):
            cancel.slots = list(self.indices())

    def indices(self):
        if self.pos is None:
            return range(self.before, self.before + self.size)
        return [self.before + p for p in self.pos]

    def index(self, position):
        offset = position if self.pos is None else self.pos[position]
        return self.before + offset

    def use(self, ideas=None):
        self.ideas = ideas
        return self if self.ctl is not None else None

    def shrink(self, keep, lines):
        positions = range(self.size) if self.pos is None else self.pos
        self.pos = [positions[i] for i in keep]
        self.clips[:] = [self.clips[i] for i in keep]
        self.seeds[:] = [self.seeds[i] for i in keep]
        if self.ideas:
            self.ideas[:] = [self.ideas[i] for i in keep]
        self.ctl.slots = list(self.indices())
        for line in lines:
            if line not in self.notes:
                self.notes.append(line)

    def finish(self, states, loader, session):
        if not states:
            loader.stop()
            session.saved = None
            return [None] * self.size
        if self.ctl is not None and self.ctl.total:
            self.ctl.mark_done(self.indices())
        out = [(state[0].cpu(), state[-1].cpu()) for state in states]      # the last one is the second sound, if there is one
        if self.pos is None:
            return out
        # Keep the original slots so Session.run can report the surviving clip numbers.
        slots = [None] * self.size
        for position, clip in zip(self.pos, out):
            slots[position] = clip
        return slots


def drop(ctl, clips, states, active, step):
    """Drop any cancelled clips between steps of steps.sample()."""
    group = ctl if isinstance(ctl, Group) else None
    raw = group.ctl if group is not None else ctl
    if active is None:
        active = list(group.indices()) if group is not None else list(range(len(clips)))

    newly = raw.take(active, step)
    keep = [k for k, clip_index in enumerate(active) if clip_index not in raw.cancelled]
    if len(keep) == len(active):
        return clips, states, active

    for k, clip in enumerate(clips):
        if k not in keep:
            for x in (clip, getattr(clip, "against", None), getattr(clip, "second", None)):
                if getattr(x, "kept", None) is not None:
                    x.kept.clear()
    clips = [clips[k] for k in keep]
    states = [states[k] for k in keep]
    active = [active[k] for k in keep]

    has_more = bool(clips) or (group is not None and group.before + group.size < group.count)
    lines = [note(i, step, has_more) for i in newly]
    emit_line = group.say if group is not None else log.info
    for line in lines:
        emit_line(line)

    if group is not None:
        group.shrink(keep, lines)
    elif not clips:
        stop()
    return clips, states, active


def drop_jobs(cancel, candidates, crew, start_time, say):
    """Cancel requested Run Together generations between rounds and stop their worker threads."""
    dropped = []
    for g in candidates:
        if g.cancelled_after is not None or g.result is not None or g.error is not None:
            continue
        if cancel.take([g.index], g.done) or g.index in cancel.cancelled:
            dropped.append(g)

    for g in dropped:
        g.cancelled_after, g.left, g.call, g.seconds = g.done, 0, None, time.time() - start_time
        g.energy.clear()
        g.worker.stop()
        has_more = any(other.left or other.result is not None for other in crew if other is not g)
        say(note(g.index, g.done, has_more))
    return bool(dropped)


try:
    from server import PromptServer as _PromptServer
    register_routes(getattr(_PromptServer, "instance", None))
except ImportError:
    pass
