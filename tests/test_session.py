"""A whole session without a card: a stand-in for the model takes every head from the real loader (made-up file of test_loader.py).
Checks what stays between clips, stopping, too little card memory, two nodes, and clean ends. python tests/test_session.py FOLDER"""
import contextlib, gc, os, sys, threading, time, types, weakref
from unittest.mock import patch
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L, references as R, session, settings as S, steps

torch.set_num_threads(1)
session.OPTIONS["read_ahead"] = "on"                                # whatever this PC has free
for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
    setattr(torch.cuda, name, lambda *a: None)
torch.cuda.device, torch.cuda.OutOfMemoryError = lambda d: contextlib.nullcontext(), torch.cuda.OutOfMemoryError
torch.cuda.max_memory_reserved = torch.cuda.max_memory_allocated = lambda: 0
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))
torch.cuda.host_memory_stats = lambda: {}
torch.cuda.get_device_properties = lambda d: type("Card", (), {"name": "Fake", "multi_processor_count": 170, "major": 12, "minor": 0})()
torch.cuda.memory_reserved, torch.cuda.memory_allocated, limits = lambda d: 0, lambda d: 0, []
torch.cuda.get_per_process_memory_fraction, torch.cuda.set_per_process_memory_fraction = lambda d: 5e8, lambda x, d: limits.append(x)
L.HEADS, L.UNIT, root = 32, 4096, sys.argv[1]
index = L.read_index(root)
S.check_card, S.check_experts = lambda d: None, lambda f: index
S.disk_speed = lambda f: 7.
session.LAYERS = 2
session.make_plan = lambda index, budget, least=None: L.Plan([1., 2., 4.], torch.tensor([[.28] * 32, [.115] * 32, [.04] * 32]), torch.ones(2, 3), budget)
sizes = [1.265e9 if i in (0, 1, 38, 39) else .38e9 for i in range(40)]
nth, broken = [0], []
files, models, full = type("File", (), {"at": {f"block.layers.{i}.x": ("I8", (int(n),), 0, int(n)) for i, n in enumerate(sizes)}}), [], [0]


class Trunk:
    def __init__(self, file, away, device, disk=()):
        self.away, self.disk, self.size, self.open = away, disk, sum(sizes[i] for i in away if i not in disk) + 2 * max((sizes[i] for i in disk), default=0), True

    def close(self):
        self.open = False


session.Trunk = Trunk
used_parts, RealParts = [], session.Parts
session.Parts = lambda piece, waiting, device, **more: used_parts.append((piece, waiting)) or RealParts(piece, waiting, device, **more)
S.check_trunk = lambda p: files


class Model:
    shuttle, weighs = None, 0                                         # weighs: bytes on the card, for what stays between two clips

    def rest(self):
        self.text = None
        return self

    def again(self, file, check, loras=None, top_k=8):
        assert self.text is None
        reused.append(None)
        return self

    def bytes(self):
        return self.weighs

    def __init__(self, file, device, check, trunk, loras=None):
        assert trunk is None or trunk.open
        models.append(weakref.ref(self))
        away.append(len(trunk.away) if trunk else 0)
        self.device, self.text, self.embed = device, None, {"text": None}

    def project(self, *texts):
        pass

    def step(self, clips, states, tv, ta, plan, loader, tick):
        together.append(len(clips))
        assert not torch.is_inference_mode_enabled()
        nth[0] += 1
        if nth[0] in broken:
            broken.remove(nth[0])
            loader.get((2, 0)); loader.release()
            raise torch.cuda.OutOfMemoryError("made up, in a later step")
        if full[0]:
            full[0] -= 1
            raise torch.cuda.OutOfMemoryError("made up")
        for i in (2, 3):
            energy = torch.rand(16, 3, 256)
            for h in range(16):
                bank = loader.get((i, h))
                if getattr(loader, "verify_cached", False):
                    # Check all experts of every warm head against test_loader.py's address markers.
                    offset = bank["where"][:, 0] // 4
                    assert (offset >= 0).all()
                    assert torch.equal(bank["data"].view(torch.int32)[offset], torch.arange(256) + 10000 * ((i - 2) * 16 + h))
                loader.release()
            plan.saw(i - 2, energy)
            tick()
        return [(video * .5, audio * .5) for video, audio in states]


session.Model, session.Clip = Model, lambda model, text, w, h, s, seed, fps, noise, refs, frames, sound: seen.append(refs) or type("Clip", (), dict(T=1000,
    video=torch.ones(48, 2, 4, 4), audio=torch.ones(5, 64), grid=(2, 4, 4), frames=frames, sound=sound))()
session.log.setLevel('ERROR')
lines, calls, away, together, seen, reused = [], [0], [], [], [], []


def beside(gb):
    """Free RAM of a pretended PC: gb, less what the session with the RAM holds, as on a real one. Without that, the plan would grow from run to run."""
    def free():
        s = session._holder()
        return gb - ((s.loader.host_bytes if s.loader else 0) + (s.trunk.size if s.trunk else 0)) / 1e9 if s else gb
    return free


S.free_ram_gb = beside(60.)                                       # whatever this PC has free, and whatever else runs on it
S.whole_ram_gb = lambda: (512., False)                            # also on a PC with 31 GB


def run(s, stop_after=None, **k):
    calls[0] = 0

    def check():
        calls[0] += 1
        if stop_after and calls[0] > stop_after:
            raise KeyboardInterrupt
    with torch.inference_mode():                                    # as ComfyUI does
        return s.run(torch.zeros(5, 5120), root, "trunk", 896, 512, 5., 1, **dict(dict(ram_gb=.06, levels=steps.schedule(3)), **k), device=torch.device("cpu"), say=lines.append, check=check)


def prepare(s, **k):
    s.prepare(root, "trunk", 896, 512, 5., **dict(dict(ram_gb=.06, levels=steps.schedule(3)), **k), device=torch.device("cpu"), say=lines.append)


def clean():
    assert not limits or limits[-1] == 1. and .49 < limits[-2] < .97, "PyTorch's limit"
    gc.collect()
    assert not [t for t in threading.enumerate() if "MAGI-2" in t.name], "threads left"
    resting = [s.rests[1] for s in gc.get_objects() if type(s) is session.Session and s.rests]
    assert len(resting) < 2 and not [m for m in models if m() and m() not in resting], "a model is still alive"


def resident():
    # Real byte-addressed loader, with CPU storage standing in for a large GPU.
    s = session.Session()
    # One bit fixes the requested pieces even though the stand-in model generates fresh energies.
    how = dict(card_gb=.20, bits=[1.] * 3)
    first = run(s, **how)
    loader = s.loader
    cold = sum(loader.per_step)
    assert cold and loader.kept is not None
    loader.verify_cached = True
    ptr, n = loader.kept.data_ptr(), len(loader.kept)
    device = torch.device("cpu")
    assert s.card_room(device) == ((int(32e9) + n) / 1e9, 34.)
    with s.working():
        assert not s.yield_card(device, 1)
    assert not s.yield_card(torch.device("cuda:1"), 1) and not s.yield_card(device, 0)
    prepare(s, **how)
    second = run(s, **how)
    assert s.loader is loader and loader.kept.data_ptr() == ptr
    assert sum(loader.per_step) == 0, loader.per_step
    assert all(torch.equal(x, y) for x, y in zip(first, second))
    assert s.yield_card(device, 1) == n and loader.kept is None and not s.yield_card(device, 1)
    assert s.card_room(device) is None
    run(s, **how)
    assert sum(loader.per_step) == cold, (loader.per_step, cold)
    for failure in (patch.object(torch.cuda, "Stream", side_effect=RuntimeError("stream creation")),
                    patch.object(threading.Thread, "start", side_effect=RuntimeError("worker creation"))):
        plan = session.make_plan(index, how["bits"])
        try:
            with failure:
                loader.start(plan, 3, how["card_gb"])
        except RuntimeError as err:
            assert "creation" in str(err)
        else:
            raise AssertionError("The fault was not reached")
        loader.stop()
        assert loader.kept is None and loader.card is None and not loader.running
        assert all(not r.at for r in loader.regions.values() if r.on_card)
        run(s, **how)
        assert sum(loader.per_step) == cold
    prepare(s, card_gb=.01)
    assert loader.kept is None
    s.close()
    clean()
    print("Second clip, same bytes on the card, zero reads. Pressure released the card and restored cold reads.")


def trunk_stays():
    """The trunk stays on the card for the next clip, and goes when it must."""
    s, device, how, trunk = session.Session(), torch.device("cpu"), dict(card_gb=.20, bits=[1.] * 3), 10 ** 9
    result = []

    def fresh(**k):
        """Whether this clip read the trunk from the SSD."""
        before = len(reused)
        result.append(run(s, **{**how, **k})); clean()
        return len(reused) == before
    with patch.object(Model, "weighs", trunk):
        assert fresh() and not fresh() and not fresh(ram_gb=.04) and all(torch.equal(x, y) for r in result for x, y in zip(r, result[0]))
        experts, model = len(s.loader.kept), s.rests[1]
        assert experts < trunk and s.card_room(device) == ((int(32e9) + experts + trunk) / 1e9, 34.)
        with s.working():
            assert not s.yield_card(device, 1)
        assert not s.yield_card(torch.device("cuda:1"), 1)
        assert s.yield_card(device, 1) == experts and s.rests[1] is model and s.loader.kept is None              # as little as is enough
        del model
        assert s.yield_card(device, 1) == trunk and s.rests is None and s.card_room(device) is None and not s.yield_card(device, 1)
        assert fresh() and s.yield_card(device, experts + 1) == trunk and s.rests is None and s.loader.kept is not None
        assert fresh() and s.yield_card(device, trunk + 1) == experts + trunk and s.rests is None and s.loader.kept is None
        assert fresh() and s.yield_card(device, 1e30) == experts + trunk and s.rests is None
        assert fresh() and not fresh(card_gb=.10) and not fresh(levels=steps.schedule(4), bits=[1.] * 4) and not fresh(options=dict(top_k=7))
        s.close(card=False)
        assert s.loader is None and s.yield_card(device, 1e30) == trunk and s.rests is None
        s.close(); clean()
        assert fresh()
        s.close(); clean()
        assert s.rests is None and fresh()
        given = []
        with patch.object(session, "_back_to_all", lambda: given.append(bool(s.rests))):       # PyTorch gives what was freed to other programs, too
            s.close(); assert given == [False]
            s.close(); assert given == [False]
            assert fresh(); s.leave_card(); assert given == [False] * 2 and not s.rests and s.loader and fresh()
            s.loader.let_go(); s.close(); assert len(given) == 3 and fresh()
            prepare(s, **how, trunk_layers=30); assert len(given) == 5 and given[-1] is False and not s.rests      # the experts, then the trunk
            session.give_back.alone = False                              # nodes of other extensions are in this workflow
            assert fresh() and not s.rests and fresh() and s.loader.kept is not None
            session.give_back.alone = True
        assert fresh() and s.rests
        with s.working():
            s.leave_card(); assert s.rests
        prepare(s, **how, trunk_layers=30)                               # another part of the trunk: the old one is gone before the clip begins
        assert s.rests is None
        assert fresh(trunk_layers=30) and not fresh(trunk_layers=30) and fresh()
        for error, kept in ((KeyboardInterrupt(), False), (type("InterruptProcessingException", (Exception,), {})(), True)):
            def check():
                calls[0] += 1
                if calls[0] > 4:
                    raise error
            calls[0] = 0
            try:
                with torch.inference_mode():
                    s.run(torch.zeros(5, 5120), root, "trunk", 896, 512, 5., 1, ram_gb=.06, levels=steps.schedule(3), **how, device=device, say=lines.append, check=check)
            except type(error):
                pass
            else:
                raise AssertionError("did not stop")
            clean()
            assert bool(s.rests) is kept, error
        assert not fresh()
        full[0] = 1
        there = weakref.ref(s.rests[1])
        assert not fresh() and there() is None and s.rests                # the card was full: the second try read it anew
        with patch.object(session.give_back, "can_keep_card", lambda: False):
            assert not fresh() and s.rests is None and fresh() and s.rests is None
    s.close(); clean()
    print("The trunk stays on the card between two clips, also after Stop, and goes when another model, another choice of layers or an error needs its place.")


def another_order():
    """The trunk's routers follow the order of the experts. So a trunk that stayed on the card is only right for weights in the same order."""
    import pathlib, tempfile
    from tests.test_order import MOVED, PLAIN, known, pack

    class Ordered(Model):
        def __init__(self, *a, order=None):
            super().__init__(*a)
            self.order = order
    s, how, usual = session.Session(), dict(card_gb=.20, bits=[1.] * 3), torch.arange(256).repeat(36, 16, 1)
    with tempfile.TemporaryDirectory() as folder, known(), patch.object(session, "Model", Ordered), patch.object(Model, "weighs", 10 ** 9):
        folder = pathlib.Path(folder)
        packs = dict(plain=(index, usual), slabs=({**index, "id": "slabs", "file": pack("slabs", PLAIN, folder)}, usual),
                     one=({**index, "id": "one", "file": pack("one", MOVED, folder)}, MOVED), two=({**index, "id": "two", "file": pack("two", MOVED.flip(0), folder)}, MOVED.flip(0)))
        last = None
        for name in ("plain", "one", "one", "plain", "plain", "slabs", "two", "two", "one", "two", "slabs", "plain"):
            weights, lies = packs[name]
            before = len(reused)
            with patch.object(S, "check_experts", lambda f: weights):
                run(s, **how); clean()
            moved = s.rests[1].order[0] if s.rests[1].order else usual
            assert torch.equal(moved, lies), f"{name} after {last}: the routers have another order than the experts"
            assert (len(reused) > before) is (last is not None and packs[last][1] is lies), f"{name} after {last}: the trunk stays if the order does"
            last = name
        s.close(); clean()
    print("After weights with another order of the experts, the trunk is read anew. With the same order it stays.")


resident()
trunk_stays()
another_order()
a = session.Session()
v, u = run(a); clean()
assert v.shape == (48, 2, 4, 4) and torch.isfinite(v).all() and not v.is_inference()
share, kept = a.loader.arena.data_ptr(), a.loader
print("clip 1:", [round(x / 1e6) for x in a.loader.per_step], "MB per step, bits", a.report["bits"], "card", a.report["card_gb"], "RAM", round(a.report["ram_gb"], 1))
run(a); clean()
assert a.loader is kept and a.loader.arena.data_ptr() == share
print("clip 2, same settings:", [round(x / 1e6) for x in a.loader.per_step], "MB per step: the RAM share stayed")
for n in (1, 3, 6):
    try:
        run(a, stop_after=n); raise SystemExit("did not stop")
    except KeyboardInterrupt:
        pass
    clean()
run(a); clean()
print("stopped three times, then a clip:", [round(x / 1e6) for x in a.loader.per_step])
full[0] = 2
run(a); clean()
print("card full twice: finished with", a.report["card_gb"], "GB on the card")
same, rows = run(a), [r[0] for r in a.report["rows"]]
for at in ([2], [3], [2, 3], [2, 4, 5]):                     # calls of the model: the third may be the second step again
    for more in ({}, dict(card_gb=8.)):
        nth[0], broken[:] = 0, at
        v = run(a, **more); clean()
        assert not broken and nth[0] == 3 + len(at) and all(torch.equal(x, y) for x, y in zip(v, same)) and len(a.report["rows"]) == 3 and a.saved is None, (at, nth, a.report["rows"])
        assert sum("computed again" in n for n in a.report["notes"]) == len(at) and all(r[2] >= 0 for r in a.report["rows"]) and a.report["load_seconds"] >= 0, a.report
nth[0], broken[:] = 0, [*range(2, 40)]
try:
    run(a); raise SystemExit("no error")
except S.SetupError as e:
    assert "in step 2" in str(e) and a.saved is None, e
broken[:] = []
clean()
print("card full in a later step: only that step is computed again, the clip is the same, also with a share set by hand")
full[0] = 1
try:
    run(a, card_gb=3., options=dict(piece=0)); raise SystemExit("no error")
except S.SetupError as e:
    print("card full, share set by hand, never in pieces:", e)
clean()
full[0] = 1
run(a, card_gb=3.); clean()
assert a.report["piece"] and a.report["card_gb"] == 3 and any("goes on from there " + ("in pieces" if a.report["piece"] < a.report["tokens"] else "with") in n for n in a.report["notes"]) and any("data in RAM" in n for n in a.report["notes"]) == ("waits in RAM in between" in a.report["plan"]), a.report
print("card full, share set by hand: goes on in pieces of", a.report["piece"])
run(a); clean()
assert a.report["piece"] == 0 and "at once" in a.report["plan"]
run(a, options=dict(piece=8192, waiting=16384)); clean()
assert a.report["piece"] == 8192 and used_parts[-1] == (8192, 16384), a.report
choice = types.SimpleNamespace(method="spark")
session.give, give = lambda clip, choice, *more: given.append(choice) or clip, session.give
given = []
run(a, options=dict(attention=choice)); clean()
assert a.report["piece"] == 0 and given[-1] is choice
run(a, options=dict(attention=choice, piece=8192)); clean()
assert a.report["piece"] == 8192 and given[-1] is None and any("full attention" in n for n in a.report["notes"])
session.give = give
near, own, seen_near = session.nearby.Choice(-1.), session.nearby.give, []
session.nearby.give = lambda clip, choice, fps: seen_near.append(choice) or own(clip, choice, fps)
run(a, options=dict(nearby=near)); clean()
assert seen_near == [near] and not any("Nearby" in n for n in a.report["notes"])                          # auto leaves a clip of 5 s as it is
run(a, options=dict(nearby=session.nearby.Choice(9.))); clean()
assert any("too short for nearby_seconds 9" in n for n in a.report["notes"])
run(a); clean()
assert seen_near[-1] is None and not any("Nearby" in n for n in a.report["notes"])
session.nearby.give = own
print("pieces set by hand; with cheaper attention the report says that pieces have full attention")
run(a, ram_gb=.04); clean()
assert a.loader is not kept and not kept.memory
print("other RAM setting: old share given back, new one", round(a.loader.host_bytes / 1e9, 3), "GB")
prepare(a, ram_gb=.04)
thread = a.thread
run(a, ram_gb=.04); clean()
assert not thread.is_alive()
print("read ahead, other loader kept:", [round(x / 1e6) for x in a.loader.per_step])
prepare(a, ram_gb=.06); a.thread.join()
run(a); clean()
print("read ahead to the end, new loader:", [round(x / 1e6) for x in a.loader.per_step])
prepare(a, ram_gb=.06)
run(a, ram_gb=.04); clean()
print("prepared for .06 GB, run with .04 GB:", round(a.loader.host_bytes / 1e9, 3), "GB")
real, session.Loader = session.Loader, lambda *k, **kw: (_ for _ in ()).throw(MemoryError("made up"))
prepare(a, ram_gb=.06)
try:
    run(a); raise SystemExit("no error")
except MemoryError:
    print("RAM refused in the background: the run says so")
session.Loader = real
clean()


def slowly(broken=False):
    """RAM that is still being reserved until the test says go, as on a real PC."""
    def make(*k, **kw):
        when.append("reserving")
        assert go.wait(60), "The trunk waited for the RAM"
        when.append("reserved")
        if broken:
            raise MemoryError("made up")
        return real(*k, **kw)
    return make


class SlowModel(Model):
    """Its trunk is there before the RAM is."""
    def __init__(self, file, device, check, *more):
        when.append("trunk")
        for _ in range(5):
            check()
            time.sleep(.01)
        when.append("trunk there")
        if missing and missing.pop():
            go.set()
            raise torch.cuda.OutOfMemoryError("made up, in the trunk")
        go.set()
        super().__init__(file, device, check, *more)


when, missing, go, usual, real, session.Model = [], [], threading.Event(), run(a), session.Loader, SlowModel
clean()
session.Loader = slowly()
go.set()
assert not session.TRUNK_BESIDE_RAM
a.close(); prepare(a)
same = run(a); clean()
assert when.index("reserved") < when.index("trunk") and all(torch.equal(x, y) for x, y in zip(same, usual)), when
print("as it is set: first the RAM, then the trunk, the same clip")
session.TRUNK_BESIDE_RAM = True
for early in ("on", "off"):                                    # off: the RAM is reserved when the text is there, also beside the trunk
    a.close()
    session.OPTIONS["read_ahead"] = early
    when.clear(); go.clear()
    prepare(a)
    assert (a.thread is not None) == (early == "on")
    same = run(a); clean()
    assert when.index("trunk there") < when.index("reserved") and all(torch.equal(x, y) for x, y in zip(same, usual)), when
print("the trunk loads while the RAM is reserved, read_ahead on and off: the same clip")
session.OPTIONS["read_ahead"] = "on"
for n in (0, 1, 3):                                            # Stop while the RAM is still being reserved, then the same clip at once, or with other settings
    for more in ({}, dict(ram_gb=.04)):
        a.close()
        when.clear(); go.clear()
        prepare(a)
        try:
            run(a, stop_after=n or .5); raise SystemExit("did not stop")
        except KeyboardInterrupt:
            assert "reserved" not in when and a.thread.is_alive(), "Stop waited for the RAM"
        go.set()
        prepare(a, **more)
        same = run(a, **more); clean()
        assert more or all(torch.equal(x, y) for x, y in zip(same, usual))
print("Stop while the RAM is being reserved: at once, and the next clip is right")
a.close()
go.clear()
missing[:] = [False, True]
prepare(a)
same = run(a); clean()
assert not missing and all(torch.equal(x, y) for x, y in zip(same, usual))
print("card full while the trunk loads and the RAM is being reserved: the next try finishes the same clip")
for early in ("on", "off"):
    a.close()
    session.OPTIONS["read_ahead"], session.Loader = early, slowly(broken=True)
    go.clear()
    prepare(a)
    try:
        run(a); raise SystemExit("no error")
    except MemoryError as e:
        assert str(e) == "made up"
    clean()
    session.Loader = real
    same = run(a); clean()                                     # what went wrong before is forgotten
    assert all(torch.equal(x, y) for x, y in zip(same, usual))
session.OPTIONS["read_ahead"] = "on"
prepare(a); prepare(a); prepare(a, ram_gb=.04); prepare(a)
same = run(a); clean()
assert all(torch.equal(x, y) for x, y in zip(same, usual))
session.Model, session.TRUNK_BESIDE_RAM = Model, False
print("RAM refused beside the trunk: the run says so once, and the next one works. Prepared four times in a row: clean")
arena = a.loader.arena.data_ptr()
for card in (.012, .004, .02, .008):
    prepare(a, card_gb=card)
    same = run(a, card_gb=card); clean()
    assert a.loader.arena.data_ptr() == arena and all(torch.equal(x, y) for x, y in zip(same, usual)), card
print("other shares of the card: the same clip")
refs = types.SimpleNamespace(audios=[torch.ones(90, 64)], images=[torch.ones(48, 1, 64, 64)], videos=[], audio_parents=[-1], audio_normalized=False)       # as ComfyUI-MAGI2Wrapper has them
prepare(a, refs=refs); ready, thread = a.setup, a.thread
made = session.make_plan
session.make_plan = lambda *k: used.append(a.setup) or made(*k)
used = []
run(a, refs=refs); clean()
session.make_plan = made
assert used[-1] is ready and seen[-1].audio_normalized and not torch.equal(seen[-1].audios[0], refs.audios[0]) and seen[-2] is None
index["held"], session.make_plan, asked = .5, lambda *k: used.append(a.setup) or made(*k), {"keep_experts": "all"}              # a download with half of the experts: "all" becomes "50%"
with patch.object(session.fewer, "planned", lambda c: {}), patch.object(session.fewer, "given", lambda c: {}):
    prepare(a, options=asked); part = a.setup
    run(a, options=asked); clean()
del index["held"]; session.make_plan = made
assert part.keep_experts == "50%" and used[-1] is part and asked == {"keep_experts": "all"}, "what was read ahead is thrown away"
print("a download with a part of the experts: what was read ahead counts")
assert ready.tokens == session.token_count(896, 512, 5., S.TEXT, refs=refs) + 1000 == session.token_count(896, 512, 5., S.TEXT) + 1000 + 90 + 64 * 64
refs.images[0][0, 0, 0, 0] = float("nan")
try:
    run(a, refs=refs); raise SystemExit("no error")
except ValueError as e:
    print("references: counted, normalised, and checked:", e)
clean()
assert torch.equal(run(a, sound=torch.full((3, 64), 2.))[1][:3], torch.full((3, 64), 2.)); clean()
frame = torch.ones(48, 1, 32, 56)
for wrong in (dict(frames={-1: frame[..., :50]}), dict(frames={0: frame, -1: frame}, fps=.1), dict(sound=torch.ones(64, 3))):
    try:
        run(a, **wrong); raise SystemExit("no error")
    except S.SetupError as e:
        print("  ", e)
clean()
print("a given sound stays, wrong frames and sounds are refused")
session.OPTIONS["read_ahead"], free = "auto", S.free_ram_gb
for gb, early in ((20., False), (60., True)):
    S.free_ram_gb = lambda: gb
    prepare(a)
    assert (a.thread is not None) == early == a.setup.read_ahead[0], a.setup.read_ahead
    run(a); clean()
    assert a.report["read_ahead"][0] == early
print("too little RAM for the text and the experts at once: read after the text;", a.report["read_ahead"][1])
with patch.object(session, "can_read_each_step", lambda file, choice=None: choice == "more"), patch.object(torch.cuda, "mem_get_info", lambda d: (int(10e9), int(12e9))):          # trunk_from_ssd auto, with weights such as QTIP Mix
    for gb, options, some in ((9., None, True), (9., {"disk": False}, False), (60., None, False)):
        S.free_ram_gb = lambda: gb
        b = session.Session(); b.prepare(root, "trunk", 896, 512, 5., ram_gb=None, levels=steps.schedule(3), device=torch.device("cpu"), ahead=False, say=lines.append, options=options)
        assert bool(b.setup.from_ssd) == some and (b.setup.options["disk"] == "more") == some, (gb, options, b.setup.from_ssd, b.setup.plan)
        b.close()
print("layers from the SSD where the RAM is too short, unless that is off")
S.free_ram_gb = lambda: 20.
prepare(a, text_gb=1.)
assert a.thread is not None and a.setup.read_ahead[0], a.setup.read_ahead
run(a); clean()
print("the same RAM with our own text encoder: both at once;", a.report["read_ahead"][1])
session.OPTIONS["read_ahead"], S.free_ram_gb = "on", free
c = session.Session()
prepare(c); thread = c.thread
c = None
thread.join(); del thread; clean()
print("node dropped while it reads ahead: clean")
run(a, ram_gb=.04); clean()
b, old = session.Session(), a.loader
run(b); clean()
assert a.loader is None and not old.memory
print("a second node: the first one gave its RAM back")
run(b, bits=[1., 4., 4.]); clean()
assert b.report["bits"][0] == 1 and b.report["bits"][1] > 2.9 and b.report["bits"][2] > 3.99, b.report["bits"]   # with 2 layers, all learn late in step 2
print("last steps at 4 bits:", b.report["bits"], [round(x / 1e6) for x in b.loader.per_step])
memory = b.loader.memory
del old
b = None
gc.collect()
assert all(m.data is None for m in memory)
print("node dropped: RAM given back")

def led(passes, **k):
    """A sampler of ComfyUI leads, with two texts, and asks `passes` times although the plan has 3."""
    def drive(call):
        asked.append(0)
        for i in range(passes):
            x = call(i % 2, torch.ones(48, 2, 4, 4), torch.ones(5, 64), .5, .4)
            asked[-1] += 1
        return x[0] + 1
    with torch.inference_mode():
        return e.run([torch.zeros(5, 5120), torch.zeros(7, 5120)], root, "trunk", 896, 512, 5., 1, ram_gb=.06, levels=steps.schedule(3), drive=drive, device=torch.device("cpu"), say=lines.append, **k)


e, asked = session.Session(), []
for passes in (3, 2, 14):
    r = led(passes); clean()
    assert asked[-1] == passes and torch.equal(r, torch.full((48, 2, 4, 4), 1.5))
    print(f"another sampler leads, {passes} passes for a plan of 3:", [round(x / 1e6) for x in e.loader.per_step], "MB per pass")
full[0] = 1
led(3); clean()
assert asked[-2:] == [0, 3]
print("card full once while it leads: the sampler began again")
e = None
b, usual = session.Session(), torch.cuda.mem_get_info                    # no room for experts in RAM, and for the second clip none on the card either, without a full card
for free, share in ((33e9, True), (27.3e9, False)):
    torch.cuda.mem_get_info = lambda d: (int(free) - b._kept(d), int(34.4e9))   # as on a real card the previous allocation is still taken
    run(b, ram_gb=.001); clean()
    assert (b.report["card_gb"] > 0) == share and b.loader.arena is None, b.report["card_gb"]
b = None
print("experts on the card only, then nowhere: both clips finished")
torch.cuda.mem_get_info = lambda d: (int(15e9), int(17e9))
d = session.Session()
prepare(d); run(d); clean()
kept, trunk = d.loader, d.trunk
assert away[-1] == len(trunk.away) > 20, away[-1]
run(d); clean()
assert d.trunk is trunk and d.loader is kept
print("card with 16 GB:", away[-1], "layers wait in RAM, also for the next clip")
full[0] = 1
run(d); clean()
assert d.report["layers_in_ram"] == away[-1] and sum(sizes[i] for i in d.trunk.away) > trunk.size + 2e9, away
assert not trunk.open and d.trunk.open and d.key[-1] == tuple(d.trunk.away)
print("card full once:", away[-1], "layers wait in RAM")
run(d, trunk_layers=0); clean()
assert away[-1] == 40
trunk = d.trunk
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))
run(d); clean()
print("more room on the card:", away[-1], "layers wait in RAM")
assert away[-1] == 0 and d.trunk is None and not trunk.open
torch.cuda.mem_get_info = lambda d: (int(6.5e9), int(8.5e9))
S.told()
run(d); clean()
said = S.told()
assert not said and d.report["piece"] and d.report["card_gb"] == 0 and away[-1] > 30, (said, d.report)
print("card with 8 GB:", d.report["plan"])
run(d, options=dict(piece=0)); clean()
said = S.told()
assert "By our calculation this needs" in said[0] and "Trying anyway" in said[0] and d.report["piece"] == 0, said
print("never in pieces, tried anyway:", said[0])
nth[0], broken[:] = 0, [*range(1, 400)]
try:
    run(d); raise SystemExit("no error")
except S.SetupError as e:
    assert "ran out of memory in step 1" in str(e) and 3 < nth[0] < 40, (e, nth)
    print("and when it is really full, after", nth[0], "tries:", e)
broken[:] = []
S.told()
f = session.Session()                                              # the card is full again and again. No expert is on it: first more of the trunk goes to RAM, then the clip goes on in smaller and smaller pieces
torch.cuda.mem_get_info, S.free_ram_gb = lambda d: (int(15e9), int(17e9)), beside(60.)
first = run(f, ram_gb=None); clean()
small_pc, whole = session.Session(), S.whole_ram_gb                 # ram_gb from a larger PC: auto, and a line in the report
S.whole_ram_gb, free = lambda: (31., False), S.free_ram_gb
S.free_ram_gb = beside(28.)
v = run(small_pc, ram_gb=200.); clean()
S.whole_ram_gb, S.free_ram_gb = whole, free
said = [n for n in small_pc.report["notes"] if "ram_gb 200: this PC has 31 GB, " in n]
assert all(torch.equal(x, y) for x, y in zip(v, first)) and len(said) == 1 and isinstance(said[0], S.Changed), small_pc.report["notes"]
print(said[0]); small_pc.close()
f = session.Session(); run(f, ram_gb=None); clean()
nth[0], broken[:] = 0, [*range(2, 8)]
v = run(f, ram_gb=None); clean()
notes = [n for n in f.report["notes"] if "goes on from there" in n]
assert not broken and all(torch.equal(x, y) for x, y in zip(v, first)) and any("in pieces" in n for n in notes) and len(f.report["rows"]) == 3 and away[-1] == 40, (nth, away[-9:], f.report["notes"])
print("card full 6 times in a row: the clip is the same;", notes[-1])
torch.cuda.mem_get_info, by_hand = lambda d: (int(26e9), int(28e9)), dict(ram_gb=None, options=dict(piece=8192))      # pieces set by hand stay, so layers of the trunk leave the card
run(f, **by_hand); clean()
start = away[-1]
nth[0], broken[:] = 0, [*range(2, 6)]
v = run(f, **by_hand); clean()
assert all(torch.equal(x, y) for x, y in zip(v, first)) and start < away[-1] < 40 and f.report["layers_in_ram"] == away[-1] and f.report["piece"] == 8192, (start, away[-9:], f.report)
assert any("layers on the card" in n for n in f.report["notes"]) and f.key[-1] == tuple(f.trunk.away)
print("card full 4 times in a row, pieces set by hand:", start, "->", away[-1], "layers in RAM, the clip is the same")
got = []
for asked in (None, .05):                                                                                      # a share of the RAM set by hand stays the limit for the experts
    nth[0], broken[:] = 0, [*range(2, 6)]
    h = session.Session(); run(h, **{**by_hand, "ram_gb": asked}); clean()
    got.append((h.key[2] - h.trunk.size / 1e9, asked, len(h.trunk.away)))
    h.close()
print("RAM beside the trunk after layers left the card, auto and by hand:", got)
assert got[1][0] < got[0][0], got
nth[0], broken[:] = 0, [*range(2, 400)]
try:
    run(f, **by_hand); raise SystemExit("no error")
except S.SetupError as e:
    assert away[-1] == 40 and nth[0] < 40, (away[-1], nth)
    print("it stops only when nothing is left to give way, after", nth[0], "tries")
broken[:], f = [], None
S.told()
clean()
print(lines[-1])
g, session.can_read_each_step, before = session.Session(), lambda file: True, S.free_ram_gb                    # neither the card nor the RAM holds the trunk: the rest comes from the SSD in every step
torch.cuda.mem_get_info = lambda d: (int(11e9), int(12.5e9))
S.free_ram_gb = beside(12.)
S.told()
run(g, ram_gb=None, ssd_gb_s=3.5); clean()
trunk, kept = g.trunk, g.loader
assert trunk.disk and set(trunk.disk) < set(trunk.away) and trunk.size <= 8e9 and g.report["layers_from_ssd"] == len(trunk.disk) and "from the SSD in every step" in g.report["plan"] and "at once" in a.report["plan"], g.report
assert not [t for t in S.told() if "Trying anyway" in t]
run(g, ram_gb=None, ssd_gb_s=3.5); clean()
assert g.trunk is trunk and g.loader is kept
full[0] = 1
run(g, ram_gb=None, ssd_gb_s=3.5); clean()
print("card with 12 GB and 12 GB of RAM free:", len(trunk.disk), "layers from the SSD,", len(trunk.away) - len(trunk.disk), "in RAM, also for the next clip and after a full card")
steps_before, h = len(together), session.Session()
S.free_ram_gb = lambda: beside(60.)() if len(together) == steps_before else .1
v = run(h); clean()
assert h.loader is None and h.trunk is None and len(h.report["rows"]) == 3 and torch.isfinite(v[0]).all()
print("too little RAM for the pictures after the last step: the share was given back")
S.free_ram_gb = beside(60.)
run(g, ram_gb=None, ssd_gb_s=3.5); clean()
assert not getattr(g.trunk, "disk", ()) and not trunk.open and g.report["layers_from_ssd"] == 0
S.free_ram_gb, session.can_read_each_step = before, lambda file: False
torch.cuda.mem_get_info, S.free_ram_gb = lambda d: (int(22.5e9), int(24e9)), beside(26.)
for clips in (2, 4, 8, 5):
    e, bar = session.Session(), []
    with torch.inference_mode():
        made = e.run([torch.zeros(5, 5120)] * clips, root, "trunk", 896, 512, 5., list(range(clips)), ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append,
                     progress=lambda *p: bar.append(p[:2]))
    clean()
    groups = [r["clips"] for r in e.reports]
    assert len(made) == clips == sum(groups) and bar[-1][0] == bar[-1][1] and all(v.shape == (48, 2, 4, 4) for v, _ in made), (groups, bar[-1])
    assert max(groups) - min(groups) < 2
    print(f"{clips} clips on 24 GB with 26 GB of RAM free: groups of {groups}, {away[-1]} layers in RAM, {e.report['bits']}")
refs.images[0][0, 0, 0, 0] = 0.
for more in ({}, dict(refs=refs, sound=torch.full((3, 64), 2.))):
    f = session.Session()
    with torch.inference_mode():
        made = f.run([torch.zeros(5, 5120)] * 3, root, "trunk", 896, 512, 5., [1, 2, 3], ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append, **more)
    clean()
    added = 90 + 64 * 64 if more else 0
    assert all(r["ref_tokens"] == added and r["ref_pictures"] == (len(refs.images) if more else 0) and r["tokens"] == session.token_count(896, 512, 5., S.TEXT) + added for r in f.reports)
    assert not more or all(torch.equal(sound[:3], more["sound"]) for _, sound in made) and all(r is not None for r in seen[-3:])
f = None
print("3 clips share references and a given sound; every clip counts the references")
full[0] = 1
with torch.inference_mode():
    made = e.run([torch.zeros(5, 5120)] * 5, root, "trunk", 896, 512, 5., list(range(5)), ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(3), device=torch.device("cpu"), say=lines.append)
clean()
assert len(made) == 5
print("5 clips, card full once: all there;", lines[-1])

# several clips with a LoRA, and with min_bits: each value arrives where it belongs, and the clips are made
import inspect
real, size, asked = session.share_out, session.lora.size_gb, []
session.lora.size_gb = lambda specs, experts=False: .3 * len(specs)
load, session.lora.load = session.lora.load, lambda *a: {}


def share_out(*a, **k):
    asked.append(inspect.signature(real).bind(*a, **k).arguments)
    return real(*a, **k)


session.share_out = share_out
one = {"path": "a.safetensors", "strength": 1., "skip": ()}
for loras, least in (((), None), ([one], None), ([one, {**one, "path": "b.safetensors"}], None), ((), 2), ([one], 2)):
    f = session.Session()
    with torch.inference_mode():
        made = f.run([torch.zeros(5, 5120)] * 4, root, "trunk", 896, 512, 5., [1, 2, 3, 4], ram_gb=None, ssd_gb_s=4.6, levels=steps.schedule(6), device=torch.device("cpu"), say=lines.append, loras=loras, min_bits=least)
    clean()
    got = asked.pop()
    assert len(made) == 4 and not asked and got.get("card") is None and got.get("free_ram") is None and got["loras"] == loras and got["min_bits"] == least, got
    print(f"4 clips, {len(loras)} LoRAs, min_bits {least}: groups of {[r['clips'] for r in f.reports]}")
f, session.share_out, session.lora.size_gb, session.lora.load = None, real, size, load

# a PC with 256 GB: the bits decide how much RAM auto takes, and Time Estimate says the same. Only planned: nothing is reserved
from engine import estimate as E
mem_get_info = torch.cuda.mem_get_info
real, S.free_ram_gb, torch.cuda.mem_get_info = (S.check_experts, L.HEADS, L.UNIT, S.free_ram_gb), beside(265.), lambda d: (int(31e9), int(33.67e9))
S.check_experts, L.HEADS, L.UNIT = lambda f: {**E.INDEX, "id": "large"}, 576, S.PIECE
took = []
for least, clips in ((None, 1), (4, 1), (4, 2), (2, 1)):
    f = session.Session()
    f.prepare(root, "trunk", 896, 512, 5., None, ssd_gb_s=7., levels=steps.schedule(16), device=torch.device("cpu"), ahead=False, clips=clips, min_bits=least)
    guess = E.estimate({"clip": dict(min_bits=least or "auto", clips=clips), "pc": dict(card="RTX 5090", card_free_gb=31, ram_free_gb=265, ssd_gb_s=7.)})["plan"]["kept_in_ram_gb"]
    assert abs(f.setup.stay - guess) < 1.5, (least, clips, f.setup.stay, guess)
    took.append(round(f.setup.stay))
assert 95 < took[0] < 105 and took[1] > 200 and took[1] >= took[2] > 150 and 97 < took[3] < 105, took        # at 2 bits everywhere: all experts, 96.6 GB, and nothing beyond
S.check_experts, L.HEADS, L.UNIT, S.free_ram_gb = real
torch.cuda.mem_get_info = mem_get_info
f = None
print("256 GB of RAM, experts there at 1.58, 4, 4 (two clips) and 2 bits:", took)

# what the page hears while a clip runs: every step once, divided without a rest
from engine import live
heard = []
sys.modules["server"] = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(client_id="page", last_node_id="2", send_sync=lambda name, what, to: heard.append((name, what)))))
live.EVERY, page = 0., session.Session()
torch.cuda.mem_get_info = lambda d: (int(32e9), int(34e9))               # the made-up card of the beginning again
run(page)
page.close()
del sys.modules["server"]
heard, rows = [what for name, what in heard if name == "magi2_home_live"], page.reports[-1]["rows"]
assert [(h["step"], h["part"]) for h in heard] == [(1, .5), (1, 1), (2, .5), (2, 1), (3, .5), (3, 1)], heard
assert all(min(h["seconds"]) >= 0 and h["steps"] == 3 and h["card_gb"] == [2., 34.] for h in heard)
assert all(abs(sum(h["seconds"]) - row[2]) < .1 for h, row in zip(heard[1::2], rows)), (heard, rows)
print("the page hears what every step waited for:", [h["seconds"] for h in heard[1::2]])

# more RAM than the system gives in one piece, as with a typed ram_gb far above the PC's: a message that says what to do
try:
    L.pages(1 << 50); raise SystemExit("no error")
except MemoryError as e:
    assert "Lower 'ram_gb'" in str(e)
    print(e)

# the pool: 3 GB of freed blocks are given back before the next layer could take what should stay free, and not earlier
card, S.LAYERS = [0, 0], 40
real = torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated, torch.cuda.empty_cache
torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated = lambda d: (card[0], int(25e9)), lambda d: int(20e9), lambda d: int(17e9)
torch.cuda.empty_cache = lambda: card.__setitem__(1, card[1] + 1)
spare = S.Spare("cuda", 1., 30000)
for layer, free, times in ((5, 1.8e9, 0), (5, 1.7e9, 1), (0, 2.3e9, 1), (0, 2.1e9, 2), (37, 2.1e9, 3), (20, 2.1e9, 3)):
    card[0] = int(free)
    spare(layer)
    assert card[1] == spare.times == times, (layer, free, card)
assert spare.least == int(1.7e9)
torch.cuda.memory_allocated = lambda d: int(19.9e9)                   # nothing to give back
card[0] = 0
spare(5)
assert spare.times == 3
torch.cuda.mem_get_info, torch.cuda.memory_reserved, torch.cuda.memory_allocated, torch.cuda.empty_cache = real
print("the pool is emptied in time")

# after the small steps, the full size keeps as much in RAM as the plan says, for prompts of every length. It was more by the prompt's tokens: with nothing waiting, one whole piece went back and forth for nothing
for waiting in (0, 43008, 200000):
    for ten in (False, True):
        c = types.SimpleNamespace(tokens=343755, piece=43008, waiting=waiting, device="cpu", pc=None, plan=types.SimpleNamespace(stream_int10=ten, parked=0))
        first = session._pieces_of(c)
        for prompt in (1, 150, 999, 1500):
            full, small = session._pieces_of(c, 342755 + prompt), session._pieces_of(c, 195555)
            assert first.waiting == full.waiting == waiting and full.stream_int10 == ten, (waiting, prompt, full.waiting)
            assert small.waiting == max(0, waiting - (342755 - 195555)) and small._expert_batch_tokens >= full._expert_batch_tokens
print("the full size keeps in RAM what the plan says, after small steps too")
