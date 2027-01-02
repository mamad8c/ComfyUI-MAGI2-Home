"""Fewer experts (engine/fewer.py), without a card: nobody is sent to an expert that is left out, none of them is read, all others arrive on the card byte for byte, and 'all' changes nothing."""
import os
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import estimate, fewer, loader as L, one_size, plan as P
from engine.pieces import PAGE

# ---- the choice
assert fewer.active("all") is None and fewer.part(None) == 1 and fewer.label(.75) == "75%" and fewer.count("50%") == 128
for wrong in ("1%", "150%", "most"):
    try:
        fewer.part(wrong)
        raise SystemExit(f"{wrong} was taken")
    except ValueError:
        pass
for table in (fewer.FIRST, fewer.TABLE):
    shares = fewer.shares(table)
    assert shares.shape == (3, 36, 16, 256) and (shares[1:].sum(-1) - 1).abs().max() < .01 and shares[0].sum(-1).min() > .99
shares = shares / shares.sum(-1, keepdim=True)
for choice, n, least in (("75%", 192, (.88, .96, .92)), ("50%", 128, (.66, .9, .8))):
    active = fewer.active(choice)
    assert (active.sum(-1) == n).all()
    kept = (shares * active).sum(-1).mean((1, 2)).tolist()
    assert all(a > b for a, b in zip(kept, least)), kept
stock = [[[(0, torch.arange(k % 7, 64 + k % 7)), (9, torch.arange(100, 228))], []] for k in range(576)]                 # a smaller download holds other experts: the best of those, and never one that isn't there
there = torch.zeros(576, 256, dtype=torch.bool)
for k in range(576):
    there[k, k % 7:64 + k % 7] = there[k, 100:228] = True
there = there.view(36, 16, 256)
assert torch.equal(fewer.active("75%", {"held": .75, "stock": stock}), there) and fewer.active("all", {"held": .75, "stock": stock}) is None
half = fewer.active("50%", {"held": .75, "stock": stock})
assert (half.sum(-1) == 128).all() and not (half & ~there).any() and (fewer.usual().masked_fill(~half, 9).amin(-1) >= fewer.usual().masked_fill(~there | half, -1).amax(-1)).all()
assert torch.equal(fewer.active("50%", {"held": 1., "stock": stock}), fewer.active("50%"))
for index in ({"entropack": True}, {"latentflow": 1}):
    assert fewer.fitting("50%", index)[0] == "all" and "all are used" in fewer.fitting("50%", index)[1]
memory = SimpleNamespace(before=5.)
assert "with 50% of the experts" in fewer.goes_on("50%", True) and not any((fewer.goes_on("75%", True), fewer.goes_on("all", True), fewer.goes_on("auto", True), fewer.goes_on("half", True), fewer.goes_on("50%", False)))
assert fewer.follows(memory, {}, 17) and fewer.follows(None, {0: 1, 1: 1, 2: 1}, 17) and fewer.follows(None, {15: 1, 16: 1}, 17)          # Continue Clip, also in front of a clip, and Scenes: the memory, or seconds of it
assert not any(fewer.follows(*x, 17) for x in ((None, {0: 1}), (None, {0: 1, 16: 1}), (SimpleNamespace(videos=[1]), {}), (None, None), (None, dict.fromkeys(range(17)))))              # pictures, a reference, New Sound
assert fewer.fitting("50%", {"bits": 1.58}) == ("50%", "") and fewer.fitting("all", {"entropack": True}) == ("all", "")

# ---- the router: the 8 best of score + bias
torch.manual_seed(7)
bias, score, active = torch.randn(4096) * .2, torch.sigmoid(torch.randn(16, 64, 256)), fewer.active("50%")
assert fewer.masked(bias, 2, None) is bias
taken = (score + fewer.masked(bias, 20, active).view(16, 1, 256)).topk(8).indices
right = (score + bias.view(16, 1, 256)).masked_fill(~active[18][:, None], -1e30).topk(8).indices
assert torch.equal(taken, right)

# ---- auto: a short shot counts as much as a long one
assert [fewer.stretches(s) for s in (.5, 2., 5., 30.)] == [1, 1, 2, 15]
src, rows, sizes = torch.randn(700, 16, 512), torch.randn(4096, 512), (600, 70, 30)
for look in (fewer.LOOK, 64):                                                                      # 64: only some of the tokens are asked
    with patch.multiple(fewer, LOOK=look, LEAST_LOOK=look // 4):
        ask = lambda a=0, b=700, **k: fewer.wanted(src[a:b], rows, bias, 1., sizes, a, **k)
        whole, split = ask(), ask(parts=6)
        assert whole.shape == (16, 3, 256) and split.shape == (16, 8, 256) and torch.equal(split[:, 6:], whole[:, 1:])
        assert look == 64 or torch.equal(split[:, :6].sum(1), whole[:, 0])
        for n in (1, 6):
            pieces = sum(ask(a, b, parts=n) for a, b in ((0, 130), (130, 455), (455, 650), (650, 700)))
            assert (pieces - ask(parts=n)).abs().max() <= 1                                             # a clip in pieces. 1 of 1,048,576: some processors round a matrix product differently for another number of rows
film = torch.ones(1, 16, 17, 256)                                                                   # 30 seconds: 15 stretches, sound, text
film[..., :128] += 1
film[:, :, 7, :128], film[:, :, 7, 200:220] = 1, 10                                                 # one shot of 2 seconds needs 20 other experts
film /= film.sum(-1, keepdim=True)
as_one = torch.cat((film[:, :, :15].sum(2, keepdim=True), film[:, :, 15:]), 2)
assert fewer.own(film, 128)[0][:, 200:220].all() and not fewer.own(as_one, 128)[0][:, 200:220].any()
assert (fewer.own(film, 128)[0].sum(-1) == 128).all()

# ---- our own weights in 1, 2 and 4 bits
index = {"folder": None, "levels": {"1": [0], "2": [1], "4": [1, 2]}, "error": {}}
error, weight = torch.tensor([[.28] * 576, [.115] * 576, [.04] * 576]), torch.ones(36, 3)


def layered(active, levels=((0,), (1,), (1, 2)), bits=(1., 2., 4.)):
    plan = L.Plan(list(bits), error[-len(bits):], weight, [2.2], active=active)
    plan.score = torch.rand(36, 16, 256, dtype=torch.float64, generator=torch.Generator().manual_seed(3)) * (1 if active is None else active)
    plan.solve(2.2, 0)
    one = object.__new__(L.Loader)
    one.plan, one.sizes, one.units_of, one.N, one.levels = plan, [L.UNIT, 2 * L.UNIT, 2 * L.UNIT], [1, 2, 2], 576, list(levels)
    one.uses = L.np.array([[p in level for p in range(3)] for level in one.levels])
    return one, plan


one, plan = layered(None)
need, level = one._need(5)
assert need.sum() == sum(len(one.levels[i]) for i in level.tolist())
for active in (fewer.active("75%"), fewer.active("50%")):
    one, plan = layered(active)
    need, level = one._need(5)
    assert L.np.array_equal(need.reshape(3, 256).any(0), active[0, 5].numpy())
    plan.end()
    assert abs(plan.means[-1] - 2.2) < .02, plan.means                                        # the mean of those that are used
    assert plan.part == active.double().mean().item()
    margins = plan.margins(0)
    assert (margins[~active[0]] == -1e9).all() and (margins[active[0]] > -1e8).all()

# ---- a clip that chooses its own in every step
done = SimpleNamespace(synchronize=lambda: None)
wants = [(torch.rand(36, 2, 16, 3, 256, generator=torch.Generator().manual_seed(i)) ** 8 * 1e6).long() for i in range(4)]            # two clips
best = [torch.stack([fewer.own(w[i], 128)[0] for i in range(36)]) for w in wants]
router, listed = torch.zeros(4096), fewer.keep(fewer.usual(fewer.FIRST), 128)
with patch.object(L.torch.cuda, "current_stream", lambda *_: SimpleNamespace(record_event=lambda: done)):
    def steps(plan, first, count, begun=0):
        """The steps `first`.. of the clip; the plan calls them 0, 1, ... begun: how many this plan has done."""
        for r in range(count):
            plan.begin(begun + r)
            for i in range(36):
                plan.layer(i)                                                                       # the reader
                b = plan.bias(i, router)                                                            # then the model
                n = first + r
                used = torch.ones(16, 256, dtype=torch.bool) if n < plan.full else best[n - 1][i] if n else listed[i]
                assert torch.equal(plan.active[i], used) and (b is router if n == 0 and plan.full else torch.equal(b.view(16, 256) == 0, used)), (first, r, i)
                plan.want(i, wants[first + r][i])
                assert torch.equal(plan.active[i], used)                                            # the next choice waits for the next step
                if plan.learns:
                    plan.saw(i, wants[first + r][i].sum(0) * used[:, None])
            plan.end()
    kept = list(wants), list(best)
    for full, bits in ((n, b) for n in (0, 1, 2) for b in ([1.58], [1., 2., 4.])):                # 0: half. 2: auto. 1: half, with references or given pictures
        wants[:], best[:] = kept
        new = lambda n: L.Plan(bits, error[:len(bits)], weight, [1.58] * n, own=128, full=full)
        with patch.object(L.Plan, "learn", lambda self, i: (self.chosen(i), self.coming.pop(i))):
            plan = new(4)
            steps(plan, 0, 2)
            steps(plan.again(1), 1, 3)                                                              # broken off in the second step
            steps(plan, 2, 1, begun=2)
            steps(plan.again(2), 2, 2)                                                              # and in the third
            steps(plan, 3, 1, begun=3)
            small = new(2)
            steps(small, 0, 2)
            later = new(2).after(small)                                                             # after the small steps
            steps(later, 2, 1)
            steps(later.again(0), 2, 2)
        plan, wants[1], wants[2], best[1], best[2] = new(3), wants[0], wants[0], best[0], best[0]    # and with what the experts did
        steps(plan, 0, 3)
        if plan.learns:
            assert abs(plan.means[-1] - 1.58) < (.05 if full else .1), (full, plan.means)                 # half: the last layers' experts of the first step, here a list that has nothing to do with these clips, still count in the third
            assert plan.level.shape == (36, 16, 256)
        waiting = new(2)                                                                            # the reader is ahead: it waits for the layer
        waiting.begin(0)
        waiting.step = 1
        t = threading.Thread(target=waiting._wait_own, args=(3,), daemon=True)
        t.start(); t.join(.05); assert t.is_alive()
        waiting.want(3, wants[0][3]); t.join(5); assert not t.is_alive()
assert fewer.per_step("auto", 4) == [1.] * fewer.FULL + [.5] * (4 - fewer.FULL) and fewer.per_step("auto", 1) == [1.]
assert fewer.per_step("half", 3) == [.5] * 3 and fewer.per_step("half", 3, 1000) == [1., .5, .5] and fewer.per_step("75%", 2, 1000) == [.75] * 2 and fewer.shared("half") == fewer.shared("auto") == "75%"
planned = lambda **k: fewer.planned(SimpleNamespace(**k))
assert planned(keep_experts="half") == dict(own=128, full=0) and planned(keep_experts="half", given=True) == dict(own=128, full=1) and planned(keep_experts="auto", given=True) == dict(own=128, full=2)
assert planned(keep_experts="all", active=None) == {} and planned(keep_experts="50%", active=5) == dict(active=5) and fewer.active("half") is None and fewer.fitting("half", {"entropack": True})[0] == "all"

# ---- weights of one size: a file as those of Alisson, two layers with small pieces, read as the loader reads
ROOM = tempfile.TemporaryDirectory()
path = os.path.join(ROOM.name, "weights")
each = [PAGE * 18, PAGE * 5, 512, PAGE * 20, 256]                                      # bytes per expert: codes, scales, rows; codes, rows
data = torch.randint(0, 256, (sum(each) * 256 * 4 + 5000,), dtype=torch.uint8)
data.numpy().tofile(path)
segments, at = [], 1234
for k in range(4):
    places = []
    for n in each:
        places.append((at, n * 256))
        at += n * 256
    segments.append(one_size._segments(places))
card_size = max(-(-(s[-1][4] + s[-1][5]) // 256) * 256 for s in segments)
slot = -(-max(card_size, max(s[-1][1] + s[-1][3] for s in segments)) // L.UNIT) * L.UNIT


class Ring:
    def __init__(self):
        self.data, self.at = torch.zeros(4 * slot, dtype=torch.uint8), 0

    def take(self, n):
        return 0, 0


def new(ram, card_heads=0):
    o = object.__new__(one_size.OneSizeLoader)
    o.index = {"segments": segments, "ram_sizes": [s[-1][1] + s[-1][3] for s in segments], "card_sizes": [card_size] * 4, "slots": [slot] * 4, "bits": 2., "files": [path]}
    o.N, o.slot_bytes, o.regions, o.shared_for, o.stopping, o.lost, o.unused = 4, slot, {}, None, False, 0, 0
    o.arena, o.card_start, o.card_bytes, o.ring = torch.zeros(ram // PAGE * PAGE, dtype=torch.uint8), slot, card_heads * card_size, Ring()
    o._memory = lambda n: torch.zeros(n, dtype=torch.uint8)
    o._file_tails()
    o.card = torch.zeros(slot + 4 * card_size, dtype=torch.uint8)
    return o


def step(o, active, part=None, own=None, worth={}):
    """One step as the reader's and the loader's threads do it. Returns the bytes read; checks what lies on the card."""
    o.plan, total = SimpleNamespace(active=active, part=part if part is not None else 1. if active is None else active.double().mean().item(), begin=lambda r: None, layer=lambda i: None, end=lambda: None, own=own, worth=worth, budget=[2.] * 4), 0
    for k in range(4):
        o.card[:slot] = 0
        o.ring.data.zero_()
        _, _, reads, copies, region, _ = o._request(0, k)
        with open(path, "rb") as f:
            for a, n, to in reads:
                assert a % PAGE == 0 and to % PAGE == (o.ring.data.data_ptr() if 0 <= to - o.ring.data.data_ptr() < len(o.ring.data) else o.arena.data_ptr()) % PAGE
                f.seek(a)
                got = f.read(n)
                assert len(got) == n
                one_size.ctypes.memmove(to, got, n)
                total += n
        for source, a, n, to in copies:
            o.card[to:to + n] = source[a:a + n]
        begin = region.start if region and region.on_card else 0
        for at, _, skip, _, card, size in segments[k]:
            here, want = o.card[begin + card:begin + card + size].view(256, -1), data[at + skip:at + skip + size].view(256, -1)
            some = torch.ones(256, dtype=torch.bool) if active is None else active[0, k]
            assert torch.equal(here[some], want[some]), (k, card)
        if region:
            region.idle.set()
    return total


whole = sum(s[-1][1] + s[-1][3] for s in segments)
mask = lambda n, seed: fewer.keep(torch.rand(1, 16, 256, generator=torch.Generator().manual_seed(seed)), n)
smaller = lambda m, n, seed: fewer.keep(torch.rand(1, 16, 256, generator=torch.Generator().manual_seed(seed)) + m, n)
o = None
for ram, card_heads in ((0, 0), (whole // 3, 0), (whole // 3, 1), (2 * whole, 0), (0, 4)):
    del o
    o = new(ram, card_heads)
    first, second = step(o, None), step(o, None)
    assert first == whole and abs(second - max(0, whole - len(o.arena) - card_heads * card_size)) < whole // 20, (ram, card_heads, second)
    assert abs(whole - o.there_gb * 1e9 - second) < whole // 20, (ram, card_heads, o.there_gb)           # what the next clip's time counts as read
    most = mask(192, 1)
    a, b = step(o, most), step(o, most)
    size = sum(o._length(k) for k in range(4))
    assert size < .8 * whole and b <= max(0, size - len(o.arena)) + whole // 50, (size / whole, b / whole)                # the RAM is full of what is used
    half = smaller(most, 128, 2)
    c = step(o, half, .75)                                                                      # as when a clip chooses its own after the first step: what stays moves together
    d = step(o, half, .75)
    size = sum(o._length(k) for k in range(4))
    assert size < .57 * whole and d <= c <= size, (c / whole, size / whole)
    if ram == whole // 3 and not card_heads:
        assert c < size - .6 * len(o.arena), (c / whole, size / whole)                          # and is not read again: two thirds of what lay there
    other = mask(192, 5)
    step(o, other), step(o, None), step(o, None)
every, half = torch.ones(1, 16, 256, dtype=torch.bool), mask(128, 7)
o = new(2 * whole)
assert [step(o, m, 1., 128) for m in (every, half, half, every)] == [whole, 0, 0, 0]              # enough RAM for all: nothing is thrown away, for the next clip
for ram in (0, whole // 3, whole // 2, whole * 3 // 4):
    o, score = new(ram), torch.rand(1, 16, 256)
    if not ram:
        o.arena = None                                                                         # the PC refused this RAM, see Loader._cache()
    read = [step(o, m, 1., 128, {0: score[0]}) for m in (every, half, half)]
    assert read[1] < .57 * whole and read[2] <= max(0, .54 * whole - ram) + .12 * whole, (ram / whole, [x / whole for x in read])
    turns = [step(o, m, 1., 128, {0: score[0]}) for m in (smaller(half * .8, 128, 9), smaller(half * .5, 128, 10), every, half)]            # other experts in every step
    step(o, None); step(o, half, .5); step(o, every, 1., 128)                                   # clips with other choices between them
print("experts of its own in every step: what stays in RAM is not read again")
o, score = new(whole // 2), torch.rand(1, 16, 256)
step(o, every, 1., 128, {0: score[0]})
for m in (half, smaller(half * .8, 128, 9), every, half):                                       # Stop while the reader waits for room in the ring: what it had planned was never read
    o.plan.active, o.stopping = m, True
    assert [o._request(0, k) for k in range(4)] == [None] * 4
    o.stopping = False
    step(o, m, 1., 128, {0: score[0]})
print("stopped while the ring was full: the next clip gets the right experts")
print("weights of one size: every expert that is used arrives, in any order of choices")

# ---- time
pc = P.pc_of(24., 24., 32., 3., [500_000_000] * 40, {"side_bytes": 3_600_000, "pieces": [L.UNIT], "levels": {"1": [0], "2": [1], "4": [1, 2]}})
t = [P.seconds(P.clip_of(7600, [1.58], keep_experts=x), pc, P.Plan(share_gb=0., stay_gb=0.)) for x in (1., .75, .5)]
assert abs(t[1] / t[0] - .75) < .01 and abs(t[2] / t[0] - .5) < .01
assert estimate.reads([1.58] * 3, 10., 5., 0., whole=100.) == [(100., 100.), (85., 100.), (85., 100.)]
assert estimate.reads([1.58] * 3, 10., 5., 0., whole=100., parts=[.5] * 3) == [(50., 50.), (37.5, 50.), (37.5, 50.)]
a, b = estimate.reads([1., 1.58, 1.58], 10., 5., 0.), estimate.reads([1., 1.58, 1.58], 10., 5., 0., parts=[.5] * 3)
assert all(y[0] < .5 * x[0] and abs(y[1] - x[1] / 2) < 1e-9 for x, y in zip(a[1:], b[1:]))
clip = dict(width=640, height=368, seconds=3., steps=8, weights="qtip15")
here = dict(card="RTX 4070", ram_free_gb=26, ssd_gb_s=3.)
s = [estimate.estimate({"clip": {**clip, "keep_experts": x}, "pc": here}) for x in ("all", "75%", "50%")]
print("a PC with 32 GB of RAM:", [x.get("total_s") for x in s])
assert s[0]["total_s"] > s[1]["total_s"] > s[2]["total_s"]
auto = lambda ram: [round(x[0], 1) for x in estimate.reads([1.58] * 3, ram, 5., 0., whole=100., parts=[1., .5, .5])]
print("auto reads, of 100 GB, with 10, 45, 57 GB of RAM and with all:", auto(10.), auto(45.), auto(57.), auto(100.))
assert auto(10.) == [100., 43.4, 41.8] and all(a > b for x, y in ((10., 45.), (45., 57.), (57., 100.)) for a, b in zip(auto(x)[1:], auto(y)[1:])) and auto(100.)[1:] == [0., 0.]
own, half = (estimate.estimate({"clip": {**clip, "keep_experts": x}, "pc": here})["total_s"] for x in ("auto", "half"))
print("auto:", own, "half:", half)
assert s[2]["total_s"] < half < own < s[0]["total_s"]
assert estimate.reads([8.] * 3, 64., 0., 0., whole=467., parts=[.5] * 3, anew=True)[0] == (233.5, 233.5) and all(160 < gb < 205 for gb, _ in estimate.reads([8.] * 3, 64., 0., 0., whole=467., parts=[.5] * 3, anew=True)[1:])      # measured: 184 and 174
pc = SimpleNamespace(card="RTX PRO 6000", disk=7., link=25., beside=1.3)                          # the time by calculation: with many experts on the card, less than nothing had to be copied there
for n in (1., .75, .5):
    p = SimpleNamespace(bits=[1.58] * 3, stay=10., share=70., whole=113., away_gb=0., parts=[1., n, n])
    rounds = estimate._rounds(pc, p, [5.] * 3, 0., False)
    assert all(link >= 0 and card >= 5. for _, _, card, link, _ in rounds) and abs(rounds[1][3] - n * (113 - 70) / 25) < 1e-6, (n, rounds)
print("fewer experts: all good")
