"""Double pictures at a hard cut go, everything else stays. python tests/test_cuts.py, needs neither ComfyUI nor a card"""
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("cuts", Path(__file__).resolve().parents[1] / "engine" / "cuts.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
H, W = 180, 320
y, x = np.mgrid[:H, :W].astype("f4")


def shot(seed, count, speed=1.5, start=0):
    """A moving scene: soft shapes on a ground, whole numbers with 8 bits."""
    r = np.random.default_rng(seed)
    ground = [r.random(3) for _ in range(2)]
    things = [(r.uniform(0, W), r.uniform(0, H), r.uniform(12, 45), r.random(3), r.uniform(-1, 1, 2)) for _ in range(14)]
    out = []
    for t in range(start, start + count):
        p = ground[0] + (ground[1] - ground[0]) * (y / H)[..., None]
        for cx, cy, size, colour, way in things:
            m = 1 / (1 + np.exp((np.hypot(x - cx - way[0] * speed * t, y - cy - way[1] * speed * t) - size) / 1.5))[..., None]
            p = p * (1 - m) + colour * m
        out.append(p)
    return np.stack(out)


eight = lambda p: np.rint(np.clip(p, 0, 1) * 255).astype("u1")


def both(clip, long=0):
    """In one piece and in groups of 1, 4, 4 … -> the pictures and how many cuts."""
    whole, count, found = clip.copy(), None, []
    count = C.clean(whole, long)
    groups = (g for g in np.split(clip, range(1, len(clip), 4)))
    parts = np.concatenate(list(C.stream(groups, found.append, long)))
    assert np.array_equal(parts, whole) and found == [count]
    return whole, count


def mixed(a, b, weights):
    """Shot a, pictures with so much of b, shot b."""
    n = len(weights)
    middle = [a[len(a) - n + i] * (1 - w) + b[i] * w for i, w in enumerate(weights)]
    return eight(np.concatenate([a[:len(a) - n], np.stack(middle), b[n:]]) if n else np.concatenate([a, b])), len(a) - n


for seed in range(6):
    a, b = shot(seed, 14), shot(seed + 100, 14)
    for weights in ((.35,), (.5,), (.25, .65), (.2, .5, .8), (.8,), (.2, .3, .55, .75), (.1, .2, .4, .6, .85), (.2, .3, .6, .7, .75, .8), tuple(np.linspace(0, 1, 9)[1:-1])):
        clip, at = mixed(a, b, weights)
        new, count = both(clip)
        n = len(weights)
        assert count == 1, (seed, weights, count)
        shown = [next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new]
        assert not set(shown) & set(range(at, at + n)) and shown == sorted(shown), (seed, weights, shown)                    # clean pictures only, none backwards
        assert at + n // 2 == sum(j < at for j in shown) and shown[at + n // 2 - 1] == at - 1 and shown[at + n // 2] == at + n, (seed, weights, shown)
        assert max(shown.count(j) for j in shown) <= 2 and shown[:at - n] == list(range(at - n)) and shown[at + 2 * n + 1:] == list(range(at + 2 * n + 1, len(clip))), (seed, weights, shown)      # nothing stands still, and further away all stays
    stays = {"a clean cut": mixed(a, b, ())[0], "a dissolve": mixed(a, b, np.linspace(0, 1, 14)[1:-1])[0], "a short dissolve": mixed(a, b, np.linspace(0, 1, 10)[1:-1])[0], "one shot": eight(shot(seed, 24)), "fast": eight(shot(seed, 24, 25)),
             "very fast": eight(shot(seed, 24, 70)), "a flash": eight(np.concatenate([a[:7], a[7:8] * .3 + .7, a[8:9] * .6 + .4, a[9:]])), "one strange picture": eight(np.concatenate([a[:7], b[:1], a[8:]])),
             "one picture mixed with another shot": eight(np.concatenate([a[:7], a[7:8] * .5 + b[7:8] * .5, a[8:]])), "black before": eight(np.concatenate([a * 0, b * .5, b])), "noise": np.random.default_rng(seed).integers(0, 256, (12, H, W, 3), "u1"),
             "to black": eight(np.concatenate([a, a[-1:] * .66, a[-1:] * .33, a * 0])), "very short": eight(a[:3]), "still": np.repeat(eight(a[:1]), 12, 0),
             "blur": eight(np.concatenate([shot(seed, 6), np.stack([shot(seed, 12, 12, 4 + t).mean(0) for t in range(3)]), shot(seed, 6, 12, 18)]))}
    for name, clip in stays.items():
        new, count = both(clip)
        assert count == 0 and np.array_equal(new, clip), (seed, name, count)
# shots that move: their own pictures soon look less alike, and the double ones fit less well
for seed in range(6):
    a, b = shot(seed, 20, 5), shot(seed + 100, 20, 5)
    for weights in ((.3, .6), (.1, .25, .5, .75, .9), (.1, .2, .35, .55, .75, .9)):
        clip, at = mixed(a, b, weights)
        new, count = both(clip)
        shown = [next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new]
        clear = {at + i for i, w in enumerate(weights) if .25 < w < .75}                 # a faint rest may stay
        assert count == 1 and not set(shown) & clear and shown == sorted(shown), (seed, weights, count, shown)
# after the change, the old shot still shows faintly and then ends at once. Or the new one shows too early
for seed in range(3):
    a, b = shot(seed, 24), shot(seed + 100, 40)
    for weights, rest in (((.5,), (.88,) * 4), ((.3, .6), (.88, .89, .9, .91, .92)), ((), (.9,) * 6), ((.25, .65), (.85, .86, .87, .88) + (.94,) * 4), ((.2, .4, .6), (.9,) * 11)):
        clip, at = mixed(a, b, weights + rest)
        new, count = both(clip)
        shown = [next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new]
        assert count == 1 and not set(shown) & set(range(at, at + len(weights + rest))) and shown == sorted(shown), (seed, weights, rest, count, shown)
    clip, at = mixed(a, b, (.1,) * 4 + (.4, .7))
    new, count = both(clip)
    shown = [next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new]
    assert count == 1 and not set(shown) & set(range(at, at + 6)) and shown == sorted(shown), (seed, count, shown)
# something large and fast in front of a place that stays: no change of the shot, however much it looks like one
for seed in range(3):
    r = np.random.default_rng(seed)
    wall = shot(seed + 200, 1)[0] * .7 + .3 * np.repeat(np.repeat(r.random((18, 32, 3)), 10, 0), 10, 1)
    for speed in (6, 10, 16, 24):
        film = []
        for t in range(30):
            m = 1 / (1 + np.exp((np.hypot((x - W / 2) / 1.3, y - (H * 1.1 - speed * max(0, t - 8))) - H * .42) / 2))[..., None]
            film.append(wall * (1 - m) + np.array([.95, .8, .1]) * m)
        film = eight(np.stack(film))
        new, count = both(film)
        assert count == 0 and np.array_equal(new, film), (seed, speed, count)
# two changes with a short shot between them: neither takes pictures of the other
a, b, c = shot(1, 16), shot(101, 11), shot(201, 16)
one, first = mixed(a, b, (.3, .7))
short, second = mixed(b[2:], c, (.3, .7))
film = np.concatenate([one[:first + 2], short])
new, count = both(film)
second += first + 2
shown = [next(j for j in range(len(film)) if np.array_equal(p, film[j])) for p in new]
assert count == 2 and shown == sorted(shown) and not set(shown) & {first, first + 1, second, second + 1}, (count, shown)
# a new part that was made to go on after a clip, but begins with another shot
for seed in range(6):
    a, b = shot(seed, 14), shot(seed + 100, 30)
    old, r = eight(a[-2:]), np.random.default_rng(seed)
    assert C.another_shot(old, eight(b)) == 0 and C.another_shot(old[:0], eight(b)) is None and C.another_shot(old, eight(b[:1])) is None, seed
    spots = np.zeros((H, W), bool)
    while spots.mean() < .12:
        spots |= np.hypot(x - r.uniform(0, W), y - r.uniform(0, H)) < r.uniform(10, 30)
    for n in (4, 8):                                                  # pieces of the old one in one or two latent frames
        torn = b.copy()
        torn[:n] = np.where(spots[..., None], a[-1], b[:n])
        assert C.another_shot(old, eight(torn)) == n, (seed, n, C.another_shot(old, eight(torn)))
    torn = np.where(spots[..., None], a[-1], b)
    torn[8:] = b[8:]
    assert C.another_shot(old, eight(torn), 8) == 8, seed                # twice the frames per second
    for weights in ((.4,), (.3, .7), (.2, .4, .6, .8)):                   # both over each other
        double = b.copy()
        for i, w in enumerate(weights):
            double[i] = a[-1] * (1 - w) + b[i] * w
        assert C.another_shot(old, eight(double)) == len(weights), (seed, weights, C.another_shot(old, eight(double)))
    for speed in (0, 1.5, 12, 30, 70):                                   # the same shot goes on
        one = eight(shot(seed, 30, speed))
        assert C.another_shot(one[:2], one[2:]) is None, (seed, speed)
    one = shot(seed, 30)
    one[2:] = one[2:] * .8 + .1                                      # in other light
    assert C.another_shot(eight(one[:2]), eight(one[2:])) is None, seed
# the new shot shines through faintly long before the cut: all of it goes, and in groups no picture is asked for that was given out already
for speed, weights in ((0, (.08,) * 5 + (.3, .45, .7)), (1.5, (.1,) * 8)):
    clip, at = mixed(shot(0, 61 if speed == 0 else 60, speed), shot(100, 40, speed), weights)
    new, count = both(clip)
    shown = {next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new}
    assert count == 1 and not shown & set(range(at, at + len(weights))), (speed, count, shown)
# crossfades that nobody asked for: they go only if the caller says up to which length. At 12.5 and at 25 pictures per second
assert C.longest(12.5) == 14 and C.longest(25) == 28 and C.longest(1) == 14
ways = {"even": lambda t: t, "soft": lambda t: t * t * (3 - 2 * t), "in latent frames": lambda t: np.repeat(t.reshape(-1, 4).mean(1), 4), "half and half": lambda t: np.linspace(.38, .5, len(t)),
        "with a jump": lambda t: np.array((.1, .2, .5, .55, .6, .65, .7, .75, .8, .9))}
for seed, speed in ((0, 1.5), (1, 1.5), (2, 0)):
    a, b = shot(seed, 40, speed), shot(seed + 100, 40, speed)
    for way, n, long in (("even", 8, 14), ("even", 12, 14), ("even", 20, 28), ("soft", 12, 14), ("in latent frames", 8, 14), ("in latent frames", 12, 14), ("half and half", 9, 14), ("with a jump", 10, 14)):
        weights = ways[way](np.linspace(0, 1, n + 2)[1:-1])
        clip, at = mixed(a, b, weights)
        new, count = both(clip, long)
        shown = [next(j for j in range(len(clip)) if np.array_equal(p, clip[j])) for p in new] if speed else []
        faint = .15 if n == 20 else .08                       # so faint, the other shot can hardly be seen
        gone = set(range(len(clip))) - set(shown)
        assert count == 1 and shown == sorted(shown) and (not speed or {at + i for i, w in enumerate(weights) if faint < w < 1 - faint} <= gone), (seed, way, n, count, shown)
        if speed:
            assert max(shown.count(j) for j in shown) <= 2 and len(gone - set(range(at, at + n))) <= 3, (seed, way, n, at, shown)        # nothing stands still, and hardly a clean picture is lost
    wipe = np.concatenate([a[:30], a[30:]])
    for t in range(10):
        wipe[30 + t, :, :32 * (t + 1)] = b[t, :, :32 * (t + 1)]
    flash = a.copy()
    flash[20:24] += (1 - flash[20:24]) * np.array([.3, .8, .5, .2])[:, None, None, None]
    for name, clip in {"a longer one": mixed(a, b, np.linspace(0, 1, 24)[1:-1])[0], "a wipe": eight(np.concatenate([wipe, b[10:]])), "a flash": eight(flash), "a fast shot": eight(shot(seed, 60, 12)), "a very fast one": eight(shot(seed, 60, 40)),
                       "to black": eight(np.concatenate([a, a[-1:] * np.linspace(1, 0, 12)[:, None, None, None], a * 0])), "less light": eight(a * np.interp(np.arange(40), (12, 20, 26, 32), (1, .25, .25, 1))[:, None, None, None])}.items():
        new, count = both(clip, 14)
        assert count == 0 and np.array_equal(new, clip), (seed, name, count)
# who asks for a crossfade gets it
for text in ("The shot dissolves into the garden.", "Slow cross-fade to the sea", "No music, a crossfade to the kitchen", "not a cut but a dissolve", "She fades into the crowd", "fundido encadenado al jardín", "un fondu enchaîné vers la mer", "dissolvenza incrociata",
             "uma fusão lenta", "медленный наплыв", "zincirleme geçiş", "ディゾルブで庭へ", "정원으로 디졸브", "叠化到花园", "疊化到花園"):
    assert C.asked(text), text
for text in ("SHOT 2: Olga cuts the cake.", "No dissolves.", "hard cuts, no crossfades", "without dissolves or fades", "sin fundidos", "sans fondu", "senza dissolvenze", "sem fusões", "без наплывов", "ディゾルブなし", "디졸브 없이", "不要叠化", "The light fades.", ""):
    assert not C.asked(text), text
graph = {"1": {"class_type": "MAGI2HomeTextEncode", "inputs": {"prompt": "It dissolves into a garden."}}, "2": {"class_type": "S", "inputs": {"positive": ["1", 0], "seed": 1}}, "3": {"class_type": "S", "inputs": {"negative": ["1", 0], "seed": 1}},
         "4": {"class_type": "D", "inputs": {"samples": ["2", 0]}}, "5": {"class_type": "D", "inputs": {"samples": ["3", 0]}}}
assert C.wanted(graph, "4") and not C.wanted(graph, 5) and not C.wanted(None, None) and not C.wanted(graph, "9")
# several cuts, and 16 bits
a, b, c = shot(1, 12), shot(101, 12), shot(201, 12)
one, two = mixed(a, b, (.4,))[0], mixed(b, c, (.3, .7))[0]
film = np.concatenate([one[:18], two[6:]])
assert both(film)[1] == 2
deep = film.astype("<u2") * 257
assert np.array_equal(both(deep)[0], both(film)[0].astype("<u2") * 257)
large = np.repeat(film[:1], 1, 0).repeat(4, 1).repeat(4, 2)[0]
start = time.time()
for _ in range(20): C.small(large)
print(f"{(time.time() - start) / 20 * 1000:.1f} ms per picture at 1280 x 720")
try:
    import torch
    x = torch.from_numpy(film).float() / 255
    assert C.clean(x) == 2 and torch.equal(x, torch.from_numpy(both(film)[0]).float() / 255)
    big = torch.from_numpy(large).float() / 255
    start = time.time()
    for _ in range(20): C.small(big)
    print(f"{(time.time() - start) / 20 * 1000:.1f} ms as a tensor")
except ImportError:
    pass
print("double pictures at hard cuts are gone, the rest stays bit for bit")
