"""Pictures and films with a side longer than 2,048 pixels: the slow waves of their places run slower, so nothing comes twice. Everything smaller stays bit for bit as it was. python tests/test_wide.py"""
import importlib.util, os, types

import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("layout", os.path.join(here, "engine", "layout.py"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
TEXT, SOUND = 7, 5


def places(grid, on=True, refs=None):
    os.environ["MAGI2_WIDE"] = "1" if on else "0"
    try:
        return L.rope(grid, SOUND, TEXT, "cpu", refs=refs)
    finally:
        del os.environ["MAGI2_WIDE"]


def refs(images=(), videos=(), before=None):
    return types.SimpleNamespace(images=[torch.zeros(48, 1, *x) for x in images], videos=[torch.zeros(48, *x) for x in videos], video_fps=[12.5] * len(videos), audios=[], audio_parents=[], before=before)


waves = lambda axis, some=range(12): [12 * axis + w for w in some] + [48 + 12 * axis + w for w in some]     # the sines and the cosines of one axis: 0 order, 1 time, 2 height, 3 width

for grid in ((1, 64, 64), (4, 32, 56), (2, 68, 120), (2, 120, 68), (1, 128, 128), (16, 1, 1)):        # up to 2,048 pixels on a side: as before
    assert torch.equal(places(grid), places(grid, False)), grid

for H, W in ((153, 102), (135, 240), (256, 256), (180, 180), (129, 40)):
    grid, n = (2, H, W), 2 * H * W
    new, old = places(grid), places(grid, False)
    assert torch.equal(new[:, waves(0) + waves(1)], old[:, waves(0) + waves(1)]) and torch.equal(new[n:], old[n:]), "order, time, sound and text stay"
    assert torch.equal(new[:, waves(2, range(3)) + waves(3, range(3))], old[:, waves(2, range(3)) + waves(3, range(3))]), "the three fastest waves stay"
    share, learned = (L.TOLD - 1) / (max(H, W) - 1), 10000. ** (-torch.arange(12) / 12)
    for axis, size in ((2, H), (3, W)):                              # the last row and column: each wave as far as planned
        far = (size - 1) / 2 * learned * share ** torch.tensor(L.SLOWER)
        assert torch.allclose(new[n - 1, waves(axis)], torch.cat([far.sin(), far.cos()]), atol=1e-4), (H, W, axis)


def alike(grid, on=True, apart=20):
    """How much two places that are so many rows apart look alike in the first five waves, at most: 1 is the same place"""
    rows = places((1, *grid, 2), on)[:grid[0] * 2:2, waves(2, range(5))]
    return max(float((rows[:-d] * rows[d:]).sum(1).max() / 5) for d in range(apart, grid[0]))


# What came twice in the pictures of our tests lay where this measure has its peak. Learned: 0.46. As it was: 0.77 in every picture over 1,920 pixels, 120 tokens apart
assert alike([118], False) < .5 and alike([240], False) > .75
assert all(alike([H]) < .7 for H in range(140, 257, 4)), [round(alike([H]), 2) for H in range(140, 257, 4)]

# The clip before a continued one lies on the same places as the clip itself, whatever its own size. Other references keep theirs, if they aren't too large themselves
grid = (2, 136, 240)
rows = places(grid, refs=refs(images=[(64, 64), (200, 200)], videos=[(3, 68, 120)], before=1.))
n, a, b = 2 * 136 * 240, 64 * 64, 200 * 200
clip, one, two, past = rows[:n].view(2, 136, 240, 96), rows[n:n + a], rows[n + a:n + a + b], rows[n + a + b:n + a + b + 3 * 68 * 120].view(3, 68, 120, 96)
plain = places((2, 8, 8), False, refs(images=[(64, 64), (200, 200)]))[2 * 64:]
assert torch.equal(one[:, waves(2) + waves(3)], plain[:a, waves(2) + waves(3)]) and not torch.equal(two[:, waves(2)], plain[a:a + b, waves(2)])
assert torch.allclose(past[0, 0, 0][waves(3)], clip[0, 0, 0][waves(3)], atol=1e-4) and torch.allclose(past[0, -1, -1][waves(2)], clip[0, -1, -1][waves(2)], atol=1e-4), "corner on corner"
print("wide pictures ok")
