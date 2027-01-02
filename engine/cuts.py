"""Hard cuts without double pictures. The Wan VAE keeps four pictures in one latent frame. Where a cut falls beside or into such a group, up to seven pictures show both shots over each other.
They are found on small copies: each is a sum of the last picture before and the first one after, and those two have nothing in common. Beside them, the other shot can still show faintly for a few latent frames and then end at once: those pictures go too.
The clean pictures beside them take their place: up to the change and after it, the movement runs a third slower instead of standing still.
A crossfade that nobody asked for goes in the same way, see Cuts._crossfade() and wanted(). Movement, flashes, wipes, blur and longer dissolves don't fit this, and stay. When in doubt, nothing is changed."""
import re

import numpy as np

MOST = 7                                                          # pictures that show both shots: two latent frames, without the clean one
EDGE, FAR = 2, 4                                                  # clean pictures that may lie between them and the two to compare with, and how far a shot's own movement is measured
CLEAR, FAINT = .2, (.5, 1.36)                                                        # so much of the weaker shot must be in one picture at least, and so much of the contrast that a sum loses must be gone there. Blur loses more
STAYS, CALM = .12, .8                                             # more of the picture stays where it is: no change of the shot. Two pictures of one shot are at least so alike, if it doesn't move too fast
REST, WEAK = 12, .04                                              # in so many pictures beside a change the other shot is looked for, if at least so much of it goes away at once
FADE, LONG = 1.1, 14                                              # seconds that a crossfade takes at most, and at least so many pictures are looked at for one
LIKE, TRACE, STEP = .9, .05, .12                                  # two pictures that are more alike belong to one shot. A clean picture beside a crossfade holds less than TRACE of the other shot; one that holds more than STEP belongs to it
GROUP = 4                                                         # pictures of a latent frame: in a crossfade, all of them can hold the same share
BLOCK, NEAR, MANY = 12, 3, 40                                     # pixels of a small copy: a block that is followed from picture to picture, and how far it may move each time. So many blocks, those with the most detail
SMALL = 144                                                       # pixels: about the longer side of a small copy


def tiny(picture):
    """[H, W, 3] in whole numbers or from 0 to 1, numpy or a tensor -> its small copy, from 0 to 1."""
    h, w = picture.shape[:2]
    n = max(1, max(h, w) // SMALL)
    if hasattr(picture, "numpy"):
        import torch
        x = torch.nn.functional.avg_pool2d(picture[..., :3].float().movedim(-1, 0)[None], n)[0].movedim(0, -1).cpu().numpy()
    else:
        x = np.add.reduceat(np.add.reduceat(picture[:h // n * n, :w // n * n, :3], range(0, h // n * n, n), 0, dtype="f4"), range(0, w // n * n, n), 1) / (n * n * float(np.iinfo(picture.dtype).max))
    return x


def small(picture):
    """The same without the mean of each colour."""
    x = tiny(picture)
    return (x - x.mean((0, 1))).astype("f4")


def detail(x):
    """How strong the fine detail of a small copy is: what its neighbours don't explain."""
    y = 4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    return float(np.vdot(y, y))


def _soft(x, times, step=1):
    for ax in (0, 1) * times:
        x = (np.roll(x, step, ax) + 2 * x + np.roll(x, -step, ax)) / 4
    return x


def fine(x):
    """The fine detail of a small copy without its grain and edges."""
    x = _soft(x, 1)
    return (x - _soft(x, 3, 2))[4:-4, 4:-4].astype("f8")


def shapes(x):
    """The larger shapes of a small copy without its light and shade. There, a faint shot over another one shows best, also if it moves."""
    x = _soft(x, 2, 3)
    return (x - _soft(x, 3, 10)).ravel().astype("f8")


def stays(a, b, n=12):
    """a, b: the fine detail of two pictures -> of all places with detail, how many look the same in both, from 0 to 1. In one shot, a wall behind something fast does. After a change of the shot, nearly nothing does."""
    h, w = a.shape[0] // n, a.shape[1] // n
    a, b = (x[:h * n, :w * n].reshape(h, n, w, n, -1).swapaxes(1, 2).reshape(h * w, -1) for x in (a, b))
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    most = np.maximum(aa, bb)
    rich = most > .25 * np.median(most) if len(most) else most > 0
    same = rich & (ab > .8 * (aa * bb) ** .5) & (.6 * aa < ab) & (ab < 1.6 * aa)
    return float(same.sum() / max(1, rich.sum()))


def layers(pictures):
    """pictures: small copies, the first one of one shot, the last one of another -> for each one between them: u and v, how much of each shot is in it, how much of it a sum of both explains, in how many blocks both are, how much u differs among them,
    and in how many the two shots differ. Both may move: each block is followed through the two clean pictures, from one picture to the next. The second time, what belongs to the other shot is taken away first."""
    x = [_soft(p, 1) for p in pictures]
    n, (H, W), far = len(x) - 1, x[0].shape[:2], BLOCK + 2 * NEAR
    near, squares = np.mgrid[[slice(-NEAR, NEAR + 1)] * 2].reshape(2, -1).T, np.lib.stride_tricks.sliding_window_view
    at = np.mgrid[:H // BLOCK, :W // BLOCK].reshape(2, -1).T * BLOCK + np.array([H % BLOCK, W % BLOCK]) // 2
    still = 1 - .002 * np.abs(near).sum(1)                        # nothing to follow: it stays where it is
    x = [np.pad(p, ((far, far), (far, far), (0, 0)), "edge") for p in x]

    def cut(picture, at, size=BLOCK):
        """Squares of a picture, one for each place: (place, color, y, x). Beyond its edges, the last pixel goes on"""
        return squares(picture, (size, size), (0, 1))[tuple((at + far).clip(0, np.array(picture.shape[:2]) - size).T)]

    def plain(block):
        """Without their mean color, one in each row"""
        return (block - block.mean((-2, -1), keepdims=True)).reshape(len(block), -1)

    def strength(picture):
        """How much detail there is in the block at each place"""
        a = np.pad(np.cumsum(np.cumsum(np.stack([picture, picture * picture]), 1, "f8"), 2), ((0, 0), (1, 0), (1, 0), (0, 0)))
        a = a[:, BLOCK:, BLOCK:] - a[:, :-BLOCK, BLOCK:] - a[:, BLOCK:, :-BLOCK] + a[:, :-BLOCK, :-BLOCK]
        return (a[1] - a[0] ** 2 / BLOCK ** 2).sum(-1, keepdims=True)

    def follow(block, clean, strong, at):
        """Where the clean picture fits best, near the last place -> the place, and what is there"""
        some = squares(cut(clean, at - NEAR, far), (BLOCK, BLOCK), (2, 3))
        fit = np.einsum("kcyx,kcstyx->kst", block.reshape(-1, 3, BLOCK, BLOCK), some).reshape(len(at), -1)
        best = (fit.clip(0) ** 2 / (cut(strong, at - NEAR, 2 * NEAR + 1).reshape(len(at), -1) + 1e-6) * still).argmax(1)
        return at + near[best], plain(some[row, :, best // (2 * NEAR + 1), best % (2 * NEAR + 1)])
    rich = np.minimum(*(np.square(plain(cut(x[i], at))).sum(1) for i in (0, n)))
    at = at[np.argsort(-rich)[:MANY]]
    row, blocks, strong = np.arange(len(at)), [plain(cut(p, at)) for p in x], {i: strength(x[i]) for i in (0, n)}
    one, two, weights = {}, {}, {}
    for again in (False, True):
        for shot, other, side, clean, order in ((one, two, 1, 0, range(1, n)), (two, one, 0, n, range(n - 1, 0, -1))):
            place = at
            for p in order:
                if again and np.median(weights[p][1 - side]) < CLEAR:         # so faint that the best place would be a chance hit
                    shot[p] = plain(cut(x[clean], place))
                else:
                    place, shot[p] = follow(blocks[p] - (weights[p][side][:, None] * other[p] if again else 0), x[clean], strong[clean], place)
        out = []
        for p in range(1, n):
            a, b, c = one[p], two[p], blocks[p]
            aa, bb, ab, ac, bc, cc = ((x * y).sum(1) for x, y in ((a, a), (b, b), (a, b), (a, c), (b, c), (c, c)))
            d = np.maximum(aa * bb - ab * ab, 1e-9)
            u, v = (ac * bb - bc * ab) / d, (bc * aa - ac * ab) / d            # c = u a + v b as well as possible
            weights[p] = [np.where(d > .02 * aa * bb, w, .5).clip(0, 1.3) for w in (u, v)]
            rich = np.minimum(aa, bb) > .1 * np.median(np.maximum(aa, bb))                 # both shots have detail there
            apart = rich & (np.abs(ab) < .6 * (aa * bb) ** .5)      # and differ
            if apart.sum() < 8:
                out.append((0., 0., 0., 0., 1., 0.))
                continue
            u, v, share = u[apart], v[apart], ((u * ac + v * bc) / np.maximum(cc, 1e-9))[apart]
            low, high = np.percentile(u / np.maximum(.2, u + v), [25, 75])
            out.append((float(np.median(u)), float(np.median(v)), float(np.median(share)), float(((u > .1) & (v > .1) & (share > .5)).mean()), float(high - low), float(apart.sum() / rich.sum())))
    return out


class Cuts:
    """Takes small copies one after the other. swap: {place: the place of the picture that belongs there}. double: the places where both shots were. shots: the first clean picture of every further shot. Everything before `sure` is decided.
    long: crossfades of up to so many pictures go too. 0: they stay."""
    def __init__(self, long=0):
        self.long, self.half, self.dots, self.sums, self.tried, self.fade = long, max(MOST, (long + 1) // 2), {}, {}, 0, None
        self.seen, self.detail, self.at, self.count, self.swap, self.double, self.shots, self.found, self.sure, self.free, self.after = {}, {}, 1, 0, {}, set(), [], 0, 0, 0, None

    def see(self, copy):
        self.seen[self.count], self.detail[self.count], self.shape = copy.ravel(), detail(copy), copy.shape
        self.count += 1
        while self.at + max(MOST + 2 * EDGE, self.long + 1) + REST + 1 < self.count:
            self._look()

    def end(self):
        while self.at + 2 < self.count:
            self._look()
        self._after(self.count - 1)
        self.sure = self.count

    def _after(self, end):
        """The pictures after the last change, up to `end` at most"""
        if self.after:
            start, last = self.after
            end = min(end, last + 2 * (last + 1 - start))
            for i in range(start, end + 1):
                self.swap[i] = end - (end - i) * (end - last) // (end + 1 - start)
            self.free, self.after = end + 1, None

    def _fill(self, old, new):
        """old, new: the places of the double pictures that go to the shot before and after. Twice as many clean ones beside them share the room."""
        first, change, last = min(old + new), min(new, default=max(old, default=0) + 1), max(old + new)
        if self.after:                                            # a short shot between two changes: half for each
            half = self.after[1] + max(1, (first - 1 - self.after[1]) // 2)
            self._after(half)
            self.free = min(self.free, first - 1)
        start = max(self.free, self.sure, first - 2 * min(len(old), self.half))
        for i in range(start, change):
            self.swap[i] = start + (i - start) * (first - start) // (change - start)
        if new:
            self.after = change, last
        self.free = last + 1

    def _look(self):
        a = self.at
        old, new = self._fades(a) if self.long else ([], [])
        fade = sum(self.fade, []) if self.fade else []
        for b in range(a + 2, min(a + MOST + 2, self.count - 2)) if not old and not new else ():
            if self._double(a, b):
                half = a + (b - a - 1) // 2
                old, new = [*range(a + 1, half + 1)], [*range(half + 1, b)]
                break
        if not old and not new:
            rest, both, best = 1., {}, self.count
            for b in range(a + 2, min(a + MOST + 2 * EDGE + 2, self.count - 1)):
                more = self._moving(a, b)
                if more and more[0] < rest - .015:                # b is cleaner than the one before it
                    (rest, both), best = more, b
                elif b > best:
                    break
            if both and not any(self._double(x, y) for x in range(a + 1, max(both)) for y in range(x + 2, min(x + MOST + 2, self.count - 2))):
                old, new = [i for i, (u, v) in both.items() if u >= v], [i for i, (u, v) in both.items() if u < v]
        if fade and min(fade) <= max(old + new, default=a) < max(fade):        # only a piece of the crossfade that comes: its turn is later
            old, new = [], []
        b = max(old + new, default=a) + 1
        if (old or new or self._alike(a, b) < .5 and self._alike(a - 1, a) > CALM < self._alike(b, b + 1)) and stays(self._fine(a), self._fine(b)) < STAYS:
            early = min(self._rest(b, a, -1), max(0, a - max(self.free, self.sure, self.after[1] + 1 if self.after else 0)))      # one clean picture stays
            old, new = [*range(a + 1 - early, a + 1), *old], [*new, *range(b, b + self._rest(a, b, 1))]
            self.shots.append(b)
        else:                                                     # something large and fast in front of the same place
            old, new = [], []
        if old or new:
            self._fill(old, new)
            self.double.update(old, new)
            self.found += 1
        self.at = max(old + new, default=a) + 1
        if self.after and self.at > self.after[1] + 2 * (self.after[1] + 1 - self.after[0]):
            self._after(self.at)
        self.sure = max(self.sure, min(self.at - 2 * self.half - REST, self.after[0] if self.after else self.at))
        for i in [i for i in self.seen if i < self.at - max(FAR, REST) - 2]:
            del self.seen[i], self.detail[i]
        self.dots = {k: v for k, v in self.dots.items() if k[0] in self.seen}
        self.sums = {k: v for k, v in self.sums.items() if k in self.seen}

    def _dot(self, a, b):
        k = (a, b) if a < b else (b, a)
        if k not in self.dots:
            self.dots[k] = float(np.dot(self.seen[a], self.seen[b]))
        return self.dots[k]

    def _parts(self, p, x, y):
        """p = u x + v y as well as possible -> u, v, how much of p that explains"""
        dot = self._dot
        xx, yy, xy, px, py, pp = dot(x, x), dot(y, y), dot(x, y), dot(p, x), dot(p, y), dot(p, p)
        d = xx * yy - xy * xy
        if d <= 1e-6 * xx * yy or pp <= 0:
            return 0., 0., 0.
        u, v = (px * yy - py * xy) / d, (py * xx - px * xy) / d
        return u, v, (u * px + v * py) / pp

    def _sum(self, p):
        """A quick look: could picture p be a sum of two shots? Of two pictures that lie as far before as behind it and aren't alike. A sum also loses fine detail, unlike a picture with one shot beside the other.
        -> how much of the weaker shot is in it, or 0, and that distance"""
        if p not in self.sums:
            best, dot, fine = (0., 0), self._dot, self.detail
            for k in (2, 3, 4, 6, 9, 13):
                a, b = p - k, p + k
                if k > self.long // 2 + 1 or a not in self.seen or b not in self.seen:
                    break
                if self._alike(a, b) > LIKE or min(dot(a, a), dot(b, b)) < 1e-3 * len(self.seen[p]):
                    continue
                u, v, share = self._parts(p, a, b)
                if min(u, v) < .15 or not .65 < u + v < 1.15 or share < .4:
                    continue
                u, v = u / (u + v), v / (u + v)
                x, y = u * fine[a], v * fine[b]
                if fine[p] < x + y - .5 * (v * x + u * y):        # half of what two pictures without any common detail would lose
                    best = max(best, (min(u, v), k))
            if b not in self.seen:                                # asked again when it is there
                return best
            self.sums[p] = best
        return self.sums[p]

    def _fades(self, a):
        """A crossfade that begins behind picture a -> the places of its pictures that go to the shot before and after, or none."""
        end = a + MOST + EDGE + self.long // 2 + 1                # so far ahead that the other tests can't take a piece of one
        while not self.fade:
            p = max(a, self.tried) + 1
            while p <= end and not self._sum(p)[0]:
                p += 1
            self.tried = p - 1
            if p > end:
                return [], []
            while p in self.seen and self._sum(p)[0]:
                p += 1
            self.fade, self.tried = self._crossfade(max(range(self.tried + 1, p), key=self._sum)), p - 1
        fade, first = self.fade, min(self.fade[0] + self.fade[1])
        if first > a + 1:                                         # later
            return [], []
        self.fade = None
        return fade if first == a + 1 else ([], [])

    def _crossfade(self, m):
        """m: a picture that could show two shots over each other -> the places of this crossfade's pictures that go to the shot before and after, or None if it isn't one."""
        k = self._sum(m)[1]
        a, b, far = m - k, m + k, 2                               # two pictures that could be clean. It goes further out until they are, but not past another cut
        calm = lambda x, y: min(self._alike(i, i + 1) for i in range(x, y)) > .5

        def between(a, b):
            return dict(zip(range(a + 1, b), layers([self.seen[i].reshape(self.shape) for i in range(a, b + 1)])))
        while far:
            shares = between(a, b)
            wide = b - a > self.long + 8
            left, right = (not wide and max(shares[p][i], shares[p + e][i]) > TRACE and calm(q, q + 2) for p, e, i, q in ((a + 1, 1, 1, a - 2), (b - 1, -1, 0, b)))
            far = 2
            if not (left or right or wide):                       # beside others of its latent frame, a picture with both shots looks clean. So a look from one frame further out
                x, y, far = a - GROUP * calm(a - GROUP, a), b + GROUP * calm(b, b + GROUP), GROUP
                more = between(x, y) if x < a or y > b else {}
                left, right = x < a and more[a][1] > STEP, y > b and more[b][0] > STEP
            a, b, far = a - far * left, b + far * right, left or right
        sure = [p for p, (u, v, share, both, spread, apart) in shares.items() if min(u, v) > CLEAR and .75 < u + v < 1.15 and share > .65 and both > .65 and spread < .3 and apart > .6]
        if not sure:
            return None
        first = last = max(sure, key=lambda p: min(shares[p][:2]))
        while shares.get(first - 1, (0, 0))[1] > TRACE:
            first -= 1
        while shares.get(last + 1, (0, 0))[0] > TRACE:
            last += 1
        first -= shares.get(first - 1, (0, 0))[1] > TRACE / 2      # one more on each side if anything can be seen there
        last += shares.get(last + 1, (0, 0))[0] > TRACE / 2
        u, v = ([shares[p][i] for p in range(first, last + 1)] for i in (0, 1))
        aside = any(min(shares[p][:2]) > CLEAR and shares[p][4] > .45 for p in range(first, last + 1))              # one shot here, the other there: a wipe
        if last - first >= self.long or min(x + y for x, y in zip(u, v)) < .6 or any(y > x + STEP for x, y in zip(u, u[1:])) or aside:
            return None
        change = next((p for p in range(first, last + 1) if shares[p][0] < shares[p][1]), last + 1)
        return [*range(first, change)], [*range(change, last + 1)]

    def _alike(self, a, b):
        if a not in self.seen or b not in self.seen:
            return 0.
        a, b = self.seen[a], self.seen[b]
        return float(np.dot(a, b) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)))

    def _fine(self, i):
        return fine(self.seen[i].reshape(self.shape))

    def _rest(self, a, b, way):
        """a: a clean picture of one shot. b: the picture of the other shot where it begins, from where that goes on by `way` -> in how many pictures from b on the shot of a still shows faintly, up to one where it's gone at once.
        What its own next two pictures explain doesn't count: that is the shot itself and its movement."""
        look = lambda i: shapes(self.seen[i].reshape(self.shape))
        other, last, count = look(a), look(b), 0
        for k in range(1, REST + 1):
            c = b + way * k
            if c not in self.seen or c + way not in self.seen or self._alike(c, c - way) < CALM:      # movement so fast that a faint shot can't be told from it
                break
            own = np.stack([look(c), look(c + way)], 1)
            without = lambda x: x - own @ np.linalg.lstsq(own, x, rcond=None)[0]
            p, o = without(last), without(other)
            if o @ o > .25 * (other @ other) and p @ o > max(WEAK * (o @ o), .4 * np.linalg.norm(p) * np.linalg.norm(o)):
                count = k
            last = own[:, 0]
        return count

    def _double(self, a, b):
        """Whether all pictures between a and b are a sum of both, and a and b themselves belong to one shot alone."""
        s = self.seen
        dot = lambda x, y: float(np.dot(s[x], s[y]))
        aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
        if min(aa, bb) < 1e-3 * len(s[a]) or abs(ab) > .35 * (aa * bb) ** .5:      # an empty picture, or the two shots look alike
            return False

        def parts(p, x, y):
            """p = u x + v y as well as possible -> u, v, how much of p that explains"""
            xx, yy, xy, px, py, pp = dot(x, x), dot(y, y), dot(x, y), dot(p, x), dot(p, y), dot(p, p)
            d = xx * yy - xy * xy
            if d <= 1e-6 * xx * yy or pp <= 0:
                return 0, 0, 0
            u, v = (px * yy - py * xy) / d, (py * xx - px * xy) / d
            return u, v, (u * px + v * py) / pp
        calm = min(1, parts(a - 1, a, b)[2], parts(b + 1, b, a)[2])                  # fast movement: a picture explains the next one of its own shot less well, and a sum too
        least = max(.55, calm * .75) if abs(ab) < .2 * (aa * bb) ** .5 else max(.75, calm * .9)      # alike a little, as in a shaky camera's own movement: then the sum must fit better
        before, clear = 1., 0.
        for p in range(a + 1, b):
            u, v, share = parts(p, a, b)
            if min(u, v) < .05 or not .85 < u + v < 1.12 or share < least or u > before + .05:
                return False
            before, clear = u, max(clear, min(u, v))
        return clear > .12 and parts(a, a - 1, b)[1] < .05 and parts(b, b + 1, a)[1] < .05 and parts(a, a - 1, b)[2] > .5 and parts(b, b + 1, a)[2] > .5

    def _moving(self, a, b):
        """The same for shots that move, where the sum is clear -> how much of shot a is still in b, and {picture: how much of each shot is in it}, or None. a and b may lie a little further away.
        Movement alone makes a picture less like its neighbours. So each part is measured against how much a shot's own pictures still share over the same distance: a real sum then gives about 1. Movement within one shot gives about 2, a hard cut has no picture with both."""
        s = self.seen
        dot = lambda x, y: float(np.dot(s[x], s[y]))
        aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
        if min(aa, bb) < 1e-3 * len(s[a]):                        # an empty picture
            return None

        def parts(p, x, y):
            """p = u x + v y as well as possible -> u, v, how much of p that explains"""
            xx, yy, xy, px, py, pp = dot(x, x), dot(y, y), dot(x, y), dot(p, x), dot(p, y), dot(p, p)
            d = xx * yy - xy * xy
            if d <= 1e-6 * xx * yy or pp <= 0:
                return 0, 0, 0
            u, v = (px * yy - py * xy) / d, (py * xx - px * xy) / d
            return u, v, (u * px + v * py) / pp

        def own(x, way):
            """How alike picture x and those 1, 2 … FAR further on in its own shot are"""
            out = [1.]
            for i in range(1, FAR + 1):
                y = x + way * i
                like = dot(x, y) / max(1e-9, dot(x, x) * dot(y, y)) ** .5 if 0 <= y < self.count and y in s else 0
                if like < .6 * out[-1]:                           # another shot, or none
                    break
                out.append(min(like, out[-1]))
            return out
        before, after = own(a, -1), own(b, 1)
        n, alike = b - a, ab / (aa * bb) ** .5
        if len(before) < 2 or len(after) < 2 or min(before[1], after[1]) < .7 or alike > min(.6, before[min(n, len(before) - 1)] - .2, after[min(n, len(after) - 1)] - .2):
            return None
        left = parts(b, b + 1, a)[1]
        if parts(a, a - 1, b)[1] >= .05 or left >= .05:
            return None
        weights, last, steps, faint = {}, 1., [], {}
        for p in range(a + 1, b):
            u, v, share = parts(p, a, b)
            old, new = before[min(p - a, len(before) - 1)], after[min(b - p, len(after) - 1)]
            u, v = u / old, v / new
            fits = (u * u * aa + v * v * bb + 2 * u * v * ab) / dot(p, p)                          # a sum of two pictures is as strong as this says
            if min(u, v) < -.1 or not .72 < u + v < 1.2 or not .6 < fits < 1.4 or u > last + .05:
                return None
            steps.append(last - u)
            last = u
            if min(u, v) > .05:
                faint[p] = u, v
            if min(u, v) > .09:
                weights[p] = u, v
        if not weights or len(weights) > MOST or len(weights) != max(weights) - min(weights) + 1 or max(min(w) for w in weights.values()) < CLEAR:
            return None
        if sum(min(w) > .06 for w in faint.values()) > MOST and max(*steps, last) < .18:                # even steps: a dissolve somebody wanted
            return None
        i = max(weights, key=lambda i: min(weights[i]))               # two shots over each other: each is fainter. A moving camera and a hard cut between similar places keep their contrast
        u, v = (w / sum(weights[i]) for w in weights[i])
        lost = 2 - dot(i, i) / (u * aa + v * bb) - self.detail[i] / max(1e-9, u * self.detail[a] + v * self.detail[b])
        if not FAINT[0] < lost / (4 * u * v) < FAINT[1]:
            return None
        weights.update({i: faint[i] for i in (min(weights) - 1, max(weights) + 1) if i in faint})       # beside them, the other shot can still be seen faintly
        return left, weights


def another_shot(old, new, group=4):
    """A new part that was made to go on after a clip, but begins with another shot. Its first latent frame can then hold pieces of the old shot, side by side with the new one, or both over each other.
    old: the last two pictures before it. new: its first ones, 3 groups and one more are enough. group: pictures in a latent frame. -> None: the same shot goes on. A number: so many of the first pictures are not clean yet."""
    if len(old) < 2 or len(new) < 2:
        return None
    was, last, *pictures = [tiny(p) for p in (*old[-2:], *new[:3 * group + 1])]
    flat = lambda x: x - x.mean((0, 1))
    row = lambda x: flat(x).ravel()
    like = lambda x, y: float(np.dot(row(x), row(y)) / max(1e-9, np.linalg.norm(row(x)) * np.linalg.norm(row(y))))
    far = lambda x, y: np.square(x - y).sum(-1)

    def pieces(p, own, other):
        """How much of what tells the two shots apart looks in p like `own`, with its detail"""
        apart = far(own, other)
        there = (apart > .04) & (far(p, own) < .06 * apart)
        if there.sum() < 20:
            return 0.
        x, y = p[there] - p[there].mean(0), own[there] - own[there].mean(0)
        return float(there.sum() / (apart > .04).sum()) if (x * y).sum() > .8 * ((x * x).sum() * (y * y).sum()) ** .5 else 0.
    if like(was, last) < .85:                                     # movement so fast that a jump can't be told from it
        return None
    cuts = Cuts()
    for p in (was, last, *pictures):
        cuts.see(flat(p).astype("f4"))
    cuts.end()
    double = [i for i in cuts.double if i - 2 < 2 * group]
    if 2 in double:
        return max(double) - 1
    if like(last, pictures[0]) > .8:
        return None
    for n in (group, 2 * group):
        if len(pictures) > n + group and like(pictures[n], pictures[n + 1]) > .85 and like(last, pictures[n]) < .8 and pieces(pictures[n], last, pictures[n + group]) < .015 and min(pieces(p, last, pictures[n]) for p in pictures[:n]) > .03:
            return n
    return 0 if like(pictures[0], pictures[1]) > .85 else None


def same_shot(old, new):
    """How many of the pictures `new`, which go on after `old`, show the same shot: all of them, or those before the first cut."""
    cuts, before = Cuts(), min(2, len(old))
    for one in (*old[len(old) - before:], *new):
        cuts.see(small(one))
        if cuts.shots:
            break
    else:
        cuts.end()
    return max(0, cuts.shots[0] - before) if cuts.shots else len(new)


def said(count):
    return f"{count} cut{'' if count == 1 else 's'} cleaned: the pictures that showed both shots at once are gone"


# a crossfade, in the languages of our pages
ASKED = re.compile(r"dissol|cross[- ]?fad|\bfad(?:e|es|ed|ing) (?:in)?to\b|\bblend(?:s|ed|ing)? into\b|superimpos|\bfundid|encadenad|disolvenc|\bdisuelv|sobreimpres|\bfondus?\b|surimpress|sovrimpress"
                   r"|\bfus(?:ão|ões)\b|наплыв|растворен|кроссфейд|zincirleme|çapraz geçiş|\berime|ディゾルブ|クロスフェード|オーバーラップ|디졸브|크로스페이드|오버랩|[叠疊][化画畫]|溶解|溶接|交叉淡|淡入淡出", re.I)
REFUSED = re.compile(r"\b(?:no|not|never|without|avoid|don['’]t|sin|sans|pas|jamais|senza|non|sem|não|без|не|yok|olmadan|olmasın)\b|なし|ない|없|않|不|无|無|[没沒]有|禁止|避免", re.I)
CLAUSE = re.compile(r"[,.;:!?\n、。，；：！？]|\b(?:but|sino|pero|mais|ma|mas|но|ama)\b", re.I)


def asked(text):
    """Whether a prompt asks for a crossfade. 'No dissolves' doesn't."""
    return any(ASKED.search(part) and not REFUSED.search(part) for part in CLAUSE.split(text))


def wanted(graph, node):
    """Whether a text before this node asks for a crossfade. graph: ComfyUI's hidden PROMPT. What is written as negative doesn't count."""
    graph, todo, seen = graph or {}, [str(node)], set()
    while todo:
        name = todo.pop()
        if name in seen or name not in graph:
            continue
        seen.add(name)
        for key, value in graph[name].get("inputs", {}).items():
            if "negative" in key:
                continue
            if isinstance(value, (list, tuple)) and len(value) == 2 and str(value[0]) in graph:
                todo.append(str(value[0]))
            elif isinstance(value, str) and asked(value):
                return True
    return False


def longest(fps):
    """Pictures of a crossfade that takes FADE seconds"""
    return max(LONG, round(FADE * fps))


def clean(images, long=0):
    """Puts clean pictures into [frames, H, W, 3], in place -> how many cuts had double ones. long: as in Cuts."""
    cuts = Cuts(long)
    for one in images if len(images) > 4 else ():
        cuts.see(small(one))
    cuts.end()
    for i, j in sorted(cuts.swap.items(), reverse=True):          # each before its own place is needed
        if j < i:
            images[i] = images[j]
    for i, j in sorted(cuts.swap.items()):
        if j > i:
            images[i] = images[j]
    return cuts.found


def stream(pieces, done=lambda count: None, long=0):
    """The same for pictures that come in groups, numpy [frames, H, W, 3]. It holds back about 40, with crossfades up to 80."""
    cuts, waits, at = Cuts(long), {}, 0

    def ready(end=False):
        nonlocal at
        while at in waits and (end or at < cuts.sure):
            j = cuts.swap.get(at, at)
            yield waits[j][None]
            for i in [i for i in waits if i < min(cuts.swap.get(at + 1, at + 1), at + 1)]:
                del waits[i]
            at += 1
    try:
        for piece in pieces:
            for one in piece:
                waits[cuts.count] = one
                cuts.see(small(one))
            yield from ready()
        cuts.end()
        yield from ready(True)
        done(cuts.found)
    finally:
        pieces.close()
