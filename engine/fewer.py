"""Fewer experts, by choice: `experts` in 'Load Model'. An expert that is left out is never read, and its tokens go to the next best ones.

fewer_experts.safetensors holds how much 25 different clips used every expert, [picture sound text, layer, head, expert]. Sound and text: the mean of the clips, each head adding up to 1.
Picture: the root of the mean square, so that an expert that few clips need, but need a lot, is not lost in the mean. New, given and remembered pictures of a clip that goes on count apart, because they need others:
with a plain mean of clips without them, light dots appeared on everybody who walked. Every head keeps the same number, ranked by the largest of the three. Sound and text count half (WEIGHT): few experts do most of their work,
and with full weight they took a third of the places from the picture."""
import functools
import os

import torch

from .files import SafeFile
from .layout import EXPERT_LAYERS

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fewer_experts.safetensors")
FIRST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "first_step_experts.safetensors")      # the same from the first steps of 48 clips: from pure noise every clip asks for nearly the same experts
CHOICES = ("all", "half", "auto", "75%", "50%")
OWN, FULL = .5, 2                                                    # half, auto: the part that a step uses, chosen anew by what the step before asked for. half begins with FIRST, auto uses all in its first FULL steps
LOOK = 8192                                                          # tokens of a kind that wanted() asks: enough to rank 256 experts
GOES_ON = "A clip that goes on from another one can get light dots with {} of the experts. If it does, set 'experts' to 75%, auto or all in 'Load Model'."
EARLIER = "The choice of experts for 75% and 50% is new: clips that go on from another one no longer get light dots with 75%. Your download still holds the earlier choice. 'Download weights' in the right-click menu of 'Load Model' adds the others, {} GB, then your files can use the new one."
QUARTER = 25.44                                                      # GB of a quarter of QTIP Mix's experts
STRETCH, LEAST_LOOK = 2., 2048                                       # auto: seconds of the picture that count by themselves, and how many tokens of each are asked at least
HEADS, EXPERTS, LEAST = 16, 256, 8                                              # per head; every token takes 8
CLEAN = 192                                                          # so many of our list are enough for clips that go on from another one
GAP = 64 << 10                                                       # bytes between two kept experts that are read along: cheaper than another read


def chooses(choice):
    """Whether the clip chooses its experts anew for every step."""
    return choice in ("half", "auto")


def full(choice, given=False):
    """How many steps use all before the clip chooses. given: it has references or pictures, which FIRST doesn't know."""
    return FULL if choice == "auto" else int(bool(given))


def part(choice):
    """'all', '75%', .75 -> the part of the experts that stays. half, auto: once the clip chooses."""
    if choice in (None, "", "all"):
        return 1.
    if chooses(choice):
        return OWN
    text = str(choice).strip()
    try:
        n = float(text.rstrip("%")) / (100 if text.endswith("%") else 1)
    except ValueError:
        raise ValueError(f"experts must be one of {', '.join(CHOICES)}, not {choice!r}.") from None
    if not LEAST / EXPERTS <= n <= 1:
        raise ValueError(f"experts must be between {100 * LEAST / EXPERTS:.3g}% and 100%, not {choice!r}.")
    return n


def label(choice):
    if chooses(choice):
        return choice
    n = part(choice)
    return "all" if count(n) == EXPERTS else f"{100 * n:g}%"


def count(choice):
    """Experts per head."""
    return round(EXPERTS * part(choice))


@functools.lru_cache(maxsize=2)
def shares(table=TABLE):
    return SafeFile(table).tensor("share").float()


def per_step(choice, steps, given=False):
    """The part of the experts that each step reads."""
    n = min(full(choice, given), steps) if chooses(choice) else 0
    return [1.] * n + [part(choice)] * (steps - n)


def varied(calculate, choice, steps):
    """calculate(part of the experts) -> a value per step. The same if the steps don't all read the same part."""
    parts = per_step(choice, steps)
    rows = {n: calculate(n) for n in set(parts)}
    return [rows[n][i] for i, n in enumerate(parts)]


def shared(choice):
    """For several generations at once: they share what is read, so none can choose for itself."""
    return "75%" if chooses(choice) else label(choice)


WEIGHT = 1., .5, .5                                                  # picture, sound, text in our list


def rank(shares):
    """[rows, ..., 256] -> a number per expert, the higher the more it is needed."""
    return shares.amax(0) + 1e-6 * shares.sum(0)


@functools.lru_cache(maxsize=2)
def usual(table=TABLE):
    """[36, 16, 256] -> what every expert was worth to other clips."""
    return rank(shares(table) * torch.tensor(WEIGHT).view(3, 1, 1, 1))


def keep(score, n):
    """The n best of every head, as True."""
    return torch.zeros(score.shape, dtype=torch.bool).scatter_(-1, score.argsort(dim=-1, descending=True, stable=True)[..., :n], True)


def held(index):
    """[36, 16, 256], True for the experts that the files of partial.py hold. None: all."""
    if not index or index.get("held", 1.) >= 1 or "stock" not in index:
        return None
    there = torch.zeros(usual().shape, dtype=torch.bool)
    for k, stock in enumerate(index["stock"]):
        for _, ids in stock[0]:
            there[k // HEADS, k % HEADS, ids] = True
    return there


def earlier(index):
    """A line for whoever has a part of the experts from before 2.9.7, or ""."""
    here = held(index)
    if here is None or torch.equal(here, keep(usual(), count(index["held"]))):
        return ""
    return EARLIER.format(round((1 - index["held"]) * 4 * QUARTER))


def active(choice, index=None):
    """[36, 16, 256], True for the experts that stay. None: all, or the clip chooses. index: of the weights. The files of partial.py can hold others than our list asks for: then the best of those that are there."""
    n = count(choice)
    if n >= EXPERTS or chooses(choice):
        return None
    here = held(index)
    return keep(usual() if here is None else usual().masked_fill(~here, -1.), n)


def given(c):
    """For the model of a clip: which experts it uses."""
    return {} if getattr(c, "active", None) is None else {"active": c.active}


def planned(c):
    """The same for its plans. own, full: see loader.Plan."""
    choice = getattr(c, "keep_experts", None)
    return {"own": count(choice), "full": full(choice, getattr(c, "given", False))} if chooses(choice) else given(c)


def follows(refs, frames, length):
    """Whether a clip of this length goes on from another one, or leads to it: it has the memory of that clip, or latent frames in a row are given. Not if all are given: then only the sound is new."""
    at = set(frames or ())
    return getattr(refs, "before", None) is not None or len(at) < length and any(i + 1 in at for i in at)


def goes_on(choice, other):
    """What to tell somebody whose clip goes on from another one, see follows(). Seen on 31 December 2026: light dots on everybody who walks. With 75% of our new list, auto and all, the same clip was clean."""
    if other and not chooses(choice) and count(choice) < CLEAN:
        return GOES_ON.format(label(choice))


def stretches(seconds):
    """In how many parts the picture of a clip is ranked. Counted as a whole, a short shot would lose the experts that only it needs, and blur."""
    return max(1, round(seconds / STRETCH))


def wanted(src, router, bias, scale, sizes, a=0, top_k=8, parts=1):
    """What the router would choose if all experts were there: the weight that each one gets, [16, parts + 2, 256] for each part of the picture, for sound and for text.
    src [T, 16, 512]: the clip from token a on. sizes: tokens of each kind in the whole clip. Always the same tokens, and whole numbers, so that a clip in pieces gives the same sum."""
    from . import kernels as k
    rows = [sizes[0] * (i + 1) // parts - sizes[0] * i // parts for i in range(parts)] + list(sizes[1:])
    result, start, look = torch.zeros(len(rows), HEADS * EXPERTS, dtype=torch.int64, device=src.device), 0, max(LOOK // parts, LEAST_LOOK)
    for row, n in enumerate(rows):
        step, low, high = max(1, n // (look if row < parts else LOOK)), max(start, a), min(start + n, a + len(src))
        first = low + (start - low) % step
        if first < high:
            some = src[first - a:high - a:step].contiguous()
            _, weights, counts = k.route_all(some, router, bias, scale, *(() if top_k == 8 else (top_k,)))
            which = torch.arange(HEADS * EXPERTS, device=src.device).repeat_interleave(counts.reshape(-1).long(), output_size=weights.numel())
            result[row].index_add_(0, which, (weights.reshape(-1).double() * (1 << 20)).round_().long())
        start += n
    return result.view(len(rows), HEADS, EXPERTS).transpose(0, 1)


def own(weights, n):
    """The n experts per head for the next step, ranked by the largest share in any row. weights [clips, 16, rows, 256], from wanted(). Returns also what each one is worth."""
    weights = weights.double()
    worth = rank((weights / weights.sum(-1, keepdim=True).clamp_min(1)).mean(0).transpose(0, 1))
    return keep(worth, n), worth


def masked(bias, layer, active):
    """The router takes the 8 best of score + bias and weighs them by the score alone: with this bias it never takes one that is left out."""
    if active is None:
        return bias
    return bias.masked_fill(~active[layer - EXPERT_LAYERS[0]].reshape(-1).to(bias.device), -1e4)


def runs(mask, size):
    """[256] -> [(first, last + 1)] of neighbours that are read together. size: bytes per expert."""
    result, near = [], GAP // size
    for e in mask.nonzero()[:, 0].tolist():
        if result and e - result[-1][1] <= near:
            result[-1][1] = e + 1
        else:
            result.append([e, e + 1])
    return result


def fitting(choice, index):
    """(the choice for this file, a line if it is another one). Some files pack many experts together, and every step reads them all: leaving some out would only change the clip."""
    if label(choice) != "all" and (index.get("entropack") or index.get("latentflow") or index.get("source") == "NVFP4"):
        return "all", "experts: all are used, because this file packs many of them together and every step reads the whole of it. QTIP Mix, our 1-2-4 bit set, 4 bits and ConvRot can leave some out."
    held = index.get("held", 1.)                                    # the files of partial.py
    if held < 1 and (chooses(choice) or part(choice) > held):
        return f"{100 * held:g}%", "" if label(choice) == "all" else f"experts: {100 * held:g}%, because this download holds no more. 'Download weights' in the right-click menu of 'Load Model' adds the others."
    return label(choice), ""


def line(choice):
    if choice == "half":
        return f"experts half: every step uses {count(choice)} of the {EXPERTS} experts per head, those that the step before asked for most, for picture, sound and text apart. The clip comes out differently than with all."
    if choice == "auto":
        return f"experts auto: the first two steps use all, every other one the {count(choice)} of {EXPERTS} per head that the step before asked for most, for picture, sound and text apart. The clip comes out differently than with all."
    return f"experts {label(choice)}: every layer reads {count(choice)} of the {EXPERTS} experts per head, those that other clips needed most, for picture, sound and text apart. The clip comes out differently than with all."
