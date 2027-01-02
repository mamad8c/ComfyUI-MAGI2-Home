"""A finished picture or sound still holds a part of the noise that it was made from. If a new clip begins from the same noise, the model takes that part for detail and exaggerates every one: contrast rose to 1.5 times, fine detail to 3 times.
Continue Clip, Bridge, Improve Clip and Change Seconds name their noise after the clip (continued.AFTER). This is for everything else: references, given pictures and sounds, which may come from any run with the same seed."""
import torch

LIKE = .03                                                           # of its own noise, a finished latent frame held 0.11 (the first) to 0.25, a finished sound 0.39 to 0.67. With any other seed: 0.006, and chance
SURE = 8                                                             # times what chance gives, for small pictures and short sounds
LINE = "The given picture or sound was made with this seed, so this clip got other noise. With the same noise, every detail is exaggerated."


def _even(x, over):
    """Every channel around 0, with strength 1"""
    x = x.detach().float().cpu()
    x = x - x.mean(over, keepdim=True)
    return x / x.std(over, keepdim=True).clamp_min(1e-6)


def _seen(noise, given):
    """Whether any latent frame of a given picture or clip [48, t, h, w] holds any frame of this noise [48, T, H, W]"""
    if noise.shape[2:] != given.shape[2:]:
        return False
    for some in given.split(32, 1):
        b = _even(some, (2, 3)).transpose(0, 1).flatten(1)
        for part in noise.split(32, 1):
            a = _even(part, (2, 3)).transpose(0, 1).flatten(1)
            if (a @ b.T).max() / a.shape[1] > max(LIKE, SURE / a.shape[1] ** .5):
                return True
    return False


def _heard(noise, given):
    """The same for a given sound [a, 64] and this noise [A, 64], wherever the one begins in the other"""
    both = _even(noise, 0) @ _even(given, 0).T
    for lag in range(1 - len(noise), len(given)):
        row = both.diagonal(lag)
        if len(row) >= min(21, *both.shape) and row.sum() / (64 * len(row)) > max(LIKE, SURE / (64 * len(row)) ** .5):
            return True
    return False


def lying(parts, masks=None):
    """What lies in every clip of a latent already: [pictures of each, sound of each], without the frames and moments where nothing does. None if nothing new is made there, so that its noise doesn't count"""
    free = lambda i, b: masks is None or i >= len(masks) or bool(masks[i][b % len(masks[i])].any())
    return [[x[:, (x != 0).movedim(1, 0).flatten(1).any(1)] if free(i, b) else None for b, x in enumerate(part)] for i, part in enumerate(parts)]


def fresh(draw, refs=None, given=None):
    """The noise of a run: [pictures [clips, 48, T, H, W], sound [clips, 64, A]]. draw(name) gives it, the plain one for ''. given: see lying().
    Where a reference, or what lies in the clip, still holds the noise of its pictures or its sound, these get the next one: _2, _3 and so on."""
    from .settings import note
    parts, more, other = draw(""), ((*refs.images, *refs.videos), [x.T for x in refs.audios]) if refs else ((), ()), False
    for i, held in enumerate((_seen, lambda noise, x: _heard(noise.T, x.T))[:len(parts)]):
        for b in range(len(parts[i])):
            mine, number = [x for x in (*more[i], given and given[i][b]) if x is not None and x.shape[1]], 1
            while any(held(parts[i][b], x) for x in mine):
                number += 1
                new = draw(f"_{number}")[i]
                if torch.equal(new[b], parts[i][b]):                 # the noise of another node, which knows no names
                    break
                parts[i], other = torch.cat((parts[i][:b], new[b:b + 1], parts[i][b + 1:])), True
    if other:
        note(LINE)
    return parts


def of_clip(grid, tokens, seed, refs=None, frames=None, sound=None, device="cpu"):
    """[48, T, H, W] and [tokens, 64] for one clip. frames: its given ones, {number: [48, 1, H, W]}. sound: the given one, NaN where there is none"""
    from .layout import noise
    given = [[torch.cat(list(frames.values()), 1) if frames and len(frames) < grid[0] else None], [None if sound is None else sound[sound.isfinite().all(1)].T if len(sound) < tokens or not sound.isfinite().all() else None]]
    pictures, heard = fresh(lambda name: [noise((48, *grid), seed, "base_video" + name, device)[None], noise((tokens, 64), seed, "base_audio" + name, device).T[None]], refs, given)
    return pictures[0], heard[0].T.contiguous()
