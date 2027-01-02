"""The steps of a clip: the model's own Euler schedule, and the samplers of ComfyUI that our own loop can follow."""
import math

import torch

from . import cancel as C, early
from .layout import SHIFT, SOUND_SHIFT, STEPS, pace

SOLVERS = {"euler": 1, "dpmpp_2m": 2, "res_multistep": 2, "uni_pc": 3, "uni_pc_bh2": 3}               # by ComfyUI's names: how many of the model's ideas of the clip a step uses at most. All run the model once per step


def schedule(steps=STEPS, shift=SHIFT, sound_shift=SOUND_SHIFT, sigmas=None, short=0):
    """Noise levels of the video and of the sound before every step, and the 0 at the end. 1 is pure noise, 0 the finished clip.
    sigmas: levels of the video from another node. The sound's levels then come from the same place of the schedule.
    short: steps before a LoRA starts, see layout.pace()."""
    if sigmas is None:
        even = pace(steps, short)
        video = [shift * t / (1 + (shift - 1) * t) for t in even]
    else:
        video = [float(v) for v in sigmas]
        if len(video) < 2 or not 0 < video[0] <= 1 or video[-1] != 0 or any(a <= b for a, b in zip(video, video[1:])):
            raise ValueError("sigmas must begin at 1 or less, fall with every step and end at 0.")
        even = [v / (shift - (shift - 1) * v) for v in video]
    return tuple(video), tuple(sound_shift * t / (1 + (sound_shift - 1) * t) for t in even)


def shares(solver, levels, i, known, again=False):
    """How much each of the model's ideas of the clip counts in the step from level i to i + 1, that of level i first, then the ones before it. Together 1. known: how many there are.
    The step then goes towards their sum as euler goes towards one idea. The same numbers as in ComfyUI's samplers. again: UniPC's second look at a step, once the idea of level i + 1 is there: it counts last."""
    left = len(levels) - 1 - i
    order = min(SOLVERS[solver], known, left if solver.startswith("uni_pc") else 1 if not levels[i + 1] else known)
    n = order - (not again)                                                                  # ideas beside that of level i
    if not n:
        return [1.]
    z = math.log(levels[i + 1] / levels[i])
    phi, at = math.expm1(z), [*(math.log(levels[i - k] / levels[i]) / z for k in range(1, order)), 1.][:n]
    if n == 1 and solver != "res_multistep":
        some = [.5 * z / phi if solver == "uni_pc" else .5]
    else:
        c, b = phi / z - 1, []
        for k in range(1, n + 1):
            b.append(c * math.factorial(k) / phi)
            c = c / z - 1 / math.factorial(k + 1)
        some = torch.linalg.solve(torch.tensor([[x ** k for x in at] for k in range(n)], dtype=torch.float64), torch.tensor(b, dtype=torch.float64)).tolist()
    some = [x / y for x, y in zip(some, at)]
    return [1 - sum(some), *some]


def sample(model, loader, plan, clips, levels, tick=lambda: None, after=lambda step, clean: None, begin=None, keep=lambda step, states: None, cancel=None, solver="euler"):
    """Clips of one size. Returns the finished video [48, T, H, W] and sound [A, 64] of each, and behind them its second sound if it has one (second_sound.py): that is the one to keep.
    The frames and the sound that a clip was given stay clean, at time 0, in every step; all clips have been given the same. Sound that is NaN was not given. `tick` runs after every layer, `after` after every step with the model's current idea
    of the clips. After 'Take it now' (early.py) the clean estimates are the result. Clean estimates D = x - t v are kept, not velocities. begin: (step, states) to go on from; keep gets the same before every step but the first.
    solver: one of SOLVERS. Behind video and sound, a state then holds the last clean estimates, the newest first."""
    m = 3 if getattr(clips[0], "second", None) else 2                # parts of a clip: video, sound, and a second sound that starts from the same noise
    levels = (*levels[:2], levels[1])[:m]
    x, grid, frames, sound = [[clip.video, clip.audio, clip.audio.clone()][:m] for clip in clips], clips[0].grid, clips[0].frames, clips[0].sound
    n, soft, loose = 0 if sound is None else len(sound), getattr(clips[0], "soft", 0.), getattr(clips[0], "loose", [])      # loose: the given frames that the model sees with a little noise, see model.Clip
    ctl = C.active_cancel() if cancel is None else cancel
    active, start, offer = None, begin[0] if begin else 0, early.active()
    heard = None if sound is None else sound.isfinite().all(1)
    own_schedule = frames and (loose or len(frames) == grid[0])       # fixed noise on given frames can hide the generation's noise level
    new = getattr(clips[0], "new", None)                             # [T, H, W]: cells that begin from pure noise, although the others begin from a given clip at levels[0][0]. After the first step all are at the same level

    def hold(states, given):
        for (video, *sounds), frames in zip(states, given):
            for i, frame in frames.items():
                video[:, i:i + 1] = frame
            for audio in sounds[:m - 1] if n else ():
                audio[:n][heard] = sound[heard]

    if begin:
        x = [[a.to(own[0].device, copy=True) for a in state] for state, own in zip(begin[1], x)]
    if start < len(levels[0]) - 1 and ctl and (ctl.requested or ctl.cancelled):
        clips, x, active = C.drop(ctl, clips, x, active, start)
    rough = [clip.rough if loose else frames for clip in clips]      # what the model sees of the given frames: with a little noise if a clip is continued
    for i in range(start, len(levels[0]) - 1) if clips else ():
        t = [level[i] for level in levels]
        late = new is not None and i == 0
        if late:
            t[0] = torch.where(new, 1., t[0])
        times = list(t)
        hold(x, rough)
        if frames or late:
            times[0] = t[0].clone() if late else torch.full(grid, t[0], device=x[0][0].device)
            times[0][list(frames)] = 0
            times[0][loose] = soft
            times[0] = times[0].flatten()
        if n:
            times[1] = torch.full((len(x[0][1]),), t[1], device=x[0][1].device)
            times[1][:n][heard] = 0
        timing = {"schedule_level": levels[0][i]} if own_schedule or late else {}
        v = model.step(clips, [state[:m] for state in x], *times[:2], plan, loader, tick, **timing)
        clean = [[a - b * c for a, b, c in zip(*pair, t)] for pair in zip(x, v)]
        hold(clean, [frames] * len(clips))                                                  # so they also stay in the update below
        if not all(torch.stack([torch.isfinite(y).all() for y in d]).all().item() for d in clean):
            raise FloatingPointError(f"Step {i + 1} gave values that are not numbers. Lower the strength of the LoRA. Without a LoRA, undo any overclocking and restart ComfyUI. If it happens again, a weights file is damaged: delete it and download it again.")
        known = len(x[0]) // m                                                              # ideas, with this one
        if known > 1 and solver.startswith("uni_pc"):                                       # the step before, once more
            now, then = shares(solver, levels[0], i - 1, known - 1, True), shares(solver, levels[0], i - 1, known - 1)
            for state, d in zip(x, clean):
                for j, level in enumerate(levels):
                    ideas = [*state[m + j::m][:len(now) - 1], d[j]]
                    state[j] = state[j] + (1 - level[i] / level[i - 1]) * sum((a - b) * y for a, b, y in zip(now, [*then, 0., 0.], ideas))
        parts = shares(solver, levels[0], i, known)
        for state, d in zip(x, clean):
            for j, level in enumerate(levels):
                r, d_ = level[i + 1] / t[j], d[j] if len(parts) == 1 else sum(a * y for a, y in zip(parts, [d[j], *state[m + j::m]]))
                state[j] = state[j] * r + d_ * (1 - r)
            if solver != "euler":
                state[m:] = [*d, *state[m:]][:m * (SOLVERS[solver] if solver.startswith("uni_pc") else 1)]
        if offer:
            offer.heard(i + 1, [(d[0], d[-1]) for d in clean])
        after(i, [d[0] for d in clean])
        old = x
        if ctl and ctl.requested:
            clips, x, active = C.drop(ctl, clips, x, active, i + 1)
            if not clips:
                break
            rough = [clip.rough if loose else frames for clip in clips]
        if i + 2 < len(levels[0]):
            keep(i + 1, x)
        if offer and offer.wanted and levels[0][i + 1] > 0:
            offer.taken = i + 1
            return [d for state, d in zip(old, clean) if any(state is one for one in x)]
    return [state[:m] for state in x]
