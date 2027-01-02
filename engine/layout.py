# Adapted from Sand AI's MAGI-2 (data_proxy.py, magi2.py) through ComfyUI-MAGI2Wrapper (sampler.py): one clip, with the references beside their own kind.
# Copyright (c) 2026 SandAI. All Rights Reserved. Use is governed by the license in the LICENSE file of this pack.
"""Facts about the model, and where its tokens sit: video first, then sound, then text. Reference pictures and videos stand behind the
video, reference sounds behind the sound. The model's attention knows no order of rows: only their positions count."""
import hashlib
import math
import os

import torch

WIDTH, STREAMS = 6144, 4                  # features of a token, residual streams
LAYERS, EXPERT_LAYERS = 40, range(2, 38)
HEADS, EXPERTS = 16, 256                  # per layer with experts, per head
ROUTE_SCALE = 5.16
SHIFT, SOUND_SHIFT = 7.0, 3.0             # of the noise schedule
FPS, STEPS = 12.5, 16                     # defaults
SOUND_FPS, TIME_FPS = 43.066, 5.0
LONG, KNOWN, WAVE = 30.5, 30., 4              # seconds up to which every clip has the times that the model learned, what a longer one is told, and the first wave of time that it slows down: see rope()
WIDE, TOLD = 128, 120                     # tokens of 16 pixels on the longer side of a picture: up to which it has the places that the model learned, and how many a larger one is told at most
SLOWER = (0., 0., 0., .2, 1.25) + (1.,) * 7     # how much of that each of the 12 waves gets, the fastest first: see rope()
STILL = 2                                 # frames at the end of every clip that nearly stand still
ALONE = 4                                 # latent frames that one picture is made with. Alone, the model covers it with a fine pattern of dots


def lengths(seconds, fps=FPS):
    """Latent frames and sound tokens of a clip."""
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)                      # the model's own rule
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    return video, max(1, math.ceil((1 + 4 * (video - 1) + tail) / fps * 44100 / 1024))


# What the attention node takes for everything that is left automatic, for each method. The only place for these numbers: saved workflows with automatic values follow it.
# lora: (steps, first): with a LoRA, a clip of at most so many steps starts at this step instead. (0, 0): never
# start: sixteenths of a clip's steps that keep full attention, 6 is step 7 of 16. Started at step 1, a clip becomes another one, even with a small error
BEST = {
    "mamad": dict(start=6, full_layers=(0, 1, 38, 39), lora=(0, 0)),
    "spark": dict(start=6, full_layers=(0, 1, 38, 39), keep=.3),
    "sol": dict(start=6, full_layers=(0, 1, 38, 39), tau=.9, tau_noise=0., extra_tokens=256),
    "spark adaptive": dict(start=6, full_layers=(0, 1, 38, 39), tau=.9, tau_noise=0.),          # tau: about as many exact pairs as spark with keep .3 (27%, one clip)
    **{name: dict(start=0, full_layers=()) for name in ("flash (exact)", "sageattention 2 (8-bit)", "sageattention 3 (4-bit)", "kitchen (8-bit)")},          # other_attention.py: they leave nothing out
}
UNUSED = dict(tau=.9, tau_noise=0., keep=.3, extra_tokens=256)         # for a method that has no such number in its row: it does nothing there


def attention_settings(method, tau=0., tau_noise=-1., keep=0., extra_tokens="auto", first_step=0, last_step=10000, full_layers="auto"):
    """The inputs of the attention node with every automatic one filled in, and the names of those that were set. Automatic: what is the default here, or None.
    first_step stays 0 if it is automatic, because it follows from the number of steps: first_step() below."""
    word = lambda x: isinstance(x, str) and x.strip().lower() == "auto"
    given = dict(tau=tau or None, tau_noise=None if tau_noise is None or tau_noise < 0 else tau_noise, keep=keep if keep and keep > 0 else None, extra_tokens=None if word(extra_tokens) else extra_tokens,
                 first_step=first_step or None, last_step=None if last_step is None or last_step >= 10000 else last_step, full_layers=None if word(full_layers) else full_layers)
    best = {**UNUSED, "first_step": 0, "last_step": 10000, **BEST.get(method, BEST["spark"])}
    return {name: best[name] if value is None else value for name, value in given.items()}, tuple(name for name, value in given.items() if value is not None)


def pace(steps, short=0):
    """Where every step begins, from 1, pure noise, to 0, the finished clip, before the shift. short: so many steps at the start are as long as in a clip of 16 steps, because no LoRA helps
    them. The others share the rest. With 16 steps or more, all are equal."""
    if not 0 < short < steps < STEPS:
        return [1 - i / steps for i in range(steps + 1)]
    return [1 - i / STEPS for i in range(short)] + [(1 - short / STEPS) * (1 - i / (steps - short)) for i in range(steps - short + 1)]


def first_step(method, steps, lora=False, short=0):
    """The first step with cheaper attention if the node is set to 0: the same point of the clip for every number of steps, or an earlier one with a LoRA and few steps.
    short: steps before a LoRA starts, see pace()."""
    if 0 < short < steps < STEPS:                                    # the steps differ in length: the one that begins nearest to this point
        even, at = pace(steps, short), 1 - BEST.get(method, BEST["spark"])["start"] / 16
        return 1 + min(range(steps), key=lambda i: (round(abs(even[i] - at), 9), -i))
    best = BEST.get(method, BEST["spark"])
    most, at = best.get("lora", (0, 0))
    return min(at, steps) if lora and steps <= most else 1 + int(best["start"] * steps / 16 + .5)


def lora_start():
    """The rule of BEST in words, for the report and the node."""
    most, at = BEST["mamad"]["lora"]
    return f" With a LoRA and up to {most} steps, Mamad-Attn starts at step {at}." if most else ""


def with_last(frames, first):
    """(latent frames, still frames at the end, extra frames at the beginning) of a clip of so many frames that ends on a given picture.
    The last latent frame stands for four frames: blends with the clip and the picture itself. Decode removes all four, because the clip's own contrast can differ from the picture's. Without a first picture, the model puts the last one at the
    beginning too: at least five frames more are made there, and they go."""
    if first:
        return max(2, round((frames + 7) / 4)), 4, 0                   # up to two frames longer or shorter than asked
    n = math.ceil(frames - 1e-6)
    video = max(4, math.ceil((n + 12) / 4))
    return video, 4, 4 * video - 7 - n


def clip_frames(seconds, fps, first=False, last=False):
    """(latent frames, still frames at the end, extra frames at the beginning) as 'Empty Latent' makes them. Decode takes the extra ones away again. 0 seconds: one picture, the first of ALONE latent frames.
    first, last: whether a first and a last picture are given."""
    if last:
        return with_last(seconds * fps, first)
    return (lengths(seconds + (STILL + (fps == 25)) / fps, fps)[0], STILL, 0) if seconds else (ALONE, 4 * ALONE - 4, 0)


def exact_frames(count, fps, first=False, last=False):
    """As clip_frames(), for a clip of exactly so many frames: what the model makes beyond them counts as still frames, which Decode takes away. 1: one picture."""
    frames, still, lead = clip_frames(count / fps if count > 1 or last else 0, fps, first, last)
    if first and last:
        frames = max(2, math.ceil((count + 7) / 4))
    return frames, 4 * frames - 3 - lead - count, lead


def token_count(width, height, seconds, text, fps=FPS, refs=None):
    """All tokens of a clip. text: how many the prompt has. refs: reference latents, which add their own."""
    from .references import count
    video, sound = lengths(seconds, fps)
    return video * (width // 16) * (height // 16) + sound + text + count(refs)


def noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


def tokens(latent):
    """[C, T, H, W] -> [T * H * W, C]"""
    return latent.flatten(1).transpose(0, 1)


def time_features(dim, position):
    position, half = position.float() * 1000.0, dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _grid(shape, ref, group, times, device, text=False):
    """[n, 10]: position in the text order, then t, h, w, the grid's size and the size it is scaled to."""
    T, H, W = shape
    axes = [torch.arange(n, device=device, dtype=torch.float32) for n in shape]
    if times is not None:
        axes[0] = times.float()
    thw = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    n = len(thw)
    order = torch.arange(group, group + n, device=device) if text else torch.full((n,), group, device=device)
    meta = torch.tensor([T, H, W, *ref], device=device, dtype=torch.float32).expand(n, -1)
    return torch.cat([order[:, None].float(), torch.zeros_like(thw) if text else thw, meta], dim=-1)


def _video_seconds(T, fps):
    return (1.0 + (T - 1) * 4) / fps


def _video_times(T, fps, seconds, device):
    zero = torch.zeros(1, device=device)
    if T == 1:
        return zero
    share = (seconds - 1.0 / fps) / (T - 1)    # the first latent is one frame, the others share the rest of the clip
    return torch.cat([zero, 1.0 / fps + share * (torch.arange(T - 1, device=device, dtype=torch.float32) + 0.5)]) * TIME_FPS


def _references(refs, group, start, device, grid=None, at=(0., 0.)):
    """Positions of the reference pictures and videos, and of the reference sounds. Each reference has one place in the text order; in time
    they follow the clip one after the other, a second apart: first sounds, then pictures, then videos, each with its own sound.
    With refs.before, the last video is the clip's own past: on its timeline, in its text order, and its picture as large as the clip's, whatever its size. at: where on the timeline its pictures and its sound begin."""
    past = len(refs.videos) - 1 if getattr(refs, "before", None) is not None else None
    tracks, seen, heard = {p: i for i, p in enumerate(refs.audio_parents) if p != -1}, [], [None] * len(refs.audios)

    def hear(i):
        n = len(refs.audios[i])
        heard[i] = _grid((n, 1, 1), (n, 1, 1), group, start + (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (1.0 / SOUND_FPS) * TIME_FPS, device)
        return n / SOUND_FPS

    def after(seconds):
        nonlocal group, start
        group, start = group + 1, start + (seconds + 1.0) * TIME_FPS

    for i, parent in enumerate(refs.audio_parents):
        if parent == -1:
            after(hear(i))
    for x in refs.images:
        seen.append(_grid((1, *x.shape[2:]), (1, *x.shape[2:]), group, torch.tensor([start], device=device), device))
        after(0.0)
    for i, x in enumerate(refs.videos):
        shape, seconds = tuple(x.shape[1:]), _video_seconds(x.shape[1], refs.video_fps[i])
        if i == past:
            seen.append(_grid(shape, (shape[0], *grid[1:]), 0, at[0] + _video_times(shape[0], refs.video_fps[i], seconds, device), device))
            if i in tracks:
                n = len(refs.audios[tracks[i]])
                heard[tracks[i]] = _grid((n, 1, 1), (n, 1, 1), 1, at[1] + (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / SOUND_FPS * TIME_FPS, device)
            continue
        seen.append(_grid(shape, shape, group, start + _video_times(shape[0], refs.video_fps[i], seconds, device), device))
        after(max(seconds, hear(tracks[i])) if i in tracks else seconds)
    return seen, heard


def rope(grid, sound, text, device, fps=FPS, refs=None):
    """[tokens, 96]: sines, then cosines, of every token's position."""
    T, H, W = grid
    seconds, before = max(_video_seconds(T, fps), sound / SOUND_FPS), getattr(refs, "before", None) or 0.0
    length, at = before + seconds, (0., 0.)
    if before and getattr(refs, "later", False):                    # the memory lies behind the clip: its first picture is the clip's last one, its sound goes on where the clip's ends
        before, at = 0.0, ((seconds - 1.0 / fps) * TIME_FPS, seconds * TIME_FPS)
    times = before * TIME_FPS + _video_times(T, fps, seconds, device)
    heard = before * TIME_FPS + (torch.arange(sound, device=device, dtype=torch.float32) + 0.5) * (seconds / sound) * TIME_FPS
    more = _references(refs, 3 + text, (length + 1.0) * TIME_FPS, device, grid, at) if refs else ([], [])
    coords = torch.cat([_grid((T, H, W), (T, H, W), 0, times, device), *more[0], _grid((sound, 1, 1), (sound, 1, 1), 1, heard, device), *more[1],
                        _grid((text, 1, 1), (1, 1, 1), 2, None, device, text=True)])
    thw, sizes, refs = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    pos = torch.cat([coords[:, :1], (thw - centers) * scales], dim=-1)
    bands = (1.0 / (10000.0 ** (torch.arange(0, 12, dtype=torch.int64).to(torch.float32) / 12))).to(device)  # 4 axes x 12, sine and cosine: 96
    proj = pos.unsqueeze(-1) * bands
    longest = refs[:, 1:].amax(1)                                    # the longer side of the picture that each token belongs to
    if longest.max() > WIDE and os.environ.get("MAGI2_WIDE") != "0":
        # In the first five waves, two places 1,920 pixels apart look nearly the same, and the model never had to tell them apart: a poster of 2,448 pixels had its title twice. So in a larger picture the slow waves run slower, and none of them comes round again.
        # The three fastest keep their pace, or the picture gets soft. Seen at 3840x2160 and 4096x4096: with only the last eight slower, a sign came again 900 pixels below itself; with every wave a little slower than the one before, a strip of the right half came again at the left.
        share = torch.where(longest > WIDE, (TOLD - 1) / (longest - 1), 1.)
        proj[:, 2:] *= share[:, None, None] ** torch.tensor(SLOWER, device=device)
    if length > LONG and os.environ.get("MAGI2_LONG_TIMES") != "0":  # MAGI-2 learned clips of up to 30 s. A longer one is told as if it took 30 s: these waves run slower, so none of them repeats or reaches values that the model never saw. long_times.py does the same with the prompt
        proj[:, 1, WAVE:] = pos[:, 1:2] * bands[WAVE:] * (KNOWN / length)
    return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1).float()
