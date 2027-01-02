"""The whole video is given to the sampler. Only the sound starts from noise that the model can change, or from the old sound with some noise."""
import math

import torch
from torch.nn.functional import interpolate

from . import actual, ear_vae, improve, kept_inputs, own_noise, references, settings
from .continued import Before, pieces, steady, whole
from .inputs import STATS, _resample, wan
from .layout import SHIFT, SOUND_SHIFT, STILL, clip_frames, lengths, noise
from .loader import fewer_threads
from .when import short_steps
from .. import nodes

TOKEN = 1024                                                         # samples of a sound token
NO_SOUND = "strength below 1 begins from the old sound, and there is none. Connect 'samples' of the sampler, or the audio, to old_sound. Or set strength to 1."


def pictures(video, fps, longest_side, rate, check, heard=None):
    """Read the video once. Keep only the small pictures at the model's rate. heard: a list that gets [wave, sample rate] of the video's own sound. None: it isn't read."""
    video = steady(video)
    if not isinstance(video, torch.Tensor):
        if (hasattr(video, "_decode_frames") or hasattr(video, "pieces")) and hasattr(video, "get_frame_rate"):
            fps = video.get_frame_rate()
        else:
            parts = video.get_components()
            fps, video = parts.frame_rate, parts.images
            if heard is not None and parts.audio is not None:
                heard[:] = parts.audio["waveform"], parts.audio["sample_rate"]
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise settings.SetupError("The video does not say how many frames it has per second. Connect its images to 'MAGI-2 Home New Sound' and set fps.")
    count, index, small = 0, 0, []
    for group in pieces(video, heard, n=8):
        check()
        if group.ndim != 4 or group.shape[-1] != 3 or not all(group.shape[1:3]):
            raise settings.SetupError("What is connected to 'MAGI-2 Home New Sound' is no video. Connect 'Load Video', or the images from a decoder.")
        h, w = group.shape[1:3]
        scale = min(1., longest_side / max(w, h))
        size = tuple(max(1, round(d * scale / 16)) * 16 for d in (h, w))
        # Sample at the centre of each interval. Keep the final source frame for padding a partial interval.
        take = []
        while (at := math.floor((index + .5) * fps / rate)) < count + len(group):
            take.append(at - count)
            index += 1
        count += len(group)
        if len(group):
            x = group.movedim(-1, 1).float()
            if size != (h, w):
                x = interpolate(x, size=size, mode="bilinear", antialias=True)
            x = x.movedim(1, -1).cpu()
            if take:
                small.append(x[take])
            last = x[-1:]
    if not count:
        raise settings.SetupError("The video has no pictures. Choose another file, or check what is connected to video.")
    seconds = count / fps
    frames = 4 * (clip_frames(seconds, rate)[0] - 1) + 1
    small.append(last.expand(frames - index, -1, -1, -1))
    return torch.cat(small), seconds


def given(video, fps, longest_side, rate, vae, check, say, heard=None):
    """Every frame at time zero in every step, in the same form that inputs.kept gives the sampler."""
    frames, seconds = pictures(video, fps, longest_side, rate, check, heard)
    h, w = frames.shape[1:3]
    say(f"New Sound: {seconds:.3f} s, the model sees {w} x {h} at {rate:g} fps.")
    z = wan(vae, frames)
    if tuple(z.shape) != (48, (len(frames) + 3) // 4, h // 16, w // 16):
        raise settings.SetupError(nodes.WRONG_VAE)
    return {i: z[:, i:i + 1] for i in range(z.shape[1])}, seconds, w, h


def on(x, n):
    """[m, ...] -> [n, ...]. Behind the end it runs backwards: the model makes a little more than the video has, and shall notice no cut there."""
    at = torch.arange(n) % (2 * len(x))
    return x[torch.where(at < len(x), at, 2 * len(x) - 1 - at)]


def old(source, seconds, tokens, file):
    """The sound to begin from, as normalised latents [tokens, 64]. source: AUDIO, or what a sampler made: then nothing is lost by decoding and encoding."""
    if isinstance(source, tuple) or isinstance(source, dict) and ("samples" in source or "video_lat" in source):
        clip = nodes._samples(source)[0]
        if isinstance(clip.own, Before) or getattr(clip.own, "finish", None):
            raise settings.SetupError("old_sound: this clip holds parts of an older one. Connect 'audio' of 'MAGI-2 Home Decode' instead of the sampler.")
        x = clip[1].detach().float().cpu()[round(clip.lead / clip[2] * references.SOUND_HZ / TOKEN):]
        if not len(x):
            raise settings.SetupError(NO_SOUND)
        return on(x, tokens)
    try:
        track = references.sound(source)
    except Exception as e:                                           # VideoHelperSuite reads the sound only now, and fails if its video has none
        raise settings.SetupError(NO_SOUND) from e
    if not track.waveform.numel():
        raise settings.SetupError(NO_SOUND)
    part = whole(track, seconds)
    if not part.shape[-1]:
        raise settings.SetupError(NO_SOUND)
    wave = _resample(part, track.sample_rate, references.SOUND_HZ).expand(2, -1)
    if not wave.shape[-1]:
        raise settings.SetupError(NO_SOUND)
    return kept_inputs.sound(file, STATS, on(wave.T, tokens * TOKEN).T.contiguous())[:tokens]


def again(model, steps, strength):
    """(model with its LoRAs, noise levels of video and sound) for a sound that begins from the old one. As with ComfyUI's denoise, all steps are made, from this point of a longer way on."""
    even = [strength * (1 - i / steps) for i in range(steps + 1)]
    curve = lambda shift: tuple(shift * t / (1 + (shift - 1) * t) for t in even)
    specs = model.get("loras") or []
    return dict(model, loras=improve.loras(specs, max(steps, int(steps / strength)), short_steps(specs), even)), (curve(SHIFT), curve(SOUND_SHIFT))


def generate(home, model, positive, vae, video, seed, steps, fps, longest_side, model_fps, quality, ref_latents, node_id, strength=1., old_sound=None):
    from comfy import model_management as mm
    from comfy.utils import ProgressBar

    if getattr(vae, "latent_channels", 48) != 48:
        raise settings.SetupError(nodes.WRONG_VAE)
    file = nodes._part("ear_vae.pyt", "makes the sound")
    texts, rate = nodes._embeddings(positive), float(model_fps)
    check = mm.throw_exception_if_processing_interrupted
    for line in getattr(ref_latents, "notes", ()):
        settings.note(line)
    if model.get("small"):
        settings.changed("New Sound uses longest_side throughout. Small Steps is skipped because all pictures are given.")
    heard, levels = None, None
    if strength < 1:
        if old_sound is None and isinstance(video, torch.Tensor):
            raise settings.SetupError(NO_SOUND)
        heard = [] if old_sound is None else None
        model, levels = again(model, steps, strength)
        settings.note(f"strength {strength:g}: {steps} steps, from the old sound with noise level {levels[1][0]:.2f} on.")
    elif old_sound is not None:
        settings.changed("old_sound is not used, because strength is 1. To keep the words and their timing, try 0.6.")
    with torch.inference_mode(), fewer_threads():
        keep, seconds, w, h = given(video, fps, longest_side, rate, vae, check, nodes._say(node_id), heard)
        if heard is not None:
            if not heard:
                raise settings.SetupError(NO_SOUND)
            old_sound = dict(waveform=heard[0], sample_rate=heard[1])
    # _begin adds STILL frames. Use the same length as Empty Latent, including the extra tick at 25 fps.
    duration = seconds + (rate == 25) / rate
    begun = {}
    if levels:
        frames, tokens = lengths(duration + STILL / rate, rate)
        with fewer_threads():
            x = old(old_sound, seconds, tokens, file)
        start = levels[1][0]
        rough = own_noise.fresh(lambda name: [torch.zeros(len(texts), 0), torch.stack([noise((tokens, 64), seed + i, "base_audio" + name, "cpu").T for i in range(len(texts))])], references.latents(ref_latents),
                                [[None] * len(texts), [x.T] * len(texts)])[1]
        begun = dict(noise=[(torch.zeros(48, frames, h // 16, w // 16), start * one.T.contiguous() + (1 - start) * x) for one in rough])
    bar = ProgressBar(steps, node_id=node_id)
    with actual.timed(node_id):
        session, options = home._begin(model, duration, rate, steps, "auto", SHIFT, SOUND_SHIFT, node_id, levels=levels,
                                       width=w, height=h, quality=quality, refs=references.latents(ref_latents))
        made = session.run(texts, seed=[seed + i for i in range(len(texts))], frames=keep, check=check,
                           progress=lambda done, total, clean: bar.update_absolute(done, total), **begun, **options)
        report = home._end(session)
    sounds = [sound for _, sound in made]
    del keep, made
    tracks, notes = [], []
    mm = nodes._empty_card()
    try:
        with torch.inference_mode(), fewer_threads():
            for number, sound in enumerate(sounds, 1):
                check()
                wave = ear_vae.decode(file, STATS, sound, mm.get_torch_device(), interrupt=check)
                wave = wave[..., :round(seconds * references.SOUND_HZ)]
                peak = float(wave.abs().max())
                if not math.isfinite(peak):
                    raise FloatingPointError(f"New Sound: sound {number} is broken. Press Run again. If it happens again, delete ear_vae.pyt and press Download in 'Load Model'.")
                if peak > 1:
                    gain = .99 / peak
                    wave = wave * gain
                    line = f"Track {number}: peak {peak:.3f}. Lowered both channels by {-20 * math.log10(gain):.2f} dB to avoid clipping."
                    nodes._say(node_id)(line)
                    notes.append(line)
                tracks.append(dict(waveform=wave, sample_rate=references.SOUND_HZ))
    finally:
        mm.soft_empty_cache()
    return tracks, "\n".join([f"New Sound: {seconds:.3f} s at {references.SOUND_HZ} Hz.", *notes, report])
