"""MAGI-2 behind ComfyUI's own nodes: a CLIP for 'CLIP Text Encode', a MODEL for 'KSampler' and 'SamplerCustomAdvanced',
and a VAE for 'VAE Decode Audio'. None of them loads anything before a node uses it.

The usual clip runs through our own loop. With any other sampler, cfg, mask or part of the steps, ComfyUI's sampler leads and our engine computes the model."""
import logging
import time

import torch

from ..nodes import HERE, SEED, STILL, MAGI2HomeLoadLoRA, MAGI2HomeSampler, MAGI2HomeTextEncode, BESIDE, WITH, _empty_card, _own_sound, _part, _with_lora, TEXTS, _plain, _text_instead, _text_path, _embeddings, conditioning, look_ahead
from . import cancel as C, continued, early as E, improve, last_clips, long_times, own_noise, usual_loras
from .actual import timed
from .against import KEY as AGAINST, into
from .alisson import Samples, carried, check_layer, ids, numbers, own_encoder
from .inputs import INPUTS, NOTES, REFS, kept, put_in
from .layout import SHIFT, SOUND_SHIFT, clip_frames, exact_frames, lengths, noise as seeded
from .labels import lost
from .references import latents
from .report import Changed
from .settings import TEXT_FILE, TEXT_OWN, bits_per_pass, changed, not_tested, note
from .small import choose, for_clips, say_untested
from .steps import SOLVERS, schedule
from .text import LAYERS, WIDTH
from .when import behind, for_passes, length_note, short_steps
from .preview import Player

log = logging.getLogger("MAGI-2 Home")
LORAS = "magi2_home_loras"                                           # in the options of a MODEL: LoRAs added behind the node that made it
MARK = "magi2_text"                                                  # on every conditioning that our CLIP made
WRONG_TEXT = "This text was not encoded for MAGI-2. Connect CLIP of 'MAGI-2 Home for KSampler' to 'CLIP Text Encode'."
OTHER_TEXT = "This text was not encoded by our nodes. Its size fits, so the clip is made, but it may not follow the prompt. For MAGI-2's own way, connect CLIP of 'MAGI-2 Home for KSampler' to 'CLIP Text Encode'."


# ---- the text

class Clip:
    """What ComfyUI's text nodes call on a CLIP. One layer of the encoder is on the card at a time, and next to nothing in RAM."""
    def __init__(self, path):
        self.path = path

    def clone(self, *args, **kwargs):
        return Clip(self.path)

    def tokenize(self, text, *args, skip_template=False, **kwargs):
        if skip_template:                                            # MAGI-2-ComfyUI puts the frame around the prompt itself
            from .text import MODEL, _qwen
            return numbers(_qwen()[0].Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer, text)
        missing = lost(text) if isinstance(text, str) else ()
        if missing:
            not_tested(f"The prompt names {', '.join(missing)}, but 'CLIP Text Encode' sees no references. 'MAGI-2 Home Text Encode' does.")
        text, latest = long_times.told(text)                         # a clip over 30 s in one go
        if latest:
            note(long_times.line(latest))
        return {"magi2": text}                                       # encode() splits the words itself, in MAGI-2's own frame

    def clip_layer(self, layer):
        check_layer(layer)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        from comfy.utils import ProgressBar
        from comfy import model_management as mm
        from . import kept_texts, report
        from .text import encode
        if self.path is None:
            raise FileNotFoundError("qwen3.5_27b_w4a8_int.safetensors (18.3 GB) was not found. Press Download in Load Model, or get it from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI, put it in models/text_encoders and refresh the page.")
        start, bar = time.time(), ProgressBar(LAYERS)

        def make(some):
            _empty_card()
            return encode(self.path, some, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total))
        try:
            texts, made = kept_texts.encode(make, self.path, [tokens["magi2"] if "magi2" in tokens else ids(tokens)], (), mm.get_torch_device())
            report.parts["text_seconds"] = time.time() - start if made else None
        finally:
            mm.soft_empty_cache()
        return conditioning(texts, pooled_output=None, **{MARK: True}, **(add_dict or {}))

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False, **kwargs):
        text = self.encode_from_tokens_scheduled(tokens)[0][0]
        return {"cond": text, "pooled_output": None, MARK: True} if return_dict else (text, None) if return_pooled else text


# ---- the sound

class SoundVAE:
    """What ComfyUI's 'VAE Decode Audio' and 'VAE Encode Audio' call on a VAE. The file is open only while they work."""
    audio_sample_rate = audio_sample_rate_output = 44100
    latent_channels = 64

    def decode(self, latent, *args, **kwargs):
        """[1, 64, tokens] -> [1, samples, channels]"""
        from .ear_vae import decode
        if latent.ndim != 3 or latent.shape[1] != 64:
            _refuse("This is not a MAGI-2 sound. Connect audio_latent of 'Separate AV Latent'.")
        file, mm = _part("ear_vae.pyt", "makes the sound"), _empty_card()
        try:
            wave = torch.cat([decode(file, HERE / "engine" / "audio_latent_stats.safetensors", one.T.contiguous(), mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted).cpu()
                              for one in latent])
        finally:
            mm.soft_empty_cache()
        return wave.float().cpu().movedim(1, -1)

    def decode_tiled(self, latent, *args, **kwargs):                 # the whole sound fits on the card
        return self.decode(latent)

    def encode(self, wave, *args, **kwargs):
        """[clips, samples, channels] at 44.1 kHz -> [clips, 64, tokens]"""
        from . import kept_inputs, references as R
        if wave.ndim != 3:
            _refuse("This VAE is for MAGI-2's sound. For pictures, use 'Load VAE' with wan2.2_vae.safetensors.")
        if wave.shape[-1] > 2:
            note(R.mixed("The sound for 'VAE Encode Audio'", wave.shape[-1]))
        file = _part("ear_vae.pyt", "reads the sound")
        latent = torch.stack([kept_inputs.sound(file, HERE / "engine" / "audio_latent_stats.safetensors", R.fit_sound(R.Sound(R.stereo(one.float().cpu().T), 44100), None, max(R.LONGEST, len(one) / 44100))) for one in wave])
        return latent.mT.contiguous()


# ---- the model

CARRIES = {"lms": 3., "ab3": 3.9, "ipndm_v": 3.1, "cfgpp_ud10_ab": 2.5, "dpmpp_2s_ancestral_cfg_pp": 2.8}      # samplers that magnify the errors of 1 to 2 bits


def level_of(level, shift, other):
    """The noise level at the same place of a schedule with another shift."""
    even = level / (shift - (shift - 1) * level)
    return other * even / (1 + (other - 1) * even)


def sampling_model(files, quality="balanced", bits="auto", audio_shift=SOUND_SHIFT, home=None, refs=None):
    """A MODEL that holds no weights for ComfyUI to manage. files: what 'MAGI-2 Home Load Model' gives."""
    from comfy import conds, latent_formats, model_base, model_management as mm, model_patcher, supported_models_base
    from comfy.nested_tensor import NestedTensor
    from comfy.patcher_extension import WrappersMP
    from comfy.utils import pack_latents, unpack_latents

    class Config(supported_models_base.BASE):
        latent_format = latent_formats.Wan22
        sampling_settings = {"shift": SHIFT, "audio_shift": audio_shift}
        memory_usage_factor = 0.

    class MAGI2(model_base.BaseModel):
        """Between the steps, the sound is multiplied by shift / audio_shift. On the picture's noise levels it then moves exactly as the sound itself
        would on its own, so that every sampler and scheduler treats it right. ComfyUI does the same for MiniMax H3."""
        shifts, calls, call, texts, raw, progress, check, numbers, fps = (SHIFT, audio_shift), None, None, (), None, None, None, None, None            # fps: None if only the shapes can tell
        early = False                                                # the user ended the last clip before its last step
        levels = None                                                # of video and sound, if they don't belong to the same place of the schedule: 'Improve Clip' with a new sound
        new = None                                                   # [T, h, w] cells that begin from pure noise, although the others begin from a given clip: 'Camera Move'
        one_seed = False                                             # else every clip of a batch has the next seed

        def _both(self, latent, change, scale):
            if getattr(latent, "is_nested", False):
                video, sound, *rest = latent.unbind()
                return NestedTensor([change(video), sound * scale, *rest])
            shapes = self.latent_shapes or []
            if len(shapes) == 2 and latent.ndim == 3:                # both packed in one row
                video, sound = unpack_latents(latent, shapes)
                return pack_latents([change(video), sound * scale])[0]
            return change(latent)

        def process_latent_in(self, latent):
            return self._both(latent, super().process_latent_in, self.shifts[0] / self.shifts[1])

        def process_latent_out(self, latent):
            return self._both(latent, super().process_latent_out, self.shifts[1] / self.shifts[0])

        def memory_required(self, *args, **kwargs):
            return 0

        def get_dtype(self):
            return torch.float32

        def get_dtype_inference(self):
            return torch.float32

        def scale_latent_inpaint(self, latent_image=None, **kwargs):
            return latent_image                                      # what a mask keeps is given clean, at noise level 0: see _one()

        def extra_conds(self, **kwargs):
            out = {"c_crossattn": conds.CONDRegular(kwargs["cross_attn"])}
            if kwargs.get("denoise_mask") is not None:
                out["denoise_mask"] = conds.CONDRegular(kwargs["denoise_mask"])
            return out

        def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, denoise_mask=None, **kwargs):
            """What ComfyUI's samplers ask for: the model's idea of the finished clip. One pass of the model per clip and text."""
            done = []
            for i in range(len(x)):
                asked = x[i:i + 1], c_crossattn[i], None if denoise_mask is None else denoise_mask[i:i + 1]
                same = next((out for old, out in done if torch.equal(old[0], asked[0]) and old[1].shape == asked[1].shape and torch.equal(old[1], asked[1])), None)
                done.append((asked, self._one(asked[0], float(t[i]), *asked[1:]) if same is None else same))     # a negative prompt equal to the positive one costs nothing
            return torch.cat([out for _, out in done])

        def _one(self, x, level, text, mask):
            if level <= 0:
                return x
            if level > 1.0001:
                not_tested(f"The sampler asks for the noise level {level:.2f}, but MAGI-2 knows none above 1. Going on with 1.")
            level, shapes = min(level, 1.), [(1, *s[1:]) for s in self.latent_shapes]
            which = next((i for i, known in enumerate(self.texts) if known.shape == text.shape and torch.equal(known, text)), None)
            if which is None:
                which = len(self.texts)
                self.texts.append(text.clone())
            if self.call is None:                                    # the rehearsal
                self.calls.append(level)
                return torch.zeros_like(x)
            (shift, other), (video, sound) = self.shifts, (y[0] for y in unpack_latents(x, shapes))
            here = heard = level
            if mask is not None:                                     # every token has a level of its own
                here, heard = (level * y[0].mean(0) for y in unpack_latents(mask, shapes))
            even = heard / (shift - (shift - 1) * heard)
            back = other / shift * (1 + (shift - 1) * even) / (1 + (other - 1) * even)                           # the sound as the model knows it
            loud, sound = level_of(heard, shift, other), sound * back
            flat = lambda y: y.flatten() if torch.is_tensor(y) else y
            v, a = self.call(which, video, sound.T.contiguous(), flat(here), flat(loud))
            return pack_latents([(video - here * v)[None], ((sound - loud * a.T) * (shift / other))[None]])[0]

    m = MAGI2(Config({"disable_unet_model_creation": True}), model_base.ModelType.FLOW_AV)
    m.model_sampling.set_parameters(shift=SHIFT, audio_shift=audio_shift, timesteps=10080)    # so that 'simple' meets the model's own levels: 10080 / 16 is whole, 1000 / 16 is not
    m.home, m.settings = home or MAGI2HomeSampler(), dict(model=files, quality=quality, bits=bits, audio_shift=audio_shift, refs=latents(refs))
    patcher = model_patcher.ModelPatcher(m, load_device=mm.get_torch_device(), offload_device=torch.device("cpu"))
    usual_loras.install()
    patcher.add_wrapper(WrappersMP.OUTER_SAMPLE, _run)             # before ComfyUI makes room for a model or moves anything to the card
    return patcher


def _refuse(message):
    from .settings import SetupError
    raise SetupError(message)


RATE = "magi2_fps"                                                   # in a LATENT: its frames per second, if they are not one of the model's two
RATES = 12.5, 25., 24., 30., 15., 10., 8., 6.25, 5., 6., 12., 16., 20., 50., 60.            # the model's two, then other usual ones
_made = {}                                                           # (latent frames, sound tokens) -> fps of what 'Empty Latent' made: ComfyUI's own samplers pass on nothing but the numbers


def clip_fps(frames, sound, known=None):
    """The frame rate of a clip. known: what its LATENT says. Otherwise the sound's length tells: the first rate that fits exactly, or the nearer one of the model's two."""
    own = _made.get((frames, sound))
    return known or next((fps for fps in (*RATES[:2], *([own] if own else []), *RATES[2:]) if _sound(frames, fps) == sound), None) or min(RATES[:2], key=lambda fps: abs(_sound(frames, fps) - sound))


def samples_of(latent):
    """A LATENT -> a list with the Samples of every clip or picture in it. Without sound, it has 0 tokens."""
    from comfy.latent_formats import Wan22
    x = latent["samples"]
    nested = getattr(x, "is_nested", False)
    video = x.unbind()[0] if nested else x
    if video.ndim != 5 or video.shape[1] != 48:
        raise ValueError("This latent is not from MAGI-2. Connect the latent of a MAGI-2 sampler.")
    sound = x.unbind()[1] if nested else video.new_zeros(len(video), 64, 0)
    fps = clip_fps(video.shape[2], sound.shape[2], latent.get(RATE)) if nested else latent.get(RATE) or RATES[0]
    return [Samples.of(v, s.T.float().contiguous(), fps, **carried(latent)) for v, s in zip(Wan22().process_in(video.float()), sound)]


def _sound(frames, fps):
    """How long the sound latent of so many latent frames is."""
    return lengths(((frames - 1) * 4 + 1 + (fps == 25)) / fps, fps)[1]


def _node():
    try:
        from comfy_execution.utils import get_executing_context
        return get_executing_context().node_id
    except Exception:                                                # only for the messages under the node
        return None


def _check(guider, shapes):
    """Refuses what cannot work, before anything is loaded."""
    if len(shapes[0]) != 5 or shapes[0][1] != 48 or len(shapes) > 2 or (len(shapes) == 2 and shapes[1][1] != 64):
        _refuse("This latent does not fit MAGI-2. Use 'MAGI-2 Home Empty Latent', or a video latent for Wan 2.2 with 48 channels.")
    for cond in (c for part in guider.conds.values() for c in part):
        text = cond.get("cross_attn")
        if text is None or text.shape[-1] != WIDTH:
            _refuse(WRONG_TEXT)
        if "pooled_output" in cond and not cond.get(MARK):           # 'Load CLIP' reads Qwen3.5 in another way
            not_tested(OTHER_TEXT)
        if cond.get("control") is not None:
            not_tested("There is no ControlNet for MAGI-2: the 'Apply ControlNet' node has no effect.")
            for name in ("control", "control_apply_to_uncond"):      # in this run's own copy
                cond.pop(name, None)
        if "area" in cond or "mask" in cond:
            not_tested("MAGI-2 cannot limit a prompt to a part of the picture: the area or mask of the prompt has no effect.")
            for name in ("area", "mask", "mask_strength", "set_area_to_bounds"):
                cond.pop(name, None)


def _solver(sampler):
    """The name of ComfyUI's sampler if our own loop can take its steps, else None."""
    from comfy.extra_samplers import uni_pc
    from comfy.k_diffusion import sampling
    function = getattr(sampler, "sampler_function", None)
    if function is None or getattr(sampler, "extra_options", None) or getattr(sampler, "inpaint_options", None):
        return None
    theirs = {"uni_pc": getattr(uni_pc, "sample_unipc", None), "uni_pc_bh2": getattr(uni_pc, "sample_unipc_bh2", None)}
    return next((name for name in SOLVERS if function is (theirs.get(name) or getattr(sampling, f"sample_{name}", None))), None)


def _own_way(guider, sampler, sigmas, mask, shapes):
    """Whether our own loop can make this clip: euler or another of SOLVERS, one prompt, cfg 1, all steps to the end, nothing in between from other nodes."""
    from comfy.patcher_extension import WrappersMP
    from comfy.samplers import CFGGuider
    options = guider.model_options
    extra = {k: v for k, v in options.get("transformer_options", {}).get("wrappers", {}).items() if k != WrappersMP.OUTER_SAMPLE and any(v.values())}
    positive = guider.conds.get("positive", ())
    return (_solver(sampler) and guider.cfg == 1 and type(guider).predict_noise is CFGGuider.predict_noise and not set(guider.conds) - {"positive", "negative"} and not extra
            and not set(options) - {"transformer_options", "to_load_options"} and len(positive) == 1 and not set(positive[0]) - {"cross_attn", "pooled_output", MARK, TEXTS, AGAINST, "uuid", "model_conds"}
            and len(sigmas) > 1 and 0 < sigmas[0] <= 1 and sigmas[-1] == 0 and bool((sigmas[:-1] > sigmas[1:]).all())
            and (mask is None or kept(mask) is not None))


# ---- several clips

def prompts_of(positive):
    """The prompts of a CONDITIONING, or of its copy in a guider, if it holds several."""
    if isinstance(positive, dict):                                   # of another MAGI-2 pack
        texts = positive.get("texts") or ()
    else:
        only = positive[0] if isinstance(positive, (list, tuple)) and len(positive) == 1 else {}
        texts = (only if isinstance(only, dict) else only[1]).get(TEXTS) or ()
    return list(texts) if len(texts) > 1 else []


def clips_of(latent, which):
    """A LATENT with these clips of `latent`, counted in turn: 3 is the first again if there are 3."""
    from comfy.nested_tensor import NestedTensor
    parts = lambda x: x.unbind() if getattr(x, "is_nested", False) else [x]
    n = len(parts(latent["samples"])[0])
    at = torch.tensor([i % n for i in which])

    def take(x):
        found = [y[at.to(y.device)] if len(y) == n else y for y in parts(x)]
        return NestedTensor(found) if getattr(x, "is_nested", False) else found[0]
    return {k: take(v) if k in ("samples", "noise_mask") and v is not None else v for k, v in latent.items()}


def clip_count(clips, prompts):
    """How many clips to make from a batch of `clips` with this many prompts: every prompt and every clip of the batch is used."""
    if prompts > 1 and prompts != clips:
        if prompts > clips:
            changed(f"batch_size: {prompts} clips instead of {clips}, one per prompt." + (" The clips of the batch are used in turn." if clips > 1 else ""))
        else:
            note(f"There are {prompts} prompts for {clips} clips: they are used in turn.", log.warning)
    return max(clips, prompts)


def only(mask, numbers, count):
    """The noise mask of these clips, out of `count`. One mask for all stays."""
    if getattr(mask, "is_nested", False):
        from comfy.nested_tensor import NestedTensor
        return NestedTensor([only(part, numbers, count) for part in mask.unbind()])
    return mask[numbers] if len(mask) == count else mask


def _each(executor, guider, noise, latent, sampler, sigmas, mask, callback, quiet, seed, shapes):
    """Clips that our own loop cannot compute side by side: one after the other, each as it comes out alone."""
    m, count = guider.model_patcher.model, shapes[0][0]
    note(f"The {count} clips are computed one after the other. Side by side needs cfg 1, all steps, the same given pictures and sound, and the sampler euler, uni_pc, res_multistep or dpmpp_2m; 'MAGI-2 Home Run Together' does it with any settings.", log.warning)
    if guider.cfg != 1:
        not_tested("Several clips with cfg above 1 are not tested yet.")
    conds, whole, out, raw, reports, last, left = guider.conds, m.progress, [], [], [], [], []
    cut = lambda x, i: None if x is None else x[i:i + 1] if len(x) == count else x
    from comfy.model_management import throw_exception_if_processing_interrupted as interrupted
    try:
        with C.in_turn(_node(), count) as ctl:
            for i in range(count):
                if ctl.take([i], None):                              # stopped before its turn
                    reports.append(C.note(i))
                    continue
                if out and m.early:                                  # 'Take it now' ends the run
                    reports.append(f"Clip {i + 1} was not begun.")
                    continue
                guider.conds = {k: [c.copy() for c in part] for k, part in conds.items()}
                for k, part in guider.conds.items():
                    several = prompts_of(part)
                    if several:
                        part[0]["cross_attn"] = several[i % len(several)][None].float()
                        part[0].pop(TEXTS)

                def show(step, clean, x, total):
                    last[len(out):] = [(clean, x, total)]
                    callback(i * total + step, clean, x, count * total)

                def check():
                    interrupted()
                    if ctl.requested and ctl.take([i], None):
                        raise C.ClipStopped("The clip was stopped.")
                if whole is not None:
                    m.progress = lambda done, total, clean: whole(i * total + done, count * total, clean)
                m.check = check
                try:
                    out.append(_sample(executor, cut(noise, i), cut(latent, i), sampler, sigmas, cut(mask, i), callback and show, quiet, None if seed is None else seed + i, latent_shapes=[(1, *s[1:]) for s in shapes]))
                except C.ClipStopped:
                    reports.append(C.note(i))
                    log.info(reports[-1])
                    continue
                ctl.mark_done([i])
                left.append(i)
                raw += m.raw or ()
                reports.append(f"Clip {i + 1} of {count}\n{m.report}")
    finally:
        guider.conds, m.progress, m.latent_shapes, m.check = conds, whole, shapes, None
    if not out:
        C.stop()
    if len(out) < count:
        m.numbers = left
        reports.insert(0, C.stayed(left))
        count, last = len(out), last[:len(out)]
    m.raw, m.report = raw if len(raw) == count else None, "\n\n\n".join(reports)
    if len(last) == count:                                           # ComfyUI keeps the last picture that it saw: that of all clips
        callback(count * last[0][2] - 1, *(torch.cat([one[k] for one in last]) for k in (0, 1)), count * last[0][2])
    return torch.cat(out)


def _other_sound(executor, need, noise, latent, sampler, sigmas, mask, callback, quiet, seed, shapes):
    """A sound latent of another length than the video's: the clip is made with the sound that belongs to it, and the latent comes back as long as it was."""
    from comfy.utils import pack_latents, unpack_latents
    m, have, new = executor.class_obj.model_patcher.model, shapes[1][2], [shapes[0], (*shapes[1][:2], need)]
    changed(f"The sound latent has {have} steps, but {need} belong to this video. The clip is made with {need}. In the latent, " + ("the end of the sound is cut off." if have < need else "the rest stays empty."))

    def fit(x, fill, old, length):
        if x is None:
            return None
        video, sound = unpack_latents(x, old)
        return pack_latents([video, torch.cat((sound[:, :, :length], fill(*sound.shape[:2], max(0, length - sound.shape[2])).to(sound)), 2)])[0]
    fresh = (lambda *shape: torch.randn(shape, generator=torch.Generator().manual_seed(seed or 0))) if noise.any() else torch.zeros
    back = lambda x: fit(x, torch.zeros, new, have)
    out = _sample(executor, fit(noise, fresh, shapes, need), fit(latent, torch.zeros, shapes, need), sampler, sigmas, fit(mask, torch.ones, shapes, need),
                  callback and (lambda step, clean, x, total: callback(step, back(clean), back(x), total)), quiet, seed, latent_shapes=new)
    m.latent_shapes = shapes
    return back(out)


def _alike(x):
    """Whether all clips of a batch have the same."""
    return bool((x == x[:1]).all())


class _TwoSizes:
    """A clip that ComfyUI's sampler makes in two runs: the first steps small, then the others. noise, latent, mask: [video, sound] at the clip's own size, latent as ComfyUI has it."""
    def __init__(self, k, choice, m, noise, latent, mask, sigmas, shapes, shifts, comfy, device, check):
        from .small import Small, part_noise, shrink, size_for, small_levels
        (B, C, T, H, W), (self.shift, self.other) = shapes[0], shifts
        self.k, self.m, self.noise, self.latent, self.mask, self.sigmas, self.large, self.comfy, self.own = k, m, noise, latent, mask, sigmas, shapes, comfy, shifts
        self.shift *= size_for(W * 16, H * 16, choice.scale)[0] / (W * 16)
        self.levels = torch.tensor([level_of(float(s), shifts[0], self.shift) for s in sigmas], dtype=sigmas.dtype)
        self.small, self.passes, self.silent = Small(choice, k, len(sigmas) - 1, W * 16, H * 16, None, device, T, check), 0, False
        _, h, w = self.small.grid
        self.shapes = [(B, C, T, h, w), shapes[1]]
        clean, kept_ = comfy.process_latent_in(latent[0]), None if mask is None else mask[0]
        tiny = torch.zeros(self.shapes[0])
        if float(sigmas[0]) < .9999 or kept_ is not None and not bool((kept_ == 1).all()):
            for b in range(B):
                rows = None if kept_ is None else kept_[b % len(kept_)][0].flatten(1)
                if float(sigmas[0]) >= .9999 and bool(((rows == 0).all(1) | (rows == 1).all(1)).all()):          # whole frames are kept: the beginning as a video, each other one as a picture of its own
                    given = (rows == 0).all(1).nonzero().flatten().tolist()
                    first = len(continued.beginning(dict.fromkeys(given)))
                    if given[:first] != list(range(first)):          # a video that doesn't begin at the clip's start: shrunk with all that comes before it
                        tiny[b] = shrink(choice.vae, clean[b], h, w, False, check)
                        given = []
                    elif first:
                        tiny[b, :, :first] = shrink(choice.vae, clean[b, :, :first], h, w, False, check)
                    for i in given[first:]:
                        tiny[b, :, i:i + 1] = shrink(choice.vae, clean[b, :, i:i + 1], h, w, i > 0, check)
                else:
                    tiny[b] = shrink(choice.vae, clean[b], h, w, False, check)
            self.small.rest()
        small_mask = None if mask is None else [torch.nn.functional.interpolate(mask[0].flatten(0, 1).float(), size=(h, w), mode="nearest-exact").reshape(*mask[0].shape[:3], h, w), mask[1]]
        if mask is not None and bool((mask[0] == 0).any()):
            self.small.still()
        self.first = [torch.stack([part_noise(x.to(device), h, w).cpu() for x in noise[0]]), noise[1]], [comfy.process_latent_out(tiny), latent[1]], small_mask

    def plan(self, levels):
        """levels: of all passes at the small size. After the rehearsal: the session counts passes, not steps."""
        self.small.steps, self.small.count, self.small.levels = self.passes, len(levels) - 1, levels

    def run(self, run, callback, quiet, change):
        """run(noise, latent and mask, sigmas, callback, quiet, shapes): ComfyUI's sampler. change: of the session, None in the rehearsal."""
        from comfy.utils import pack_latents, unpack_latents
        m, k, pack, last, count = self.m, self.k, lambda some: [None if y is None else pack_latents(y)[0] for y in some], [None], len(self.sigmas) - 1
        small, large = callback or (None, None)

        def seen(step, clean, x, total):
            last[0] = clean.detach().clone()
            if small:
                small(step, clean, x, count)
        rehearsal, before = change is None, len(m.calls or ())
        try:
            m.shifts, m.latent_shapes = (self.shift, self.other), self.shapes
            out = run(pack(self.first), self.levels[:k + 1], seen, quiet, self.shapes)
            if rehearsal:
                self.passes, self.silent = len(m.calls) - before, last[0] is None
            a, b = float(self.levels[k]), float(self.sigmas[k])
            sound = unpack_latents(out, self.shapes)[1].float().cpu() * (1 - a)                                # ComfyUI hands over an unfinished clip divided by 1 - level. It is in the sound's own numbers, see process_latent_out
            place = b / (self.own[0] - (self.own[0] - 1) * b)
            back = lambda shift: self.other / shift * (1 + (shift - 1) * place) / (1 + (self.other - 1) * place)   # as in _one()
            sound = sound * (self.shift / self.other) * back(self.shift) / back(self.own[0]) * (self.other / self.own[0]) / (1 - b)
            if rehearsal:
                video = torch.zeros(self.large[0])
            else:
                clean = [x.float().cpu() for x in unpack_latents(last[0], self.shapes)[0]]
                video = change(lambda: torch.stack([self.small.finish(x) for x in clean]))
            video = self.comfy.process_latent_out(video)
            if self.mask is not None:                                    # the given parts, exactly
                video, sound = (x * y + given * (1 - y) for x, given, y in zip((video, sound), self.latent, self.mask))
        finally:
            m.shifts, m.latent_shapes = self.own, self.large
        begin = [self.noise[0], torch.zeros(self.large[1])], [video, sound], self.mask
        return run(pack(begin), self.sigmas[k:], large and (lambda step, clean, x, total: large(step + k, clean, x, count)), quiet, self.large)


def _run(executor, *args, **kwargs):
    home = executor.class_obj.model_patcher.model.home
    try:
        return _sample(executor, *args, **kwargs)
    finally:
        getattr(home, "rest", lambda: None)()                        # in 'Run Together', the node itself does it, after all clips


def _sample(executor, noise, latent, sampler, sigmas, mask=None, callback=None, disable_pbar=False, seed=None, latent_shapes=None):
    """Around CFGGuider.outer_sample. Noise and latents come packed in one row, as ComfyUI passes them. The usual clip goes through our own loop.
    For everything else ComfyUI's sampler leads, and asks our engine for every pass of the model."""
    from comfy import model_management as mm
    from comfy.utils import pack_latents, unpack_latents
    guider = executor.class_obj
    m, given = guider.model_patcher.model, [tuple(s) for s in latent_shapes or [latent.shape]]
    _check(guider, given)
    fps = m.fps or (clip_fps(given[0][2], given[1][2]) if len(given) == 2 else 12.5)
    need = _sound(given[0][2], fps) if len(given) == 2 else 0
    if need and need != given[1][2]:
        return _other_sound(executor, need, noise, latent, sampler, sigmas, mask, callback, disable_pbar, seed, given)
    texts = prompts_of(guider.conds.get("positive"))
    count, first = clip_count(given[0][0], len(texts)), given[0][0]
    if count > first:                                                # more prompts than clips: further clips with the next seeds
        from comfy.sample import prepare_noise
        from comfy.nested_tensor import NestedTensor
        empty = [torch.zeros(1, *s[1:]) for s in given]
        fresh = lambda i: pack_latents(prepare_noise(NestedTensor(empty), (seed or 0) + i).unbind())[0] if len(given) == 2 else prepare_noise(empty[0], (seed or 0) + i)
        noise = torch.cat([noise, *(fresh(i).to(noise) if noise.any() else torch.zeros_like(noise[:1]) for i in range(first, count))])
        latent, mask = (None if x is None else x[[i % first for i in range(count)]] if len(x) == first else x for x in (latent, mask))
        given = [(count, *s[1:]) for s in given]
    packed = noise, latent, mask
    video, levels = given[0], guider.model_patcher.get_model_object("model_sampling")
    shift = float(getattr(levels, "shift", SHIFT))                                                               # changed by 'ModelSamplingSD3'
    sound_shift = float(getattr(levels, "audio_shift", None) or m.settings["audio_shift"])                       # and by 'ModelSamplingMiniMaxH3'
    m.shifts, m.raw, m.numbers, m.report = (shift, sound_shift), None, None, "No step was made."
    frames = (video[2] - 1) * 4 + 1 + (fps == 25)
    apart = lambda x: None if x is None else [y.float().cpu() for y in (unpack_latents(x, given) if len(given) == 2 else [x])]
    noise, latent, mask = apart(noise), apart(latent), apart(mask)
    if len(given) == 1:                                              # a video latent of another node: the model needs a sound beside it, which is then dropped
        sound = video[0], 64, lengths(frames / fps, fps)[1]
        noise.append(torch.randn(sound, generator=torch.Generator().manual_seed(seed or 0)))
        latent.append(torch.zeros(sound))
        if mask is not None:
            mask.append(torch.ones(sound))
    if mask is not None and all(bool((y == 1).all()) for y in mask):
        mask = None
    shapes = [tuple(x.shape) for x in noise]
    files = m.settings["model"]
    files = into(dict(files, loras=[*files.get("loras", ()), *guider.model_options.get(LORAS, ())]), guider.conds.get("positive"))
    begin = lambda **more: m.home._begin(**{**m.settings, "model": files, "refs": continued.found(m.settings["refs"], latent[0]), **more}, node_id=_node(), width=video[4] * 16, height=video[3] * 16, seconds=(frames - STILL) / fps, fps=fps, video_shift=shift)
    check, room = m.check or mm.throw_exception_if_processing_interrupted, video[2] * video[3] * video[4] * 48
    m.latent_shapes = shapes

    def show(x):
        """The callback gets what it would get without us: a video alone in its own shape."""
        return x if len(given) == 2 else x[..., :room].reshape(given[0])

    screen = getattr(m.home, "screen", None) or Player(_node(), own=m.progress is not None)                       # the moving preview
    own_way = _own_way(guider, sampler, sigmas, mask, shapes) and (mask is None or all(_alike(y) and _alike(x * (y == 0)) for x, y in zip(latent, mask)))       # clips that share a pass keep the same pictures and sound
    if count > 1 and not own_way:
        noise, latent, mask = packed
        return _each(executor, guider, noise, latent, sampler, sigmas, mask, callback, disable_pbar, seed, given)
    for name, part in guider.conds.items():                          # the others have no clip of their own
        most = max((len(c.get(TEXTS) or ()) for c in part), default=0)
        if most > 1 and (len(part) > 1 if name == "positive" else name == "negative" and guider.cfg != 1):
            changed(f"The {name} prompt holds {most} prompts" + (" and is joined with others" if name == "positive" else "") + ". Only the first of them is used.")
    def untested(count, own):
        given = [name for y, name in ((mask and mask[0], "a given picture"), (mask and mask[1], "your own sound")) if y is not None and not bool((y == 1).all())]
        attention = (files.get("options") or {}).get("attention")
        say_untested([*given, *(["references"] if m.settings["refs"] is not None else []), *([f"{count} clips at once"] if count > 1 else []), *(["denoise below 1"] if float(sigmas[0]) < .9999 else []),
                      *([f"{attention.method} attention"] if attention is not None and not attention.missing and attention.method not in ("full", "mamad") else []), *([] if own else ["this sampler"])])

    if own_way:
        texts = texts or list(guider.conds["positive"][0]["cross_attn"])
        sigmas, steps = [float(s) for s in sigmas], len(sigmas) - 1
        levels = m.levels or levels_of(sigmas, shift, sound_shift, files["loras"])
        start, sound_start = levels[0][0], levels[1][0]
        clean = super(type(m), m).process_latent_in(latent[0])
        mix = lambda level, n, x: n if level == 1 else level * n + (1 - level) * x                               # a denoise below 1 starts from the given clip
        (keep, heard), count = ({}, None) if mask is None else kept(mask, clean, latent[1]), video[0]
        begun, new = mix(start, noise[0], clean), m.new if start < 1 and m.new is not None and tuple(m.new.shape) == tuple(video[2:]) else None
        begun = begun if new is None else torch.where(new, noise[0], begun)
        states = [(v, s.T.contiguous()) for v, s in zip(begun, mix(sound_start, noise[1], latent[1]))]
        seen = continued.beginning(keep)                                                                         # of a continued clip
        small = for_clips(files.get("small"), noise[0], clean, levels, [s for _, s in states], {i: x for i, x in keep.items() if i not in seen}, (shift, sound_shift), mm.get_torch_device(), check, new)
        if small and seen:
            continued.small_beginning(small, files["small"], seen, check, clean[0])
            small.still()
        if small:
            untested(count, True)
        session, settings = begin(steps=steps, audio_shift=sound_shift, levels=levels)
        clips = [None] * count                                       # what each looks like now: they may be made in groups, one after the other
        row = lambda video, sound: show(pack_latents([video, sound * (shift / sound_shift)])[0])

        def full(x):
            """ComfyUI's callback expects the clip's own size also in the small steps."""
            return x if x.shape[-2:] == tuple(shapes[0][-2:]) else torch.nn.functional.interpolate(x.float(), size=tuple(shapes[0][-2:]))

        def progress(done, total, clean):
            if clean is not None and done < total:
                screen.show(clean if isinstance(clean, list) else [clean], fps)
            if m.progress is not None:
                m.progress(done, total, clean)
            elif clean is not None and callback is not None and done < total:                                    # the last step is reported below, with its sound
                now = clean if isinstance(clean, list) else [clean]
                x = row(torch.stack([full(now[i % len(now)]) for i in range(count)]).float().cpu(), torch.zeros(shapes[1]))
                callback(max(0, done * steps // total - 1), x, x, steps)

        texts, solver = [texts[i % len(texts)] for i in range(count)], _solver(sampler)
        with E.offer(steps, getattr(m.home, "screen", None) is None) as offer, screen:
            m.raw = session.run(texts, seed=[(seed or 0) + (i if m.progress is not None and not m.one_seed else 0) for i in range(count)], noise=states, frames=keep, sound=heard, check=check, progress=progress, **({"small": small} if small else {}), **({"solver": solver} if solver != "euler" else {}), **({"new": new} if new is not None else {}), **settings)
        m.numbers, m.report, m.early = session.numbers, m.home._end(session), bool(offer and offer.taken)
        mm.soft_empty_cache()
        video, sound = torch.stack([v.float() for v, _ in m.raw]), torch.stack([s.T.float() for _, s in m.raw]).contiguous()
        if callback is not None and m.progress is None:
            callback(steps - 1, row(video, sound), row(video, sound), steps)
        m.latent_shapes = given
        return pack_latents([super(type(m), m).process_latent_out(video), sound][:len(given)])[0] if len(given) == 2 else super(type(m), m).process_latent_out(video)

    name = getattr(getattr(sampler, "sampler_function", None), "__name__", "").removeprefix("sample_").removesuffix("_function")
    if name in ("dpm_fast", "dpm_adaptive"):
        note(f"{name} leaves noise in the clip, because it was not made for models such as MAGI-2.", log.warning)
    if name in CARRIES:
        note(f"{name} carries the small errors of the compressed model {CARRIES[name]:g} times as strongly into the clip as euler does (calculated).", log.warning)

    # ComfyUI's sampler leads. It first runs with an empty model: that shows how often it asks, and at which levels, so that the bits can be chosen and read ahead.
    sigmas, device = sigmas.float(), guider.model_patcher.load_device
    conds = {k: [c.copy() for c in part] for k, part in guider.conds.items()}
    state = [None if x is None else pack_latents(x)[0] for x in (noise, latent, mask)]

    def run(some, levels, callback, quiet, shapes):
        guider.conds = {k: [c.copy() for c in part] for k, part in conds.items()}
        n, x, keep = (None if y is None else y.clone().to(device) for y in some)
        return executor(n, x, sampler, levels.clone(), keep, callback, quiet, seed, latent_shapes=shapes)

    found = choose(files.get("small"), shapes[0], noise[0], sigmas)
    if len(found) > 1:
        changed(f"Small steps: only the node with small_steps {found[-1][0].steps} is used. Several small sizes in a row need cfg 1 and the sampler euler, uni_pc, res_multistep or dpmpp_2m.")
    small = _TwoSizes(found[-1][1], found[-1][0], m, noise, latent, mask, sigmas, shapes, (shift, sound_shift), super(type(m), m), device, check) if found else None

    def lead(callback, quiet, change=None):
        return small.run(run, callback, quiet, change) if small else run(state, sigmas, callback, quiet, shapes)

    def finish(out):
        m.latent_shapes = given
        return show(out.float().cpu())

    m.texts, m.calls, m.call = [], [], None
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):                               # the real run gets the same random numbers
        out = lead(None, True)
        if small and small.silent:
            changed("Small steps: none, because this sampler does not tell what the clip looks like after a step.")
            small, m.texts, m.calls = None, [], []
            out = lead(None, True)
    calls, m.calls = m.calls, None
    if not calls:                                                    # no step to make
        return finish(out)
    line = f"{len(calls)} passes of the model for {len(sigmas) - 1} steps."
    if guider.cfg != 1 and len(m.texts) > 1:
        line += f" cfg {guider.cfg:g} computes every step twice. MAGI-2 was made for cfg 1, without a negative prompt."
    log.info(line)
    early = small.passes if small else 0                             # their levels belong to another shift
    now = [level_of(s, small.shift, shift) for s in calls[:early]] + calls[early:]
    levels = (*now, 0.), (*(level_of(s, shift, sound_shift) for s in now), 0.)
    if small:
        small.plan((*calls[:early], *(level_of(s, shift, small.shift) for s in calls[early:]), 0.))
        untested(shapes[0][0], False)
    bits = bits_per_pass(m.settings["bits"], sigmas[:-1].tolist(), now)
    if bits != m.settings["bits"] and guider.cfg != 1:
        not_tested("A plan of bits per step with cfg above 1 is not tested yet.")
    session, settings = begin(steps=len(calls), audio_shift=sound_shift, levels=levels, bits=bits, model=dict(files, loras=for_passes(files["loras"], sigmas.tolist(), now)))

    def heard(step, clean, shapes, total, first=False):
        offer = E.active()
        if offer and offer.taken is None:
            video, sound = unpack_latents(clean, shapes)
            offer.heard(step + 1, [(x, y.T * sound_shift / (small.shift if first else shift)) for x, y in zip(video, sound)])
            if offer.wanted and step + 1 < total:
                offer.taken = step + 1
                raise E.Taken(step + 1, clean.detach().clone(), first)

    def whole(done, call):
        """What ComfyUI's sampler would give, for a clip that the user took before its end."""
        if not done.small:
            return m.process_latent_out(done.clean.float())
        video, sound = (x.float().cpu() for x in unpack_latents(done.clean, small.shapes))
        video = call.change(lambda: torch.stack([small.small.finish(x) for x in video]))
        parts = super(type(m), m).process_latent_out(video), sound * (small.other / small.shift)
        if mask is not None:                                         # the given parts, exactly
            parts = [x * y + given * (1 - y) for x, given, y in zip(parts, latent, mask)]
        return pack_latents(parts)[0]

    def report(step, clean, x, total):
        if step + 1 < total:
            screen.show(list(unpack_latents(clean, shapes)[0]), fps)
        if callback is not None:
            callback(step, show(clean), show(x), total)
        heard(step, clean, shapes, total)

    def seen(step, clean, x, total):
        """The small steps."""
        video, sound = unpack_latents(clean, small.shapes)
        screen.show(list(video), fps)
        if callback is not None:
            large = show(pack_latents([torch.nn.functional.interpolate(video.flatten(0, 1).float(), size=tuple(shapes[0][-2:])).reshape(shapes[0]), sound])[0])
            callback(step, large, large, total)
        heard(step, clean, small.shapes, total, True)

    def drive(call):
        m.call = call
        try:
            return lead((seen, report) if small else report, disable_pbar, getattr(call, "change", None))
        except E.Taken as done:
            return whole(done, call)
        finally:
            m.call = None

    progress = m.progress or (lambda done, total, clean: None)
    with E.offer(len(sigmas) - 1, getattr(m.home, "screen", None) is None) as offer, screen:
        out = session.run(m.texts, seed=seed or 0, noise=(torch.zeros(shapes[0][1:]), torch.zeros(shapes[1][2], 64)), drive=drive, check=check, progress=progress, **({"small": small.small} if small else {}), **settings)
    m.report, m.early = m.home._end(session), bool(offer and offer.taken)
    m.texts = ()
    out = finish(out)
    mm.soft_empty_cache()
    return out


def levels_of(sigmas, shift, sound_shift, loras):
    """The noise levels of picture and sound in our own loop, from those of ComfyUI."""
    sigmas = [float(s) for s in sigmas]
    levels = schedule(shift=shift, sound_shift=sound_shift, sigmas=sigmas)
    for short in (0, short_steps(loras)):
        own = schedule(len(sigmas) - 1, shift, sound_shift, short=short)
        if max(abs(x - y) for x, y in zip(sigmas, own[0])) < 1e-6:               # 'simple' in ComfyUI's rounding: take the exact numbers, so that KSampler gives the same clip as our own node
            levels = own
    return levels


# ---- the nodes

def _words(name, **more):
    """An input of ComfyUI's own KSampler, with its name, limits and text."""
    from nodes import KSampler, KSamplerAdvanced
    kind, *options = {**KSamplerAdvanced.INPUT_TYPES()["required"], **KSampler.INPUT_TYPES()["required"]}[name]
    return kind, {**(options[0] if options else {}), **more}


FOLLOWS = "The noise levels of the sound follow from yours, so that picture and sound are finished together."


class MAGI2HomeKSampler:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT", "MAGI2_SAMPLES", "STRING")
    RETURN_NAMES = ("latent", "samples", "report")
    OUTPUT_IS_LIST = (False, True, False)                            # samples: the clips of a batch, one by one
    OUTPUT_TOOLTIPS = ("Video and sound, for 'MAGI-2 Home Decode', 'VAE Decode', 'VAE Decode Audio' or another sampler.", "Video and sound, for the decoders of other MAGI-2 packs.",
                       MAGI2HomeSampler.OUTPUT_TOOLTIPS[2])
    FUNCTION = "sample"
    DESCRIPTION = "Makes the clip, picture and sound together. Works like ComfyUI's 'KSampler'."

    @classmethod
    def INPUT_TYPES(cls):
        old = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {
            "model": ("MAGI2_HOME_MODEL", {"tooltip": "From 'MAGI-2 Home Load Model' or 'MAGI-2 Home Load LoRA'."}),
            "seed": _words("seed", default=42, tooltip=SEED),
            "steps": _words("steps", default=16, tooltip="More steps: cleaner picture and movements, and proportionally more time. 16 is what the model is made for; 8 with a LoRA for few steps."),
            "sampler_name": _words("sampler_name", advanced=True, default="euler", tooltip="How each step is computed. euler is the model's own. uni_pc makes 8 steps without a LoRA cleaner, but people who walk fast can dissolve. Some others, such as heun, take twice as long."),
            "scheduler": _words("scheduler", advanced=True, default="simple", tooltip="How the noise is spread over the steps. simple is the model's own. Costs no time."),
            "positive": (old["text"][0], {"lazy": True, "tooltip": "Your prompt, from 'MAGI-2 Home Text Encode'."}),
            "latent_image": ("LATENT", {"tooltip": "Size and length of the clip, from 'MAGI-2 Home Empty Latent'. Or a clip to change, with denoise below 1."}),
            "denoise": _words("denoise", advanced=True, tooltip="1 makes a new clip. Lower keeps more of the clip in latent_image."),
            "quality": old["quality"],
        }, "optional": REFS, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.home = MAGI2HomeSampler()                               # holds the RAM share between two clips

    def check_lazy_status(self, model, seed, steps, sampler_name, scheduler, latent_image, denoise, quality, positive=None, ref_latents=None, node_id=None, graph=None):
        """ComfyUI calls this before it encodes the text. The usual clip can then start to read its first step."""
        look_ahead(graph, node_id)
        if positive is None and sampler_name in SOLVERS and (scheduler, denoise) == ("simple", 1):
            self._ahead(model, latent_image, steps, quality, "auto", SHIFT, SOUND_SHIFT, ref_latents, node_id, graph)
        return [] if positive is not None else ["positive"]

    def _ahead(self, model, latent, steps, quality, bits, video_shift, audio_shift, refs, node_id, graph, sigmas=None):
        from comfy import model_management as mm
        x = latent["samples"]
        if not getattr(x, "is_nested", False):
            return
        video, sound = (y.shape for y in x.unbind()[:2])
        if video[1] != 48 or sound[1] != 64:
            return
        ours = own_encoder(graph, node_id)
        if ours:
            from .text import words_ahead
            words_ahead()
        fps, refs = clip_fps(video[2], sound[2], latent.get(RATE)), continued.with_past(latents(refs), latent)
        if sigmas is not None:
            try:
                levels, steps = levels_of(sigmas, video_shift, audio_shift, model.get("loras")), len(sigmas) - 1
            except ValueError:                                       # they don't fall from 1 to 0: ComfyUI's sampler will lead, and plans anew
                return
        else:
            levels = schedule(steps, video_shift, audio_shift, short=short_steps(model.get("loras")))
        if sigmas is None and latent.get(improve.KEY, {}).get("strength", 1) < 1:
            model, steps, levels, _ = improve.begin(latent, model, steps, short_steps(model.get("loras")), video_shift, audio_shift)
        session, settings = self.home._begin(model, ((video[2] - 1) * 4 + 1 + (fps == 25) - STILL) / fps, fps, steps, bits, video_shift, audio_shift, node_id,
                                             levels=levels, width=video[4] * 16, height=video[3] * 16, quality=quality, refs=latents(refs))
        session.prepare(**settings, check=mm.throw_exception_if_processing_interrupted, clips=video[0], text_gb=TEXT_OWN if ours else TEXT_FILE)

    def sample(self, model, seed, steps, sampler_name, scheduler, positive, latent_image, denoise, quality, ref_latents=None, node_id=None, graph=None):
        return self._run(model, seed, steps, 1., sampler_name, scheduler, positive, None, latent_image, denoise=denoise, quality=quality, refs=ref_latents, node_id=node_id)

    def _run(self, model, *settings, node_id=None, **more):
        """The clip, or the same one from an earlier Run."""
        known = last_clips.key(model, *settings, *(x for pair in sorted(more.items()) for x in pair))
        old = last_clips.get(known)
        if old is None:
            self.whole = True
            old = self._make(model, *settings, node_id=node_id, **more)
            if self.whole:
                last_clips.put(known, *old)
        return old

    def _make(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1., quality="balanced", bits="auto", video_shift=SHIFT, audio_shift=SOUND_SHIFT,
              add_noise=True, start=0, end=10000, leftover=False, noise=None, sigmas=None, sampler=None, refs=None, node_id=None):
        """What KSampler and KSampler (Advanced) do, with MAGI-2's own noise: a seed gives the clip that Sand.ai's code would give."""
        import comfy.sample
        import comfy.samplers
        for line in (*latent.get(NOTES, ()), *getattr(refs, "notes", ())):
            note(line)
        refs = continued.with_past(latents(refs), latent)
        from comfy.latent_formats import Wan22
        from comfy.nested_tensor import NestedTensor
        from comfy.utils import ProgressBar
        text = lambda c: c if isinstance(c, list) else conditioning(_embeddings(c))
        if cfg != 1 and negative is None:
            not_tested(f"cfg {cfg:g} has no effect without a negative prompt. Going on with cfg 1. To use it, connect a negative prompt.")
            cfg = 1.
        positive = text(positive)
        negative = positive if negative is None else text(negative)
        short = short_steps(model.get("loras"))
        whole = sampler_name in SOLVERS or sampler_name not in comfy.samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS          # ComfyUI leaves out the last noise level but one for some samplers. Our own loop needs that for none
        again = None
        if latent.get(improve.KEY, {}).get("strength", 1) < 1 and sigmas is None and denoise > .9999 and add_noise and not start:         # what was typed here counts more
            model, steps, again, denoise = improve.begin(latent, model, steps, short, video_shift, audio_shift)
            note(f"strength {denoise:g}: {steps} steps, from noise level {again[0][0]:.2f} on.")
            if scheduler == "simple" and whole:
                sigmas = torch.tensor(again[0], dtype=torch.float64)
        model = dict(model, loras=behind(model.get("loras") or [], start))
        patcher = sampling_model(model, quality, bits, audio_shift, self.home, refs)
        patcher.model.fps = latent.get(RATE)
        if again and sigmas is not None:
            patcher.model.new = latent[improve.KEY].get("new")
        if again and sigmas is not None and end >= steps and latent[improve.KEY]["sound"]:
            patcher.model.levels = again
        if video_shift != SHIFT:
            patcher.model.model_sampling.set_parameters(shift=video_shift, audio_shift=audio_shift, timesteps=10080)
        count, clips = clip_count(batch := len(latent["samples"].unbind()[0] if getattr(latent["samples"], "is_nested", False) else latent["samples"]), len(prompts_of(positive))), batch
        if count > clips:
            latent = clips_of(latent, range(count))
        x = comfy.sample.fix_empty_latent_channels(patcher, latent["samples"], latent.get("downscale_ratio_spacial"), latent.get("downscale_ratio_temporal"))
        if not add_noise:
            start_noise = comfy.sample.prepare_empty_noise(x)
        else:
            parted = lambda x: list(x.unbind()) if getattr(x, "is_nested", False) else [x]

            def draw(name):
                after = latent.get(continued.AFTER, "") + name
                if noise is not None:
                    return parted(noise.generate_noise({**latent, "samples": x, **({continued.AFTER: after} if after else {})}))
                return [torch.stack([seeded(tuple(part.shape[1:]), seed + b, "base_video" + after, "cpu") if i == 0 else seeded((part.shape[2], 64), seed + b, "base_audio" + after, "cpu").T.contiguous()
                                     for b in range(len(part))]) for i, part in enumerate(parted(x))]                # every clip of a batch has the next seed

            parts = own_noise.fresh(draw, refs, own_noise.lying(parted(x), parted(latent["noise_mask"]) if latent.get("noise_mask") is not None else None))
            start_noise = NestedTensor(parts) if x.is_nested else parts[0]
            if noise is not None:
                seed, patcher.model.one_seed = noise.seed, getattr(noise, "one_seed", False)          # variations of one clip: each has its seed
            elif len(parts[0]) > 1:
                log.info("Seeds: " + ", ".join(f"clip {b + 1}: {seed + b}" for b in range(len(parts[0]))) + ". To make one of them again, use its seed with batch_size 1.")

        # the noise levels, cut as KSampler (Advanced) cuts them
        if sigmas is None:
            exact = scheduler == "simple" and denoise > .9999 and whole
            sigmas = torch.tensor(schedule(steps, video_shift, audio_shift, short=short)[0], dtype=torch.float64) if exact else \
                comfy.samplers.KSampler(patcher, steps=steps, device=torch.device("cpu"), sampler="euler" if whole else sampler_name, scheduler=scheduler, denoise=denoise).sigmas
            if exact and length_note(steps, short):
                note(length_note(steps, short))
        sigmas = sigmas.clone().cpu()
        if end < len(sigmas) - 1:
            sigmas = sigmas[:end + 1]
            if not leftover:
                sigmas[-1] = 0
        out, raw, report = {k: v for k, v in latent.items() if not k.startswith("downscale_ratio") and k not in (NOTES, improve.KEY)}, None, "No step was made."
        if start >= len(sigmas) - 1:                                 # nothing to do, as in KSampler
            out["samples"] = x
        else:
            bar = ProgressBar(1, node_id=node_id)
            patcher.model.progress = lambda done, total, clean: bar.update_absolute(done, total)
            with timed(node_id):
                out["samples"] = comfy.samplers.sample(patcher, start_noise, positive, negative, cfg, patcher.load_device, sampler or comfy.samplers.sampler_object(sampler_name), sigmas[start:],
                                                       patcher.model_options, latent_image=x, denoise_mask=latent.get("noise_mask"), disable_pbar=True, seed=seed)
            raw, report, left = patcher.model.raw, patcher.model.report, patcher.model.numbers
            self.whole = not (getattr(patcher.model, "early", False) or left)                # not one that the user ended
            if left and out.get("noise_mask") is not None:        # the clips that the user stopped have none
                out["noise_mask"] = only(out["noise_mask"], left, len(parts[0]))
        if not out["samples"].is_nested:
            return out, samples_of(out), report
        video, sound = out["samples"].unbind()[:2]
        raw = raw or [(v, s.T.float().contiguous()) for v, s in zip(Wan22().process_in(video.float()), sound)]
        return out, [Samples.of(v, s, clip_fps(v.shape[1], len(s), latent.get(RATE)), **carried(latent)) for v, s in raw], report


class MAGI2HomeKSamplerAdvanced(MAGI2HomeKSampler):
    DESCRIPTION = "Makes the clip, with every setting: those of ComfyUI's 'KSampler (Advanced)' and MAGI-2's own."

    @classmethod
    def INPUT_TYPES(cls):
        old, simple = MAGI2HomeSampler.INPUT_TYPES()["required"], MAGI2HomeKSampler.INPUT_TYPES()["required"]
        shown = lambda name, of=old, **more: (of[name][0], {**of[name][1], "advanced": False, **more})
        return {"required": {
            "model": simple["model"],
            "add_noise": _words("add_noise", tooltip="enable for a new clip. disable: latent_image comes from a sampler that stopped early and already holds noise.", advanced=True),
            "noise_seed": _words("noise_seed", default=42, tooltip=SEED),
            "steps": simple["steps"],
            "cfg": _words("cfg", default=1.0, tooltip="MAGI-2 was made for 1. Higher follows the prompt more strictly and uses the negative prompt, and takes twice as long."),
            "sampler_name": shown("sampler_name", simple),
            "scheduler": shown("scheduler", simple),
            "positive": simple["positive"],
            "latent_image": simple["latent_image"],
            "start_at_step": _words("start_at_step", advanced=True, tooltip="How many steps to skip at the beginning. 0: none."),
            "end_at_step": _words("end_at_step", advanced=True, display_name="end_at_step (10000: end)", tooltip="Stops after this step, counted from the first. 10000: goes on to the end."),
            "return_with_leftover_noise": _words("return_with_leftover_noise", tooltip="enable: stop at end_at_step and leave the noise in, for the next sampler.", advanced=True),
            "quality": old["quality"],
            "bits": shown("bits", tooltip="Your own bits per weight instead of quality: a number from 1 to 4, or a plan for all steps such as 1*1+2.25*15. More: cleaner and slower. auto: as quality says. "
                                          "rise: more than quality where the SSD is fast enough; the same seed then gives another clip on another PC."),
            "video_shift": old["video_shift"],
            "audio_shift": old["audio_shift"],
        }, "optional": {
            "negative": (simple["positive"][0], {"tooltip": "What you don't want in the clip. Works only with cfg above 1, which takes twice as long. 'negative' in 'MAGI-2 Home Text Encode' works without."}),
            "noise": ("NOISE", {"tooltip": "Your own noise. Replaces noise_seed."}),
            "sampler": ("SAMPLER", {"tooltip": "Your own sampler. Replaces sampler_name."}),
            "sigmas": ("SIGMAS", {"tooltip": f"Your own noise levels, from 1 to 0. Replaces steps and scheduler. {FOLLOWS}"}),
            **REFS,
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def check_lazy_status(self, model, steps, cfg, sampler_name, scheduler, latent_image, start_at_step, end_at_step, quality, bits, video_shift, audio_shift, positive=None, sigmas=None,
                          sampler=None, ref_latents=None, node_id=None, graph=None, **others):
        look_ahead(graph, node_id)
        usual = sampler_name in SOLVERS and (cfg, start_at_step) == (1, 0) and sampler is None and (scheduler == "simple" and end_at_step >= steps if sigmas is None else end_at_step >= len(sigmas) - 1)
        if positive is None and usual:
            self._ahead(model, latent_image, steps, quality, bits, video_shift, audio_shift, ref_latents, node_id, graph, sigmas)
        return [] if positive is not None else ["positive"]

    def sample(self, model, add_noise, noise_seed, steps, cfg, sampler_name, scheduler, positive, latent_image, start_at_step, end_at_step, return_with_leftover_noise, quality, bits, video_shift,
               audio_shift, negative=None, noise=None, sampler=None, sigmas=None, ref_latents=None, node_id=None, graph=None):
        return self._run(model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, quality=quality, bits=bits, video_shift=video_shift, audio_shift=audio_shift,
                         add_noise=add_noise == "enable", start=start_at_step, end=end_at_step, leftover=return_with_leftover_noise == "enable", noise=noise, sigmas=sigmas, sampler=sampler, refs=ref_latents, node_id=node_id)


class MAGI2HomeForKSampler:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("MODEL", "CLIP", "audio_vae")
    OUTPUT_TOOLTIPS = ("For 'KSampler' and ComfyUI's other samplers. MAGI-2's own settings: 16 steps, cfg 1, euler, simple.", "For 'CLIP Text Encode'.", "For 'VAE Decode Audio'.")
    FUNCTION = "make"
    DESCRIPTION = "Turns MAGI-2 into a MODEL for ComfyUI's own samplers, such as 'KSampler'. They then take the place of 'MAGI-2 Home Sampler'."

    @classmethod
    def INPUT_TYPES(cls):
        sampler = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {"model": MAGI2HomeKSampler.INPUT_TYPES()["required"]["model"], "text_encoder": MAGI2HomeTextEncode.INPUT_TYPES()["required"]["text_encoder"],
                             **{name: sampler[name] for name in ("quality", "bits", "audio_shift")}},
                "optional": REFS, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    VALIDATE_INPUTS = MAGI2HomeTextEncode.VALIDATE_INPUTS

    def make(self, model, text_encoder, quality, bits, audio_shift, ref_latents=None, node_id=None, graph=None):
        look_ahead(graph, node_id)
        if any(isinstance(v, (list, tuple)) and len(v) == 2 and (str(v[0]), v[1]) == (str(node_id), 2) for it in (graph or {}).values() for v in it.get("inputs", {}).values()):
            _part("ear_vae.pyt", "makes the sound")                       # our audio_vae is used: better told now than after the clip
        other = _text_instead(text_encoder)
        if other and _plain(other).rsplit("/", 1)[-1] != _plain(text_encoder).rsplit("/", 1)[-1]:
            changed(f"Text encoder: {other}, because {text_encoder} is not installed.")
        return sampling_model(model, quality, bits, audio_shift, refs=ref_latents), Clip(_text_path(other or text_encoder)), SoundVAE()


class MAGI2HomeLoadLoRAModel:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    OUTPUT_TOOLTIPS = ("For 'KSampler' or another LoRA.",)
    DESCRIPTION = "Adds a LoRA to the MODEL of 'MAGI-2 Home for KSampler'. ComfyUI's own 'Load LoRA' works too; this one can also set layers, steps and sound."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = MAGI2HomeLoadLoRA.INPUT_TYPES()
        when = ([WITH, BESIDE], {"advanced": True, "default": WITH, "tooltip": "For a LoRA of the sound, with strength_model 0. beside the picture: only the sound changes, and the picture stays exactly as it is without the LoRA. Almost no extra time. Needs cfg 1 and the sampler euler, dpmpp_2m, res_multistep or uni_pc. Experimental."})
        return {**inputs, "required": {**inputs["required"], "model": ("MODEL",)}, "optional": {**inputs["optional"], "sound_when": when}}     # ComfyUI's samplers have no steps for the sound alone

    VALIDATE_INPUTS = MAGI2HomeLoadLoRA.VALIDATE_INPUTS

    def load(self, model, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000, sound_strength="same", start_percent=0., end_percent=1., sound_when=WITH):
        if not hasattr(model.model, "home"):
            _refuse("This MODEL is not MAGI-2 Home: connect 'MAGI-2 Home for KSampler'. For other models, use ComfyUI's own 'Load LoRA'.")
        model = model.clone()
        loras = model.model_options.get(LORAS, ())
        if sound_when == BESIDE:
            loras, sound_strength = _own_sound(loras, lora_name, strength_model, skip_layers, first_step, last_step, sound_strength, start_percent, end_percent)
        model.model_options[LORAS] = _with_lora(loras, lora_name, strength_model, skip_layers, first_step, last_step, sound_strength, start_percent, end_percent)
        return (model,)


class MAGI2HomeEmptyLatent:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Video and sound. 'Separate AV Latent' takes them apart after the sampler.",)
    FUNCTION = "make"
    DESCRIPTION = "Size and length of the clip, for any sampler. It can also take a first picture, a last picture and a sound of your own."

    @classmethod
    def INPUT_TYPES(cls):
        sizes = MAGI2HomeSampler.INPUT_TYPES()["required"]
        return {"required": {name: sizes[name] for name in ("width", "height", "seconds", "fps")},
                "optional": {**INPUTS, "frame_fit": (INPUTS["frame_fit"][0], {**INPUTS["frame_fit"][1], "advanced": True}), "batch_size": ("INT", {"advanced": True, "default": 1, "min": 1, "max": 4096, "tooltip": "How many clips: one prompt with seed, seed + 1 and so on, or one prompt for each. With cfg 1 and euler, uni_pc, res_multistep or dpmpp_2m they share the reading, which saves time on a slow SSD. "
                                                                                                      "All get the same pictures and sound."}),
                             "frames": ("INT", {"display_name": "frames (0: seconds)", "advanced": True, "default": 0, "min": 0, "max": 100000, "tooltip": "The clip gets exactly this many frames, and seconds does not count. 0: seconds counts. 1: one still picture."})},
                "hidden": {"node_id": "UNIQUE_ID"}}

    def make(self, width, height, seconds, fps, batch_size=1, node_id=None, **given):
        from comfy.nested_tensor import NestedTensor
        fps, notes, asked = float(fps), [], (width, height)
        width, height = width // 16 * 16, height // 16 * 16
        if (width, height) != asked:
            notes.append(Changed(f"The clip is {width} x {height}, not {asked[0]} x {asked[1]}: width and height must be multiples of 16."))
        first, last = (given.get(name) is not None for name in ("first_frame", "last_frame"))
        count = given.pop("frames", 0)
        frames, still, lead = exact_frames(count, fps, first, last) if count else clip_frames(seconds, fps, first, last)
        if count:
            seconds = count / fps if count > 1 or last else 0
        if first and not last and not seconds:
            notes.append(Changed(f"With {'frames at 1' if count else 'seconds at 0'} the clip is one picture, and first_frame is that picture: nothing new is made. Raise {'frames' if count else 'seconds'}, or use the picture as a reference."))
        if last:
            shown = 4 * frames - 3 - still - lead
            if abs(shown - seconds * fps) >= 1:
                notes.append(Changed(f"With a first and a last frame the clip runs {shown / fps:.2f} s, not {seconds:g} s: its length goes in steps of four frames."))
        for line in notes:                                           # and the sampler puts them into its report
            log.warning(line)
        sound = lengths(((frames - 1) * 4 + 1 + (fps == 25)) / fps, fps)[1]
        rate = {} if fps in RATES[:2] else {RATE: fps}
        if rate:
            _made[frames, sound] = fps
        empty = {**rate, "samples": NestedTensor([torch.zeros(batch_size, 48, frames, height // 16, width // 16), torch.zeros(batch_size, 64, sound)]), "magi2_still": still, "magi2_lead": lead, **({NOTES: notes} if notes else {})}
        return (put_in(empty, seconds, node_id, **given),)


NODE_CLASS_MAPPINGS = {"MAGI2HomeKSampler": MAGI2HomeKSampler, "MAGI2HomeKSamplerAdvanced": MAGI2HomeKSamplerAdvanced, "MAGI2HomeForKSampler": MAGI2HomeForKSampler, "MAGI2HomeLoadLoRAModel": MAGI2HomeLoadLoRAModel, "MAGI2HomeEmptyLatent": MAGI2HomeEmptyLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeKSampler": "MAGI-2 Home Sampler", "MAGI2HomeKSamplerAdvanced": "MAGI-2 Home Sampler (Advanced)",
                              "MAGI2HomeForKSampler": "MAGI-2 Home for KSampler", "MAGI2HomeLoadLoRAModel": "MAGI-2 Home Load LoRA (KSampler)", "MAGI2HomeEmptyLatent": "MAGI-2 Home Empty Latent"}
