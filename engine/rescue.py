"""An hour of computing must not be lost because decoding fails: video and sound go into a file in ComfyUI's output folder, which 'MAGI-2 Home Load Latent' reads.
ComfyUI's own 'Load Latent' reads the picture part of it as well. For the files of 'MAGI-2 Home Save Latent' see latent_file.py."""
import json
import logging
import os

import torch

from . import latent_file, system

log = logging.getLogger("MAGI-2 Home")
FOLDER = "latents"
NODE = "MAGI-2 Home Load Latent"
THEIRS, ENDING = "magi2_saved", ".magi2.pt"                          # where MAGI-2-ComfyUI keeps the clips whose decoding failed, and how their names end


def _names():
    import folder_paths
    folder, saved, rescued = os.path.join(folder_paths.get_output_directory(), FOLDER), [], []
    for at, _, files in os.walk(folder):
        for file in files:
            path = os.path.join(at, file)
            if file.endswith(".latent") and os.path.isfile(path):    # a link that leads nowhere would hide the whole node
                about = latent_file.about(path)
                (saved if latent_file.KEY in about else rescued if "magi2" in about else []).append((os.path.getmtime(path), os.path.relpath(path, folder).replace(os.sep, "/")))
    theirs = os.path.join(folder_paths.get_output_directory(), THEIRS)
    others = [f"{THEIRS}/{file}" for file in sorted(os.listdir(theirs), reverse=True) if file.endswith(ENDING) and os.path.isfile(os.path.join(theirs, file))] if os.path.isdir(theirs) else []
    return folder, [name for some in (saved, rescued) for _, name in sorted(some, reverse=True)] + others


def _path(name):
    """Name in the menu -> path of the file."""
    import folder_paths
    output = folder_paths.get_output_directory()
    return os.path.join(output, name) if name.endswith(ENDING) else os.path.join(output, FOLDER, name)


def save(samples):
    """Samples -> path of the file."""
    import folder_paths
    from comfy.latent_formats import Wan22
    from safetensors.torch import save_file
    video, sound, fps, _ = samples
    folder, name, count, _, _ = folder_paths.get_save_image_path(FOLDER + "/MAGI-2", folder_paths.get_output_directory())
    path = os.path.join(folder, f"{name}_{count:05}_.latent")
    tensors = {"latent_tensor": Wan22().process_out(video.float().cpu()[None]).contiguous(), "latent_format_version_0": torch.tensor([]), "magi2_sound": sound.float().cpu().contiguous()}
    own = getattr(samples, "own", None)
    if own:
        tensors.update(magi2_own=own.wave.contiguous(), magi2_own_latent=own.latent.contiguous())
        own = dict(rate=own.rate, before=own.before)
    part = path + ".part"
    try:
        save_file(tensors, part, metadata={"magi2": json.dumps(dict(fps=float(fps), still=getattr(samples, "still", 0), lead=getattr(samples, "lead", 0), own=own))})
        system.replace(part, path)
    except BaseException:                                            # a full disk: no half file stays behind
        _remove(part)
        raise
    return path


def _remove(path):
    try:
        os.remove(path)
    except OSError as e:                                             # gone already, or held by another program
        if os.path.exists(path):
            log.info("%s could not be removed: %s", path, e)


def _found(name):
    folder, names = _names()
    if name not in names:
        raise FileNotFoundError(f"{name} is not in {folder}. Refresh the page and choose another clip.")
    return folder, latent_file.KEY in latent_file.about(_path(name))


def save_theirs(clips, prefix="MAGI-2"):
    """Samples of the same size, length and rate -> path of a file that 'Load Saved Clip' of MAGI-2-ComfyUI reads. It holds no path of this PC."""
    import folder_paths
    folder, name, count, _, _ = folder_paths.get_save_image_path(f"{THEIRS}/{os.path.basename(prefix)}", folder_paths.get_output_directory())
    path = os.path.join(folder, f"{name}_{count:05}_{ENDING}")
    same = lambda x: x.detach().float().cpu().contiguous().clone()
    videos, sounds, one = [same(c[0]) for c in clips], [same(c[1]) for c in clips], clips[0]
    guide = one.get("guide_audio")
    torch.save(dict(video_lat=videos[0], audio_lat=sounds[0], video_lats=videos, audio_lats=sounds, batch_size=len(clips), fps=float(one[2]), width=videos[0].shape[-1] * 16, height=videos[0].shape[-2] * 16,
                    model_path={"path": "MAGI-2"}, code_dir={"path": "MAGI-2"}, recommended_tile_size=512, guide_audio=guide and {k: same(v) if torch.is_tensor(v) else v for k, v in guide.items()}), path + ".part")
    os.replace(path + ".part", path)
    return path


def load_theirs(name):
    """A file from MAGI-2-ComfyUI -> the Samples of its clips. Only numbers are read, no code."""
    from .alisson import Samples, clips, is_theirs
    try:
        data = torch.load(_path(name), map_location="cpu", weights_only=True)
        found = clips(data) if is_theirs(data) else [Samples.of(*data[:2], float(data[2]))] if isinstance(data, list) and len(data) == 4 else []      # a list: a clip of our sampler, saved by their Decode
        good = bool(found) and all(v.ndim == 4 and v.shape[0] == 48 and s.ndim == 2 and s.shape[1] == 64 for v, s, *_ in found)
    except Exception as e:                                            # cut off, or something else than numbers in it
        raise ValueError(f"{name} can't be read. The file is damaged or doesn't come from MAGI-2-ComfyUI. ({str(e).splitlines()[0] if str(e) else type(e).__name__})") from None
    if not good:
        raise ValueError(f"{name} holds no clip of MAGI-2.")
    return found


def load(name):
    """Name of a clip whose decoding failed -> Samples."""
    from comfy.latent_formats import Wan22
    from safetensors import safe_open
    from .alisson import Own, Samples
    folder, _ = _found(name)
    with safe_open(os.path.join(folder, name), "pt") as f:
        about = json.loads(f.metadata()["magi2"])
        own = about.get("own")
        if own:
            own = Own(f.get_tensor("magi2_own"), own["rate"], own["before"], f.get_tensor("magi2_own_latent"))
        elif "own" not in about:
            log.info("%s was saved by an older version. If the clip has a sound of your own, 'Decode' can't give back the original.", name)
        clip = Samples.of(Wan22().process_in(f.get_tensor("latent_tensor"))[0], f.get_tensor("magi2_sound"), about["fps"], still=about["still"], lead=about["lead"], own=own)
        clip.blended = about["still"] == 3 and "own" not in about    # from 2.2.0
        return clip


class Rescue:
    """with Rescue(samples, risky): decoding. An error saves the clip and says how to go on. risky: the RAM is so short that the system may end ComfyUI without
    an error, so the clip is saved before and the file removed afterwards."""
    def __init__(self, samples, risky=False):
        self.samples, self.risky, self.path = samples, risky, None

    def _save(self):
        try:
            self.path = save(self.samples)
        except Exception as e:                                         # the first error matters more
            log.warning("The clip could not be saved: %s", e)

    def __enter__(self):
        if self.risky:
            self._save()
            if self.path:
                log.info("Little RAM is free, so the clip was saved before decoding: %s. The file is removed when decoding has worked.", self.path)
        return self

    def __exit__(self, kind, error, trace):
        from comfy.model_management import InterruptProcessingException
        if error is None:
            if self.path:
                _remove(self.path)                                     # the decoded clip is there: nothing here may stop it
            return False
        if isinstance(error, Exception) and not isinstance(error, InterruptProcessingException):
            if self.path is None:
                self._save()
            if self.path:
                raise RuntimeError(f"Decoding failed: {error}\nThe clip is not lost. It was saved as {self.path}. To decode it later, connect '{NODE}' to 'MAGI-2 Home Decode'.") from error
        return False


class MAGI2HomeLoadLatent:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_SAMPLES", "LATENT")
    RETURN_NAMES = ("samples", "latent")
    OUTPUT_IS_LIST = (True, False)                                   # samples: the clips of a batch, one by one, as from the sampler
    OUTPUT_TOOLTIPS = ("Video and sound, for 'MAGI-2 Home Decode', 'MAGI-2 Home Refiner' and the decoders of other MAGI-2 packs.", "Video and sound, for a sampler: to change the clip with denoise below 1, or to do the steps that are missing.")
    FUNCTION = "load"
    DESCRIPTION = "Loads clips from 'MAGI-2 Home Save Latent', and those that 'MAGI-2 Home Decode' saved because it failed."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": (_names()[1], {"tooltip": f"From the folder output/{FOLDER}, the newest first. Clips whose decoding failed come last, also those of MAGI-2-ComfyUI from output/{THEIRS}. A new file appears after pressing R."})}}

    @classmethod
    def IS_CHANGED(cls, file):
        path = _path(file)
        return os.path.getmtime(path) if os.path.isfile(path) else ""

    def load(self, file):
        folder, whole = _found(file)
        if file.endswith(ENDING):
            clips = load_theirs(file)
            return clips, latent_file.together(clips)
        if not whole:
            clip = load(file)
            return [clip], latent_file.together([clip])
        latent = latent_file.read(os.path.join(folder, file))
        x = latent["samples"]
        if not latent_file.fits(latent) and not (x.ndim == 5 and x.shape[1] == 48):
            return [None], latent                                     # of another model
        from ..nodes import _samples
        return _samples(latent), latent
