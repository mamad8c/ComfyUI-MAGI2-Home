"""A whole LATENT in one file, and back: video and sound of every clip, and all that our samplers know about them. The numbers stay as they are.
latent_tensor holds the video, as in the files of ComfyUI's 'Save Latent'. The rest of the LATENT is a tree in the metadata that names its tensors."""
import json
import logging
import os
import struct

import torch

from .system import remove, replace

log = logging.getLogger("MAGI-2 Home")
KEY = "magi2_latent"                                                  # in the metadata: the tree
VIDEO, SOUND = "latent_tensor", "magi2_sound"
_headers = {}                                                         # (path, time, size) -> its metadata


def _plant(value, tensors, name):
    """value -> what JSON can hold. Its tensors go into `tensors`."""
    from .alisson import Own
    from .references import Latents
    down = lambda v, at: _plant(v, tensors, f"{name}.{at}")
    if isinstance(value, torch.Tensor):
        tensors[name] = value.detach().cpu().contiguous().clone()       # a file can't hold two tensors that share memory
        return {"tensor": name}
    if getattr(value, "is_nested", False):
        return {"nested": [down(v, i) for i, v in enumerate(value.unbind())]}
    if isinstance(value, Own):
        return {"own": {k: down(getattr(value, k), k) for k in ("wave", "rate", "before", "latent")}}
    if isinstance(value, Latents):
        return {"references": [down(dict(value), "of"), down(vars(value), "with")]}
    if isinstance(value, dict):
        return {"dict": [[k, down(v, k)] for k, v in value.items() if isinstance(k, str)]}
    if isinstance(value, (list, tuple)):
        return {"tuple" if isinstance(value, tuple) else "list": [down(v, i) for i, v in enumerate(value)]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):                                        # a number of numpy
        return value.item()
    raise TypeError(type(value).__name__)


def _grow(tree, get):
    from comfy.nested_tensor import NestedTensor
    from .alisson import Own
    from .references import Latents
    if not isinstance(tree, dict):
        return tree
    (kind, value), = tree.items()
    if kind == "tensor":
        return get(value)
    if kind == "own":
        return Own(**{k: _grow(v, get) for k, v in value.items()})
    if kind == "dict":
        return {k: _grow(v, get) for k, v in value}
    parts = [_grow(v, get) for v in value]
    if kind == "references":
        out = Latents()
        out.clear()
        out.update(parts[0])
        vars(out).update(parts[1])
        return out
    return {"nested": NestedTensor, "list": list, "tuple": tuple}[kind](parts)


def fits(latent):
    """Whether this LATENT holds clips of MAGI-2 with their sound."""
    x = latent.get("samples") if isinstance(latent, dict) else None
    if not getattr(x, "is_nested", False) or len(x.unbind()) < 2:
        return False
    video, sound = x.unbind()[:2]
    return video.ndim == 5 and video.shape[1] == 48 and sound.ndim == 3 and sound.shape[1] == 64


def write(latent, path, more=None):
    """more: further metadata, such as the workflow."""
    from safetensors.torch import save_file
    from .inputs import NOTES
    tensors, tree = {}, []
    for key, value in latent.items():
        if key == NOTES:                                              # for the report of the sampler that comes next
            continue
        try:
            new = {}
            tree.append([key, _plant(value, new, key)])
            tensors.update(new)
        except TypeError as e:                                        # of another pack
            log.info("Not in the file: %s (%s).", key, e)
    names = {"samples.0": VIDEO, "samples.1": SOUND} if fits(latent) else {"samples": VIDEO}
    text = json.dumps(tree)
    for old, new in names.items():
        if old in tensors:
            tensors[new] = tensors.pop(old)
            text = text.replace(json.dumps({"tensor": old}), json.dumps({"tensor": new}))
    tensors["latent_format_version_0"] = torch.tensor([])             # ComfyUI's sign that the numbers need no scale
    part = path + ".part"
    try:
        save_file(tensors, part, metadata={**(more or {}), KEY: text})
        replace(part, path)
    except BaseException:                                             # a full disk: no half file stays behind
        remove(part)
        raise


def about(path):
    """The metadata of a file, or {}. Reads nothing else of it."""
    try:
        seen = os.stat(path)
        key = path, seen.st_mtime_ns, seen.st_size
        if key not in _headers:
            with open(path, "rb") as f:
                size, = struct.unpack("<Q", f.read(8))
                _headers[key] = {k: "" if k in ("prompt", "workflow") else v for k, v in json.loads(f.read(min(size, 100_000_000))).get("__metadata__", {}).items()}
        return _headers[key]
    except Exception:                                                 # not a safetensors file, or gone
        return {}


def read(path):
    """A file from write() -> LATENT."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        latent = {key: _grow(value, f.get_tensor) for key, value in json.loads(f.metadata()[KEY])}
    remember(latent)
    return latent


def remember(latent):
    """What 'Empty Latent' and 'Continue Clip' keep for ComfyUI's own samplers, which pass only the numbers on."""
    from . import continued, official
    if not fits(latent):
        return
    video, sound = latent["samples"].unbind()[:2]
    if latent.get(official.RATE):
        official._made[video.shape[2], sound.shape[2]] = latent[official.RATE]
    if latent.get(continued.PAST) is not None:
        continued.remember(video, latent[continued.PAST], latent[continued.PAST].later)


def together(clips):
    """Samples of the same size, length and rate -> one LATENT."""
    from comfy.latent_formats import Wan22
    from comfy.nested_tensor import NestedTensor
    from .alisson import OWN
    from .official import RATE, RATES, clip_fps
    one, fps = clips[0], float(clips[0][2])
    own = getattr(one, "own", None)
    if not len(one[1]):                                               # pictures, made without sound
        return {"samples": Wan22().process_out(torch.stack([c[0].float().cpu() for c in clips]))}
    return {"samples": NestedTensor([Wan22().process_out(torch.stack([c[0].float().cpu() for c in clips])), torch.stack([c[1].float().cpu().T for c in clips])]),
            "magi2_still": getattr(one, "still", 0), "magi2_lead": getattr(one, "lead", 0), **({} if fps in RATES[:2] and clip_fps(one[0].shape[1], len(one[1])) == fps else {RATE: fps}), **({} if own is None else {OWN: own})}


def latents(samples):
    """What the wires of any sampler bring, a list -> a list of LATENTs, as few as possible."""
    from .alisson import clips, is_theirs
    out, groups = [], {}
    for one in samples:
        if isinstance(one, dict) and not is_theirs(one):
            out.append(one)
            continue
        for clip in clips(one):
            groups.setdefault((tuple(clip[0].shape), tuple(clip[1].shape), float(clip[2]), getattr(clip, "still", 0), getattr(clip, "lead", 0), id(getattr(clip, "own", None))), []).append(clip)
    return out + [together(group) for group in groups.values()]


def workflow(prompt, extra):
    """As ComfyUI writes it into its files: a file that is dropped on the page opens its workflow."""
    from comfy.cli_args import args
    if args.disable_metadata:
        return {}
    from .media_files import shared
    prompt, extra = shared(prompt, extra)
    return {**({} if prompt is None else {"prompt": json.dumps(prompt)}), **{k: json.dumps(v) for k, v in (extra or {}).items()}}


def teach(nodes):
    """ComfyUI's own 'Save Latent' stops at a clip with sound, and its 'Load Latent' would read only the picture. With this, both know our clips. All other latents go the old way."""
    save, load = nodes.SaveLatent.save, nodes.LoadLatent.load
    if hasattr(save, "magi2"):
        return

    def new_save(self, samples, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None, **k):
        if not fits(samples):
            return save(self, samples, filename_prefix, prompt, extra_pnginfo, **k)
        import folder_paths
        folder, name, count, sub, _ = folder_paths.get_save_image_path(filename_prefix, self.output_dir)
        file = f"{name}_{count:05}_.latent"
        write(samples, os.path.join(folder, file), workflow(prompt, extra_pnginfo))
        shown = {"ui": {"latents": [{"filename": file, "subfolder": sub, "type": "output"}]}}
        return {**shown, "result": (samples,)} if nodes.SaveLatent.RETURN_TYPES else shown

    def new_load(self, latent, **k):
        import folder_paths
        try:
            path = folder_paths.get_annotated_filepath(latent)
        except ValueError:                                           # ComfyUI only opens what really lies in its folders
            raise ValueError("This file is a link to another folder, and ComfyUI doesn't open those. Copy the file itself into ComfyUI's input folder.") from None
        return (read(path),) if KEY in about(path) else load(self, latent, **k)

    new_save.magi2 = new_load.magi2 = True
    nodes.SaveLatent.save, nodes.LoadLatent.load = new_save, new_load
