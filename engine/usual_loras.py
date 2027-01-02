"""ComfyUI's own 'Load LoRA', and every node that calls it (rgthree's 'Power Lora Loader'), for the MODEL of 'MAGI-2 Home for KSampler'.
ComfyUI adds a LoRA to the weights of a model. Ours holds none, so the LoRA would be left out without a word. Here it goes where 'MAGI-2 Home Load LoRA (KSampler)' puts it.
Why not a method of our MODEL: ComfyUI hands it only tensors whose names it knows, and it knows no '.lora_A' without '.weight', as in Alissonerdx's files."""
import functools
import hashlib
import logging
import os

import torch

log = logging.getLogger("MAGI-2 Home")
WAYS = "load_lora_for_models", "load_bypass_lora_for_models"           # of comfy.sd


def install():
    """Called when the first MODEL is made. Every other model goes the way it always went."""
    import comfy.sd
    for name in WAYS:
        theirs = getattr(comfy.sd, name, None)
        if theirs is not None and not hasattr(theirs, "magi2"):
            setattr(comfy.sd, name, _with_ours(theirs))


def _with_ours(theirs):
    @functools.wraps(theirs)
    def load(model, clip, lora, strength_model, strength_clip, *more, **named):
        from .official import Clip
        ours, text = hasattr(getattr(model, "model", None), "home"), isinstance(clip, Clip)          # a LoRA for MAGI-2 changes nothing in the text encoder
        if not ours and not text:
            return theirs(model, clip, lora, strength_model, strength_clip, *more, **named)
        if ours:
            new = add(model, lora, strength_model, more[0] if more else named.get("lora_metadata"))
        else:
            new = None if model is None else theirs(model, None, lora, strength_model, 0, *more, **named)[0]
        return new, clip if text or clip is None else theirs(None, clip, lora, 0, strength_clip, *more, **named)[1]
    load.magi2 = True
    return load


def add(model, lora, strength, meta=None):
    """A copy of our MODEL with one more LoRA. lora: {name: tensor}, as ComfyUI read it from the file. These loaders have one strength: a file that is made for a second sound, by its header, gets it there."""
    from .lora import check, specs_of
    from .lora_use import use
    from .official import LORAS
    from ..nodes import BESIDE
    model = model.clone()
    if strength:
        path = file_of(lora, meta)
        check(path)
        says = use(path)
        some = [dict(x, beside=True) for x in specs_of(path, 0., str(strength * says.get("sound_strength", 1)))] if says.get("sound_when") == BESIDE else specs_of(path, strength)
        model.model_options[LORAS] = [*model.model_options.get(LORAS, ()), *({**x, "usual": True} for x in some)]        # usual: a line in the report, see lora.line()
    return model


def file_of(lora, meta=None):
    """The file that these tensors come from: we read LoRAs from their files. A loader that changed them gets a new one in ComfyUI's temp folder."""
    from ..nodes import _loras
    from .lora import _open
    names = sorted(key for key, x in lora.items() if x.ndim > 1) or sorted(lora)
    some = names[::max(1, len(names) // 3)][:4]
    known = _loras()
    for path in map(known.get, list(known)):
        if path is None:
            continue
        try:
            file, own = _open(path)
            if set(file.at) == set(lora) and (not meta or own == meta) and all(torch.equal(file.tensor(key).float(), lora[key].float().cpu()) for key in some):
                return path
        except (ValueError, OSError, RuntimeError):                  # a damaged file of another LoRA
            continue
    import folder_paths
    from safetensors.torch import save_file
    mark = hashlib.sha256(repr((sorted((key, tuple(x.shape)) for key, x in lora.items()), sorted((meta or {}).items()))).encode())
    for key in names:
        x = lora[key].float()
        mark.update(repr((float(x.sum()), float(x.abs().sum()))).encode())
    folder = folder_paths.get_temp_directory()
    path = os.path.join(folder, f"lora_{mark.hexdigest()[:16]}.safetensors")
    if not os.path.isfile(path):
        os.makedirs(folder, exist_ok=True)
        save_file({key: x.detach().cpu().contiguous().clone() for key, x in lora.items()}, path + ".new", metadata={str(k): str(v) for k, v in (meta or {}).items()})
        os.replace(path + ".new", path)
        log.info("A loader changed this LoRA. What it made of it is in %s.", path)
    return path
