"""The optional node between a sampler and 'MAGI-2 Home Decode' that makes a finished clip twice as large and twice as smooth."""
import logging
import os
import time

from .engine import anywhere, download
from .engine.alisson import Samples
from .nodes import AUTO, _embeddings, _empty_card, _places, _roots, _samples, _say, _texts, encode_prompts

log = logging.getLogger("MAGI-2 Home")
FILES = [download.REFINER[key] for key in ("refiner_bf16", "refiner_int8")]                    # auto takes the first that is there
LORA = download.REFINER["refiner_lora"]
SIZES = "about 2.1 times", "2 times", "same size", "2560 x 1440", "3840 x 2160"             # as engine/refiner.py
PLAIN, SAME = "plain prompt", "as in the sampler"
_kept = {}                                                           # the last prompts, encoded: another seed needs no second encoding


def _installed():
    """Name -> path of the refiner's files."""
    import folder_paths
    found = {}
    for name in folder_paths.get_filename_list("diffusion_models"):
        if "refiner" in name.lower() and "magi" in name.lower() and name.endswith(".safetensors") and "-of-" not in name:
            found[name.replace("\\", "/")] = folder_paths.get_full_path("diffusion_models", name)
    for root in _roots():
        for path in sorted([*root.glob("*refiner*.safetensors"), *root.glob("*refiner*/*refiner*.safetensors")]):
            found.setdefault(path.relative_to(root).as_posix(), str(path))
    found.update(anywhere.found("refiner"))
    return {name: path for name, path in found.items() if path and "1step" not in name}


def _leaf(name):
    return name.replace("\\", "/").split("/")[-1]


def _usable():
    """(name -> path without files that are cut off, key -> folder of those)"""
    found, cut, keys = _installed(), {}, {f.name: key for key, f in download.REFINER.items()}
    for name, path in list(found.items()):
        key = keys.get(_leaf(name))
        if key and not download.whole(path, download.REFINER[key].size):
            cut[key] = os.path.dirname(found.pop(name))
    return found, {key: folder for key, folder in cut.items() if download.REFINER[key].name not in map(_leaf, found)}


_unrefined = 0                                                         # how many clips went through as they were


def _pick(name, found):
    """The path of the chosen file, also if it lies in another folder now, or None."""
    if name in found:
        return found[name]
    known = {_leaf(n): path for n, path in found.items()}
    if name != AUTO:
        return known.get(_leaf(name))
    return next((known[f.name] for f in FILES if f.name in known), None) or next(iter(found.values()), None)


def missing(values):
    """For engine/download.py: what the chosen refiners need."""
    found, cut = _usable()
    keys = {f.name: key for key, f in download.REFINER.items()}
    lost = [v for v in values or [AUTO] if _pick(v, found) is None]
    named = [keys[_leaf(v)] for v in lost if _leaf(v) in keys]
    kinds = {f.kind for f in download.REFINER.values()}
    return dict(one=named[:1] or (["refiner_int8", "refiner_bf16"] if AUTO in lost else []), others=[] if _lora_path() else ["refiner_lora"], cut=cut,
                folders={kind: _places(kind) for kind in kinds})


download.finders["refiner"] = missing


def _model(name):
    path = _pick(name, _usable()[0])
    if path is None:
        raise FileNotFoundError(f"{FILES[1].name if name == AUTO else name} is missing. Press Download in 'MAGI-2 Home Refiner'." if name == AUTO or _leaf(name) in [f.name for f in FILES] else f"{name} was not found. Choose another file in 'MAGI-2 Home Refiner'.")
    return path


def _loras():
    """Name -> path of the LoRAs for the refiner, those for one step first."""
    import folder_paths
    found = {}
    for kind in ("loras", "magi2_adapters"):                         # the second: where the setup of darkshark's pack puts it
        try:
            names = folder_paths.get_filename_list(kind)
        except KeyError:                                             # a folder that ComfyUI doesn't know
            continue
        for name in names:
            if "refiner" in name.lower() and name.lower().endswith((".pt", ".safetensors")) and (path := folder_paths.get_full_path(kind, name)):
                found.setdefault(name.replace("\\", "/"), path)
    for root in _roots():
        for folder in (root, root.parent / "magi2_adapters"):
            for path in sorted(folder.glob("**/refiner*1step*/adapters.pt")):
                found.setdefault(path.relative_to(folder).as_posix(), str(path))
    return dict(sorted(found.items(), key=lambda one: "1step" not in one[0].lower()))


def _lora_path(name=AUTO):
    """The path of the chosen LoRA, also if it lies in another folder now, or None. auto: the first one for one step."""
    found = _loras()
    if name == AUTO:
        return next((path for n, path in found.items() if "1step" in n.lower()), None)
    end = "/".join(name.replace("\\", "/").split("/")[-2:])          # the files themselves are often called adapters.pt
    return found.get(name.replace("\\", "/")) or next((path for n, path in found.items() if n.endswith(end)), None)


def _lora(name=AUTO):
    path = _lora_path(name)
    if path is None and name != AUTO:
        raise FileNotFoundError(f"{name} was not found. Choose another LoRA in 'MAGI-2 Home Refiner'.")
    if path is None:
        raise FileNotFoundError(f"The refiner's LoRA, {LORA.sub}/{LORA.name}, is missing. Press Download in 'MAGI-2 Home Refiner'.")
    return path


def _prompts(text):
    """The user's words of every clip, or None where the wire doesn't hold them."""
    words = (text.get("prompts") or [text.get("prompt")]) if hasattr(text, "get") else [None]
    return list(words) if any(words) else None


class MAGI2HomeRefiner:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    OUTPUT_TOOLTIPS = ("The larger clips, for 'MAGI-2 Home Decode'.",)
    FUNCTION = "refine"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True,)
    DESCRIPTION = "Makes a finished clip about twice as large, with twice the frames, in one step: 896 x 512 at 12.5 fps becomes 1920 x 1088 at 25 fps. The sound stays. Connect it between the sampler and 'MAGI-2 Home Decode'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits."}),
            "positive": ("CONDITIONING,MAGI2_COND,MAGI2_TEXT", {"tooltip": "The same prompt as for the sampler, from 'MAGI-2 Home Text Encode'."}),
            "refiner": ([AUTO, *_installed()], {"default": AUTO, "tooltip": "auto: BF16 (13.5 GB) if it is there, otherwise INT8 (7 GB), which Download brings."}),
            "size": (list(SIZES), {"default": SIZES[0], "tooltip": "about 2.1 times: the sizes that the refiner learned, 896 x 512 becomes 1920 x 1088. same size: only twice the frames. 2560 x 1440 and 3840 x 2160, experimental: the clip fills this size and keeps its shape."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Another number gives other fine details. The same number gives the same ones again."}),
        }, "optional": {
            "noise": ("INT", {"default": 220, "min": 1, "max": 998, "advanced": True, "tooltip": "How much is drawn anew. The refiner learned 220. Less stays closer to the clip."}),
            "text": ([PLAIN, SAME], {"default": PLAIN, "advanced": True, "tooltip": f"{PLAIN}: the prompt is encoded once more, in the form that the refiner learned. {SAME}: saves these seconds."}),
            "seconds_at_once": ("FLOAT", {"display_name": "seconds_at_once (0: auto)", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.5, "advanced": True, "tooltip": "How many seconds of the clip are computed together. 0: auto, the whole clip if the card has room, otherwise parts that overlap."}),
            "picture_parts": ("INT", {"display_name": "picture_parts (0: auto)", "default": 0, "min": 0, "max": 64, "advanced": True, "tooltip": "In how many overlapping parts the picture is computed. 1: whole. More: less RAM, and fine details can differ a little where parts meet. 0: auto: whole, and at 2560 x 1440 and 3840 x 2160 in parts if the RAM has no room."}),
            "one_step_lora": ([AUTO, *_loras()], {"default": AUTO, "advanced": True, "tooltip": "The LoRA with which one step is enough. auto: the one that Download brings. Others: put them in models/loras, with 'refiner' in the name of the file or folder."}),
            "refine": ("BOOLEAN", {"default": True, "tooltip": "Off: the clip passes through unchanged, for quick tries."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, **inputs):
        """After a clip that could not be refined, the next Run tries it again."""
        return _unrefined

    @classmethod
    def VALIDATE_INPUTS(cls, refiner, one_step_lora=AUTO, refine=True):
        first = lambda x: x[0] if isinstance(x, list) else x
        if first(refine) is False:
            return True
        try:
            _model(first(refiner))
            _lora(first(one_step_lora) or AUTO)                      # None: a wire
        except FileNotFoundError as e:
            return str(e)
        return True

    def refine(self, samples, positive, refiner, size, seed, noise=(220,), text=(PLAIN,), seconds_at_once=(0.,), picture_parts=(0,), one_step_lora=(AUTO,), refine=(True,), node_id=(None,)):
        if not refine[0]:
            return ([c for s in samples for c in _samples(s)],)
        import torch
        from comfy.utils import ProgressBar
        from .engine import refiner as R
        from .engine.give_back import give_back, make_room
        from .engine.loader import fewer_threads
        from .engine.settings import free_ram_gb, not_tested
        say = _say(node_id[0])
        given, clips, sizes = [c for s in samples for c in _samples(s)], [], []
        weights = R.Weights(_model(refiner[0]), _lora(one_step_lora[0]))             # a wrong file shows before the text is encoded
        for video, *_ in given:
            w, h = video.shape[3] * 16, video.shape[2] * 16
            sizes.append(R.sized(w, h, size[0]))
        fast = sorted({fps for video, _, fps, _ in given if video.shape[1] > 1 and abs(fps - 12.5) > .01})
        if fast:
            not_tested(f"The refiner learned to go from 12.5 to 25 fps. This clip goes from {' and '.join(f'{f:g}' for f in fast)} to {' and '.join(f'{2 * f:g}' for f in fast)} fps.")

        wide = [f"{a} x {b}" for a, b in dict.fromkeys(sizes) if a * b // 256 > R.LEARNED and size[0] in R.BOXES]
        times = sorted({round(max(a / (v.shape[3] * 16), b / (v.shape[2] * 16)), 1) for (v, *_), (a, b) in zip(given, sizes)})
        if wide:
            not_tested(f"{' and '.join(wide)} is experimental: the refiner is known up to about 1920 x 1088.")
        if times[-1] > 2.2:
            not_tested(f"The refiner learned to enlarge each side about 2.1 times. Here it is {times[-1]:g} times, so it has to invent more.")

        large = size[0] in R.BOXES or picture_parts[0] > 0            # the three older sizes keep their plan, and so their clip

        # the RAM that our sampler keeps for the next clip: given back if the tokens of this one, or the frames that Decode makes of it, need it
        pixels = max(w * h * (8 * v.shape[1] - 7) for (v, *_), (w, h) in zip(given, sizes))
        after = pixels * 3 * 4 / 1e9                                 # GB of the frames
        tokens = pixels / 1024 * 5 * 4096 / 1e9
        need = max(2 * after, tokens if large else min(tokens, 24)) + 6
        if free_ram_gb() < need:
            give_back()
        mm = _empty_card()
        with fewer_threads():
            words = self._words(positive, text[0], node_id[0])
            mm = _empty_card()
            device, start = mm.get_torch_device(), time.time()
            make_room(mm, max(R.most(v, w, h) for (v, *_), (w, h) in zip(given, sizes)), device)      # experts that stay on the card for the next clip
            bar = ProgressBar(1000 * len(given), node_id=node_id[0])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                for i, (clip, (width, height)) in enumerate(zip(given, sizes)):
                    video, sound, fps, stats = clip
                    out = R.refine(video, words[i % len(words)], weights, width, height, seed[0] + i, device, noise[0], mm.throw_exception_if_processing_interrupted,
                                   lambda done, total, i=i: bar.update_absolute(i * 1000 + done * 1000 // total), say, ram=(free_ram_gb() - (0 if large else after) - 4) * 1e9, pieces=picture_parts[0], large=large, most=round(max(0, seconds_at_once[0]) * fps * 2 / 4))
                    frames = out.shape[1] > 1                        # a still stays a still
                    one = 4 * video.shape[1] - 3 - clip.still - clip.lead == 1                # also one that was made with several latent frames
                    clips.append(Samples.of(out, sound, fps * 2 if frames else fps, stats, still=max(0, clip.still * 2 - 1 + one) if frames else clip.still, lead=clip.lead * 2, own=clip.own))
            except (R.TooLarge, R.Broken) as e:                      # the clip took minutes: it goes on as it is
                global _unrefined
                _unrefined += 1
                not_tested(f"The clip is not refined. {e}")
                return (given,)
            finally:
                mm.soft_empty_cache()
        most = f", {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB of the card" if device.type == "cuda" else ""
        say(f"Refined to {' and '.join(dict.fromkeys(f'{w} x {h}' for w, h in sizes))} at {' and '.join(dict.fromkeys(f'{c[2]:g}' for c in clips))} fps in {time.time() - start:.0f} s{most}")
        return (clips,)

    @staticmethod
    def _words(positive, form, node_id):
        """[tokens, 5120] of every prompt"""
        from .engine.settings import note
        prompts = [p for one in positive for p in _prompts(one) or [None]]
        if form == PLAIN and None in prompts:
            note("This text doesn't say what the prompt was, so the refiner gets it as the sampler did. 'MAGI-2 Home Text Encode' tells the prompt.")
        elif form == PLAIN:
            from .engine.refiner import words
            from .engine.text import MODEL, WIDTH, _qwen
            key = _texts()[0], *prompts
            if key not in _kept:
                tokenizer = _qwen()[0].Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer
                texts = encode_prompts(key[0], [words(tokenizer, p) for p in prompts], node_id)
                _kept.clear()
                _kept[key] = texts
            return _kept[key]
        return [t for one in positive for t in _embeddings(one)]


NODE_CLASS_MAPPINGS = {"MAGI2HomeRefiner": MAGI2HomeRefiner}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeRefiner": "MAGI-2 Home Refiner"}
