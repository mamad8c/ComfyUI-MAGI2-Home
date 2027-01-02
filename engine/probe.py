"""One full-attention Model.step at the requested size, without loading a model.

The two layer templates and the packed expert bank stay on the card. The peak
includes them and the working tensors. It excludes real model placement, LoRAs,
SSD and link transfers, text encoding and decoding. The caller owns the GPU guard.
"""
import time
from types import SimpleNamespace

import torch

from . import cu, model, selftest, settings as S
from .layout import EXPERT_LAYERS, HEADS, LAYERS, STREAMS, WIDTH

MAX_TOKENS = 160000
MAX_ESTIMATE = 120
DEADLINE = 240


class _Stop(Exception):
    pass


@torch.inference_mode()
def _step(device, sizes, check):
    gen = torch.Generator(device).manual_seed(1)
    normal = lambda *shape: torch.randn(shape, generator=gen, device=device)
    width = STREAMS * WIDTH
    net = object.__new__(model.Model)
    net.device, net.shuttle, net.energy, net.layers = device, None, {}, {}
    net.embed = {name: (normal(width, n) / n ** .5, normal(width) / 10) for name, n in (("video", 48), ("audio", 64))}
    net.final = [normal(n, width) / width ** .5 for n in (48, 64)]
    for moe, mods in ((False, 3), (True, 1)):
        check()
        layer = selftest._layer(gen, moe, mods)
        layer.mixers = [(normal(mods, 24, width) / width ** .5, normal(24)) for _ in range(2)]
        if moe:
            layer.router, layer.bias = (normal(HEADS * 256, 512) / 16).bfloat16(), normal(HEADS * 256) / 10
        for i in range(LAYERS):
            if (i in EXPERT_LAYERS) == moe:
                net.layers[i] = SimpleNamespace(i=i, **vars(layer))

    check()
    bank = selftest._bank(gen)[0]
    bank["level"] = 1 + (torch.arange(256) * 58 % 100 < 58).to(bank["level"].dtype)

    def get(key):
        check()
        return bank

    def tick():
        # Bound work already queued when a prompt arrives to a single layer.
        torch.cuda.current_stream(device).synchronize()
        check()

    loader = SimpleNamespace(get=get, release=lambda: None)
    plan = SimpleNamespace(saw=lambda layer, energy: None)
    # Full attention sees a flat sequence. Include reference rows with their
    # own modality and generate projected text directly, as during sampling.
    v, a, t = sizes
    angle = normal(sum(sizes), 48) * 3
    clip = SimpleNamespace(V=v, S=v, A=a, T=sum(sizes), grid=(v, 1, 1), sizes=list(sizes), refs=(None, None), frames={}, soft=0.,
                           sparse=None, text=normal(t, width).bfloat16(), rope=torch.cat((angle.sin(), angle.cos()), 1))
    state = normal(48, *clip.grid), normal(a, 64)
    tick()
    start = time.perf_counter()
    net.step([clip], [state], .5, .5, plan, loader, tick)
    tick()
    return time.perf_counter() - start


def run(device, sizes, cancelled=lambda: False, busy=lambda: False):
    """sizes is (video, audio, text) in tokens. Never substitute a smaller test."""
    if not isinstance(sizes, (tuple, list)) or len(sizes) != 3 or any(type(n) is not int or n <= 0 for n in sizes):
        return dict(status="limit", message="The test needs video, audio and text token counts.")
    tokens = sum(sizes)
    result = dict(tokens=tokens)
    if tokens > MAX_TOKENS:
        return dict(result, status="limit", message=f"The test stops at {MAX_TOKENS:,} tokens. This clip needs {tokens:,}.")
    deadline = time.monotonic() + DEADLINE

    def check():
        if cancelled():
            raise _Stop("cancelled", "Test cancelled.")
        if busy():
            raise _Stop("busy", "ComfyUI has a job. Try again when the queue is empty.")
        if time.monotonic() >= deadline:
            raise _Stop("timeout", f"The test stopped after {DEADLINE} seconds.")

    try:
        check()
        device = torch.device(device)
        S.check_card(device)
        with torch.cuda.device(device):
            if not cu.made_for(device):
                raise _Stop("unsupported", "The test needs an RTX 30, 40 or 50 series card or an A100, H100 or H200.")
            seconds = S.gpu_seconds(tokens) * S.slower(device)
            needed = 4 + S.work_gb(tokens)  # layer templates, driver and headroom, as in measure.py
            free = torch.cuda.mem_get_info(device)[0] / 1e9
            result.update(estimated_s=round(seconds, 2), needed_gb=round(needed, 2), free_gb=round(free, 2))
            if seconds > MAX_ESTIMATE:
                raise _Stop("limit", f"The estimated step takes {seconds:.0f} seconds. The test allows up to {MAX_ESTIMATE}.")
            if free < needed:
                raise _Stop("limit", f"The test needs about {needed:.2f} GB free on the card. Only {free:.2f} GB are free.")
            check()
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                seconds = _step(device, sizes, check)
            except Exception as error:
                # Drop the traceback (and its tensors) before releasing cached blocks.
                result.update(_failure(error))
            finally:
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device) - baseline
                torch.cuda.empty_cache()
            if "status" not in result:
                check()
                result.update(status="ok", message="One test step at full size worked.", seconds=round(seconds, 3), peak_gb=round(peak / 1e9, 3))
    except Exception as error:
        result.update(_failure(error))
    return result


def _failure(error):
    if isinstance(error, _Stop):
        status, message = error.args
    elif isinstance(error, S.SetupError):
        status, message = "unsupported", str(error)
    elif isinstance(error, torch.cuda.OutOfMemoryError) or S.card_was_full(error):
        status, message = "oom", "The card ran out of memory in the test step. Make the clip smaller or shorter."
    elif isinstance(error, (ImportError, OSError)) or any(s in str(error) for s in ("while loading", "kernels of this version", "no kernel image", "invalid device function")):
        status, message = "unsupported", "The card's programs in these nodes could not be loaded. Update the NVIDIA driver and PyTorch."
    else:
        status, message = "error", "The test step failed. For details, run tests/card_check.py of these nodes."
    return dict(status=status, message=message)
