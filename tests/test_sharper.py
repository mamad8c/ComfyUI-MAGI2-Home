"""The attention of large pictures that follow a given one gets a little sharper with their number of tokens. Up to 12,288 tokens, in clips of more than four latent frames, in pictures from text alone, and with the switch off, everything stays as it was. python tests/test_sharper.py"""
import importlib.util, math, os, sys
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("sharper", os.path.join(HERE, "engine", "sharper.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
clip = lambda tokens, frames=2, ref="tokens", given={0: "latent"}: NS(T=tokens, grid=(frames, 8, 8), refs=[ref, None], frames=given)
layer = NS(i=3, lora={"attention.linear_qkv": 1}, q_norm=torch.rand(1, 128).bfloat16() + 1, k_norm=torch.rand(1, 128), sinks=torch.randn(64).bfloat16())
before = layer.q_norm.clone(), layer.sinks.clone()

for c in (clip(300), clip(12288), clip(60000, 5), clip(338400, 94), clip(69005, 2, None, {})):           # what MAGI-2 knows, every real clip, and a picture from text alone
    assert S.factor(c) == 1. and S.sharper(layer, c) is layer
os.environ["MAGI2_SHARPER"] = "0"
assert S.factor(clip(69005)) == 1. and S.sharper(layer, clip(69005)) is layer
del os.environ["MAGI2_SHARPER"]

assert S.factor(clip(69005)) == S.factor(clip(69005, 2, None)) == S.factor(clip(69005, 2, "tokens", {})) > 1.19      # a given first picture or a reference, either is enough
last = 1.
for tokens in (12289, 16700, 36960, 69005, 135000):
    f, seen = S.factor(clip(tokens)), S.sharper(layer, clip(tokens))
    assert f > last and abs(f - 1 - math.log(tokens / S.KNOWN) / S.STEEP) < 1e-12
    for a, b in ((seen.q_norm, layer.q_norm), (seen.sinks, layer.sinks)):
        assert a.dtype == b.dtype and torch.allclose(a.float(), b.float() * f, rtol=2 ** -8)
    assert seen.k_norm is layer.k_norm and seen.lora is layer.lora and seen.i == 3, "nothing else changes"
    last = f
assert torch.equal(layer.q_norm, before[0]) and torch.equal(layer.sinks, before[1]), "the layer itself stays, other clips of the same run use it"
print("sharper attention: factors ok")

# Through the real kernels: the exact attention of our nodes, and ours in plain PyTorch, both against softmax(factor x scores)
if torch.cuda.is_available():
    sys.path.insert(0, HERE)
    from engine import model, selftest
    with torch.inference_mode():
        gen = torch.Generator("cuda").manual_seed(8)
        c = NS(sizes=[200, 60, 45], T=305, grid=(2, 10, 10), refs=["tokens", None], frames={})
        angle = torch.randn((c.T, 48), device="cuda", generator=gen) * 3
        c.rope, S.KNOWN = torch.cat((angle.sin(), angle.cos()), 1), 30
        for moe, mods in ((True, 1), (False, 3)):                                                            # a layer with one matrix for all kinds, and one with a matrix each
            f, x = selftest._layer(gen, moe, mods), torch.randn((c.T, 6144), device="cuda", generator=gen).bfloat16()
            want = selftest._attention(NS(**{**vars(f), "q_norm": f.q_norm * S.factor(c), "sinks": f.sinks * S.factor(c)}), x, c)
            near, far = (selftest._off(model.attention(one, x.clone(), c), want) for one in (S.sharper(f, c), f))
            assert near < selftest.LIMIT["attention"] and far > 3 * near, (near, far)
    print(f"sharper attention: kernels ok, factor {S.factor(c):.3f}")
