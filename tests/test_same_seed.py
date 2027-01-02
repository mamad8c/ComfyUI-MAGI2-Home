"""A reference that was made with the seed of the new clip: the clip gets other noise, and everything else keeps its own, bit for bit. python tests/test_same_seed.py COMFYUI, without a card"""
import asyncio, importlib, logging, os, sys, types
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
from comfy.nested_tensor import NestedTensor
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"].__module__]
N, R, L, C = (importlib.import_module(O.__package__ + "." + name) for name in ("own_noise", "references", "layout", "continued"))
logging.getLogger("MAGI-2 Home").setLevel(logging.ERROR)
seen, told = [], []
S = importlib.import_module(O.__package__ + ".settings"); S.note = told.append


class Session:
    numbers = None

    def run(self, text, noise=None, **k):
        seen.append(noise)
        return [(v.clone(), s.clone()) for v, s in noise]


class Home:
    screen = None

    def _begin(self, *a, **k):
        return Session(), {}

    def _end(self, session):
        return "report"


def start(refs=None, seed=42, noise=None, clips=1, **more):
    """The noise of every clip with which the sampler begins, and whether the report says that it is another one"""
    node = O.MAGI2HomeKSamplerAdvanced(); node.home = Home(); seen.clear(); told.clear()
    latent = {**nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"]().make(384, 256, 2., 12.5, batch_size=clips)[0], **more}
    node.sample({}, "enable", seed, 3, 1., "euler", "simple", [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None}]], latent, 0, 10000, "disable", "balanced", "auto", O.SHIFT, O.SOUND_SHIFT, noise=noise, ref_latents=refs)
    return seen[0], N.LINE in told


same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))
rest = lambda own, share=.15, seed=1: share * own + (1 - share ** 2) ** .5 * torch.randn(own.shape, generator=torch.Generator().manual_seed(seed))       # a finished one still holds so much of its noise
picture, clip, sound = (lambda **k: R.Latents(images=[k["x"]])), (lambda x: R.Latents(videos=[x], video_fps=[12.5])), (lambda x: R.Latents(audios=[x], audio_parents=[-1]))

(own,), line = start()
video, heard = own
assert not line and video.shape[1:] == (video.shape[1], 16, 24), video.shape
# made with this seed: other noise, for the pictures or for the sound, the same in every run
near = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].abs() < .05 and abs(a.std() - 1) < .03
for refs in (picture(x=rest(video[:, :1])), picture(x=rest(video[:, 3:4])), clip(rest(video)), clip(rest(video[:, :2]))):
    (new,), line = start(refs)
    assert line and told.count(N.LINE) == 1 and near(new[0], video) and torch.equal(new[1], heard) and same(new, start(refs)[0][0])
for refs in (sound(rest(heard, .5)), sound(rest(heard, .5)[5:])):
    (voice,), line = start(refs)
    assert line and told.count(N.LINE) == 1 and near(voice[1], heard) and torch.equal(voice[0], video) and same(voice, start(refs)[0][0])
assert torch.equal(new[0], L.noise(tuple(video.shape), 42, "base_video_2", "cpu")) and torch.equal(voice[1], L.noise(tuple(heard.shape), 42, "base_audio_2", "cpu"))
second = new[0]
# the next edit of that edit: it holds both noises
(third,), line = start(picture(x=rest(video[:, :1]) + .15 * second[:, :1]))
assert line and torch.equal(third[0], L.noise(tuple(video.shape), 42, "base_video_3", "cpu"))
# all others keep their noise, bit for bit
for refs, seed in ((None, 42), (picture(x=rest(video[:, :1])), 43), (picture(x=rest(video[:, :1, :, :23])), 42), (picture(x=torch.randn(48, 1, 16, 24)), 42), (picture(x=torch.zeros(48, 1, 16, 24)), 42), (sound(rest(heard, .5)), 43), (sound(torch.randn(90, 64)), 42)):
    (new,), line = start(refs, seed)
    assert not line and same(new, start(None, seed)[0][0])
scene, line = start(picture(x=rest(video[:, :1])), **{C.AFTER: "a scene"})      # a continued clip has a name of its own
assert not line and same(scene[0], start(None, **{C.AFTER: "a scene"})[0][0])
# a given first picture, a finished clip from denoise on, and a given sound: the same. A sound that is given from end to end needs no noise, so nothing changes
both = lambda v, a: NestedTensor([v[None].clone(), a.T[None].clone()])
frame, whole, part = torch.zeros_like(video), both(torch.zeros_like(video), rest(heard, .5)), torch.ones(1, 1, heard.shape[0])
frame[:, :1] = rest(video[:, 5:6])
assert torch.equal(start(samples=both(frame, torch.zeros_like(heard)))[0][0][0], second) and torch.equal(start(samples=both(rest(video), rest(heard, .5)))[0][0][1], voice[1])
assert not start(samples=both(frame, torch.zeros_like(heard)), seed=43)[1] and start(samples=whole)[1] and not start(samples=whole, noise_mask=NestedTensor([torch.ones_like(video[None, :1]), 0 * part]))[1]
# of several clips, only the one with this seed
both, line = start(picture(x=rest(video[:, :1])), 41, clips=3)
assert line and same(both[0], start(None, 41)[0][0]) and not torch.equal(both[1][0], video) and same(both[2], start(None, 43)[0][0]) and same(both[1], start(picture(x=rest(video[:, :1])))[0][0])
# our variations too. Another node's noise stays what it is
varied = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeVariation"]().make(42, 0., 5)[0]
assert same(start(None, 7, varied)[0][0], own) and same(start(picture(x=rest(video[:, :1])), 7, varied)[0][0], start(picture(x=rest(video[:, :1])))[0][0])


class Theirs:
    seed = 42

    def generate_noise(self, latent):
        return NestedTensor([torch.randn(x.shape, generator=torch.Generator().manual_seed(3)) for x in latent["samples"].unbind()])


(plain,), _ = start(None, 7, Theirs())
(new,), line = start(picture(x=rest(plain[0][:, :1])), 7, Theirs())
assert not line and same(new, plain)
# the sampler with everything in one node draws its noise in model.py
M, fake, words = importlib.import_module(O.__package__ + ".model"), types.SimpleNamespace(device=torch.device("cpu"), project=lambda text: text), torch.rand(6, 5120)
make = lambda refs=None, seed=42: (lambda c: (c.video, c.audio))(M.Clip(fake, words, 384, 256, 2., seed, refs=refs))
mine = make()[0]
held = picture(x=rest(mine[:, :1]))
assert torch.equal(mine, L.noise(tuple(mine.shape), 42, "base_video", "cpu")) and torch.equal(make(held)[0], L.noise(tuple(mine.shape), 42, "base_video_2", "cpu")) and same(make(held, 43), make(None, 43))
print("A reference with the seed of the new clip gives other noise, everything else stays as it was")
