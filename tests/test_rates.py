"""Any number of frames per second: 12.5 and 25 give what they always gave, and every other rate survives each way through ComfyUI. And 0 seconds, one picture.
python tests/test_rates.py COMFYUI, without a card and without weights"""
import asyncio, importlib, os, sys
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
N, G, L, A, V, S = (importlib.import_module(O.__package__.removesuffix(".engine") + "." + name) for name in ("nodes", "engine.generations", "engine.layout", "engine.alisson", "engine.ear_vae", "engine.settings"))
make = lambda seconds, fps, **more: O.MAGI2HomeEmptyLatent().make(192, 128, seconds, fps, **more)[0]
shapes = lambda latent: tuple(x.shape[2] for x in latent["samples"].unbind())


# the old two rates: the same shapes as before, nothing new in the latent, and the same guess, right or wrong
def before(frames, sound):
    return min((12.5, 25.), key=lambda fps: abs(L.lengths(((frames - 1) * 4 + 1 + (fps == 25)) / fps, fps)[1] - sound))


for fps in (12.5, 25., 25):
    for seconds in (.1, 1, 2.5, 5, 7.3, 10, 30):
        latent = make(seconds, fps)
        assert O.RATE not in latent and set(latent) == {"samples", "magi2_still", "magi2_lead"}
        frames = L.lengths(seconds + (2 + (fps == 25)) / fps, fps)[0]
        assert shapes(latent) == (frames, L.lengths(((frames - 1) * 4 + 1 + (fps == 25)) / fps, fps)[1])
        assert O.clip_fps(*shapes(latent)) == before(*shapes(latent)) == fps
        video, sound = shapes(latent)
        for off in (-3, -1, 1, 2, 5):                                # a sound that does not fit goes with one of the two, as before
            assert O.clip_fps(video, sound + off) == before(video, sound + off) or O._sound(video, O.clip_fps(video, sound + off)) == sound + off


class Session:
    numbers = None
    reports = ()

    def run(self, text, noise=None, drive=None, levels=None, **k):
        if drive is None:
            return [(v.float(), s.float()) for v, s in noise]
        return drive(lambda which, video, sound, a, b: (video * .1, sound * .1))


class Home:
    screen, seen = None, []

    def _begin(self, *a, fps=None, seconds=None, **k):
        self.seen.append((fps, seconds))
        return Session(), {}

    def _end(self, session):
        return "report"


class Vae:
    latent_channels = 48


text = lambda: [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None}]]
settings = lambda latent, **more: {**dict(model={}, seed=1, steps=3, sampler_name="euler", scheduler="simple", positive=text(), latent_image=latent, denoise=1., quality="balanced"), **more}
N._part = lambda *a: None
V.decode = lambda file, stats, sound, device, interrupt=None: torch.zeros(1, 2, len(sound) * 1024)
read = []                                                            # latent frames of every decoding
importlib.import_module(O.__package__ + ".frames").decode = lambda vae, z, *a: read.append(z.shape[2]) or (torch.zeros((z.shape[2] - 1) * 4 + 1, 8, 8, 3), "")
for fps in (.5, 3, 6.25, 7.3, 8, 12.4, 13.37, 23.976, 24, 26, 30, 60, 100):
    latent = make(5., fps)
    video, sound = shapes(latent)
    count = (video - 1) * 4 + 1
    assert 0 <= count - 2 - 5 * fps < 4 and sound == L.lengths(count / fps, fps)[1], (fps, count)
    for sampler in ("euler", "heun"):                                # our loop, and ComfyUI's
        node = O.MAGI2HomeKSampler()
        node.home = Home()
        Home.seen.clear()
        out, (samples,), _ = node.sample(**settings(latent, sampler_name=sampler))
        assert [round(f * (s + 2 / f), 6) for f, s in Home.seen] == [count] and Home.seen[0][0] == fps, Home.seen
        assert shapes(out) == shapes(latent) and samples[2] == fps and N._samples(out)[0][2] == fps
        (pictures,), (wave,), (rate,) = N.MAGI2HomeDecode().decode([out], [Vae()])
        assert rate == fps and len(pictures) == count - 2 and abs(wave["waveform"].shape[-1] / 44100 - len(pictures) / fps) < 1e-3
        Home.seen.clear()                                            # ComfyUI's own KSampler gets nothing but the shapes
        out, = nodes.common_ksampler(O.sampling_model({}, home=Home()), 1, 3, 1., sampler, "simple", text(), text(), latent)
        assert shapes(out) == shapes(latent) and O._sound(video, Home.seen[0][0]) == sound and abs(Home.seen[0][0] / fps - 1) < .02 and N._samples(out)[0][2] == fps
    _, samples = G.Generation(O.MAGI2HomeKSampler, settings(latent)).make(Home())
    assert samples[2] == fps
    short = {**latent, "samples": type(latent["samples"])([latent["samples"].unbind()[0][:, :, :max(1, video - 1)], latent["samples"].unbind()[1]])}      # another node cut the video
    node = O.MAGI2HomeKSampler()
    node.home = Home()
    assert N._samples(node.sample(**settings(short))[0])[0][2] == fps

# a still picture
P = importlib.import_module(O.__package__ + ".inputs")
for fps in (12.5, 25., 6.25, 24):
    for sampler in ("euler", "heun"):
        latent = make(0., fps, batch_size=2)
        assert shapes(latent)[0] == L.ALONE and latent["magi2_still"] == 4 * L.ALONE - 4 and latent["magi2_lead"] == 0
        node = O.MAGI2HomeKSampler()
        node.home = Home()
        out = node.sample(**settings(latent, sampler_name=sampler))[0]
        N._part = V.decode = None                                    # the sound decoder has nothing to do
        read.clear()
        pictures, waves, _ = N.MAGI2HomeDecode().decode([out], [Vae()])
        assert read == [1, 1]                                        # the other latent frames are not decoded
        assert [len(p) for p in pictures] == [1, 1] and all(not w["waveform"].any() and w["waveform"].shape[-1] for w in waves)
        N._part, V.decode = lambda *a: None, lambda file, stats, sound, device, interrupt=None: torch.zeros(1, 2, len(sound) * 1024)
    assert L.lengths((4 * L.ALONE - 3) / fps, fps)[0] == L.ALONE     # what the old sampler asks for
    pictures, *_ = N.MAGI2HomeDecode().decode([make(0., fps)], [Vae()], drop_last_frames=[False])
    assert len(pictures[0]) == 4 * L.ALONE - 3                       # the whole short clip, if somebody wants it
# pictures in a latent of ComfyUI have no sound: both outputs of the sampler fit Decode. A clip without sound is silent
node = O.MAGI2HomeKSampler()
node.home = Home()
out, samples, _ = node.sample(**settings({"samples": torch.zeros(2, 48, 1, 8, 12)}))
for some in ([out], samples):
    pictures, waves, _ = N.MAGI2HomeDecode().decode(some, [Vae()])
    assert [len(p) for p in pictures] == [1, 1] and all(not w["waveform"].any() and w["waveform"].shape[-1] for w in waves)
(pictures,), (wave,), (rate,) = N.MAGI2HomeDecode().decode([{"samples": torch.zeros(1, 48, 4, 8, 12)}], [Vae()])
assert len(pictures) == 13 and rate == 12.5 and not wave["waveform"].any() and wave["waveform"].shape[-1] == round(13 * 44100 / 12.5)
Vae.encode = staticmethod(lambda x: torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16))
photo = torch.rand(1, 128, 192, 3)
assert "nothing new is made" in make(0., 12.5, first_frame=photo, vae=Vae)[P.NOTES][0]
for given in (dict(last_frame=photo), dict(first_frame=photo, last_frame=photo)):
    latent = make(0., 12.5, vae=Vae, **given)
    (pictures,), *_ = N.MAGI2HomeDecode().decode([latent], [Vae()])
    assert len(pictures) == 1

# exactly so many frames, also with given pictures and as several clips; 0 changes nothing
card = N._empty_card()
N._empty_card = lambda **k: card                                      # slow, and there is nothing to empty
for fps in (12.5, 25., 6.25, 24):
    for count in (*range(1, 10), 48, 121):
        for given in ({}, dict(first_frame=photo), dict(last_frame=photo), dict(first_frame=photo, last_frame=photo)):
            latent = make(5., fps, frames=count, vae=Vae, batch_size=2, **given)
            pictures, *_ = N.MAGI2HomeDecode().decode([latent], [Vae()])
            assert [len(p) for p in pictures] == [count] * 2, (fps, count, list(given), [len(p) for p in pictures])
            assert not latent.get(P.NOTES) or count == 1 and list(given) == ["first_frame"] and "Raise frames" in latent[P.NOTES][0], latent[P.NOTES]
            assert latent["magi2_still"] >= (0 if count == 1 and "last_frame" not in given else 2)
    for seconds in (0, .4, 5):
        assert shapes(make(seconds, fps, frames=0)) == shapes(make(seconds, fps))
    assert shapes(make(9., fps, frames=1))[0] == L.ALONE and shapes(make(9., 25., frames=75)) == shapes(make(3., 25.))

O._made.clear()                                                      # a latent from elsewhere: the usual rates are recognised by their sound
assert [O.clip_fps(31, O._sound(31, fps)) for fps in O.RATES] == list(O.RATES)
assert N.MAGI2HomeSampler.INPUT_TYPES()["required"]["fps"][0] == O.MAGI2HomeEmptyLatent.INPUT_TYPES()["required"]["fps"][0] == "FLOAT"
print("12.5 and 25 as before; other rates arrive in both samplers, ComfyUI's KSampler, Run Together and Decode; 0 seconds give one picture without sound")
