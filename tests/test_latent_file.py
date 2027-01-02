"""A saved latent is the clip itself: every number, every clip of a batch, given pictures and sounds, the memory of a continued clip. It works wherever a fresh one works, also with ComfyUI's own nodes.
python tests/test_latent_file.py COMFYUI, without a card and without weights"""
import asyncio, importlib, json, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import folder_paths, torch
import nodes
from comfy.nested_tensor import NestedTensor
from safetensors import safe_open
first = nodes.SaveLatent.save
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
N = sys.modules[O.__package__.rsplit(".", 1)[0] + ".nodes"]
L, X, A, R, K, I, V = (importlib.import_module(O.__package__ + "." + name) for name in ("latent_file", "rescue", "alisson", "references", "continued", "inputs", "ear_vae"))
Save, Load, Decode, Empty = (nodes.NODE_CLASS_MAPPINGS["MAGI2Home" + name] for name in ("SaveLatent", "LoadLatent", "Decode", "EmptyLatent"))
N._part = K._part = lambda *a: None
V.decode = lambda file, stats, sound, device, interrupt=None: sound.reshape(len(sound), 2, 32).movedim(1, 0).flatten(1).repeat_interleave(32, 1)[None] / 9
importlib.import_module(O.__package__ + ".frames").decode = lambda vae, z, *a: (z[0, :3].movedim(0, -1).repeat_interleave(4, 0)[3:].clone(), "")


class Vae:
    latent_channels = 48


def same(a, b, at=""):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b), at
    elif getattr(a, "is_nested", False):
        assert b.is_nested; same(a.unbind(), b.unbind(), at)
    elif isinstance(a, dict):
        assert type(a) is type(b) and set(a) == set(b), (at, set(a) ^ set(b))
        for k in a: same(a[k], b[k], f"{at}.{k}")
        if isinstance(a, R.Latents): same(vars(a), vars(b), at)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)): same(x, y, f"{at}.{i}")
    elif isinstance(a, A.Own):
        same(vars(a), vars(b), at)
    else:
        assert a == b, (at, a, b)


def decoded(samples):
    images, sounds, rates = Decode().decode(samples, [Vae()])
    return [*images, *(s["waveform"] for s in sounds)], rates


def fresh(fps=12.5, clips=2, **more):
    """As a sampler gives it."""
    latent = Empty().make(192, 128, 2., fps, batch_size=clips)[0]
    video, sound = latent["samples"].unbind()
    return {**latent, "samples": NestedTensor([torch.randn_like(video), torch.randn_like(sound)]), **more}


with tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out); folder_paths.set_input_directory(out + "/latents")
    names = lambda: Load.INPUT_TYPES()["required"]["file"][0]
    path = lambda name: os.path.join(out, "latents", name)
    assert names() == []
    graph, extra = {"1": {"class_type": "X", "inputs": {"text": "a fox"}}}, {"workflow": {"nodes": []}}
    video, sound = fresh()["samples"].unbind()
    past = R.Latents([torch.randn(9, 64)], [], [torch.randn(48, 4, 4, 6)], [0], [12.5])
    past.before, past.soft, past.until = 1.04, .3, .5
    own = A.Own(torch.randn(2, 5000), 48000, .5, sound[0].T[:20].clone())
    mask = NestedTensor([torch.ones(2, 1, video.shape[2], 1, 1).expand(-1, -1, -1, 8, 12), torch.ones_like(sound[:, :1])])
    cases = dict(plain=fresh(), rate=fresh(24.), one=fresh(25., 1), given=fresh(noise_mask=mask, magi2_lead=5, **{A.OWN: own}), improve=fresh(magi2_improve={"strength": .4, "sound": True}),
                 continued=fresh(**{K.PAST: past, K.AFTER: "abc"}), half={**fresh(), "samples": NestedTensor([video.half(), sound.half()])}, frames=fresh(magi2_still=5))
    for name, latent in cases.items():
        shown = Save().save([latent], [f"{name}/take"], [True], [graph], [extra])["ui"]["latents"]
        assert shown == [{"filename": "take_00001_.latent", "subfolder": f"latents/{name}", "type": "output"}] and names()[0] == f"{name}/take_00001_.latent", (shown, names())
        O._made.clear(); K._past.clear()
        samples, back = Load().load(names()[0])
        same(latent, back, name)
        (a, rates), (b, again) = decoded([latent]), decoded(samples)
        same(a, b, name); same(a, decoded([back])[0], name)
        assert rates == again and len(samples) == len(latent["samples"].unbind()[0])
        assert O._made == ({tuple(x.shape[2] for x in latent["samples"].unbind()): 24.} if name == "rate" else {}) and bool(K._past) == (name == "continued")
        with safe_open(path(names()[0]), "pt") as f:
            assert json.loads(f.metadata()["prompt"]) == graph and json.loads(f.metadata()["workflow"]) == extra["workflow"]
            assert torch.equal(f.get_tensor("latent_tensor"), latent["samples"].unbind()[0])
        assert not [f for f in os.listdir(path(name)) if f.endswith(".part")]

    # the other wire: one Samples for each clip. Those that fit together share a file
    clips = N._samples(cases["given"])
    assert len(Save().save([*clips, *N._samples(cases["rate"])], ["latents/wire"], [False])["ui"]["latents"]) == 2
    given = next(n for n in names() if len(L.about(path(n))) and "wire" in n and Load().load(n)[1].get(A.OWN))
    samples, back = Load().load(given)
    assert len(samples) == 2 and "prompt" not in L.about(path(given)) and samples[0].lead == 5
    assert all((x - y).abs().max() < 1e-4 for x, y in zip(decoded(clips)[0], decoded(samples)[0]))

    # pictures without sound, on both wires of the sampler
    picture = {"samples": torch.randn(2, 48, 1, 8, 12)}
    for some in ([picture], N._samples(picture)):
        Save().save(some, ["still/take"], [False])
        samples, back = Load().load(next(n for n in names() if "still" in n))
        assert len(samples) == 2 and tuple(samples[0][1].shape) == (0, 64) and back.keys() == {"samples"} and (back["samples"] - picture["samples"]).abs().max() < 1e-4
        assert [len(x) for x in decoded(samples)[0]] == [1] * 4

    # a sampler makes the same of both: from noise that is left over, and with a denoise below 1
    class Session:
        reports, numbers = (), None
        def run(self, text, noise=None, drive=None, levels=None, **k):
            return [(v.float(), s.float()) for v, s in noise] if drive is None else drive(lambda which, video, sound, a, b: (video * .1, sound * .1))

    class Home:
        screen = None
        def _begin(self, *a, **k): return Session(), {}
        def _end(self, session): return "report"

    text = [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None}]]
    def sampled(latent, **more):
        node = nodes.NODE_CLASS_MAPPINGS["MAGI2HomeKSamplerAdvanced"](); node.home = Home()
        return node._run({}, 7, 6, 1., "euler", "simple", text, None, latent, **more)[0]
    for name in ("plain", "rate", "given"):
        back = Load().load(f"{name}/take_00001_.latent")[1]
        for how in (dict(add_noise=False, start=3), dict(denoise=.5)):
            same(sampled(cases[name], **how), sampled(back, **how), name)

    # ComfyUI's own nodes: they stopped at a clip with sound
    try:
        first(nodes.SaveLatent(), cases["plain"], "latents/x"); raise SystemExit("ComfyUI saves these now: teach() is not needed any more")
    except AttributeError as e:
        print("ComfyUI alone:", e)
    for name in ("plain", "rate", "given", "continued"):
        file = nodes.SaveLatent().save(cases[name], "latents/ComfyUI", graph, extra)["ui"]["latents"][0]["filename"]
        same(cases[name], nodes.LoadLatent().load(file)[0], name); same(cases[name], Load().load(file)[1], name)
    picture = {"samples": torch.randn(1, 4, 8, 8)}                    # of any other model: as always
    file = nodes.SaveLatent().save(picture, "latents/sd")["ui"]["latents"][0]["filename"]
    assert torch.equal(nodes.LoadLatent().load(file)[0]["samples"], picture["samples"]) and L.about(path(file)).keys() == {"prompt"} and file not in names()
    if hasattr(folder_paths, "is_within_directory") and os.name != "nt":                  # a link to somewhere else: newer versions of ComfyUI refuse it
        import tempfile
        with tempfile.TemporaryDirectory() as far:
            os.rename(path(file), far + "/far.latent"); os.symlink(far + "/far.latent", path(file))
            try: nodes.LoadLatent().load(file); raise SystemExit("ComfyUI opens links")
            except ValueError as e: assert "Copy the file itself" in str(e), e
        names()                                                       # its goal is gone now
    other = {"samples": NestedTensor([torch.randn(1, 128, 2, 4, 4), torch.randn(1, 8, 9, 16)])}
    try: nodes.SaveLatent().save(other, "latents/other"); raise SystemExit("other models' clips go the old way")
    except AttributeError: pass

    # clips whose decoding failed come last, also those of earlier versions, and work everywhere too
    old = X.save(clips[0]); os.utime(old, (2e9, 2e9))
    assert names()[-1] == os.path.basename(old) and names()[0] != names()[-1]
    samples, back = Load().load(names()[-1])
    assert all((x - y).abs().max() < 1e-4 for x, y in zip(decoded(samples)[0], decoded([back])[0])) and (samples[0].lead, back["magi2_lead"], len(samples)) == (5, 5, 1) and back[A.OWN].rate == 48000
    sampled(back, denoise=.5)
    import safetensors.torch as T
    whole = T.save_file
    def full(tensors, file, metadata=None):
        open(file, "wb").write(b"half"); raise OSError("disk full")
    T.save_file = full
    try: Save().save([cases["plain"]], ["full"]); raise SystemExit("said nothing")
    except OSError as e: assert "disk full" in str(e) and not [f for _, _, fs in os.walk(out) for f in fs if f.endswith(".part") or "full" in f]
    T.save_file = whole
    open(path("broken.latent"), "wb").write(b"no"); assert "broken.latent" not in names()
    for wrong in ("../x.latent", "gone.latent"):
        try: Load().load(wrong); raise SystemExit(wrong)
        except FileNotFoundError: pass
    alone = {"samples": video}                                         # without sound
    Save().save([alone], ["silent"]); silent, back = Load().load(names()[0]); assert {len(x[1]) for x in silent} == {0}; same(alone, back)
print("a saved latent is the same clip, for our nodes and for ComfyUI's own")
