"""ComfyUI's 'Load LoRA' and the nodes that call it change the MODEL of 'MAGI-2 Home for KSampler' like our own node, and other models as before. A sound of VideoHelperSuite is a sound.
python tests/test_usual_loras.py COMFYUI [FOLDERS of rgthree-comfy, ComfyUI-VideoHelperSuite, ComfyUI-KJNodes], without a card and without weights"""
import asyncio, importlib, os, sys, tempfile
from collections.abc import Mapping
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
others = [os.path.abspath(x) for x in sys.argv[2:]]
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import comfy.sd, folder_paths, nodes
earlier, calls = comfy.sd.load_lora_for_models, []
comfy.sd.load_lora_for_models = lambda *a, **k: calls.append((a, k)) or earlier(*a, **k)          # a pack that was here before us
from safetensors.torch import save_file
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
U, L, M = (importlib.import_module(O.__package__ + "." + name) for name in ("usual_loras", "lora", "many_references"))

folder = tempfile.mkdtemp()
folder_paths.add_model_folder_path("loras", folder, is_default=True)
folder_paths.set_temp_directory(tempfile.mkdtemp())
layer = "block.layers.7.mlp.shared_down_proj"
make = lambda seed: {layer + ".lora_A": torch.randn(8, 2048, generator=torch.Generator().manual_seed(seed)).half(), layer + ".lora_B": torch.randn(6144, 8, generator=torch.Generator().manual_seed(seed + 9)).half()}
for name, seed in (("one", 1), ("two", 2)):                          # the same names and shapes: only the numbers tell them apart
    save_file(make(seed), os.path.join(folder, f"magi_test_{name}.safetensors"), metadata={"lora_alpha": "4"})
save_file({"blocks.0.q.lora_A.weight": torch.ones(4, 8), "blocks.0.q.lora_B.weight": torch.ones(8, 4)}, os.path.join(folder, "magi_test_wrong.safetensors"))
path = lambda name: os.path.join(folder, f"magi_test_{name}.safetensors")

before = comfy.sd.load_lora_for_models
assert not hasattr(before, "magi2")                                  # nothing is replaced before there is a MODEL of ours
model = O.sampling_model({"experts": "x", "trunk": "x"})
once = comfy.sd.load_lora_for_models
assert once is not before
O.sampling_model({"experts": "x", "trunk": "x"})
assert comfy.sd.load_lora_for_models is once                         # not wrapped twice

own = O.MAGI2HomeLoadLoRAModel().load(model, "magi_test_two.safetensors", .8)[0].model_options[O.LORAS]
made, = nodes.LoraLoaderModelOnly().load_lora_model_only(model, "magi_test_two.safetensors", .8)
assert [{k: v for k, v in s.items() if k != "usual"} for s in made.model_options[O.LORAS]] == list(own) and own[0]["path"] == path("two") and O.LORAS not in model.model_options, (made.model_options[O.LORAS], own)
for node, start, of in ((O.MAGI2HomeLoadLoRAModel, model, lambda m: m.model_options[O.LORAS]), (nodes.NODE_CLASS_MAPPINGS["MAGI2HomeLoadLoRA"], {}, lambda m: m["loras"])):           # beside the picture: a second sound gets what the LoRA does to the sound
    look = lambda *given, **more: [(s["strength"], s.get("kinds"), s.get("beside"), s.get("first")) for s in of(node().load(start, "magi_test_two.safetensors", *given, sound_when="beside the picture", **more)[0]) if s["strength"]]
    assert look(0., sound_strength="0.7", first_step=3) == [(.7, (0., .7), True, 3)] and look(.8) == [(.8, (0., .8), True, None), (.8, (.8, 0.), None, None)], (look(0., sound_strength="0.7", first_step=3), look(.8))
    assert "after the picture" not in O.MAGI2HomeLoadLoRAModel.INPUT_TYPES()["optional"]["sound_when"][0]
clip = O.Clip("x")
made, same = nodes.LoraLoader().load_lora(made, clip, "magi_test_one.safetensors", .5, 1.)
assert same is clip and [(s["path"], s["strength"]) for s in made.model_options[O.LORAS]] == [(path("two"), .8), (path("one"), .5)]
assert O.LORAS not in nodes.LoraLoader().load_lora(model, clip, "magi_test_one.safetensors", 0, 1.)[0].model_options
try:
    nodes.LoraLoaderModelOnly().load_lora_model_only(model, "magi_test_wrong.safetensors", 1.)
    raise SystemExit("a LoRA for another model was taken without a word")
except ValueError as e:
    assert "is not a LoRA for MAGI-2" in str(e), e

# the sound LoRA through ComfyUI's loader: only the sound, in a second sound, with the one strength that this node has. A file without that line in its header: as before
says = {"lora_alpha": "4", "use": "strength_model 0, sound_strength 1, sound_when beside the picture"}
save_file(make(3), os.path.join(folder, "magi_test_sound.safetensors"), metadata=says)
save_file(make(4), os.path.join(folder, "magi_test_older.safetensors"), metadata={**says, "use": "strength_model 0, sound_strength 1"})
for name, want in (("sound", (.8, (0., .8), True)), ("older", (.8, None, None))):
    made_, = nodes.LoraLoaderModelOnly().load_lora_model_only(model, f"magi_test_{name}.safetensors", .8)
    assert [(s["strength"], s.get("kinds"), s.get("beside")) for s in made_.model_options[O.LORAS]] == [want], made_.model_options[O.LORAS]

# a loader that changes the tensors: they get a file of their own, once
some = make(1); some[layer + ".lora_B"] = some[layer + ".lora_B"] * 2
a, b = (comfy.sd.load_lora_for_models(model, None, some, 1., 0)[0].model_options[O.LORAS][0]["path"] for _ in range(2))
assert a == b and os.path.dirname(a) == folder_paths.get_temp_directory() and torch.equal(L._read({"path": a})[0][layer][1], some[layer + ".lora_B"].float())

assert "taken over" in L.line(made.model_options[O.LORAS][0]) and L.line(own[0]) is None and not calls       # the report says it; the way of the other models was not used

# another model: the same arguments and the same result, also if another pack has replaced the function before or after us
class Other:
    model = clip = None
def same_for_others():
    for given, named in (((Other, None, some, 1., 0.), {}), ((Other, Other, some, .3, .4), {"lora_metadata": {"a": "b"}}), ((None, Other, some, 0, 1.), {}), ((Other, Other, some, 1., 1., {"a": "b"}), {})):
        calls.clear(); answer = object(), object()
        theirs[0] = lambda *a, **k: answer
        got = comfy.sd.load_lora_for_models(*given, **named)
        assert got is answer and len(calls) == 1 and len(calls[0][0]) == len(given) and all(x is y for x, y in zip(calls[0][0], given)) and calls[0][1] == named
theirs, real = [earlier], earlier
earlier = lambda *a, **k: theirs[0](*a, **k)
same_for_others()
ours, after = comfy.sd.load_lora_for_models, []
comfy.sd.load_lora_for_models = lambda *a, **k: after.append(1) or ours(*a, **k)
for again in range(3):
    O.sampling_model({"experts": "x", "trunk": "x"})
    same_for_others()
assert len(after) == 12                                              # each call went through the other pack once
calls.clear()
assert len(nodes.LoraLoaderModelOnly().load_lora_model_only(model, "magi_test_one.safetensors", 1.)[0].model_options[O.LORAS]) == 1 and not calls
earlier = real

if others:                                                           # the real ones
    import server
    import comfy_extras.nodes_post_processing                       # ComfyUI loads its own nodes before the packs
    loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
    from app.assets.manager import default_asset_manager
    server.PromptServer(loop, default_asset_manager())
for root in others:
    assert loop.run_until_complete(nodes.load_custom_node(root)), root
    print("loaded:", os.path.basename(root))
    if "Power Lora Loader (rgthree)" not in nodes.NODE_CLASS_MAPPINGS or "rgthree" not in root:
        continue
    power = nodes.NODE_CLASS_MAPPINGS["Power Lora Loader (rgthree)"]()
    made, same = power.load_loras(model=model, clip=clip, lora_1={"on": True, "lora": "magi_test_one.safetensors", "strength": .7}, lora_2={"on": False, "lora": "magi_test_two.safetensors", "strength": 1})
    assert same is clip and [(s["path"], s["strength"]) for s in made.model_options[O.LORAS]] == [(path("one"), .7)]
    print("rgthree: ok")


class Lazy(Mapping):                                                 # as VideoHelperSuite gives a sound
    def __init__(self, one): self.one = one
    def __getitem__(self, key):
        if self.one is None: raise Exception("VHS failed to extract audio from x.mp4:\nmore")
        return self.one[key]
    def __iter__(self): return iter(self.one)
    def __len__(self): return len(self.one)
wave = {"waveform": torch.rand(1, 2, 44100 * 3), "sample_rate": 44100}
assert [g.kind for g in M.gather({"ref_1": Lazy(wave)}).groups] == [g.kind for g in M.gather({"ref_1": wave}).groups]
S, K = (importlib.import_module(O.__package__ + "." + name) for name in ("settings", "continued"))
S.told()
assert K.read(torch.rand(20, 32, 32, 3), Lazy(wave), 12.5, 1.)[2] is not None and not S.told()
assert K.read(torch.rand(20, 32, 32, 3), Lazy(None), 12.5, 1.)[2] is None and "gives no sound" in str(S.told()[0])

if "VHS_VideoCombine" in nodes.NODE_CLASS_MAPPINGS:                 # there and back: our pictures, sound and frame rate into a file, and the file into 'Continue Clip' and 'References'
    import subprocess
    folder_paths.set_output_directory(tempfile.mkdtemp())
    pictures = torch.rand(25, 64, 96, 3)
    out = nodes.NODE_CLASS_MAPPINGS["VHS_VideoCombine"]().combine_video(images=pictures, frame_rate=12.5, loop_count=0, filename_prefix="x", format="video/h264-mp4", audio={"waveform": torch.rand(1, 2, 88200) * .1, "sample_rate": 44100},
                                                                        pix_fmt="yuv420p", crf=19, save_metadata=False, trim_to_audio=False, unique_id="1")
    file = out["result"][0][1][-1]
    rate = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,r_frame_rate", "-of", "csv=p=0", file], capture_output=True, text=True).stdout.split()
    assert "video,25/2" in rate and any(x.startswith("audio") for x in rate), rate
    silent = file.replace(".mp4", "_silent.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", file, "-an", "-c", "copy", silent], check=True)
    for path_, sound in ((file, True), (silent, False)):
        images, count, audio, info = nodes.NODE_CLASS_MAPPINGS["VHS_LoadVideoPath"]().load_video(video=path_, force_rate=0, custom_width=0, custom_height=0, frame_load_cap=0, skip_first_frames=0, select_every_nth=1, format="None", unique_id="1")[:4]
        S.told()
        end, fps, heard = K.read(images, audio, 12.5, 1.)
        assert end.count == 25 and (heard is not None) == sound == (not S.told()), (end.count, heard, sound)
    assert M.gather({"ref_1": images, "ref_2": nodes.NODE_CLASS_MAPPINGS["VHS_LoadVideoPath"]().load_video(video=file, force_rate=0, custom_width=0, custom_height=0, frame_load_cap=0, skip_first_frames=0, select_every_nth=1, format="None", unique_id="1")[2]}).groups[1].kind == "audio"
    print("VideoHelperSuite: ok")
print("ok")
