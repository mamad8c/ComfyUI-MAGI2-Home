"""python tests/test_shown.py. The settings below a clip and in its file: which clip they belong to, the words, the time, the line itself, and every codec read by the page's code. FFmpeg, no card, no ComfyUI."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
import torch
sys.modules["nodes_test"] = NS(__path__=[str(ROOT)], __spec__=None)
sys.modules["comfy_api"] = sys.modules["comfy_api.latest"] = NS(InputImpl=NS(), io=NS(ComfyNode=object))      # for the letters of Compare Clips
shown, save, report = (importlib.import_module(f"nodes_test.engine.{x}") for x in ("shown", "save", "report"))
torch.cuda.current_device, torch.cuda.get_device_properties = lambda: 0, lambda _: NS(name="NVIDIA GeForce RTX 5090", total_memory=34_000_000_000)


def clip(**more):
    return {**dict(seed=[42], rows=[(1, 70, 2.1, .2)] * 8, notes=["PRIVATE notes"], which="", width=896, height=512, frames=125, fps=25., tokens=7000, stay=43., ring=8., side=1., layers_in_ram=0, plan="PRIVATE",
                   load_seconds=4.2, chosen="PRIVATE", asked_bits=None, ram_whole=(59., True), auto_ram=True, layers=40, auto_layers=True, card_gb=2., auto_card=True, card_taken_gb=30., card_least_free_gb=3.,
                   keep_free_gb=1., emptied=0, emptied_seconds=0., kernels="PRIVATE", torch_threads=(8, False), disk=5.5, auto_disk=True, disk_day="PRIVATE", threads=3, direct=True, reader="c", read_ahead=(True, "PRIVATE"),
                   budget=[1., 1.], tries=0, attention="mamad", lora_strengths=[.4], small=[]), **more}


def graph(seed=42, lora="sub/magi2_dmd2_v3_4-6step.safetensors", **more):
    return {"1": {"class_type": "MAGI2HomeLoadModel", "inputs": {}}, "2": {"class_type": "MAGI2HomeLoadLoRA", "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": .4}},
            "3": {"class_type": "MAGI2HomeSampler", "inputs": {"model": ["2", 0], "seed": seed, "steps": 8}}, "4": {"class_type": "MAGI2HomeDecode", "inputs": {"samples": ["3", 1]}},
            "5": {"class_type": "MAGI2HomeSaveClip", "inputs": {"images": ["4", 0], "fps": ["4", 2], **more}}}


class Queue:
    def get(self, timeout=None):
        return self.item and ((0, self.item, {}, {}, []), 7)

    def task_done(self, item_id, history):
        return "done"


clock = NS(now=1000.)
shown.time = NS(time=lambda: clock.now)
shown.watch(Queue)
shown.watch(Queue)                                                   # once is enough
queue, wire = Queue(), ["4", 0]


def run(name, seconds, *made):
    """A Run: [(graph, node, reports)] are the samplers that work in it."""
    queue.item = name
    assert queue.get(timeout=1)[1] == 7
    for g, node, reports in made:
        shown.keep(g, node, name, reports)
    clock.now += seconds


line = lambda g, seconds=5, seed=False: " · ".join(shown.about(g, wire, 896, 512, seconds, seed)[0])
queue.item = None
assert queue.get() is None and shown._run["id"] is None              # nothing waits

assert line(graph()) == "896×512 · 5 s"                              # no sampler of ours, or none that is known
run("a", 217, (graph(), "3", [clip()]))
first = "896×512 · 5 s · 8 steps · LoRA v3 at 0.4 · Mamad-Attn · RTX 5090 · made in 3 min 37 s"
assert line(graph()) == first and line(graph(), seed=True) == first + " · seed 42"
clock.now += 60
assert queue.task_done(7, {}) == "done" and line(graph()) == first   # the time stops at the first Save Clip
run("b", .2)                                                         # only saved again: the sampler does not run
assert line(graph(show_settings="on")) == first
assert line(graph(seed=43)) == "896×512 · 5 s"                       # another clip than the one that was made
run("c", 60, (graph(43), "3", [clip(seed=[43])]))
assert "1 min 0 s" in line(graph(43)) and line(graph()) .endswith("4 min 37 s")

# two clips in one film, several at once, other LoRAs, small steps, no LoRA
run("d", 100, (graph(1), "3", [clip(seed=[1, 2])]))
assert line(graph(1)).endswith("2 clips made in 1 min 40 s") and line(graph(1), 10, True).endswith("made in 1 min 40 s · seeds 1, 2")
run("e", 5000, (graph(lora="Bob's face.safetensors"), "3", [clip(small=[dict(width=640, height=368, steps=6, tokens=9, change_seconds=1., stayed=True)], lora_strengths=[(.4, .2)], attention=None)]))
assert line(graph(lora="Bob's face.safetensors")) == "896×512 · 5 s · 8 (6 small) steps · LoRA at 0.4 (sound 0.2) · full attention · RTX 5090 · made in 1 h 23 min"
two = lambda sound, **more: (lambda g: {**g, "6": {"class_type": "MAGI2HomeLoadLoRA", "inputs": {"model": ["2", 0], "lora_name": "magi2_sound_lora_v3_mamad8.safetensors", "strength_model": 0, "sound_strength": sound}},
                                        "3": {**g["3"], "inputs": {**g["3"]["inputs"], "model": ["6", 0]}}})(graph(**more))
run("s", 60, (two("1", seed=5), "3", [clip(lora_strengths=[.8, (0., 1.)])]), (two("0.0", seed=6), "3", [clip(lora_strengths=[.8])]))      # a LoRA that only changes the sound has a name too, and doesn't take that of the other
assert " · LoRA v3 at 0.8 · sound LoRA v3 at 1 · " in line(two("1", seed=5)) and " · LoRA v3 at 0.8 · Mamad-Attn" in line(two("0.0", seed=6)), line(two("1", seed=5))
run("f", 30, (graph(9), "3", [clip(lora_strengths=[], rows=[(1, 1, 1., 0.)])]))
assert line(graph(9)) == "896×512 · 5 s · 1 step · Mamad-Attn · RTX 5090 · made in 30 s"
circle = {"1": {"class_type": "A", "inputs": {"x": ["2", 0]}}, "2": {"class_type": "B", "inputs": {"x": ["1", 0]}}}
assert shown.before(circle, ["1", 0]) and shown.mark(circle, "1") and shown.about(None, None, 64, 64, 1)[1] is None

_, about = shown.about(graph(), wire, 896, 512, 5)
assert about["seconds"] and "PRIVATE" not in json.dumps(about) and "seed" not in json.dumps(about) and "Bob" not in json.dumps(about)

# the line: readable, in one row on every PC, and the picture above it as it was
for width, most in ((1280, 1), (896, 1), (512, 1), (368, 1)):
    strip = shown.strip(first.split(" · "), width)
    assert strip.shape[1:] == (width, 3) and len(strip) % 16 == 0 and len(strip) <= 16 + width / 38 * (.7 + 1.25 * most) and strip.max() > .8, (width, strip.shape)
assert len(shown.strip(first.split(" · ") + ["seeds 1, 2, 3, 4, 5"], 512)) == 48 and not torch.equal(shown.strip(["1×2", "a"], 512), shown.strip(["1×2"], 512))        # more than one row holds
images = torch.rand(6, 512, 896, 3)
below = shown.Below(images, shown.strip(first.split(" · "), 896))
assert len(list(below)) == len(below) == 6 and all(torch.equal(a[:512], b) and a.shape == below.shape[1:] for a, b in zip(below, images))

# every codec, read by the code of the page
with tempfile.TemporaryDirectory() as folder:
    files, meta = [], {"prompt": graph(), "workflow": {"nodes": [], "x": "é;=#\\\n"}}
    for codec in save.CODECS:
        for deep, tags in ((False, {**meta, "magi2": about}), (True, meta)):
            files.append(str(save.save(folder, below, 25, codec=codec, ten_bit=deep, metadata=tags)[0]))
    files.append(str(save.save(folder, images, 25)[0]))              # without a workflow
    read = json.loads(subprocess.check_output(["node", str(ROOT / "tests" / "read_clip.mjs"), *files])) if shutil.which("node") else []
if not read:
    print("no Node.js here: the files are not read by the page's code")
for i, (one, file) in enumerate(zip(read, files)):
    print(Path(file).name, json.dumps(one, ensure_ascii=False))
    if i == 6:
        assert one is None
    elif i % 2:
        assert one == f"MAGI-2 Mamad · 896×{512 + len(below.line)} · 0.2 s at 25 fps\nSteps: 8 · LoRA: v3 0.4"
    else:
        assert "RTX 5090 (32 GB) · 59.0 GB RAM" in one and one.endswith(f"From Run to the finished clip: {shown.clock(about['seconds'])}") and "PRIVATE" not in one
print("ok")
