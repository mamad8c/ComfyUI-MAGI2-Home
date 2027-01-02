"""'Load Model' offers a LoRA again whose file is cut off. python tests/test_cut_lora.py COMFYUI, without a card"""
import asyncio, os, sys, tempfile
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths, torch
import nodes as comfy_nodes
from safetensors.torch import save
assert asyncio.run(comfy_nodes.load_custom_node(ROOT)), "the nodes did not load"
N = sys.modules[comfy_nodes.NODE_CLASS_MAPPINGS["MAGI2HomeLoadModel"].__module__]

with tempfile.TemporaryDirectory() as folder:
    folder_paths.folder_names_and_paths["loras"] = ([folder], {".safetensors"})
    path, data = os.path.join(folder, N.download.FILES["lora"].name), save({"x": torch.zeros(1000)})
    for share, there in ((1, True), (.5, False)):                     # whole, as another version; cut off
        with open(path, "wb") as f: f.write(data[:int(len(data) * share)])
        assert ("lora" in N.installed()["have"]) is there, (share, there)
with tempfile.TemporaryDirectory() as folder:                        # models/magi2/loras, which ComfyUI's own list doesn't know
    folder_paths.folder_names_and_paths["loras"], N._roots = ([], {".safetensors"}), lambda: [N.Path(folder)]
    os.makedirs(os.path.join(folder, "loras")); path = os.path.join(folder, "loras", N.download.FILES["lora"].name)
    for share, there in ((1, True), (.5, False)):
        with open(path, "wb") as f: f.write(data[:int(len(data) * share)])
        N._known.clear(); assert ("lora" in N.installed()["have"]) is there, ("magi2/loras", share, there)
f = N.download.LORAS["ludicrous"]
with tempfile.TemporaryDirectory() as folder:                        # a LoRA that 'Load LoRA' offers itself, and only to a workflow that names it
    folder_paths.folder_names_and_paths["loras"], N._roots = ([folder], {".safetensors"}), lambda: []
    def missing(*names):
        N._known.clear(); folder_paths.filename_list_cache.clear()     # the folder changes within the same moment here
        return N.download.finders["lora"](names)
    path = os.path.join(folder, f.name)
    assert missing(f.name) == dict(one=[], others=["ludicrous"], folders={"loras": [folder]}, cut={}) and not missing("other.safetensors", "")["others"] and not missing()["others"]
    _, got = N.download.survey_extra("lora", [f.name]); assert got["missing"] and got["need"] == f.size and [x["name"] for x in got["files"]] == [f.name] and not got["choices"]
    with open(path, "wb") as file: file.write(data[:len(data) // 2])
    assert missing(f.name)["others"] == ["ludicrous"] and missing(f.name)["cut"] == {"ludicrous": folder}
    with open(path, "wb") as file: file.write(data)
    assert not missing(f.name)["others"] and not N.download.survey_extra("lora", [f.name])[1]["missing"]
    for name, says in ((f.name, "Press Download in 'MAGI-2 Home Load LoRA'"), ("other.safetensors", "The LoRA other.safetensors was not found")): os.path.exists(path) and os.remove(path); missing(); assert says in N.MAGI2HomeLoadLoRA.VALIDATE_INPUTS(name)
print("a LoRA that is cut off or missing is offered again")
