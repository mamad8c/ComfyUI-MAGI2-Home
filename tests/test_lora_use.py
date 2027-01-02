"""What a LoRA says in its header about its own strengths. python tests/test_lora_use.py"""
import json, os, struct, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import lora_use

with tempfile.TemporaryDirectory() as d:
    def file(name, meta, cut=0):
        head = json.dumps({"__metadata__": meta, "block.layers.0.attention.linear_proj.lora_A": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}).encode()
        with open(os.path.join(d, name), "wb") as f:
            f.write((struct.pack("<Q", len(head)) + head + bytes(4))[:-cut or None])
        return os.path.join(d, name)
    assert lora_use.use(file("sound.safetensors", {"name": "magi2_sound_lora", "use": "strength_model 0, sound_strength 1"})) == {"strength_model": 0, "sound_strength": 1}
    assert lora_use.use(file("beside.safetensors", {"use": "strength_model 0, sound_strength 1, sound_when beside the picture"})) == {"strength_model": 0, "sound_strength": 1, "sound_when": "beside the picture"}
    assert lora_use.use(file("never.safetensors", {"use": "sound_when never, sound_strength 1"})) == {"sound_strength": 1}
    assert lora_use.use(file("other.safetensors", {"use": "strength_model: 0.8; first_step = 5, steps 8, sound_strength same"})) == {"strength_model": .8, "first_step": 5}
    assert lora_use.use(file("silent.safetensors", {"method": "dmd2"})) == lora_use.use(file("words.safetensors", {"use": "as you like"})) == {}
    assert lora_use.use(file("cut.safetensors", {"use": "strength_model 0"}, 3)) == {}, "a file that is cut off"
print("ok")
