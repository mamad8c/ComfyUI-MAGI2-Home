"""Synthetic sampler reports for test_discord.mjs. No GPU or model files."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import report

card = NS(name="NVIDIA GeForce RTX 5090 (PRIVATE)", total_memory=34_000_000_000)
sys.modules["torch"] = NS(cuda=NS(current_device=lambda: 0, get_device_properties=lambda _: card))
secret = "PRIVATE /home/bob/PRIVATE/model.safetensors C:\\Users\\PRIVATE\\test user@invalid.test 192.0.2.1 token=PRIVATE @everyone"
r = dict(seed=[42], rows=[(1,70,2.1,.2),(1.58,90,3.8,.4)], notes=[secret,report.Changed(secret)],
         which="", width=896, height=512, frames=65, fps=12.5, tokens=7000, stay=43.,ring=8.,side=1.,layers_in_ram=0,
         plan=secret, load_seconds=4.2, chosen=secret, asked_bits=None, ram_whole=(59.,True),auto_ram=True,
         layers=40,auto_layers=True,card_gb=2.,auto_card=True,card_taken_gb=30.,card_least_free_gb=3.,
         keep_free_gb=1.,emptied=0,emptied_seconds=0.,kernels=secret,torch_threads=(8,False),disk=5.5,auto_disk=True,
         disk_day=secret,threads=3,direct=True,reader="python",read_ahead=(True,secret),budget=[1.,1.58],tries=0,
         attention="mamad",lora_strengths=[0.75,0,-0.5],small=[dict(width=640,height=368,steps=1,tokens=1234,change_seconds=.3,stayed=True)])
out = [report.add(report.text(r), [secret])]
for bit, label in ((1.583,"QTIP 1.5 Mix"), (2,"QTIP 2 bit"), (4,"4 bit"), (3.5,"fixed")):
    test = dict(r,lora_strengths=[0],asked_bits="file",rows=[(bit,80,7.3,1.)],small=[],auto_disk=False,seed=[1,2],which="Clips 1 to 2: ")
    assert label in report.hardware(test)
    out.append(report.text(test))
assert "LoRA: 0.75, -0.5." in report.hardware(r)
assert "LoRA: off." in report.hardware(test)
out.append(report.text(dict(r,lora_strengths=[.8,(.4,.2),(0.,1.)])))
assert "LoRA: 0.8, 0.4 (sound 0.2), 1 for the sound." in report.hardware(dict(r,lora_strengths=[.8,(.4,.2),(0.,1.)]))
assert "LoRA: unknown." in report.hardware(dict(r,lora_strengths=[secret]))
card.name = secret
assert secret not in report.hardware(dict(r,attention=secret))
out.append(report.text(dict(r,attention=secret)))
del sys.modules["torch"].cuda
assert "GPU: unknown." in report.hardware(r)
print(json.dumps(out))
