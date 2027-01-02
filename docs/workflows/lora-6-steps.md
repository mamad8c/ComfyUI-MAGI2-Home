# 6 steps with MAGI-2-Ludicrous

[MAGI-2-Ludicrous](https://huggingface.co/RadixArk/MAGI-2-Ludicrous-Preview) is a LoRA by RadixArk: 6 steps instead of 16. It is a preview, and RadixArk is working on the next version.

**In *Templates*:** *MAGI-2 Faster, 6 steps*, or the file `magi2_home_lora_6_steps.json`

## Steps

1. Open the workflow and press *Download*. The LoRA has 1.2 GB.
2. Press Run.

By hand: put [magi2_ludicrous_preview_lora_bf16.safetensors](https://huggingface.co/RadixArk/MAGI-2-Ludicrous-Preview/resolve/a33239646ec4cd89ea9ab3a4772576298323d793/magi2_ludicrous_preview_lora_bf16.safetensors) into `models/loras`.

*Sound LoRA* (491 MB) makes water, footsteps and other noises cleaner, and the picture stays the same. [More](lora-8-steps.md#a-lora-for-the-sound)

In your own workflow, choose it in *Load LoRA*, between *Load Model* and the sampler. *Download* appears there too.

## Settings

| Setting | Node | Value |
|---|---|---|
| `strength_model` | *Load LoRA* | 1 |
| `skip_layers` | *Load LoRA* | empty |
| `first_step` | *Load LoRA*, advanced | 1 |
| `steps` | *Sampler* | 6, with *euler* and *simple* |

If you choose this LoRA in our workflow for 8 steps, *Load LoRA* changes its own values by itself. Set `steps` in the sampler.

RadixArk made it for clips of about 5 seconds at 896×512 and 1280×720. Larger and longer ones run too, but RadixArk still sees room for improvement there.

## Time

5 seconds at 896×512 took 1 min 12 s on an RTX 5090 with 94 GB of RAM, loading included. [*Time Estimate*](time-estimate.md) calculates it for your PC.
