# 8 steps with Alissonerdx's LoRA

Half the steps: 5 seconds at 896×512 take 1 min 24 s instead of 2 min 4 s on an RTX 5090. But the LoRA makes skin, cloth and feathers smoother. 16 steps without it look more natural.

**In *Templates*:** *MAGI-2 Faster, 8 steps*, or the file `magi2_home_lora_8_steps.json`

## Steps

1. Open the workflow and press *Download* in *Load Model*. The LoRA (184 MB) is already ticked.
2. Press Run.

By hand: put [magi2_dmd2_v3_4-6step_WIP_g0042.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/362e27c6d2750dec5cdbe06752180253da6315e7/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) into `models/loras`.

In a workflow of your own, *Load LoRA* goes between *Load Model* and the sampler.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `strength_model` | *Load LoRA* | 0.8. If the picture gets too dark or people change, lower it |
| `skip_layers` | *Load LoRA* | `0,1`: these layers of the model stay unchanged |
| `first_step` | *Load LoRA*, advanced | 5: the model makes the first four steps without the LoRA, so the clip keeps the scene of the 16 steps |
| `steps` | *Sampler* | 8, with *euler*. With fewer, movement and detail suffer. Without a LoRA, 8 steps of *uni_pc* come out cleaner than 8 of *euler*, but people who walk fast can dissolve |
| `min_bits` | *Load Model*, advanced | `auto` gives every expert at least 2 bits; with 1, colored streaks lay over the people. If you type `bits` yourself, set it to 2 |

## Time

5 seconds at 640×368 take less than 2 minutes even with 8 GB of card memory, limited on an RTX 5090. [More cards](../your-pc.md#your-card) · [All times](../results.md#clips)

[*Time Estimate*](time-estimate.md) calculates it for your PC.

[Several clips in one run](several-clips.md) share the reading from the SSD and take less time each.

## Two LoRAs in turn

`last_step` ends a LoRA early, so two can take turns: one with strength 0.4 up to step 3, the next with 0.8 from step 4.

For any number of steps, use `end_percent` 0.75 in one *Load LoRA* and `start_percent` 0.75 in the next: the change comes at step 4 of 4, 7 of 8 or 13 of 16. The same file twice, with two strengths, works too.

## Several sets in one file

A LoRA file can hold other weights for the first steps than for the last. Load it once: every step gets its set, and the report says which. All sets stay on the card, so the change takes no time.

To make such a file from finished LoRAs, run this in the folder of these nodes:

```
python engine/lora_sets.py new.safetensors first.safetensors 1-0.79 last.safetensors 0.79-0
```

The numbers are noise levels, from 1, pure noise, to 0, the finished clip. A set works in the steps that begin between its two numbers. With 4 steps, these begin at 1, 0.955, 0.875 and 0.7, so here `last.safetensors` makes step 4. The top of `engine/lora_sets.py` describes the format.

## A LoRA for the sound

Water, footsteps and other noises come out cleaner. The picture stays exactly the same. [Listen: before and after](https://huggingface.co/Mamad8/MAGI-2-sound-lora)

Our workflows for 8 and for [6 steps](lora-6-steps.md) have it already, as *Sound LoRA*. *Download* fetches it (491 MB). To run without it, press Ctrl+B on it.

In a workflow of your own:

1. Put [magi2_sound_lora_v3_mamad8.safetensors](https://huggingface.co/Mamad8/MAGI-2-sound-lora/resolve/cda6aa1d42cb3b7be1a7cf2d529503c9f5cc45b5/magi2_sound_lora_v3_mamad8.safetensors) into `models/loras` and press R.
2. Add a second *Load LoRA* behind the first and choose the file. It sets itself. ComfyUI's own *Load LoRA* works too.

A step takes 0.3 to 0.4 s longer (5 s at 896×512, RTX 5090).

**How it works:** MAGI-2 makes two sounds in the same steps, one without and one with the LoRA. The picture goes with the first, and you get the second.

`sound_when` has two other choices:

- *with the picture*: one sound for both, so the picture changes a little. ComfyUI's other samplers and a `cfg` above 1 always work like this for now
- *after the picture*: four more steps at the end make only the sound anew. 5 s at 896×512 took 30 s longer (RTX 5090)

## Other LoRAs

*Load LoRA* takes every LoRA made for MAGI-2, without converting it. Put several nodes in a row to combine them. For ComfyUI's *KSampler*, use *MAGI-2 Home Load LoRA (KSampler)*.

[MAGI-2-Ludicrous](lora-6-steps.md) by RadixArk needs only 6 steps.

Alissonerdx's newer v4, `magi2_dmd2_v4_4-6step_WIP_g0120`, makes darker clips than v3. The [current v3](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras), 113 MB, has the same name as ours and lacks layers 0, 1, 38 and 39.

If you make LoRAs: write `"use": "strength_model 0.8, first_step 5"` into the header of the file (`__metadata__`), and *Load LoRA* fills these values in when somebody chooses it. For a LoRA of the sound: `"strength_model 0, sound_strength 1, sound_when beside the picture"`.

## Problems

- **Skin looks like plastic.** That's the LoRA. Press Ctrl+B on *Load LoRA* and set `steps` to 16. If that takes too long, keep 8 steps and try `strength_model` 0.4.
- **A person appears twice in a crowd, or a fast turn breaks.** Try another seed, or 16 steps without the LoRA.
- **"… is not a LoRA for MAGI-2"** The file was made for another model.
