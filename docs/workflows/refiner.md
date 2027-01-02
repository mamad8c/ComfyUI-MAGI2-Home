# 1920×1088 at 25 fps

The refiner redraws a finished clip in one more step, about twice as large and with twice the frames: 896×512 at 12.5 fps becomes 1920×1088 at 25 fps. The sound stays.

**In *Templates*:** *MAGI-2 1920x1088 at 25 fps*, or the file `magi2_home_refiner.json`

## Steps

1. Open the workflow.
2. In *Refiner*, press *Download* (8.2 GB).
3. Press Run.

In your own workflow, connect *MAGI-2 Home Refiner* between the sampler and *Decode*, and the text to its `positive`.

**A clip from another program:** connect *Load Video* to the block [*MAGI-2 Refine*](text-to-video.md#as-one-block), or put *MAGI-2 Home Encode Clip* between *Load Video* and *Refiner*. Its sound comes back unchanged.

**A single picture** becomes larger in the same way, and stays one picture.

## Settings that matter

| Setting | What to do |
|---|---|
| `size` | *about 2.1 times*: the sizes that the refiner learned. *2 times*: exactly twice. *same size*: only twice the frames. *2560 x 1440*, *3840 x 2160*: see [below](#2560-and-3840-pixels-wide) |
| `seed` | Another seed draws other details |
| `noise`, advanced | 220. Less stays closer to the clip |
| `refine` | Off for quick tries: the clip passes through as it is |
| `one_step_lora`, advanced | Another LoRA for the refiner than the one from *Download* |
| `seconds_at_once`, advanced | 0: a long clip that doesn't fit on the card is refined in parts that overlap |
| `picture_parts`, advanced | 0: whole, and at 2560×1440 and 3840×2160 in parts if the RAM has no room. More parts: less RAM, and fine details can differ a little where they meet |

Start from 896×512 at 12.5 fps. A clip at 25 fps becomes 50 fps. [All settings](../reference/settings.md#magi-2-home-refiner)

## 2560 and 3840 pixels wide

Experimental. Choose the size in *Refiner*. The clip keeps its shape: 1280×544 becomes 2560×1088.

- **From which size?** The refiner learned to enlarge each side about 2.1 times. For 2560×1440, start from 1280×720. For 3840×2160, every start up to 1280×720 is further than it learned: it runs, and the refiner invents more.
- **RAM:** 5 seconds at 3840×2160 need about 30 GB of free RAM for the refiner, or a card with 32 GB. With less, it computes the picture in parts that overlap. The finished frames take 6.4 to 12.8 GB of RAM.
- **Card:** By calculation, 8 GB are enough: the data waits in RAM.
- **Time:** 5 seconds at 3840×2160 have 4 times the pixels of 1920×1088, so expect at least 4 times as long. *Time Estimate* shows it before you press Run.

## Time

5 seconds take 2 min 42 s on an RTX 5090, from Run to the finished MP4: 8 steps, the refiner (39 s) and the decoding (32 s). The refiner uses 10.4 GB of the card. Limited to 7.2 GB, it took 54 s: the clip's data then waits in RAM.

## Download by hand

- [magi2_refiner_int8_convrot.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/magi2_refiner/magi2_refiner_int8_convrot.safetensors), 7.0 GB, into `models/diffusion_models/magi2_refiner`
- [adapters.pt](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/loras/refiner_w1t7_1step_r128/adapters.pt), 1.2 GB, into `models/loras/refiner_w1t7_1step_r128`

Then refresh the page. [magi2_refiner_bf16.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07/magi2_refiner/magi2_refiner_bf16.safetensors) (13.5 GB) is the unpacked version of the first file. One of them is enough.

Without a browser: `python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --refiner`

## Problems

- **A face changes.** The refiner redraws small and smeared faces, and gets no picture of the person. Lower `noise`, or start from a larger clip.
- **A thin fringe around things that move fast.** It comes from the refiner, which makes two pictures out of each one. Make the clip [at 1280×720 with *Small Steps*](720p.md#faster) instead.
- **"The clip is not refined."** The card had no room for it, so the clip went on as it was. Close other programs that use the card and press Run: only the refiner runs again.
- **"… is missing"** Press *Download* in *Refiner*.

The refiner is a model by Sand.ai, the LoRA is by [gc558](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs). Alissonerdx converted the weights.
