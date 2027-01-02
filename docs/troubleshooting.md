# Troubleshooting

**A message on the screen?** Search this page for its words (Ctrl+F). "…" stands for the part that changes. **No message?** See [the table below](#no-message-but-something-is-wrong).

- **"Trying anyway"** stops nothing: the message says what could go wrong, and the clip is made if your PC can make it.
- **"CHANGED"** in the [report](reference/report.md) says what runs differently from what you chose, and why.

Messages about: [Files](#files) · [The card](#the-card) · [RAM and SSD](#ram-and-ssd) · [Size and length](#size-and-length) · [Decoding](#decoding) · [Saving](#saving) · [Cheaper attention](#cheaper-attention) · [Small steps](#small-steps) · [Prompts and samplers](#prompts-and-samplers) · [References](#references) · [LoRA](#lora) · [Nothing to do](#nothing-to-do)

**Not here?** Do what the message says. If that doesn't help, look into ComfyUI's window: when one of our nodes fails, it shows a block that begins with "MAGI-2 Home: copy from here". [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) and paste it. It holds your PC, the settings and the error, without prompts, your name or folders.

## No message, but something is wrong

**ComfyUI and speed**

| What you see | What to do |
|---|---|
| The nodes are missing in ComfyUI | Restart ComfyUI and read the lines about ComfyUI-MAGI2-Mamad in its window. ComfyUI 0.50 or newer is needed |
| No workflow under *Templates* | Open a file from `custom_nodes/ComfyUI-MAGI2-Mamad/workflows` with *Open* |
| `hf: command not found` during the download | `pip install -U huggingface_hub`, then the same command again |
| ComfyUI closes while it loads, the mouse jumps, or other programs run out of RAM | Close other programs, or set `max_ram_gb` in *Load Model* |
| A clip takes much longer than on [other PCs](your-pc.md#your-card) | Read the last column of the [report](reference/report.md#an-example): it shows whether the SSD or the card is slow. Then [A slow SSD](your-pc.md#a-slow-ssd) |
| The same seed gives another clip | [Why](reference/how-it-works.md#why-the-same-seed-can-give-another-clip) |

**Picture**

| What you see | What to do |
|---|---|
| Skin looks like plastic | Press Ctrl+B on *Load LoRA* and set `steps` to 16. It takes longer. [More](workflows/lora-8-steps.md#problems) |
| Small faces break | Use 896×512 instead of 640×368, and bring people closer to the camera. In a crowd at 1280×720: [Problems](workflows/720p.md#problems) |
| A fast turn or movement breaks | Try another seed, or 16 steps without the LoRA |
| People appear twice, or have an extra arm or leg | [The LoRA's settings](faq.md#why-do-people-appear-twice-or-look-wrong-with-alissonerdxs-lora) |
| Writing that nobody asked for, or misspelled signs | Add "No captions." to the prompt, and leave signs out of it |
| Movement looks choppy | [25 frames per second](faq.md#125-or-25-frames-per-second) |
| Specks or spots, with *Attention* | Set `method` to `full` |
| Your picture is cut, or the contrast is too hard | [First picture](workflows/first-picture.md#problems) |
| The clip cuts, or begins with your reference picture | [References](workflows/references.md#problems) |
| The person does the same thing again in a continued clip | Write only what comes next. [Continue a clip](workflows/continue.md#problems) |

**Sound**

| What you hear | What to do |
|---|---|
| Dull sound, or quiet words get lost | [`treble_db` and `even_loudness`](faq.md#the-sound-is-dull-what-can-i-do) |
| Noise around a voice | [Describe a close microphone](prompts.md#speech) |
| Music that you don't want | [Write "No music."](prompts.md#no-music) |
| Your own sound is a little changed | [Your sound](workflows/your-sound.md#problems) |

Something else? Look under "Problems" on the [page of your workflow](workflows.md).

## Files

### This file is gone, or a link to another folder. / This file is a link to another folder, and ComfyUI doesn't open those.

Copy the file itself into ComfyUI's `input` folder, press R and choose it again.

### … was not found. Press Download in 'Load Model'. Or download it from …

The file is missing, or in another folder than the message names. *Load Model* downloads it. If you have it, put it into that folder and refresh the page, or [leave it where it is](faq.md#i-have-the-files-already-can-they-stay-where-they-are) and paste its path. [By hand](weights.md#by-hand)

### No connection. It goes on by itself.

The download waits and tries again until the connection is back. Hold the mouse over the line to read the reason. If Hugging Face is blocked where you live, set `HF_ENDPOINT` to a mirror before you start ComfyUI.

### … arrived damaged twice. Press Download again, if possible in another network or without a proxy.

Something between Hugging Face and your PC changes the data. A VPN or a virus scanner can do that too.

### … is another version of this file. Rename or delete it, then press Download again.

A complete file with the same name is there. *Download* never overwrites it.

### … has another …: … bytes instead of …. / … does not give … (error …).

The file on Hugging Face was changed or moved. [Update the nodes](faq.md#how-do-i-update), then press *Download* again.

### … is a link that leads nowhere. Connect its drive, or delete the link.

The file lies on a drive that is not connected.

### … was not found. Choose another file in 'Load VAE': the clip needs ….

The workflow names a VAE that is not on your PC. Choose `wan2.2_vae.safetensors` in *Load VAE*.

### … is incomplete: … of … GB. Download it again.

The download stopped early. Press *Download* in *Load Model*, or run the same command again: it goes on where it stopped.

### … cannot be read as a safetensors file: …. Delete it and download it again.

The file is damaged, or it is a web page saved under this name.

### Choose … in '…' first.

A *Load Video*, *Load Image* or *Load Audio* node has no file. Choose yours in the node that the message names.

### … has empty parts: … of … samples hold only zeros, the first at … of … GB (…). The download probably broke off. Delete the file and download it again.

The file has its full size, but not all of its contents. That is why it has to be deleted.

### … was written again by another program: its experts no longer start at a multiple of 4096 bytes. Download the original file.

A tool converted or saved the file. The nodes read experts at fixed places, so only the original works.

### … does not belong to …: their scales differ in layer …. Download both from the same place.

Only with the four older files: they come from different versions. The single file `magi2_1-2-4bit.safetensors` avoids this.

### This VAE does not fit MAGI-2. In 'Load VAE', choose wan2.2_vae.safetensors.

The file in *Load VAE* belongs to another model. If the list has no `wan2.2_vae.safetensors`, press *Download* in *Load Model*, then refresh the page.

### … cannot read that: choose another model in 'Load Model'.

The file is made for other nodes. [Weights that work](weights.md)

### ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).

If it closed by itself while a clip was made, the RAM was probably full: see [RAM and SSD](#ram-and-ssd).

## The card

### This sampler needs an NVIDIA card. ComfyUI is running without one.

ComfyUI was started with `--cpu`, or PyTorch does not see the card. `nvidia-smi` in a terminal shows whether the driver does.

### The kernels are made for RTX 30, 40 and 50 cards and for the A100, H100 and H200, and … is not one. Trying anyway.

They are compiled for these cards. On another one they most likely do not load, and the next message follows.

### The kernels of this version did not load on …. They are made for RTX 30, 40 and 50 cards and for the A100, H100 and H200.

This version does not run on your card. [Tell us which card you have](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

### This PyTorch does not know RTX 50 cards. Trying anyway. If it fails, install PyTorch for CUDA 12.8 or newer in ComfyUI's Python.

Install it in the same Python environment that starts ComfyUI.

### The kernels for H100 and H200 did not load with this NVIDIA driver. Install version 595 or newer and restart.

On a rented machine you can't change the driver: take another one, and look at the driver's version before you rent.

### NVIDIA driver 580 or newer is needed. Install the newest one and restart the PC.

[Drivers by NVIDIA](https://www.nvidia.com/drivers)

### The NVIDIA driver stopped … (code …). Restart ComfyUI. If it happens again, install the newest NVIDIA driver.

Undo any overclocking too. If it stays, [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

### Pass … gave values that are not numbers. / Step … gave values that are not numbers.

A LoRA is too strong, the card computes wrong, or a weights file is damaged. In this order: lower `strength_model` of the LoRA; undo any overclocking and restart ComfyUI; delete the weights file and download it again.

### The self-test failed: … computes different results than ours (…). The clip may be noise. Trying anyway.

Undo any overclocking, install the newest driver and restart ComfyUI. If it fails again, [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line.

### By our calculation … GB of card memory … is missing. Trying anyway.

Even in pieces, the clip may not fit. If it stops, make it smaller or shorter, or close other programs that use the card.

If RAM is missing: a full RAM can freeze the PC. Make the clip smaller or shorter, or close other programs.

### By our calculation this needs … GB of the card, and … GB is free. Trying anyway.

If the clip then stops, make it smaller or shorter, or close other programs that use the card. The end of the message says how many seconds should fit at this size, and which size at this length.

### The card ran out of memory in step ….

Make the clip smaller or shorter, or close other programs that use the card. If another program took memory during the clip, raise `keep_free_gb` in *Load Model*. If you set `trunk_layers` or `card_gb` yourself, set them back to -1. With *Attention*, set `method` to `full`: the clip can then go on in pieces.

## RAM and SSD

### By our calculation there is not enough free RAM: this needs … GB and leaves … GB for the rest, but only … GB is free. Trying anyway.

If ComfyUI closes without a message, the RAM was full. Close other programs, or enter the number from the message as `ram_gb` in *Load Model*.

### The SSD with the experts reads only … GB/s, so the … steps take about … instead of …

The clip will be right, only slow. If it is an NVMe SSD, first look in the BIOS whether its slot runs at x4: on one PC, that raised 1.7 GB/s to 3.3. More in [A slow SSD](your-pc.md#a-slow-ssd).

### Reading … failed. The file may be incomplete, or the SSD has a problem. Press Download in 'Load Model': it completes the file.

Or compare the size of the file with [this table](weights.md#by-hand); if it is smaller, download it again.

### The weights file changed while it was read. Press ComfyUI's 'Unload Models', then Run.

Another program wrote to the file, for example a download. Wait until it has finished.

### Windows did not give … GB of RAM. / Linux did not give … GB of RAM.

Close other programs, or lower `ram_gb` in *Load Model*. On Windows, a larger page file helps too.

### Windows lets the card use only about half of the RAM directly, and refused … GB more. / The system did not let the card use … GB of RAM directly

Your driver is fine. Lower `ram_gb` in *Load Model*, for example to 16. If it stays, restart ComfyUI: its other models hold RAM in the same way.

### CHANGED: This PC did not let the card use … GB of RAM directly. The clip goes on with … GB and reads more from the SSD. It stays the same clip.

Nothing to do. A lower `ram_gb` in *Load Model* saves the first try.

## Size and length

### A picture in first_frame or last_frame needs a VAE: add 'Load VAE', choose wan2.2_vae.safetensors and connect it to vae.

The VAE turns the picture into what the model reads.

### … is … x …, but the clip is … x …. Both must have the same size: …

A picture that another pack encoded has another size than the clip. With *Empty Latent* you need not encode it: connect the picture to `first_frame`.

### CHANGED: last_frame is left out: the clip is too short for a first and a last frame.

Raise `seconds` in *Empty Latent*.

### … has no pictures. Choose another file, or check what is connected …

The file is empty or damaged, or holds only sound. Play it in a video player.

## Decoding

### Decoding failed: … The clip is not lost. It was saved as ….

Do what the first part of the message says. Then connect *MAGI-2 Home Load Latent* to *MAGI-2 Home Decode*, choose the file and press Run.

### The card has too little free memory even for decoding in the smallest pieces.

Close other programs that use the card and press Run again. Only the decoding is repeated.

### CHANGED: at_once: … instead of …, because the card's memory ran out.

The first try cost time. Next time, set `at_once` to 0 or to a smaller number.

### CHANGED: The clip is … x …, not … x …: width and height must be multiples of 16.

Type multiples of 16, such as 896 and 512.

## Saving

### … · written without FFmpeg, which this PC lacks or which failed

The clip is saved as H.264. For H.265 and ProRes, run this and restart ComfyUI:

- ComfyUI portable, in its folder: `python_embeded\python.exe -m pip install imageio-ffmpeg`
- Any other, with the Python that starts ComfyUI: `python -m pip install imageio-ffmpeg`

### … · … did not work here

This FFmpeg can't write the `codec` you chose, so the clip is saved as H.264.

### FFmpeg could not write the clip. Use ComfyUI's 'Save Video'.

The rest of the message comes from FFmpeg.

### … · too long or too large for Discord's 10 MB

The clip is saved in the `quality` you chose. For Discord, make it shorter or smaller.

### … is not in …. Refresh the page and choose another clip.

The file for *Load Latent* was moved or deleted.

## Cheaper attention

### CHANGED: Attention: full instead of …, because this clip is computed in pieces.

The clip does not fit on the card at once. In pieces, only full attention and Mamad-Attn work, and Mamad-Attn needs an RTX 30, 40 or 50 card or an A100, H100 or H200. A smaller or shorter clip may fit without pieces.

### CHANGED: Attention: full in the whole clip. … was to start in step …, and the clip has …. Lower first_step.

Set `first_step` in *Attention* to 0: the node then chooses the step.

### CHANGED: Attention: full in the whole clip, because last_step … comes before step ….

Set `last_step` in *Attention* to 10000 and `first_step` to 0.

### CHANGED: Attention: full instead of Mamad-Attn …, which needs at least … picture tokens. This clip has ….

The clip is too small for Mamad-Attn: there is nothing to choose from.

### CHANGED: Attention: … times a layer got full attention instead of Mamad-Attn …, because the card had no room for it, first in step ….

The clip is fine, but takes longer. Close other programs that use the card, or make the clip smaller or shorter.

### Mamad-Attn … gave a wrong result on this card (…), so the clip gets full attention. Please open an issue on … with this line: ….

Mamad-Attn does not work on your card yet. [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line, so that we can repair it.

### Mamad-Attn … failed in step …, layer …. The rest of the clip gets full attention. Please report this: …

[Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line.

### CHANGED: Attention: full instead of …. This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card. Update ComfyUI.

The clip is made, but takes longer. If the message stays after the update, choose `mamad 0.5` or `full` in *Attention*.

### CHANGED: Attention: full instead of …, which does not work on this PC. Reason: …

The clip is made, but takes longer. [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with the reason.

## Small steps

### CHANGED: Small steps: … instead of …, because this sampler makes … steps, and the last one always has the full size.

To choose the number yourself, set `small_steps` in *Small Steps* below `steps`.

### CHANGED: Small steps: none. … times … x … is the same size after rounding to 16.

Lower `scale` in *Small Steps*.

### CHANGED: Small steps: none, because this sampler makes only one step, and the last one always has the full size.

Raise `steps`, or bypass *Small Steps*.

### CHANGED: Small steps: the node with small_steps … and scale … is left out beside the one with … and …: ….

The node with more `small_steps` needs the larger `scale`, as in [30 seconds at 1280×720](workflows/30-seconds.md#settings-that-matter).

### CHANGED: Small steps: none. latent_image already holds noise, and that cannot be made smaller. Set small_steps in front of the first sampler.

With two samplers in a row, connect *Small Steps* to the first one.

### Small steps: detail … changes nothing here. It works with v2, v3 and v4 of our upscaler.

Set `detail` to 0.

### CHANGED: Small steps: …, because … is missing.

The workflow names an upscaler that is not on your PC, so another one took its place. For our newest, v4, choose it in *Small Steps* and press *Download*.

### CHANGED: Small steps: detail 0 instead of …, because … is missing. Press Download in 'MAGI-2 Home Small Steps'.

`detail` mixes our older upscaler v1 into the chosen one, so it needs both files. The clip was made without it. With v4, leave `detail` at 0.

### CHANGED: Small steps: … instead of …. … holds no network that this node knows. / … is for latents with … channels.

The file in `upscaler` was made for another model. Choose another one in *Small Steps*.

### CHANGED: Small steps: … instead of …, which only doubles the size, and here it grows … times.

With one *Small Steps*, set `scale` to 0.5. For any other size, choose another `upscaler`.

### Small steps: … was trained for scale …, and here it is ….

The clip is made with this upscaler all the same. For the cleanest lines, use one of the scales it names, or set `upscaler` to `pixels`: that takes about 5 s longer for 5 s at 1280×720.

### CHANGED: Small steps: … instead of …, which works with layers of the Wan 2.2 VAE.

This upscaler needs `wan2.2_vae.safetensors`: load it with ComfyUI's *Load VAE* and connect it to *Small Steps*.

### CHANGED: Small steps: pixels instead of the picture upscaler (mamad8), because its file in these nodes is ….

Install the nodes again. [How to update](faq.md#how-do-i-update)

## Prompts and samplers

### The … clips are computed one after the other. Side by side needs cfg 1, all steps, the same given pictures and sound, and the sampler euler, uni_pc, res_multistep or dpmpp_2m; 'MAGI-2 Home Run Together' does it with any settings.

The clips come out as they would alone, but take longer. To share the reading from the SSD, use [Clips with different settings](workflows/different-clips.md).

### CHANGED: …: … for all, as in generation …, because the generations share the memory.

To choose the memory settings yourself, set them in the *Load Model* of the first *Generation*.

### Generation … does not fit on the card by our calculation, not even alone.

If it stops, lower its `seconds`, `width` or `height`.

### Nothing is written in prompt …. It gets a clip all the same.

Fill the box, or choose fewer `prompts`.

### This text was not encoded for MAGI-2. Connect CLIP of 'MAGI-2 Home for KSampler' to 'CLIP Text Encode'.

The prompt went through the text encoder of another model.

### The prompt was not encoded for MAGI-2. Connect 'MAGI-2 Home Text Encode'.

*MAGI-2 Home Sampler* takes prompts from this node.

### CHANGED: … prompts came in for one clip, and the first one is used.

To use them all in one clip, write them into one prompt. For a clip of each, connect *Text Encode* to *MAGI-2 Home Sampler*.

### Nothing answers at …. Start Ollama, or the server in LM Studio.

*Idea* was told to use a program that is not running. Start it, or set `writer` to `auto`, which needs no other program.

### … is not in your own network. Use Ollama or LM Studio on this PC or at home.

*Idea* sends your sentence to no server on the internet.

### bits: write auto, rise, a number from 1 to 4, or a plan for the … steps like …, not '…'.

What is typed there is no number and no plan. `1*1+2.25*15` is a plan for 16 steps.

### This text was not encoded by our nodes. Its size fits, so the clip is made, but it may not follow the prompt.

Connect CLIP of *MAGI-2 Home for KSampler* to *CLIP Text Encode*.

### CHANGED: The sound latent has … steps, but … belong to this video. The clip is made with ….

To keep the whole sound, make the sound latent as long as the video.

### This latent does not fit MAGI-2. Use 'MAGI-2 Home Empty Latent', or a video latent for Wan 2.2 with 48 channels.

The empty latent of another model is connected.

### This latent is not from MAGI-2. Connect the latent of a MAGI-2 sampler.

The latent of another model is connected to *MAGI-2 Home Decode* or *Refiner*.

### cfg … has no effect without a negative prompt. Going on with cfg 1.

MAGI-2 was made for `cfg` 1. For another value, connect a negative prompt.

## References

### The text was encoded with references, but this sampler gets none. Trying anyway.

The clip will not follow the references. *References* needs two wires: to *Text Encode* and to *Encode References*, which goes to `ref_latents`.

### The prompt names ref_…, but nothing is connected there.

Connect the picture, video or sound to that input of *References*, or take the name out of the prompt.

### CHANGED: References: in the prompt, write … for the input ….

One input holds several pictures. Use the names from the message, or connect each picture to its own input.

### MAGI-2 was made for a reference … of … to … s, and this one runs … s. Trying anyway.

To stay within that length, cut a long one, or set `too_long` in *References* to `cut`: then only the first 30 seconds are used.

### MAGI-2 was made for … s of reference … in all, and these are … s. Trying anyway.

Use fewer or shorter ones if the clip comes out wrong.

### MAGI-2 was made for at most … references of the kind …, and these are …. Trying anyway.

It was made for 50 pictures, 10 videos and 10 sounds.

## LoRA

### The LoRA … was not found. Put it in models/loras or models/magi2/loras and refresh the page, or choose another one.

For the 8-step workflow, download [Alissonerdx's LoRA](workflows/lora-8-steps.md).

### … is not a LoRA for MAGI-2: its layers have names like ….

The file was made for another model.

### … matrices of … have another shape than MAGI-2's layers and are left out

The LoRA was made for another version of the model. The rest of it is used.

### This MODEL is not MAGI-2 Home: connect 'MAGI-2 Home for KSampler'. For other models, use ComfyUI's own 'Load LoRA'.

*Load LoRA (KSampler)* works only behind *for KSampler*.

## Nothing to do

The clip is made. These lines say what the nodes chose.

| Message | Why |
|---|---|
| The card's memory ran out in step …. The finished steps are kept, and this one is computed again with less on the card | The clip stays the same. If it happens often, another program uses the card: close it, or raise `keep_free_gb` in *Load Model* |
| The card's memory ran out in step …. The clip goes on from there … | From this step on, the clip is computed [in pieces](your-pc.md#how-the-nodes-use-your-memory) or its data waits in RAM. With full attention, it stays the same clip |
| The card is fuller than expected: trying again with a smaller share for the experts | The clip starts again by itself, up to three times |
| The card is too full for this decoding: again in … pieces | The pieces overlap; the picture differs a little from one decoded whole |
| In the first step the SSD gave about … GB/s, not the … GB/s measured on …. | The next clip measures the speed again |
| CHANGED: ram_gb …: this PC has … GB, … are used. | The workflow comes from a PC with more RAM. With `ram_gb` 0 in *Load Model*, the line goes away |
| … uses … bits …. The file fixes the precision, so quality, bits and min_bits have no effect. | The line appears with every file of [weights](weights.md) but ours |
| CHANGED: batch_size: … clips instead of …, one per prompt. | Every prompt gets its clip |
| CHANGED: scene: … instead of … | The scene with this number is not there, or not yet |
| CHANGED: bits: … has … entries, and the clip has … steps. | To choose the bits of every step yourself, write one entry per step: `1*1+2.25*15` is for 16 steps. Or set `bits` to `auto` |
| CHANGED: … 0.6 instead of 0.7, … / … 0.5 instead of 0.7: this clip is longer or larger than 0.7 can take so far. | Mamad-Attn 0.7 runs on RTX 50 for now. Version 0.5 takes over in clips of more than 5 seconds at 12.5 fps, larger than 1280×720 or computed in pieces, version 0.6 on other cards, in very small clips, and when the card has no room for 0.7 |
| Layers … keep full attention: Mamad-Attn … cannot compute them, because they have separate matrices for picture, sound and text. | These layers always get full attention with this version of Mamad-Attn |
| The generations use … different model files. Those with the same file run together, one group after the other. This is not tested yet. | Clips with the same file share the reading from the SSD |
