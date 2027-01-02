# ComfyUI's own samplers

*MAGI-2 Home for KSampler* turns MAGI-2 into a `MODEL` for *KSampler*, *SamplerCustomAdvanced* and other sampler nodes.

**In *Templates*:** *MAGI-2 With ComfyUI's KSampler*, or the file `magi2_home_ksampler.json`. *MAGI-2 With ComfyUI's custom sampler*, or `magi2_home_custom_sampler.json`

## Steps

Both workflows are ready to run. In your own:

1. Connect *Load Model* to *MAGI-2 Home for KSampler*.
2. Connect its `MODEL` to your sampler, and its `CLIP` to *CLIP Text Encode*.
3. Make the latent with *MAGI-2 Home Empty Latent*.
4. In the sampler, choose *euler*, *simple*, 16 steps and `cfg` 1.
5. Decode with *MAGI-2 Home Decode*. Or use *Separate AV Latent*, *VAE Decode* and *VAE Decode Audio*, the last one with `audio_vae`.
6. Press Run.

## With other packs

| Pack | How it fits |
|---|---|
| ComfyUI's *Load LoRA*, rgthree's *Power Lora Loader* | Between *for KSampler* and your sampler. `strength_clip` changes nothing. [*Load LoRA (KSampler)*](lora-8-steps.md) can also leave out layers, which Alissonerdx's LoRA needs. A LoRA of the sound whose header says *beside the picture* changes only the sound here too |
| VideoHelperSuite | *Video Combine* takes `images`, `audio` and `fps` of *Decode*, the last one as `frame_rate`. *Load Video* gives `IMAGE` and `audio` to *Continue Clip* and *References*: set their `fps` to that of the video |
| KJNodes | Its nodes for pictures, sizes and masks fit before and after ours. Its *DiT Block Lora Loader* has no effect on MAGI-2: use one of the loaders above |

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `sampler_name` | your sampler | *euler* is the model's own. *uni_pc*, *res_multistep* and *dpmpp_2m* also use the steps before, in the same time. *heun* and others that ask twice per step take twice as long |
| `cfg` | your sampler | 1. Any other value doubles the time and uses the negative prompt |
| `quality` | *for KSampler* | Bits per weight, as in [our sampler](../reference/settings.md#magi-2-home-sampler) |

[All settings](../reference/settings.md#magi-2-home-for-ksampler)

*MAGI-2 Home Sampler (Advanced)* also has the inputs of *KSampler (Advanced)*, takes your own `noise`, `sampler` and `sigmas`, and gives a [report](../reference/report.md).

## Problems

- **The seed gives another clip than *MAGI-2 Home Sampler*.** ComfyUI makes the noise in another way. Both are right.
- **The clip stands still at the end.** *VAE Decode* keeps two frames that *MAGI-2 Home Decode* removes.
- **Noise stays in the clip.** *dpm_fast* and *dpm_adaptive* are not made for this kind of model. Choose *euler*.
