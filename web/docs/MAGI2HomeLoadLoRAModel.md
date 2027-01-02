The same as *MAGI-2 Home Load LoRA*, whose page names settings for Alissonerdx's LoRA. This node is for the `MODEL` of *MAGI-2 Home for KSampler*. ComfyUI's own *Load LoRA* and rgthree's *Power Lora Loader* work there too, with only a file and a strength.

- **`lora_name`**: a file from `models/loras` or `models/magi2/loras`
- **`strength_model`** (default 1): how strongly it works. 0 switches it off, unless `sound_strength` is a number
- **`skip_layers`** (advanced, default empty): layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1`. `38:0.5` gives layer 38 half of the strength. `auto` leaves out the layers known to do harm
- **`first_step`** (advanced, default 1): the LoRA works from this step on. ComfyUI's scheduler sets the length of the steps
- **`last_step`** (advanced, default 10000): the LoRA works up to this step. 10000: to the end
- **`sound_strength`** (advanced, default same): how strongly the LoRA changes the sound. same: as `strength_model`. Or a number: if the sound is good but the picture too harsh, lower `strength_model` and write the old number here
- **`start_percent`**, **`end_percent`** (advanced, default 0 and 1): from where to where in the steps the LoRA works, for any number of steps. 0 to 0.75 is steps 1 to 3 of 4, or 1 to 6 of 8. The steps keep their length
- **`sound_when`** (advanced, default with the picture): for a LoRA of the sound, with `strength_model` 0. *beside the picture*: only the sound changes, and the picture stays exactly as it is without the LoRA. Almost no extra time. Needs `cfg` 1 and the sampler *euler*, *dpmpp_2m*, *res_multistep* or *uni_pc*. With others, the LoRA works with the picture, and the report says so. Experimental
- **`model`** (wire): from *for KSampler* or another node of this kind
