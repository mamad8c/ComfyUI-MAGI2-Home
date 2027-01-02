# All workflows

In ComfyUI, open *Templates* and search for *magi*. Or get one here and drop the file into ComfyUI.

[Text](#from-a-text) · [Your picture, video or sound](#from-your-picture-video-or-sound) · [References](#with-references) · [Several clips](#several-clips-in-one-run) · [Edit and finish](#edit-and-finish) · [Plan](#plan) · [For experts](#for-experts)

**Something is wrong?** [Troubleshooting](troubleshooting.md). **A question?** [FAQ](faq.md)

## Just tell me what to use

| I want | Workflow | 5 seconds on an RTX 5090 | On a smaller card |
|---|---|---|---|
| a clip, up to 30 seconds in one go | [The main workflow](workflows/main.md) | — | from 12 GB |
| to try an idea | [8 steps](workflows/lora-8-steps.md) | 1 min 24 s | 8 GB: set 640×368, 1 min 54 s ¹ |
| a good clip | [Text to video](workflows/text-to-video.md) | 2 min 4 s | from 12 GB. RTX 4090: 3 min 45 s |
| the best quality | [Text to video](workflows/720p.md#best-quality-16-steps), set to 1280×720 | 5 min 15 s ² | from 12 GB. RTX 4090: 7 min 43 s |
| 1280×720, sooner | [1280×720](workflows/720p.md#faster) | 2 min 1 s | from 12 GB |

¹ RTX 5090 limited to 8 GB. A slower card takes longer. ² Limited to 24 GB. [Your PC](your-pc.md) shows what fits.

**A picture instead of a clip:** [from text](workflows/still-pictures.md), or [a change in yours](workflows/edit-picture.md).

**Seen a clip you like?** The [gallery](../samples/README.md) has the prompt, the settings and the workflow of each.

**On your own PC:** [*Choose Quality*](workflows/text-to-video.md#fast-good-or-best) shows how long your clip takes with Fast, Good and Best.

## From a text

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_main.jpg" width="120" alt=""> | **[The main workflow](workflows/main.md)** | up to 30 seconds in one go, 6 steps. One press each adds your own people, a voice, a first or last picture, or your sound | [Download](../workflows/magi2_home_main.json) |
| <img src="../workflows/magi2_home_t2v.jpg" width="120" alt=""> | **[Text to video](workflows/text-to-video.md)** | 5 seconds at 896×512 in 16 steps: the best quality | [Download](../workflows/magi2_home_t2v.json) |
| <img src="../workflows/magi2_home_quality.jpg" width="120" alt=""> | **[Fast, Good or Best](workflows/text-to-video.md#fast-good-or-best)** | one menu, with the time on your PC | [Download](../workflows/magi2_home_quality.json) |
| <img src="../workflows/magi2_home_idea.jpg" width="120" alt=""> | **[From one sentence](workflows/idea.md)** | *Idea* writes the long prompt for you, 8 steps. Experimental | [Download](../workflows/magi2_home_idea.json) |
| <img src="../workflows/magi2_home_lora_8_steps.jpg" width="120" alt=""> | **[8 steps](workflows/lora-8-steps.md)** | the same in half the steps | [Download](../workflows/magi2_home_lora_8_steps.json) |
| <img src="../workflows/magi2_home_lora_6_steps.jpg" width="120" alt=""> | **[6 steps](workflows/lora-6-steps.md)** | with MAGI-2-Ludicrous by RadixArk, a preview | [Download](../workflows/magi2_home_lora_6_steps.json) |
| <img src="../workflows/magi2_home_small_steps.jpg" width="120" alt=""> | **[1280×720](workflows/720p.md#faster)** | more detail, 8 steps | [Download](../workflows/magi2_home_small_steps.json) |
| <img src="../workflows/magi2_home_tall_small_steps.jpg" width="120" alt=""> | **[Tall, for phones](workflows/720p.md#faster)** | 720×1280, 8 steps | [Download](../workflows/magi2_home_tall_small_steps.json) |
| <img src="../workflows/magi2_home_25_fps.jpg" width="120" alt=""> | **[25 fps](faq.md#125-or-25-frames-per-second)** | smoother movement, 8 steps | [Download](../workflows/magi2_home_25_fps.json) |
| <img src="../workflows/magi2_home_30_seconds.jpg" width="120" alt=""> | **[30 seconds](workflows/30-seconds.md)** | the main workflow at 1280×720. Experimental | [Download](../workflows/magi2_home_30_seconds.json) |
| <img src="../workflows/magi2_home_scenes.jpg" width="120" alt=""> | **[Several scenes](workflows/scenes.md)** | one clip, scene by scene; make a bad one again. Experimental | [Download](../workflows/magi2_home_scenes.json) |
| <img src="../workflows/magi2_home_film.jpg" width="120" alt=""> | **[A film from one sentence](workflows/idea.md#a-film-from-one-sentence)** | *Idea* writes all scenes, *Scenes* makes them. Experimental | [Download](../workflows/magi2_home_film.json) |
| <img src="../workflows/magi2_home_storyboard.jpg" width="120" alt=""> | **[A film, its pictures first](workflows/storyboard.md)** | stills of every scene to choose from, then the clips. Experimental | [Download](../workflows/magi2_home_storyboard.json) |
| <img src="../workflows/magi2_home_pictures.jpg" width="120" alt=""> | **[Pictures from text, several at once](workflows/still-pictures.md#several-at-once)** | up to 4096×4096, 8 steps | [Download](../workflows/magi2_home_pictures.json) |
| <img src="../workflows/magi2_home_still_picture.jpg" width="120" alt=""> | **[A still picture](workflows/still-pictures.md#one-picture)** | one picture in 16 steps | [Download](../workflows/magi2_home_still_picture.json) |
| <img src="../workflows/magi2_home_choose_picture.jpg" width="120" alt=""> | **[Pictures first, then a clip](workflows/still-pictures.md)** | six pictures from one prompt; the one you click becomes a clip | [Download](../workflows/magi2_home_choose_picture.json) |

## From your picture, video or sound

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_first_frame.jpg" width="120" alt=""> | **[Image to video, from your photo](workflows/first-picture.md)** | your picture begins to move, 16 steps | [Download](../workflows/magi2_home_first_frame.json) |
| <img src="../workflows/magi2_home_edit_picture.jpg" width="120" alt=""> | **[Edit a picture](workflows/edit-picture.md)** | write what changes, the rest of your picture stays. 8 steps | [Download](../workflows/magi2_home_edit_picture.json) |
| <img src="../workflows/magi2_home_first_frame_small_steps.jpg" width="120" alt=""> | **[Image to video from your photo, 1280×720](workflows/first-picture.md#faster-at-1280720)** | the same, larger, 8 steps | [Download](../workflows/magi2_home_first_frame_small_steps.json) |
| <img src="../workflows/magi2_home_first_last_frame_lora_8_steps.jpg" width="120" alt=""> | **[Start and end with your pictures](workflows/first-picture.md#the-last-picture)** | the way from one picture to the other, 8 steps. Experimental | [Download](../workflows/magi2_home_first_last_frame_lora_8_steps.json) |
| <img src="../workflows/magi2_home_guide_audio.jpg" width="120" alt=""> | **[A video for your sound](workflows/your-sound.md)** | your sound stays, the model makes the video | [Download](../workflows/magi2_home_guide_audio.json) |
| <img src="../workflows/magi2_home_first_frame_guide_audio.jpg" width="120" alt=""> | **[Your picture speaks](workflows/your-sound.md#with-your-picture)** | the person in your picture speaks or sings your sound, 8 steps | [Download](../workflows/magi2_home_first_frame_guide_audio.json) |
| <img src="../workflows/magi2_home_talk.jpg" width="120" alt=""> | **[Talk](workflows/talk.md)** | the person in your picture speaks your recording, or words you type, 8 steps. Experimental | [Download](../workflows/magi2_home_talk.json) |

## With references

All experimental: make several seeds and keep the best.

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_references.jpg" width="120" alt=""> | **[Follow a movement](workflows/references.md)** | somebody else does what the person in your video does | [Download](../workflows/magi2_home_references.json) |
| <img src="../workflows/magi2_home_references_small_steps.jpg" width="120" alt=""> | **[A person or object](workflows/references.md#a-person-at-1280720-8-steps)** | from your picture into a new scene, 1280×720, 8 steps | [Download](../workflows/magi2_home_references_small_steps.json) |
| <img src="../workflows/magi2_home_voice.jpg" width="120" alt=""> | **[A given voice](workflows/references.md#a-voice)** | new words with the voice from your sound | [Download](../workflows/magi2_home_voice.json) |
| <img src="../workflows/magi2_home_rough_scene.jpg" width="120" alt=""> | **[A rough 3D scene becomes a film](workflows/rough-scene.md)** | your cuts and camera, your people and place, 8 steps. Experimental | [Download](../workflows/magi2_home_rough_scene.json) |
| <img src="../workflows/magi2_home_camera_move.jpg" width="120" alt=""> | **[You decide how the camera moves](workflows/camera-move.md)** | a move from a menu, starting from your picture, 8 steps. Experimental | [Download](../workflows/magi2_home_camera_move.json) |
| <img src="../workflows/magi2_home_references_lora_prompts.jpg" width="120" alt=""> | **[Several pictures, several clips](workflows/references.md#several-pictures-several-prompts-8-steps)** | up to 8 pictures, one clip per prompt, 8 steps | [Download](../workflows/magi2_home_references_lora_prompts.json) |

## Several clips in one run

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_several_seeds.jpg" width="120" alt=""> | **[Four clips to choose from](workflows/several-clips.md#one-prompt-several-seeds)** | one prompt, four seeds, 8 steps | [Download](../workflows/magi2_home_several_seeds.json) |
| <img src="../workflows/magi2_home_variations.jpg" width="120" alt=""> | **[Variations of a clip you like](workflows/variations.md)** | the same scene four times with other details, 8 steps | [Download](../workflows/magi2_home_variations.json) |
| <img src="../workflows/magi2_home_several_prompts.jpg" width="120" alt=""> | **[Several prompts](workflows/several-clips.md)** | one clip per prompt | [Download](../workflows/magi2_home_several_prompts.json) |
| <img src="../workflows/magi2_home_try_values.jpg" width="120" alt=""> | **[What does this setting do?](workflows/try-values.md)** | one clip per value of a setting, side by side | [Download](../workflows/magi2_home_try_values.json) |
| <img src="../workflows/magi2_home_generations.jpg" width="120" alt=""> | **[Different settings](workflows/different-clips.md)** | each clip with its own size, length and steps | [Download](../workflows/magi2_home_generations.json) |

## Edit and finish

For any clip, also from other programs.

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_continue_lora_8_steps.jpg" width="120" alt=""> | **[Continue a clip](workflows/continue.md)** | your clip goes on, 8 steps. Experimental | [Download](../workflows/magi2_home_continue_lora_8_steps.json) |
| <img src="../workflows/magi2_home_change_seconds.jpg" width="120" alt=""> | **[Change some seconds](workflows/change-seconds.md)** | a part once more with other words, the rest stays. Experimental | [Download](../workflows/magi2_home_change_seconds.json) |
| <img src="../workflows/magi2_home_improve.jpg" width="120" alt=""> | **[Improve a clip](workflows/improve.md)** | cleaner detail, a larger size, or only a painted area changed. Experimental | [Download](../workflows/magi2_home_improve.json) |
| <img src="../workflows/magi2_home_change_shape.jpg" width="120" alt=""> | **[Another shape](workflows/change-shape.md)** | 9:16, square or wider: MAGI-2 paints what is missing around your clip. Experimental | [Download](../workflows/magi2_home_change_shape.json) |
| <img src="../workflows/magi2_home_join.jpg" width="120" alt=""> | **[Join clips into a film](workflows/join.md)** | many clips in a row, with a cut or a dissolve. Needs no card | [Download](../workflows/magi2_home_join.json) |
| <img src="../workflows/magi2_home_cut.jpg" width="120" alt=""> | **[Cut a clip, loop, slow motion](workflows/cut.md)** | the good seconds of a clip, as a loop or at another speed. Needs no card | [Download](../workflows/magi2_home_cut.json) |
| <img src="../workflows/magi2_home_mix_sound.jpg" width="120" alt=""> | **[Music or a voice under a clip](workflows/mix-sound.md)** | quieter by itself while somebody speaks. Needs no card | [Download](../workflows/magi2_home_mix_sound.json) |
| <img src="../workflows/magi2_home_bridge.jpg" width="120" alt=""> | **[New seconds between two clips, or a loop](workflows/bridge.md)** | MAGI-2 makes the movement from one to the other. Experimental | [Download](../workflows/magi2_home_bridge.json) |
| <img src="../workflows/magi2_home_refiner.jpg" width="120" alt=""> | **[The refiner](workflows/refiner.md)** | 1920×1088 at 25 fps, in one more step | [Download](../workflows/magi2_home_refiner.json) |
| <img src="../workflows/magi2_home_last_pass_h3.jpg" width="120" alt=""> | **[Skin and detail from MiniMax H3](workflows/last-pass.md)** | your clip once more through another model, 42 GB of further files. Experimental | [Download](../workflows/magi2_home_last_pass_h3.json) |
| <img src="../workflows/magi2_home_compare.jpg" width="120" alt=""> | **[Compare clips](workflows/compare.md)** | several clips in one video, with their names | [Download](../workflows/magi2_home_compare.json) |

In every workflow: [faster with small steps](workflows/small-steps.md), [what the picture should not show](workflows/negative.md), [less to read with fewer experts](workflows/fewer-experts.md), [speed before quality with shortcuts](workflows/shortcuts.md), [new sound for a video](workflows/new-sound.md), [give two clips the same look](workflows/match-look.md), and [save a clip for Discord or for editing](workflows/save.md).

## Plan

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_time_estimate.jpg" width="120" alt=""> | **[Time estimate](workflows/time-estimate.md)** | how long your clip will take, before you start | [Download](../workflows/magi2_home_time_estimate.json) |

## For experts

Large clips faster, in your own workflow: [*Small Steps*](workflows/small-steps.md). A workflow made for the nodes of Alissonerdx, darkshark or mesmerlord: [one button makes it ours](workflows/from-other-nodes.md).

**Many clips overnight:** [*Night List*](workflows/night-list.md), a node for any workflow: one prompt per line, or a table. Or [from the command line](workflows/make-clip.md).

| | Workflow | What it makes | File |
|---|---|---|---|
| <img src="../workflows/magi2_home_attention.jpg" width="120" alt=""> | **[Cheaper attention](workflows/attention.md)** | less computing for large and long clips | [Download](../workflows/magi2_home_attention.json) |
| <img src="../workflows/magi2_home_ksampler.jpg" width="120" alt=""> | **[ComfyUI's *KSampler*](workflows/comfyui-samplers.md)** | our model in ComfyUI's sampler | [Download](../workflows/magi2_home_ksampler.json) |
| <img src="../workflows/magi2_home_custom_sampler.jpg" width="120" alt=""> | **[ComfyUI's custom sampler](workflows/comfyui-samplers.md)** | *SamplerCustomAdvanced* with your own noise levels | [Download](../workflows/magi2_home_custom_sampler.json) |
| <img src="../workflows/magi2_home_with_magi2_comfyui.jpg" width="120" alt=""> | **[With MAGI-2-ComfyUI](workflows/other-packs.md)** | our sampler between Alissonerdx's nodes | [Download](../workflows/magi2_home_with_magi2_comfyui.json) |
