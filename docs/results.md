# Results

How long clips took, and what came out right and wrong. 31 December 2026.

- **On your card:** [Your PC](your-pc.md#your-card) has the short table, [Time Estimate](workflows/time-estimate.md) calculates your clip.
- **What can go wrong:** small faces, fast turns, writing. [What was judged](#what-was-judged)

## Clips

From Run to the finished MP4, for the first clip after a start of ComfyUI. All with sound, seed 42 and the full Wan 2.2 decoder, at 12.5 frames per second unless noted: 5 seconds are 65 computed frames, 30 seconds are 377.

First 5 seconds at 896×512, then smaller and larger sizes, other lengths, several clips in one run, and finished clips made better. Within each: more steps first, then the fastest.

| Card | Card memory | RAM | SSD | Size | Length | Steps | Workflow | Time | Per step |
|---|---|---|---|---|---|---|---|---|---|
| RTX 5090 | 32 GB | 60 GB | 10.2 GB/s | 896×512 | 5 s | 16 | Text to video | 2 min 4 s | 6.7 s |
| RTX 5090 | 32 GB | 60 GB | 11.5 GB/s | 896×512 | 5 s | 16 | Text to video: [dancer](../samples/README.md#dancer) | 2 min 10 s | 6.8 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 11.4 GB/s | 896×512 | 5 s | 16 | Text to video | 2 min 11 s | 7.0 s |
| RTX PRO 6000 | 24 GB ² | 32 GB | 8.9 GB/s | 896×512 | 5 s | 16 | Text to video: QTIP file | 3 min 30 s | 11.6 s |
| RTX 4090 | 24 GB | 61 GB | 7.4 GB/s | 896×512 | 5 s | 16 | Text to video | 3 min 45 s | 12.2 s |
| RTX PRO 4500 | 24 GB ¹ | 30 GB | 11.4 GB/s | 896×512 | 5 s | 16 | Text to video | 4 min 6 s | 13.8 s |
| RTX 4090 | 24 GB | 61 GB | 7.3 GB/s | 896×512 | 5 s | 16 | Text to video: QTIP file | 4 min 32 s | 14.3 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 11.5 GB/s | 896×512 | 5 s | 16 | Text to video: 4-bit file | 5 min 31 s | 19.5 s |
| RTX PRO 4000 | 24 GB | 24 GB | 7.4 GB/s | 896×512 | 5 s | 16 | Text to video | 5 min 54 s | 20.2 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 3.5 GB/s | 896×512 | 5 s | 16 | Text to video | 6 min 56 s | 23.2 s |
| RTX PRO 6000, a 24 GB slice | 24 GB | 31 GB | 9.0 GB/s | 896×512 | 5 s | 16 | Text to video | 7 min 51 s | 24.4 s |
| A40 | 48 GB | 50 GB | 13.3 GB/s | 896×512 | 5 s | 16 | Text to video | 8 min 11 s | 25.0 s |
| RTX 4000 Ada | 20 GB | 71 GB | 6.4 GB/s | 896×512 | 5 s | 16 | Text to video | 9 min 26 s | 32.4 s |
| RTX 5090 | 32 GB | 60 GB | 10.2 GB/s | 896×512 | 5 s | 8 | 8 steps with Alissonerdx's LoRA | 1 min 24 s | 7.7 s |
| RTX 5090 | 32 GB | 60 GB | 10 GB/s | 896×512 | 5 s | 8 | 25 fps with Mamad-Attn: [knight](../samples/README.md#knight) | 2 min | — |
| RTX 5090 | 32 GB | 60 GB | 10.2 GB/s | 896×512 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 1 min 10 s | — |
| RTX 5090 | 24 GB ¹ | 32 GB | 11.4 GB/s | 896×512 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 1 min 16 s | 9.4 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 3.5 GB/s | 896×512 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 3 min 45 s | 29.4 s |
| RTX 5090 | 16 GB ¹ | 32 GB | 10.2 GB/s | 640×368 | 5 s | 8 | 8 steps with Alissonerdx's LoRA | 1 min 43 s | 10.9 s |
| RTX 5090 | 12 GB ¹ | 32 GB | 10.2 GB/s | 640×368 | 5 s | 8 | 8 steps with Alissonerdx's LoRA | 1 min 46 s | 11.5 s |
| RTX 5090 | 8 GB ¹ | 32 GB | 10.3 GB/s | 640×368 | 5 s | 8 | 8 steps with Alissonerdx's LoRA | 1 min 54 s | 12.4 s |
| RTX 4090 | 16 GB ³ | 32 GB | 5.6 GB/s | 640×368 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 2 min 30 s | 21.3 s |
| RTX 4090 | 12 GB ³ | 32 GB | 5.6 GB/s | 640×368 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 2 min 33 s | 22.1 s |
| RTX 4090 | 8 GB ³ | 32 GB | 5.6 GB/s | 640×368 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 2 min 35 s | 22.4 s |
| RTX 5090 | 8 GB ¹ | 32 GB | 3.7 GB/s | 640×368 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 3 min 42 s | 31.3 s |
| RTX 5090 | 12 GB ¹ | 16 GB | 3.7 GB/s | 640×368 | 5 s | 6 | 6 steps with Alissonerdx's LoRA | 3 min 57 s | 34.6 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 11.4 GB/s | 1280×720 | 5 s | 16 | Text to video | 5 min 15 s | — |
| RTX 4090 | 24 GB | 61 GB | 7.3 GB/s | 1280×720 | 5 s | 16 | Text to video | 7 min 43 s | 25.6 s |
| RTX PRO 4000 | 24 GB | 24 GB | 7.4 GB/s | 1280×720 | 5 s | 16 | Text to video | 16 min 6 s | 56.3 s |
| RTX 4000 Ada | 20 GB | 71 GB | 6.5 GB/s | 1280×720 | 5 s | 16 | Text to video | 23 min 3 s | 81.4 s |
| RTX 5090 | 32 GB | 60 GB | 10.0 GB/s | 1280×720 ⁴ | 5 s | 8 | 5 seconds at 1280×720, 8 steps | 2 min 1 s | — |
| RTX PRO 4500 | 32 GB | 61 GB | 6.5 GB/s | 1440×1072 | 5 s | 16 | Text to video | 22 min 50 s | 79.3 s |
| RTX PRO 4500 | 32 GB | 61 GB | 6.5 GB/s | 1440×1072 | 5 s | 8 | 8 steps with Alissonerdx's LoRA and Mamad-Attn | 7 min 57 s | 50.0 s |
| RTX 5090 | 32 GB | 60 GB | 9.9 GB/s | 640×368 | 6 s | 8 | Several scenes: 2 | 3 min 37 s | — |
| RTX 5090 | 32 GB | 31 GB | 6.6 GB/s | 640×368 | 9 s | 8 | Scenes in one pass: [harbour](../samples/README.md#harbour) | 2 min 28 s | — |
| RTX 5090 | 32 GB | 60 GB | 9.7 GB/s | 640×368 | 9 s | 8 | Several scenes: 3 | 4 min 35 s | — |
| RTX 5090 | 32 GB | 94 GB | 14.2 GB/s | 720×512 ⁷ | 30 s | 6 | Main workflow: [summer games](../samples/README.md#neighbours-summer-games-30-seconds), 8-bit weights | 4 min 33 s | — |
| RTX 5090 | 32 GB | 94 GB | 12.2 GB/s | 1280×720 ⁴ | 30 s | 8 | 30 seconds at 1280×720 | 10 min 39 s | — |
| RTX 5090 | 24 GB ¹ | 32 GB | 3.5 GB/s | 896×512 | 5 s | 16 | Several clips: 4 prompts | 8 min 42 s | — |
| A40 | 48 GB | 50 GB | 13.1 GB/s | 896×512 | 5 s | 16 | Several clips: 2 clips | 14 min 16 s | 24.7 s |
| RTX 5090 | 24 GB ¹ | 32 GB | 11.4 GB/s | 896×512 | 5 s | 6 | 6 steps with Alissonerdx's LoRA: 4 prompts | 3 min 15 s | — |
| RTX 5090 | 24 GB ¹ | 32 GB | 3.5 GB/s | 896×512 | 5 s | 6 | 6 steps with Alissonerdx's LoRA: 4 prompts | 4 min 39 s | — |
| RTX PRO 4000 | 24 GB | 24 GB | 7.4 GB/s | 640×368 | 5 s | 16 | Several clips: 4 prompts | 10 min 49 s | 36.9 s |
| RTX 5090 | 32 GB | 125 GB | 5.7 GB/s | 896×512 | 5 s | 8 ⁵ | Improve Clip, from 640×368: [moose](../samples/README.md#before-and-after-improve-clip) | 1 min 33 s | — |
| RTX 5090 | 32 GB | 125 GB | 5.6 GB/s | 896×512 | 3 s | 8 | Bridge: QTIP 1.5 Mix file | 1 min 56 s | — |
| RTX 4090 | 24 GB | — | — | 1344×768 | 5 s | 4 | [MiniMax H3](workflows/last-pass.md), for a finished clip | 2 min 7 s | — |
| RTX 5090 | 32 GB | 60 GB | 10.0 GB/s | 1920×1088 ⁶ | 5 s | 8 | The refiner | 2 min 42 s | — |

¹ Of 32 GB. ² Of 96 GB. ³ Of 24 GB. ⁴ Step 1 at 640×368, steps 2 to 6 at 960×544. ⁵ `strength` 0.35 makes 4 of them. ⁶ The steps at 896×512. ⁷ Step 1 at half the size, steps 2 to 4 at three quarters.

RAM is what the PC or container allowed. For several clips, the time is for all of them.

## Upscalers

*Small Steps* with our v4, the picture upscaler and pixels, on the same eight clips: [table](workflows/small-steps.md#which-upscaler).

## What was judged

Actions, people and speech first, then stains, sharpness and sound. Most rows rest on one to three clips.

| What | What we saw |
|---|---|
| People, animals and speech at 896×512: [moose](../samples/moose.mp4), [station](../samples/station.mp4), [fox](../samples/fox.mp4) | right, with every word |
| [One person near the camera at 1280×720](../samples/moose_720p.mp4) | right |
| [30 seconds at 720×512](../samples/summer_games.mp4), the main workflow | right: four people keep face, build and clothes in every shot. At one shot change, a single picture shows both |
| [30 seconds at 1280×720](workflows/30-seconds.md) | One clip, one seed. All four shots follow the prompt. The cuts come out as short dissolves, and the monster runs with only its front paws on the wall |
| Crowd at 1280×720 | a small face breaks for a few frames after somebody walks past. Use 896×512 |
| Fast turns of a body | wrong in half of 12 clips at 1280×720 |
| Letters on boards and shirts | can be misspelled or garbled |
| "Nobody touches the chess pieces" | a hand lies on a piece |
| First picture | works. In a crowd, a similar person can appear twice; in haze, the contrast gets harder |
| [Last picture](workflows/first-picture.md#the-last-picture) | two of five clips are right |
| Your own sound | kept, and the model makes a video with it: a ball falls through the net with its loud hit |
| Reference picture | Face, hair and jacket are right in all five clips. Four have a hard cut; two of them begin with the picture itself |
| Reference video | in two of three clips the robot follows the dancer's turns for 3.4 seconds. None follows her sudden change of direction |
| Alissonerdx's LoRA, 6 steps, strength 1, `skip_layers` 0,1 | six of seven clips looked right: moose, chess, two of the station, two of a street market at 1280×720. A fast dance failed: turns skip. Judged from still frames, not the sound |
| The same with `skip_layers` 0,1,38,39 | moose and chess are right. Of two clips of a fox, one is right, one has five legs in some frames. Of five clips of the station, two are right, one is too dark, one misses an action, one has a second man in the same suit. At a crossing, a boy walks towards the camera instead of running across. A fast dance fails. Of two clips of the street market, one is right; in the other, a man in the background is see-through |
| The same with the LoRA's layers 0 and 1 | all four clips of the street market fail |
| `uni_pc`, 8 steps without a LoRA | one clip of the station: as clean as with 16 steps, without the crumbs that 8 steps of *euler* leave. In the background, people who walk fast dissolve |
| Alissonerdx's LoRA, 4 steps | fails in the station and in both clips of the street market |
| 640×368, with our file and with Alissonerdx's | small faces break in a few frames. For people far from the camera, use 896×512. |

The same seed on the same card gives the same clip to the last bit, also after a stop. With [Mamad-Attn](workflows/attention.md), it's very close, but not the same to the last bit. Clips with [different settings in one run](workflows/different-clips.md) were identical to the clips made alone.

What we tried and did not use is in [How it works](reference/how-it-works.md#tried-and-not-used).
