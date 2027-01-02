# How it works

What happens between Run and the clip.

## The model

MAGI-2 has 40 layers. In 36 of them, 16 heads hold 256 experts each: 147,456 experts, 96% of all weights. A token uses 8 of the 256 experts of a head. Everything outside the experts is the trunk.

Video, sound and text are tokens of one sequence. 5 seconds at 896×512 are about 30,800 tokens, at 1280×720 about 61,600.

## The file

`magi2_1-2-4bit.safetensors` holds the trunk in 8 bits and every expert in three pieces:

| Piece | All experts | Use |
|---|---|---|
| 1 bit | 58 GB | alone |
| 2 bits | 116 GB | alone |
| 2 more bits | 116 GB | with the second piece, for 4 bits |

## One step

1. **Plan.** The first step reads every expert at 1 bit. In each later step, every expert gets 1, 2 or 4 bits, by what it added to this clip one step earlier. The average is set by `quality`: 1.58 by default.
2. **Read.** 64 threads read the pieces from the SSD, head by head, ahead of the card and past the system's file cache. The experts of evenly spread heads stay in RAM and on the card. About 90% of what is kept is used again in the next step.
3. **Compute.** The card unpacks each head to 8 bits and computes it. Attention runs in 8-bit math and is full, unless you choose [a cheaper one](../workflows/attention.md).
4. **Trunk layers that do not fit on the card** wait in RAM. Each is copied to the card one layer ahead. Those that do not fit in RAM are read from the SSD in every step, two layers ahead.
5. **A clip that does not fit on the card** goes through every layer in pieces, with the same kernels in the same order. With full attention, the result is the same to the last bit. If needed, its data waits in RAM: 49 KB per token.

The noise falls as in Sand.ai's code: 16 steps, *euler*, shift 7 for the picture and 3 for the sound.

Before the steps, Qwen3.5-27B encodes the prompt, one layer at a time, with about 1 GB of card memory. After them, the full Wan 2.2 decoder makes the pictures and EAR_VAE the sound.

## The kernels

The programs for the card are written in CUDA and Triton and compiled in advance for RTX 30, 40 and 50 and for the A100, H100 and H200. Nothing is compiled on your PC. The self-test compares each with the same formula in plain PyTorch. Those of Mamad-Attn are [checked in every clip](../workflows/attention.md#mamad-attn).

## Why the same seed can give another clip

On one kind of card, the same version repeats a clip to the last bit. Only with Mamad-Attn do two runs differ, very slightly: the scene and the movements are the same. Other cards round the matrix products of the text encoder differently: the scene stays, but details such as the passers-by change. So does `bits` at `rise`, which depends on the SSD.

## Why it is built this way

"Error" is the distance from the same calculation in 16 bits, on inputs from real clips. Most rows rest on one or two scenes.

| Choice | Measured |
|---|---|
| Bits by use, not 2 bits for every expert | At 1.58 bits on average, the picture error is the same (14.7 against 14.5%) and the sound error smaller (8.6 against 15.5%). A step needs a fifth less data |
| Trellis code, fitted to real inputs | One layer at 2 bits: 11.8% picture error. Simple rounding: 40.8%, on other prompts |
| Trunk in 8 bits | With experts at 2.25 bits, closer to the original than a common 4-bit file: picture 16 against 20%, sound 9 against 15% |
| Attention in 8-bit math | 56 ms per layer, about 1% error |
| 64 reads at a time | 3.7 GB/s on an SSD that gave 2.1 to 2.7 with 16 |
| The full Wan 2.2 decoder | 1 damaged face in 260 frames at 1280×720. The small decoder that comes with MAGI-2: 8 |

## Tried and not used

| Idea | Why not |
|---|---|
| 1.25 bits on average | People in the background change (one clip) |
| 1 bit in the first steps, 3.45 in the last | The dancer's body breaks, at an average that is clean when spread evenly |
| 4-bit math in attention | 14% error, or no faster than 8 bits |
| 4-bit math in the trunk | 10% error per matrix |
| 4-bit math in the experts | No gain at 5 seconds |
| Removing 64 of each 256 experts | Another person, another movement (one clip) |
| 4 experts per token instead of 8 | The sound comes 0.4 s late (one clip, 10 steps) |
| 15 steps at 640×368, then 1 at 1280×720 | A blind judge told the clips apart in all six pairs: fast hair turns into a smooth disc |
| Enlarging a finished clip with another model | Fast movement breaks up (one of two clips) |
