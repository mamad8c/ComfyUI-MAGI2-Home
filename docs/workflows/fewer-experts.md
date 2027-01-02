# Less to read with fewer experts

Experimental. MAGI-2 has 147,456 experts, and every step reads them from the SSD. With `experts` in *Load Model*, a clip uses only a part of them. That saves time on every PC that waits for its SSD. For single shots. In stories with several shots, cuts can blur. Clips that go on from another one (*Continue Clip*, *Scenes*) can get light dots with 50%: take 75% or more there.

1. In *Load Model*, open *More settings* and set `experts` to auto.
2. Press Run.

The clip comes out differently than with all experts, and details may suffer. If faces or hands do, go back to *all*.

## Settings

| `experts` | What it does |
|---|---|
| all | every expert, as before |
| half | every step uses half: those that the step before asked for most, in any 2 seconds of the picture, in the sound or in the text. What is still needed stays in RAM, so only new ones are read. The first step uses those that other clips needed most, or all if there are references or given pictures |
| auto | the same as half, but the first two steps use all |
| 75%, 50% | from the first step on, only those that 25 other clips needed most |

## Measured

One clip, the same seed: 5 seconds at 896×512, 8 steps with the LoRA, QTIP Mix, RTX 5090, 31 GB of RAM.

| `experts` | From Run to the video | Read in a step |
|---|---:|---:|
| all | 154 s | 85 GB |
| 75% | 129 s | 64 GB |
| auto | 118 s | 41 GB |
| 50% | 108 s | 40 GB |

For a single shot, take *auto*: in this clip, nothing was lost to the eye or ear. With 50%, skin gets smoother, and eyes and hair lose detail.

Another clip with INT8 ConvRot and MAGI-2-Ludicrous in 6 steps: 5 seconds at 896×512, RTX 5090, 94 GB of RAM.

| `experts` | From Run to the video | Read in a step |
|---|---:|---:|
| all | 189 s | 407 GB |
| auto | 133 s | 443 and 409, then 179 GB |
| half | 90 s | 181 GB |

Of eight clips with *half*, seven were about as good as with all experts, with a little less contrast. In the other one, the face of a running woman broke.

A film of 30 seconds with several shots at 720×512, with *Small Steps*, took 258 instead of 298 seconds with auto. But one hard cut became a dissolve, a fast movement blurred, and a second ribbon crossed the picture. With half, five cuts became dissolves. For such films, stay with *all*.

If the card sets the pace on your PC, or all weights fit in RAM, fewer experts save little. The report says how long the card waited for the SSD.

With more RAM, *auto* reads less, because what is still needed stays there. Calculated, not measured: with 57 GB of RAM for experts, a step reads 10 to 13 GB from the third step on.

## A smaller download

*Download weights* in the right-click menu of *Load Model* also offers QTIP Mix with 75% or 50% of the experts: 88 or 62 GB instead of 113. 75% is the smallest size that we recommend. `experts` is then 75% or 50%. The rest can be added there later, and nothing is loaded twice. *auto* and *all* need all of it.

**Downloaded before 2.9.7?** The choice of experts is new since then: with 75%, clips that go on from another one no longer get light dots. Your files hold the earlier choice and go on working. *Download weights* adds the other experts, and your files can use the new choice: 25 GB if you have 88, 51 GB if you have 62.

## It is made for

QTIP Mix, our 1-2-4-bit weights, 4 bits and ConvRot, and with references, several prompts, *Small Steps* and *Scenes*. In *Run Together*, auto becomes 75%, because the clips share what is read. EntroPack packs many experts together, so there all are used.
