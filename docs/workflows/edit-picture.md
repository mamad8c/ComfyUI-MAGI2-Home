# Edit a picture

Write what should change in your picture. Everything else stays as it is, light and fine detail too.

![The same florist twice: in a rust-red cardigan on the left, in a navy one on the right](../../samples/edit_picture.jpg)

*Left: the picture. Right: "her rust-red cardigan turns dark navy blue".*

**In *Templates*:** *MAGI-2 Edit a picture by text*, or the file `magi2_home_edit_picture.json`

## Steps

1. Choose your picture.
2. In the prompt, write your change in the place of *a black cat sits at the front right*. Leave the rest.
3. Press Run.

## The prompt

> ref_1: the photograph. The shot begins with exactly this photograph. At once, only one thing changes: **a black cat sits at the front right**. Everything else stays exactly as it is: every object, the writing, the light, the colours, the contrast, the camera and the framing.
>
> The camera stands still and nothing moves, as in a photograph.

`ref_1` is your picture. MAGI-2 makes clips, so here it makes one of five pictures: the clip begins with your picture, the change comes at once, and you get the fifth. That's why the prompt speaks of a shot and a camera, and lists what must stay.

Should the light change, or the writing? Take it out of that list.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seed` | *Sampler* | Another number gives another try. Don't use the one that your picture was made with |
| `batch_size` | *Empty Latent*, *More settings* | Several tries at once. 4 take 121 s instead of 90 |
| `megapixels` | *Size of the result, in megapixels* | Up to 8 (2896×2896) your picture stays as it is. 1 is faster and stays a little closer |

## Time

90 s at 1 megapixel, 200 s at 8, on an RTX 5090 with 94 GB of RAM and with the weights [*EntroPack 3.4*](../weights.md#entropack). *Sampler* shows it for your PC.
