# Gallery

Every clip with its prompt, its settings and its workflow. Click a picture for the video with sound.

Times are from Run to the finished MP4, with a fast SSD. Drop the workflow into ComfyUI. [More times](../docs/results.md#clips)

Generated with MAGI-2 (AI). Not made or endorsed by Sand.ai.

## Neighbours' Summer Games, 30 seconds

[![Four neighbours blow soap bubbles, race on office chairs and catch a rubber duck as big as an armchair](summer_games.webp)](summer_games.mp4)

720×512, 30 s in one go, 6 steps with [MAGI-2-Ludicrous](../docs/workflows/lora-6-steps.md) and our [LoRA for the sound](../docs/workflows/lora-8-steps.md#a-lora-for-the-sound), seed 42, 8-bit weights (INT8 ConvRot). RTX 5090, SSD at 14 GB/s: **4 min 33 s**

**Workflow:** [the main workflow](../docs/workflows/main.md). It opens with this prompt

## Station, from 16:9 to 9:16

[![A railway hall in 16:9. Beside it the same clip in 9:16, now with a glass roof, a tiled floor and the people's legs](station_tall.webp)](station_tall.mp4)

[A finished clip](station.mp4) becomes tall: MAGI-2 paints the roof, the floor and the missing legs. 512×896, 5 s, 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), 75% of the experts, seed 42. RTX 5090, 31 GB of RAM: **2 min 12 s**

**Workflow:** [another shape](../docs/workflows/change-shape.md). It opens with this prompt

> A woman in a green coat and a man in a grey suit stand in a large, busy station hall and smile at each other. Travellers with suitcases walk past behind them. High above them the arched glass roof of the hall, bright with daylight. Below them their legs and shoes on the shiny stone floor, with soft reflections. The camera stays still. Audio: rolling suitcases, footsteps, an echoing announcement. No music, no captions.

## The camera comes closer

[![A woman in a yellow raincoat walks her dog on a harbour wall and looks around while the camera comes closer](camera_move.webp)](camera_move.mp4)

One picture and the move *push in*. 640×368, 5 s, 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), seed 42. RTX 5090, 31 GB of RAM: **2 min 8 s**

**Workflow:** [you decide how the camera moves](../docs/workflows/camera-move.md). It opens with this prompt

> The scene of the first picture begins to move: people breathe, look around and go on with what they do, cloth and hair move in the wind. Realistic film, natural skin and cloth. Audio: the sounds of the place, no music.

## Moose at 1280×720

[![A woman whispers to the camera while a moose walks past behind her](moose_720p.webp)](moose_720p.mp4)

1280×720, 5 s, 16 steps, seed 42. RTX 4090, 61 GB of RAM: **7 min 43 s**

**Workflow:** [moose_720p.json](moose_720p.json)

> A continuous realistic chest-up shot in a snowy pine forest on a bright winter morning. A woman of about thirty with freckles, a green wool hat and a dark blue parka crouches in front of the camera. Right behind her a huge brown moose walks slowly from left to right between the trees, its breath steaming. She does not turn around. She looks into the lens and whispers clearly in English, “They are very hard to spot.” Her face and mouth stay fully visible. The camera stays still. Close, clear whisper, hooves crunching in the snow, one deep snort. No music, no captions.

## Station at 1280×720

[![Travellers cross a railway hall while a woman runs to hug a man](station_720p.webp)](station_720p.mp4)

1280×720, 5 s, 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), seed 42. RTX 5090, 60 GB of RAM: **2 min 1 s**

**Workflow:** [station_720p.json](station_720p.json)

> A busy railway station hall, still camera at eye level, morning light through high windows. Travellers with suitcases walk towards the camera and away from it. A woman in a green coat waves, walks through the crowd up to a man in a grey suit, and they hug while the others keep walking around them. She says: "You made it!" Realistic. Audio: her voice, rolling suitcases, footsteps, an echoing announcement.

## Knight

[![A knight in armour lifts his visor and speaks](knight.webp)](knight.mp4)

896×512, 5 s at 25 fps, 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md) and [Mamad-Attn](../docs/workflows/attention.md#mamad-attn), seed 42. RTX 5090, 60 GB of RAM: **2 min**

**Workflow:** [knight.json](knight.json)

> A continuous realistic waist-up shot of a tall knight in dented steel armour, standing in front of a stone castle gate at dusk with burning torches behind him. The visor of his helmet is closed. He raises his right hand in a steel gauntlet, grips the edge of the visor and pushes it up, so that his bearded face appears. He lowers his hand, looks into the lens and says clearly in English, “Finally. I was starving.” The camera slowly moves closer. The visor creaks once as he pushes it up, then his deep voice, crackling torches. No music, no captions.

## Dancer

[![A woman in a red jacket spins in a busy street](dancer.webp)](dancer.mp4)

896×512, 5 s, 16 steps, seed 43. RTX 5090, 60 GB of RAM: **2 min 10 s**

**Workflow:** [dancer.json](dancer.json)

> A young woman in a red jacket dances and spins energetically on a busy sunlit cobblestone street while laughing and saying, 'Watch this move!' Her hair flies in the wind, hands expressive, passersby clap in rhythm as footsteps tap briskly on stone.

## Harbour

[![A woman walks her dog along a harbour wall, crouches beside it, then runs laughing towards the camera](harbour.webp)](harbour.mp4)

640×368, 9 s, [three scenes in one pass](../docs/workflows/scenes.md), 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), seed 42, weights `magi2_qtip_15_mix`. RTX 5090, 31 GB of RAM: **2 min 28 s**

**Workflow:** [harbour.json](harbour.json)

```prompt
seconds: 3
A woman with short grey hair in a yellow raincoat walks along a harbour wall at dusk, a small brown dog on a lead beside her. The camera follows them from the front. Audio: waves, footsteps, gulls. No music, no captions.
---
seconds: 3
The woman stops and crouches beside the dog. The dog puts a paw on her knee. She says clearly in English, “Good boy. Home soon.” The camera stays in front of them. Audio: her voice, waves. No music, no captions.
---
seconds: 3
The woman stands up, and she and the dog run towards the camera, laughing and barking. Audio: laughter, barking, quick footsteps, waves. No music, no captions.
```

## Backrooms, 30 seconds

[Watch it on the website](https://mamad8c.github.io/ComfyUI-MAGI2-Mamad/clips.html#backrooms-30-seconds)

1280×720, 30 s in one go, 8 steps with [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), Mamad-Attn, seed 42. RTX 5090, 94 GB of RAM: **10 min 39 s**

**Workflow:** [backrooms.json](backrooms.json), with [the prompt](../docs/prompts.md#four-shots-in-30-seconds)

## Chess

[![Two old men talk over a chess board in a park](chess.webp)](chess.mp4)

896×512, 5 s, 16 steps, seed 42. RTX 5090

**Workflow:** [chess.json](chess.json)

> A continuous realistic medium two-shot in a sunny city park. Two old men sit opposite each other at a stone chess table under a plane tree, a game half played between them. On the left a thin man with a white beard and a brown cap. On the right a round man with thick glasses and a yellow cardigan, his arms folded. The man on the left looks up from the board and says in English, “My queen was here a minute ago.” The man on the right shrugs and answers, “She needed some air.” Nobody touches the pieces. The camera stays still. Two distinct natural voices, sparrows, leaves in the wind, distant children. No music, no captions.

## Fox in the snow

[![A fox crosses fresh snow](fox.webp)](fox.mp4)

896×512, 5 s, 16 steps, seed 42. RTX PRO 4500

**Workflow:** [fox.json](fox.json)

> A red fox crosses fresh snow in morning light. The camera tracks its paws. Snow crunches with each step.

## The same at 896×512

[![The moose clip at 896×512](moose.webp)](moose.mp4)

The moose, smaller: 896×512, 5 s, 16 steps, seed 42. RTX 5090

**Workflow:** [moose.json](moose.json)

## Before and after Improve Clip

[![The face of a woman in a green wool hat, before and after: more freckles, clearer knit](moose_improved.webp)](moose_improved.mp4)

A small moose clip gets more detail: from 640×368 to 896×512, 5 s, with [*Improve Clip*](../docs/workflows/improve.md), `strength` 0.35, `steps` 8, [Alissonerdx's LoRA](../docs/workflows/lora-8-steps.md), seed 42, the prompt of the moose. RTX 5090, 125 GB of RAM: **1 min 33 s**

**Workflow:** [moose_improved.json](moose_improved.json)

In the workflow, choose your own clip and describe it.

## Station

[![The station clip at 896×512](station.webp)](station.mp4)

896×512, 5 s, 16 steps, seed 42. RTX 5090

**Workflow:** [station.json](station.json)

> A busy railway station hall, still camera at eye level, morning light through high windows. Travellers with suitcases walk towards the camera and away from it. A woman in a green coat waves, walks through the crowd up to a man in a grey suit, and they hug while the others keep walking around them. She says: "You made it!" Realistic. Audio: her voice, rolling suitcases, footsteps, an echoing announcement.

## Crossing in the rain

[![A boy in a yellow raincoat runs through a rainy crossing](crossing.webp)](crossing.mp4)

896×512, 5 s, 16 steps, seed 42. RTX 5090

Made with the program the nodes come from, so yours can look a little different.

**Workflow:** [crossing.json](crossing.json)

> Rush hour at a wide pedestrian crossing in the rain, filmed from eye level with a still camera. Dozens of people with umbrellas in many colours cross in both directions, pass in front of each other and hide each other for a moment. A boy in a yellow raincoat runs from left to right through the crowd. Realistic, natural light, sharp reflections on the wet street. Audio: rain on umbrellas, many footsteps, a ticking crossing signal, distant traffic.

## The contract

[![A young man and an older woman talk over a contract](office.webp)](office.mp4)

896×512, 5 s, 16 steps, seed 42. RTX 5090

Made with the program the nodes come from, so yours can look a little different.

**Workflow:** [office.json](office.json)

> Realistic drama, two-shot at eye level, daylight from a large window, shallow depth of field. In a small meeting room a young man in a grey sweater pushes a printed contract across the table. An older woman with silver glasses reads it, looks up and says: "You changed the second page." He swallows and answers: "I was hoping you would not notice." Neither of them moves. Audio: quiet air conditioning, paper sliding on wood, their two distinct voices, a distant phone.
