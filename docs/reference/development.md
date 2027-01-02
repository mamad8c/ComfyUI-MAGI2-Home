# Development

## Files

Each file says in its first line what it does. The places:

| Place | Content |
|---|---|
| `nodes.py`, `engine/official.py`, `*_node.py` | the nodes. A new one is a file `NAME_node.py`, loaded by itself; what it calculates is in `engine/NAME.py` |
| `engine/` | everything that computes, plans and reads |
| `kernels/` | the card's programs, their sources and `build.sh` |
| `web/` | what the page shows. `web/docs/CLASS.md` is the help page of a node |
| `workflows/`, `subgraphs/` | the example workflows, and the ready blocks made from them |
| `locales/`, `web/words/` | the translations. A new text in `web/` goes through `say("Close")`, with a value ``say`Step ${n}` ``; `python3 locales/words.py` lists what has no translation or no `say()` |
| `installer.py`, `download.py`, `make_clip.py` | installing, downloading and making clips without the page |
| `docs/`, `samples/` | the documentation and the gallery |

Where to begin reading:

| For | Files |
|---|---|
| one run, from the checks to the last step | `engine/session.py` |
| what fits the PC, bits per step | `engine/settings.py`, `engine/plan.py`, `engine/precision.py` |
| choosing and reading the experts | `engine/loader.py`, `engine/pieces.py` |
| other weights | `engine/one_size.py`, `engine/qtip.py`, `engine/entropack.py`, `engine/order.py` |
| the layers, those that wait in RAM, LoRAs | `engine/model.py`, `engine/trunk.py`, `engine/lora.py` |
| the card's programs | `engine/kernels.py`, `engine/experts.py` |
| a clip in pieces, the first steps at a smaller size | `engine/parts.py`, `engine/small.py`, `engine/upscale.py` |
| cheaper attention | `engine/sparse.py`, `engine/mamad.py` |
| first and last picture, own sound, references | `engine/inputs.py`, `engine/references.py` |
| *Continue Clip*, *Scenes* | `engine/continued.py`, `engine/scenes.py` |
| pictures and sound from the result | `engine/frames.py`, `engine/fast_vae.py`, `engine/ear_vae.py` |
| the time estimate | `engine/estimate.py`, `engine/measure.py`, `nodes_estimate.py` |
| the report and the messages | `engine/report.py`, `engine/trouble.py`, `web/what_now.js` |
| other MAGI-2 packs | `engine/alisson.py` |

`MAGI2_HOME_CHANGELOG` makes `engine/updates.py` read another changelog, a file or an address, to see the line about a new version.

## Tests

Each file in `tests/` says in its first lines what it checks and how to start it. Run it in the folder of the pack, with ComfyUI's Python: `python tests/test_plan.py`. What stands behind the name:

| In its first lines | Give it |
|---|---|
| nothing, or "no card" | nothing |
| `COMFYUI` | ComfyUI's folder |
| `FOLDER` | an empty folder. `test_loader.py` writes a small made-up weights file into it; `test_session.py`, `test_resume.py`, `test_small.py`, `test_together.py` and `test_race.py` then read it |
| `ear_vae.pyt` | the sound decoder from `models/magi2` |

- `node tests/test_….mjs` needs Node.js instead of Python, no page and no server.
- `test_shown.py`, `test_join.py` and `test_save.py` need FFmpeg.
- On the card: `python tests/card_check.py` (about two minutes) and `python tests/windows_check.py` (also runs on Linux).
- After a change in `docs/`: `python tests/test_docs.py`.

### A new input or choice

Run `python tests/test_workflows.py COMFYUI 2.7.0` with the number of the version that will bring it. This adds it to `tests/inputs.json` and writes the needed version into the notes of the example workflows. In a note whose number changed, say what is new.

## Building the kernels

Only after a change in `kernels/`. It needs Linux, gcc, mingw-w64, PyTorch with Triton and the CUDA toolkit 12.8 or newer:

```bash
sh kernels/build.sh /path/to/nvcc
```

## Repeating our times

1. Restart ComfyUI.
2. Open `magi2_home_t2v` and enter the prompt of a [sample](../../samples/README.md). Leave every other setting as it is: seed 42, 16 steps, 896×512, 5 seconds, `quality` at `balanced`.
3. Press Run. Our times run from this moment to the finished MP4.
4. Compare the step times and the SSD speed in the [report](report.md) with [Results](../results.md#clips).

For "24 GB" on a card with 32 GB, another program held the rest. A container limited the RAM.
