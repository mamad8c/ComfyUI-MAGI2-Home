Turns what the sampler made into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

- **`samples`** (wire): `latent` from any sampler, also from MAGI-2-ComfyUI
- **`vae`** (wire): the Wan 2.2 VAE
- **`video`** (advanced, default all): the number of one video to decode, if the sampler made several
- **`drop_last_frames`** (advanced, default on): every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them
- **`treble_db`** (default 0): more treble, 0 to 6 dB. Try 3 for a dull voice
- **`even_loudness`** (default off): lifts quiet words and lowers loud passages, in each clip
- **`decoding`** (advanced, default auto): *auto* decodes faster on RTX 50, with nearly the same picture. *fast*: also on RTX 30 and 40. *same as before*: ComfyUI's own way
- **`clean_cuts`** (default on, advanced; off in older workflows): where one shot changes to the next, some pictures can show both over each other, or a crossfade of up to a second comes that nobody asked for. The clean pictures beside them take their place, so the movement runs a little slower there, and the node says how many cuts it cleaned. A crossfade that your prompt asks for stays. Off keeps them all
- **`tile_size`** (advanced, default 0): the most pixels on each side that are decoded at once. Smaller needs less of the card and takes longer. 0: the whole picture if the card has room, otherwise tiles

Peaks that would crackle are lowered softly. `treble_db` and `even_loudness` also change your own sound from `guide_audio`. In a continued clip, they change only the new part.

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.
