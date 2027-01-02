"""Large pictures. With every token more in a picture, a little more of each token's attention goes to places that don't matter. Then MAGI-2 follows a given picture less closely, and draws hair, wool and shadows too hard:
at 2048x2048, fine detail that nobody asked to change came out half as strong again. A little sharper, the attention finds its place as well as it does among the tokens that it knows."""
import copy
import math
import os

KNOWN = 12288                                                        # tokens up to which nothing changes: a picture of 1024x1024 in five frames, and the same picture as its reference
STEEP = 8.5                                                          # how far the right place stands out from any other, before softmax. Measured with pictures of 2048x2048 and 2880x2880
FRAMES = 4                                                           # latent frames of the longest clip that gets it: pictures, and the tiny clips that edit one


def factor(clip):
    """What every score of this clip's attention is multiplied by. Only for what follows a given picture: one from text alone gets small coloured specks with it, seen at 4096x4096."""
    if clip.T <= KNOWN or clip.grid[0] > FRAMES or (clip.refs[0] is None and not clip.frames) or os.environ.get("MAGI2_SHARPER") == "0":
        return 1.
    return 1 + math.log(clip.T / KNOWN) / STEEP


def sharper(layer, clip):
    """The layer as the attention of this clip sees it. Every kind of attention takes the queries' scale and the sinks from it, so they all follow: the exact one, Mamad-Attn, Sol-Attn, and that of a negative prompt."""
    f = factor(clip)
    if f == 1.:
        return layer
    layer = copy.copy(layer)
    layer.q_norm, layer.sinks = ((x.float() * f).to(x.dtype) for x in (layer.q_norm, layer.sinks))
    return layer
