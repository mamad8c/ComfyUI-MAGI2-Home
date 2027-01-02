"""One LoRA file that holds several sets of weights, each for its part of a clip: 'Load LoRA' loads it like any other, and every step gets its set.

In the file's __metadata__, lora_sets is a JSON list with one entry per set:
    [{"prefix": "set1.", "from": 1.0, "to": 0.79}, {"prefix": "set2.", "from": 0.79, "to": 0.0}]
prefix: what the names of its tensors begin with. "" is allowed for one set: programs that don't know lora_sets then find that one.
from, to: noise levels of the video, 1 is pure noise, 0 the finished clip. A set works in every step that begins at a level L with from >= L > to, whatever the number of steps and the sampler.
Also possible: "strength" (times the node's), "alpha" (for tensors without their own), "name" (for the report), "most_steps" (if more steps than that begin between its
levels, the set isn't used: weights made for the long steps of a clip of 8 can do harm in the short ones of 16), and "on_own_sound" for a LoRA of the sound: with 'beside the
picture', the set gets this strength instead and works on MAGI-2's own sound, see second_sound.py. There it may have any number of steps.

    python engine/lora_sets.py OUT.safetensors ONE.safetensors 1-0.79 TWO.safetensors 0.79-0
joins finished files. It needs neither PyTorch nor a card and copies the tensors as they are."""
import json
import os
import sys

KEY = "lora_sets"


def header(path):
    """(metadata, {name: entry}, where the tensors begin)"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 1 < n < 100 << 20:
            raise ValueError("it has no safetensors header")
        head = json.loads(f.read(n))
    return head.pop("__metadata__", None) or {}, head, 8 + n


def of(meta, name="The file"):
    """The sets that a file names, [] for a usual LoRA: [{"prefix", "noise": (from, to), "strength", "alpha", "name", "most": steps or None, "on_own": strength or None}]"""
    if not meta.get(KEY):
        return []
    try:
        found = [dict(prefix=str(x["prefix"]), noise=(float(x["from"]), float(x["to"])), strength=float(x.get("strength", 1)), alpha=None if x.get("alpha") is None else float(x["alpha"]),
                      name=str(x.get("name") or f"set {i}"), most=None if x.get("most_steps") is None else int(x["most_steps"]),
                      on_own=None if x.get("on_own_sound") is None else float(x["on_own_sound"])) for i, x in enumerate(json.loads(meta[KEY]), 1)]
        if not all(0 <= x["noise"][1] < x["noise"][0] <= 1 for x in found):
            raise ValueError("from and to must be noise levels, 1 >= from > to >= 0")
        if not found or len({x["prefix"] for x in found}) < len(found):
            raise ValueError("every set needs a prefix of its own")
        if any(x["on_own"] is not None and not x["strength"] for x in found):
            raise ValueError("on_own_sound needs a strength that is not 0")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{name}: its list of LoRA sets is damaged ({type(e).__name__}: {e}). Download it again, or choose another LoRA.") from None
    return found


def owner(key, prefixes):
    """The prefix of the set that a tensor belongs to, or None."""
    return max((p for p in prefixes if key.startswith(p)), key=len, default=None)


def join(out, parts):
    """parts: [(path, from, to)]. Writes one file with all of them."""
    if os.path.exists(out) and any(os.path.samefile(out, path) for path, _, _ in parts):
        raise ValueError("the new file needs another name than the files it is made of")
    head, sets, copies, at, about = {}, [], [], 0, {}
    for i, (path, high, low) in enumerate(parts, 1):
        meta, tensors, start = header(path)
        if KEY in meta:
            raise ValueError(f"{path} already holds several sets")
        about = about or meta
        sets.append({"prefix": f"set{i}.", "from": high, "to": low, "name": f"set {i}", **({"alpha": float(meta["lora_alpha"])} if "lora_alpha" in meta else {})})
        for key, entry in sorted(tensors.items(), key=lambda x: x[1]["data_offsets"]):
            a, b = entry["data_offsets"]
            head[f"set{i}.{key}"] = {**entry, "data_offsets": [at, at + b - a]}
            copies.append((path, start + a, b - a))
            at += b - a
    about = {**{k: v for k, v in about.items() if k != "lora_alpha"}, KEY: json.dumps(sets)}
    of(about, out)
    text = json.dumps({"__metadata__": about, **head}, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    try:
        with open(out + ".part", "wb") as f:
            f.write(len(text).to_bytes(8, "little") + text)
            for path, place, left in copies:
                with open(path, "rb") as source:
                    source.seek(place)
                    while left:
                        data = source.read(min(left, 16 << 20))
                        if not data:
                            raise ValueError(f"{path} is incomplete")
                        f.write(data)
                        left -= len(data)
        os.replace(out + ".part", out)
    finally:
        if os.path.exists(out + ".part"):
            os.remove(out + ".part")
    return sets


def main(words):
    if len(words) < 3 or len(words) % 2 == 0:
        raise SystemExit(__doc__)
    try:
        parts = [(path, *map(float, span.split("-"))) for path, span in zip(words[1::2], words[2::2])]
        if any(len(p) != 3 for p in parts):
            raise ValueError("write every range as FROM-TO, such as 1-0.79")
        for x in join(words[0], parts):
            print(f"{x['name']}: noise levels {x['from']:g} to {x['to']:g}")
    except (ValueError, OSError) as e:
        raise SystemExit(f"Not written: {e}")
    print(f"{words[0]}, {os.path.getsize(words[0]) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
