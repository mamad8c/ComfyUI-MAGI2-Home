"""A LoRA can say in its own header how strong it wants to be: "use": "strength_model 0, sound_strength 1, sound_when beside the picture". 'Load LoRA' fills that in when somebody chooses the file, see web/lora_use.js."""
import re

NAMES = "strength_model", "sound_strength", "first_step", "last_step", "start_percent", "end_percent"
KNOWN = {"magi2_ludicrous_preview_lora_bf16.safetensors": {"strength_model": 1, "first_step": 1}}              # LoRAs whose header doesn't say it
OURS = {"magi2_dmd2_v3_4-6step_WIP_g0042.safetensors": {"strength_model": .8, "first_step": 5}}                # what our workflows set for a LoRA: not typed by anybody, so another one can replace it


def use(path):
    """{name of an input: number}, {} if the file says nothing. Only numbers, and only for these inputs, and the choices of sound_when."""
    from .lora import _open
    try:
        says = str(_open(path)[1].get("use") or "")[:500]
    except ValueError:                                               # not a LoRA, or cut off: the Run says so
        return {}
    when = re.search(r"\bsound_when\s*[:=]?\s*((?:with|beside|after) the picture)\b", says)
    return {**{name: float(value) for name, value in re.findall(r"(\w+)\s*[:=]?\s*(-?\d{1,5}(?:\.\d{1,4})?)(?![\w.])", says) if name in NAMES}, **({"sound_when": when[1]} if when else {})}


def routes(server, loras):
    """loras: gives name -> path of the installed ones. No other file is read."""
    from aiohttp import web
    import asyncio

    @server.routes.get("/magi2_home/lora")
    async def lora(request):
        def look():
            name = request.query.get("name", "")
            path, file = loras().get(name), re.split(r"[\\/]", name)[-1]
            return dict(use=use(path) or KNOWN.get(file, {}), ours=OURS.get(file, {})) if path else dict(use={}, ours={})
        return web.json_response(await asyncio.get_running_loop().run_in_executor(None, look))
