// A LoRA can say in its own header how strong it wants to be, such as our sound LoRA: strength_model 0, sound_strength 1. 'Load LoRA' fills that in when somebody chooses the file.
// A value that somebody typed stays, and so does everything in a workflow that was loaded. Back to the LoRA before, its values come back too.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { change } from "./graph.js";

const known = new Map(), NONE = { use: {}, ours: {} };               // LoRA -> what it asks for, and what our own workflows set for it
async function use(name) {
  if (!known.has(name)) {
    try {
      const r = await api.fetchApi(`/magi2_home/lora?name=${encodeURIComponent(name)}`);
      known.set(name, { ...NONE, ...r.status === 200 ? await r.json() : {} });
    } catch {
      return NONE;
    }
  }
  return known.get(name);
}

app.registerExtension({
  name: "MAGI2Home.LoraUse",
  nodeCreated(node) {
    const file = ["MAGI2HomeLoadLoRA", "MAGI2HomeLoadLoRAModel"].includes(node.comfyClass) && node.widgets?.find(w => w.name === "lora_name");
    if (!file) return;
    const usual = Object.fromEntries(node.widgets.map(w => [w.name, w.value]));              // the node was just made: these are the defaults
    const kept = new Map();                                          // LoRA -> its values that another one replaced
    let last = null, loaded = false;                                 // last: the LoRA before this choice
    const look = async () => {
      const name = file.value, [asks, was] = [await use(name), last == null ? NONE : await use(last)];
      if (file.value !== name) return;                               // another one was chosen meanwhile
      const now = { ...asks.use, ...kept.get(name) }, before = was.use, pairs = [], old = {};
      for (const key of new Set([...Object.keys(before), ...Object.keys(now)])) {
        const w = node.widgets.find(x => x.name === key), mine = value => typeof usual[key] === "string" ? String(value) : value;
        const filled = [before, ...key in now ? [was.ours] : []].some(values => key in values && w?.value === mine(values[key]));
        if (!w || w.value !== usual[key] && !filled) continue;       // somebody typed it
        const value = key in now ? mine(now[key]) : usual[key], choices = w.options?.values;
        if (w.value === value || Array.isArray(choices) && !choices.includes(value)) continue;
        pairs.push([w, value]);
        old[key] = w.value;
      }
      if (last != null) kept.set(last, old);
      last = name;
      if (!pairs.length) return;
      change(node, ...pairs);
      node.magi2Fold?.();                                            // what is no longer usual comes out of 'More settings'
    };
    const { callback } = file, { onConfigure } = node;
    file.callback = function () { const result = callback?.apply(this, arguments); look(); return result; };
    node.onConfigure = function () { const result = onConfigure?.apply(this, arguments); loaded = true; last = file.value; return result; };
    setTimeout(() => loaded || look());                              // the first LoRA of the list is chosen from the start
  },
});
