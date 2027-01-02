// What 'Load LoRA' fills in when somebody chooses a LoRA that names its own strengths. node tests/test_lora_use.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

let extension, asked = 0;
const SOUND = "magi2_sound_lora.safetensors", USE = { [SOUND]: { strength_model: 0, sound_strength: 1 }, "half.safetensors": { strength_model: .5 }, "beside.safetensors": { strength_model: 0, sound_strength: 1, sound_when: "beside the picture" }, "six.safetensors": { strength_model: 1, first_step: 1 } }, OURS = { "eight.safetensors": { strength_model: .8, first_step: 5 } };
globalThis.app = { registerExtension: e => { extension = e; } };
globalThis.api = { fetchApi: async url => { asked++; return { status: 200, json: async () => { const name = decodeURIComponent(url.split("name=")[1]); return { use: USE[name] ?? {}, ours: OURS[name] ?? {} }; } }; } };
globalThis.change = (node, ...pairs) => { for (const [w, value] of pairs) w.value = value; };
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/lora_use.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));

const soon = () => new Promise(done => setTimeout(done, 5));
async function make(saved, first = "dmd2.safetensors") {
  const node = { comfyClass: "MAGI2HomeLoadLoRA", folded: 0, magi2Fold() { this.folded++; },
    widgets: [["lora_name", first], ["strength_model", 1], ["skip_layers", ""], ["sound_strength", "same"], ...saved && "first_step" in saved ? [["first_step", 1]] : []].map(([name, value]) => ({ name, value })) };
  extension.nodeCreated(node);
  if (saved) { for (const w of node.widgets) w.value = saved[w.name] ?? w.value; node.onConfigure(saved); }
  await soon();
  return node;
}
const values = node => node.widgets.map(w => w.value).slice(1);
async function choose(node, name) { const w = node.widgets[0]; w.value = name; w.callback(name); await soon(); return values(node); }

const node = await make();
assert.deepEqual(values(node), [1, "", "same"]);
assert.deepEqual(await choose(node, SOUND), [0, "", "1"]);
assert.equal(node.folded, 1);                                        // sound_strength comes out of 'More settings'
assert.deepEqual(await choose(node, "half.safetensors"), [.5, "", "same"]);
assert.deepEqual(await choose(node, "dmd2.safetensors"), [1, "", "same"]);
const before = asked;
assert.deepEqual(await choose(node, SOUND), [0, "", "1"]);
assert.equal(asked, before);                                         // asked once for each file

const typed = await make();
typed.widgets[1].value = .7;
assert.deepEqual(await choose(typed, SOUND), [.7, "", "1"]);         // what somebody typed stays
typed.widgets[3].value = "0.6";
assert.deepEqual(await choose(typed, "dmd2.safetensors"), [.7, "", "0.6"]);

assert.deepEqual(values(await make({ lora_name: SOUND })), [1, "", "same"]);                                              // a saved workflow stays as it is
assert.deepEqual(await choose(await make({ lora_name: SOUND, strength_model: 0, sound_strength: "1" }), "dmd2.safetensors"), [1, "", "same"]);
assert.deepEqual(values(await make(null, SOUND)), [0, "", "1"]);     // the first one of the list
const WITH = "with the picture", when = values => ({ name: "sound_when", value: WITH, options: { values: [WITH, ...values] } });
for (const [choices, chosen] of [[["beside the picture"], "beside the picture"], [["after the picture"], WITH]]) {      // a choice that this node has, and one that it lacks
  const beside = { comfyClass: "MAGI2HomeLoadLoRA", widgets: [...(await make()).widgets, when(choices)] };
  extension.nodeCreated(beside);
  await soon();
  assert.deepEqual(await choose(beside, "beside.safetensors"), [0, "", "1", chosen]);
  assert.deepEqual(await choose(beside, "dmd2.safetensors"), [1, "", "same", WITH]);
}

const eight = { lora_name: "eight.safetensors", strength_model: .8, skip_layers: "0,1", first_step: 5 }, turns = await make(eight);                 // our workflow for 8 steps: its values make room, and come back
assert.deepEqual(values(turns), [.8, "0,1", "same", 5]);
assert.deepEqual(await choose(turns, "six.safetensors"), [1, "0,1", "same", 1]);
assert.deepEqual(await choose(turns, "eight.safetensors"), [.8, "0,1", "same", 5]);
assert.deepEqual(await choose(turns, "eight.safetensors"), [.8, "0,1", "same", 5]);                                       // chosen once more
assert.deepEqual(await choose(turns, "dmd2.safetensors"), [.8, "0,1", "same", 5]);                                        // one that asks for nothing
assert.deepEqual(await choose(await make({ ...eight, strength_model: .6 }), "six.safetensors"), [.6, "0,1", "same", 1]);
api.fetchApi = async () => { throw new Error("no answer"); };
assert.deepEqual(await choose(await make(), "new.safetensors"), [1, "", "same"]);
console.log("ok");
