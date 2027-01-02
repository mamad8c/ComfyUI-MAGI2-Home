// 'Load Model' lists and fetches the missing files of 'Small Steps' too, with one press. node tests/test_download_together.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { say } from "../web/words.js";

class Element {
  constructor(tag) { this.tag = tag; this.children = []; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener() {}
  remove() {}
  get text() { return (this.textContent ?? "") + this.children.map(c => c.text ?? c).join(" "); }
  all(tag) { return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(c => c.all?.(tag) ?? [])]; }
}
globalThis.document = { createElement: tag => new Element(tag) };
globalThis.requestAnimationFrame = () => 0; globalThis.cancelAnimationFrame = () => {};
const file = (name, size) => ({ name, size, begun: 0, does: "is needed", folder: "/models/x" });
const missing = {
  "": { missing: true, need: 135e9, have: [], weights: "ours", choices: [], folders: ["a"], files: [file("weights.safetensors", 135e9)], lora: { size: 1 } },
  upscaler: { missing: true, need: 234e6, choices: [], files: [file("wan2.2_latent_upscaler_v4_mamad8.safetensors", 234e6)] },
};
let asked = [], sent = [], extension;
globalThis.say = say;
globalThis.api = { addEventListener() {}, fetchApi: async (path, how) => {
  const name = path.split("?for=")[1] ?? "";
  asked.push([how.method ?? "GET", path]); if (name === "upscaler" && how.body) sent = JSON.parse(how.body).values;
  return { status: 200, json: async () => how.method ? { ...missing[name], job: { state: "stopped", files: [] } } : structuredClone(missing[name]) };
} };
globalThis.app = { registerExtension: e => extension = e, graph: { nodes: [] } };
globalThis.here = (await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/graph.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")))).here;
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/download.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));

function node(comfyClass, widgets = []) {
  const it = { comfyClass, widgets, size: [400, 100], computeSize: () => [400, 100], setSize() {}, setDirtyCanvas() {}, addDOMWidget: (name, type, box) => { it.box = box; const w = { name }; widgets.push(w); return w; } };
  app.graph.nodes.push(it);
  extension.nodeCreated(it);
  return it;
}
const ready = () => new Promise(r => setTimeout(r, 400));
const upscaler = () => ({ name: "upscaler", value: "wan2.2_latent_upscaler_v4_mamad8.safetensors" });
const model = node("MAGI2HomeLoadModel"), steps = [node("MAGI2HomeSmallSteps", [upscaler()]), node("MAGI2HomeSmallSteps", [upscaler()])];
await ready();
assert.match(model.box.text, /Choose other files/); assert.match(model.box.text, /latent_upscaler/); assert.match(model.box.text, /Download 135 GB/);
for (const s of steps) assert.match(s.box.text, /Download 234 MB/);

asked = [];
model.box.all("button").find(b => /^Download/.test(b.textContent)).onclick();
await ready();
assert.deepEqual(asked.filter(([how]) => how === "POST").map(([, path]) => path).sort(), ["/magi2_home/download", "/magi2_home/download?for=upscaler"]);

missing.upscaler = { ...missing.upscaler, missing: false, need: 0, files: [] };       // it has arrived, or another upscaler was chosen
extension.afterConfigureGraph(); await ready();
assert.match(model.box.text, /Choose other files/); assert.doesNotMatch(model.box.text, /latent_upscaler/);

// 'Choose Quality' makes small steps with Fast, and then needs the same file, and nothing else
missing.upscaler = { missing: true, need: 234e6, choices: [], files: [file("wan2.2_latent_upscaler_v4_mamad8.safetensors", 234e6)] };
const widget = (name, value) => ({ name, value }), quality = node("MAGI2HomeQuality", [widget("quality", "Fast"), widget("small_steps", -1)]);
await ready();
assert.match(quality.box.text, /Download 234 MB/);
assert(!sent.some(name => name.startsWith("detail:")));
for (const [choice, small, needs] of [["Good", -1, false], ["Good", 3, true], ["Good", 5, true], ["Fast", 0, false], ["Best", -1, false]]) {
  quality.widgets[0].value = choice; quality.widgets[1].value = small; quality.widgets[1].callback(); await ready();
  assert.equal(quality.widgets.some(w => w.name.startsWith("magi2_files")), needs, `${choice} ${small}`);
}

// `detail` mixes v1 into v2, so it needs both files; with v1 alone it changes nothing
missing.upscaler = { missing: true, need: 60e6, choices: [], files: [file("wan2.2_latent_upscaler_v1_mamad8.safetensors", 60e6)] };
const crisp = node("MAGI2HomeSmallSteps", [widget("upscaler", "x/wan2.2_latent_upscaler_v2_mamad8.safetensors"), widget("detail", 0)]);
await ready(); assert(!crisp.widgets.some(w => w.name.startsWith("magi2_files")));
crisp.widgets[1].value = .3; crisp.widgets[1].callback(); await ready(); assert.match(crisp.box.text, /Download 60 MB/);
assert(sent.includes("detail:x/wan2.2_latent_upscaler_v2_mamad8.safetensors"));
missing.upscaler = { ...missing.upscaler, missing: false, need: 0, files: [] };       // the server says that nothing is missing for this file
crisp.widgets[0].value = "pixels"; crisp.widgets[0].callback(); await ready(); assert(!crisp.widgets.some(w => w.name.startsWith("magi2_files")));

// a smaller writer is offered, not missing: everything runs without it, so 'Load Model' leaves it alone and it can be closed
missing.writer = { missing: true, offer: "A smaller writer for your card", need: 73e8, choices: [], files: [file("writer.safetensors", 73e8)] };
const idea = node("MAGI2HomeIdea", [widget("writer", "auto")]);
await ready();
assert.match(idea.box.text, /A smaller writer for your card/); assert.doesNotMatch(idea.box.text, /Files are missing/); assert.doesNotMatch(model.box.text, /writer/);
asked = [];
model.box.all("button").find(b => /^Download/.test(b.textContent)).onclick(); await ready();
assert(!asked.some(([how, path]) => how === "POST" && /writer/.test(path)));
idea.box.all("button").find(b => b.textContent === "Close").onclick(); await ready();
assert(!idea.widgets.some(w => w.name.startsWith("magi2_files")));
// another workflow is opened: ComfyUI keeps the old nodes and doesn't tell them. Their files are no longer asked for, only those of the new nodes, also inside a block
const other = { comfyClass: "MAGI2HomeSmallSteps", widgets: [widget("upscaler", "other.safetensors")], size: [400, 100], computeSize: () => [400, 100], setSize() {}, addDOMWidget: () => ({}) };
app.graph.nodes = [{ comfyClass: "block", subgraph: { nodes: [other] } }]; extension.nodeCreated(other); asked = []; extension.afterConfigureGraph(); await ready();
assert.deepEqual(sent, ["other.safetensors"]); assert.deepEqual(asked.map(([, path]) => path), ["/magi2_home/files?for=upscaler"]);
app.graph.nodes = []; asked = []; extension.afterConfigureGraph(); await ready(); assert.deepEqual(asked, []);

// 'Load LoRA' fetches the LoRA that the workflow names, in the node that names it. Then ComfyUI's red frame goes, also from a loader of ComfyUI whose file came along
const six = "magi2_ludicrous_preview_lora_bf16.safetensors", touched = [], red = (node, ...lists) => Object.assign(node, { has_errors: true, onWidgetChanged: (name, value, old) => touched.push([name, value, old]) }, node.widgets.forEach((w, i) => { w.options = { values: lists[i] }; }));
missing.lora = { missing: true, need: 1226907976, choices: [], files: [file(six, 1226907976)] };
const lora = node("MAGI2HomeLoadLoRA", [widget("lora_name", "sub/" + six)]), mine = node("MAGI2HomeLoadLoRA", [widget("lora_name", "mine.safetensors")]), vae = { comfyClass: "VAELoader", widgets: [widget("vae_name", "wan2.2_vae.safetensors")] };
app.graph.nodes.push(vae); red(vae, ["wan2.2_vae.safetensors"]); red(mine, () => ["other.safetensors"]);
await ready(); assert.match(lora.box.text, /Download 1\.2 GB/); assert(!mine.widgets.some(w => w.name.startsWith("magi2_files")));
const usual = api.fetchApi, job = state => ({ state, files: [six], file: six, done: 1, total: 2 });
api.fetchApi = async (path, how) => {
  if (!path.endsWith("download?for=lora")) return usual(path, how);
  return { status: 200, json: async () => how.method ? { ...missing.lora, job: job("running") } : { job: job("done") } };
};
app.refreshComboInNodes = async () => { red(lora, [six, "sub/" + six]); missing.lora = { ...missing.lora, missing: false, need: 0, files: [] }; };
lora.box.all("button").find(b => /^Download/.test(b.textContent)).onclick(); await ready(); assert.deepEqual(touched, []);
await new Promise(r => setTimeout(r, 1000)); assert.deepEqual(touched, [["lora_name", "sub/" + six, "sub/" + six], ["vae_name", "wan2.2_vae.safetensors", "wan2.2_vae.safetensors"]]);
console.log("all right");
