// Run with node tests/test_quick.mjs. A simulated ComfyUI page, no server or GPU.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { Panel, said, spoken } from "../web/panel.js";
import { say } from "../web/words.js";

class Element extends EventTarget {
  children = [];
  classList = { toggle() {}, remove() {} };
  style = {};
  constructor(tag) { super(); this.tagName = tag.toUpperCase(); }
  get options() { return this.children; }
  setAttribute(key, value) { this[key] = value; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event("close")); }
  remove() { document.body.children = document.body.children.filter(e => e !== this); }
}
const document = globalThis.document = { body: new Element("body"), createElement: tag => new Element(tag) };
const graph = () => ({ nodes: [], links: new Map(), getNodeById(id) { return this.nodes.find(n => n.id === id); } });
let extension, tick, now = 100000, hold, reply = {};
const root = graph(), app = { rootGraph: root, canvas: { graph: root, visible_area: [0, 0, 800, 600] }, registerExtension(e) { extension = e; } };
const requests = [], api = new EventTarget();
api.fetchApi = async (path, options) => {
  const body = JSON.parse(options.body);
  requests.push({ path, body, signal: options.signal });
  const result = {
    sampler: body.sampler, samplers: [{ id: body.sampler, name: "Sampler" }, { id: "999", name: "Other" }],
    now: { fits: true, parts: [], per_clip_s: 420, total_s: 420, pc: { card: { value: "GPU" } } },
    files: { ready: true, items: [] }, ...reply,
  };
  return { json: () => hold ? new Promise(resolve => { hold = () => resolve(result); }) : result };
};
const ctx = vm.createContext({ here: list => [...list], app, api, document, Panel, said, spoken, say, installActual() {}, AbortSignal, AbortController,
  Date: { now: () => now }, setInterval(f) { tick = f; }, setTimeout() {}, console, cancelAnimationFrame() {}, requestAnimationFrame() {} });
const code = readFileSync(new URL("../web/estimate.js", import.meta.url), "utf8");
vm.runInContext(code.replace(/^import .*$|^export /gm, ""), ctx);
extension.setup();
function add(g, id, type, values = {}) {
  const node = {
    id, graph: g, comfyClass: type, title: "private title", inputs: [], widgets: Object.entries(values).map(([name,value]) => ({ name,value })),
    pos: [20, 20], size: [400, 180], getInputLink(i) { return g.links.get(this.inputs[i].link); },
    addDOMWidget(name, type, element, options) {
      this.control = { name, element, options, value: "", type };
      this.widgets.push(this.control);
      return this.control;
    },
  };
  g.nodes.push(node);
  extension.nodeCreated(node);
  return node;
}
function wire(from, to, name) {
  const g = to.graph, id = g.links.size;
  g.links.set(id, { origin_id: from.id, origin_slot: 0, target_id: to.id, target_slot: to.inputs.length });
  to.inputs.push({ name, link: id });
}
const flush = () => new Promise(resolve => setImmediate(resolve));
async function advance(count = 1) {
  for (let i = 0; i < count; i++) { now += 900; tick(false); await flush(); }
}
const sampler = add(root, 1, "MAGI2HomeSampler", { seed: 1, steps: 16 });
const prompt = add(root, 2, "MAGI2HomeTextEncodeSeveral", { prompts: "2", prompt: "private prompt", text_encoder: "encoder", other: "private note" });
const loader = add(root, 3, "MAGI2HomeLoadModel", { experts: "experts.gguf", min_bits: "4", prompts: "private prompt list" });
const decode = add(root, 4, "MAGI2HomeDecode", { comment: "private comment" });
const vae = add(root, 5, "VAELoader", { vae_name: "decoder" });
const unrelated = add(root, 6, "Note", { text: "private note" });
wire(prompt, sampler, "text"); wire(loader, sampler, "model"); wire(sampler, decode, "samples"); wire(vae, decode, "vae");
const others = ["MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced", "MAGI2HomeRunTogether"].map((kind,i) => add(root, i+7, kind));
for (const node of [sampler, ...others]) {
  assert.equal(node.control.options.serialize, false);
  assert.equal(node.control.serialize, false);                       // and not in the saved workflow either
  assert.deepEqual(node.control.element.children.map(e => e.tagName), ["BUTTON", "BUTTON"]);
  const { getMinHeight, margin = 10 } = node.control.options, high = Math.max(...node.control.element.children.map(e => +e.style.cssText.match(/height:(\d+)px/)[1]));   // 10: ComfyUI's own margin above and below
  assert.ok(margin + high <= getMinHeight(), "the time line lies over 'More settings' if that button was made later");
}
assert.equal(unrelated.control, undefined);
others[0].flags = { collapsed: true };
others[1].mode = 4;
others[2].pos = [810, 0];
assert.equal(requests.length, 0);
app.canvas.visible_nodes = []; // The front end can draw nodes without updating this list.
await advance(2);
assert.equal(requests.length, 0);
await advance();
assert.equal(requests.length, 1);
const { body } = requests[0];
assert.equal(body.sampler, "1");
assert.deepEqual(Object.keys(body), ["graph", "sampler"]);
assert.deepEqual(Object.keys(body.graph), ["1","2","3","4","5"]);
assert.match(body.graph[2].inputs.prompt, /^#long:/);
assert.equal(body.graph[2].inputs.prompts, "2");
assert.equal(body.graph[3].inputs.min_bits, "4");
assert.equal(body.graph[3].inputs.prompts, undefined);
assert.doesNotMatch(JSON.stringify(body), /private|seed|magi2_advisor/);
assert.equal(body.graph[3].inputs.experts, "experts.gguf");
assert.equal(body.graph[5].inputs.vae_name, "decoder");
const [button, fix] = sampler.control.element.children;
assert.match(button.textContent, /^✓ Ready: about 7 min$/);
{                                                                    // the node of the prompts says the time too, also through 'Join Texts'
  const g = { links: { 90: { target_id: "join" }, 91: { target_id: "sampler" } }, getNodeById: id => id === "join" ? join : sampler }, join = { graph: g, outputs: [{ links: [91] }] };
  assert.equal(ctx.timeAfter({ graph: g, outputs: [{ links: [90] }, { links: null }] }), "about 7 min");
}
assert.equal(fix.style.display, "none");
assert.equal(document.body.children.length, 0);
await advance(3);
assert.equal(requests.length, 1);
for (const state of ["missing","incomplete","alternative"]) {
  reply = { files: { ready: false, items: [{ state: "missing", optional: true }, { state, name: "model.gguf" }] } };
  sampler.widgets[1].value++;
  await advance();
  sampler.widgets[1].value++;
  await advance(2);
  assert.match(button.textContent, /^(Missing|Incomplete): model.gguf/);
  assert.equal(button.style.background, "#9b2828");
  assert.deepEqual([fix.style.display, fix.textContent], ["", "Files"]);
}
assert.equal(requests.length, 4);

// One click repairs: an installed file instead of a missing one, the size that fits, the download in 'Load Model'.
const settle = async () => { sampler.widgets[1].value++; await advance(2); }, experts = loader.widgets[0];
experts.options = { values: ["auto", "sub/other.safetensors"] };
reply = { files: { ready: false, items: [{ role: "Model", state: "alternative", name: "experts.gguf", use: "other.safetensors", url: "https://x" }] } };
await settle();
assert.equal(fix.textContent, "Use other");
fix.onclick();
assert.equal(experts.value, "sub/other.safetensors");
reply = { files: { ready: false, items: [{ role: "Model", state: "missing", name: "big.safetensors", url: "https://x" }] } };
await settle();
assert.equal(fix.textContent, "Download");
reply.files.items[0].any = true;
await settle();
assert.equal(button.textContent, "Missing: the model's weights");
reply.files.items.push({ state: "missing", name: "vae.safetensors" });
await settle();
assert.equal(button.textContent, "Files are missing");
let selected;
Object.assign(app.canvas, { selectNode: n => { selected = n; }, setDirty() {} });
fix.onclick();
assert.equal(selected, loader);
reply = { now: { fits: false, try: true, why: "Probably does not fit. Choose a shorter clip. Missing: 0.8 GB of RAM. You can still try.", largest: { clip: { seconds: 3 } } }, set: [{ node: "1", input: "steps", value: 7 }] };
await settle();
assert.match(button.textContent, /^Choose a shorter clip. Missing: 0.8 GB of RAM/);
assert.equal(fix.textContent, "Set 3 s");
fix.onclick(); await flush(); await flush();
assert.equal(sampler.widgets[1].value, 7);

// 'Load Model' names what auto takes.
experts.value = "auto";
reply = { files: { ready: true, items: [{ role: "Model", state: "ready", name: "mix.safetensors", note: "Selected automatically: the only weights installed." }] } };
await settle();
assert.equal(experts.options.getOptionLabel("auto"), "auto: mix");
assert.match(experts.tooltip, /only weights installed/);
reply = { files: { ready: null }, latent: "unread" };
sampler.widgets[1].value++;
await advance(2);
assert.match(button.textContent, /if the size is/);
reply = { sampler: "999" };
sampler.widgets[1].value++;
await advance(2);
assert.match(button.textContent, /^Connect model/);
button.onclick();
await flush();
assert.match(vm.runInContext("opened.panel.fitline.textContent", ctx), /Connect this sampler/);
assert.equal(vm.runInContext("opened.panel.test.disabled", ctx), true);
document.body.children[0].close();
reply = {};
const sub = graph(), host = add(root, 20, "Group");
host.subgraph = sub;
sub.inputs = [{ name: "model" }];
wire(loader, host, "model");
const nested = add(sub, 1, "MAGI2HomeKSampler", { steps: 9 });
wire({ id: -10 }, nested, "model");
wire(add(sub, 2, "MAGI2HomeTextEncode", { prompt: "private prompt" }), nested, "positive");
app.canvas.graph = sub;
await advance(3);
assert.equal(requests.at(-1).body.sampler, "20:1");
assert.deepEqual(requests.at(-1).body.graph["20:1"].inputs.model, ["3",0]);
assert.doesNotMatch(JSON.stringify(requests.at(-1).body), /private/);
nested.control.element.children[0].onclick();
await flush();
const dialog = document.body.children[0], manual = requests.at(-1).body;
assert.equal(dialog.open, true);
assert.equal(manual.sampler, "20:1");
assert.equal("me" in manual, false);
assert.equal(manual.graph["20:2"].inputs.prompt, "private prompt");
assert.equal(manual.graph[6], undefined);
assert.equal(vm.runInContext("opened.panel.picker.hidden", ctx), true);
dialog.children[0].children[1].onclick();
assert.equal(document.body.children.length, 0);
// A response that matched when sent must not overwrite more recent settings.
hold = true;
reply = { files: { ready: false, items: [{ state: "missing", name: "stale.gguf" }] } };
await advance();
nested.widgets[0].value++;
hold(); hold = null;
await flush();
assert.doesNotMatch(nested.control.element.children[0].textContent, /stale/);
reply = {};
hold = true;
nested.control.element.children[0].onclick();
await flush();
document.body.children[0].close();
assert.equal(requests.at(-1).signal.aborted, true);
hold(); hold = null;
await flush();
assert.equal(vm.runInContext("opened", ctx), null);
hold = true;
await advance(2);
const last = requests.length;
await advance(3);
assert.equal(requests.length, last);
api.dispatchEvent(new Event("execution_start"));
assert.equal(requests.at(-1).signal.aborted, true);
hold(); hold = null;
await advance(4);
assert.equal(requests.length, last);
api.dispatchEvent(new Event("execution_success"));
document.hidden = true;
await advance(3);
assert.equal(requests.length, last);
document.hidden = false;
await advance();
assert.equal(requests.length, last+1);
// ComfyUI ends in the middle of a run and is started again: no execution_error comes, only its empty queue
const status = queue_remaining => api.dispatchEvent(Object.assign(new Event("status"), { detail: { exec_info: { queue_remaining } } }));
api.dispatchEvent(new Event("execution_start"));
status(1);
await advance(30);
assert.equal(requests.length, last+1);
status(0);
await advance(3);
assert.equal(requests.length, last+2);
nested.control.element.children[0].onclick();
await flush();
nested.onRemoved();
sub.nodes = [];
assert.equal(document.body.children.length, 0);
assert.ok(requests.every(r => r.path === "/magi2_home/estimate"));
const standalone = add(root, 21, "MAGI2HomeTimeEstimate");
await advance();
assert.equal(requests.at(-1).body.me, "21");
assert.equal(standalone.control.name, "what_if");
{                                                                    // the simple view: no nodes on the page, so the line counts, not where its node stands
  const [button] = sampler.control.element.children, far = sampler.pos, front = app.canvas.graph, asked = () => requests.filter(r => !r.body.me).map(r => r.body.sampler), was = asked().length;
  app.canvas.graph = root;
  sampler.pos = [5000, 5000]; app.canvas.canvas = { isConnected: true, offsetWidth: 0 };
  for (const n of [sampler, ...others]) n.control.element.children[0].offsetWidth = 0;
  await advance(30);
  assert.equal(asked().length, was);
  button.offsetWidth = 200;
  await advance(30);
  assert.ok(asked().length > was && asked().slice(was).every(id => id === "1"));
  assert.equal(sampler.control.label, "time");
  sampler.pos = far; app.canvas.graph = front; delete app.canvas.canvas;
}

// The best values for this PC: written into the nodes with one press, taken back with another
const ram = add(root, 22, "MAGI2HomeLoadModel", { ram_gb: 8, piece_tokens: 5000 }), slot = name => ram.widgets.find(w => w.name === name);
const deep = e => [e, ...e.children.filter(c => c instanceof Element).flatMap(deep)];
const press = text => deep(standalone.control.element).find(e => e.tagName === "BUTTON" && e.textContent === text && !e.hidden);
assert.equal(requests.at(-1).body.help, undefined);                   // counted only while the part is open
standalone.control.options.setValue({ open: ["help"] });
reply = { help: [], best: { was_s: 420, per_clip_s: 300, set: [{ node: "22", input: "ram_gb", value: 0, old: 8, text: "ram_gb 8 → auto" }, { node: "22", input: "piece_tokens", value: 0, old: 5000, text: "piece_tokens 5000 → auto" }] } };
await advance(); await flush();
assert.equal(requests.at(-1).body.help, true);
press("Set the best values for this PC").onclick();
await flush(); await flush();
assert.deepEqual([slot("ram_gb").value, slot("piece_tokens").value], [0, 0]);
assert.ok(deep(standalone.control.element).some(e => e.textContent === "Changed: ram_gb 8 → auto, piece_tokens 5000 → auto"));
slot("piece_tokens").value = 7000;                                    // changed by hand since: stays
deep(standalone.control.element).filter(e => e.tagName === "BUTTON" && e.textContent === "Undo").at(-1).onclick();
assert.deepEqual([slot("ram_gb").value, slot("piece_tokens").value], [8, 7000]);
await flush();
reply = {};
console.log("Passed: compact estimates, privacy, file states, scoped dialog, subgraphs, scheduling, cleanup and standalone node.");
