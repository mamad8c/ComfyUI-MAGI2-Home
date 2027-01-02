// Run with node tests/test_connect.mjs. 'Scenes' added by hand to a real workflow of ours: it says what is open, and one click connects everything. Our other nodes say what is open too, and open their example.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
const read = name => readFileSync(new URL("../" + name, import.meta.url), "utf8"), module = text => "data:text/javascript," + encodeURIComponent(text);
class Element { constructor(tag) { Object.assign(this, { tag, children: [], style: {} }); } append(...x) { this.children.push(...x); } replaceChildren(...x) { this.children = x; } addEventListener() {} remove() {} }
globalThis.document = { hidden: false, createElement: tag => new Element(tag) }; globalThis.requestAnimationFrame = f => f(); globalThis.cancelAnimationFrame = () => {};
let tick, extension, opened, said, steps = 0, pages = 0; globalThis.setInterval = f => { tick = f; };
const SCENES = { inputs: ["vae", "first_frame", "guide_audio", "scenes"], outputs: ["prompt", "latent", "seed", "scene"], widgets: { scenes: "", width: 896, height: 512, fps: 12.5 } }, SAVER = { inputs: ["scene", "images", "audio", "samples"], outputs: ["video"], widgets: {} };

let connect;                                                         // the module's address, for its own exports
async function page(file) {
  const graph = { nodes: [], links: new Map(), last: 1e4, setDirtyCanvas() {}, add(n) { n.id = ++graph.last; n.graph = graph; graph.nodes.push(n); }, getNodeById: id => graph.nodes.find(n => n.id === id) ?? null, getLink: id => graph.links.get(id) };
  const node = (type, pos, size, inputs, outputs, widgets, more = {}) => ({ type, comfyClass: type, pos, size, mode: 0, inputs, outputs, widgets, graph, ...more, computeSize: () => [200, 100], setSize(s) { this.size = s; },
    addDOMWidget(name, type, element) { const w = { name, type, element }; this.widgets.push(w); return w; },
    connect(slot, to, k) { const old = to.inputs[k].link; if (old != null) { const l = graph.links.get(old), from = graph.getNodeById(l.origin_id); from.outputs[l.origin_slot].links = from.outputs[l.origin_slot].links.filter(x => x !== old); graph.links.delete(old); }
      const id = ++graph.last; graph.links.set(id, { id, origin_id: this.id, origin_slot: slot, target_id: to.id, target_slot: k }); to.inputs[k].link = id; (this.outputs[slot].links ??= []).push(id); } });
  const made = (type, { inputs, outputs, widgets }) => node(type, [100, 900], [200, 100], inputs.map(name => ({ name, link: null })), outputs.map(name => ({ name, links: [] })), Object.entries(widgets).map(([name, value]) => ({ name, value })));
  const w = JSON.parse(read(`workflows/${file}.json`));
  for (const [id, origin_id, origin_slot, target_id, target_slot] of w.links) graph.links.set(id, { id, origin_id, origin_slot, target_id, target_slot });
  const first = { MAGI2HomeTextEncode: ["text_encoder", "prompt"], MAGI2HomeEmptyLatent: ["width", "height", "seconds"] };
  for (const n of w.nodes) { const it = node(n.type, n.pos, n.size, n.inputs ?? [], n.outputs ?? [], (first[n.type] ?? []).map((name, i) => ({ name, value: n.widgets_values[i] })), { id: n.id, mode: n.mode }); graph.nodes.push(it);
    for (const name of { MAGI2HomeTextEncode: ["prompt"], MAGI2HomeKSampler: ["seed"], MAGI2HomeKSamplerAdvanced: ["noise_seed"] }[n.type] ?? []) if (!it.inputs.some(i => i.name === name)) it.inputs.push({ name, link: null }); }      // the page gives every value a socket
  globalThis.LiteGraph = { createNode: type => { assert.equal(type, "MAGI2HomeSaveScene"); return made(type, SAVER); } };
  globalThis.app = { graph, canvas: {}, registerExtension: e => extension = e, extensionManager: { workflow: { activeWorkflow: { changeTracker: { checkState: () => steps++ } } } } };
  globalThis.told = { notice: text => said = text, openExample: name => opened = name };
  const parts = { "./messages.js": module("export const { notice } = globalThis.told;"), "./templates.js": module("export const { openExample } = globalThis.told;"), "./words.js": module(read("web/words.js").split("/** The language of ComfyUI")[0]) };
  for (const name of ["graph", "shots"]) parts[`./${name}.js`] = module(`/* page ${++pages} */` + read(`web/${name}.js`).replace(/^import \{ app \}.*$/m, "const app = globalThis.app;"));
  parts["./row.js"] = module(read("web/row.js").replace('"./words.js"', JSON.stringify(parts["./words.js"])));
  await import(connect = module(`/* page ${pages} */` + read("web/connect.js").replace(/^import \{ app \}.*$/m, "const app = globalThis.app;").replace(/from "(\.\/\w+\.js)"/g, (_, name) => `from ${JSON.stringify(parts[name])}`)));
  const scenes = made("MAGI2HomeScenes", SCENES); graph.add(scenes); extension.nodeCreated(scenes); extension.setup(); tick();
  const line = () => scenes.widgets.find(x => x.name === "magi2_connect")?.element.children[0].children.map(e => e.textContent), press = name => scenes.widgets.find(x => x.name === "magi2_connect").element.children[0].children.find(b => b.textContent === name).onclick();
  const comes = (type, name) => { const n = graph.nodes.find(n => n.comfyClass === type), l = graph.links.get(n.inputs.find(i => i.name === name).link); return l && graph.getNodeById(l.origin_id).type; }, value = name => scenes.widgets.find(x => x.name === name).value;
  return { graph, scenes, line, press, comes, value };
}

for (const [file, sampler, seed] of [["magi2_home_t2v", "MAGI2HomeKSampler", "seed"], ["magi2_home_main", "MAGI2HomeKSamplerAdvanced", "noise_seed"]]) {
  const p = await page(file); steps = 0;
  assert.deepEqual(p.line(), ["Not connected yet: prompt, latent, seed, scene", "Connect", "Open the example", "×"]);
  p.press("Open the example"); assert.equal(opened, "scenes");
  p.press("Connect"); tick();
  assert.equal(p.line(), undefined); assert.equal(steps, 2); assert.match(said, /^Connected/);                 // one step for Ctrl+Z
  assert.equal(p.comes("MAGI2HomeTextEncode", "prompt"), "MAGI2HomeScenes"); assert.equal(p.comes(sampler, "latent_image"), "MAGI2HomeScenes"); assert.equal(p.comes(sampler, seed), "MAGI2HomeScenes");
  assert.equal(p.comes("MAGI2HomeSaveScene", "scene"), "MAGI2HomeScenes"); for (const x of ["images", "audio"]) assert.equal(p.comes("MAGI2HomeSaveScene", x), "MAGI2HomeDecode"); assert.equal(p.comes("MAGI2HomeSaveScene", "samples"), sampler);
  assert.equal(p.comes("MAGI2HomeScenes", "vae"), "VAELoader"); assert.equal(p.comes("SaveVideo", "video"), "MAGI2HomeSaveScene");
  const whole = file.endsWith("main"); assert.equal(p.value("width"), whole ? 720 : 896); assert.equal(!!p.value("scenes"), !whole);          // a prompt with several shots is no scene of 5 seconds
  assert.equal(p.graph.nodes.filter(n => n.type === "MAGI2HomeSaveScene").length, 1);
}
{                                                                     // as somebody had it: only vae and latent connected, and no sampler of ours in the other one
  const p = await page("magi2_home_t2v"), sampler = p.graph.nodes.find(n => n.type === "MAGI2HomeKSampler"); p.scenes.connect(1, sampler, sampler.inputs.findIndex(i => i.name === "latent_image")); tick();
  assert.equal(p.line()[0], "Not connected yet: prompt, seed, scene"); p.press("×"); tick(); assert.equal(p.line(), undefined);
  const q = await page("magi2_home_t2v"); q.graph.nodes.splice(q.graph.nodes.findIndex(n => n.type === "MAGI2HomeKSampler"), 1); tick();
  assert.deepEqual(q.line().slice(1), ["Open the example", "×"]);
}
{                                                                     // every other node: its example exists and shows it, and a node of ours that some example shows is not forgotten. 'Time Estimate' may lie there alone: the sampler shows the time itself
  const { EXAMPLES } = await import(connect), FIRST = ["LoadModel", "TextEncode", "EmptyLatent", "KSampler", "KSamplerAdvanced", "Decode", "LoadLoRA", "Attention", "Scenes", "TimeEstimate"].map(n => "MAGI2Home" + n);
  const types = file => { const w = JSON.parse(read("workflows/" + file)); return new Set([w, ...w.definitions?.subgraphs ?? []].flatMap(g => g.nodes.map(n => n.type))); };
  for (const [type, name] of Object.entries(EXAMPLES)) assert(types(`magi2_home_${name}.json`).has(type), `${name} doesn't show ${type}`);
  for (const file of readdirSync(new URL("../workflows", import.meta.url)).filter(f => f.endsWith(".json"))) for (const type of types(file)) assert(!type.startsWith("MAGI2Home") || FIRST.includes(type) || type in EXAMPLES, `${type} in ${file} has no example`);
}
{                                                                     // 'Bridge' added by hand: nothing for six seconds, then a line, which goes once all is connected or somebody closes it
  let now = 0; const clock = Date.now; Date.now = () => now;
  const p = await page("magi2_home_bridge"), theirs = p.graph.nodes.find(n => n.type === "MAGI2HomeBridge"), needed = theirs.inputs.filter(i => !i.widget && i.shape !== 7).map(i => i.name);
  const mine = { ...theirs, id: 999, widgets: [], constructor: { nodeData: {} }, inputs: theirs.inputs.map(i => ({ ...i, link: null })), outputs: theirs.outputs.map(o => ({ ...o, links: [] })) }; p.graph.nodes.push(mine); extension.nodeCreated(mine);
  const line = () => mine.widgets.find(x => x.name === "magi2_connect")?.element.children[0].children.map(e => e.textContent), at = s => { now = s * 1000; tick(); };
  assert(needed.length > 1); at(0); at(5); assert.equal(line(), undefined); at(6.5); assert.deepEqual(line(), ["Not connected yet: " + needed.join(", "), "Open the example", "×"]);
  mine.widgets[0].element.children[0].children[1].onclick(); assert.equal(opened, "bridge");
  for (const i of mine.inputs) i.link = 1; at(7); assert.deepEqual(line()?.[0], "Not connected yet: " + mine.outputs.map(o => o.name).join(", "));        // still there, now for what leads nowhere
  mine.outputs[0].links = [2]; at(8); assert.equal(line(), undefined);
  mine.outputs[0].links = []; at(9); assert.equal(line(), undefined); at(16); assert(line()); mine.widgets[0].element.children[0].children.at(-1).onclick(); at(17); mine.inputs[0].link = null; at(18); at(30); assert.equal(line(), undefined);
  mine.mode = 4; at(31); mine.mode = 0; mine.inputs[0].link = null; at(32); at(40); assert(line()); Date.now = clock;                                     // switched off and on again: from the beginning
}
{                                                                     // 'References': the group itself has no link, its first picture has
  const { missing } = await import(connect), it = linked => missing({ inputs: [{ name: "refs", link: null }, { name: "refs.ref_1", link: linked, shape: 7 }, { name: "refs.ref_2", link: null, shape: 7 }], outputs: [{ name: "references", links: [1] }], constructor: { nodeData: {} } });
  assert.deepEqual(it(3), []); assert.deepEqual(it(null), ["refs"]);
}
console.log("ok");
