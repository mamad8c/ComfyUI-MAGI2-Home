// The menus shape and size in 'Empty Latent': their sizes, the examples, and a node that is filled in, typed into, saved and loaded.
// node tests/test_shapes.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import { say } from "../web/words.js";

const root = new URL("..", import.meta.url);
const source = fs.readFileSync(new URL("web/shapes.js", root), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
let extension;
const { SHAPES, AREAS, like, known } = new Function("app", "setInterval", "say", source + ";return { SHAPES, AREAS, like, known }")({ registerExtension: e => extension = e, canvas: null }, () => {}, say);

for (const [shape, sizes] of Object.entries(SHAPES)) {
  const [a, b] = shape.split(" ")[0].split(":").map(Number);
  sizes.forEach(([w, h], i) => {
    assert(w % 16 === 0 && h % 16 === 0 && Math.abs(w / h / (a / b) - 1) < .025, `${shape}: ${w}x${h}`);
    assert(w * h / AREAS[i] > .79 && w * h / AREAS[i] < 1.07, `${shape}: ${w}x${h} for ${AREAS[i]}`);
    assert.deepEqual(known(w, h), [shape, i]);
  });
}
assert.equal(known(800, 512), null);
for (const [w, h] of [[4032, 3024], [1000, 3000], [1, 1], [5000, 700]]) {
  const [x, y] = like(w, h, AREAS[2]);
  assert(x % 16 === 0 && y % 16 === 0 && Math.abs(x / y / (w / h) - 1) < .02 && Math.abs(x * y / AREAS[2] - 1) < .1, `${w}x${h}: ${x}x${y}`);
}

// no example starts with 'custom', unless a wire gives the size
const latents = d => [d, ...(d.definitions?.subgraphs ?? [])].flatMap(g => g.nodes).filter(n => n.type === "MAGI2HomeEmptyLatent" && !n.inputs.some(i => i.name === "width" && i.link != null));
for (const file of fs.readdirSync(new URL("workflows/", root)).filter(f => f.endsWith(".json")))
  for (const n of latents(JSON.parse(fs.readFileSync(new URL(`workflows/${file}`, root))))) assert(known(...n.widgets_values), `${file}: ${n.widgets_values.slice(0, 2)}`);

// a node like ComfyUI's
function make() {
  const node = { comfyClass: "MAGI2HomeEmptyLatent", size: [400, 200], properties: {}, inputs: [{ name: "first_frame", type: "IMAGE", link: null }],
    computeSize() { return [400, this.widgets.length * 24]; }, setSize(s) { this.size = s; },
    addWidget(type, name, value, callback, options) { const w = { type, name, value, callback, options }; this.widgets.push(w); return w; },
    getInputNode() { return this.above; } };
  node.widgets = [["width", 896], ["height", 512], ["seconds", 5]].map(([name, value]) => ({ name, value, options: {} }));
  extension.nodeCreated(node);
  return node;
}
const put = (node, name, value) => { const w = node.widgets.find(w => w.name === name); w.value = value; w.callback?.(value); };
const now = node => node.widgets.map(w => w.value);
const save = node => { const saved = { widgets_values: [], properties: { ...node.properties } }; node.widgets.forEach((w, i) => { if (w.serialize !== false) saved.widgets_values[i] = w.value; }); node.onSerialize(saved); return saved; };      // as older pages do, with holes
const load = saved => { const node = make(); let i = 0; Object.assign(node.properties, saved.properties); for (const w of node.widgets) if (w.serialize !== false) w.value = saved.widgets_values[i++]; node.onConfigure(saved); return node; };

const node = make();
assert.deepEqual(now(node), ["16:9", "medium, 896×512", 896, 512, 5]);
put(node, "shape", "9:16 (phone)"); assert.deepEqual(now(node), ["9:16 (phone)", "medium, 512×896", 512, 896, 5]);
put(node, "size", "720p, 720×1280"); assert.deepEqual(now(node), ["9:16 (phone)", "720p, 720×1280", 720, 1280, 5]);
put(node, "width", 800); assert.deepEqual(now(node), ["custom", "custom", 800, 1280, 5]);
assert.deepEqual(save(node).widgets_values, [800, 1280, 5]);
assert.deepEqual(now(load(save(node))), now(node));
assert(!node.widgets[0].options.values.includes("as first_frame"));
node.inputs[0].link = 1; node.above = { imgs: [{ naturalWidth: 1000, naturalHeight: 1500 }] }; node.onConnectionsChange();
assert(node.widgets[0].options.values.includes("as first_frame"));
put(node, "shape", "as first_frame"); assert(Math.abs(now(node)[2] / now(node)[3] - 2 / 3) < .01, now(node));
node.above.imgs[0].naturalWidth = 3000; node.magi2Shape(); assert(Math.abs(now(node)[2] / now(node)[3] - 2) < .03, now(node));
node.above.imgs = null; put(node, "size", "1080p");                   // the page doesn't know the picture, such as inside a block: the size counts all the same
assert.equal(now(node)[0], "as first_frame"); assert(Math.abs(now(node)[2] / now(node)[3] - 2) < .05 && Math.abs(now(node)[2] * now(node)[3] / AREAS[3] - 1) < .1, now(node));
put(node, "height", 512); assert.equal(now(node)[0], "custom");

const other = make();
put(other, "shape", "custom"); assert.deepEqual(now(other), ["custom", "custom", 896, 512, 5]);      // stays until a number or a shape is chosen
other.onConnectionsChange(); assert.equal(now(other)[0], "custom");
put(other, "width", 896); assert.equal(now(other)[0], "16:9");
put(other, "shape", "custom"); put(other, "size", "small, 640×368"); assert.deepEqual(now(other), ["16:9", "small, 640×368", 640, 368, 5]);
console.log("shape and size fill in the numbers, and only the numbers are saved");
