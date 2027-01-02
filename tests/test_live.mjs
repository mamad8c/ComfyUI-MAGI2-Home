// node tests/test_live.mjs. The line in the sampler while a clip runs: folded, opened, copied, and gone afterwards.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { say } from "../web/words.js";
const read = name => readFileSync(new URL("../web/" + name, import.meta.url), "utf8"), module = text => "data:text/javascript," + encodeURIComponent(text);
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.on = {}; this.text = ""; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener(name, f) { this.on[name] = f; }
  remove() {}
  get textContent() { return this.text + this.children.map(c => c.textContent ?? c).join(""); }
  set textContent(t) { this.text = t; Element.writes++; }
}
Element.writes = 0;
const store = {}, on = {};
let extension, ticks = 0, copied, tick = null, left = 160;
Object.assign(globalThis, {
  say, document: { hidden: false, createElement: tag => new Element(tag) }, requestAnimationFrame: f => f(), cancelAnimationFrame() {},
  localStorage: { getItem: k => store[k] ?? null, setItem: (k, v) => (store[k] = v) }, setInterval: f => (tick = f, ++ticks), clearInterval: () => (tick = null), setTimeout: () => 0,
  remaining: () => left,
});
Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: async t => { copied = t; } } }, configurable: true });
const node = (id, more = {}) => ({ id, comfyClass: "MAGI2HomeKSampler", widgets: [], size: [400, 500], graph: {}, computeSize: () => [300, 100], setSize(s) { this.size = s; }, setDirtyCanvas() {},
  addDOMWidget(name, type, box) { const w = { name, box }; this.widgets.push(w); return w; }, ...more });
const graph = { id: "a", nodes: [], getNodeById: id => graph.nodes.find(n => n.id === Number(id)) };
globalThis.app = { graph, registerExtension: e => (extension = e) };
globalThis.api = { addEventListener: (name, f) => (on[name] = f) };
const bare = name => read(name).replace(/^import .*$/gm, ""), finished = `export const timeLeft = () => remaining(); ${read("finished.js").match(/^export function clock[\s\S]*?\n}\n/m)[0]}`;
assert.match(read("finished.js"), /^export const timeLeft/m);
const { shown, plain } = await import(module(read("live.js").replace(/^import \{ (app|api|say) \}.*$/gm, "").replace('"./finished.js"', JSON.stringify(module(finished)))
  .replace('"./graph.js"', JSON.stringify(module(bare("graph.js")))).replace('"./row.js"', JSON.stringify(module(bare("row.js"))))));
extension.setup();
const send = (name, detail) => on[name]({ detail });
const message = (step, part, seconds, slow = null, more = {}) => send("magi2_home_live", { node: "2", step, steps: 8, passes: false, clips: "", part, seconds, slow, card_gb: [28.1, 31.8], ram_gb: [84, 125], ...more });
const sampler = node(2);
graph.nodes = [sampler];
const box = () => sampler.widgets[0].box.children[0].children[0], line = () => box().children[1].children[0].textContent, all = () => box().textContent;

// folded: one line, and nothing else is written
send("execution_start", {}); assert.equal(sampler.widgets.length, 0);
message(1, .5, [6, 0, 4], "first");
assert.equal(sampler.widgets.length, 1); assert.equal(box().open, false);
assert.equal(line(), "Step 1 of 8 · 2:40 left · waits for the SSD");
assert.doesNotMatch(all(), /28 \/ 32 GB|The SSD is/);
const writes = Element.writes; tick(); assert.equal(Element.writes, writes); left = 159; tick(); assert.equal(Element.writes, writes + 1); assert.match(line(), /2:39 left/);
document.hidden = true; left = 100; tick(); assert.match(line(), /2:39/); document.hidden = false;

// opened: bars, a sentence, memory. It stays open for the next clip
box().open = true; box().on.toggle(); assert.equal(store["MAGI2Home.LiveOpen"], "1");
assert.match(all(), /Step 1, so far:SSD6\.0 sCopying0\.0 sCard4\.0 sThe SSD is the slow part\. The next steps read less\.Card 28 \/ 32 GB · RAM 84 \/ 125 GBCopy/);
const lanes = () => box().children.slice(3, 6);
assert.deepEqual(lanes().map(l => l.children[1].children[0].style.width), ["60.0%", "0.0%", "40.0%"]); assert.deepEqual(lanes().map(l => l.className), ["lane slow", "lane", "lane"]);
message(1, 1, [30, 2, 20], "ssd"); message(2, .05, [0, 0, 2]);
assert.match(all(), /Step 1, 52 s:/); assert.match(line(), /^Step 2 of 8/);              // a step that has only begun says little
message(2, .5, [1, 9, 20], "copy"); assert.match(all(), /Step 2, so far:.*faster PCIe slot/); assert.match(line(), /waits for copying$/); assert.equal(lanes()[1].className, "lane slow");
message(2, .6, [1, 1, 28]); assert.doesNotMatch(all(), /slow part/); assert.doesNotMatch(line(), /waits/);
assert.equal(ticks, 1); assert.doesNotMatch(all(), /GB\/s/);
message(2, .7, [1, 1, 28], null, { ssd: 3.84 }); assert.match(all(), /RAM 84 \/ 125 GB · SSD 3\.8 GB\/s/); message(2, .6, [1, 1, 28]);      // what the SSD gives in this step

// copied, in English, without names
left = 160; box().children.at(-1).children[1].onclick(); await 0;
assert.equal(copied, ["```", "MAGI-2 Home, step 2 of 8, 2:40 left", "Seconds that the card waited for the SSD, waited for copies, and computed:", "step     SSD copying    card",
  "   1    30.0     2.0    20.0", "   2     1.0     1.0    28.0   (so far)", "Card memory used: 28 / 32 GB. RAM used: 84 / 125 GB.", "```"].join("\n"));
message(2, 1, [1, 1, 30]); message(2, 1, [1, 1, 31]);                 // computed again after the card was full
box().children.at(-1).children[1].onclick(); await 0; assert.equal(copied.match(/^ {3}2 /gm).length, 1); assert.ok(copied.length < 2000);
message(3, 1, [9, 1, 20], "ssd", { ssd: 3.84 }); box().children.at(-1).children[1].onclick(); await 0; assert.match(copied, /card    SSD in GB\/s\n[^]*   3     9\.0     1\.0    20\.0     3\.8\n/);
message(1, .5, [0, 0, 9], null, { clips: "Clip 3" }); assert.match(line(), /^Clip 3 · Step 1 of 8/); box().children.at(-1).children[1].onclick(); await 0; assert.doesNotMatch(copied, /^ {3}2 /m);
left = null; message(3, .5, [0, 0, 9], null, { passes: true }); assert.equal(line(), "Pass 3 of 8");

// another workflow is open for a while, then this one again with new nodes
const other = node(2), again = node(2);
graph.id = "b"; graph.nodes = [other]; extension.afterConfigureGraph(); tick(); assert.equal(other.widgets.length, 0);
graph.id = "a"; graph.nodes = [again]; extension.afterConfigureGraph(); assert.equal(again.widgets.length, 1); assert.equal(again.widgets[0].box.children[0].children[0].open, true);

// gone with the end of the node, of the run, or after a stop
send("executing", "2"); assert.equal(again.widgets.length, 1); send("executing", "3"); assert.equal(again.widgets.length, 0); assert.equal(tick, null);
for (const how of ["execution_success", "execution_error", "execution_interrupted"]) { message(1, .5, [0, 0, 9]); assert.equal(again.widgets.length, 1); send(how, {}); assert.equal(again.widgets.length, 0); }

// in a block, the line stands on the block. Nonsense stays without effect
const block = node(5, { comfyClass: "a-block", subgraph: { nodes: [node(12)] } }), text = node(7, { comfyClass: "Note" });
graph.nodes = [block, text]; message(1, .5, [0, 0, 9], null, { node: "5:12" }); assert.equal(block.widgets.length, 1); send("executing", null); assert.equal(block.widgets.length, 0);
message(1, .5, [0, 0, 9], null, { node: "7" }); assert.equal(text.widgets.length, 0); send("execution_success", {});
console.warn = () => {};
for (const odd of [undefined, {}, { node: "5:12" }, { node: "5:12", seconds: [1, "2", 3], card_gb: [1, 2], ram_gb: [1, 2], part: 1, step: 1, steps: 2 }]) send("magi2_home_live", odd);
assert.equal(block.widgets.length, 0);

// before the first step: a line that counts, under the sampler and, if that is off the screen, under the node that saves the clip
let clockNow = 1e6; Date.now = () => clockNow;
const wires = { 1: { target_id: 31 }, 2: { target_id: 32 } }, laid = (id, comfyClass, x, links = []) => node(id, { comfyClass, pos: [x, 0], graph, outputs: [{ links }] });
const far = laid(30, "MAGI2HomeKSampler", 5000, [1]), save = laid(32, "SaveVideo", 100);
graph.links = wires; graph.nodes = [far, laid(31, "MAGI2HomeDecode", 5400, [2]), save];
app.canvas = { ds: { scale: 1, offset: [0, 0] }, canvas: { getBoundingClientRect: () => ({ width: 1500, height: 900 }) }, centerOnNode: n => (app.shown = n) };
const words = n => n.widgets[0]?.box.children[0].children[0].textContent;
send("execution_start", {}); send("executing", "30"); clockNow += 1000; tick(); assert.equal(far.widgets.length, 0);                       // what is ready at once needs no line
clockNow += 11000; tick(); assert.equal(words(far), "Getting ready for the first step · 0:12"); assert.equal(words(save), words(far));
const show = save.widgets[0].box.children[0].children[1]; clockNow += 1000; tick(); assert.equal(words(save), "Getting ready for the first step · 0:13"); assert.equal(save.widgets[0].box.children[0].children[1], show);        // the button stays the same one
show.onclick(); assert.equal(app.shown, far);
message(1, .5, [0, 0, 9], null, { node: "30" }); assert.equal(far.widgets.length, 1); assert.match(words(save), /^Step 1 of 8/);
send("executing", "31"); assert.equal(far.widgets.length + save.widgets.length, 0);
far.pos = [100, 0]; send("executing", "30"); clockNow += 5000; tick(); assert.equal(far.widgets.length, 1); assert.equal(save.widgets.length, 0); send("execution_interrupted", {}); assert.equal(far.widgets.length, 0);       // on the screen: once is enough
console.log("ok");
