// A node of ours that somebody added to a workflow by hand says what is not connected yet, and opens the example that shows it at work.
// 'Scenes' also connects itself with one click: without its outputs, what one writes in it never reaches the model.
import { app } from "../../scripts/app.js";
import { above, here, linked, record } from "./graph.js";
import { notice } from "./messages.js";
import { Row } from "./row.js";
import { read } from "./shots.js";
import { openExample } from "./templates.js";
import { say } from "./words.js";

const OUT = ["prompt", "latent", "seed", "scene"], SAMPLERS = ["MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced"], SAVER = "MAGI2HomeSaveScene", PASSES = ["MAGI2HomeTimeEstimate", "Reroute"];
const rows = new Map();                                              // node -> its line
/** Where our other nodes are shown at work. The first ones, from 'Load Model' to 'Decode', come with every example. */
export const EXAMPLES = {
  MAGI2HomeBridge: "bridge", MAGI2HomeCameraMove: "camera_move", MAGI2HomeChangeSeconds: "change_seconds", MAGI2HomeChangeShape: "change_shape", MAGI2HomeChoosePicture: "choose_picture",
  MAGI2HomeCompareClips: "compare", MAGI2HomeContinue: "continue_lora_8_steps", MAGI2HomeCutClip: "cut", MAGI2HomeEncodeReferences: "references", MAGI2HomeForKSampler: "ksampler", MAGI2HomeGeneration: "generations",
  MAGI2HomeIdea: "idea", MAGI2HomeImprove: "improve", MAGI2HomeJoinClips: "join", MAGI2HomeMixSound: "mix_sound", MAGI2HomeQuality: "quality", MAGI2HomeReferences: "references", MAGI2HomeRefiner: "refiner",
  MAGI2HomeRunTogether: "generations", MAGI2HomeSaveScene: "scenes", MAGI2HomeSmallSteps: "small_steps", MAGI2HomeTalk: "talk", MAGI2HomeTextEncodeSeveral: "several_prompts",
  MAGI2HomeTryValues: "try_values", MAGI2HomeVariation: "variations",
};
const WAIT = 6000;                                                   // ms: somebody who knows the node has connected it by then
const since = new WeakMap();                                         // node -> [what is open, since when]

const at = (list, name) => list?.findIndex(x => x.name === name) ?? -1, widget = (node, name) => node.widgets?.find(w => w.name === name), on = node => (node?.mode ?? 0) === 0;
/** Where an input comes from: { node, slot } or null */
function from(node, name) {
  const id = node.inputs?.[at(node.inputs, name)]?.link, link = id == null ? null : node.graph.getLink?.(id) ?? node.graph.links?.[id], origin = link && node.graph.getNodeById(link.origin_id);
  return origin ? { node: origin, slot: link.origin_slot } : null;
}
export const open = node => OUT.filter(name => !node.outputs?.[at(node.outputs, name)]?.links?.length);

/** The sampler, the prompt in front of it and the node that decodes its clip: the one that 'Scenes' already leads to, else the nearest. */
function around(node) {
  const { nodes } = node.graph, some = (...types) => nodes.filter(n => types.includes(n.comfyClass) && on(n)), far = n => Math.hypot(n.pos[0] - node.pos[0], n.pos[1] - node.pos[1]);
  for (const sampler of some(...SAMPLERS).sort((a, b) => above(b).includes(node) - above(a).includes(node) || far(a) - far(b))) {
    const text = above(sampler).find(n => on(n) && n.comfyClass === "MAGI2HomeTextEncode"), decode = some("MAGI2HomeDecode").find(n => above(n).includes(sampler));
    if (text && decode) return { sampler, text, decode };
  }
}

/** The input that takes the latent: that of the sampler, or of a node in front of it that only passes it on. was: the node that gave it so far */
function door(node, name = "latent_image", seen = new Set()) {
  if (seen.has(node)) return { node, name, was: null };
  seen.add(node);
  const was = from(node, name)?.node, next = PASSES.includes(was?.comfyClass ?? was?.type) && was.inputs.find(i => was.type === "Reroute" || String(i.type).includes("LATENT"));
  return next ? door(was, next.name, seen) : { node, name, was };
}

function join(a, out, b, name) {
  const slot = at(a.outputs, out), to = at(b.inputs, name);
  if (slot >= 0 && to >= 0 && from(b, name)?.node !== a) a.connect(slot, b, to);
}

/** Free room for a node, from this place downwards. */
function room(graph, [x, y], [w, h]) {
  for (let i = 0; i < 100; i++) {
    const hit = graph.nodes.find(n => x < n.pos[0] + n.size[0] + 20 && n.pos[0] < x + w + 20 && y - 60 < n.pos[1] + n.size[1] && n.pos[1] - 60 < y + h);
    if (!hit) break;
    y = hit.pos[1] + hit.size[1] + 80;
  }
  return [x, y];
}

export function connect(node) {
  const found = around(node);
  if (!found) return;
  const { sampler, text, decode } = found, { graph } = node, set = (name, value) => { const w = widget(node, name); if (w && value !== undefined) { w.value = value; w.callback?.(value, app.canvas, node); } };
  record();
  const to = door(sampler), { was } = to, before = from(text, "prompt"), written = String(widget(text, "prompt")?.value ?? "");
  if (was && was !== node) {                                         // what was chosen there stays
    for (const name of ["width", "height", "fps"]) if (!linked(was, name)) set(name, widget(was, name)?.value);
    for (const name of ["first_frame", "guide_audio"]) if (on(from(was, name)?.node) && from(was, name) && !linked(node, name)) { const it = from(was, name); it.node.connect(it.slot, node, at(node.inputs, name)); }
  }
  if (!linked(node, "scenes")) {                                     // the prompt so far becomes the first scene, unless it tells a whole film
    if (before && before.node !== node && on(before.node)) before.node.connect(before.slot, node, at(node.inputs, "scenes"));
    else if (!before && !String(widget(node, "scenes").value ?? "").trim() && !(read(written)?.shots.length > 1)) set("scenes", written.trim());
  }
  let saver = graph.nodes.find(n => on(n) && n.comfyClass === SAVER && (from(n, "scene")?.node ?? node) === node);
  if (!saver) {
    saver = globalThis.LiteGraph.createNode(SAVER);
    saver.pos = room(graph, [decode.pos[0] + decode.size[0] + 60, decode.pos[1]], saver.size);
    graph.add(saver);
  }
  join(node, "prompt", text, "prompt"); join(node, "latent", to.node, to.name); join(node, "seed", sampler, sampler.inputs.some(i => i.name === "noise_seed") ? "noise_seed" : "seed"); join(node, "scene", saver, "scene");
  join(decode, "images", saver, "images"); join(decode, "audio", saver, "audio"); join(sampler, "latent", saver, "samples");
  const vae = from(decode, "vae");
  if (vae && !linked(node, "vae")) vae.node.connect(vae.slot, node, at(node.inputs, "vae"));
  for (const n of graph.nodes) for (const { name, type } of n.inputs ?? [])                         // 'Save Video' then gets the film so far, not a scene with the second before it
    if (type === "VIDEO" && from(n, name)?.node.type === "CreateVideo" && above(n).includes(decode)) join(saver, "video", n, name);
  graph.setDirtyCanvas?.(true, true);
  record();
  notice(say("Connected. Each Run now makes one scene."), "success");
}

export function look(node, row) {
  const some = on(node) ? open(node) : [];
  if (!some.length) return row.say(null);
  row.say(say`Not connected yet: ${some.join(", ")}`,
    ...around(node) ? [[say("Connect"), () => connect(node), say("Connects the prompt, the sampler and 'Save Scene'. Ctrl+Z takes it back.")]] : [],
    [say("Open the example"), () => openExample("scenes"), say("A finished workflow with three scenes, in a new tab")]);
}

/** The inputs that a node cannot do without and that nothing leads to. If there are none, its outputs, as long as none is used. */
export function missing({ inputs = [], outputs = [], constructor }) {
  const names = list => list.map(x => x.localized_name || x.name), grown = i => inputs.some(j => j.link != null && j.name.startsWith(i.name + "."));          // "refs" itself is never linked, "refs.ref_1" is
  const needed = inputs.filter(i => i.link == null && !i.widget && i.shape !== 7 && !grown(i));          // 7: the ring of an input that may stay open
  return needed.length ? names(needed) : constructor.nodeData?.output_node || outputs.some(o => o.links?.length) ? [] : names(outputs);
}

function show(node, row, now = Date.now()) {
  const some = on(node) ? missing(node) : [], words = some.join(", "), was = since.get(node);
  if (!some.length) { since.delete(node); return row.say(null); }
  if (was?.[0] !== words) since.set(node, [words, now]);
  if (row.words ? !row.widget : now - since.get(node)[1] < WAIT) return;                                   // closed with its x, or somebody is still connecting
  row.say(say`Not connected yet: ${words}`, [say("Open the example"), () => openExample(EXAMPLES[node.comfyClass]), say("A finished workflow with this node, in a new tab")]);
}

app.registerExtension({
  name: "MAGI2Home.Connect",
  setup() { setInterval(() => { if (!document.hidden && !app.configuringGraph) for (const [node, row] of here(rows)) (node.comfyClass in EXAMPLES ? show : look)(node, row); }, 700); },
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeScenes" && !(node.comfyClass in EXAMPLES)) return;
    const row = new Row(node, "magi2_connect"), { onAdded, onRemoved } = node;
    rows.set(node, row);
    node.onAdded = function () { rows.set(node, row); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { rows.delete(node); return onRemoved?.apply(this, arguments); };
  },
});
