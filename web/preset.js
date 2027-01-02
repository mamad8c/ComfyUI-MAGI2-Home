// 'Choose Quality': the menu says how long the clip takes with Fast, Good and Best, and a line under it says what the choice sets. engine/preset.py knows the choices.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { read, workflow } from "./estimate.js";
import { spoken } from "./panel.js";
import { Panel, el, look } from "./download.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeQuality", items = new Map();                  // node -> { panel, body, asked, answer }
let running = false, waiting = false;

/** The id of a node as the server knows it, with the subgraphs around it. */
function pathOf(node, graph = workflow(), up = []) {
  for (const n of graph?.nodes ?? []) {
    if (n === node) return [...up, n.id].join(":");
    const deeper = n.subgraph?.nodes && pathOf(node, n.subgraph, [...up, n.id]);
    if (deeper) return deeper;
  }
}

const menu = node => node.widgets?.find(w => w.name === "quality");
const takes = c => !c || c.assumed ? "" : c.fits ? spoken(c, 1) : /does not fit/.test(c.why) ? say("does not fit") : "";

/** The same menu on the blocks (subgraphs) around the node, if it is shown there. */
function outside(node, name = "quality", graph = workflow()) {
  const found = [];
  for (const block of graph?.nodes ?? []) {
    if (!block.subgraph) continue;
    found.push(...outside(node, name, block.subgraph));
    if (block.subgraph !== node.graph) continue;
    block.subgraph.inputs.forEach((slot, k) => {
      const shown = slot.linkIds?.some(id => {
        const link = block.subgraph.links.get(id);
        return String(link?.target_id) === String(node.id) && node.inputs[link.target_slot]?.widget?.name === name;
      }), widget = shown && block.widgets?.find(w => w.name === (block.inputs[k]?.widget?.name ?? slot.name));
      if (widget) found.push(widget);
    });
  }
  return found;
}

function draw(node, item) {
  const a = item.answer ?? {}, widget = menu(node), times = a.choices ?? {}, now = times[a.chosen];                 // chosen: in a block, the choice outside counts
  for (const { options } of [widget, ...outside(node)]) if (options) options.getOptionLabel = v => takes(times[v]) ? `${v}, ${takes(times[v])}` : String(v ?? "");
  const line = (text, bad) => text ? el("p", { className: bad ? "bad" : "soft", textContent: text }) : null;
  item.panel.show([
    line(a.says ?? say("Fast, Good or Best")),
    a.lora ? line(say("The LoRA is missing. Press Download in 'Load Model'."), true) : null,
    now && !now.fits ? line(say.heard(now.why), /does not fit/.test(now.why)) : null,
    line(a.advice),
    a.error ? line(a.error) : a.says && !a.sampler ? line(say("Connect the sampler to see the times.")) : null,
  ]);
  node.setDirtyCanvas?.(true, true);
}

/** Asks after two equal readings of the workflow, and every 20 seconds because free memory changes too. */
async function ask() {
  if (document.hidden || running || waiting || app.configuringGraph) return;
  for (const [node, item] of items) {
    if (!node.graph || !pathOf(node)) continue;                       // of a workflow that is closed
    let body;
    try { body = JSON.stringify({ graph: read(workflow(), null, true).graph, me: pathOf(node) }); } catch { continue; }                // the workflow is just changing
    if (body !== item.seen) { item.seen = body; continue; }
    if (body === item.body && Date.now() - item.asked < 20000) continue;
    waiting = true;
    try {
      const r = await api.fetchApi("/magi2_home/quality", { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: AbortSignal.timeout(30000) });
      const answer = await r.json();
      Object.assign(item, { body, asked: Date.now(), answer });
      draw(node, item);
    } catch {
      Object.assign(item, { body, asked: Date.now() });
    } finally { waiting = false; }
    break;
  }
}

app.registerExtension({
  name: "MAGI2Home.Quality",
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const item = { panel: new Panel(node, "magi2_quality") }, { onAdded, onRemoved } = node, widget = menu(node), { callback } = widget ?? {};
    item.panel.root.style.cssText = "border:0;padding:2px 4px;gap:4px";
    items.set(node, item);
    node.onAdded = function () { items.set(node, item); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { items.delete(node); return onRemoved?.apply(this, arguments); };
    if (widget) widget.callback = function () { const result = callback?.apply(this, arguments); look(); return result; };             // 'Load Model' offers the LoRA if it is needed
    draw(node, item);
  },
  setup() {
    setInterval(ask, 500);
    for (const name of ["execution_start", "execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(name, () => { running = name === "execution_start"; });
    api.addEventListener("status", ({ detail }) => { if (detail?.exec_info?.queue_remaining === 0) running = false; });       // a run that ended with ComfyUI itself never says so
  },
});
