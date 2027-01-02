// 'Try Values': a line under it says which setting gets which values, how many clips that makes and how long they take. try_node.py asks engine/try_values.py.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { read, workflow } from "./estimate.js";
import { time } from "./panel.js";
import { Panel, el } from "./download.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeTryValues", items = new Map();                // node -> { panel, body, asked, answer }
const COPY = /^([\d:]+)~[0-9a-z_~]+$/;                               // the server's copy of a node for one value: 13~1a2b3c4d is node 13 on the page
let running = false, waiting = false;

/** The id of a node as the server knows it, with the subgraphs around it. */
function pathOf(node, graph = workflow(), up = []) {
  for (const n of graph?.nodes ?? []) {
    if (n === node) return [...up, n.id].join(":");
    const deeper = n.subgraph?.nodes && pathOf(node, n.subgraph, [...up, n.id]);
    if (deeper) return deeper;
  }
}

/** A message from the server with the nodes' own ids in place of those of their copies. The same object if there are none. */
export function original(x, deep = 4) {
  if (typeof x === "string") return x.match(COPY)?.[1] ?? x;
  if (!deep || !x || typeof x !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(x))) return x;
  const out = {};
  let changed = false;
  for (const [key, value] of Object.entries(x)) {
    const k = original(key), v = original(value, deep - 1);
    changed ||= k !== key || v !== value;
    if (!(k in out && out[k]?.state === "running")) out[k] = v;      // of several copies, the one that runs
  }
  return changed ? out : x;
}

export function lines(a) {
  if (!a) return [[say("Connect value to any setting.")]];
  if (a.error) return [[a.error, true]];
  if (!a.tries?.length) return [[say("Connect value to any setting.")]];
  const clips = a.clips && (a.clips === 1 ? say("1 clip") : say`${a.clips.toLocaleString("en")} clips`);
  return [
    ...a.tries.filter(t => t.mine).map(t => [`${t.name}: ${t.shown.join(", ")}`]),
    a.clips ? [a.seconds && !a.partly ? `${clips}, ${say`about ${time(a.seconds, true)}`}` : clips] : [say`${a.tries.reduce((n, t) => n * t.count, 1)} results`],
    ...(a.why ? [[say.heard(a.why), /does not fit/.test(a.why)]] : []),
  ];
}

function draw(node, item) {
  item.panel.show(lines(item.answer).map(([text, bad]) => el("p", { className: bad ? "bad" : "soft", textContent: text })));
  node.setDirtyCanvas?.(true, true);
}

/** Asks after two equal readings of the workflow, and every 20 seconds because free memory changes too. */
async function ask() {
  if (document.hidden || running || waiting || app.configuringGraph) return;
  for (const [node, item] of items) {
    if (!node.graph || !pathOf(node)) continue;                       // of a workflow that is closed
    let body;
    try { body = JSON.stringify({ graph: read(workflow()).graph, me: pathOf(node) }); } catch { continue; }                            // the workflow is just changing
    if (body !== item.seen) { item.seen = body; continue; }
    if (body === item.body && Date.now() - item.asked < 20000) continue;
    waiting = true;
    try {
      const r = await api.fetchApi("/magi2_home/try_values", { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: AbortSignal.timeout(60000) });
      Object.assign(item, { answer: await r.json() });
      draw(node, item);
    } catch { /* the node works without the line */ } finally {
      Object.assign(item, { body, asked: Date.now() });
      waiting = false;
    }
    break;
  }
}

app.registerExtension({
  name: "MAGI2Home.TryValues",
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const item = { panel: new Panel(node, "magi2_try") }, { onAdded, onRemoved } = node;
    item.panel.root.style.cssText = "border:0;padding:2px 4px;gap:4px";
    items.set(node, item);
    node.onAdded = function () { items.set(node, item); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { items.delete(node); return onRemoved?.apply(this, arguments); };
    draw(node, item);
  },
  setup() {
    setInterval(ask, 500);
    for (const name of ["execution_start", "execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(name, () => { running = name === "execution_start"; });
    api.addEventListener("status", ({ detail }) => { if (detail?.exec_info?.queue_remaining === 0) running = false; });       // a run that ended with ComfyUI itself never says so
    // progress, pictures and mistakes of a copy appear on the node itself
    const { dispatchCustomEvent, queuePrompt } = api;
    if (dispatchCustomEvent) api.dispatchCustomEvent = function (type, detail, ...more) { return dispatchCustomEvent.call(this, type, original(detail), ...more); };
    if (queuePrompt) api.queuePrompt = async function (...given) {
      try {
        return await queuePrompt.apply(this, given);
      } catch (e) {
        if (e?.response?.node_errors) e.response.node_errors = original(e.response.node_errors);
        throw e;
      }
    };
  },
});
