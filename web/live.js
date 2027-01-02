// While a clip runs, one line in the sampler: "Getting ready for the first step · 0:12", then "Step 3 of 8 · 2:40 left". Opened, it shows what the step waits for: the SSD, copying, or the card's own work. engine/live.py measures it.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { clock, timeLeft } from "./finished.js";
import { find, inView, root } from "./graph.js";
import { Row } from "./row.js";
import { say } from "./words.js";

const STYLE = `
.m2l { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 18%, transparent); --rest: color-mix(in srgb, var(--ink) 50%, transparent);
  box-sizing: border-box; width: 100%; color: var(--ink); font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; }
.m2l summary { cursor: pointer; min-height: 24px; display: flex; align-items: center; gap: 6px; }
.m2l summary::before { content: ""; border: 4px solid transparent; border-left-color: var(--soft); border-right-width: 0; flex: none; }
.m2l[open] > summary::before { transform: rotate(90deg); }
.m2l summary:focus-visible, .m2l button:focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }
.m2l p { margin: 4px 0 0; } .m2l p:empty { display: none; }
.m2l .soft { color: var(--soft); }
.m2l .lane { display: grid; grid-template-columns: 72px 1fr 48px; align-items: center; gap: 8px; }
.m2l .lane span:last-child { text-align: right; }
.m2l .lane div { height: 8px; border-radius: 3px; background: var(--line); overflow: hidden; }
.m2l .lane i { display: block; height: 100%; background: var(--rest); }
.m2l .lane.slow i { background: var(--primary-background, #0b8ce9); }
.m2l .foot { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 4px; }
.m2l button { font: inherit; color: var(--ink); background: var(--comfy-input-bg, #222); border: 1px solid var(--line); border-radius: 4px; padding: 3px 10px; cursor: pointer; }
`;
const OPEN = "MAGI2Home.LiveOpen";
const LANES = [say("SSD"), say("Copying"), say("Card")], LANE = { ssd: 0, first: 0, ram_gb: 0, copy: 1 };
const WAITS = { ssd: say("waits for the SSD"), copy: say("waits for copying") };
const WHY = {
  ssd: say("The SSD is the slow part: more RAM would help."),
  first: say("The SSD is the slow part. The next steps read less."),
  ram_gb: say("The SSD is the slow part: a higher ram_gb in 'Load Model' would help."),
  copy: say("Copying from RAM to the card is the slow part: a faster PCIe slot would help."),
};
const PLAIN = {                                                      // for Discord, always in English
  ssd: "The SSD is the slow part: more RAM would help.", first: "The SSD is the slow part. The next steps read less.",
  ram_gb: "The SSD is the slow part: a higher ram_gb in 'Load Model' would help.", copy: "Copying from RAM to the card is the slow part: a faster PCIe slot would help.",
};

const el = (tag, props = {}, ...inside) => { const e = Object.assign(document.createElement(tag), props); e.append(...inside); return e; };
const number = x => typeof x === "number" && Number.isFinite(x) && x >= 0, sum = list => list.reduce((a, b) => a + b, 0);
const gb = ([used, all]) => `${used < 10 ? used.toFixed(1) : Math.round(used)} / ${Math.round(all)} GB`;
const rows = new WeakMap();
let live = null, home = null, timer = null;                          // live: { node, now, last, steps }: the newest message, the last finished step, all finished ones

/** The step whose bars are shown: a step that has only begun says little, so the one before it stays a moment longer. */
export const shown = ({ now, last }) => last && now.part < .15 ? last : now;

/** What "Copy" takes: no names, no folders, no prompt. */
export function plain({ now, steps }, left) {
  const line = s => [String(s.step).padStart(4), ...[...s.seconds, ...number(s.ssd) ? [s.ssd] : []].map(x => x.toFixed(1).padStart(8))].join("");
  const rest = now.part < 1 ? [`${line(now)}   (so far)`] : [], why = PLAIN[shown({ now, last: steps.at(-1) }).slow];
  return ["```", `MAGI-2 Home, ${now.passes ? "pass" : "step"} ${now.step} of ${now.steps}${left == null ? "" : `, ${clock(left)} left`}`, "Seconds that the card waited for the SSD, waited for copies, and computed:",
    "step     SSD copying    card" + ([...steps, now].some(s => number(s.ssd)) ? "    SSD in GB/s" : ""), ...steps.map(line), ...rest, `Card memory used: ${gb(now.card_gb)}. RAM used: ${gb(now.ram_gb)}.`, ...why ? [why] : [], "```"].join("\n");
}

async function copy(button) {
  if (!live) return;
  const text = plain(live, timeLeft());
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = say("Copied");
    setTimeout(() => (button.textContent = say("Copy")), 2000);
  } catch {                                                          // a page over http from another PC
    window.prompt(say("Select and copy this summary"), text);
  }
}

function make(node) {
  const row = new Row(node, "magi2_live"), v = { row };
  v.line = el("span");
  v.head = el("p", { className: "soft" });
  v.lanes = LANES.map(name => { const bar = el("i"), seconds = el("span"), e = el("div", { className: "lane" }, el("span", { textContent: name }), el("div", {}, bar), seconds); return { e, bar, seconds }; });
  v.why = el("p");
  v.memory = el("span", { className: "soft" });
  v.copy = el("button", { type: "button", textContent: say("Copy"), title: say("Copies these numbers as text. Nothing is posted."), onclick: () => copy(v.copy) });
  let open = false;
  try { open = localStorage.getItem(OPEN) === "1"; } catch { /* folded, then */ }
  v.box = el("details", { className: "m2l", open }, el("style", { textContent: STYLE }), el("summary", {}, v.line), v.head, ...v.lanes.map(l => l.e), v.why, el("div", { className: "foot" }, v.memory, v.copy));
  v.box.addEventListener("toggle", () => {
    try { localStorage.setItem(OPEN, v.box.open ? "1" : "0"); } catch { /* folded again next time */ }
    draw();
    row.fit();
  });
  row.box.replaceChildren(v.box);
  return v;
}

/** The view in the node that stands for this run now. Null while another workflow is open. */
function view() {
  if (!live || home != null && root()?.id !== home) return null;
  const node = find(live.node);
  if (!node || !node.subgraph && !/MAGI2|Sampler/i.test(node.comfyClass ?? node.type ?? "")) return null;
  if (!rows.has(node)) rows.set(node, make(node));
  const v = rows.get(node);
  if (!v.row.widget) v.row.show(true);
  return v;
}

const write = (e, text) => { if (e.textContent !== text) e.textContent = text; };
function draw() {
  const v = document.hidden ? null : view();
  if (!v) return;
  const { now } = live, at = shown(live), left = timeLeft(), whole = sum(at.seconds) || 1;
  const step = now.passes ? say`Pass ${now.step} of ${now.steps}` : say`Step ${now.step} of ${now.steps}`;
  write(v.line, [now.clips && say.heard(now.clips), step, left != null && say`${clock(left)} left`, at.slow && WAITS[at.slow === "copy" ? "copy" : "ssd"]].filter(Boolean).join(" · "));
  tell(find(live.node), v.line.textContent);
  if (!v.box.open) return;
  write(v.head, at.part < 1 ? say`Step ${at.step}, so far:` : say`Step ${at.step}, ${Math.round(whole)} s:`);
  v.lanes.forEach((lane, i) => {
    lane.bar.style.width = `${(100 * at.seconds[i] / whole).toFixed(1)}%`;
    lane.e.className = LANE[at.slow] === i ? "lane slow" : "lane";
    write(lane.seconds, say`${at.seconds[i] < 9.95 ? at.seconds[i].toFixed(1) : Math.round(at.seconds[i])} s`);
  });
  write(v.why, WHY[at.slow] ?? "");
  write(v.memory, `${say("Card")} ${gb(now.card_gb)} · RAM ${gb(now.ram_gb)}${number(at.ssd) ? ` · SSD ${at.ssd.toFixed(1)} GB/s` : ""}`);
}

const BEFORE = [                                                     // nodes that work for a while before they have a step to show
  [/^MAGI2Home(K?Sampler|KSamplerAdvanced|Generation\w*|RunTogether|Refiner)$/, time => say`Getting ready for the first step · ${time}`],
  [/^MAGI2HomeTextEncode$/, time => say`Reading the prompt · ${time}`],
  [/^MAGI2HomeIdea$/, time => say`Writing the prompt · ${time}`],
];
const early = new WeakMap(), SAVES = /^(SaveVideo|VHS_VideoCombine|MAGI2HomeSave\w*)$/;
let waiting = null, afar = null;                                                  // { id, says, since, timer }
function arrived() {
  if (!waiting) return;
  clearInterval(waiting.timer);
  early.get(find(waiting.id))?.say();
  waiting = null;
}
/** The node that saves what this one makes. */
function saving(node) {
  const seen = new Set([node]), { graph } = node;
  for (const at of seen) for (const id of (at.outputs ?? []).flatMap(o => o.links ?? [])) {
    const next = graph.getNodeById?.((graph.getLink?.(id) ?? graph.links?.[id])?.target_id);
    if (SAVES.test(next?.comfyClass ?? next?.type ?? "")) return next;
    if (next) seen.add(next);
  }
}
/** In most examples the sampler stands to the right of a small window. Then the node where the video will appear says how far it is, for the whole run. */
function tell(node, text) {
  if (!afar || afar.from !== node.id || afar.graph !== node.graph) {
    away();
    const to = inView(node) ? null : saving(node);
    afar = { from: node.id, graph: node.graph, row: to && new Row(to, "magi2_afar", true) };
  }
  afar.row?.say(text, [say("Show me"), () => app.canvas.centerOnNode?.(find(live?.node ?? waiting?.id ?? node.id) ?? node), say("Goes to the sampler.")]);
}
function away() {
  afar?.row?.say();
  afar = null;
}
/** The first clip reads tens of GB before its first step: a line that counts shows that something happens. */
function begun(id) {
  arrived();
  const inner = id != null && find(id, false), says = BEFORE.find(([what]) => what.test(inner?.comfyClass ?? ""))?.[1];
  if (!says || home != null && root()?.id !== home) return;
  waiting = { id, says, since: Date.now() };
  waiting.timer = setInterval(safe(() => {
    const seconds = (Date.now() - waiting.since) / 1000, node = seconds >= 2 && root()?.id === home && find(waiting.id);              // what is ready at once needs no line
    if (!node) return;
    if (!early.has(node)) early.set(node, new Row(node, "magi2_early", true, "write"));       // in 'Idea' under its button
    const text = says(clock(seconds));
    early.get(node).say(text);
    if (says === BEFORE[0][1]) tell(node, text);
  }), 1000);
}

function hear(said) {
  if (said?.node == null || said.seconds?.length !== 3 || ![...said.seconds, ...said.card_gb, ...said.ram_gb, said.part, said.step, said.steps].every(number)) return;
  arrived();
  if (live?.node !== said.node) end();
  if (!live || said.step < live.now.step) live = { node: said.node, last: null, steps: [] };                // the next clips begin at step 1 again
  live.now = said;
  if (said.part >= 1) { live.last = said; live.steps = [...live.steps.filter(s => s.step < said.step), said]; }        // a step that was computed again counts once
  timer ??= setInterval(safe(draw), 1000);
  draw();
}

function end() {
  if (!live) return;
  const v = rows.get(find(live.node));
  live = null;
  clearInterval(timer);
  timer = null;
  if (v?.row.widget) v.row.show(false);
}

const safe = f => (...all) => { try { f(...all); } catch (e) { console.warn("MAGI-2 Home: the line about the steps does not work here.", e); } };      // must never disturb a run

app.registerExtension({
  name: "MAGI2Home.Live",
  setup() {
    const on = (name, then) => api.addEventListener(name, safe(({ detail }) => then(detail)));
    on("execution_start", () => { arrived(); end(); away(); home = root()?.id ?? null; });
    on("magi2_home_live", hear);
    on("executing", id => { if (afar && String(id) !== String(live?.node ?? waiting?.id)) away(); begun(id); if (live && String(id) !== live.node) end(); });
    for (const name of ["execution_success", "execution_error", "execution_interrupted"]) on(name, () => { arrived(); end(); away(); });
  },
  afterConfigureGraph: safe(() => live && draw()),                   // back from another workflow: its nodes are new ones
});
