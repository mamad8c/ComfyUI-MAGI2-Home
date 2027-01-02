// Under a node that stopped: what is wrong in one sentence, and buttons that do what the message advises. The list of all messages: docs/troubleshooting.md.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { above, all, change, find, linked, record, root } from "./graph.js";
import { clear as closeNotices, notice } from "./messages.js";
import { Row } from "./row.js";
import { say } from "./words.js";

const HELP = "https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/troubleshooting.md", VAE = "wan2.2_vae.safetensors";
const UNDO = say("Ctrl+Z undoes it.");                                       // of the buttons that repair something: Run is what comes next
const rows = new Map();
let report = null;                                                   // the block for a report on GitHub, comes just before its error: engine/trouble.py

const run = () => app.queuePrompt(0, 1);
const own = (node, name) => linked(node, name) ? null : node.widgets?.find(w => w.name === name);
const near = (node, ...names) => above(node).find(n => names.every(name => own(n, name)));
const to16 = n => Math.max(16, Math.round(n / 16) * 16);
const show = node => {
  app.canvas.centerOnNode?.(node);
  setTimeout(() => { app.canvas.deselectAll?.(); app.canvas.select?.(node); });                   // after the click, which selects the node of the button
};
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {                                                          // a page over http from another PC may not use the clipboard this way
    const area = Object.assign(document.createElement("textarea"), { value: text });
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  app.extensionManager?.toast?.add({ severity: "success", summary: "MAGI-2 Home", detail: say("The report is copied. Paste it into an issue on GitHub."), life: 5000 });
}
const loader = () => root().nodes.find(n => n.comfyClass === "MAGI2HomeLoadModel") ?? all(root()).find(n => n.comfyClass === "MAGI2HomeLoadModel");

function size(node, width, height) {
  const at = near(node, "width", "height");
  return at && [say`Set ${`${width}×${height}`}`, () => change(at, [own(at, "width"), width], [own(at, "height"), height]), UNDO];
}
function seconds(node, s) {
  const at = s > 0 && near(node, "seconds");
  return at && [say`Set ${say`${s} s`}`, () => change(at, [own(at, "seconds"), s]), UNDO];
}
function smaller(node) {                                             // the message names no size that fits
  const at = near(node, "width", "height"), [w, h] = at ? [own(at, "width").value, own(at, "height").value] : [];
  return w * h > 640 * 368 && size(node, to16(w * .9), to16(h * .9));
}
function vae(node, own = false) {                                     // own: the node itself has an open vae. Connects 'Load VAE', and makes one if there is none
  const to = own ? node : above(node).find(n => n.comfyClass?.startsWith("MAGI2Home") && ["first_frame", "last_frame"].some(x => linked(n, x)) && n.inputs.some(i => i.name === "vae" && i.link == null));
  return to && [say("Connect Load VAE"), () => {
    record();
    let from = to.graph.nodes.find(n => n.type === "VAELoader" && n.mode === 0);
    if (!from) {
      from = globalThis.LiteGraph.createNode("VAELoader");
      from.pos = [to.pos[0], to.pos[1] + to.size[1] + 60];
      to.graph.add(from);
      const w = from.widgets?.[0];
      if (w) w.value = w.options?.values?.find?.(v => v.endsWith(VAE)) ?? VAE;
    }
    from.connect(0, to, to.inputs.findIndex(i => i.name === "vae"));
    record();
  }, UNDO];
}
async function decodeAgain(id, file) {                               // in a new tab: this workflow from the decoding on, with the saved clip in place of the sampler
  await app.loadGraphData(JSON.parse(JSON.stringify(root().serialize())), true, true, say("Decode again"));
  const to = root().getNodeById(id);
  const from = globalThis.LiteGraph.createNode("MAGI2HomeLoadLatent"), w = from.widgets[0];
  from.pos = [to.pos[0], to.pos[1] + to.size[1] + 60];
  to.graph.add(from);
  if (Array.isArray(w.options?.values) && !w.options.values.includes(file)) w.options.values.unshift(file);
  w.value = file;
  from.connect(0, to, to.inputs.findIndex(i => i.name === "samples"));
  const after = new Set([to]), { graph } = to;
  for (const at of after) for (const l of (at.outputs ?? []).flatMap(o => o.links ?? [])) {
    const next = graph.getNodeById((graph.getLink?.(l) ?? graph.links[l])?.target_id);
    if (next) after.add(next);
  }
  const keep = new Set([...after].flatMap(above));                   // the sampler has other outputs, such as its report: they would compute the clip again
  for (const n of [...graph.nodes]) if (!keep.has(n)) graph.remove(n);
  show(to);
}

/** Each: the message, what to say, and the buttons. A button that does not fit this workflow is left out. */
export const CASES = [
  [/ran out of memory in step (\d+)(?:.*?up to ([\d.]+) s should fit)?(?:.*?up to (\d+) x (\d+) should fit)?/s, m => say`The card ran out of memory in step ${m[1]}.`, (node, m) => [seconds(node, Number(m[2])), m[3] ? size(node, Number(m[3]), Number(m[4])) : smaller(node), [say("Run again"), run, say("If another program used the card and is closed now.")]]],
  [/(?:([\d.]+) GB of RAM.*?)?Lower 'ram_gb' in 'Load Model'/s, () => say("The system did not give so much RAM."), (node, m) => {
    const at = loader(), w = at && own(at, "ram_gb"), less = w && (w.value ? Math.floor(w.value / 2) : m[1] < 24 ? Math.floor(m[1] / 2) : 16);       // 0: auto. A smaller PC: half of what its system refused
    return [less > 0 && [say`Set ${`ram_gb ${less}`}`, () => change(at, [w, less]), UNDO], [say("Run again"), run, say("Close other programs first.")]];
  }],
  [/needs an NVIDIA card/, () => say("ComfyUI finds no NVIDIA card."), () => [[say("Without a card"), () => window.open(HELP.replace("troubleshooting", "without-a-card"), "_blank", "noopener"), say("Rent one by the hour")]]],
  [/must be multiples of 16, not (\d+) x (\d+)/, () => say("Width and height must be multiples of 16."), (node, m) => [size(node, to16(m[1]), to16(m[2]))]],
  [/ is (\d+) x (\d+), but the clip is .*Both must have the same size/, m => say`The picture is ${`${m[1]}×${m[2]}`}, the clip is not.`, (node, m) => [size(node, Number(m[1]), Number(m[2]))]],
  [/needs a VAE: add 'Load VAE'/, () => say("The picture needs a VAE."), node => [vae(node)]],
  [/This VAE does not fit MAGI-2/, () => say("This VAE does not fit."), node => {
    const w = above(node).find(n => n.type === "VAELoader")?.widgets?.[0], right = w?.options?.values?.find?.(v => v.endsWith(VAE));
    return [right && [say`Choose ${VAE}`, () => change(node, [w, right]), UNDO]];
  }],
  [/too short for a first and a last frame/, () => say("The clip is too short for a first and a last frame."), node => [seconds(node, 5)]],
  [/The clip is not lost\. It was saved as (.+?)\. To decode it later/, () => say("Decoding failed. The clip is saved."), (node, m) => [root().nodes.includes(node) && node.comfyClass === "MAGI2HomeDecode" && [say("Decode it again"), () => decodeAgain(node.id, m[1].split(/[\\/]/).at(-1)), say("In a new tab, without computing the clip again.")]]],
  [/Press ComfyUI's 'Unload Models'/, () => say("The weights file changed."), () => [[say("Unload and run again"), async () => {
    await api.fetchApi("/free", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ unload_models: true, free_memory: true }) });
    run();
  }]]],
  [/^(?!The (?:refiner|text encoder)).*gave values that are not numbers/, () => say("The clip broke: the model gave values that are not numbers. With a LoRA, lower its strength. Without one, undo any overclocking and restart ComfyUI."), node => {
    const at = near(node, "strength_model"), w = at && own(at, "strength_model"), less = w && Math.round(w.value * 75) / 100;
    return [w?.value > .1 && [say`Set the LoRA's strength to ${less}`, () => change(at, [w, less]), UNDO], [say("Run again"), run]];
  }],
  [/Set trunk to auto in/, () => say("The trunk file can't be used."), () => {
    const at = loader(), w = at && own(at, "trunk");
    return [w && [say("Set trunk to auto"), () => change(at, [w, "auto"]), UNDO]];
  }],
  [/is incomplete: [\d.]+ of [\d.]+ GB/, () => say("A file is missing or incomplete."), () => [loader() && [say("Go to Load Model"), () => show(loader()), say("Download is there.")]]],
  [/Press Download in 'MAGI-2 Home (Small Steps|Refiner|Load LoRA)'/, () => say("A file is missing. Press Download in this node."), () => []],
  [/Press Download/, () => say("A file is missing or incomplete."), () => [loader() && [say("Go to Load Model"), () => show(loader()), say("Download is there.")]]],
];

/** What the line says for this message: [text, ...buttons] */
export function advice(node, message, block = null) {
  for (const [what, says, buttons] of CASES) {
    const m = message.match(what);
    if (m) return [says(m), ...buttons(node, m).filter(Boolean)];
  }
  const line = message.trim().split("\n")[0], short = line === message.trim() && line.length <= 230;            // then what to do stands there too, not behind a button
  const sentence = short ? line : line.match(/^.{12,}?[.:!?](?=\s)/)?.[0].replace(/:$/, ".") ?? line, whole = block && [say("Copy report"), () => copy(block), say("For an issue on GitHub. Without prompt, names and folders.")];
  const more = sentence !== message.trim() && [say("Whole message"), node => offer(node, [message.trim(), [say("Run again"), run], ...whole ? [whole] : []])];
  return [!short && sentence.length > 110 ? sentence.slice(0, 108).replace(/\s+\S*$/, "") + " …" : sentence, [say("Run again"), run], ...more ? [more] : [], ...whole ? [whole] : []];
}

function offer(node, [text, ...buttons]) {
  if (node.flags?.collapsed) node.collapse?.();                      // a folded node shows no lines
  if (!rows.has(node)) rows.set(node, new Row(node, "magi2_what_now"));
  const row = rows.get(node);
  if (node.graph === app.canvas?.graph) app.canvas?.bringToFront?.(node);                         // the line grows over the node below
  const next = buttons.map(([name, act, title]) => title !== UNDO ? [name, () => act(node), title] : [name, () => { act(node); row.say(say("Done."), [say("Run"), run]); }, title]);
  row.say(text, ...next, [say("Help"), () => window.open(HELP, "_blank", "noopener"), say("All messages and what to do")]);
}
/** Brings a node into view, unless it is there already or somebody is typing. */
function look(node) {
  const { ds, canvas } = app.canvas, box = canvas?.getBoundingClientRect?.();
  if (!box || /^(TEXTAREA|INPUT)$/.test(document.activeElement?.tagName)) return;
  const x = (node.pos[0] + ds.offset[0]) * ds.scale, y = (node.pos[1] + ds.offset[1]) * ds.scale, right = x + node.size[0] * ds.scale, low = y + node.size[1] * ds.scale;
  if (ds.scale >= .6 && x >= 60 && y >= 60 && right <= box.width && low <= box.height) return;
  ds.scale = Math.min(1, Math.max(ds.scale, .8));
  app.canvas.centerOnNode?.(node);
}
/** Whether every node that this one leads to also works without it. */
function spare(node) {
  const to = (node.outputs ?? []).flatMap(o => o.links ?? []).map(id => node.graph.getLink?.(id) ?? node.graph.links?.[id]).filter(Boolean);
  return to.length > 0 && to.every(l => { const n = node.graph.getNodeById(l.target_id); return n?.constructor?.nodeData?.input?.optional?.[n.inputs?.[l.target_slot]?.name]; });
}
/** Before the start, for one node of the answer: [text, ...buttons], or nothing. */
export function refused(node, found) {
  const file = { LoadVideo: say("Choose a video first."), LoadImage: say("Choose a picture first."), LoadAudio: say("Choose a sound first."), LoadLatent: say("Choose a latent first.") }[found.class_type];
  const listed = node.widgets?.some(w => { const all = w.options?.values; return Array.isArray(all) && all.includes(w.value); });        // chosen, and refused all the same
  const upload = !listed && node.widgets?.find(w => w.type === "button" && w.callback);
  if (file) return [listed ? say("This file is gone, or a link to another folder. ComfyUI doesn't open those: copy the file itself into ComfyUI's input folder.") : file, ...upload ? [[say("Choose a file"), () => { upload.callback(); rows.get(node)?.say(); }]] : [], ...spare(node) ? [[say("Leave it out"), () => { record(); node.mode = 4; node.graph.setDirtyCanvas?.(true, true); record(); }, UNDO]] : []];
  const gone = found.errors.find(x => x.type === "value_not_in_list" && /\.\w{2,12}$/.test(x.extra_info?.received_value));
  if (gone) return [say`${leaf(gone.extra_info.received_value)} is not installed.`, ...loader() ? [[say("Go to Load Model"), () => show(loader()), say("Download is there.")]] : []];
  if (!found.class_type?.startsWith("MAGI2Home")) return null;
  const own = found.errors.find(x => x.type === "custom_validation_failed");
  if (own) return advice(node, own.details.replace(/^\w+ - /, ""));
  const open = found.errors.filter(x => x.type === "required_input_missing").map(x => x.extra_info?.input_name ?? x.details);
  return open.length ? [say`Connect ${open.reduce((a, b) => say`${a} and ${b}`)}.`, ...open.includes("vae") ? [vae(node, true)] : []] : null;
}
/** ComfyUI's own message only says "Load Model rejected the value for experts", also when a file or the card is missing. It names the input by extra_info: there goes the name that stands in the node, and why. */
function reason(node, found, why) {
  for (const x of found.class_type?.startsWith("MAGI2Home") ? found.errors : []) {
    const name = x.type === "custom_validation_failed" && x.extra_info?.input_name;
    if (name) x.extra_info = { ...x.extra_info, input_name: `${node.widgets?.find(w => w.name === name)?.label || name}: ${why.replace(/[.!]$/, "")}` };
  }
}
const CHOSEN = { LoadImage: "image", LoadImageMask: "image", LoadVideo: "file", LoadAudio: "audio" };
/** ComfyUI takes an empty name for its whole input folder, starts, and fails minutes later. With this one it refuses at once, and refused() says what to choose. */
export function unchosen(output) {
  for (const { class_type, inputs } of Object.values(output ?? {})) if (inputs?.[CHOSEN[class_type]] === "") inputs[CHOSEN[class_type]] = "nothing chosen";
}
const MODEL = /\.(safetensors|sft|gguf|pth?|ckpt|bin)$/i, leaf = v => String(v).split(/[\\/]/).at(-1);
/** Somebody else's workflow names its files as they lie on that PC. The same file in another folder is chosen by itself, and a trunk that isn't installed becomes auto: ComfyUI would refuse to start. */
export function settle(output) {
  for (const [id, { class_type, inputs }] of Object.entries(output ?? {})) {
    for (const w of find(id)?.widgets ?? []) {
      const listed = w.options?.values, now = inputs?.[w.name];
      if (!Array.isArray(listed) || typeof now !== "string" || !MODEL.test(now) || listed.includes(now)) continue;
      const same = listed.filter(x => leaf(x) === leaf(now)), to = same.length === 1 ? same[0] : class_type === "MAGI2HomeLoadModel" && w.name === "trunk" ? "auto" : null;
      if (!to) continue;
      inputs[w.name] = w.value = to;
      if (to === "auto") notice(say`trunk: auto instead of ${leaf(now)}, which is not installed.`, "warn");
    }
  }
}
/** The same sentence at the edge of the page, for somebody who looks at another place. */
const tell = (node, text, others = 0) => notice(others ? say`${text} And ${others} more.` : text, "error", [say("Show me"), () => node.graph === root() && show(node)]);
const clear = () => { closeNotices(); for (const row of rows.values()) row.say(); report = null; };
const quietly = work => (...all) => { try { work(...all); } catch (e) { console.warn("MAGI-2 Home:", e); } };

app.registerExtension({
  name: "MAGI2Home.WhatNow",
  setup() {
    api.addEventListener("magi2home.ask", quietly(({ detail }) => report = detail.block ?? null));
    api.addEventListener("execution_start", () => report = null);    // the line stays while other runs in the queue go on: only a new Run takes it away
    api.addEventListener("execution_error", quietly(({ detail }) => {
      const other = detail.workflow_id && root().id && detail.workflow_id !== root().id;               // a run of another tab
      if (!detail.node_type?.startsWith("MAGI2Home")) return;
      const message = detail.exception_message ?? "", node = !other && find(detail.node_id);
      if (!node) return notice(message.trim());
      const says = advice(node, message, report);
      offer(node, says);
      tell(node, says[0]);
      look(node);
    }));
    const queue = api.queuePrompt;                                   // refused before the start
    api.queuePrompt = async function (number, prompt) {
      quietly(clear)();
      quietly(() => { if (all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"))) { unchosen(prompt?.output); settle(prompt?.output); } })();
      try {
        return await queue.apply(this, arguments);
      } catch (e) {
        quietly(() => {
          if (!all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"))) return;                  // a workflow without us
          const stopped = [];
          for (const [id, found] of Object.entries(e.response?.node_errors ?? {})) {
            const node = find(id), says = node && refused(node, found);
            if (says) { offer(node, says); stopped.push([node, says[0]]); reason(node, found, says[0]); }
          }
          if (stopped.length) { tell(...stopped[0], stopped.length - 1); look(stopped[0][0]); }
        })();
        throw e;
      }
    };
  },
});
