// A local clipboard action on Preview as Text. Treat even our own reports as untrusted
// text: only bounded numbers and known labels may leave the preview.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

const NUMBER = String.raw`-?\d{1,3}(?:\.\d{1,3})?`, STRENGTH = String.raw`${NUMBER}(?: \(sound ${NUMBER}\)| for the sound)?`;
const PC = new RegExp(String.raw`\. Weights: (1-2-4 bit|4 bit|QTIP 2 bit|QTIP 1\.5 Mix|fixed)\. Attention: (full|mamad|sol|spark|spark adaptive|flash \(exact\)|sageattention [23] \([48]-bit\)|kitchen \(8-bit\)|unknown)\. LoRA: (unknown|off|${STRENGTH}(?:, ${STRENGTH})*)\.$`, "m");

function summary(text) {
  const version = /^ComfyUI-MAGI2-Mamad (\d{1,3}\.\d{1,3}\.\d{1,3})$/m.exec(text);
  const gpu = /^GPU: ((?:(?:RTX|GTX) (?:PRO |A)?\d{3,4}(?: Ti)?(?: SUPER)?(?: Laptop)?|[ABHLT]\d{1,3}S?|unknown)(?: \(\d{1,4}(?:\.\d)? GB\))?)\. Weights: /m.exec(text);
  const pc = PC.exec(text);
  const ram = /^RAM: (\d{1,6}\.\d) GB, (limit of this container|all of this PC)\./m.exec(text);
  const disk = /^SSD: (\d{1,4}\.\d) GB\/s \((set by you|measured)/m.exec(text);
  const size = /(?:^|: |then )(\d{1,5}) x (\d{1,5}), (\d{1,7}) frames computed, at (\d{1,3}(?:\.\d{1,3})?) per second,/m.exec(text);
  const timing = /^Loading: (\d{1,8}\.\d) s\. Steps: (\d{1,8}\.\d) s\.$/m.exec(text);
  const rows = [...text.matchAll(/^ *(\d{1,5}) +([0-8]\.\d\d) +\d{1,5}\.\d GB +(\d{1,8}\.\d) s +(\d{1,8}\.\d) s$/gm)];
  if (rows.length > 10000 || !version || !gpu || !pc || !ram || !disk || !size || !timing || !rows.length || rows.some((row, i) => +row[1] !== i + 1)) return null;
  const bits = rows.map(r => +r[2]), mean = bits.reduce((a, b) => a + b) / bits.length;
  const low = Math.min(...bits), high = Math.max(...bits), wait = rows.reduce((a, r) => a + Number(r[4]), 0);
  const small = [...text.matchAll(/^Small steps: (\d{1,5}(?: to \d{1,5})?) at (\d{1,5}) x (\d{1,5}),/gm)].map(m => `${m[2]}×${m[3]} (step${m[1].includes(" ") ? "s" : ""} ${m[1]})`);
  const clips = /, (\d{1,4}) clips at once$/m.exec(text);
  return [
    `MAGI-2 Mamad ${version[1]} · ${gpu[1]} · ${ram[1]} GB RAM${ram[2].startsWith("limit") ? " limit" : ""} · SSD ${disk[1]} GB/s${disk[2] === "measured" ? "" : " (manual)"}`,
    `${clips ? clips[1] + " clips · " : ""}${[...small, size[1] + "×" + size[2]].join(" → ")} · ${size[3]} frames computed at ${size[4]} fps`,
    `${pc[1]} weights · ${rows.length} step${rows.length > 1 ? "s" : ""} · ${low === high ? low : mean.toFixed(2) + " avg (" + low + "–" + high + ")"} bits · ${pc[2]} attention`,
    `Load ${timing[1]} s · steps ${timing[2]} s (SSD wait ~${wait.toFixed(1)} s)`,
    "LoRA: " + pc[3],
  ].join("\n");
}

function input(node, name) {
  const slot = node?.inputs?.findIndex(i => i.name === name);
  return slot >= 0 ? node.getInputNode?.(slot) : null;
}

// Values are read only after the user ticks the box. Never follow arbitrary text inputs.
function prompts(sampler) {
  const node = input(sampler, sampler?.comfyClass === "MAGI2HomeSampler" ? "text" : "positive");
  const names = node?.comfyClass === "MAGI2HomeTextEncode" ? /^prompt$/ : node?.comfyClass === "MAGI2HomeTextEncodeSeveral" ? /^prompts\.prompt_\d+$/ : null;
  return names ? (node.widgets ?? []).filter(w => names.test(w.name) && !input(node, w.name)) : [];
}

function controls(node) {
  const bar = document.createElement("div"), pick = document.createElement("select"), button = document.createElement("button");
  const which = document.createElement("select");
  which.setAttribute("aria-label", say("Which current prompt to include"));
  const include = document.createElement("input"), label = document.createElement("label"), status = document.createElement("span");
  bar.style.cssText = "display:flex;align-items:center;gap:6px;flex-wrap:wrap;font:12px system-ui;color:var(--input-text,#ddd)";
  button.type = "button";
  button.textContent = say("Copy for Discord");
  button.style.cssText = "padding:4px 10px;border:1px solid var(--border-color,#555);border-radius:6px;background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer";
  button.title = say("Copy settings and times to your clipboard. Nothing is posted.");
  include.type = "checkbox";
  include.autocomplete = "off";
  label.append(include, ` ${say("Include current prompt")}`);
  pick.setAttribute("aria-label", say("Report"));
  pick.onchange = () => { include.checked = false; status.textContent = ""; };
  status.setAttribute("role", "status");
  bar.append(pick, button, label, which, status);
  const height = () => bar.hidden ? 0 : Math.max(32, bar.offsetHeight);
  node.addDOMWidget("magi2_copy", "magi2_copy", bar, { serialize: false, getMinHeight: height, getMaxHeight: height });
  let reports = [];
  button.onclick = async () => {
    const optIn = !label.hidden && include.checked;
    include.checked = false;
    const report = reports[pick.selectedIndex];
    if (!report) return;
    status.textContent = "";
    let text = report;
    if (optIn) {
      const current = prompts(input(node, "source"));
      const value = current[which.selectedIndex]?.value;
      if (typeof value !== "string" || !value.trim()) { status.textContent = say("No prompt available. Nothing copied."); return; }
      const prompt = value.trim();
      if (/[\\/@`]|(?:\d{1,3}\.){3}\d|::|(?:[\da-f]{1,4}:){3}|(?:password|token|secret|api[_ -]?key|bearer|authorization|credential|passwd|ssh-rsa|private key)\b|\bsk-/i.test(prompt)) {
        status.textContent = say("Check prompt for private details. Nothing copied.");
        return;
      }
      text += "\nCurrent prompt: " + prompt;
    }
    if (text.length > 2000) { status.textContent = say("Too long for Discord. Nothing copied."); return; }
    if (optIn && !window.confirm(say("Check for private names or details. Copy this once?") + "\n\n" + text)) return;
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = say("Copied");
    } catch {
      window.prompt(say("Select and copy this summary"), text);
      status.textContent = say("Manual copy");
    }
  };
  return summaries => {
    reports = summaries;
    bar.style.display = reports.length ? "flex" : "none";
    bar.hidden = !reports.length;
    status.textContent = "";
    include.checked = false;
    const boxes = prompts(input(node, "source"));
    label.hidden = !boxes.length;
    which.hidden = boxes.length < 2;
    which.replaceChildren(...boxes.map((_, i) => new Option(say`Prompt ${i + 1}`, i)));
    pick.hidden = reports.length < 2;
    pick.replaceChildren(...reports.map((_, i) => new Option(say`Report ${i + 1}`, i)));
    node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
  };
}

// ---- a clip made earlier, from its file. Nothing is uploaded: the page reads the file itself.
function* boxes(d, a, b) {                                            // the parts of an MP4 or MOV: [name, start, end]
  while (a + 8 <= b) {
    let size = d.getUint32(a), head = 8;
    if (size === 1 && a + 16 <= b) { size = Number(d.getBigUint64(a + 8)); head = 16; }
    if (!size) size = b - a;
    if (size < head || a + size > b) return;
    yield [String.fromCharCode(...[4, 5, 6, 7].map(i => d.getUint8(a + i))), a + head, a + size];
    a += size;
  }
}
const inside = (d, a, b, ...path) => {
  for (const name of path) {
    const box = [...boxes(d, a, b)].find(x => x[0] === name);
    if (!box) return null;
    [, a, b] = box;
    if (name === "meta" && d.getUint32(a + 4) !== 0x68646c72) a += 4; // its version, which MOV leaves out
  }
  return [a, b];
};

async function read(file) {                                           // {tags, width, height, seconds, frames}, or null
  let at = 0, d;
  while (at + 8 <= file.size && !d) {
    const head = new DataView(await file.slice(at, at + 16).arrayBuffer());
    let size = head.getUint32(0);
    if (size === 1 && head.byteLength === 16) size = Number(head.getBigUint64(8));
    if (head.getUint32(4) === 0x6d6f6f76) d = new DataView(await file.slice(at, size ? at + size : file.size).arrayBuffer());
    if (size < 8) break;
    at += size;
  }
  const moov = d && inside(d, 0, d.byteLength, "moov");
  if (!moov) return null;
  const out = { tags: {} }, text = (a, b) => new TextDecoder().decode(new Uint8Array(d.buffer, a, b - a));
  const time = inside(d, ...moov, "mvhd");
  if (time) out.seconds = d.getUint8(time[0]) ? Number(d.getBigUint64(time[0] + 24)) / d.getUint32(time[0] + 20) : d.getUint32(time[0] + 16) / d.getUint32(time[0] + 12);
  for (const [name, a, b] of boxes(d, ...moov)) {
    const size = name === "trak" && inside(d, a, b, "tkhd");
    if (!size || !d.getUint32(size[1] - 8)) continue;                 // sound has no width
    [out.width, out.height] = [d.getUint32(size[1] - 8) >>> 16, d.getUint32(size[1] - 4) >>> 16];
    const list = inside(d, a, b, "mdia", "minf", "stbl", "stsz");
    if (list) out.frames = d.getUint32(list[0] + 8);
  }
  const keys = inside(d, ...moov, "udta", "meta", "keys"), values = inside(d, ...moov, "udta", "meta", "ilst");
  if (keys && values) {
    const names = [];
    for (let i = d.getUint32(keys[0] + 4), a = keys[0] + 8; i > 0 && a + 8 <= keys[1] && d.getUint32(a) >= 8; i--) names.push(text(a + 8, a += d.getUint32(a)));
    for (let a = values[0]; a + 24 <= values[1] && d.getUint32(a) >= 24; a += d.getUint32(a)) {
      const name = names[d.getUint32(a + 4) - 1];
      if (["prompt", "magi2"].includes(name)) try { out.tags[name] = JSON.parse(text(a + 24, a + d.getUint32(a))); } catch { /* not ours */ }
    }
  }
  return out;
}

const plain = (x, most, digits = 0) => typeof x === "number" && x > 0 && x <= most ? String(+x.toFixed(digits)) : null;
const clock = s => { s = Math.max(1, Math.round(s)); return s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s / 60) % 60} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`; };

function told(about) {                                                // what 'Save Clip' wrote into the file
  const parts = [about?.reports].flat().slice(0, 16).filter(t => typeof t === "string" && t.length <= 200000).map(summary).filter(Boolean);
  if (!parts.length) return null;
  const clips = Number.isInteger(about.clips) && about.clips > 1 && about.clips < 10000 ? `, all ${about.clips} clips` : "";
  if (plain(about.seconds, 1e7)) parts.push(`From Run to the finished clip${clips}: ${clock(about.seconds)}`);
  return parts.join("\n");
}

function guessed(film) {                                              // older clips and ComfyUI's 'Save Video': only the workflow knows
  const graph = film.tags.prompt, nodes = graph && typeof graph === "object" ? Object.values(graph).filter(n => typeof n?.class_type === "string" && n.class_type.startsWith("MAGI2Home")) : [];
  if (!nodes.length) return null;
  const all = (kind, value) => [...new Set(nodes.filter(n => kind.test(n.class_type)).map(n => value(n.inputs ?? {})).filter(Boolean))].slice(0, 8).join(", ");
  const steps = all(/^MAGI2Home(Sampler|KSampler|KSamplerAdvanced|Generation|GenerationAdvanced|Quality)$/, x => plain(x.steps, 1000));
  const quality = all(/^MAGI2HomeQuality$/, x => ["Fast", "Good", "Best"].includes(x.quality) && x.quality);
  const lora = all(/^MAGI2HomeLoadLoRA(Model)?$/, x => {
    const only = x.strength_model === 0, strength = only ? Number(x.sound_strength) : x.strength_model, [, version, ludicrous] = /(?:^|[\\/])magi2_(?:(?:dmd2|sound_lora)_(v\d{1,2})(?!\d)|(ludicrous)_)/.exec(String(x.lora_name)) ?? [];
    return typeof strength === "number" && strength && Math.abs(strength) <= 100 && `${version ?? (ludicrous ? "Ludicrous" : "")} ${+strength.toFixed(3)}${only ? " for the sound" : ""}`.trim();
  });
  const attention = all(/^MAGI2HomeAttention$/, x => ["full", "mamad 0.7", "mamad", "sol", "spark", "spark adaptive", "flash (exact)", "sageattention 2 (8-bit)", "sageattention 3 (4-bit)", "kitchen (8-bit)"].includes(x.method) && x.method);
  const small = all(/^MAGI2HomeSmallSteps$/, x => plain(x.small_steps, 1000));
  const seconds = plain(film.seconds, 1e5, 1), fps = film.frames && plain(film.frames / film.seconds, 1000, 2);
  return [
    "MAGI-2 Mamad" + (plain(film.width, 65535) && plain(film.height, 65535) ? ` · ${film.width}×${film.height}` : "") + (seconds ? ` · ${seconds} s` : "") + (fps ? ` at ${fps} fps` : ""),
    [quality && `Quality: ${quality}`, steps && `Steps: ${steps}`, small && `small steps: ${small}`, `LoRA: ${lora || (quality ? "from Quality" : "off")}`, attention && `${attention} attention`].filter(Boolean).join(" · "),
  ].join("\n");
}

async function fromFile(file) {
  const film = await read(file);
  return film && (told(film.tags.magi2) ?? guessed(film));
}

function saved(node) {                                                // on 'Save Clip'
  const bar = document.createElement("div"), last = document.createElement("button"), other = document.createElement("button");
  const status = document.createElement("span"), pick = document.createElement("input");
  bar.style.cssText = "display:flex;align-items:center;gap:6px;flex-wrap:wrap;font:12px system-ui;color:var(--input-text,#ddd)";
  for (const b of [last, other]) {
    b.type = "button";
    b.style.cssText = "padding:4px 10px;border:1px solid var(--border-color,#555);border-radius:6px;background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer";
  }
  last.textContent = say("Copy for Discord");
  last.title = say("Copy settings and times of this clip to your clipboard. Nothing is posted.");
  last.hidden = true;
  other.textContent = say("Copy settings from a file…");
  other.title = say("Copy the settings of a clip you made earlier, MP4 or MOV. The file stays on your PC.");
  pick.type = "file";
  pick.accept = "video/mp4,video/quicktime,.mp4,.mov,.m4v";
  status.setAttribute("role", "status");
  bar.append(last, other, status);
  const outer = document.createElement("div"), height = () => (bar.offsetHeight || 26) + 8;      // the page sets the height of the outer one, so the inner one is measured
  outer.append(bar);
  node.addDOMWidget("magi2_copy", "magi2_copy", outer, { serialize: false, getMinHeight: height, getMaxHeight: height, margin: 4 }).serialize = false;      // takes no place among the saved values: a later version would read it as the value of a new input
  let clip = null;
  const copy = async text => {
    if (!text) { status.textContent = say("No MAGI-2 settings in this file."); return; }
    if (text.length > 2000) { status.textContent = say("Too long for Discord. Nothing copied."); return; }
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = say("Copied");
    } catch {
      window.prompt(say("Select and copy this summary"), text);
      status.textContent = say("Manual copy");
    }
  };
  last.onclick = () => copy(clip);
  other.onclick = () => pick.click();
  pick.onchange = async () => {
    const file = pick.files?.[0];
    pick.value = "";
    if (!file) return;
    let text = null;
    try { text = await fromFile(file); } catch (e) { console.warn("MAGI-2 Home:", e); }
    await copy(text);
  };
  const executed = node.onExecuted;
  node.onExecuted = function (output) {
    const result = executed?.apply(this, arguments);
    clip = told(output?.magi2_about?.at(-1));
    last.hidden = !clip;
    status.textContent = "";
    return result;
  };
}

app.registerExtension({
  name: "MAGI2Home.CopyReport",
  nodeCreated(node) {
    if (node.comfyClass === "MAGI2HomeSaveClip") return saved(node);
    if (node.comfyClass !== "PreviewAny") return;
    const executed = node.onExecuted;
    let show;
    node.onExecuted = function (message) {
      const result = executed?.apply(this, arguments);
      const value = message?.text ?? message?.string;
      const reports = [value].flat().filter(t => typeof t === "string" && t.length <= 2000000 && t.includes("ComfyUI-MAGI2-Mamad "))
        .flatMap(t => t.split(/(?=^ComfyUI-MAGI2-Mamad )/m)).map(summary).filter(Boolean);
      if (reports.length && !show) show = controls(node);
      show?.(reports);
      return result;
    };
  },
});
