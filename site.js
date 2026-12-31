"use strict";
const root = document.currentScript.dataset.root;
const store = { get: k => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch {} } };
const html = document.documentElement;
if (store.get("theme")) html.dataset.theme = store.get("theme");

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const $ = (s, e = document) => e.querySelector(s), $$ = (s, e = document) => [...e.querySelectorAll(s)];

document.addEventListener("DOMContentLoaded", () => {
  theme(); menu(); copyButtons(); wideTables(); contents(); hero(); finder(); search();
});

function theme() {
  $(".theme").onclick = () => {
    const now = html.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    html.dataset.theme = now === "dark" ? "light" : "dark";
    store.set("theme", html.dataset.theme);
  };
}

function menu() {
  const button = $(".menu"), nav = $("#nav");
  const set = open => {
    nav.classList.toggle("open", open);
    document.body.classList.toggle("menu-open", open);
    button.setAttribute("aria-expanded", open);
    $("main").inert = open;
  };
  button.onclick = () => set(!nav.classList.contains("open"));
  nav.addEventListener("click", e => { if (e.target.closest("a")) set(false); });
  addEventListener("keydown", e => { if (e.key === "Escape" && nav.classList.contains("open")) { set(false); button.focus(); } });
  matchMedia("(min-width: 1024px)").onchange = e => { if (e.matches) set(false); };
  const here = $("[aria-current]", nav);
  if (here && here.offsetTop > nav.clientHeight - 80) nav.scrollTop = here.offsetTop - nav.clientHeight / 2;
}

function copyButtons() {
  for (const pre of $$(".text pre, .text blockquote:not(.alert)")) {
    const box = document.createElement("div"), button = document.createElement("button");
    box.className = "code"; button.className = "copy"; button.type = "button"; button.textContent = "Copy";
    pre.replaceWith(box); box.append(pre, button);
    pre.tabIndex = 0;
    button.onclick = async () => {
      const text = pre.textContent.trim();
      try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; }
      catch { getSelection().selectAllChildren(pre); button.textContent = "Press Ctrl+C"; }
      setTimeout(() => button.textContent = "Copy", 2000);
    };
  }
}

function wideTables() {
  for (const box of $$(".table")) {
    const hint = document.createElement("p");
    hint.className = "hint"; hint.textContent = "Scroll the table sideways for more columns.";
    new ResizeObserver(() => { hint.hidden = box.scrollWidth <= box.clientWidth + 1; }).observe(box);
    box.after(hint);
  }
}

function contents() {
  const links = new Map($$(".toc a").map(a => [a.hash.slice(1), a]));
  if (!links.size) return;
  const heads = $$(".text :is(h2, h3)").filter(h => links.has(h.id));
  const mark = () => {
    let now = heads[0];
    for (const h of heads) if (h.getBoundingClientRect().top < 120) now = h;
    for (const a of links.values()) a.removeAttribute("aria-current");
    links.get(now.id).setAttribute("aria-current", "true");
  };
  new IntersectionObserver(mark, { rootMargin: "-100px 0px -60% 0px" }).observe(heads[0]);
  const watch = new IntersectionObserver(mark, { rootMargin: "-100px 0px -60% 0px" });
  heads.forEach(h => watch.observe(h));
  mark();
}

function hero() {
  const video = $(".hero video"), button = $(".sound");
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) $$("video[autoplay]").forEach(v => { v.autoplay = false; v.pause(); });
  if (!video) return;
  const toggle = () => {
    const on = button.getAttribute("aria-pressed") !== "true";
    if (on) { video.currentTime = 0; video.muted = false; video.play(); } else video.muted = true;
    button.setAttribute("aria-pressed", on);
    button.textContent = on ? "Mute" : "Play with sound";
  };
  button.onclick = video.onclick = toggle;
  // One sound at a time.
  addEventListener("play", e => e.target.muted || $$("video").forEach(v => { if (v !== e.target && !v.muted) v === video ? toggle() : v.pause(); }), true);
}

/* The finder: the workflow for the wish, and the closest PC that was really measured. Only the times for a SATA SSD are calculated, by Time Estimate. */
function finder() {
  const form = $(".ask");
  if (!form) return;
  const { finder: data, results } = JSON.parse($("#finder-data").textContent), box = $(".answer");
  // Runs of "Text to video" with another weight file are written "Text to video: 4-bit file".
  const plain = "Text to video";
  const runs = (want, weights, size) => results.filter(r => r.seconds && r.size === size && r.steps === (want.steps ?? "16") && want.match.some(m =>
    weights.run ? m === plain && r.workflow === `${plain}: ${weights.run}` : r.workflow === m || (m !== plain && r.workflow.startsWith(m + ":"))));
  const same = (card, r) => (card.same || [card.label.replace(/ Blackwell$/, "").split(",")[0]]).includes(r.card);
  const generation = r => data.cards.find(c => same(c, r))?.kind ?? 50;
  const distance = (card, ram, r) => {
    return (same(card, r) ? 0 : 1000) + Math.abs(generation(r) - card.kind) * 20 + Math.abs(card.gb - r.card_memory_n) * 4 + Math.abs(ram.gb - r.ram_n) * 2;
  };
  const pace = (ssd, r) => Math.abs(Math.min(r.ssd_n, 8) - ssd.gb);
  const run = (r, card, ram, ssd) => {
    const other = [same(card, r) ? "" : "card", Math.abs(ram.gb - r.ram_n) > 8 && !(ram.gb >= 96 && r.ram_n > 72) ? "RAM" : "", pace(ssd, r) > 3 ? "SSD" : ""].filter(Boolean);
    const detail = r.workflow.includes(": ") ? r.workflow.split(": ")[1].replace(/^\d+$/, "$& clips") + "; " : "";
    return `<p class="time">${esc(r.time)}</p><p class="small">${esc(r.card)}, ${esc(r.memory)}, ${esc(r.ram)} of RAM, SSD ${esc(r.ssd)}; ${/^\d/.test(detail) && !detail.startsWith("4-bit") ? `<b>${esc(detail.slice(0, -2))} in one run</b>; ` : esc(detail)}${esc(r.length)} at ${esc(r.size)}, ${esc(r.steps)} steps.${other.length ? ` <b>Other ${other.join(", ").replace(/, (?=[^,]*$)/, " and ")} than yours.</b>` : ""}${generation(r) > card.kind && r.ssd_n > 5 && (card.kind < 40 || r.card === "RTX 5090") ? " Your card is older and takes longer." : ""}</p>`;
  };
  const show = () => {
    const want = data.wants[form.want.value], card = data.cards[form.card.value], ram = data.rams[form.ram.value], ssd = data.ssds[form.ssd.value], weights = data.weights[form.weights.value];
    const sata = ssd.gb < 1 && card.kind >= 30 && data.sata, slow = sata && sata.times.findLast(t => t.ram <= ram.gb) || sata && sata.times[0];
    const model = weights.model || (slow && form.weights.value === "0" ? slow.model || sata.model : "");
    let time;
    if (card.stop) time = `<p>${esc(card.stop)}</p>`;
    else {
      const same_size = runs(want, weights, want.size);
      const all = (same_size.length || !weights.run || want.size !== "896×512" ? same_size : runs(want, weights, "640×368")).map(r => [distance(card, ram, r), r]).sort((a, b) => a[0] - b[0]);
      // The same PC with a fast and a slow SSD, or with one and several clips: both are shown.
      const near = all.filter(([d, r]) => d === all[0][0] && r.card === all[0][1].card).map(a => a[1]).filter((r, i, l) => l.findIndex(o => o.ssd === r.ssd && o.workflow === r.workflow) === i)
        .sort((a, b) => a.workflow.length - b.workflow.length || pace(ssd, a) - pace(ssd, b)).slice(0, 4);
      // With a slow SSD, a run with such an SSD says more than one on the same card.
      const alike = near.length && pace(ssd, near[0]) > 3 && all.map(a => a[1]).find(r => pace(ssd, r) <= 1);
      if (alike) near.push(alike);
      time = near.length ? `<div><h4>Measured on the closest PC</h4>${near.map(r => run(r, card, ram, ssd)).join("")}${want.time_note ? `<p class="small">${esc(want.time_note)}</p>` : ""}</div>`
        : `<div><h4>Time</h4><p class="small">Not measured ${weights.run ? "with this weight file" : "for this workflow"}. ${want.time && !weights.run ? `<a href="${esc(want.url)}#time">What we know</a>` : ""}</p></div>`;
      const note = data.notes.find(({ when: w }) => card.gb >= (w.card_min ?? 0) && card.gb <= (w.card_max ?? 999) && ram.gb >= (w.ram_min ?? 0) && ram.gb <= (w.ram_max ?? 999) && ssd.gb <= (w.ssd_max ?? 999));
      const tell = `<a href="${esc(data.issues)}">Tell us</a>`, below = want.below;
      // What the page of this workflow calls untested takes the place of "Change nothing".
      const untested = below && (ram.gb < below.ram || card.gb < below.card || below.kinds.includes(card.kind)) ? below.text : "";
      if (slow) time = `<div><h4>Your PC</h4><p class="small">${esc(sata.text)}${card.gb < 12 || ram.gb < 32 ? " Close other programs first." : ""} <a href="${esc(note.url)}">${esc(note.link)}</a></p>
        <p class="time">${esc(slow.one)}</p><p class="small">5 seconds, ${esc(sata.settings)} and <code>${esc(slow.model || sata.model)}</code>, calculated.${slow.four ? ` <b>${esc(slow.four)} per clip</b> with four prompts in one run${card.gb < 16 ? " on a card with 16 GB, more on yours" : ""}.` : ""} ${tell} how long it takes on yours.</p></div>`;
      else time = `<div><h4>Your PC</h4><p class="small">${card.note || ram.note || untested ? `${esc([card.note, ram.note, untested].filter(Boolean).join(" "))} Try it, and ${tell.replace("Tell", "tell")} what happens and how long it takes. <a href="${esc(note.url)}">${esc(note.link)}</a>`
        : `${esc(note.text)} <a href="${esc(note.url)}">${esc(note.link)}</a>`}</p></div>`
        + (card.note || ram.note ? "" : time + (untested ? "" : `<p class="small">Another time on your PC? ${tell}.</p>`));
    }
    box.innerHTML = `<h3>${esc(want.title)}</h3><div class="in">
      <div class="row"><a class="button" href="${esc(want.download)}" download>Download workflow</a><a href="${esc(want.url)}">How to use it</a></div>
      <p class="small"><code>${esc(want.file)}</code></p>
      ${model ? `<div><h4>Your weights</h4><p class="small">Choose <code>${esc(model)}</code> as <code>model</code> in <em>Load Model</em>.${want.untested?.includes(weights.run) ? " Not tested yet with this workflow." : ""} <a href="${esc(weights.url)}">Which weights?</a></p></div>`
        : form.weights.value === "0" ? `<div><h4>Weights</h4><p class="small"><a href="#your-first-clip">Download them</a> before the first clip.</p></div>` : ""}
      ${want.settings.length ? `<div><h4>Settings that matter</h4><dl>${want.settings.map(([k, v]) => `<dt><code>${esc(k)}</code></dt><dd>${esc(v)}</dd>`).join("")}</dl></div>` : ""}
      ${time}</div>`;
    store.set("finder280", JSON.stringify([form.want.value, form.card.value, form.ram.value, form.ssd.value, form.weights.value]));
  };
  try {
    const [w, c, r, s, f] = JSON.parse(store.get("finder280"));
    if (data.wants[w] && data.cards[c] && data.rams[r] && data.ssds[s] && data.weights[f]) [form.want.value, form.card.value, form.ram.value, form.ssd.value, form.weights.value] = [w, c, r, s, f];
  } catch {}
  form.onchange = show;
  form.onsubmit = e => e.preventDefault();
  show();
}

/* Search in the browser. A pasted error message is compared with the headings, whose changing parts are written as "…". */
function search() {
  const dialog = $("dialog.search"), input = $("input", dialog), list = $("#hits"), state = $(".state", dialog);
  let index, chosen = 0;
  const norm = s => s.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[“”"'‘’`*]/g, "").replace(/(\d) ?x ?(\d)/g, "$1×$2").replace(/\s+/g, " ").trim();
  // What people type, and what these pages call it.
  const known = { "720p": "1280×720", hd: "1280×720", vram: "card memory", oom: "out of memory", i2v: "your picture", t2v: "text to video", nvme: "ssd", license: "licence", upscale: "larger", image: "picture", photo: "picture", audio: "sound", gpu: "card" };
  const load = async () => {
    if (index) return;
    const rows = await (await fetch(root + "search.json")).json();
    index = rows.map(([url, title, head, text, group]) => ({ url, title, head, text, group, t: norm(title), h: norm(head), x: norm(text),
      ways: norm(head).split(" / ").map(way => way.split(/…|\.\.\./).map(p => p.trim()).filter(p => p.length > 2)) }));      // two messages with one answer: "… / …"
  };
  const open = async () => {
    if (!dialog.open) dialog.showModal();
    input.select();
    try { await load(); if (input.value) find(); } catch { state.textContent = "The search index did not load. Check the connection and open the search again."; }
  };
  const score = (d, q, words) => {
    let s = 0;
    s = Math.max(0, ...d.ways.map(parts => {
      let at = 0;
      return parts.join("").length > 11 && parts.every(p => (at = q.indexOf(p, at)) >= 0 && (at += p.length)) ? 1000 + parts.join("").length : 0;
    }));
    if (d.h === q) s += 200;
    if (d.h.includes(q) && !(/^\d/.test(q) && new RegExp("\\d" + q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).test(d.h))) s += (q.length > 20 ? 600 : 300) - Math.min(100, d.h.length - q.length);
    if (d.t.includes(q)) s += d.h ? 60 : 250;
    if (d.x.includes(q)) s += q.length > 20 ? 400 : 100;
    let hit = 0;
    for (const w of words) {
      const v = d.h.includes(w) ? 12 : d.t.includes(w) ? 6 : d.x.includes(w) ? 3 : 0;
      if (v) { hit++; s += v * w.rare; }
    }
    if (d.t === q && !d.h) s += 400;  // the page about it comes before places that mention it
    if (d.url.startsWith("clips.html") && !d.t.includes(q)) s /= 3;
    const enough = words.length <= 4 ? words.length : Math.ceil(words.length * .6);
    return s >= 100 || hit >= enough ? s : 0;
  };
  const snippet = (d, q, words) => {
    const low = d.text.toLowerCase();
    let at = low.indexOf(q);
    for (const w of words) if (at < 0) at = low.indexOf(String(w));
    const from = at < 49 ? 0 : d.text.indexOf(" ", at - 48) + 1, cut = (from ? "… " : "") + d.text.slice(from, from + 160) + (d.text.length > from + 160 ? " …" : "");
    return bold(cut, words);
  };
  const bold = (text, words) => {
    const w = words.map(String).filter(w => w.length > (words.length > 4 ? 2 : 1) && !(words.length > 4 && /^(the|and|are|has|for|with|not|this|that|was|only|you|your)$/.test(w))).sort((a, b) => b.length - a.length).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!w.length) return esc(text);
    return text.split(new RegExp(`(?<![\\p{L}\\p{N}])(${w.join("|")})`, "giu")).map((p, i) => i % 2 ? `<mark>${esc(p)}</mark>` : esc(p)).join("");
  };
  const find = () => {
    const q = norm(input.value).split(" ").map((w, i, all) => all.length < 5 && Object.hasOwn(known, w) ? known[w] : w).join(" ");
    if (!index || q.length < 2) { list.innerHTML = ""; state.textContent = ""; input.setAttribute("aria-expanded", false); return; }
    const words = [...new Set(q.split(/[^\p{L}\p{N}_.×-]+/u).filter(w => w.length > 1 && !(q.length > 40 && /^[\d.]+$/.test(w))))].slice(0, 60).map(w => {
      const o = new String(w), n = index.filter(d => d.h.includes(w) || d.x.includes(w)).length;
      o.rare = n ? Math.log(1 + index.length / n) : 0;
      return o;
    });
    const hits = index.map(d => [score(d, q, words), d]).filter(h => h[0]).sort((a, b) => b[0] - a[0]).filter(([s], i, all) => i === 0 || s > all[0][0] / 25).slice(0, 12);
    chosen = 0;
    state.textContent = hits.length ? "" : "Nothing found. Try one word of the message, or the name of a setting.";
    list.innerHTML = hits.map(([, d], i) => `<li role="option" id="hit${i}" aria-selected="${!i}"><a href="${root}${esc(d.url)}" tabindex="-1">
      <b>${bold(d.head || d.title, words)}</b> <small>${esc(d.head && d.title !== d.group ? d.group + " / " + d.title : d.group)}</small><p>${snippet(d, q, words)}</p></a></li>`).join("");
    input.setAttribute("aria-expanded", hits.length > 0);
    hits.length ? input.setAttribute("aria-activedescendant", "hit0") : input.removeAttribute("aria-activedescendant");
  };
  const move = by => {
    const all = [...list.children];
    if (!all.length) return;
    all[chosen].setAttribute("aria-selected", false);
    chosen = (chosen + by + all.length) % all.length;
    all[chosen].setAttribute("aria-selected", true);
    all[chosen].scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", "hit" + chosen);
  };
  $$("[data-search]").forEach(b => b.onclick = open);
  input.oninput = find;
  input.onkeydown = e => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    if (e.key === "Escape") { e.preventDefault(); dialog.close(); }
    if (e.key === "Enter") { e.preventDefault(); $("a", list.children[chosen] || dialog)?.click(); }
  };
  list.onclick = e => { if (e.target.closest("a")) dialog.close(); };
  dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
  addEventListener("keydown", e => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if ((e.key === "/" && !typing) || (e.key.toLowerCase() === "k" && (e.ctrlKey || e.metaKey))) { e.preventDefault(); open(); }
  });
}
