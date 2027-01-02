// The notes and group titles of our example workflows, in the language that is chosen in ComfyUI. Only the page shows the translation: what is saved, shared or put into a clip is the English text.
// Only texts that are exactly ours change: words/notes/known.json has the fingerprints of our notes, words/notes/LANGUAGE.json their lines and the titles. What somebody wrote or changed stays as it is.
import { app } from "../../scripts/app.js";
import { language, read } from "./words.js";

const VALUES = /https?:\/\/[^\s)]+|\b\d+\.\d+\.\d+\b/g;               // links and versions: they stand as {0}, {1} in the file. The same in locales/words.py

/** FNV-1a, as in locales/words.py. */
export function fingerprint(text) {
  let h = 2166136261;
  for (const c of text) h = Math.imul(h ^ c.codePointAt(0), 16777619);
  return (h >>> 0).toString(16);
}

/** The whole note in the other language, or nothing if a line has no translation. */
export function translated(text, lines) {
  const all = text.split("\n").map(line => {
    if (!line.trim()) return line;
    const values = [], key = line.replace(VALUES, v => `{${values.push(v) - 1}}`);
    return Object.hasOwn(lines, key) ? lines[key].replace(/\{(\d+)\}/g, (as, i) => values[i] ?? as) : null;
  });
  return all.includes(null) ? null : all.join("\n");
}

/** Shows `other` in place of `english`, and saves `english` for as long as nobody changes it. saved(data, from, to) replaces the text in what is saved. */
function lend(thing, field, english, other, saved) {
  field.set(other);
  const now = field.get(), { serialize } = thing;                      // as the page gives it back
  thing.serialize = function () {
    const data = serialize.apply(this, arguments);
    if (field.get() === now) saved(data, now, english);
    return data;
  };
}

export function show(graph, { titles, lines }, known) {
  for (const node of graph.nodes ?? []) {
    const widget = node.type === "MarkdownNote" && node.widgets?.[0], text = widget?.value;
    if (typeof text !== "string" || !known.has(fingerprint(text))) continue;
    const other = translated(text, lines);
    if (other) lend(node, { get: () => widget.value, set: v => { widget.value = v; } }, text, other, (data, from, to) => {
      for (const name of ["widgets_values", "widgets_values_named"]) {                                  // ComfyUI saves the values twice
        const values = data[name];
        if (Array.isArray(values)) data[name] = values.map(v => v === from ? to : v);
        else if (values && typeof values === "object") data[name] = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, v === from ? to : v]));
      }
    });
  }
  for (const group of graph.groups ?? []) {
    const { title } = group;
    if (Object.hasOwn(titles, title)) lend(group, { get: () => group.title, set: v => { group.title = v; } }, title, titles[title], (data, from, to) => { if (data.title === from) data.title = to; });
  }
}

let words;
if (language) app.registerExtension({
  name: "MAGI2Home.Notes",
  async afterConfigureGraph(missing, more) {
    const graph = more?.graph ?? app.rootGraph ?? app.graph;
    if (!graph?.nodes?.some(n => n.type === "MarkdownNote")) return;
    words ??= Promise.all([read(`notes/${language}.json`), read("notes/known.json")]);
    const [texts, known] = await words;
    if (texts && known) show(graph, texts, new Set(known));
    else words = undefined;                                            // a slow connection: the next workflow asks again
  },
});
