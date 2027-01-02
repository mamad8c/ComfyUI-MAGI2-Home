// The examples' notes and group titles: the page shows the translation, what is saved stays English, and nothing changes that somebody wrote. node tests/test_notes.mjs
import { readFileSync, readdirSync } from "node:fs";
import assert from "node:assert/strict";

const root = new URL("..", import.meta.url), json = file => JSON.parse(readFileSync(new URL(file, root), "utf-8"));
let extension;
globalThis.app = { registerExtension: e => extension = e };
globalThis.language = "fr";
globalThis.read = async file => json(`web/words/${file}`);
const { show, translated, fingerprint } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("web/notes.js", root), "utf-8").replace(/^import .*$/gm, "")));

const serial = keys => function () { return structuredClone(Object.fromEntries(keys.map(k => [k, this[k]]))); };
function open(workflow) {                                            // as ComfyUI builds it: the widget has the value, serialize() reads it
  const nodes = workflow.nodes.map(n => ({ ...structuredClone(n), widgets: (n.widgets_values ?? []).map?.(value => ({ value })) ?? [], serialize() { return { type: this.type, widgets_values: this.widgets.map(w => w.value), widgets_values_named: Object.fromEntries(this.widgets.map((w, i) => [`w${i}`, w.value])) }; } }));
  const groups = workflow.groups.map(g => ({ ...structuredClone(g), serialize: serial(["title", "bounding"]) }));
  return { nodes, groups };
}
const saved = graph => ({ nodes: graph.nodes.map(n => n.serialize()), groups: graph.groups.map(g => g.serialize()) });
const known = new Set(json("web/words/notes/known.json"));

for (const file of readdirSync(new URL("workflows", root)).filter(f => f.endsWith(".json"))) {
  const workflow = json(`workflows/${file}`);
  for (const language of ["zh", "ja", "fr", "ru"]) {
    const graph = open(workflow), before = saved(graph), texts = json(`web/words/notes/${language}.json`);
    show(graph, texts, known);
    assert.deepEqual(saved(graph), before, `${file} ${language}: the saved text`);
    assert.ok(graph.groups.every((g, i) => g.title !== workflow.groups[i].title), `${file} ${language}: titles`);
    for (const n of graph.nodes.filter(n => n.type === "MarkdownNote")) {
      assert.ok(known.has(fingerprint(before.nodes[graph.nodes.indexOf(n)].widgets_values[0])), `${file}: run python3 locales/words.py --known`);
      const links = t => t.match(/https?:\/\/[^\s)]+/g) ?? [];
      assert.deepEqual(links(n.widgets[0].value), links(before.nodes[graph.nodes.indexOf(n)].widgets_values[0]));
    }
  }
}

// The way ComfyUI calls it, then what a person does
const main = json("workflows/magi2_home_main.json"), graph = open(main), english = saved(graph);
const { read } = globalThis;
globalThis.read = async () => undefined;                              // the connection was too slow: English this time, and the next workflow asks again
await extension.afterConfigureGraph([], { graph });
assert.equal(graph.nodes.find(n => n.type === "MarkdownNote").widgets[0].value, english.nodes[graph.nodes.findIndex(n => n.type === "MarkdownNote")].widgets_values[0]);
globalThis.read = read;
await extension.afterConfigureGraph([], { graph });
const note = graph.nodes.find(n => n.type === "MarkdownNote"), at = graph.nodes.indexOf(note), text = english.nodes[at].widgets_values[0];
assert.match(note.widgets[0].value, /^Notre meilleur workflow/);
assert.deepEqual(saved(graph), english);
note.widgets[0].value += "\nMoi";                                     // changed: that is what is saved
graph.groups[0].title = "Mine";
assert.match(saved(graph).nodes[at].widgets_values[0], /^Notre meilleur workflow[^]*\nMoi$/);
assert.equal(saved(graph).groups[0].title, "Mine");

const edited = open(main);
edited.nodes[at].widgets[0].value = text + "\n**More detail:** 1280×720.";   // only our lines, but not our note
edited.groups[0].title += "!";
const mine = saved(edited);
await extension.afterConfigureGraph([], { graph: edited });
assert.deepEqual([edited.nodes[at].widgets[0].value, edited.groups[0].title], [mine.nodes[at].widgets_values[0], mine.groups[0].title]);
assert.equal(translated("Needs version 9.9.9 of these nodes or newer.", { "Needs version {0} of these nodes or newer.": "{0} !" }), "9.9.9 !");
assert.equal(translated("Needs version 2.8.10 of these nodes or newer.", { "Needs version {0} of these nodes or newer.": "{0} !" }), "2.8.10 !");
assert.equal(translated("a\nb", { a: "A" }), null);
console.log("ok");
