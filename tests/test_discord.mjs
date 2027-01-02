// node tests/test_discord.mjs. Real Python report formatter, fake ComfyUI, DOM and clipboard.
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import vm from "node:vm";
import { say } from "../web/words.js";

const reports = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-B", "discord_reports.py"], { cwd: new URL(".", import.meta.url) }));
const source = readFileSync(new URL("../web/discord.js", import.meta.url), "utf8");
let extension, yes = true, old = 0, bar;
const copied = [], manual = [];
class Element {
  style = {};
  children = [];
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; this.selectedIndex = children.length ? 0 : -1; }
  setAttribute() {}
}
const env = {
  say,
  app: { registerExtension(e) { extension = e; } },
  document: { createElement: () => new Element() }, Option: Element,
  window: { confirm: () => yes, prompt: (_, s) => manual.push(s) },
  navigator: { clipboard: { writeText: async t => copied.push(t) } },
};
vm.runInNewContext(source.replace(/^import .*$/gm, ""), env);
const forbidden = /PRIVATE|192\.0\.2\.1|@|[\\]|\.safetensors|home\/|token|Everyone|<script>|NaN|Infinity|secret/i;
for (const report of reports) assert.doesNotMatch(env.summary(report), forbidden);
const base = reports[0];
assert.match(env.summary(reports[5]), /LoRA: 0.8, 0.4 \(sound 0.2\), 1 for the sound$/m);      // a strength of its own for the sound
assert.equal(env.summary(reports[5].replace("1 for the sound", "1 for PRIVATE")), null);
const lora = (lora_name, strength_model, sound_strength) => ({ class_type: "MAGI2HomeLoadLoRA", inputs: { lora_name, strength_model, sound_strength } });
assert.match(env.guessed({ width: 896, height: 512, seconds: 5, frames: 125, tags: { prompt: { 1: lora("magi2_dmd2_v3_x.safetensors", .8, "same"), 2: lora("a/magi2_sound_lora_v3_mamad8.safetensors", 0, "1"), 3: lora("PRIVATE.safetensors", 0, "same"), 4: lora("PRIVATE.safetensors", 1, "0.5") } } }),
  /LoRA: v3 0.8, v3 1 for the sound, 1$/);
assert.match(env.summary(reports.at(-1)), /unknown .*unknown attention/s);
for (const field of ["RTX 5090", "1-2-4 bit", "LoRA: 0.75", "59.0 GB", "896 x 512", "ComfyUI-MAGI2-Mamad "]) {
  assert.equal(env.summary(base.replace(field, field + " PRIVATE")), null);
}

const node = (comfyClass, name, input) => ({ comfyClass, inputs: [{ name }], getInputNode: () => input });
const encoder = node("MAGI2HomeTextEncode");
encoder.widgets = [{ name: "prompt", value: "A quiet sunset." }];
const preview = Object.assign(node("PreviewAny", "source", node("MAGI2HomeKSampler", "positive", encoder)), {
  onExecuted() { old++; },
  addDOMWidget(_, __, b, options) { assert.equal(options.serialize, false); bar = b; },
  size: [300, 200], setSize() {}, computeSize() { return this.size; },
});
extension.nodeCreated(preview);
preview.onExecuted({ text: ["PRIVATE"] });
assert.equal(bar, undefined);
preview.onExecuted({ text: [base + "\n\n\n" + reports[1]] });
assert.equal(old, 2);
assert.equal(copied.length, 0);
const [pick, button, label, which] = bar.children, check = label.children[0];
assert.equal(pick.children.length, 2);
await button.onclick();
assert.doesNotMatch(copied[0], forbidden);
assert.doesNotMatch(copied[0], /sunset/);
assert.match(copied[0], /LoRA: 0.75, -0.5/);
assert.match(copied[0], /640×368.*896×512.*65 frames.*12.5 fps.*2 steps.*1.29 avg.*4.2 s.*5.9 s.*0.6 s/s);

pick.selectedIndex = 1;
check.checked = true;
pick.onchange();
await button.onclick();
assert.match(copied.at(-1), /2 clips.*QTIP 1.5 Mix.*1 step.*LoRA: off/s);
assert.doesNotMatch(copied.at(-1), /sunset/);
check.checked = true;
await button.onclick();
assert.match(copied.at(-1), /sunset/);
await button.onclick();
assert.doesNotMatch(copied.at(-1), /sunset/);
const count = copied.length;
yes = false;
check.checked = true;
await button.onclick();
yes = true;
for (const value of ["@everyone", "C:\\Users\\PRIVATE", "/home/bob/PRIVATE", "192.0.2.1", "2001:db8::1", "password: secret", "sk-PRIVATE", "secret@example.test", "a".repeat(2200)]) {
  encoder.widgets[0].value = value;
  check.checked = true;
  await button.onclick();
  assert.equal(check.checked, false);
}
assert.equal(count, copied.length);

env.navigator.clipboard = null;
await button.onclick();
assert.doesNotMatch(manual[0], forbidden);
preview.onExecuted({ text: ["PRIVATE"] });
assert.equal(bar.hidden, true);
await button.onclick();
assert.equal(manual.length, 1);
encoder.comfyClass = "MAGI2HomeTextEncodeSeveral";
encoder.widgets = [{ name: "prompts.prompt_1", value: "First" }, { name: "prompts.prompt_2", value: "Second" }];
preview.onExecuted({ text: [base] });
assert.equal(which.hidden, false);
which.selectedIndex = 1;
check.checked = true;
await button.onclick();
assert.match(manual[1], /Current prompt: Second/);
assert.doesNotMatch(manual[1], /First/);
console.log("Synthetic report and clipboard checks passed.");
