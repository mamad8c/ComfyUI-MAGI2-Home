// ComfyUI shows a pack's example workflows under their file names, in the order in which the disk lists them. Here ours get names that say what they do, the simplest first.
// The files keep their names, because links to them are out in the world. Those of other packs stay as they are.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { notice } from "./messages.js";
import { say } from "./words.js";

const NAMES = {                                                     // file name without magi2_home_ -> what ComfyUI shows, which also becomes the name of the open workflow
  main: say("Main workflow"),                                           // shorter than the others: ComfyUI's start page then finds it first among ours
  t2v: say("Text to video, 16 steps"),
  quality: say("Fast, Good or Best"),
  first_frame: say("Image to video, from your photo"),
  guide_audio: say("Video for your sound"),
  first_frame_guide_audio: say("Your picture speaks your sound"),
  talk: say("Talk, from a picture and a voice"),
  continue_lora_8_steps: say("Continue a clip"),
  change_seconds: say("Change some seconds of a clip"),
  improve: say("Improve a clip, or an area of it"),
  change_shape: say("Make a clip tall, square or wide"),
  last_pass_h3: say("Skin and detail from MiniMax H3"),
  bridge: say("New seconds between two clips, or a loop"),
  join: say("Join clips into a film"),
  cut: say("Cut a clip, loop, slow motion"),
  mix_sound: say("Music or a voice under a clip"),
  scenes: say("Several scenes in a row"),
  film: say("A film from one sentence"),
  storyboard: say("A film, its pictures first"),
  several_seeds: say("Four clips to choose from"),
  variations: say("More clips like the one you like"),
  several_prompts: say("Several prompts in one run"),
  still_picture: say("One still picture"),
  pictures: say("Text to picture, several at once"),
  edit_picture: say("Edit a picture by text"),
  choose_picture: say("Pictures first, then a clip"),
  lora_8_steps: say("Faster, 8 steps"),
  lora_6_steps: say("Faster, 6 steps"),
  idea: say("The prompt from one sentence"),
  small_steps: say("1280x720, 8 steps"),
  refiner: say("1920x1088 at 25 fps"),
  compare: say("Compare clips side by side"),
  try_values: say("One setting, several values"),
  first_frame_small_steps: say("1280x720, image to video from your photo"),
  references_small_steps: say("1280x720, person from your picture"),
  tall_small_steps: say("720x1280, tall for phones"),
  "25_fps": say("25 fps, smoother movement"),
  "30_seconds": say("30 seconds at 1280x720"),
  references: say("Follow the movement in a video"),
  rough_scene: say("A rough 3D scene becomes a film"),
  camera_move: say("Decide how the camera moves"),
  voice: say("Speak with the voice from your sound"),
  references_lora_prompts: say("Several pictures in several clips"),
  first_last_frame_lora_8_steps: say("Start and end with your pictures"),
  generations: say("Clips with different settings"),
  time_estimate: say("Know the time before you start"),
  attention: say("Cheaper attention for long clips"),
  ksampler: say("With ComfyUI's KSampler"),
  custom_sampler: say("With ComfyUI's custom sampler"),
  with_magi2_comfyui: say("With the nodes by Alissonerdx"),
};
const PLACE = "/workflow_templates/", FILES = Object.keys(NAMES).map(name => "magi2_home_" + name), shown = file => NAMES[file.slice(11)] ? "MAGI-2 " + NAMES[file.slice(11)] : file;      // with "MAGI-2": ComfyUI searches these names, and without it a search for magi found only the paid online ones
const place = file => (FILES.indexOf(file) + 1 || FILES.length + 1);          // a new one comes last, under its file name

const ask = api.getWorkflowTemplates, url = api.apiURL;
let coming = false;                                                 // an example of ours was fetched and is about to open
const fetched = new Set(), seen = new Set();                        // the names of our examples that were opened here, and the graphs that have their view
let ours;                                                           // the name of our folder in custom_nodes
if (ask && url) {
  api.getWorkflowTemplates = async function () {
    const packs = await ask.apply(this, arguments);
    try {
      for (const [pack, names] of Object.entries(packs))
        if (names.includes("magi2_home_t2v")) packs[ours = pack] = [...names].sort((a, b) => place(a) - place(b)).map(shown);
    } catch (e) {
      console.warn("MAGI-2 Home: the example workflows stay in ComfyUI's order.", e);
    }
    return packs;
  };
  api.apiURL = function (route, ...more) {                          // ComfyUI asks for workflow and picture under the shown name, for the picture without its .jpg
    if (ours && typeof route === "string" && route.startsWith(PLACE + ours + "/")) {
      const [, name, end] = route.slice((PLACE + ours + "/").length).match(/^(.*?)(\.\w+)?$/) ?? [], file = FILES.find(f => shown(f) === name);
      if (file) route = PLACE + ours + "/" + file + (end ?? "");
      if (end === ".json") { fetched.add(file ? name : shown(name)); coming = true; }
    }
    return url.call(this, route, ...more);
  };
}

/** This example opens at a readable size. */
export const readable = name => fetched.add(name);

const FILES_TO_CHOOSE = { LoadImage: "image", LoadVideo: "file", LoadAudio: "audio" }, NOBODYS = new Set(["example.png", "clip.mp4", "next.mp4", "sound.wav"]);
/** The examples name files that stand for the person's own. Where there is none of that name, the field is empty: else ComfyUI reports a missing file, in red, before anybody has done anything. */
export function toChoose(flow, listed) {
  for (const node of flow?.nodes ?? []) {
    const name = FILES_TO_CHOOSE[node.type], value = node.widgets_values?.[0];
    if (name && NOBODYS.has(value) && !listed(node.type, name).includes(value)) node.widgets_values[0] = "";
  }
}
/** What ComfyUI offers in this list. Older ones have the list itself in place of "COMBO". */
function offered(type, name) {
  const [kind, more] = globalThis.LiteGraph?.registered_node_types?.[type]?.nodeData?.input?.required?.[name] ?? [];
  return Array.isArray(kind) ? kind : more?.options ?? [];
}

const WIDE = 1860;                                                   // on a usual screen the height sets the size, and this much fits beside it

/** The part to begin with: the note and the numbered groups from the left, as many as stay readable. */
export function beginning(graph) {
  const box = ({ type, pos, size }) => [pos[0], pos[1] - 30, pos[0] + size[0], pos[1] + size[1], !type];
  const parts = [...graph.nodes.filter(n => n.type === "MarkdownNote"), ...(graph.groups ?? []).filter(g => /^\d/.test(g.title))].map(box).sort((a, b) => a[0] - b[0]);
  let all = null, groups = 0;
  for (const [left, top, right, bottom, group] of parts) {
    const next = all ? [Math.min(all[0], left), Math.min(all[1], top), Math.max(all[2], right), Math.max(all[3], bottom)] : [left, top, right, bottom];
    if (next[2] - next[0] > WIDE && groups) break;                   // at least the first group, or its left part
    all = [next[0], next[1], Math.min(next[2], next[0] + WIDE), next[3]];
    if (group) groups++;
  }
  return all;
}

/** ComfyUI opens an example so far away that all of it fits and nothing can be read. */
async function closer() {
  await new Promise(r => setTimeout(r, 400));                        // after ComfyUI's own view
  const { graph, ds, canvas } = app.canvas ?? {}, name = app.extensionManager?.workflow?.activeWorkflow?.filename?.replace(/ \(\d+\)$/, "");
  if (!graph || seen.has(graph.id) || !fetched.has(name)) return;
  seen.add(graph.id);
  const at = beginning(graph), wide = canvas.clientWidth - 90, high = canvas.clientHeight - 130;      // without the menus at the left and on top
  if (!at || wide < 300 || high < 300) return;
  const scale = Math.min(1, wide / (at[2] - at[0]), Math.max(high / (at[3] - at[1]), .6));             // a low window shows the upper part
  if (scale <= ds.scale) return;
  ds.scale = scale;
  ds.offset[0] = 70 / scale - at[0];
  ds.offset[1] = 60 / scale - at[1];
  app.canvas.setDirty(true, true);
}

/** Opens one of our examples in a new tab. */
export async function openExample(which) {
  const file = "magi2_home_" + which, name = shown(file);
  try {
    const packs = ours ? null : await api.getWorkflowTemplates();
    const answer = await api.fetchApi(`${PLACE}${encodeURIComponent(ours ?? Object.keys(packs)[0])}/${file}.json`);
    if (!answer.ok) throw new Error(answer.status);
    readable(name);
    await app.loadGraphData(await answer.json(), true, true, name);
  } catch (e) {
    console.warn("MAGI-2 Home:", e);
    notice(which === "main" ? say("The main workflow did not open. It is under Templates: search for MAGI-2.") : say`The example did not open. It is under Templates: ${name}.`, "warn");
  }
}
/** The main workflow, from the menu or from the notice after the installation. */
export const openMain = () => openExample("main");

let away = null;                                                     // closes the notice below
const inside = graph => (graph?.nodes ?? []).some(n => n.comfyClass?.startsWith("MAGI2Home") || inside(n.subgraph));
const KNOWN = "MAGI2Home.Known";                                     // in this browser: somebody has seen the way to the main workflow
/** Once after the installation: ComfyUI itself says nothing about new nodes. Not to somebody who works with them already. */
export function welcome() {
  let known;
  try { known = localStorage.getItem(KNOWN); localStorage.setItem(KNOWN, "1"); } catch { return; }
  if (!known && !inside(app.rootGraph ?? app.graph)) {
    const red = (app.rootGraph ?? app.graph)?.nodes?.some(n => n.has_errors);                      // ComfyUI's own example, whose models are not there: "3 issues found", "Download all"
    away = notice([say("MAGI-2 is ready. The main workflow leads to your first clip."), red && say("The red nodes here are not part of it.")].filter(Boolean).join(" "), "info", [say("Open it"), openMain]);
  }
}

app.registerExtension?.({
  name: "MAGI2Home.Templates",
  commands: [{ id: "MAGI2Home.OpenMain", label: say("MAGI-2: main workflow"), icon: "pi pi-video", function: openMain }],
  menuCommands: [{ path: ["MAGI-2"], commands: ["MAGI2Home.OpenMain"] }],
  setup() { setTimeout(welcome, 4000); },                            // after the workflow of the last time is open again
  beforeConfigureGraph(flow) {
    if (!coming) return;
    coming = false;
    try { toChoose(flow, offered); } catch (e) { console.warn("MAGI-2 Home:", e); }
  },
  afterConfigureGraph() {
    if (away && inside(app.rootGraph ?? app.graph)) { away(); away = null; }                       // somebody found the way: under Templates, or with a file
    closer().catch(e => console.warn("MAGI-2 Home:", e));
  },
});
