// What the View tab says in each state: no deck, reading, refused, drawn
// (with the preview and pooling banners), and, for the paths, no run,
// reading, hidden (flown on another geometry) and flying (the last run
// dimmed; the live paths over it are livePaths.ts's). Wherever the
// engine said something it is shown in its words; the client adds only the
// framing that tells the states apart.

import themeTokens from "../../../ion_gym/viz/theme_tokens.json";
import type { Advisory, JobInfo } from "../protocol/types";
import type { PathsEntry, SceneEntry } from "../state/viewData";
import type { PathsData, SceneData, StampLabel } from "./sceneTypes";

export type Tone = "info" | "warn" | "refused" | "muted";

// Why a renderer loaded on demand (the views', the landscape's) could not
// be: a page opened before the app was rebuilt asks for a file the rebuild
// replaced, and the browser says "Failed to fetch dynamically imported
// module"; that case says to reload, any other gives the browser's words.
export function rendererProblem(what: string, e: unknown): string {
  const msg = e instanceof Error ? e.message : String(e);
  if (/dynamically imported module|Importing a module script failed/i.test(msg))
    return `${what} cannot be drawn: the app was updated after this page was opened. Reload the page to draw ${what === "The views" ? "them" : "it"}.`;
  return `${what} cannot be drawn: the renderer could not be loaded (${msg}).`;
}

// A note over the views. An informational note (a pooled surface, a stale
// flight, a preview, paths not drawn) is dismissible: it carries a × that
// hides it for the session until its text changes (board R23 Q12-Q13); a
// refusal, an error and the meshes' "nothing is loaded" are not. Where the
// views are cut is never a note here: a slice's words are a view advisory
// (viewAdvisoriesOf; PI ruling 2026-11-29), so no note is about one view.
export interface Banner {
  key: string;
  text: string;
  tone: Tone;
  dismissible?: boolean;
}

export interface ViewState {
  // The scene to draw; null when nothing is drawn.
  scene: SceneData | null;
  // Shown instead of the tiles when nothing is drawn.
  message: { text: string; tone: Tone } | null;
  banners: Banner[];
  // The paths to draw (null: none), and whether they are the last run's,
  // dimmed while a flight runs.
  paths: PathsData | null;
  pathsDimmed: boolean;
  // Why the Paths layer has nothing to draw, when it has not.
  pathsWhy: string | null;
  // The engine's refusal of the paths' new colors (a recorded channel the
  // run did not record), while the last answer stays drawn; null otherwise.
  pathsRefusal: string | null;
  // The paths' new colors are being read: the last answer stays drawn.
  recoloring: boolean;
  // The line under the tiles.
  status: string;
}

// The View notes' words (the engine's theme tokens, view_notes): the ×'s
// name and tooltip, and where the preview's note stays once hidden.
export interface ViewNoteWords {
  hide: { label: string; title: string };
  preview_kept: string;
}
export const VIEW_NOTES = (themeTokens as unknown as { view_notes: ViewNoteWords }).view_notes;

export const NO_DECK = "No deck loaded. Load one in I/O (1); the views fill when it loads.";
export const READING = "Drawing the electrodes: view.scene is reading the deck (no solve)…";
const FLIGHT = "fly.run";

function isRunning(job: JobInfo | null): boolean {
  return job !== null && ["running", "queued", "pending", "submitted"].includes(job.status);
}

// The scene to draw: the answer, or while a new answer is read for the
// same deck, or after the engine refused one for it, the last one (a redraw
// never blanks the views; a refusal is a banner over them).
function shownScene(entry: SceneEntry | null, deck: string | null): SceneData | null {
  if (entry === null || entry.scene === null) return null;
  if (entry.status === "ok") return entry.scene;
  if ((entry.status === "loading" || (entry.status === "error" && entry.refused)) && entry.deck === deck) return entry.scene;
  return null;
}

// What stays drawn after a refused view.scene (board R8 Capped cuts' words):
// the last 3-D cut, when one is drawn, else the last views.
export function keptText(scene: SceneData): string {
  const cut = scene.cut3d;
  return cut != null && cut.axis != null && cut.text !== "none" ? `The last cut (${cut.text}) stays drawn.` : "The last views stay drawn.";
}

// The view advisories of the scene the View draws now (the engine's
// view.scene or view.mesh_preview advisories, scope "view"): a slice that
// crosses no metal, a slice drawn at the domain's nearest edge, the whole
// assembly's plane (PI ruling 2026-11-29: "it should say where it looked
// and do it anyway ... an advisory and not a full UI notification"). Shown
// with the deck's advisories, never over the views. Only an answer for
// what is drawn now counts: `current` is false while the View draws
// something else (another deck, an edit not yet read, a new cut being
// read), so a slice's advisory goes when the slice or the deck changes.
// Said once per text.
export function viewAdvisoriesOf(entry: SceneEntry | null, current: boolean): Advisory[] {
  if (!current || entry === null || entry.status !== "ok" || entry.scene === null) return [];
  const seen = new Set<string>();
  return (entry.scene.advisories ?? []).filter((a) => {
    if (seen.has(a.text)) return false;
    seen.add(a.text);
    return true;
  });
}

// The notes the views show: those not hidden (hidden: {key: text}, a note
// back once its text changes; board R23 Q12-Q13).
export function shownBanners(banners: readonly Banner[], hidden: Record<string, string> | undefined): Banner[] {
  return banners.filter((b) => !b.dismissible || hidden?.[b.key] !== b.text);
}

export const REFUSED_KEPT ="view.scene refused; the last views stay drawn, the reason above them.";

// The stamp of the metal the views draw under a Draw (the Metal menu's: As
// designed, the declared shapes; As solved, the solver's grid), in the
// engine's words (view.scene draw.stamp_labels); an engine without a Draw
// says the scene's own stamp label. One rule for the stamp chip and the
// status line, so the two never name different metal (charter: the stamp
// always names which is drawn).
export function drawnStampLabel(scene: SceneData, draw: string): StampLabel | undefined {
  return scene.draw?.stamp_labels?.[draw] ?? scene.stamp_label;
}

// The metal's stamp as the screen says it under a Draw, in the engine's
// words (board R14 Q4: "Metal: solved grid · h 0.5 mm"); captures and
// reports keep the stamp itself. Hover and pick read the solver's grid
// under either Draw, so they ask with As solved. An engine without
// stamp_label says the stamp and the pitch.
export function stampWords(scene: SceneData, draw: string): string {
  return drawnStampLabel(scene, draw)?.text ?? `${scene.stamp} at ${scene.pitch_mm} mm`;
}

function sceneStatus(scene: SceneData, reading: boolean, command: string, draw: string): string {
  // the whole assembly: each stage's place, stamp and state, in the
  // engine's words; the preview of the meshes has no field key (nothing is
  // loaded)
  const parts =
    scene.assembly !== undefined
      ? [scene.assembly.status]
      : scene.pending !== undefined
        ? [stampWords(scene, draw), ...scene.notes.slice(0, 1)]
        : [stampWords(scene, draw), ...scene.notes.slice(0, 1), `field key ${scene.field_key}`];
  return (reading ? `${command}: reading ${scene.pending !== undefined ? "the meshes" : "the deck as it stands"} · ` : "") + parts.join(" · ");
}

function pathsPart(paths: PathsData): string {
  const d = paths.decimation;
  // a stage's part of the assembly flight is named as the engine names it
  const name = paths.part !== undefined ? `Paths: ${paths.part.text}` : `Run “${paths.run}”`;
  const run = d !== undefined ? `${name} · ${d.note}` : name;
  // A channel's range goes to the status line, not to a color bar.
  return paths.color_scale !== undefined ? `${paths.color_scale.text} · ${run}` : run;
}

// A tile's words on a stale assembly flight (board R12_Whole_assembly, Q4):
// its paths are drawn dimmed until the next flight, and each tile says why,
// in the Handoff's words.
export function stalePathsNote(drawn: boolean, paths: PathsData | null): string | null {
  return drawn && paths?.stale != null ? `paths dimmed, stale: ${paths.stale}` : null;
}

export const RECOLORING = "Recoloring: asking view.paths for the paths' new colors; the paths keep their colors until it answers.";

// draw: the Draw in force (MetalMenu.useDraw), whose stamp the status line
// says. activeWhy: the engine's reason no run is on display (the state's
// active_why: "no run is stored"), the Paths layer's reason when no run's
// paths are read; a dash when the engine does not say (charter 1c).
export function viewStateOf(deck: string | null, sceneEntry: SceneEntry | null, pathsEntry: PathsEntry | null, job: JobInfo | null, draw: string, activeWhy: string | null = null): ViewState {
  const none = { banners: [], paths: null, pathsDimmed: false, pathsWhy: null, pathsRefusal: null, recoloring: false };
  if (deck === null) return { ...none, scene: null, message: { text: NO_DECK, tone: "muted" }, status: "No deck loaded." };
  // the query that draws the views: view.scene, or the meshes' preview
  const cmd = sceneEntry?.command ?? "view.scene";
  const scene = shownScene(sceneEntry, deck);
  if (scene === null) {
    if (sceneEntry === null || sceneEntry.status === "loading") {
      const deckRead = cmd === "view.scene";
      return {
        ...none,
        scene: null,
        message: { text: deckRead ? READING : `Drawing the meshes: ${cmd} is reading them…`, tone: "muted" },
        status: `${cmd}: reading the ${deckRead ? "deck" : "meshes"}.`,
      };
    }
    const text = sceneEntry.problem ?? `${cmd} gave no reason`;
    return sceneEntry.refused
      ? { ...none, scene: null, message: { text, tone: "refused" }, status: `${cmd} refused; the reason is in the views.` }
      : { ...none, scene: null, message: { text: `The views could not be read: ${text}`, tone: "refused" }, status: `${cmd} failed; the reason is in the views.` };
  }

  const banners: Banner[] = [];
  // the meshes' preview: the engine's banner that nothing is loaded
  if (scene.pending !== undefined) banners.push({ key: "pending", text: scene.pending.banner, tone: "info" });
  // the last views, kept after the engine refused a new read of them
  const kept = sceneEntry?.status === "error" && sceneEntry.refused;
  // (the engine's words after its "view.scene: ", which the frame names)
  if (kept) {
    const said = sceneEntry.problem ?? `${cmd} gave no reason`;
    banners.push({ key: "refused", text: `${cmd} refused: ${said.startsWith(`${cmd}: `) ? said.slice(cmd.length + 2) : said} ${keptText(scene)}`, tone: "refused" });
  }
  if (scene.banner !== null && scene.banner !== "") banners.push({ key: "preview", text: scene.banner, tone: "warn", dismissible: true });
  if (scene.pooled !== null && typeof scene.pooled.note === "string") banners.push({ key: "pooled", text: scene.pooled.note, tone: "info", dismissible: true });

  const flying = isRunning(job) && job?.name === FLIGHT;
  const held = pathsEntry?.paths ?? null;
  // The same run's last drawable answer, held while new colors are read or
  // after they were refused.
  const sameRun = held !== null && pathsEntry !== null && held.drawable && held.run === pathsEntry.run && held.field_key === scene.field_key;
  let paths: PathsData | null = null;
  let pathsWhy: string | null = null;
  let runPart: string | null = null;
  let pathsRefusal: string | null = null;
  let recoloring = false;
  if (pathsEntry === null) {
    pathsWhy = activeWhy ?? "—";
  } else if (pathsEntry.status === "error" && pathsEntry.refused && sameRun) {
    paths = held;
    pathsRefusal = pathsEntry.problem ?? "view.paths gave no reason";
    runPart = `${pathsRefusal} The paths stay ${held.color_phrase ?? "as they were"}. · ${pathsPart(held)}`;
  } else if (pathsEntry.status === "loading" && sameRun) {
    paths = held;
    recoloring = true;
    runPart = `${RECOLORING} · ${pathsPart(held)}`;
  } else if (pathsEntry.status === "error") {
    // a refusal or a failure stays until it is resolved: no ×
    pathsWhy = pathsEntry.refused ? (pathsEntry.problem ?? "") : `The ion paths could not be read: ${pathsEntry.problem ?? ""}`;
    banners.push({ key: "paths", text: pathsWhy, tone: "info" });
  } else if (held !== null && !held.drawable) {
    pathsWhy = held.reason ?? "view.paths says the run is not drawable";
    banners.push({ key: "paths", text: `Paths not drawn: ${pathsWhy}`, tone: "info", dismissible: true });
    // the whole assembly's paths are its last flight's: the engine says why
    // none are drawn
    runPart = held.subject !== undefined ? `Paths not drawn: ${pathsWhy}` : `Paths hidden: run “${held.run}” was flown on another geometry`;
  } else if (held !== null) {
    paths = held;
    runPart = pathsEntry.status === "loading" ? `Reading the paths of run “${pathsEntry.run}” (view.paths)` : pathsPart(held);
    // an assembly flight from before an edit stays drawn, marked stale
    if (held.stale != null) banners.push({ key: "stale-paths", text: held.stale, tone: "warn", dismissible: true });
  } else {
    runPart = `Reading the paths of run “${pathsEntry.run}” (view.paths)`;
  }
  // While a flight runs, its live paths draw over the last run and the
  // status line says how far it is (livePaths.liveShownOf; board
  // R8_Live_paths): no banner.
  const reading = sceneEntry?.status === "loading";
  const status = [kept ? REFUSED_KEPT.replace("view.scene", cmd) : null, runPart, sceneStatus(scene, reading, cmd, draw)].filter((x) => x !== null).join(" · ");
  // a stale assembly flight is drawn dimmed until the next flight (Q4)
  const stale = paths?.stale != null;
  return { scene, message: null, banners, paths, pathsDimmed: flying || stale || (pathsEntry?.status === "loading" && !recoloring), pathsWhy, pathsRefusal, recoloring, status };
}
