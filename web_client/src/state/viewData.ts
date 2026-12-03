// What the View tab draws, read from the engine: view.scene (the deck's
// views, electrodes, marks and colors) and view.paths (the active run's ion
// paths). Arrays are fetched once per geometry_id: a later read sends that id
// as `have`, and when it is still current the engine answers with the
// metadata only and the held arrays are reused. A run's paths are read once
// per run and geometry. Nothing here computes a number for display.

import { ProtocolError } from "../protocol/decode";
import { TransportError, type Transport } from "../protocol/transport";
import type { CommandInfo, EngineState, JobInfo } from "../protocol/types";
import type { DensityData, FieldData, PathsData, SceneArrays, SceneData } from "../viewport/sceneTypes";
import { densityOf, fieldOf, heldCovers, pathsOf, resolveArrays, sceneArraysOf, sceneMetaOf, sceneOf } from "../viewport/wire";
import { colorChoicesOf, pathPaletteId } from "./colorChoices";
import { withLabels } from "./commands";
import type { Raw } from "./deck";
import { LIVE_MIN_GAP_MS, flightRunning, liveDue, liveProgressOf, mergeLive, type LiveEntry } from "./livePaths";
import { MESH_PREVIEW_DECK, PREVIEW_COMMAND } from "./meshes";

export const SCENE_COMMAND = "view.scene";
export const PATHS_COMMAND = "view.paths";
export const FIELD_COMMAND = "view.field";
export const DENSITY_COMMAND = "view.density";
export const DENSITY_CACHE_SIZE = 8;

// How many geometries' arrays, runs' paths and field layers are held (the
// newest kept).
export const GEOMETRY_CACHE_SIZE = 4;
export const PATHS_CACHE_SIZE = 8;
export const FIELD_CACHE_SIZE = 8;

export type ReadStatus = "loading" | "ok" | "error";

export interface SceneEntry {
  // The engine state the read belongs to (sceneKeyOf).
  key: string;
  // The deck it was read for, and that deck's deck_serial (a new deck
  // moves it, whatever its name).
  deck: string | null;
  serial?: number | null;
  status: ReadStatus;
  // The answer; while a new read is in flight, or after the engine refused
  // a read for the same deck, the last answer held.
  scene: SceneData | null;
  // The engine's words when it refused, or what failed.
  problem: string | null;
  refused: boolean;
  // The query that drew it: view.scene, or view.mesh_preview for the
  // meshes of I/O › Meshes before a deck is made of them (absent: view.scene).
  command?: string;
  // The scene whose menus (the Cut menu's planes and openings, the views'
  // section cuts) the next request's cuts are checked against, while
  // `scene` is null: after a read that failed for the same deck, the last
  // answer's. A failure draws nothing, but the cut chosen from those menus
  // still stands, so the request after it asks the same cut and its key
  // matches the failed one: it is not asked again until the cut, the deck
  // or the deck's state changes. Without it, the cut would be dropped from
  // the next request (no menu offers it), that answer would bring the menu
  // back, the cut would be asked again and fail again, without end.
  menus?: SceneData | null;
}

// The scene the cuts of the next view.scene request are built against
// (SceneEntry.menus): the answer, or after a failure the last one's.
export function menusOf(entry: SceneEntry | null): SceneData | null {
  return entry === null ? null : (entry.scene ?? entry.menus ?? null);
}

export interface PathsEntry {
  key: string;
  run: string;
  status: ReadStatus;
  // The answer; while a new read is in flight, the last answer held.
  paths: PathsData | null;
  problem: string | null;
  refused: boolean;
}

// The field layer as read (view.field): the request's key, the answer
// (null while a new answer is read: the old cut is not drawn at the new
// one), and the engine's words when it refused or what failed.
export interface FieldEntry {
  key: string;
  status: ReadStatus;
  field: FieldData | null;
  problem: string | null;
  refused: boolean;
}

// The engine state a scene read belongs to: the deck, its history (every
// edit), and the raster and solve stages (a solve swaps the preview for the
// solved labels). Null when no deck is loaded.
export function sceneKeyOf(state: EngineState | null): string | null {
  if (state === null || state.deck === null) return null;
  const p = state.pipeline;
  return [state.deck, state.history_length, p["raster"]?.status ?? "", p["solve"]?.status ?? ""].join("\u0000");
}

// The key of the scene the View draws now: the meshes' preview, by what it
// is asked (previewArgs, while I/O › Meshes draws one), else the loaded
// deck's, by its engine state and the cuts asked; null with neither. A
// held scene (SceneEntry.key) is the answer for what is drawn now only
// when its key is this one.
export function viewSceneKeyOf(state: EngineState | null, previewArgs: Raw | null, cuts: Raw): string | null {
  if (previewArgs !== null) return [MESH_PREVIEW_DECK, JSON.stringify(previewArgs)].join("\u0000");
  const scene = sceneKeyOf(state);
  return scene === null ? null : [scene, JSON.stringify(cuts)].join("\u0000");
}

// The key of a field read: the scene's engine state, the drive the field
// is weighted with (the Weights stage and its signature: a re-weight draws
// anew), and every argument sent (quantity, drive, range, lines, cuts).
// Settings that change only how the client draws (shading, opacity, the
// theme) are not in it: they send no request.
export function fieldKeyOf(state: EngineState | null, args: Raw): string | null {
  const scene = sceneKeyOf(state);
  if (scene === null || state === null) return null;
  const sig = (state["signatures"] as Record<string, unknown> | undefined)?.["weights"];
  return [scene, state.pipeline["weights"]?.status ?? "", typeof sig === "string" ? sig : "", JSON.stringify(args)].join("\u0000");
}

// A command's arguments with every value equal to its schema default left
// out, so the request is the engine's default wherever the user kept it.
export function withoutDefaults(info: CommandInfo | undefined, args: Raw): Raw {
  const props = info?.schema.properties ?? {};
  return Object.fromEntries(Object.entries(args).filter(([k, v]) => props[k]?.default !== v));
}

class Lru<V> {
  private readonly items = new Map<string, V>();
  constructor(private readonly size: number) {}
  get(k: string): V | undefined {
    const v = this.items.get(k);
    if (v !== undefined) {
      this.items.delete(k);
      this.items.set(k, v);
    }
    return v;
  }
  set(k: string, v: V): void {
    this.items.delete(k);
    this.items.set(k, v);
    while (this.items.size > this.size) {
      const first = this.items.keys().next();
      if (first.done === true) break;
      this.items.delete(first.value);
    }
  }
}

type Answer<T> = { ok: true; value: T } | { ok: false; problem: string; refused: boolean } | { ok: "refetch" };

function problemOf(e: unknown): string {
  if (e instanceof TransportError || e instanceof ProtocolError || e instanceof Error) return e.message;
  return String(e);
}

export interface ViewHost {
  transport: Transport;
  getState(): {
    state: EngineState | null;
    viewScene: SceneEntry | null;
    viewPaths: PathsEntry | null;
    viewFieldEntry: FieldEntry | null;
    viewLive: LiveEntry | null;
    viewDensity: DensityEntry | null;
    job: JobInfo | null;
    // What view.density is asked for beyond the run and the scheme, or null
    // when the paths are not drawn as a density.
    densityArgs(): Raw | null;
    command(name: string): CommandInfo | undefined;
    // the palettes, and Name species by (undefined: the engine's default)
    prefs: { palette: string; ionLabels?: string };
    // The cuts view.scene takes ({} when none was moved).
    sceneArgs(): Raw;
    // What view.field is asked for, or null when the layer is off (or the
    // engine has none).
    fieldArgs(): Raw | null;
    // What view.paths is asked for beyond the scheme: the Paths menu's
    // color settings.
    pathArgs(): Raw;
    // The run whose paths are drawn: the active run, or under View › Show
    // › Whole assembly the last assembly flight ("" before one).
    pathsRun(): string | null;
    // What view.mesh_preview is asked for while the View draws the meshes
    // of I/O › Meshes in place of the loaded deck; null otherwise.
    meshPreviewArgs(): Raw | null;
  };
  setView(patch: { viewScene?: SceneEntry | null; viewPaths?: PathsEntry | null; viewFieldEntry?: FieldEntry | null; viewLive?: LiveEntry | null; viewDensity?: DensityEntry | null }): void;
  // A read that failed: shown in the views and in the activity.
  readFailed(what: string, message: string): void;
}

export interface ViewLoader {
  ensureView(): Promise<void>;
  // Asks view.paths live for the ions finished since the batch held, when
  // the flight's progress says more have finished (livePaths.liveDue).
  ensureLive(): Promise<void>;
}

// The path density as read (view.density): the request's key, the answer
// (the last one held while a new one is read), and the engine's words when
// it refused or what failed.
export interface DensityEntry {
  key: string;
  run: string;
  status: ReadStatus;
  density: DensityData | null;
  problem: string | null;
  refused: boolean;
}

export function createViewLoader(host: ViewHost): ViewLoader {
  const { transport } = host;
  const geometry = new Lru<SceneArrays>(GEOMETRY_CACHE_SIZE);
  const runs = new Lru<PathsData>(PATHS_CACHE_SIZE);
  const fields = new Lru<FieldData>(FIELD_CACHE_SIZE);
  const densities = new Lru<DensityData>(DENSITY_CACHE_SIZE);
  // The geometry_id of the last scene read in full or reused.
  let heldGeometry: string | null = null;
  let sceneToken = 0;
  let pathsToken = 0;
  let fieldToken = 0;
  let densityToken = 0;

  const missing = (name: string) => `${name} is not in the engine's command registry, so the views cannot be read`;

  async function askScene(args: Raw, command: string = SCENE_COMMAND): Promise<Answer<SceneData>> {
    const env = await transport.command(command, args);
    if (!env.ok) return { ok: false, problem: env.message, refused: env.kind === "refused" };
    const result = env.result as Record<string, unknown>;
    const meta = sceneMetaOf(result);
    if (meta.arrays_omitted) {
      const held = geometry.get(meta.geometry_id);
      if (held === undefined || !heldCovers(result, held)) return { ok: "refetch" };
      return { ok: true, value: sceneOf(meta, held) };
    }
    const arrays = sceneArraysOf((await resolveArrays(transport, result)) as Record<string, unknown>);
    geometry.set(meta.geometry_id, arrays);
    return { ok: true, value: sceneOf(meta, arrays) };
  }

  // The scene for `key`: the loaded deck's (view.scene, with the cuts), or
  // the preview of the meshes before a deck is made of them
  // (view.mesh_preview, which takes no `have`: its arrays are read in full,
  // and cached by geometry_id as a deck's).
  async function loadScene(key: string, deck: string | null, cuts: Raw, command: string = SCENE_COMMAND): Promise<void> {
    const token = ++sceneToken;
    const prev = host.getState().viewScene;
    const preview = command !== SCENE_COMMAND;
    // the deck asked of; a scene held keeps the serial of the deck it drew
    const serial = preview ? null : (host.getState().state?.deck_serial ?? null);
    // while it is read, the last scene stays drawn, never the preview's for
    // a deck's or a deck's for the preview's
    const sameQuery = prev !== null && (prev.command ?? SCENE_COMMAND) === command;
    const held = sameQuery ? prev.scene : null;
    // the menus the cuts were checked against (SceneEntry.menus), kept for
    // the same deck (a new deck, even of the same name, keeps none)
    const menus = sameQuery ? menusOf(prev) : null;
    const sameDeck = prev !== null && prev.deck === deck && prev.serial === serial;
    host.setView({ viewScene: { key, deck, serial: prev?.serial ?? null, status: "loading", scene: held, menus, problem: null, refused: false, command } });
    // a failure draws nothing; for the same deck it keeps the menus, so the
    // cut that failed is not dropped and asked again in a loop
    const failed = (problem: string): SceneEntry => ({ key, deck, serial: sameDeck ? serial : null, status: "error", scene: null, menus: sameDeck ? menus : null, problem, refused: false, command });
    let entry: SceneEntry;
    if (host.getState().command(command) === undefined) {
      entry = failed(missing(command));
    } else {
      try {
        let answer = await askScene(heldGeometry !== null && !preview ? { ...cuts, have: heldGeometry } : cuts, command);
        // Held arrays that do not cover the answer: read them in full.
        if (answer.ok === "refetch") answer = await askScene(cuts, command);
        if (answer.ok === true) {
          if (!preview) heldGeometry = answer.value.geometry_id;
          entry = { key, deck, serial, status: "ok", scene: answer.value, problem: null, refused: false, command };
        } else if (answer.ok === false && answer.refused) {
          // a refusal for the same deck keeps the last views drawn, the
          // reason over them (board R11 View leftovers, as R8 drew it); a
          // new deck (even of the same name) keeps none
          entry = { key, deck, serial: sameDeck ? serial : null, status: "error", scene: sameDeck ? prev.scene : null, menus: sameDeck ? menus : null, problem: answer.problem, refused: true, command };
        } else if (answer.ok === false) {
          entry = failed(answer.problem);
        } else {
          entry = failed(`${command} left its arrays out twice`);
        }
      } catch (e) {
        entry = failed(problemOf(e));
      }
    }
    if (token !== sceneToken) return;
    host.setView({ viewScene: entry });
    if (entry.status === "error" && !entry.refused) host.readFailed(`The views (${command})`, entry.problem ?? "");
  }

  // The preview of the meshes (I/O › Meshes): drawn in the View's tiles
  // in place of the loaded deck, with no paths, field or density over it
  // (they belong to the deck; read again, from their caches, once the
  // View draws the deck again).
  async function ensurePreview(args: Raw): Promise<void> {
    const s = host.getState();
    if (s.viewPaths !== null || s.viewFieldEntry !== null || s.viewDensity !== null) host.setView({ viewPaths: null, viewFieldEntry: null, viewDensity: null });
    const key = viewSceneKeyOf(s.state, args, {});
    if (key !== null && s.viewScene?.key !== key) await loadScene(key, MESH_PREVIEW_DECK, args, PREVIEW_COMMAND);
  }

  async function askPaths(args: Raw): Promise<Answer<PathsData>> {
    const env = await transport.command(PATHS_COMMAND, args);
    if (!env.ok) return { ok: false, problem: env.message, refused: env.kind === "refused" };
    const result = env.result as Record<string, unknown>;
    const resolved = result["drawable"] === true ? await resolveArrays(transport, result) : result;
    return { ok: true, value: pathsOf(resolved) };
  }

  async function ensurePaths(): Promise<void> {
    const s = host.getState();
    const scene = s.viewScene;
    const run = s.pathsRun();
    if (scene === null || scene.status !== "ok" || scene.scene === null) return;
    if (run === null) {
      if (s.viewPaths !== null) host.setView({ viewPaths: null });
      return;
    }
    const info = s.command(PATHS_COMMAND);
    // Asked in the path palette (board R7_Palettes), so the series and a
    // One color swatch's slot are the colors the Paths menu offers; the
    // series named as Name species by says (board R10_Ion_labels).
    const args = withLabels(info, withoutDefaults(info, { scheme: pathPaletteId(colorChoicesOf(s.prefs)), ...s.pathArgs() }), s.prefs.ionLabels);
    // An assembly flight turns stale with an edit that keeps its run name and
    // the metal's key (a drive, the beam): the flight's state is in the key,
    // so the paths are read again and say so (board R12_Whole_assembly Q4).
    const flown = s.state?.assembly?.pipeline?.fly;
    const key = [run, scene.scene.field_key, JSON.stringify(args), flown?.status === "stale" ? (flown.reason ?? "") : ""].join("\u0000");
    if (s.viewPaths?.key === key) return;
    const cached = runs.get(key);
    if (cached !== undefined) {
      host.setView({ viewPaths: { key, run, status: "ok", paths: cached, problem: null, refused: false } });
      return;
    }
    const token = ++pathsToken;
    host.setView({ viewPaths: { key, run, status: "loading", paths: s.viewPaths?.paths ?? null, problem: null, refused: false } });
    let entry: PathsEntry;
    if (info === undefined) {
      entry = { key, run, status: "error", paths: null, problem: missing(PATHS_COMMAND), refused: false };
    } else {
      try {
        const answer = await askPaths(args);
        if (answer.ok === true) {
          runs.set(key, answer.value);
          entry = { key, run, status: "ok", paths: answer.value, problem: null, refused: false };
        } else if (answer.ok === false) {
          // A refusal keeps the answer held (the paths stay in their last
          // colors when a recorded channel is refused); a failure keeps none.
          entry = { key, run, status: "error", paths: answer.refused ? (s.viewPaths?.paths ?? null) : null, problem: answer.problem, refused: answer.refused };
        } else {
          entry = { key, run, status: "error", paths: null, problem: "view.paths answered without its arrays", refused: false };
        }
      } catch (e) {
        entry = { key, run, status: "error", paths: null, problem: problemOf(e), refused: false };
      }
    }
    if (token !== pathsToken) return;
    host.setView({ viewPaths: entry });
    if (entry.status === "error" && !entry.refused) host.readFailed("The ion paths (view.paths)", entry.problem ?? "");
  }

  // The flight has ended and the run's paths are read (or refused): the
  // stored run replaces the live paths in one swap, never a blank frame.
  function settleLive(): void {
    const s = host.getState();
    if (s.viewLive === null || flightRunning(s.job) || s.viewPaths?.status === "loading") return;
    host.setView({ viewLive: null });
  }

  // The live paths of the running flight: the batch finished since the one
  // held, joined onto it. A change of the paths' colors starts the set
  // afresh (since 0), so every batch held is in one coloring.
  async function ensureLive(): Promise<void> {
    const s = host.getState();
    const progress = liveProgressOf(s.job);
    const info = s.command(PATHS_COMMAND);
    if (progress === null || info === undefined || !flightRunning(s.job)) return;
    const colors = withLabels(info, withoutDefaults(info, { scheme: pathPaletteId(colorChoicesOf(s.prefs)), ...s.pathArgs() }), s.prefs.ionLabels);
    const key = JSON.stringify(colors);
    const sameRun = s.viewLive !== null && s.viewLive.run === progress.run ? s.viewLive : null;
    const prev = sameRun !== null && sameRun.key === key ? sameRun : null;
    // New colors (the Paths menu during a flight, board R11 View leftovers)
    // re-read every finished ion; the live paths drawn keep their colors
    // until the answer, and after a refusal.
    const shown = prev?.paths ?? sameRun?.paths ?? null;
    const now = Date.now();
    if (!liveDue(prev, progress, now)) return;
    // a recolor waits as any live read does: one in flight, one a second
    if (prev === null && sameRun !== null && (sameRun.status === "asking" || now - sameRun.askedAt < LIVE_MIN_GAP_MS)) return;
    const held = prev?.held ?? 0;
    const base = { run: progress.run, key, askedAt: now };
    host.setView({ viewLive: { ...base, held, status: "asking", paths: shown, problem: null, refused: false } });
    let next: LiveEntry;
    try {
      const env = await transport.command(PATHS_COMMAND, withoutDefaults(info, { ...colors, live: true, since: held }));
      if (!env.ok) {
        next = { ...base, held, status: "error", paths: shown, problem: env.message, refused: env.kind === "refused" };
      } else {
        const batch = pathsOf(await resolveArrays(transport, env.result));
        next = { ...base, held: batch.live?.done ?? held, status: "ok", paths: mergeLive(prev?.paths ?? null, batch), problem: null, refused: false };
      }
    } catch (e) {
      next = { ...base, held, status: "error", paths: shown, problem: problemOf(e), refused: false };
    }
    // A newer flight, or new colors, replaced this request meanwhile.
    const cur = host.getState().viewLive;
    if (cur === null || cur.run !== next.run || cur.key !== next.key) return;
    host.setView({ viewLive: next });
    if (next.status === "error" && !next.refused) host.readFailed("The live paths (view.paths live)", next.problem ?? "");
  }

  async function askDensity(args: Raw): Promise<Answer<DensityData>> {
    const env = await transport.command(DENSITY_COMMAND, args);
    if (!env.ok) return { ok: false, problem: env.message, refused: env.kind === "refused" };
    const result = env.result as Record<string, unknown>;
    return { ok: true, value: densityOf(result["drawable"] === true ? await resolveArrays(transport, result) : result) };
  }

  // The active run's density while the paths are drawn as one (Paths ›
  // Draw as Density): asked once per run, geometry and settings, answered
  // from the cache after.
  async function ensureDensity(): Promise<void> {
    const s = host.getState();
    const extra = s.densityArgs();
    const run = s.state?.active ?? null;
    const scene = s.viewScene;
    if (extra === null || run === null) {
      if (s.viewDensity !== null) host.setView({ viewDensity: null });
      return;
    }
    if (scene === null || scene.status !== "ok" || scene.scene === null) return;
    const info = s.command(DENSITY_COMMAND);
    const args = withLabels(info, withoutDefaults(info, { scheme: pathPaletteId(colorChoicesOf(s.prefs)), ...extra }), s.prefs.ionLabels);
    const key = [run, scene.scene.field_key, JSON.stringify(args)].join("\u0000");
    if (s.viewDensity?.key === key) return;
    const cached = densities.get(key);
    if (cached !== undefined) {
      host.setView({ viewDensity: { key, run, status: "ok", density: cached, problem: null, refused: false } });
      return;
    }
    const token = ++densityToken;
    host.setView({ viewDensity: { key, run, status: "loading", density: s.viewDensity?.density ?? null, problem: null, refused: false } });
    let entry: DensityEntry;
    if (info === undefined) {
      entry = { key, run, status: "error", density: null, problem: missing(DENSITY_COMMAND), refused: false };
    } else {
      try {
        const answer = await askDensity(args);
        if (answer.ok === true) {
          densities.set(key, answer.value);
          entry = { key, run, status: "ok", density: answer.value, problem: null, refused: false };
        } else if (answer.ok === false) {
          entry = { key, run, status: "error", density: null, problem: answer.problem, refused: answer.refused };
        } else {
          entry = { key, run, status: "error", density: null, problem: "view.density answered without its arrays", refused: false };
        }
      } catch (e) {
        entry = { key, run, status: "error", density: null, problem: problemOf(e), refused: false };
      }
    }
    if (token !== densityToken) return;
    host.setView({ viewDensity: entry });
    if (entry.status === "error" && !entry.refused) host.readFailed("The path density (view.density)", entry.problem ?? "");
  }

  async function askField(args: Raw): Promise<Answer<FieldData>> {
    const env = await transport.command(FIELD_COMMAND, args);
    if (!env.ok) return { ok: false, problem: env.message, refused: env.kind === "refused" };
    return { ok: true, value: fieldOf(await resolveArrays(transport, env.result)) };
  }

  // The field layer for the settings and cuts as they stand: asked of the
  // engine once per key (fieldKeyOf), answered from the cache after. Off
  // (or an engine without the layer) reads nothing.
  async function ensureField(): Promise<void> {
    const s = host.getState();
    const args = s.fieldArgs();
    if (args === null) {
      if (s.viewFieldEntry !== null) host.setView({ viewFieldEntry: null });
      return;
    }
    if (s.viewScene?.status !== "ok") return;
    const info = s.command(FIELD_COMMAND);
    const sent = withoutDefaults(info, args);
    const key = fieldKeyOf(s.state, sent);
    if (key === null || s.viewFieldEntry?.key === key) return;
    const cached = fields.get(key);
    if (cached !== undefined) {
      host.setView({ viewFieldEntry: { key, status: "ok", field: cached, problem: null, refused: false } });
      return;
    }
    const token = ++fieldToken;
    host.setView({ viewFieldEntry: { key, status: "loading", field: null, problem: null, refused: false } });
    let entry: FieldEntry;
    if (info === undefined) {
      entry = { key, status: "error", field: null, problem: missing(FIELD_COMMAND), refused: false };
    } else {
      try {
        const answer = await askField(sent);
        if (answer.ok === true) {
          fields.set(key, answer.value);
          entry = { key, status: "ok", field: answer.value, problem: null, refused: false };
        } else if (answer.ok === false) {
          entry = { key, status: "error", field: null, problem: answer.problem, refused: answer.refused };
        } else {
          entry = { key, status: "error", field: null, problem: "view.field answered without its arrays", refused: false };
        }
      } catch (e) {
        entry = { key, status: "error", field: null, problem: problemOf(e), refused: false };
      }
    }
    if (token !== fieldToken) return;
    host.setView({ viewFieldEntry: entry });
    if (entry.status === "error" && !entry.refused) host.readFailed("The field layer (view.field)", entry.problem ?? "");
  }

  return {
    async ensureView() {
      const s = host.getState();
      const preview = s.meshPreviewArgs();
      if (preview !== null) {
        await ensurePreview(preview);
        return;
      }
      if (sceneKeyOf(s.state) === null) {
        if (s.viewScene !== null || s.viewPaths !== null || s.viewFieldEntry !== null) host.setView({ viewScene: null, viewPaths: null, viewFieldEntry: null });
        return;
      }
      const cuts = s.sceneArgs();
      const key = viewSceneKeyOf(s.state, null, cuts);
      if (key !== null && s.viewScene?.key !== key) await loadScene(key, s.state?.deck ?? null, cuts);
      await ensurePaths();
      settleLive();
      await ensureField();
      await ensureDensity();
    },
    ensureLive,
  };
}
