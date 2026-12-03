// Live paths (board R8_Live_paths): while fly.run flies, the client asks
// view.paths live for the ions finished since the batch it holds, at most
// one request in flight and at most one a second, each time the flight's
// progress reports more finished ions than it holds. The batches are joined
// here into one answer, packaging only: arrays appended, each batch's series
// matched to the held ones by the engine's series key, nothing computed.
// The run they belong to lands as a stored run and replaces them in one
// swap (status.ts keeps them drawn until that run's paths are read).

import type { JobInfo } from "../protocol/types";
import { LAST_RUN_HIDDEN } from "./pathLook";
import type { Nd, PathsData, SeriesInfo } from "../viewport/sceneTypes";

// The shortest gap between two live requests (ms).
export const LIVE_MIN_GAP_MS = 1000;

export type LiveStatus = "asking" | "ok" | "error";

export interface LiveEntry {
  // The run the flight is stored under (the engine's live.run).
  run: string;
  // The color arguments every batch held was asked in.
  key: string;
  // The finished ions the client holds (the done of the last answer).
  held: number;
  status: LiveStatus;
  // The batches so far, joined; null before the first lands.
  paths: PathsData | null;
  // The engine's words when it refused, or what failed.
  problem: string | null;
  refused: boolean;
  // When the last request was sent (ms, Date.now()).
  askedAt: number;
}

// What a flight's progress says about its live paths (dispatch.progress):
// the run, the ions view.paths live can read, whether trajectories are kept
// and, when not, the engine's reason.
export interface LiveProgress {
  run: string;
  done: number;
  total: number;
  keep_traj: boolean;
  note: string | null;
}

export function liveProgressOf(job: JobInfo | null): LiveProgress | null {
  const live = job?.progress?.["live"];
  if (typeof live !== "object" || live === null) return null;
  const l = live as Record<string, unknown>;
  if (typeof l["run"] !== "string" || typeof l["done"] !== "number" || typeof l["total"] !== "number") return null;
  return { run: l["run"], done: l["done"], total: l["total"], keep_traj: l["keep_traj"] === true, note: typeof l["note"] === "string" ? l["note"] : null };
}

// The fate counts of the ions done so far, in the engine's words.
export function liveFatesOf(job: JobInfo | null): Record<string, number> | null {
  const f = job?.progress?.["fates"];
  return typeof f === "object" && f !== null ? (f as Record<string, number>) : null;
}

// Whether a request for more live paths is due: the flight reports more
// finished ions than the client holds, keeps trajectories, no request is in
// flight and the last was sent at least LIVE_MIN_GAP_MS ago.
export function liveDue(entry: LiveEntry | null, progress: LiveProgress | null, now: number): boolean {
  if (progress === null || !progress.keep_traj) return false;
  if (entry === null || entry.run !== progress.run) return progress.done > 0;
  if (entry.status === "asking" || entry.refused) return false;
  return progress.done > entry.held && now - entry.askedAt >= LIVE_MIN_GAP_MS;
}

function concat<T extends Float32Array | Int16Array | Int32Array>(a: Nd<T>, b: Nd<T>, ctor: { new (n: number): T }): Nd<T> {
  const out = new ctor(a.data.length + b.data.length);
  out.set(a.data, 0);
  out.set(b.data, a.data.length);
  const rest = a.shape.slice(1);
  return { data: out, shape: [(a.shape[0] ?? 0) + (b.shape[0] ?? 0), ...rest] };
}

// One per-path or per-record array of both sets joined, or null when either
// set lacks it (a set never carries it for some paths only).
function joined<T extends Float32Array | Int16Array | Int32Array>(a: Nd<T> | null | undefined, b: Nd<T> | null | undefined, ctor: { new (n: number): T }): Nd<T> | null {
  return a == null || b == null ? null : concat(a, b, ctor);
}

// A batch joined onto the batches held: positions, the derived radius,
// fates, each path's ion number, each record's time and (colored by a
// channel) its value appended, so a live path is hovered and picked like a
// stored one; offsets continued; each path's series renumbered by the
// engine's series key into the held list (a key not held yet is added in
// the batch's order). The statement (decimation, live, legend) is the
// newest batch's. A batch of another run starts afresh.
export function mergeLive(held: PathsData | null, batch: PathsData): PathsData {
  const b = batch.arrays;
  if (held === null || held.arrays === null || held.run !== batch.run || b === null) return batch;
  const a = held.arrays;
  const info: SeriesInfo[] = [...(held.series_info ?? [])];
  const remap = (batch.series_info ?? []).map((s) => {
    const at = info.findIndex((x) => x.key === s.key);
    if (at >= 0) return at;
    info.push(s);
    return info.length - 1;
  });
  const series = new Int16Array(a.series.data.length + b.series.data.length);
  series.set(a.series.data, 0);
  b.series.data.forEach((s, i) => {
    series[a.series.data.length + i] = remap[s] ?? s;
  });
  const total = a.offsets.data[a.offsets.data.length - 1] ?? 0;
  const offsets = new Int32Array(a.offsets.data.length + b.offsets.data.length - 1);
  offsets.set(a.offsets.data, 0);
  for (let i = 1; i < b.offsets.data.length; i++) offsets[a.offsets.data.length + i - 1] = total + b.offsets.data[i]!;
  const derived: Record<string, Nd<Float32Array>> = {};
  for (const [k, v] of Object.entries(a.derived)) {
    const w = b.derived[k];
    if (w !== undefined) derived[k] = concat(v, w, Float32Array);
  }
  return {
    ...batch,
    n_paths: held.n_paths + batch.n_paths,
    series_info: info,
    fate_names: { ...(held.fate_names ?? {}), ...(batch.fate_names ?? {}) },
    end_marks: { ...(held.end_marks ?? {}), ...(batch.end_marks ?? {}) },
    arrays: {
      positions: concat(a.positions, b.positions, Float32Array),
      derived,
      offsets: { data: offsets, shape: [offsets.length] },
      series: { data: series, shape: [series.length] },
      fate: concat(a.fate, b.fate, Int16Array),
      values: joined(a.values, b.values, Float32Array),
      ion: joined(a.ion, b.ion, Int32Array),
      times: joined(a.times, b.times, Float32Array),
    },
  };
}

// What hover and picking read in a view: a flight's live paths while they
// are drawn (Show › Paths on, a batch held), under the run they are stored
// as; else the run's paths and run. The live paths are drawn on top of the
// last run, so they are the ones under the pointer.
export function livePickOf(live: LiveShown, pathsOn: boolean, paths: PathsData | null, run: string | null): { paths: PathsData | null; run: string | null; live: boolean } {
  const held = pathsOn && live.paths !== null && live.paths.arrays !== null ? live.paths : null;
  return held === null ? { paths, run, live: false } : { paths: held, run: held.run, live: true };
}

// The paths drawn of a live set: how many it holds.
export function livePathCount(paths: PathsData | null): number {
  const off = paths?.arrays?.offsets.data;
  return off === undefined ? 0 : Math.max(0, off.length - 1);
}

// What the views draw of a flight: the live paths (the batches held, while
// the flight runs and after it, until its stored run's paths are read),
// whether the last run is hidden under them (Last run: Hidden, once the
// first batch has landed), the tile captions' badge, and the status line's
// flight part (null when no flight runs).
export interface LiveShown {
  paths: PathsData | null;
  hideLast: boolean;
  badge: string | null;
  status: string | null;
}

export function liveShownOf(entry: LiveEntry | null, job: JobInfo | null, lastRun: string, lastRunLabel: string): LiveShown {
  const flying = flightRunning(job);
  const progress = flying ? liveProgressOf(job) : null;
  const paths = entry !== null && (progress === null || entry.run === progress.run) ? entry.paths : null;
  const n = livePathCount(paths);
  const hideLast = lastRun === LAST_RUN_HIDDEN && n > 0;
  const of = progress !== null ? ` · ${progress.done} of ${progress.total}` : "";
  const last = `the last run ${lastRunLabel.toLowerCase()}`;
  const waiting = `Flying: ${FLIGHT} is running; its live paths draw as the ions finish, at its progress reports · ${last}`;
  return {
    paths,
    hideLast,
    badge: n > 0 ? `live, not stored${of}`.toUpperCase() : null,
    status: !flying ? null : progress === null ? waiting : liveStatusText(progress, liveFatesOf(job), entry, last),
  };
}

// The flight job is running (its live paths can be read).
export function flightRunning(job: JobInfo | null): boolean {
  return job !== null && job.name === FLIGHT && ["running", "queued", "pending", "submitted"].includes(job.status);
}

const FLIGHT = "fly.run";

// The status line's flight part (board R8_Live_paths question 6): the ions
// done of the total with their fates counted in the engine's words, and the
// live paths drawn with the engine's statement of their thinning.
export function liveStatusText(progress: LiveProgress, fates: Record<string, number> | null, live: LiveEntry | null, lastRun: string): string {
  const counts = fates === null ? "" : Object.entries(fates).map(([name, n]) => `${n} ${name}`).join(", ");
  const head = `Flying run “${progress.run}”: ${progress.done} of ${progress.total} ions${counts !== "" ? ` (${counts})` : ""}`;
  if (!progress.keep_traj) return `${head} · ${progress.note ?? "—"}`;
  const n = livePathCount(live?.paths ?? null);
  const drawn = live?.refused ? `live paths refused: ${live.problem ?? ""}` : n === 0 ? "live paths draw as the ions finish (view.paths live)" : `live: ${n} paths (view.paths live, not stored) · ${live?.paths?.decimation?.note ?? ""}`;
  return `${head} · ${drawn} · ${lastRun}`;
}
