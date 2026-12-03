// The shell's layout as data: one versioned record per workspace (where the
// workspace panel sits, panel sizes, collapse states, view layout preset),
// kept in the engine's active preference profile (profiles.ts; this
// browser's storage only until it is carried over once), never in the deck.
// A record is validated whole
// when read: a bad or older one is reported and replaced by the defaults,
// never applied in part. Entries this client does not know (a panel it no
// longer has, a workspace it does not show) are kept and written back
// unchanged.

import { INSPECTOR_POSITIONS, VIEW_LAYOUTS, type InspectorPosition, type Validated, type ViewLayout } from "./prefs";

export const LAYOUT_KEY = "ion_gym.layout";
// The container's version (its shape: {version, workspaces}).
export const LAYOUT_VERSION = 1;
// Each record's version: 2 since the workspace panel replaced the browser
// and inspector column.
export const RECORD_VERSION = 2;
// The record used by every workspace when per-workspace memory is off.
export const SHARED_LAYOUT = "*";

// Panel sizes in CSS pixels; null means the default from the theme tokens.
export interface PanelSizes {
  panelWidth: number | null;
  bottomHeight: number | null;
  [panel: string]: number | null;
}

export interface Collapsed {
  panel: boolean;
  pipeline: boolean;
  [panel: string]: boolean;
}

export interface LayoutRecord {
  version: number;
  // Where the workspace panel sits: left (default), right, or under the views.
  panel: InspectorPosition;
  sizes: PanelSizes;
  collapsed: Collapsed;
  viewLayout: ViewLayout;
  // True once the user chose the view layout in this workspace (a layout
  // button or Preferences); until then the engine's default for the deck
  // kind applies. Absent in older records: not chosen.
  viewLayoutChosen?: boolean;
  [key: string]: unknown;
}

export interface LayoutContainer {
  version: number;
  workspaces: Record<string, unknown>;
  [key: string]: unknown;
}

export const SIZE_LIMITS: Record<"panelWidth" | "bottomHeight", [number, number]> = {
  panelWidth: [220, 900],
  bottomHeight: [120, 720],
};

export function defaultLayout(panel: InspectorPosition, viewLayout: ViewLayout): LayoutRecord {
  return {
    version: RECORD_VERSION,
    panel,
    sizes: { panelWidth: null, bottomHeight: null },
    collapsed: { panel: false, pipeline: false },
    viewLayout,
  };
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function validSizes(v: unknown): Validated<PanelSizes> {
  if (!isObject(v)) return { ok: false, problem: "sizes is not an object" };
  for (const [k, x] of Object.entries(v)) {
    if (x !== null && !(typeof x === "number" && Number.isFinite(x) && x >= 0)) {
      return { ok: false, problem: `size ${k} is ${JSON.stringify(x)}, not a non-negative number or null` };
    }
  }
  for (const k of Object.keys(SIZE_LIMITS) as (keyof typeof SIZE_LIMITS)[]) {
    if (!(k in v)) return { ok: false, problem: `size ${k} is missing` };
    const x = v[k];
    const [lo, hi] = SIZE_LIMITS[k];
    if (typeof x === "number" && (x < lo || x > hi)) return { ok: false, problem: `size ${k} = ${x} is outside ${lo} to ${hi}` };
  }
  return { ok: true, value: v as PanelSizes };
}

function validCollapsed(v: unknown): Validated<Collapsed> {
  if (!isObject(v)) return { ok: false, problem: "collapsed is not an object" };
  for (const [k, x] of Object.entries(v)) {
    if (typeof x !== "boolean") return { ok: false, problem: `collapsed ${k} is ${JSON.stringify(x)}, not true or false` };
  }
  for (const k of ["panel", "pipeline"]) {
    if (!(k in v)) return { ok: false, problem: `collapsed ${k} is missing` };
  }
  return { ok: true, value: v as Collapsed };
}

export function validateLayout(raw: unknown): Validated<LayoutRecord> {
  if (!isObject(raw)) return { ok: false, problem: "the record is not an object" };
  if (raw["version"] !== RECORD_VERSION) {
    return { ok: false, problem: `record version ${JSON.stringify(raw["version"])}, this client reads version ${RECORD_VERSION}` };
  }
  if (!(INSPECTOR_POSITIONS as readonly unknown[]).includes(raw["panel"])) {
    return { ok: false, problem: `panel position ${JSON.stringify(raw["panel"])} is not one of ${INSPECTOR_POSITIONS.join(", ")}` };
  }
  if (!(VIEW_LAYOUTS as readonly unknown[]).includes(raw["viewLayout"])) {
    return { ok: false, problem: `view layout ${JSON.stringify(raw["viewLayout"])} is not one of ${VIEW_LAYOUTS.join(", ")}` };
  }
  const sizes = validSizes(raw["sizes"]);
  if (!sizes.ok) return sizes;
  const collapsed = validCollapsed(raw["collapsed"]);
  if (!collapsed.ok) return collapsed;
  return { ok: true, value: raw as LayoutRecord };
}

export interface LoadedLayouts {
  container: LayoutContainer;
  records: Record<string, LayoutRecord>;
  problems: string[];
}

// Reads the stored container: every record of a known workspace that
// validates is used; every one that does not is reported and replaced by the
// defaults. Records of workspaces this client does not know stay in the
// container untouched.
export function loadLayouts(raw: unknown, known: readonly string[], defaults: () => LayoutRecord): LoadedLayouts {
  const problems: string[] = [];
  const empty: LayoutContainer = { version: LAYOUT_VERSION, workspaces: {} };
  if (raw === null || raw === undefined) return { container: empty, records: {}, problems };
  if (!isObject(raw) || raw["version"] !== LAYOUT_VERSION || !isObject(raw["workspaces"])) {
    const why = !isObject(raw)
      ? "it is not an object"
      : raw["version"] !== LAYOUT_VERSION
        ? `its version is ${JSON.stringify(raw["version"])}, this client reads version ${LAYOUT_VERSION}`
        : "it has no workspaces table";
    problems.push(`The saved layout was not used: ${why}. Every workspace uses the default layout.`);
    return { container: empty, records: {}, problems };
  }
  const container = raw as LayoutContainer;
  const records: Record<string, LayoutRecord> = {};
  for (const [ws, rec] of Object.entries(container.workspaces)) {
    if (!known.includes(ws)) continue;
    const v = validateLayout(rec);
    if (v.ok) {
      records[ws] = v.value;
    } else {
      problems.push(`The saved layout for workspace "${ws}" was not used: ${v.problem}. It uses the default layout.`);
      records[ws] = defaults();
    }
  }
  return { container, records, problems };
}

// The container to store: the known records as they are now, plus every
// entry this client does not know, unchanged.
export function containerOf(base: LayoutContainer, records: Record<string, LayoutRecord>): LayoutContainer {
  return { ...base, version: LAYOUT_VERSION, workspaces: { ...base.workspaces, ...records } };
}

export function clampSize(key: keyof typeof SIZE_LIMITS, value: number): number {
  const [lo, hi] = SIZE_LIMITS[key];
  return Math.min(hi, Math.max(lo, value));
}
