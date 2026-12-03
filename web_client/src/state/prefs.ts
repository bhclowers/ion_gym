// User preferences: one versioned record, kept in the engine's active
// preference profile (profiles.ts; this browser's storage only until it is
// carried over once), validated whole when read. An older record is migrated (its values kept, the fields
// added since at their defaults, Plot and view text from the record's Text
// size); a bad record, or one of a version this client does not read, is
// reported and replaced by the defaults, never applied in part. Keys this
// client does not know are kept. A field that is optional (absent until the
// viewer sets it, its default applying meanwhile) needs no new version.

import { DEFAULT_PALETTE, MODES, MODE_LABEL, PALETTES, THEMES_BY_ID, type Mode } from "../theme/palettes";
import { PLOT_TEXT_SCALE } from "../theme/plotText";
import { WIDE_PATHS_POINTS, type PathRule } from "../viewport/build";
import { isNeutralRecord, isPathPalette, isPeSurfaceChoice, isScaleChoice, isSchemeRecord, splitSchemeRecord, type SchemeKind } from "./colorChoices";

export const PREFS_KEY = "ion_gym.preferences";
export const PREFS_VERSION = 4;

// The text scale in percent: every size of the interface (type, control
// heights, spacing) is multiplied by it.
export const TEXT_SCALE = { min: 80, max: 150, step: 5, base: 100 } as const;

export function isTextScale(v: unknown): v is number {
  return (
    typeof v === "number" && Number.isInteger(v) && v >= TEXT_SCALE.min && v <= TEXT_SCALE.max && (v - TEXT_SCALE.min) % TEXT_SCALE.step === 0
  );
}

// One step up or down, held inside the range.
export function stepTextScale(v: number, steps: number): number {
  return Math.min(TEXT_SCALE.max, Math.max(TEXT_SCALE.min, v + steps * TEXT_SCALE.step));
}

// Plot and view text in percent (the engine's font.text_scale): the size
// plots, views and Capture draw their text at, never multiplied by Text size.
export { PLOT_TEXT_SCALE };

export function isPlotTextScale(v: unknown): v is number {
  const s = PLOT_TEXT_SCALE;
  return typeof v === "number" && Number.isInteger(v) && v >= s.min && v <= s.max && (v - s.min) % s.step === 0;
}

// Where Plot and view text starts for a record that had none: the record's
// Text size, at the nearest stop that does not make the plots smaller than
// they were drawn (Text size scaled them until now), inside the range.
export function plotTextFromTextScale(textScale: number): number {
  const s = PLOT_TEXT_SCALE;
  const up = s.min + Math.ceil((textScale - s.min) / s.step) * s.step;
  return Math.min(s.max, Math.max(s.min, up));
}

// The themes offered: the engine's modes, then the system's choice, which
// follows the computer's light or dark and never picks Electric Bugaloo.
export const THEMES = [...MODES, "system"] as const;
export type Theme = (typeof THEMES)[number];

// The order the top bar's theme switch steps through, one click a step,
// back to the first after the last: Dark, Light, Electric Bugaloo (PI).
// Preferences lists the themes in the engine's order; only the switch's
// stepping order is this one. The CAD themes (Slate CAD, Blueprint, Paper)
// are off the cycle: chosen in Preferences, and a click from one moves to
// the cycle's first.
export const THEME_CYCLE = ["dark", "light", "bugaloo"] as const satisfies readonly Mode[];
export type CycleMode = (typeof THEME_CYCLE)[number];

// The theme the switch moves to from the mode in effect.
export function nextTheme(mode: Mode): CycleMode {
  const at = (THEME_CYCLE as readonly Mode[]).indexOf(mode);
  return THEME_CYCLE[(at + 1) % THEME_CYCLE.length] ?? "dark";
}

export const INSPECTOR_POSITIONS = ["left", "right", "bottom"] as const;
export type InspectorPosition = (typeof INSPECTOR_POSITIONS)[number];

export const VIEW_LAYOUTS = ["single", "four", "large3"] as const;
export type ViewLayout = (typeof VIEW_LAYOUTS)[number];

export const SINGLE_VIEWS = ["main", "3d", "last"] as const;
export type SingleView = (typeof SINGLE_VIEWS)[number];

export const GRID_STYLES = ["dots", "lines", "off"] as const;
export type GridStyle = (typeof GRID_STYLES)[number];

export interface GridPrefs {
  style: GridStyle;
  // "auto": the 1-2-5 step that suits the view's scale; a number: fixed, in mm.
  spacing: "auto" | number;
}

export interface Prefs {
  version: number;
  theme: Theme;
  inspector: InspectorPosition;
  viewLayout: ViewLayout;
  singleView: SingleView;
  perWorkspaceLayout: boolean;
  grid: GridPrefs;
  precision: number;
  // The palette's id in the palette registry.
  palette: string;
  // Percent, TEXT_SCALE.min to TEXT_SCALE.max in TEXT_SCALE.step steps.
  textScale: number;
  // Plot and view text, percent, PLOT_TEXT_SCALE.min to .max in .step steps.
  plotTextScale: number;
  // The path palette and the field scales (board R7_Palettes), each an id
  // of the engine's choices; absent until the viewer chooses, when the
  // engine's default applies (colorChoicesOf).
  pathPalette?: string;
  magnitudeScale?: string;
  signedScale?: string;
  // The PE surface's look where the mode's look is topo (Light): "topo" or
  // "magnitude", absent until the viewer chooses (peSurfaceChoiceOf).
  peSurface?: string;
  // The electrodes' neutral per theme (board R22, Preferences › Appearance
  // › Electrode neutral): {mode: choice id}, a mode absent until the viewer
  // picks one there, when the engine's default applies (neutralChoiceOf).
  electrodeNeutral?: Partial<Record<Mode, string>>;
  // The electrodes' DC voltage scale and fill set (Preferences › Appearance
  // › Electrode colors): {dc, fills}, each an id of the engine's choices,
  // one for every theme; a kind absent until the viewer picks one there,
  // when the engine's default applies (schemeChoiceOf).
  electrodeScheme?: Partial<Record<SchemeKind, string>>;
  // Name species by (board R10_Ion_labels): one of label_mode's choices in
  // the engine's schema; absent until the viewer chooses, when the
  // engine's default applies (commands.labelModeOf).
  ionLabels?: string;
  // Preferences › General, Drawing: paths at the Paths width when the view
  // is still (off until the viewer turns it on: every view draws its paths
  // as plain one-pixel lines), and the most points a view draws so
  // (WIDE_PATHS_LIMIT.min to .max; absent until changed, when the default
  // applies). Both read through pathRuleOf.
  widePaths?: boolean;
  widePathsPoints?: number;
  // The glow (Preferences › Appearance, board R13 Q3): on until the
  // viewer turns it off (glowOf); it draws only in Electric Bugaloo.
  glow?: boolean;
  // Decimal places in inputs (Preferences › Numbers): the places a settings
  // field shows a deck value to, INPUT_DECIMALS.min to .max; absent until
  // the viewer changes it, when the default applies (inputRoundingOf).
  inputDecimals?: number;
  [key: string]: unknown;
}

export const INPUT_DECIMALS = { min: 0, max: 10, base: 3 } as const;

export function isInputDecimals(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= INPUT_DECIMALS.min && v <= INPUT_DECIMALS.max;
}

// How settings fields round what they show: the decimal places set (or the
// default) and the readouts' significant digits as the floor for small
// values.
export function inputRoundingOf(prefs: Prefs): { decimals: number; precision: number } {
  return { decimals: prefs.inputDecimals ?? INPUT_DECIMALS.base, precision: prefs.precision };
}

// Whether the viewer wants the glow: on until turned off.
export function glowOf(prefs: Prefs): boolean {
  return prefs.glow ?? true;
}

// Whether the glow is drawn: wanted, and the theme has a glow (its
// ui.glow.px above 0 in the engine's themes.json: Electric Bugaloo alone;
// System never picks it). It changes no value, color or size: the views and
// the interface only add a blur around them.
export function glowDrawn(theme: Theme, glow: boolean): boolean {
  return glow && theme !== "system" && THEMES_BY_ID[theme].ui.glow.px > 0;
}

export const PRECISION_MIN = 1;
export const PRECISION_MAX = 15;

// The most points a view draws at the Paths width, when the viewer asks for
// it: 0 keeps every run thin; the default is the views' own
// (WIDE_PATHS_POINTS); the most, 10,000,000, is far above what a view is
// sent (view.paths sends at most max_points, 1,000,000 by default, per run).
export const WIDE_PATHS_LIMIT = { min: 0, max: 10_000_000, base: WIDE_PATHS_POINTS } as const;

export function isWidePathsPoints(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= WIDE_PATHS_LIMIT.min && v <= WIDE_PATHS_LIMIT.max;
}

// How the views draw paths at rest: wide only when asked for, up to the
// limit set (or the default).
export function pathRuleOf(prefs: Prefs): PathRule {
  return { wide: prefs.widePaths ?? false, limit: prefs.widePathsPoints ?? WIDE_PATHS_LIMIT.base };
}

export function defaultPrefs(): Prefs {
  return {
    version: PREFS_VERSION,
    theme: "system",
    inspector: "left",
    viewLayout: "single",
    singleView: "main",
    perWorkspaceLayout: true,
    grid: { style: "dots", spacing: "auto" },
    precision: 4,
    palette: DEFAULT_PALETTE,
    textScale: TEXT_SCALE.base,
    plotTextScale: PLOT_TEXT_SCALE.base,
  };
}

export const THEME_LABEL: Record<Theme, string> = { ...MODE_LABEL, system: "Follow the system" };
export const INSPECTOR_LABEL: Record<InspectorPosition, string> = {
  left: "Left",
  right: "Right",
  bottom: "Under the views",
};
export const VIEW_LAYOUT_LABEL: Record<ViewLayout, string> = {
  single: "Single view",
  four: "Four views",
  large3: "One large and three small",
};
export const SINGLE_VIEW_LABEL: Record<SingleView, string> = {
  main: "The main plane",
  "3d": "3-D",
  last: "The last used view",
};
export const GRID_STYLE_LABEL: Record<GridStyle, string> = { dots: "Dots", lines: "Faint lines", off: "Off" };

function oneOf<T extends string>(v: unknown, allowed: readonly T[]): v is T {
  return typeof v === "string" && (allowed as readonly string[]).includes(v);
}

export type Validated<T> = { ok: true; value: T } | { ok: false; problem: string };

function validGrid(g: unknown): Validated<GridPrefs> {
  if (typeof g !== "object" || g === null) return { ok: false, problem: "grid is not an object" };
  const o = g as Record<string, unknown>;
  if (!oneOf(o["style"], GRID_STYLES)) return { ok: false, problem: `grid style ${JSON.stringify(o["style"])} is not one of ${GRID_STYLES.join(", ")}` };
  const sp = o["spacing"];
  if (sp !== "auto" && !(typeof sp === "number" && Number.isFinite(sp) && sp > 0)) {
    return { ok: false, problem: `grid spacing ${JSON.stringify(sp)} is neither "auto" nor a positive number of mm` };
  }
  return { ok: true, value: { ...o, style: o["style"], spacing: sp } as GridPrefs };
}

// A version-1 record becomes a version-2 one: every value it holds is
// kept, and the fields version 2 added take their defaults.
function migrateV1(o: Record<string, unknown>): Record<string, unknown> {
  const d = defaultPrefs();
  return { ...o, version: 2, palette: d.palette, textScale: d.textScale };
}

// A version-2 record becomes a version-3 one: every value it holds is kept,
// and Plot and view text starts at its Text size (board R9_Plot_text,
// decided c), so nobody who enlarged the app sees the plots shrink. A Text
// size that is not valid is left for validation to report.
function migrateV2(o: Record<string, unknown>): Record<string, unknown> {
  const ts = o["textScale"];
  return { ...o, version: 3, plotTextScale: isTextScale(ts) ? plotTextFromTextScale(ts) : ts };
}

// A version-3 record becomes a version-4 one: every value it holds is kept
// but Thin paths above (thinPathsAbove, a count of ions), which no longer
// applies: the views draw paths thin unless the viewer asks for them wide,
// up to a count of points (pathRuleOf), so the paths start thin. Whatever it
// held is dropped unread, so no record is refused for it.
function migrateV3(o: Record<string, unknown>): Record<string, unknown> {
  const rest: Record<string, unknown> = { ...o, version: PREFS_VERSION };
  delete rest["thinPathsAbove"];
  return rest;
}

export interface ReadPrefs {
  value: Prefs;
  // Set when an older record was brought up to this version.
  migratedFrom: number | null;
  // Present when the record named an electrode scheme the engine no
  // longer offers: what each notice says once (the record is read without
  // it, the default applying, and saved back so the notice is not repeated).
  retired?: string[];
}

export function validatePrefs(raw: unknown): Validated<ReadPrefs> {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return { ok: false, problem: "the record is not an object" };
  const given = raw as Record<string, unknown>;
  let o: Record<string, unknown>;
  let migratedFrom: number | null = null;
  if (given["version"] === PREFS_VERSION) {
    o = given;
  } else if (given["version"] === 3) {
    o = migrateV3(given);
    migratedFrom = 3;
  } else if (given["version"] === 2) {
    o = migrateV3(migrateV2(given));
    migratedFrom = 2;
  } else if (given["version"] === 1) {
    o = migrateV3(migrateV2(migrateV1(given)));
    migratedFrom = 1;
  } else {
    return { ok: false, problem: `record version ${JSON.stringify(given["version"])}, this client reads versions 1 to ${PREFS_VERSION}` };
  }
  // an electrode scheme the engine has retired: read without it, so the
  // rest of the record stands, and said once (ReadPrefs.retired)
  const split = splitSchemeRecord(o["electrodeScheme"]);
  const retired = split !== null && split.retired.length > 0 ? split.retired : null;
  if (split !== null && retired !== null) {
    o = { ...o };
    if (Object.keys(split.kept).length > 0) o["electrodeScheme"] = split.kept;
    else delete o["electrodeScheme"];
  }
  const checks: [boolean, string][] = [
    [oneOf(o["theme"], THEMES), `theme ${JSON.stringify(o["theme"])}`],
    [oneOf(o["inspector"], INSPECTOR_POSITIONS), `inspector position ${JSON.stringify(o["inspector"])}`],
    [oneOf(o["viewLayout"], VIEW_LAYOUTS), `view layout ${JSON.stringify(o["viewLayout"])}`],
    [oneOf(o["singleView"], SINGLE_VIEWS), `single view ${JSON.stringify(o["singleView"])}`],
    [typeof o["perWorkspaceLayout"] === "boolean", `per-workspace layout ${JSON.stringify(o["perWorkspaceLayout"])}`],
    [
      Number.isInteger(o["precision"]) && (o["precision"] as number) >= PRECISION_MIN && (o["precision"] as number) <= PRECISION_MAX,
      `precision ${JSON.stringify(o["precision"])}`,
    ],
    [typeof o["palette"] === "string" && PALETTES.some((p) => p.id === o["palette"]), `palette ${JSON.stringify(o["palette"])}`],
    [isTextScale(o["textScale"]), `text scale ${JSON.stringify(o["textScale"])}`],
    [isPlotTextScale(o["plotTextScale"]), `plot and view text ${JSON.stringify(o["plotTextScale"])}`],
    [o["pathPalette"] === undefined || isPathPalette(o["pathPalette"]), `path palette ${JSON.stringify(o["pathPalette"])}`],
    [o["magnitudeScale"] === undefined || isScaleChoice("magnitude", o["magnitudeScale"]), `magnitude scale ${JSON.stringify(o["magnitudeScale"])}`],
    [o["signedScale"] === undefined || isScaleChoice("signed", o["signedScale"]), `signed scale ${JSON.stringify(o["signedScale"])}`],
    [o["peSurface"] === undefined || isPeSurfaceChoice(o["peSurface"]),`PE surface ${JSON.stringify(o["peSurface"])}`],
    [o["electrodeNeutral"] === undefined || isNeutralRecord(o["electrodeNeutral"]), `electrode neutral ${JSON.stringify(o["electrodeNeutral"])}`],
    [o["electrodeScheme"] === undefined || isSchemeRecord(o["electrodeScheme"]), `electrode colors ${JSON.stringify(o["electrodeScheme"])}`],
    // the choices are the engine's, known once its registry is read; a
    // value it does not offer is refused by the engine by name
    [o["ionLabels"] === undefined || (typeof o["ionLabels"] === "string" && o["ionLabels"] !== ""), `name species by ${JSON.stringify(o["ionLabels"])}`],
    [o["widePaths"] === undefined || typeof o["widePaths"] === "boolean", `wide paths ${JSON.stringify(o["widePaths"])}`],
    [o["widePathsPoints"] === undefined || isWidePathsPoints(o["widePathsPoints"]), `most points drawn wide ${JSON.stringify(o["widePathsPoints"])}`],
    [o["glow"] === undefined || typeof o["glow"] === "boolean", `glow ${JSON.stringify(o["glow"])}`],
    [o["inputDecimals"] === undefined || isInputDecimals(o["inputDecimals"]), `decimal places in inputs ${JSON.stringify(o["inputDecimals"])}`],
  ];
  const bad = checks.find(([good]) => !good);
  if (bad !== undefined) return { ok: false, problem: `${bad[1]} is not a valid value` };
  const grid = validGrid(o["grid"]);
  if (!grid.ok) return grid;
  const read: ReadPrefs = { value: { ...(o as Prefs), grid: grid.value }, migratedFrom };
  if (retired !== null) read.retired = retired;
  return { ok: true, value: read };
}
