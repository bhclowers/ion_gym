// The viewer's color choices (Preferences › Appearance: Path palette,
// Magnitude scale, Signed scale; board R7_Palettes) and what each resolves
// to, read from the engine's generated theme/fieldColors.json
// (ion_gym.viz.theme.field_colors): every scale choice's stops in light and
// dark, the contour ink over each stop at each shading opacity step, the
// opacity notes; the path palettes; the field controls (Shading, Contours,
// their keys, steps and defaults); the PE surface's look per mode and the
// viewer's PE surface choice. One choice colors only its own marks.
// The client computes no color here: it picks the engine's by id, mode,
// opacity step and stop.

import fieldColors from "../theme/fieldColors.json";
import { MODES, PALETTES, THEMES_BY_ID, type Mode } from "../theme/palettes";
import type { ScaleKind } from "../viewport/sceneTypes";

export type { ScaleKind };

// A map imported from an outside set and shipped unreviewed: its source
// file and project, the engine's words (listed apart in its menu).
export interface Imported {
  file: string;
  project: string;
}

// The menu's choices split: the core ones, then the imported ones, each in
// the engine's order.
export function splitImported<C extends { imported: Imported | null }>(choices: readonly C[]): { core: C[]; imported: C[] } {
  return { core: choices.filter((c) => c.imported === null), imported: choices.filter((c) => c.imported !== null) };
}

// The stops in each theme: one list per mode (Record<Mode, string[]>).
export interface ScaleChoice extends Record<Mode, string[]> {
  id: string;
  label: string;
  note: string | null;
  // set on a map imported and shipped unreviewed: its source and project
  imported: Imported | null;
  // The contour ink over each stop, per opacity step: inks[mode][step][stop].
  inks: Record<Mode, string[][]>;
  // The Field menu's note on the shading at each opacity step: in light and
  // dark, and a noted mode's own (mode_notes: Electric Bugaloo).
  opacity_notes: { text: string; warn: boolean }[];
  mode_notes: Partial<Record<Mode, { text: string; warn: boolean }[]>>;
  // A magnitude choice's path density version (view.density), from the
  // least ion-time (next to the surface) to the most.
  density?: Record<Mode, string[]>;
}

export interface ScaleKindInfo {
  label: string;
  applies: string;
  help: string;
  default: string;
  choices: ScaleChoice[];
}

export interface PathPaletteChoice {
  id: string;
  label: string;
  blurb: string;
  // Follows the plot palette.
  same: boolean;
}

interface Stepped<T> {
  label: string;
  help: string;
  steps: T[];
  default: T;
}

export interface FieldControls {
  off: { label: string; help: string };
  shading: { label: string; help: string; key: string; default: boolean; opacity: Stepped<number>; off_note: string };
  contours: { label: string; help: string; key: string; default: boolean; lines: Stepped<number>; ink_note: { scale: string; ink: string } };
}

// The PE surface's look (the engine's pe_sheet): each mode's look, the topo
// look's stops (lowest PE to highest), mesh and contour inks, the map's
// contour width and the landscape's lighting; the most mesh lines per axis;
// the landscape's opacity; the viewer's choice (Preferences › Appearance,
// PE surface), which applies where the mode's look is topo.
export type PeLookKind = "topo" | "magnitude";

// The PE drape's words and defaults (the engine's pe_sheet.drape, board
// R22 part C): the Paths menu on the PE result, its color choices (ink,
// species, slot, custom), the halo switch.
export interface PeDrapeTokens {
  label: string;
  title: string;
  head: string;
  scope: string;
  color_label: string;
  choices: { id: string; label: string; help: string }[];
  default: string;
  halo: { label: string; help: string; default: boolean };
}

export interface PeSheetTokens {
  modes: Record<Mode, PeLookKind>;
  topo: { label: string; stops: string[]; mesh: string; contour: string; contour_width: number; lighting: { ambient: number; key: number } };
  mesh_lines_max: number;
  opacity: Stepped<number>;
  choice: { label: string; help: string; default: PeLookKind; choices: { id: PeLookKind; label: string }[] };
  drape: PeDrapeTokens;
}

// Preferences › Appearance › Electrode neutral (the engine's
// electrode_neutral_menu, board R22 part A): the row's words, and per mode
// whether it offers a choice (the engine's reason when not), its default
// and each choice with its color, the DC scale through it and its note.
export interface NeutralChoice {
  id: string;
  label: string;
  hex: string;
  stops: string[];
  note: string;
}

export interface NeutralMenu {
  label: string;
  help: string;
  modes: Record<Mode, { enabled: boolean; reason: string | null; default: string | null; neutral: string; choices: NeutralChoice[] }>;
}

// Preferences › Appearance › Electrode colors (the engine's
// electrode_scheme_menu): the heading's words, a row per kind (the DC
// voltage scale and the electrode fills: its label, help, default and
// choices, each with its name and library), and per mode whether it offers
// the choice (the engine's reason when not) and, for each scheme and each
// neutral the mode offers, the chip's strip and the note under the row
// (warn: the chip's ⚠).
export type SchemeKind = "dc" | "fills";
export const SCHEME_KINDS: readonly SchemeKind[] = ["dc", "fills"];

export interface SchemeRow {
  label: string;
  help: string;
  default: string;
  choices: { id: string; label: string; library: string; name: string; imported: Imported | null }[];
}

export interface SchemeLook {
  strip: string[];
  text: string;
  warn: boolean;
}

export type SchemeModeMenu =
  | { enabled: false; reason: string }
  | ({ enabled: true; reason: null } & Record<SchemeKind, Record<string, Record<string, SchemeLook>>>);

export interface SchemeMenu {
  label: string;
  scope: string;
  rows: Record<SchemeKind, SchemeRow>;
  modes: Record<Mode, SchemeModeMenu>;
}

interface FieldColorsJson {
  opacity_steps: number[];
  scales: Record<ScaleKind, ScaleKindInfo>;
  paths: { label: string; help: string; default: string; choices: PathPaletteChoice[] };
  field: FieldControls;
  pe_sheet: PeSheetTokens;
  electrode_neutral: NeutralMenu;
  electrode_schemes: SchemeMenu;
}

const FC = fieldColors as unknown as FieldColorsJson;

export const SCALE_KINDS: readonly ScaleKind[] = ["magnitude", "signed"];
export const SCALES: Readonly<Record<ScaleKind, ScaleKindInfo>> = FC.scales;
export const PATH_PALETTES = FC.paths;
export const FIELD_CONTROLS: FieldControls = FC.field;
export const OPACITY_STEPS: readonly number[] = FC.opacity_steps;
// The plot surface of each mode, which the previews draw each version on
// (each theme's colors.surface, from the generated themes.json).
export const SURFACE: Readonly<Record<Mode, string>> = Object.fromEntries(MODES.map((m) => [m, THEMES_BY_ID[m].colors.surface])) as Record<Mode, string>;

for (const kind of SCALE_KINDS) {
  if (!SCALES[kind].choices.some((c) => c.id === SCALES[kind].default)) {
    throw new Error(`fieldColors.json: the ${kind} default "${SCALES[kind].default}" is not one of its choices`);
  }
}

// What the viewer has chosen: the plot palette (Plot colors), the path
// palette, and a choice of each field scale kind.
export interface ColorChoices {
  plotPalette: string;
  pathPalette: string;
  magnitude: string;
  signed: string;
}

// The choices until the viewer picks any: the engine's defaults.
export const DEFAULT_CHOICES: ColorChoices = {
  plotPalette: PALETTES[0]?.id ?? "ion_gym",
  pathPalette: PATH_PALETTES.default,
  magnitude: SCALES.magnitude.default,
  signed: SCALES.signed.default,
};

export function isPathPalette(v: unknown): v is string {
  return typeof v === "string" && PATH_PALETTES.choices.some((c) => c.id === v);
}

export function isScaleChoice(kind: ScaleKind, v: unknown): v is string {
  return typeof v === "string" && SCALES[kind].choices.some((c) => c.id === v);
}

// The choices held in the preferences (each absent until the viewer picks
// one, when the engine's default applies).
export function colorChoicesOf(prefs: { palette: string; pathPalette?: unknown; magnitudeScale?: unknown; signedScale?: unknown }): ColorChoices {
  return {
    plotPalette: prefs.palette,
    pathPalette: isPathPalette(prefs.pathPalette) ? prefs.pathPalette : DEFAULT_CHOICES.pathPalette,
    magnitude: isScaleChoice("magnitude", prefs.magnitudeScale) ? prefs.magnitudeScale : DEFAULT_CHOICES.magnitude,
    signed: isScaleChoice("signed", prefs.signedScale) ? prefs.signedScale : DEFAULT_CHOICES.signed,
  };
}

// The chosen scale of a kind (the default choice when none is given).
export function scaleChoice(kind: ScaleKind, choices: ColorChoices = DEFAULT_CHOICES): ScaleChoice {
  const id = choices[kind];
  const found = SCALES[kind].choices.find((c) => c.id === id);
  if (found === undefined) throw new Error(`${kind} scale "${id}" is not one of ${SCALES[kind].choices.map((c) => c.id).join(", ")}`);
  return found;
}

// The stops of the viewer's magnitude or signed scale in a mode (equally
// spaced; interpolated linearly between, as view.field states).
export function scaleStops(kind: ScaleKind, mode: Mode, choices: ColorChoices = DEFAULT_CHOICES): string[] {
  return scaleChoice(kind, choices)[mode];
}

// The palette id the path palette resolves to: the plot palette for "Same
// as plot palette", else the chosen one.
export function pathPaletteId(choices: ColorChoices = DEFAULT_CHOICES): string {
  const c = PATH_PALETTES.choices.find((p) => p.id === choices.pathPalette);
  return c === undefined || c.same ? choices.plotPalette : c.id;
}

// The path palette's colors in a mode: paths by mass take slot k for the
// k-th mass (ascending), as view.paths orders its series.
export function pathPalette(mode: Mode, choices: ColorChoices = DEFAULT_CHOICES): string[] {
  const id = pathPaletteId(choices);
  const p = PALETTES.find((x) => x.id === id);
  if (p === undefined) throw new Error(`path palette "${id}" is not a plot palette (${PALETTES.map((x) => x.id).join(", ")})`);
  return p[mode];
}

// A run's paths with each mass series in the path palette: series k (the
// k-th mass, ascending, as view.paths orders them) takes slot k of the
// palette, cycled as the engine cycles it; the series of paths with no
// recorded mass, and paths colored by anything but mass, keep the engine's
// colors. Changes only how the client draws: nothing is asked again.
export function withPathPalette<P extends { color_by?: string; series_info?: { key: string; label: string; color: { token?: string } & Partial<Record<Mode, string>> }[] }>(
  paths: P | null,
  choices: ColorChoices = DEFAULT_CHOICES,
): P | null {
  if (paths === null || paths.color_by !== "mass" || paths.series_info === undefined) return paths;
  const id = pathPaletteId(choices);
  const cols = Object.fromEntries(MODES.map((m) => [m, pathPalette(m, choices)])) as Record<Mode, string[]>;
  const n = cols.light.length;
  const info = paths.series_info.map((s, k) =>
    s.key === UNKNOWN_SERIES ? s : { ...s, color: { token: `${id}.${k % n}`, ...Object.fromEntries(MODES.map((m) => [m, cols[m][k % cols[m].length]!])) } },
  );
  return { ...paths, series_info: info };
}

// view.paths's series of paths with no recorded mass.
const UNKNOWN_SERIES = "unknown";

export const PE_SHEET: PeSheetTokens = FC.pe_sheet;
export const NEUTRALS: NeutralMenu = FC.electrode_neutral;

// Whether `v` is a neutral `mode` offers.
export function isNeutralChoice(mode: Mode, v: unknown): v is string {
  return typeof v === "string" && (NEUTRALS.modes[mode]?.choices ?? []).some((c) => c.id === v);
}

// The viewer's electrode neutral per mode as held in the preferences: a
// record {mode: choice id}, each mode absent until the viewer picks one.
export function isNeutralRecord(v: unknown): v is Partial<Record<Mode, string>> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  return Object.entries(v).every(([m, id]) => (MODES as readonly string[]).includes(m) && isNeutralChoice(m as Mode, id));
}

// The neutral chosen in `mode` (the engine's default until the viewer
// picks one); null for a mode that offers no choice.
export function neutralChoiceOf(prefs: { electrodeNeutral?: unknown }, mode: Mode): string | null {
  const m = NEUTRALS.modes[mode];
  if (m === undefined || !m.enabled) return null;
  const chosen = isNeutralRecord(prefs.electrodeNeutral) ? prefs.electrodeNeutral[mode] : undefined;
  return chosen ?? m.default;
}

// What view.scene and view.capture are asked for the neutral: the modes
// whose choice is not the engine's default ({} at the defaults, so a
// default request is unchanged).
export function neutralArgsOf(prefs: { electrodeNeutral?: unknown }): Record<string, unknown> {
  const out: Record<string, string> = {};
  for (const mode of MODES) {
    const m = NEUTRALS.modes[mode];
    const id = neutralChoiceOf(prefs, mode);
    if (m !== undefined && id !== null && id !== m.default) out[mode] = id;
  }
  return Object.keys(out).length > 0 ? { neutral: out } : {};
}

export const SCHEMES: SchemeMenu = FC.electrode_schemes;

// Whether `v` is a scheme of `kind` the engine offers.
export function isSchemeChoice(kind: SchemeKind, v: unknown): v is string {
  return typeof v === "string" && SCHEMES.rows[kind].choices.some((c) => c.id === v);
}

// The viewer's electrode schemes as held in the preferences: a record {dc,
// fills}, each kind absent until the viewer picks one.
export function isSchemeRecord(v: unknown): v is Partial<Record<SchemeKind, string>> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  return Object.entries(v).every(([k, id]) => (SCHEME_KINDS as readonly string[]).includes(k) && isSchemeChoice(k as SchemeKind, id));
}

// A stored scheme record split into the schemes still offered and those
// the engine no longer offers (retired: a scheme id that is words but not
// a choice), each retired one with the words a notice says once: the row's
// label, the id it named and the default that applies (the engine's
// labels). null when the record is not {kind: id} at all (refused as
// before).
export function splitSchemeRecord(v: unknown): { kept: Partial<Record<SchemeKind, string>>; retired: string[] } | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const kept: Partial<Record<SchemeKind, string>> = {};
  const retired: string[] = [];
  for (const [k, id] of Object.entries(v)) {
    if (!(SCHEME_KINDS as readonly string[]).includes(k) || typeof id !== "string" || id === "") return null;
    const kind = k as SchemeKind;
    if (isSchemeChoice(kind, id)) {
      kept[kind] = id;
    } else {
      const row = SCHEMES.rows[kind];
      const dflt = row.choices.find((c) => c.id === row.default)?.label ?? row.default;
      retired.push(`the ${row.label.toLowerCase()} it named, "${id}", is no longer offered; ${dflt} (the default) applies`);
    }
  }
  return { kept, retired };
}

// The scheme of `kind` in force: the viewer's, else the engine's default.
// One choice for every theme that offers it (a theme that offers none
// keeps its own colors; the engine draws them).
export function schemeChoiceOf(prefs: { electrodeScheme?: unknown }, kind: SchemeKind): string {
  const held = isSchemeRecord(prefs.electrodeScheme) ? prefs.electrodeScheme[kind] : undefined;
  return held ?? SCHEMES.rows[kind].default;
}

// What view.scene and view.capture are asked for the schemes: the kinds
// whose choice is not the engine's default ({} at the defaults, so a
// default request is unchanged).
export function schemeArgsOf(prefs: { electrodeScheme?: unknown }): Record<string, unknown> {
  const out: Record<string, string> = {};
  for (const kind of SCHEME_KINDS) {
    const id = schemeChoiceOf(prefs, kind);
    if (id !== SCHEMES.rows[kind].default) out[kind] = id;
  }
  return Object.keys(out).length > 0 ? { electrode_scheme: out } : {};
}

export function isPeSurfaceChoice(v: unknown): v is PeLookKind {
  return typeof v === "string" && PE_SHEET.choice.choices.some((c) => c.id === v);
}

// The viewer's PE surface choice held in the preferences (absent until the
// viewer picks one, when the engine's default applies).
export function peSurfaceChoiceOf(prefs: { peSurface?: unknown }): PeLookKind {
  return isPeSurfaceChoice(prefs.peSurface) ? prefs.peSurface : PE_SHEET.choice.default;
}

// How the PE surface is drawn in a mode: the topo look (its stops, inks,
// contour width and lighting) where the mode's look is topo and the viewer
// keeps it, else the viewer's Magnitude scale (the views' own lighting, no
// mesh, the map's contours as the field's).
export type PeLook =
  | { kind: "topo"; label: string; stops: string[]; mesh: string; contour: string; contourWidth: number; lighting: { ambient: number; key: number } }
  | { kind: "magnitude"; label: string; stops: string[] };

export function peSheetLook(mode: Mode, peSurface: PeLookKind, choices: ColorChoices = DEFAULT_CHOICES): PeLook {
  if (PE_SHEET.modes[mode] === "topo" && peSurface === "topo") {
    const t = PE_SHEET.topo;
    return { kind: "topo", label: t.label, stops: t.stops, mesh: t.mesh, contour: t.contour, contourWidth: t.contour_width, lighting: t.lighting };
  }
  const c = scaleChoice("magnitude", choices);
  return { kind: "magnitude", label: c.label, stops: c[mode] };
}

// The index of an opacity among the engine's steps; -1 when it is not one.
export function opacityStep(opacity: number): number {
  return OPACITY_STEPS.findIndex((a) => a === opacity);
}

// The per-level ink of contour lines over shading at `opacity`: for a
// position t in [0, 1] on the scale, the engine's ink over the nearest of
// its stops. Null when the opacity is not one of the engine's steps.
export function contourInkOf(kind: ScaleKind, mode: Mode, opacity: number, choices: ColorChoices = DEFAULT_CHOICES): ((t: number) => string | null) | null {
  const step = opacityStep(opacity);
  const inks = step < 0 ? undefined : scaleChoice(kind, choices).inks[mode][step];
  if (inks === undefined || inks.length === 0) return null;
  return (t) => inks[Math.round(Math.min(1, Math.max(0, t)) * (inks.length - 1))] ?? null;
}

// The Field menu's note on the shading at `opacity` for the chosen scale,
// in the theme in effect: a noted mode's own note (Electric Bugaloo's
// version on its surface), else the light and dark note.
export function opacityNote(kind: ScaleKind, opacity: number, choices: ColorChoices = DEFAULT_CHOICES, mode: Mode = "light"): { text: string; warn: boolean } | null {
  const step = opacityStep(opacity);
  if (step < 0) return null;
  const c = scaleChoice(kind, choices);
  return (c.mode_notes[mode] ?? c.opacity_notes)[step] ?? null;
}
