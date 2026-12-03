// The colors and line weights the views draw with, for the theme in effect.
// Every color is the engine's ({light, dark} in the scene result, the
// theme's own from the generated themes.json, or the interface's own token
// where the scene has none); every weight is a theme token
// (ion_gym/viz/theme_tokens.json, "line"). Nothing is mixed or made up.

import themeTokens from "../../../ion_gym/viz/theme_tokens.json";
import fieldColors from "../theme/fieldColors.json";
import { THEMES_BY_ID, type Mode } from "../theme/palettes";
import type { ColorsChoice, DriveDimension, DriveGroup, SceneMeta, ThemedColor } from "./sceneTypes";

interface LineTokens {
  trajectory_width: number;
  trajectory_alpha: number;
  // The ion paths' width in the views, CSS px.
  path_width: number;
  electrode_outline_width: number;
  bound_width: number;
  // The field layer: contour lines alone and over shading, the casing under
  // the paths while shading is on, the 3-D view's cut frames, the hatch
  // over a field drawn for an earlier drive.
  field_line_width: number;
  field_contour_width: number;
  field_contour_alpha: number;
  path_casing_width: number;
  path_casing_alpha: number;
  cut_frame_width: number;
  cut_frame_dash: string;
  stale_hatch_px: number;
  stale_hatch_alpha: number;
}

export const LINE = (themeTokens as unknown as { line: LineTokens }).line;

// The glow's halo under the ion paths (ui.glow: drawn only in Electric
// Bugaloo with the glow wanted): its width in CSS px and its opacity.
export const GLOW = (themeTokens as unknown as { ui: { glow: { path_width_px: number; path_alpha: number } } }).ui.glow;

// How much heavier the selected electrode's outline is drawn.
export const SELECTED_OUTLINE_SCALE = 2;
// Path opacity while a flight runs (the last run, dimmed), as a fraction of
// the paths' (the theme's paths.last_run.dim).
export const FLYING_DIM = (themeTokens as unknown as { paths: { last_run: { dim: number } } }).paths.last_run.dim;

// The PE map's drape (board R11_PE_map_drape, Q1): a line in the theme's
// text ink over the path casing, the one pair the board measured at 3:1 or
// better against every stop of the magnitude scale's default (plasma), in
// light and dark.
export function drapeInks(mode: Mode): { line: string; casing: string } {
  const m = THEMES_BY_ID[mode].colors;
  return { line: m.text, casing: m.field.path_casing };
}

// The 3-D views' lights (the engine's lighting_3d, in the generated
// fieldColors.json), as fractions of full: `views` every 3-D view takes
// unless a look gives its own, `metal` the lit metal's in each mode (Dark
// lifts its ambient so a saturated fill's darkest face still reads).
export interface Lighting {
  ambient: number;
  key: number;
}
const LIGHTING = (fieldColors as unknown as { lighting_3d: { views: Lighting; metal: Record<Mode, Lighting> } }).lighting_3d;
export const VIEW_LIGHTING: Lighting = LIGHTING.views;
export function metalLighting(mode: Mode): Lighting {
  const l = LIGHTING.metal[mode];
  if (l === undefined) throw new Error(`fieldColors.json: lighting_3d.metal has no "${mode}" lighting`);
  return l;
}

export function pick(c: ThemedColor | undefined | null, mode: Mode): string | null {
  if (c === undefined || c === null) return null;
  const v = c[mode];
  return typeof v === "string" ? v : null;
}

// "#rrggbb" as [r, g, b] in 0..1; null for anything else.
export function rgbOf(hex: string | null): [number, number, number] | null {
  if (hex === null) return null;
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (m === null || m[1] === undefined) return null;
  const n = parseInt(m[1], 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

// How one electrode's outline is drawn under the chosen drive dimension:
// one color with its slot's dash (null: solid), or, in two or more groups
// of the dimension, their colors alternating along it in segments of
// `split` CSS px, solid. Everything here is the engine's.
export interface OutlineStyle {
  colors: string[];
  dash: number[] | null;
}

export interface ViewPalette {
  mode: Mode;
  metal: string | null;
  // The axis ink: hover and pick marks, the 3-D cut plane and its handle.
  axis: string | null;
  killBound: string | null;
  // The Colors choice in force (its id and where its color goes), or null
  // from an engine without Colors (the outlines by drive, as the dimension).
  colors: ColorsChoice | null;
  // The drive dimension the electrodes are colored by (null: Colors is not
  // a drive choice, or the deck has none).
  dimension: DriveDimension | null;
  // An electrode's edge as drawn (over its fill, or alone when the metal is
  // drawn as outlines only); null when it has no color.
  outline(label: number): OutlineStyle | null;
  // An electrode's fill: its group's color (the neutral in none) under a
  // drive choice, its DC or its own color under DC voltage and Each
  // electrode, the metal gray from an engine without Colors; null when it
  // has none.
  fill(label: number): string | null;
  // A group's color under the theme in effect.
  group(g: DriveGroup): string | null;
  // The length of each color's segment of an alternating outline (px).
  split: number;
  // The color of an electrode in no group of the dimension (the engine's
  // neutral).
  none: string | null;
  // The authored overlay's ink.
  authored: string | null;
  station(kind: string): string | null;
  // The field layer's inks (null from an engine without them).
  fieldContour: string | null;
  pathCasing: string | null;
  cutFrame: string | null;
  staleHatch: string | null;
  // A staged assembly's seam (null from an engine without it).
  seam: string | null;
}

// A dash token ("5px,3px") as CSS pixels [on, off]; null when it is not one.
export function dashOf(text: string): [number, number] | null {
  const m = /^\s*([\d.]+)px\s*,\s*([\d.]+)px\s*$/.exec(text);
  return m === null ? null : [Number(m[1]), Number(m[2])];
}

// The Colors choice in force: the one chosen while the engine offers it
// and the deck can use it, else the engine's default; null from an engine
// without Colors (or with no choice the deck can use).
export function colorsChoiceOf(scene: SceneMeta, chosen: string | null): ColorsChoice | null {
  const menu = scene.electrode_colors;
  if (menu === undefined) return null;
  const usable = (id: string | null) => menu.choices.find((c) => c.id === id && c.enabled) ?? null;
  return usable(chosen) ?? usable(menu.default);
}

// The dimension the electrodes are colored by: the Colors choice when it is
// a drive dimension the deck has; from an engine without Colors, the one
// chosen when the deck has it, else the engine's default.
export function driveDimensionOf(scene: SceneMeta, chosen: string | null): DriveDimension | null {
  const dims = scene.drives.dimensions;
  if (scene.electrode_colors !== undefined) {
    const c = colorsChoiceOf(scene, chosen);
    return c === null ? null : (dims.find((d) => d.id === c.id) ?? null);
  }
  return dims.find((d) => d.id === chosen) ?? dims.find((d) => d.id === scene.drives.default) ?? null;
}

// One electrode's drive colors under a dimension: one color with its slot's
// dash, its groups' colors alternating (the first fills it), or the neutral
// in none.
function driveStyle(keys: string[], group: Map<string, DriveGroup>, groupColor: (g: DriveGroup) => string | null, none: string | null): OutlineStyle | null {
  const gs = keys.map((k) => group.get(k)).filter((g): g is DriveGroup => g !== undefined);
  if (gs.length === 0) return none === null ? null : { colors: [none], dash: null };
  if (gs.length === 1) {
    const c = groupColor(gs[0]!);
    return c === null ? null : { colors: [c], dash: gs[0]!.dash_px };
  }
  const cs = gs.map(groupColor);
  return cs.every((c): c is string => c !== null) ? { colors: cs, dash: null } : null;
}

// The views' palette for a theme. `chosen` is the Colors choice made (or,
// from an engine without Colors, the drive dimension); `filled` whether the
// metal is drawn with a fill. Every Colors choice fills the electrode
// (board R20, Q2 and Q4): a drive choice with the group's color (the
// neutral in none, the first group's in two or more), DC voltage with its
// DC color, Each electrode with its own; the edge is the axis ink, with
// the slot's dash (drive slots 5-8), or, in two or more groups, their
// colors alternating; with no fill the edge takes the fill's color. From
// an engine without Colors (and in the meshes' preview) the drive's color
// is the edge over the metal gray. Every color is the engine's.
export function viewPalette(scene: SceneMeta, mode: Mode, chosen: string | null, filled = true): ViewPalette {
  const colors = scene.colors;
  const choice = colorsChoiceOf(scene, chosen);
  const dim = driveDimensionOf(scene, chosen);
  const none = pick(scene.drives.none, mode);
  const metal = pick(colors["metal"], mode);
  const axis = pick(colors["axis"], mode);
  const groupColor = (g: DriveGroup) => pick(g.color, mode);
  const group = new Map((dim?.groups ?? []).map((g) => [g.key, g]));
  const byLabel = new Map<number, OutlineStyle | null>();
  const fillBy = new Map<number, string | null>();
  for (const e of scene.electrodes) {
    if (choice === null || choice.target === "edge") {
      byLabel.set(e.label, driveStyle(dim === null ? [] : (e.drives[dim.id] ?? []), group, groupColor, none));
      fillBy.set(e.label, metal);
      continue;
    }
    if (choice.id === "dc_voltage" || choice.id === "each") {
      // the engine's resolved color of this electrode
      const each = choice.id === "each";
      const c = e.colors === undefined ? null : each ? pick(e.colors.each, mode) : pick(e.colors.dc_voltage, mode);
      const dash = each ? (e.colors?.each.dash_px ?? null) : null;
      const edge = filled ? axis : c;
      byLabel.set(e.label, edge === null ? null : { colors: [edge], dash });
      fillBy.set(e.label, c);
      continue;
    }
    if (dim === null) throw new Error(`Colors › ${choice.label} (${choice.id}) is a fill the views cannot resolve: it is neither DC voltage, Each electrode nor a drive dimension the scene sent`);
    // a drive choice: the group's color fills, the edge in the axis ink
    // (two or more groups alternate their colors on it)
    const style = driveStyle(e.drives[dim.id] ?? [], group, groupColor, none);
    fillBy.set(e.label, style?.colors[0] ?? null);
    const edge = !filled || style === null || style.colors.length > 1 ? style : axis === null ? null : { colors: [axis], dash: style.dash };
    byLabel.set(e.label, edge);
  }
  return {
    mode,
    metal,
    axis,
    killBound: pick(colors["kill_bound"], mode),
    colors: choice,
    dimension: dim,
    outline: (label) => byLabel.get(label) ?? null,
    fill: (label) => (fillBy.has(label) ? (fillBy.get(label) ?? null) : metal),
    group: groupColor,
    split: scene.drives.split_px,
    none,
    authored: pick(colors["authored"], mode),
    station: (kind) => pick(colors[`station_${kind}`], mode),
    fieldContour: pick(colors["field_contour"], mode),
    pathCasing: pick(colors["path_casing"], mode),
    cutFrame: pick(colors["cut_frame"], mode),
    staleHatch: pick(colors["stale_hatch"], mode),
    seam: pick(colors["seam"], mode),
  };
}
