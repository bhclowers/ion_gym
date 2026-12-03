// How the views draw the ion paths and the metal (the view toolbar's Paths
// and Metal menus, board R7 Viewport extras), as the client holds it:
// session memory, per workspace, never saved in the deck. The steps, the
// styles and fills with their words, and the defaults are the theme tokens'
// (ion_gym/viz/theme_tokens.json "paths"; the width and opacity defaults are
// "line"). Only the color settings are sent (view.paths color_by and its
// channel, color or slot), and Draw as Density with its species asks
// view.density (board R8_Density); everything else is drawn by the client,
// the last run's look under live paths included (board R8_Live_paths).

import themeTokens from "../../../ion_gym/viz/theme_tokens.json";
import { LINE } from "../viewport/palette";
import type { RadialMenu } from "../viewport/sceneTypes";
import type { Raw } from "./deck";

export interface Choice {
  id: string;
  label: string;
  help: string;
}

interface PathTokens {
  styles: Choice[];
  style_default: string;
  width_px: number[];
  opacity: number[];
  end_mark_px: number[];
  end_mark_default_px: number;
  // Draw as (Paths or Density, board R8_Density), the density's Species
  // row, and the last run while a flight's live paths draw (board
  // R8_Live_paths): its choices and the dim it is drawn at.
  draw_as: { label: string; choices: Choice[]; default: string; field_off: string; field_off_help: string };
  species: { label: string; help: string };
  last_run: { label: string; help: string; choices: Choice[]; default: string; dim: number };
  // The halo under the run's paths over filled metal or shading (the
  // path_casing token), on or off (board R20 Q3; off to start, PI).
  halo: { label: string; help: string; default: boolean };
  metal: MetalTokens;
}

// The Metal and Colors menus' words and steps (paths.metal): Draw's
// choices, the fills, the one Opacity stepper, the note, Show's toggle under
// each drawing, and the Colors menu's head.
export interface MetalTokens {
  label: string;
  title: string;
  scope: string;
  draw: { label: string; choices: Choice[]; default: string };
  fill_label: string;
  fills: Choice[];
  fill_default: string;
  opacity: { label: string; help: string; steps: number[]; see_through_default: number; outline_why: string };
  // The edges' opacity (Lines), on the Opacity steps: following the fill,
  // or its own step; the stepper's button names and why it is off while it
  // follows.
  lines: { label: string; help: string; follow: { label: string; help: string; default: boolean }; default: number; less: string; more: string; following_why: string };
  note: string;
  overlay: Record<"design" | "solved" | "preview", { label: string; help: string }>;
  colors: { label: string; title: string; scope: string; foot: string };
}

export const PATH_TOKENS = (themeTokens as unknown as { paths: PathTokens }).paths;

// How a path is colored: by mass, by fate, by a recorded channel, or in one
// color (a slot of the palette, or a custom color drawn as given).
export type ColorBy = "mass" | "fate" | "channel" | "one";

export interface PathLook {
  colorBy: ColorBy;
  // The recorded channel chosen (kept when another color is chosen).
  channel: string | null;
  // One color: the palette slot chosen (from 1), or null for the custom
  // color.
  slot: number | null;
  // The custom color (kept while a swatch is chosen).
  custom: string;
  style: string;
  width: number;
  opacity: number;
  ends: boolean;
  endSize: number;
  // "paths" or "density" (the tokens' draw_as choices).
  drawAs: string;
  // The density's species, a choice view.density offers; null until one
  // is chosen (the engine's default, every ion).
  species: string | null;
  // The last run while a flight's live paths draw: "dimmed" or "hidden".
  lastRun: string;
  // Where an r-z deck's z–r section draws the paths across the axis: a
  // choice of view.scene's path_radial; null until one is chosen (the
  // engine's default).
  radial: string | null;
  // The halo under the run's paths while the metal is filled or the field
  // shaded behind them (the tokens' halo).
  halo: boolean;
}

// How the metal is drawn in a workspace (the Metal and Colors menus): the
// Draw choice and the Colors choice (null until chosen: the engine's
// default), the fill, the see-through opacity (kept while the fill is
// Solid or Outline only), and the edges' opacity: following the fill, or
// the Lines step (kept while it follows).
export interface MetalLook {
  draw: string | null;
  colors: string | null;
  fill: string;
  seeThrough: number;
  linesFollow: boolean;
  lines: number;
}

export const SOLID = "solid";
export const SEE_THROUGH = "see_through";
export const OUTLINE = "outline";
export const AS_DESIGNED = "as_designed";
export const AS_SOLVED = "as_solved";

// The custom color offered before one is picked: the palette's first slot's
// light value, so Custom starts from a color the user has seen.
export function pathLookDefaults(firstSwatch: string): PathLook {
  return {
    colorBy: "mass",
    channel: null,
    slot: 1,
    custom: firstSwatch,
    style: PATH_TOKENS.style_default,
    width: LINE.path_width,
    opacity: LINE.trajectory_alpha,
    ends: true,
    endSize: PATH_TOKENS.end_mark_default_px,
    drawAs: PATH_TOKENS.draw_as.default,
    species: null,
    lastRun: PATH_TOKENS.last_run.default,
    radial: null,
    halo: PATH_TOKENS.halo.default,
  };
}

// What the views draw a halo over: nothing while the halo is off, so no
// halo is drawn and no "unhaloed" note is shown.
export const NOTHING_UNDER = { shaded: false, metal: [] as const };

// What every view request that places a path is asked beyond its own
// settings (view.scene, view.field, view.paths, view.density, view.probe,
// view.ion): the radial choice, only on a deck whose scene offers one
// (menu: view.scene's path_radial) and only when it is not the engine's
// default, so a default request is unchanged.
export function radialArgsOf(look: PathLook, menu: RadialMenu | null | undefined): Raw {
  if (menu == null || look.radial === null || look.radial === menu.default) return {};
  return { radial: look.radial };
}

export const DENSITY = "density";
export const LAST_RUN_HIDDEN = "hidden";

// The paths are drawn as a density: Draw as Density with a run to bin.
export function densityDrawn(look: PathLook, run: string | null): boolean {
  return look.drawAs === DENSITY && run !== null;
}

// What view.density is asked for beyond the run: the species, once one is
// chosen (until then the engine's default).
export function densityArgsOf(look: PathLook): Raw {
  return look.species === null ? {} : { species: look.species };
}

export const METAL_DEFAULTS: MetalLook = {
  draw: null,
  colors: null,
  fill: PATH_TOKENS.metal.fill_default,
  seeThrough: PATH_TOKENS.metal.opacity.see_through_default,
  linesFollow: PATH_TOKENS.metal.lines.follow.default,
  lines: PATH_TOKENS.metal.lines.default,
};

export function pathLookOf(chosen: Partial<PathLook> | undefined, firstSwatch: string): PathLook {
  return { ...pathLookDefaults(firstSwatch), ...(chosen ?? {}) };
}

export function metalLookOf(chosen: Partial<MetalLook> | undefined): MetalLook {
  return { ...METAL_DEFAULTS, ...(chosen ?? {}) };
}

// What view.paths is asked for beyond the scheme: the color settings only.
// A channel not yet chosen asks for the first one the run recorded.
export function pathColorArgsOf(look: PathLook, firstChannel: string | null): Raw {
  if (look.colorBy === "channel") {
    const channel = look.channel ?? firstChannel;
    return channel === null ? {} : { color_by: "channel", channel };
  }
  if (look.colorBy === "one") return look.slot !== null ? { color_by: "one", slot: look.slot } : { color_by: "one", color: look.custom };
  if (look.colorBy === "fate") return { color_by: "fate" };
  return {};
}

// The metal's fill opacity as drawn: 1 solid, the see-through step, or 0
// (no fill: outline only).
export function metalOpacityOf(m: Pick<MetalLook, "fill" | "seeThrough">): number {
  if (m.fill === OUTLINE) return 0;
  return m.fill === SEE_THROUGH ? m.seeThrough : 1;
}

// The Opacity stepper's value: 1.0 while Solid, else the see-through step
// (kept, and shown, while Outline only).
export function opacityShownOf(m: MetalLook): number {
  return m.fill === SOLID ? 1 : m.seeThrough;
}

// A step of the Opacity stepper as a change of the look: 1.0 is Solid, a
// step under it See-through at that step (the board's one stepper).
export function opacityStep(v: number): Partial<MetalLook> {
  return v >= 1 ? { fill: SOLID } : { fill: SEE_THROUGH, seeThrough: v };
}

// The electrodes' edges' opacity as drawn (the Lines row): following the
// fill, 1 over Solid, the see-through step over See-through, and 1 for
// Outline only, where the edges are the whole drawing; not following, the
// Lines step under every fill.
export function metalLineOpacityOf(m: Pick<MetalLook, "fill" | "seeThrough" | "linesFollow" | "lines">): number {
  if (!m.linesFollow) return m.lines;
  return m.fill === SEE_THROUGH ? m.seeThrough : 1;
}

// Follow the fill switched as a change of the look: off, the Lines step
// starts at the opacity the edges are drawn at now, so nothing jumps.
export function linesFollowChoice(m: MetalLook, follow: boolean): Partial<MetalLook> {
  return follow ? { linesFollow: true } : { linesFollow: false, lines: metalLineOpacityOf(m) };
}

// What view.capture is asked for the edges: their opacity, left out at the
// engine's default (the tokens' lines.default), so a default request is
// unchanged.
export function lineArgsOf(m: MetalLook): Raw {
  const lines = metalLineOpacityOf(m);
  return lines === PATH_TOKENS.metal.lines.default ? {} : { lines };
}

// A fill choice as a change of the look: See-through from Solid starts at
// the token's default step.
export function fillChoice(m: MetalLook, fill: string): Partial<MetalLook> {
  return fill === SEE_THROUGH && m.seeThrough >= 1 ? { fill, seeThrough: PATH_TOKENS.metal.opacity.see_through_default } : { fill };
}

// The Draw in force: As solved where the engine offers no Draw or says it
// does not apply (the whole assembly, the meshes' preview), else the one
// chosen, else the engine's default.
export function drawOf(menu: { enabled: boolean; default: string; choices: { id: string }[] } | null | undefined, chosen: string | null): string {
  if (menu == null || !menu.enabled) return AS_SOLVED;
  return chosen !== null && menu.choices.some((c) => c.id === chosen) ? chosen : menu.default;
}

// The theme's defaults in words, for the menu's Reset.
export function pathDefaultsText(): string {
  const style = PATH_TOKENS.styles.find((s) => s.id === PATH_TOKENS.style_default)?.label ?? PATH_TOKENS.style_default;
  return `${style}, ${LINE.path_width.toFixed(1)} px, opacity ${LINE.trajectory_alpha.toFixed(1)}, end marks on at ${PATH_TOKENS.end_mark_default_px} px`;
}
