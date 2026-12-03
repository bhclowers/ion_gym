// The View's field layer settings (the Field menu) and cuts, as the client
// holds them: session memory, per workspace, never saved in the deck. The
// choices, their words and the defaults after a solve are the engine's
// (view.scene field_layer); the client keeps which one is chosen. What is
// sent to view.field is built here, and nothing else: the Shading and
// Contours switches and the opacity change only how the client draws, so
// they are never sent; with both switched off the layer is off and nothing
// is asked.

import type { FieldMenu, SceneData, ViewCut } from "../viewport/sceneTypes";
import type { Raw } from "./deck";

export interface FieldSettings {
  // One quantity at a time, the same for shading and contours.
  quantity: string;
  drive: string;
  range: string;
  lines: number;
  shading: boolean;
  contours: boolean;
  opacity: number;
}

// The layer is off: shading and contours both switched off.
export function fieldOff(s: FieldSettings | null): boolean {
  return s === null || (!s.shading && !s.contours);
}

// The settings in force: the ones chosen over the engine's defaults; null
// when the engine sends no field menu (it has no field layer).
export function fieldSettingsOf(chosen: Partial<FieldSettings> | undefined, menu: FieldMenu | undefined): FieldSettings | null {
  if (menu === undefined) return null;
  return { ...menu.defaults, ...(chosen ?? {}) };
}

// What view.field is asked for: null when the layer is off.
export function fieldArgsOf(s: FieldSettings | null, cuts: Record<string, number>): Raw | null {
  if (s === null || fieldOff(s)) return null;
  const args: Raw = { quantity: s.quantity, drive: s.drive, range: s.range, lines: s.lines };
  if (Object.keys(cuts).length > 0) args["cut_mm"] = { ...cuts };
  return args;
}

// The cuts view.scene takes: those on the axes its views cut (an r-z
// deck's end-on cut is the field layer's alone).
export function sceneCutArgsOf(scene: SceneData | null, cuts: Record<string, number>): Raw {
  const axes = new Set((scene?.views ?? []).map((v) => v.cut?.axis).filter((a): a is string => a !== undefined));
  const mine = Object.fromEntries(Object.entries(cuts).filter(([a]) => axes.has(a)));
  return Object.keys(mine).length > 0 ? { cut_mm: mine } : {};
}

// The position one node over from a cut, as the engine numbers its nodes
// (first node + node x step); null past either end, or when the engine did
// not say.
export function steppedCut(cut: ViewCut, dir: -1 | 1): number | null {
  const { node, n_nodes: n, step_mm: step, first_mm: first } = cut;
  if (node === undefined || n === undefined || step === undefined || first === undefined) return null;
  const next = node + dir;
  return next < 0 || next >= n ? null : first + next * step;
}

// One step along a list of allowed values (the line counts, the
// opacities) from the current one; the current one when at an end.
export function stepAlong(values: readonly number[], now: number, dir: -1 | 1): number {
  const i = values.findIndex((v) => v === now);
  if (i < 0) {
    const above = values.findIndex((v) => v > now);
    const at = above < 0 ? values.length - 1 : dir > 0 ? above : Math.max(0, above - 1);
    return values[at] ?? now;
  }
  return values[Math.min(values.length - 1, Math.max(0, i + dir))] ?? now;
}
