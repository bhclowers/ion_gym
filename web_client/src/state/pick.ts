// Picking and the 3-D cut as the client holds them (boards R8 Hover and
// picking, R8 Capped cuts): session memory, never saved in the deck. What
// view.scene is asked for beyond the section cuts is built here, and
// nothing else: the cut's position is the section cut of its axis (one cut
// per axis, shared by the 3-D view and the sections); on the whole
// assembly, the world plane's own position.

import type { SceneData } from "../viewport/sceneTypes";
import type { Raw } from "./deck";

// What is picked in the views besides an electrode (an electrode is the
// app's selection): an ion of a run, drawn on top with its card; `only`
// hides the other paths (Show only this ion) until the pick is cleared. A
// point is a pinned spot of a 2-D view whose exact value view.probe gives.
export type ViewPick =
  | { kind: "path"; run: string; ion: number; only: boolean }
  | { kind: "point"; view: string; h: number; v: number };

// The 3-D cut chosen for a deck: the plane (a deck axis, or null for none)
// and the side kept; an r-z deck's opening (null: the engine's default).
export interface ViewCut3d {
  axis: string | null;
  keep: string;
  opening: string | null;
}

// With none chosen: no plane on a deck; on the whole assembly, whose menu
// names a default plane (plane_default), the plane the engine drew for it.
export function cut3dOf(scene: SceneData | null, chosen: ViewCut3d | undefined): ViewCut3d {
  const byDefault = scene?.cut_menu?.plane_default != null ? (scene.cut3d?.axis ?? null) : null;
  return chosen ?? { axis: byDefault, keep: scene?.cut3d?.keep ?? scene?.cut_menu?.keep_default ?? "below", opening: null };
}

// The Cut menu's choice made: on the whole assembly the plane and the
// opening are one or the other (the engine's menu says exclusive), so a
// plane chosen clears the opening and an opening other than none clears
// the plane.
export function cutPatchOf(scene: SceneData | null, patch: Partial<ViewCut3d>): Partial<ViewCut3d> {
  const menu = scene?.cut_menu;
  if (menu?.exclusive !== true) return patch;
  if (patch.axis != null) return { ...patch, opening: null };
  if (patch.opening != null && patch.opening !== menu.opening_default) return { ...patch, axis: null };
  return patch;
}

// What view.scene takes for the 3-D cut: cut3d when a plane the engine
// offers is chosen, the opening on an r-z deck when it is not the default.
export function cut3dArgsOf(scene: SceneData | null, chosen: ViewCut3d | undefined): Raw {
  const menu = scene?.cut_menu;
  if (menu == null || chosen === undefined) return {};
  const out: Raw = {};
  if (chosen.axis !== null && menu.planes.some((p) => p.id === chosen.axis)) out["cut3d"] = { axis: chosen.axis, keep: chosen.keep };
  if (chosen.opening !== null && menu.openings.some((o) => o.id === chosen.opening) && chosen.opening !== menu.opening_default) out["opening"] = chosen.opening;
  return out;
}

// The key the cuts (and the views' cameras) are kept under: the loaded
// deck's, or the subject View › Show draws instead: the whole assembly's
// own (its cut is one world plane, never a stage's), or a stage not being
// edited (its own cuts, never the loaded deck's). `subject` is what the
// view requests carry (viewShow.subjectArgsOf): null for the loaded deck.
export function cutKeyOf(deck: string | null | undefined, subject: string | null): string {
  return subject !== null ? `${deck ?? ""}|${subject}` : (deck ?? "");
}

// What view.scene takes for the whole assembly's cut: the world plane
// (cut3d) and, once moved, its position on that axis (cut_mm), or the
// quarter (opening); the sections take no cut. With nothing chosen the
// engine draws its default plane (nothing is sent until it is moved); a
// plane of None is sent as cut3d {axis: "none"} where the engine has a
// default plane.
export function wholeCutArgsOf(scene: SceneData | null, chosen: ViewCut3d | undefined, cuts: Record<string, number>): Raw {
  const menu = scene?.cut_menu;
  const drawn = scene?.cut3d?.axis ?? null;
  if (chosen === undefined) {
    // the default plane, moved by its stepper, its handle or the keys
    if (menu?.plane_default == null || drawn === null || cuts[drawn] === undefined) return {};
    return { cut3d: { axis: drawn, keep: scene?.cut3d?.keep ?? menu.keep_default }, cut_mm: { [drawn]: cuts[drawn] } };
  }
  const out = cut3dArgsOf(scene, chosen);
  if (chosen.axis === null && menu?.plane_default != null && out["opening"] === undefined) out["cut3d"] = { axis: "none" };
  const axis = (out["cut3d"] as { axis?: string } | undefined)?.axis;
  if (axis !== undefined && axis !== "none" && cuts[axis] !== undefined) out["cut_mm"] = { [axis]: cuts[axis] };
  return out;
}
