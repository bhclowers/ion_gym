// The 3-D view's frame and camera presets, from the engine's views: the
// axial deck axis (an axis the engine marks axial) runs left to right, and
// "up" is the primary view's vertical deck axis. The presets look at the
// instrument from the side, from the top, along the axis, or obliquely
// (Iso); each keeps the axial coordinate horizontal where it is in view.
// Pure numbers; the renderer applies them to its camera.

import { isBox } from "./camera2d";
import type { ViewInfo } from "./sceneTypes";

export type Vec3 = [number, number, number];

export const PRESETS = ["iso", "axis", "side", "top"] as const;
export type Preset3d = (typeof PRESETS)[number];
export const PRESET_LABEL: Record<Preset3d, string> = { iso: "Iso", axis: "Along axis", side: "Side", top: "Top" };

// The oblique preset's turn about "up" and its rise, in degrees.
export const ISO_TURN_DEG = 32;
export const ISO_RISE_DEG = 24;

const DECK_AXES = ["x", "y", "z"];

export function unit(axis: string): Vec3 | null {
  const i = DECK_AXES.indexOf(axis);
  if (i < 0) return null;
  const v: Vec3 = [0, 0, 0];
  v[i] = 1;
  return v;
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function add(...vs: Vec3[]): Vec3 {
  return vs.reduce<Vec3>((o, v) => [o[0] + v[0], o[1] + v[1], o[2] + v[2]], [0, 0, 0]);
}

function normalize(a: Vec3): Vec3 {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return scale(a, 1 / n);
}

export interface Frame3d {
  right: Vec3;
  up: Vec3;
  toward: Vec3;
  center: Vec3;
  radius: number;
}

// The frame of a deck's 3-D view; a proper rotation (toward = right x up),
// so nothing is mirrored.
export function frame3d(views: readonly ViewInfo[], extent: readonly number[] | null): Frame3d | null {
  if (extent === null || extent.length < 6) return null;
  const axes = views.flatMap((v) => [v.h_axis, v.v_axis]).filter((a) => a !== null);
  const axial = axes.find((a) => a.axial)?.deck_axis ?? "x";
  const primary = views.find((v) => v.primary) ?? views[0];
  const pv = primary?.v_axis?.deck_axis;
  const ph = primary?.h_axis?.deck_axis;
  const upAxis = pv !== undefined && pv !== axial ? pv : ph !== undefined && ph !== axial ? ph : DECK_AXES.find((a) => a !== axial)!;
  const right = unit(axial);
  const up = unit(upAxis);
  if (right === null || up === null) return null;
  const e = extent as [number, number, number, number, number, number];
  const center: Vec3 = [(e[0] + e[1]) / 2, (e[2] + e[3]) / 2, (e[4] + e[5]) / 2];
  const radius = Math.hypot(e[1] - e[0], e[3] - e[2], e[5] - e[4]) / 2 || 1;
  return { right, up, toward: cross(right, up), center, radius };
}

export interface Pose {
  // From the target toward the camera.
  dir: Vec3;
  up: Vec3;
}

export function presetPose(frame: Frame3d, preset: Preset3d): Pose {
  const { right, up, toward } = frame;
  switch (preset) {
    case "side":
      return { dir: toward, up };
    case "top":
      return { dir: up, up: scale(toward, -1) };
    case "axis":
      return { dir: scale(right, -1), up };
    case "iso": {
      const t = (ISO_TURN_DEG * Math.PI) / 180;
      const r = (ISO_RISE_DEG * Math.PI) / 180;
      const flat = add(scale(toward, Math.cos(t)), scale(right, -Math.sin(t)));
      return { dir: normalize(add(scale(flat, Math.cos(r)), scale(up, Math.sin(r)))), up };
    }
  }
}

// The rotation of v about the unit axis k by `angle` radians (right-handed).
function rotate(v: Vec3, k: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return add(scale(v, c), scale(cross(k, v), s), scale(k, dot(k, v) * (1 - c)));
}

// A turn of the 3-D view about the screen's own axes (a trackball): the
// camera's offset from its target and its up, turned together, so the view
// has no pole to stop at and the screen's up turns with it. `yaw` turns
// about the screen's vertical and `pitch` about its horizontal, in radians,
// signed as a drag goes (right and down positive): the scene follows the
// pointer, so the camera goes the other way. Both at once are one turn about
// the axis between them. Refuses an up along the line of sight (no screen
// axes), which a posed camera never has.
export function turnAboutScreen(offset: Vec3, up: Vec3, yaw: number, pitch: number): { offset: Vec3; up: Vec3 } {
  const back = normalize(offset);
  const across = cross(up, back);
  if (Math.hypot(...across) < 1e-12) throw new Error("the 3-D camera's up lies along its line of sight: the screen has no axes to turn about");
  const right = normalize(across);
  const screenUp = cross(back, right);
  const axis = add(scale(screenUp, -yaw), scale(right, -pitch));
  const angle = Math.hypot(...axis);
  if (angle === 0) return { offset, up: screenUp };
  const k = scale(axis, 1 / angle);
  return { offset: rotate(offset, k, angle), up: normalize(rotate(screenUp, k, angle)) };
}

// The arrow keys' turn step in the 3-D view, in degrees.
export const TURN_STEP_DEG = 15;

const ARROWS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

// What an arrow key does in the 3-D view: turn the scene by the step about
// the screen's own axes, as a drag that way does (left and right about the
// screen's vertical, up and down about its horizontal; turnAboutScreen), or,
// with Shift, pan by a screen step ([-1, 0, 1] each way, down positive).
// Null for any other key.
export type ArrowAction3d = { kind: "turn"; yaw: number; pitch: number } | { kind: "pan"; dx: number; dy: number };

export function arrowAction3d(key: string, shift: boolean): ArrowAction3d | null {
  const s = ARROWS[key];
  if (s === undefined) return null;
  if (shift) return { kind: "pan", dx: s[0], dy: s[1] };
  const a = (TURN_STEP_DEG * Math.PI) / 180;
  return { kind: "turn", yaw: s[0] * a, pitch: s[1] * a };
}

// The camera step that zooms the 3-D view to a box dragged on it (CSS px
// from the plot's top left, corners in any order) in a plot of w by h: the
// pan (a drag of dx, dy px, as the renderer's pan3d takes it) that brings
// the box's center to the view's center, then the zoom factor at which the
// box's tighter side fills the view (fitted, never stretched: the camera is
// orthographic with one scale). Null for a slip under BOX_MIN_PX a side.
export function boxStep3d(w: number, h: number, x0: number, y0: number, x1: number, y1: number): { dx: number; dy: number; factor: number } | null {
  if (!isBox(x0, y0, x1, y1) || !(w > 0 && h > 0)) return null;
  const bw = Math.abs(x1 - x0);
  const bh = Math.abs(y1 - y0);
  return { dx: w / 2 - (x0 + x1) / 2, dy: h / 2 - (y0 + y1) / 2, factor: Math.min(w / bw, h / bh) };
}

// Where each deck axis points on screen for a camera pose: [right, up]
// components, for the axis triad.
export function screenBasis(pose: Pose): [number, number][] {
  const f = scale(pose.dir, -1);
  const sr = normalize(cross(f, pose.up));
  const su = normalize(cross(sr, f));
  return DECK_AXES.map((a) => {
    const e = unit(a)!;
    return [dot(e, sr), dot(e, su)];
  });
}
