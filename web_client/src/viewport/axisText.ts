// The text a 2-D view (and the PE surface's map) draws around its plot, at
// Plot and view text (board R9_Plot_text): the sizes, the gutters that hold
// the tick labels and axis names, the 1-2-5 tick steps that keep labels
// apart, and the mark labels left out where two would touch. The pane keeps
// its size; the text takes room inside it. Display only: no number the
// engine sent changes.

import { PLOT_TEXT_SCALE, VIEW_TEXT, labelWidth, plotPx } from "../theme/plotText";
import { TICK_PX_H, TICK_PX_V, autoStep, formatTick, rangeOf, ticksIn, type Cam2, type Size } from "./camera2d";

export interface ViewFonts {
  // tick labels and mark labels (px)
  tick: number;
  // axis names (px)
  name: number;
}

export function viewFonts(scale: number): ViewFonts {
  return { tick: plotPx(VIEW_TEXT.xs, scale), name: plotPx(VIEW_TEXT.sm, scale) };
}

// The 3-D tile's axis triad at the base size (CSS px): its box and the
// arms' origin in it. The names are drawn at the tick size.
export const TRIAD_BOX = { w: 72, h: 56, x0: 24, y0: 34 } as const;

// How much the triad's box (and its origin) grows at Plot and view text
// `percent` (board R11_Plot_text_clipping, Q2): by the names' size over the
// views' base size, never smaller; the arms keep their length.
export function triadScale(percent: number): number {
  return Math.max(1, viewFonts(percent / PLOT_TEXT_SCALE.base).tick / VIEW_TEXT.xs);
}

export interface Gutters {
  l: number;
  r: number;
  t: number;
  b: number;
}

// The gutters at the engine's sizes: what every view had before the text
// could grow, kept as the least.
export const BASE_GUTTERS: Gutters = { l: 46, r: 12, t: 10, b: 36 };

// Tick marks are this long (px), labels this far from them.
const TICK_LEN = 4;
const LABEL_GAP = 6;
// A vertical axis's labels sit at least this many label heights apart.
const V_LABEL_PITCH = 1.7;
// Two mark labels closer than this (px) count as touching.
const MARK_GAP = 4;

// Where the text sits in its gutter, from the fonts: the tick labels'
// baseline below the plot, the axis name's baseline below it, the vertical
// axis name's baseline from the left edge (it is drawn turned a quarter
// left, so its letters rise towards the edge), a vertical tick label's
// baseline offset from its tick, and a mark label's from its mark.
export function textPlaces(f: ViewFonts) {
  const tickBase = TICK_LEN + f.tick;
  const nameBase = tickBase + 5 + f.name;
  return {
    tickLen: TICK_LEN,
    labelGap: LABEL_GAP,
    tickBase,
    nameBase,
    nameX: Math.round(2 + 0.83 * f.name),
    vTickDy: Math.round(f.tick * 0.32 * 10) / 10,
    markDy: f.tick + 1,
  };
}

// The 1-2-5 tick step on a horizontal axis whose labels keep one font size
// apart (and never closer than the views' least spacing); a coarser step
// never needs more digits, so one look at the labels settles it.
export function hTickStep(pxPerMm: number, lo: number, hi: number, tick: number): number {
  const first = autoStep(pxPerMm, TICK_PX_H);
  const need = widest(lo, hi, first, tick) + tick;
  return first * pxPerMm >= need ? first : autoStep(pxPerMm, need);
}

// The 1-2-5 tick step on a vertical axis: labels V_LABEL_PITCH heights apart.
export function vTickStep(pxPerMm: number, tick: number): number {
  return autoStep(pxPerMm, Math.max(TICK_PX_V, V_LABEL_PITCH * tick));
}

// The widest tick label between lo and hi at `step`, in px.
export function widest(lo: number, hi: number, step: number, px: number): number {
  return ticksIn(lo, hi, step).reduce((w, v) => Math.max(w, labelWidth(formatTick(v, step), px)), 0);
}

export interface AxisPlan {
  th: number;
  tv: number;
  // the room the labels need: the widest vertical tick label, half the widest horizontal one
  vWidest: number;
  hHalf: number;
}

export function axisPlan(cam: Cam2, size: Size, f: ViewFonts): AxisPlan {
  const r = rangeOf(cam, size);
  const th = hTickStep(cam.sx, r.h0, r.h1, f.tick);
  const tv = vTickStep(cam.sy, f.tick);
  return { th, tv, vWidest: widest(r.v0, r.v1, tv, f.tick), hHalf: widest(r.h0, r.h1, th, f.tick) / 2 };
}

// The gutters the text needs: room for the vertical axis name and the
// widest vertical tick label on the left, the tick labels and the axis name
// below, half a label above the top tick and beside the last; never less
// than `base`.
export function guttersFor(f: ViewFonts, plan: Pick<AxisPlan, "vWidest" | "hHalf"> | null, base: Gutters = BASE_GUTTERS): Gutters {
  const p = textPlaces(f);
  const vWidest = plan?.vWidest ?? 0;
  const hHalf = plan?.hHalf ?? 0;
  return {
    l: Math.max(base.l, Math.ceil(p.nameX + 4 + vWidest + LABEL_GAP)),
    r: Math.max(base.r, Math.ceil(hHalf + 2)),
    t: Math.max(base.t, Math.ceil(f.tick / 2 + 2)),
    b: Math.max(base.b, Math.ceil(p.nameBase + 4)),
  };
}

export function widerGutters(a: Gutters, b: Gutters): Gutters {
  return { l: Math.max(a.l, b.l), r: Math.max(a.r, b.r), t: Math.max(a.t, b.t), b: Math.max(a.b, b.b) };
}

export function sameGutters(a: Gutters, b: Gutters): boolean {
  return a.l === b.l && a.r === b.r && a.t === b.t && a.b === b.b;
}

// A mark label where it is drawn: its anchor on the baseline, the side of
// the anchor its text takes ("end": the text ends there, left of its mark;
// "start": it starts there, right of its mark), its text, and whether it is
// kept first (a station's).
export interface PlacedLabel {
  x: number;
  y: number;
  side: "end" | "start";
  text: string;
  first: boolean;
}

// Where a mark's label sits (board R16_Capture_station_label, Q2): ending
// MARK_GAP px left of its mark at markX, or, where that would cross the
// plot's left edge at left, starting MARK_GAP px right of it instead, as
// Capture places a station's name (viz_core._flip_at_panel_edge). Where
// that would cross the plot's right edge at right too (a narrow side view),
// it ends at the right edge, inside the plot, so no label is cut off at
// the plot's edge; fitMarkText first shortens a label wider than the plot.
export function markSide(markX: number, text: string, px: number, left: number, right = Infinity): { x: number; side: "end" | "start" } {
  const w = labelWidth(text, px);
  const end = markX - MARK_GAP;
  if (end - w >= left) return { x: end, side: "end" };
  const start = markX + MARK_GAP;
  return start + w <= right ? { x: start, side: "start" } : { x: right, side: "end" };
}

// A mark label no wider than `room` px: as sent, or cut at the last
// character that fits, with an ellipsis (the whole text stays the engine's;
// only what is drawn is shortened).
export function fitMarkText(text: string, px: number, room: number): string {
  if (labelWidth(text, px) <= room) return text;
  let n = text.length;
  while (n > 0 && labelWidth(`${text.slice(0, n).trimEnd()}…`, px) > room) n -= 1;
  return n > 0 ? `${text.slice(0, n).trimEnd()}…` : "";
}

// The labels drawn, by index: the first-kept ones (the stations') before the
// rest, each in its order, and each only if it touches none already kept.
export function keptLabels(labels: readonly PlacedLabel[], px: number): number[] {
  const order = labels.map((_l, i) => i).sort((a, b) => Number(labels[b]!.first) - Number(labels[a]!.first) || a - b);
  const boxes: [number, number, number, number][] = [];
  const kept: number[] = [];
  for (const i of order) {
    const l = labels[i]!;
    const w = labelWidth(l.text, px);
    const x0 = l.side === "end" ? l.x - w : l.x;
    const box: [number, number, number, number] = [x0, l.y - px * 0.8, x0 + w, l.y + px * 0.2];
    const touches = boxes.some((o) => box[0] < o[2] + MARK_GAP && o[0] < box[2] + MARK_GAP && box[1] < o[3] + MARK_GAP && o[1] < box[3] + MARK_GAP);
    if (touches) continue;
    boxes.push(box);
    kept.push(i);
  }
  return kept.sort((a, b) => a - b);
}
