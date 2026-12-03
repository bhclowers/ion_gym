// A 2-D view's camera as plain numbers: the view's center in mm and its
// scale on each axis in CSS pixels per mm. At true scale both scales are
// equal; Stretch lets an axial view's two scales differ, and the badge then
// states their ratio. Display only: nothing here changes a number the
// engine sent.

export interface Cam2 {
  cx: number;
  cy: number;
  sx: number;
  sy: number;
}

export interface Size {
  w: number;
  h: number;
}

export interface Range2 {
  h0: number;
  h1: number;
  v0: number;
  v1: number;
}

// The margin a fit leaves around the instrument, as a fraction of its size.
export const FIT_PAD = 0.04;
// Zoom per wheel notch and per + or - key.
export const ZOOM_STEP = 1.25;
// Arrow keys pan by this fraction of the view.
export const PAN_STEP = 0.1;
// Smallest tick, grid and box-zoom spacings, in CSS pixels.
export const TICK_PX_H = 56;
export const TICK_PX_V = 36;
export const GRID_PX = 24;
export const BOX_MIN_PX = 6;

function validSize(size: Size | null): size is Size {
  return size !== null && size.w > 0 && size.h > 0;
}

// Fits an extent [h0, h1, v0, v1] (mm) into the view: at true scale the
// tighter axis decides and the other widens; stretched, each axis fills.
export function fit2d(extent: readonly number[], size: Size | null, stretch: boolean): Cam2 | null {
  if (!validSize(size) || extent.length < 4) return null;
  const [h0, h1, v0, v1] = extent as [number, number, number, number];
  const dh = Math.max(h1 - h0, 1e-9) * (1 + 2 * FIT_PAD);
  const dv = Math.max(v1 - v0, 1e-9) * (1 + 2 * FIT_PAD);
  const sx = size.w / dh;
  const sy = size.h / dv;
  const s = Math.min(sx, sy);
  return { cx: (h0 + h1) / 2, cy: (v0 + v1) / 2, sx: stretch ? sx : s, sy: stretch ? sy : s };
}

export function rangeOf(cam: Cam2, size: Size): Range2 {
  const hw = size.w / 2 / cam.sx;
  const hh = size.h / 2 / cam.sy;
  return { h0: cam.cx - hw, h1: cam.cx + hw, v0: cam.cy - hh, v1: cam.cy + hh };
}

// Screen position (CSS px from the view's top left) of a point in mm.
export function toPx(cam: Cam2, size: Size, h: number, v: number): [number, number] {
  return [size.w / 2 + (h - cam.cx) * cam.sx, size.h / 2 - (v - cam.cy) * cam.sy];
}

export function fromPx(cam: Cam2, size: Size, x: number, y: number): [number, number] {
  return [cam.cx + (x - size.w / 2) / cam.sx, cam.cy - (y - size.h / 2) / cam.sy];
}

// Moves the view by a drag of (dx, dy) CSS pixels.
export function pan2d(cam: Cam2, dx: number, dy: number): Cam2 {
  return { ...cam, cx: cam.cx - dx / cam.sx, cy: cam.cy + dy / cam.sy };
}

// Zooms by `factor` keeping the point under (x, y) where it is.
export function zoomAt(cam: Cam2, size: Size, factor: number, x: number, y: number): Cam2 {
  const [h, v] = fromPx(cam, size, x, y);
  const sx = cam.sx * factor;
  const sy = cam.sy * factor;
  return { sx, sy, cx: h - (x - size.w / 2) / sx, cy: v + (y - size.h / 2) / sy };
}

// The zoom range about a view's own fit (board R16_View_small_things, Q1
// A): every view, 2-D and 3-D, from a tenth of the scale F gives to a
// thousand times it. Chosen, the same for every deck: the fit follows the
// deck's extent and the view's size.
export const ZOOM_IN_MAX = 1000;
export const ZOOM_OUT_MIN = 0.1;
// Which end of the range a zoom was held at, if any.
export type ZoomEnd = "in" | "out" | null;

// What the status line says while a zoom is held at an end.
export function zoomLimitText(end: Exclude<ZoomEnd, null>): string {
  return `Zoom limit: ${end === "in" ? ZOOM_IN_MAX : ZOOM_OUT_MIN} × the fit. F fits.`;
}

// The factor that keeps a scale `ratio` times the fit's inside the range,
// and the end it was held at.
export function limitFactor(factor: number, ratios: readonly number[]): { factor: number; held: ZoomEnd } {
  const lo = Math.max(...ratios.map((k) => ZOOM_OUT_MIN / k));
  const hi = Math.min(...ratios.map((k) => ZOOM_IN_MAX / k));
  if (factor > hi) return { factor: Math.max(hi, 1), held: "in" };
  if (factor < lo) return { factor: Math.min(lo, 1), held: "out" };
  return { factor, held: null };
}

// zoomAt inside the range about `fit` (the camera F gives now): a step past
// an end goes only to the end, and one at the end does nothing.
export function zoomAtLimited(cam: Cam2, size: Size, factor: number, x: number, y: number, fit: Cam2 | null): { cam: Cam2; held: ZoomEnd } {
  if (fit === null) return { cam: zoomAt(cam, size, factor, x, y), held: null };
  const f = limitFactor(factor, [cam.sx / fit.sx, cam.sy / fit.sy]);
  return { cam: f.factor === 1 ? cam : zoomAt(cam, size, f.factor, x, y), held: f.held };
}

// boxZoom inside the range about `fit`: a box past the in end zooms to the
// end, on the box's center (not refused, not ignored).
export function boxZoomLimited(cam: Cam2, size: Size, x0: number, y0: number, x1: number, y1: number, stretch: boolean, fit: Cam2 | null): { cam: Cam2; held: ZoomEnd } {
  const next = boxZoom(cam, size, x0, y0, x1, y1, stretch);
  if (fit === null || next === cam) return { cam: next, held: null };
  const over = Math.max(next.sx / fit.sx, next.sy / fit.sy) / ZOOM_IN_MAX;
  return over > 1 ? { cam: { ...next, sx: next.sx / over, sy: next.sy / over }, held: "in" } : { cam: next, held: null };
}

// A drag from (x0, y0) to (x1, y1) spans a box: at least BOX_MIN_PX on each
// side. A smaller one is a slip of the pointer and zooms nothing.
export function isBox(x0: number, y0: number, x1: number, y1: number): boolean {
  return Math.abs(x1 - x0) >= BOX_MIN_PX && Math.abs(y1 - y0) >= BOX_MIN_PX;
}

// Zooms to a box dragged from (x0, y0) to (x1, y1): at true scale the box is
// fitted and the other axis widens; stretched, the box fills the view.
export function boxZoom(cam: Cam2, size: Size, x0: number, y0: number, x1: number, y1: number, stretch: boolean): Cam2 {
  if (!isBox(x0, y0, x1, y1)) return cam;
  const [ha, va] = fromPx(cam, size, Math.min(x0, x1), Math.max(y0, y1));
  const [hb, vb] = fromPx(cam, size, Math.max(x0, x1), Math.min(y0, y1));
  const sx = size.w / (hb - ha);
  const sy = size.h / (vb - va);
  const s = Math.min(sx, sy);
  return { cx: (ha + hb) / 2, cy: (va + vb) / 2, sx: stretch ? sx : s, sy: stretch ? sy : s };
}

function significant(v: number, digits: number): string {
  return String(Number(v.toPrecision(digits)));
}

// The badge: "1:1" at true scale; stretched, "h:v = 1:k" where k is how
// many times larger a millimeter is drawn on the vertical axis.
export function scaleBadge(cam: Cam2 | null, hName: string, vName: string, stretched: boolean): string {
  if (!stretched) return "1:1";
  if (cam === null) return `${hName}:${vName} stretched`;
  const k = cam.sy / cam.sx;
  return `${hName}:${vName} = 1:${k >= 10 ? String(Math.round(k)) : significant(k, 2)}`;
}

// The smallest 1, 2 or 5 times a power of ten (mm) whose drawn spacing is
// at least minPx at pxPerMm.
export function autoStep(pxPerMm: number, minPx: number): number {
  if (!(pxPerMm > 0) || !Number.isFinite(pxPerMm)) return Number.NaN;
  const target = minPx / pxPerMm;
  const p = Math.pow(10, Math.floor(Math.log10(target)));
  for (const m of [1, 2, 5, 10]) {
    if (m * p >= target * (1 - 1e-9)) return m * p;
  }
  return 10 * p;
}

// The multiples of `step` inside [lo, hi].
export function ticksIn(lo: number, hi: number, step: number): number[] {
  if (!(step > 0) || !Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  const out: number[] = [];
  const first = Math.ceil(lo / step - 1e-9);
  const last = Math.floor(hi / step + 1e-9);
  if (last - first > 10000) return [];
  for (let i = first; i <= last; i++) out.push(i * step);
  return out;
}

// A tick value with as many decimals as its step needs, with a true minus.
export function formatTick(v: number, step: number): string {
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const s = Math.abs(v) < step * 1e-6 ? (0).toFixed(decimals) : v.toFixed(decimals);
  return s.replace("-", "−");
}
