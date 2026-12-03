// Hover and picking in the views (board R8 Hover and picking): what lies
// under the pointer, found among what the engine already sent (view.scene's
// label cells, view.field's node values, view.paths' records), with no
// request. The client only finds the nearest drawn thing; every label, unit
// and name in a readout is the engine's. A click asks the engine for the
// rest (view.probe, view.ion). Pure functions: no React, no GL.

import { channelOf } from "./build";
import type { FieldView, Nd, PathsData, Section2d } from "./sceneTypes";

// A record is under the pointer within this many CSS pixels.
export const PICK_PX = 6;

// A screen position in CSS px from the plot's top left.
export type Px = [number, number];

// Every record's position in one view (the channels view.paths names for
// it): [h, v] in a 2-D view, [x, y, z] in the 3-D view. Null when the run
// sends no channel for the view.
export function recordCoords(paths: PathsData, viewId: string, dims: 2 | 3): Float32Array | null {
  const a = paths.arrays;
  const axes = paths.views?.[viewId];
  if (a === null || axes === undefined) return null;
  const names = dims === 2 ? [axes["h"], axes["v"]] : [axes["x"], axes["y"], axes["z"]];
  const get = names.map((n) => (n === undefined ? null : channelOf(paths, n)));
  if (get.some((g) => g === null)) return null;
  const total = a.offsets.data[a.offsets.data.length - 1] ?? 0;
  const out = new Float32Array(total * dims);
  for (let i = 0; i < total; i++) for (let d = 0; d < dims; d++) out[i * dims + d] = get[d]!(i);
  return out;
}

// The record nearest the pointer within `maxPx`, among the paths `shown`
// admits, its screen position given by `toScreen`; null when none is.
export function nearestRecord(coords: Float32Array, dims: 2 | 3, toScreen: (p: number[]) => Px | null, at: Px, maxPx: number, offsets: Int32Array, shown: (path: number) => boolean): number | null {
  let best = -1;
  let bestD = maxPx * maxPx;
  const n = offsets.length - 1;
  const p = [0, 0, 0];
  for (let path = 0; path < n; path++) {
    if (!shown(path)) continue;
    for (let i = offsets[path]!; i < offsets[path + 1]!; i++) {
      for (let d = 0; d < dims; d++) p[d] = coords[i * dims + d]!;
      const s = toScreen(p);
      if (s === null) continue;
      const dx = s[0] - at[0];
      const dy = s[1] - at[1];
      const d2 = dx * dx + dy * dy;
      if (d2 <= bestD) {
        bestD = d2;
        best = i;
      }
    }
  }
  return best < 0 ? null : best;
}

// A uniform grid over the records' 2-D positions (the data coordinates of a
// 2-D view, or a 3-D view's screen positions at one camera), built once, so
// a pick visits only the records near the pointer instead of every record.
// Each cell lists its records in ascending order; `pathOf` names each
// record's path. Records with a non-finite position are left out: the scan
// can never pick them either.
export interface RecordGrid {
  x0: number;
  y0: number;
  cw: number;
  ch: number;
  nx: number;
  ny: number;
  start: Int32Array;
  items: Int32Array;
  pathOf: Int32Array;
}

// About this many records per cell on average.
const GRID_PER_CELL = 8;
// At most this many cells on an axis.
const GRID_MAX_SIDE = 4096;

// The grid over `xy` (interleaved, `stride` numbers per record, x and y
// first) for the paths `offsets` delimits.
export function recordGrid(xy: ArrayLike<number>, stride: number, offsets: Int32Array): RecordGrid {
  const n = offsets[offsets.length - 1] ?? 0;
  const pathOf = new Int32Array(n);
  for (let p = 0; p < offsets.length - 1; p++) pathOf.fill(p, offsets[p]!, offsets[p + 1]!);
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  let kept = 0;
  for (let i = 0; i < n; i++) {
    const x = xy[i * stride]!;
    const y = xy[i * stride + 1]!;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    kept++;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  if (kept === 0) return { x0: 0, y0: 0, cw: 1, ch: 1, nx: 1, ny: 1, start: new Int32Array(2), items: new Int32Array(0), pathOf };
  const w = x1 - x0;
  const h = y1 - y0;
  const cells = Math.max(1, kept / GRID_PER_CELL);
  // cells shaped to the points' extent; a flat extent takes one row or column
  const aspect = w > 0 && h > 0 ? w / h : 1;
  const nx = w > 0 ? Math.min(GRID_MAX_SIDE, Math.max(1, Math.round(h > 0 ? Math.sqrt(cells * aspect) : cells))) : 1;
  const ny = h > 0 ? Math.min(GRID_MAX_SIDE, Math.max(1, Math.round(cells / nx))) : 1;
  const g: RecordGrid = { x0, y0, cw: w > 0 ? w / nx : 1, ch: h > 0 ? h / ny : 1, nx, ny, start: new Int32Array(nx * ny + 1), items: new Int32Array(kept), pathOf };
  const cellOfRecord = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const x = xy[i * stride]!;
    const y = xy[i * stride + 1]!;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const c = gridRow(g, y) * nx + gridCol(g, x);
    cellOfRecord[i] = c;
    g.start[c + 1]!++;
  }
  for (let c = 0; c < nx * ny; c++) g.start[c + 1]! += g.start[c]!;
  const fill = g.start.slice(0, nx * ny);
  for (let i = 0; i < n; i++) {
    const c = cellOfRecord[i]!;
    if (c >= 0) g.items[fill[c]!++] = i;
  }
  return g;
}

// A position's column and row, clamped to the grid (monotone in the
// position, so every record inside a box lies in the box's cells).
function gridCol(g: RecordGrid, x: number): number {
  return Math.min(g.nx - 1, Math.max(0, Math.floor((x - g.x0) / g.cw)));
}
function gridRow(g: RecordGrid, y: number): number {
  return Math.min(g.ny - 1, Math.max(0, Math.floor((y - g.y0) / g.ch)));
}

// The record nearest the pointer within `maxPx` among the grid's records
// inside the box [x0, x1] x [y0, y1] (in the grid's coordinates; the box
// must hold every record that can lie within `maxPx`), its screen position
// given by `screenOf`: the same record nearestRecord finds, ties going to
// the later record as there.
export function nearestInGrid(g: RecordGrid, box: readonly [number, number, number, number], screenOf: (record: number) => Px | null, at: Px, maxPx: number, shown: (path: number) => boolean): number | null {
  const [bx0, bx1, by0, by1] = box;
  if (!(bx0 <= bx1 && by0 <= by1) || g.items.length === 0) return null;
  const c0 = gridCol(g, bx0);
  const c1 = gridCol(g, bx1);
  const r0 = gridRow(g, by0);
  const r1 = gridRow(g, by1);
  let best = -1;
  let bestD = maxPx * maxPx;
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      const cell = r * g.nx + c;
      for (let k = g.start[cell]!; k < g.start[cell + 1]!; k++) {
        const i = g.items[k]!;
        if (!shown(g.pathOf[i]!)) continue;
        const s = screenOf(i);
        if (s === null) continue;
        const dx = s[0] - at[0];
        const dy = s[1] - at[1];
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD || (d2 === bestD && i > best)) {
          bestD = d2;
          best = i;
        }
      }
    }
  }
  return best < 0 ? null : best;
}

// The box a pick within `maxPx` of a point searches in a view whose scales
// are `perX` and `perY` CSS px per unit: the radius in units, widened a
// little so rounding never leaves a record within `maxPx` outside it.
export function pickBox(x: number, y: number, maxPx: number, perX: number, perY: number): [number, number, number, number] {
  const rx = (maxPx / Math.abs(perX)) * 1.01 + 1e-9 * Math.abs(x);
  const ry = (maxPx / Math.abs(perY)) * 1.01 + 1e-9 * Math.abs(y);
  return [x - rx, x + rx, y - ry, y + ry];
}

// Every record's screen position at one 3-D camera (`project`), as the scan
// computes it; NaN where the projection gives none.
export function screenPositions(coords: Float32Array, project: (p: number[]) => Px | null): Float64Array {
  const n = coords.length / 3;
  const out = new Float64Array(n * 2);
  const p = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    p[0] = coords[3 * i]!;
    p[1] = coords[3 * i + 1]!;
    p[2] = coords[3 * i + 2]!;
    const s = project(p);
    out[2 * i] = s === null ? Number.NaN : s[0];
    out[2 * i + 1] = s === null ? Number.NaN : s[1];
  }
  return out;
}

// A 3-D tile's projection as last drawn: the camera's view-projection
// matrix (column-major, 16 numbers) and the plot's size in CSS px.
export interface Projection3d {
  m: readonly number[];
  w: number;
  h: number;
}

// The projection of a deck-frame point to CSS px from the plot's top left;
// null where it has none.
export function projectorOf(p: Projection3d): (q: number[]) => Px | null {
  const e = p.m;
  const { w, h } = p;
  return (q) => {
    const x = q[0]!;
    const y = q[1]!;
    const z = q[2]!;
    const cw = e[3]! * x + e[7]! * y + e[11]! * z + e[15]!;
    if (cw === 0) return null;
    const cx = (e[0]! * x + e[4]! * y + e[8]! * z + e[12]!) / cw;
    const cy = (e[1]! * x + e[5]! * y + e[9]! * z + e[13]!) / cw;
    return [((cx + 1) / 2) * w, ((1 - cy) / 2) * h];
  };
}

// The 3-D view's pick index: the records' screen positions at one camera
// and the grid over them, kept until the records or the camera change.
export interface ScreenIndex {
  coords: Float32Array;
  key: string;
  screen: Float64Array;
  grid: RecordGrid;
}

// The index for these records at this projection: `prev` when it is
// theirs, else built (one projection per record, once per camera rest).
export function screenIndexOf(prev: ScreenIndex | null, coords: Float32Array, offsets: Int32Array, p: Projection3d): ScreenIndex {
  const key = `${p.m.join(",")}|${p.w}|${p.h}`;
  if (prev !== null && prev.coords === coords && prev.key === key) return prev;
  const screen = screenPositions(coords, projectorOf(p));
  return { coords, key, screen, grid: recordGrid(screen, 2, offsets) };
}

// The record the 3-D view picks within `maxPx` of the pointer, through its
// index: the record nearestRecord finds with the same projection.
export function nearestOnScreen(index: ScreenIndex, at: Px, maxPx: number, shown: (path: number) => boolean): number | null {
  const s = index.screen;
  return nearestInGrid(index.grid, pickBox(at[0], at[1], maxPx, 1, 1), (i) => [s[2 * i]!, s[2 * i + 1]!], at, maxPx, shown);
}

// When the hover readout is worked out: once a frame while the pointer
// moves over a still view, never while the camera moves (a pan, wheel,
// orbit or key step), and once the frame after the camera's last move,
// where the pointer then rests. `frame` and `cancel` are the browser's
// requestAnimationFrame and cancelAnimationFrame (a test passes its own).
export class HoverFrames {
  private at: Px | null = null;
  private moved = false;
  private pending: number | null = null;

  constructor(
    private readonly frame: (cb: () => void) => number,
    private readonly cancel: (id: number) => void,
    // works out and shows the readout at a point
    private readonly show: (at: Px) => void,
    // takes the readout away
    private readonly clear: () => void,
  ) {}

  // The pointer moved over the view (no button down).
  move(at: Px): void {
    this.at = at;
    this.schedule();
  }

  // The camera moved: the readout goes until the camera rests.
  cameraMoved(): void {
    this.clear();
    if (this.at === null) return;
    this.moved = true;
    this.schedule();
  }

  // The pointer left the view or pressed a button.
  leave(): void {
    this.at = null;
    this.clear();
  }

  dispose(): void {
    if (this.pending !== null) this.cancel(this.pending);
    this.pending = null;
  }

  private schedule(): void {
    if (this.pending !== null) return;
    this.pending = this.frame(() => this.tick());
  }

  private tick(): void {
    this.pending = null;
    if (this.moved) {
      this.moved = false;
      this.schedule();
      return;
    }
    if (this.at !== null) this.show(this.at);
  }
}

// The path a record belongs to (offsets: path p is records offsets[p] to
// offsets[p + 1]).
export function pathOfRecord(offsets: Int32Array, record: number): number {
  let lo = 0;
  let hi = offsets.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (offsets[mid]! <= record) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// The cell of an image (rows on the vertical axis) over an extent that a
// point falls in: [row, column], or null outside the extent.
export function cellOf(shape: number[], extent: readonly [number, number, number, number], h: number, v: number): [number, number] | null {
  const [nb, na] = shape as [number, number];
  const [h0, h1, v0, v1] = extent;
  if (!(h >= h0 && h <= h1 && v >= v0 && v <= v1) || na < 1 || nb < 1) return null;
  const col = Math.min(na - 1, Math.floor(((h - h0) / (h1 - h0)) * na));
  const row = Math.min(nb - 1, Math.floor(((v - v0) / (v1 - v0)) * nb));
  return [row, col];
}

// The center of a cell (the node it is drawn for), in mm.
export function cellCenter(shape: number[], extent: readonly [number, number, number, number], cell: [number, number]): [number, number] {
  const [nb, na] = shape as [number, number];
  const [h0, h1, v0, v1] = extent;
  return [h0 + ((cell[1] + 0.5) * (h1 - h0)) / na, v0 + ((cell[0] + 0.5) * (v1 - v0)) / nb];
}

function at(nd: Nd, cell: [number, number]): number {
  const na = nd.shape[1] ?? 1;
  return Number(nd.data[cell[0] * na + cell[1]]!);
}

// The electrode label of the cell under a point of a 2-D view drawn as
// cells (0: vacuum); null where the view is not cells or the point is
// outside it.
export function labelAt(section: Section2d | null, h: number, v: number): number | null {
  if (section === null || section.kind !== "cells" || section.labels === null) return null;
  const c = cellOf(section.labels.shape, section.extent, h, v);
  return c === null ? null : at(section.labels, c);
}

// Every electrode label whose triangles hold a point of a 2-D view drawn as
// a mesh (an r-z end-on view's rings, where the rings of several
// electrodes overlap at one radius), each once, in the order found; empty
// on other views and in the gaps.
export function labelsAtMesh(section: Section2d | null, h: number, v: number): number[] {
  if (section === null || section.kind !== "mesh" || section.positions === null || section.index === null || section.triLabel === null) return [];
  const p = section.positions.data;
  const idx = section.index.data;
  const tl = section.triLabel.data;
  const out: number[] = [];
  for (let t = 0; t < tl.length; t++) {
    const l = tl[t]!;
    if (l <= 0 || out.includes(l)) continue;
    const [a, b, c] = [idx[3 * t]!, idx[3 * t + 1]!, idx[3 * t + 2]!];
    const ax = p[2 * a]!, ay = p[2 * a + 1]!;
    const bx = p[2 * b]!, by = p[2 * b + 1]!;
    const cx = p[2 * c]!, cy = p[2 * c + 1]!;
    const d1 = (h - bx) * (ay - by) - (ax - bx) * (v - by);
    const d2 = (h - cx) * (by - cy) - (bx - cx) * (v - cy);
    const d3 = (h - ax) * (cy - ay) - (cx - ax) * (v - ay);
    const neg = d1 < 0 || d2 < 0 || d3 < 0;
    const pos = d1 > 0 || d2 > 0 || d3 > 0;
    if (!(neg && pos)) out.push(l);
  }
  return out;
}

// The field's value at the node whose cell holds the point (view.field's
// node values, exact at the node), with the node's position; null off the
// cells, on metal (NaN) or when the view draws no cells.
export function fieldNodeAt(view: FieldView | null, h: number, v: number): { value: number; h: number; v: number } | null {
  if (view === null || view.kind !== "cells" || view.values === null || view.extent === null) return null;
  const c = cellOf(view.values.shape, view.extent, h, v);
  if (c === null) return null;
  const value = at(view.values, c);
  if (!Number.isFinite(value)) return null;
  const [nh, nv] = cellCenter(view.values.shape, view.extent, c);
  return { value, h: nh, v: nv };
}

// A run with only one of its paths: what the picked path is drawn from
// (on top, heavier) and what Show only this ion draws.
export function onePath(paths: PathsData, path: number): PathsData | null {
  const a = paths.arrays;
  if (a === null) return null;
  const off = a.offsets.data;
  if (path < 0 || path >= off.length - 1) return null;
  const lo = off[path]!;
  const hi = off[path + 1]!;
  const w = a.positions.shape[1] ?? 3;
  const slice = (nd: Nd<Float32Array>, width: number): Nd<Float32Array> => ({ data: nd.data.subarray(lo * width, hi * width), shape: width === 1 ? [hi - lo] : [hi - lo, width] });
  const derived: Record<string, Nd<Float32Array>> = {};
  for (const [k, v] of Object.entries(a.derived)) derived[k] = slice(v, 1);
  return {
    ...paths,
    arrays: {
      positions: slice(a.positions, w),
      derived,
      offsets: { data: Int32Array.of(0, hi - lo), shape: [2] },
      series: { data: Int16Array.of(a.series.data[path]!), shape: [1] },
      fate: { data: Int16Array.of(a.fate.data[path]!), shape: [1] },
      values: a.values == null ? null : slice(a.values, 1),
      ion: a.ion == null ? null : { data: Int32Array.of(a.ion.data[path]!), shape: [1] },
      times: a.times == null ? null : slice(a.times, 1),
      stage: a.stage == null ? null : { data: a.stage.data.subarray(lo, hi), shape: [hi - lo] },
    },
  };
}

// The path drawing an ion number (view.paths `ion`), or null when the run
// as sent does not draw it.
export function pathOfIon(paths: PathsData | null, ion: number): number | null {
  const ions = paths?.arrays?.ion?.data;
  if (ions == null) return null;
  const i = ions.indexOf(ion);
  return i < 0 ? null : i;
}

// The ion after or before one, in the order the run sends its paths
// ([ and ] step through them); wraps at the ends.
export function stepIon(paths: PathsData | null, ion: number, dir: -1 | 1): number | null {
  const ions = paths?.arrays?.ion?.data;
  if (ions == null || ions.length === 0) return null;
  const i = ions.indexOf(ion);
  const next = i < 0 ? 0 : (i + dir + ions.length) % ions.length;
  return ions[next] ?? null;
}

// The nodes along a cut axis: the position `steps` nodes from `from`
// (snapped to the nearest node first), clamped to the first and last node,
// as the engine numbers them; null when the cut does not say.
export function snapCut(cut: { first_mm?: number; step_mm?: number; n_nodes?: number }, mm: number): { node: number; at: number } | null {
  const { first_mm: first, step_mm: step, n_nodes: n } = cut;
  if (first === undefined || step === undefined || n === undefined || !(step > 0)) return null;
  const node = Math.min(n - 1, Math.max(0, Math.round((mm - first) / step)));
  return { node, at: first + node * step };
}
