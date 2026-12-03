// The views' drawable layers, built from the engine's arrays as plain typed
// arrays: no Three.js and no GL context here, so every rule of what is drawn
// where can be checked without a browser. The renderer (gl.ts) only uploads
// these. The client adds no geometry: cells are drawn at the engine's cell
// edges, edges and triangles are the engine's, positions are used in place
// where their layout already fits.

import type { Mode } from "../theme/palettes";
import { GLOW, LINE, SELECTED_OUTLINE_SCALE, pick, rgbOf, type OutlineStyle, type ViewPalette } from "./palette";
import type { AssemblyStage, BoundMark, CutFrame, Mesh3d, MeshPart, Nd, Outline3d, PathsData, Runs, SeamMark, Section2d, Station3d, StationMark, ViewInfo } from "./sceneTypes";

export type Rgb = [number, number, number];

// The label image as a texture of cells: one texel per cell, row 0 the
// lowest row of the vertical axis, drawn nearest-neighbor over the extent
// so each cell's edges are the engine's cell edges.
export interface CellsLayer {
  type: "cells";
  image: Uint8Array;
  width: number;
  height: number;
  extent: [number, number, number, number];
  // Drawn translucent at this opacity (the field layer); absent: opaque.
  opacity?: number;
}

// Triangles colored per vertex (an r-z end-on view's field rings).
export interface ColorMeshLayer {
  type: "colormesh";
  positions: Float32Array;
  index: Uint32Array;
  colors: Float32Array;
  opacity: number;
}

export interface MeshLayer {
  type: "mesh";
  positions: Float32Array;
  index: Uint32Array;
  color: Rgb;
  // Lit (the 3-D surface) or flat (a 2-D fill).
  lit: boolean;
  // Drawn translucent at this opacity (the metal see-through); absent: opaque.
  opacity?: number;
  // The engine's 4 x 4 matrix (row-major) that places the positions in the
  // view's frame (a stage of the whole assembly); absent: drawn where they
  // are.
  matrix?: number[][];
}

// A dash pattern in CSS pixels: `on` drawn, `off` skipped, the pattern
// moved back by `offset` (how the colors of an alternating outline take
// turns). Distances run along the layer's segments in order, so a closed
// run's dashes run on around it.
export interface Dash {
  on: number;
  off: number;
  offset: number;
}

export interface LineLayer {
  type: "lines";
  // Segment pairs: x0 y0 z0 x1 y1 z1 per segment.
  positions: Float32Array;
  // One color per segment end, 0..1.
  colors: Float32Array;
  width: number;
  dash: Dash | null;
  // Drawn translucent at this opacity; absent: opaque.
  opacity?: number;
  // As MeshLayer's: the engine's matrix that places the segments.
  matrix?: number[][];
}

// Bounds are dashed in this pattern (CSS px).
export const BOUND_DASH: Dash = { on: 6, off: 4, offset: 0 };

export interface PathsLayer {
  type: "paths";
  positions: Float32Array;
  // Vertex index pairs, one per drawn step.
  index: Uint32Array;
  colors: Float32Array;
  opacity: number;
  // The line width in CSS px (the Paths menu's width, default the line
  // token path_width); absent: 1 px.
  width?: number;
  // How many paths the layer draws (each with at least one step); absent
  // on a layer that does not count them.
  count?: number;
}

export interface PointsLayer {
  type: "points";
  positions: Float32Array;
  colors: Float32Array;
  shape: "dot" | "cross";
  opacity: number;
  // The mark's size in CSS pixels; absent: the renderer's end-mark size.
  size?: number;
}

export type Layer = CellsLayer | ColorMeshLayer | MeshLayer | LineLayer | PathsLayer | PointsLayer;
export type Layers = Record<string, Layer | null>;

// A text label the overlay writes beside a mark, at a point in mm. Where
// two labels would touch one is left out; a station's is kept first.
export interface MarkLabel {
  text: string;
  h: number;
  v: number;
  color: string | null;
  station?: boolean;
}

// An electrode's fill color by its label (the Colors choice's, as the
// palette resolves it), or one color for every electrode.
export type FillOf = (label: number) => string | null;

function fillFnOf(metal: string | null | FillOf): FillOf {
  return typeof metal === "function" ? metal : () => metal;
}

// Electrode cells as a texture: each electrode's cells in its fill color
// (one color for every electrode, or each its own); a label with no color
// is left clear.
export function cellsLayer(section: Section2d, metal: string | null | FillOf): CellsLayer | null {
  const labels = section.labels;
  if (labels === null || labels.shape.length !== 2) return null;
  const fillOf = fillFnOf(metal);
  const byLabel = new Map<number, number[] | null>();
  const fillAt = (label: number) => {
    if (!byLabel.has(label)) byLabel.set(label, rgbOf(fillOf(label))?.map((c) => Math.round(c * 255)) ?? null);
    return byLabel.get(label) ?? null;
  };
  const [nb, na] = labels.shape as [number, number];
  const image = new Uint8Array(na * nb * 4);
  const src = labels.data;
  let any = false;
  for (let i = 0; i < src.length; i++) {
    if (src[i] === 0) continue;
    const fill = fillAt(src[i]!);
    if (fill === null) continue;
    const o = i * 4;
    image[o] = fill[0] ?? 0;
    image[o + 1] = fill[1] ?? 0;
    image[o + 2] = fill[2] ?? 0;
    image[o + 3] = 255;
    any = true;
  }
  return any ? { type: "cells", image, width: na, height: nb, extent: section.extent } : null;
}

// Positions (V, 2) lifted to z = 0, or (V, 3) as they are.
function lifted(p: Nd<Float32Array>): Float32Array {
  if ((p.shape[1] ?? 2) === 3) return p.data;
  const n = p.data.length / 2;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[3 * i] = p.data[2 * i]!;
    out[3 * i + 1] = p.data[2 * i + 1]!;
  }
  return out;
}

// A 2-D triangle fill (an r-z deck's end-on rings, a view's declared
// shapes): the engine's triangles lifted to z = 0, each electrode's in its
// fill color (per vertex: no vertex is shared between electrodes); null when
// none has a color.
export function fillLayer2d(section: Section2d, metal: string | null | FillOf): ColorMeshLayer | null {
  if (section.positions === null || section.index === null) return null;
  const fillOf = fillFnOf(metal);
  const positions = lifted(section.positions);
  const idx = section.index.data;
  const tl = section.triLabel?.data ?? null;
  const colors = new Float32Array(positions.length);
  const keep: number[] = [];
  const byLabel = new Map<number, Rgb | null>();
  for (let t = 0; t < idx.length / 3; t++) {
    const label = tl === null ? 0 : tl[t]!;
    if (!byLabel.has(label)) byLabel.set(label, rgbOf(fillOf(label)));
    const rgb = byLabel.get(label) ?? null;
    if (rgb === null) continue;
    for (let k = 0; k < 3; k++) {
      const v = idx[3 * t + k]!;
      colors.set(rgb, 3 * v);
      keep.push(v);
    }
  }
  if (keep.length === 0) return null;
  return { type: "colormesh", positions, index: Uint32Array.from(keep), colors, opacity: 1 };
}

// The 3-D surface's triangles, each electrode's in its fill color: one lit
// layer per color (the engine's positions in place, the triangles of that
// color), keyed `${prefix}${k}`. A label with no color is left out.
export function meshFillLayers(part: MeshPart | null, fillOf: FillOf, opacity: number, prefix: string): Layers {
  const out: Layers = {};
  if (part === null || opacity <= 0) return out;
  const idx = part.index.data;
  const tl = part.triLabel.data;
  const byColor = new Map<string, number[]>();
  const colorOf = new Map<number, string | null>();
  for (let t = 0; t < tl.length; t++) {
    const label = tl[t]!;
    if (!colorOf.has(label)) colorOf.set(label, fillOf(label));
    const c = colorOf.get(label) ?? null;
    if (c === null || rgbOf(c) === null) continue;
    const list = byColor.get(c) ?? [];
    list.push(idx[3 * t]!, idx[3 * t + 1]!, idx[3 * t + 2]!);
    byColor.set(c, list);
  }
  let k = 0;
  for (const [c, list] of byColor) {
    out[`${prefix}${k++}`] = translucent({ type: "mesh", positions: part.positions.data, index: Uint32Array.from(list), color: rgbOf(c)!, lit: true }, opacity);
  }
  return out;
}

// A metal layer drawn at an opacity (the Metal menu's see-through, or its
// Lines for the edges); the layer as it is when opaque.
export function translucent<T extends CellsLayer | MeshLayer | ColorMeshLayer | LineLayer>(layer: T | null, opacity: number): T | null {
  return layer === null || opacity >= 1 ? layer : { ...layer, opacity };
}

// The electrodes' edge layers (outlineLayers' layers) at the Metal menu's
// Lines opacity, keyed as given.
export function edgesAt(layers: Readonly<Record<string, LineLayer>>, opacity: number): Record<string, LineLayer> {
  if (opacity >= 1) return { ...layers };
  return Object.fromEntries(Object.entries(layers).map(([k, l]) => [k, { ...l, opacity }]));
}

// A triangle part of the 3-D surface, in place.
export function meshLayer(part: MeshPart | null, color: string | null, lit: boolean): MeshLayer | null {
  const rgb = rgbOf(color);
  if (part === null || rgb === null) return null;
  return { type: "mesh", positions: part.positions.data, index: part.index.data, color: rgb, lit };
}

// The 3-D surface's feature edges ((E, 2, 3) segments) as runs of two
// points each: packaging only, so one builder draws both.
export function segmentRuns(edges: Nd<Float32Array>, edgeLabel: Nd<Int16Array>): Runs {
  const n = edgeLabel.data.length;
  const offsets = new Int32Array(n + 1);
  for (let i = 0; i <= n; i++) offsets[i] = 2 * i;
  return { points: { data: edges.data, shape: [2 * n, edges.shape[2] ?? 3] }, offsets: { data: offsets, shape: [n + 1] }, labels: edgeLabel };
}

// The segments of the runs `keep` admits, in run order, lifted to z = 0
// when the runs are 2-D.
function runSegments(runs: Runs, keep: (r: number) => boolean): Float32Array {
  const dims = runs.points.shape[1] ?? 2;
  const p = runs.points.data;
  const off = runs.offsets.data;
  const nRuns = runs.labels.data.length;
  let n = 0;
  for (let r = 0; r < nRuns; r++) if (keep(r)) n += Math.max(0, off[r + 1]! - off[r]! - 1);
  const out = new Float32Array(n * 6);
  let j = 0;
  for (let r = 0; r < nRuns; r++) {
    if (!keep(r)) continue;
    for (let i = off[r]!; i < off[r + 1]! - 1; i++) {
      for (let end = 0; end < 2; end++) {
        const src = (i + end) * dims;
        const dst = j * 6 + end * 3;
        out[dst] = p[src]!;
        out[dst + 1] = p[src + 1]!;
        out[dst + 2] = dims === 3 ? p[src + 2]! : 0;
      }
      j++;
    }
  }
  return out;
}

function solidColors(n: number, rgb: Rgb): Float32Array {
  const out = new Float32Array(n * 6);
  for (let i = 0; i < 2 * n; i++) out.set(rgb, 3 * i);
  return out;
}

const styleKey = (s: OutlineStyle) => `${s.colors.join(",")}|${s.dash?.join(",") ?? ""}`;

// Every electrode's outline drawn as the drive dimension says, one line
// layer per look: one color with its slot's dash (or solid), or, for an
// electrode in k groups, k layers over the same runs, each color drawn
// `split` px in turn (dash split, gap (k - 1) x split, moved by its turn).
// The selected electrode's outline is drawn again, solid and heavier, in
// its first color. A run whose electrode has no style is left out.
export function outlineLayers(
  runs: Runs,
  styleOf: (label: number) => OutlineStyle | null,
  split: number,
  selected: number | null,
  width: number = LINE.electrode_outline_width,
): { layers: Record<string, LineLayer>; selected: LineLayer | null } {
  const labels = runs.labels.data;
  const byKey = new Map<string, { style: OutlineStyle; runs: number[] }>();
  for (let r = 0; r < labels.length; r++) {
    const s = styleOf(labels[r]!);
    if (s === null || s.colors.length === 0) continue;
    const key = styleKey(s);
    const entry = byKey.get(key) ?? { style: s, runs: [] };
    entry.runs.push(r);
    byKey.set(key, entry);
  }
  const layers: Record<string, LineLayer> = {};
  let n = 0;
  for (const { style, runs: mine } of byKey.values()) {
    const set = new Set(mine);
    const positions = runSegments(runs, (r) => set.has(r));
    const segs = positions.length / 6;
    if (segs === 0) continue;
    const k = style.colors.length;
    style.colors.forEach((c, j) => {
      const rgb = rgbOf(c);
      if (rgb === null) return;
      const dash: Dash | null =
        k > 1 ? { on: split, off: split * (k - 1), offset: ((k - j) % k) * split } : style.dash !== null && style.dash.length >= 2 ? { on: style.dash[0]!, off: style.dash[1]!, offset: 0 } : null;
      layers[`outline:${n++}`] = { type: "lines", positions, colors: solidColors(segs, rgb), width, dash };
    });
  }
  let sel: LineLayer | null = null;
  if (selected !== null) {
    const rgb = rgbOf(styleOf(selected)?.colors[0] ?? null);
    const positions = runSegments(runs, (r) => labels[r] === selected);
    if (rgb !== null && positions.length > 0) sel = { type: "lines", positions, colors: solidColors(positions.length / 6, rgb), width: width * SELECTED_OUTLINE_SCALE, dash: null };
  }
  return { layers, selected: sel };
}

// The authored overlay (SCHEMATIC): every run in the engine's color, width
// and dash (CSS px).
export function authoredLayer(runs: Runs | undefined, color: string | null, width: number, dash: number[]): LineLayer | null {
  const rgb = rgbOf(color);
  if (runs === undefined || rgb === null) return null;
  const positions = runSegments(runs, () => true);
  if (positions.length === 0) return null;
  const d: Dash | null = dash.length >= 2 ? { on: dash[0]!, off: dash[1]!, offset: 0 } : null;
  return { type: "lines", positions, colors: solidColors(positions.length / 6, rgb), width, dash: d };
}

// Line segments ((E, 2, 2 or 3)) in one color, solid.
export function uniformLines(edges: Nd<Float32Array> | null, color: string | null, width: number): LineLayer | null {
  const rgb = rgbOf(color);
  if (edges === null || rgb === null) return null;
  const n = edges.shape[0] ?? 0;
  const runs = segmentRuns(edges, { data: new Int16Array(n).fill(1), shape: [n] });
  const positions = runSegments(runs, () => true);
  return positions.length === 0 ? null : { type: "lines", positions, colors: solidColors(positions.length / 6, rgb), width, dash: null };
}

interface Segment2 {
  a: [number, number];
  b: [number, number];
  color: string | null;
}

function linesOf(segs: Segment2[], width: number, dash: Dash | null): LineLayer | null {
  const kept = segs.filter((s) => rgbOf(s.color) !== null);
  if (kept.length === 0) return null;
  const positions = new Float32Array(kept.length * 6);
  const colors = new Float32Array(kept.length * 6);
  kept.forEach((s, i) => {
    positions.set([s.a[0], s.a[1], 0, s.b[0], s.b[1], 0], i * 6);
    const c = rgbOf(s.color)!;
    colors.set([...c, ...c], i * 6);
  });
  return { type: "lines", positions, colors, width, dash };
}

// Where a bound or a station on a deck axis falls in a 2-D view: a line
// across the view at its position when the axis is one of the view's, on
// the other axis over the station's window when it states one. A mark on
// the axis the view cuts through is not drawn there.
export function marksLayer2d(
  view: ViewInfo,
  marks: { bounds: BoundMark[]; stations: StationMark[] },
  palette: ViewPalette,
): { bounds: LineLayer | null; stations: LineLayer | null; labels: MarkLabel[] } {
  const ext = view.extent_mm;
  const h = view.h_axis;
  const v = view.v_axis;
  if (ext === null || ext.length < 4 || h === null || v === null) return { bounds: null, stations: null, labels: [] };
  const [h0, h1, v0, v1] = ext as [number, number, number, number];
  const place = (axis: string, at: number, window: number[] | undefined, color: string | null, text: string) => {
    if (axis === h.deck_axis) {
      const lo = window?.[0] ?? v0;
      const hi = window?.[1] ?? v1;
      return { seg: { a: [at, lo], b: [at, hi], color } as Segment2, label: { text, h: at, v: hi, color } };
    }
    if (axis === v.deck_axis) {
      const lo = window?.[0] ?? h0;
      const hi = window?.[1] ?? h1;
      return { seg: { a: [lo, at], b: [hi, at], color } as Segment2, label: { text, h: hi, v: at, color } };
    }
    return null;
  };
  const labels: MarkLabel[] = [];
  const boundSegs: Segment2[] = [];
  for (const b of marks.bounds) {
    const p = place(b.axis, b.at_mm, undefined, palette.killBound, b.label);
    if (p === null) continue;
    boundSegs.push(p.seg);
    labels.push(p.label);
  }
  const stationSegs: Segment2[] = [];
  for (const s of marks.stations) {
    const other = s.axis === h.deck_axis ? v.deck_axis : h.deck_axis;
    const p = place(s.axis, s.pos_mm, s.window[other], palette.station(s.kind), s.name);
    if (p === null) continue;
    stationSegs.push(p.seg);
    labels.push({ ...p.label, station: true });
  }
  return { bounds: linesOf(boundSegs, LINE.bound_width, BOUND_DASH), stations: linesOf(stationSegs, LINE.bound_width, null), labels };
}

// ---------------------------------------------------------------- assembly

// How one stage of the whole assembly is painted: each of its electrodes'
// fill and edge by its own label (the palette's, at the stage's place in
// the assembly's numbering), as a deck's electrodes are.
export interface StagePaint {
  fill: FillOf;
  outline: (label: number) => OutlineStyle | null;
}

// A stage's paint from the views' palette: its electrodes are numbered in
// the assembly from `offset` (the engine's label_offset), so its own label
// l is the palette's offset + l. With no offset (an engine without the
// whole assembly's Colors) every electrode takes the metal gray and
// `edge`.
export function stagePaintOf(palette: ViewPalette, offset: number | undefined, edge: OutlineStyle | null): StagePaint {
  if (offset === undefined) return { fill: () => palette.metal, outline: () => edge };
  return { fill: (l) => palette.fill(offset + l), outline: (l) => palette.outline(offset + l) };
}

// The whole assembly's metal (View › Show › Whole assembly): each stage's
// own section, as the engine placed it in the world, drawn as its own cells
// (As solved) or its declared fill (As designed, kind "mesh"), and its
// outlines (keyed by stage, nothing joined across stages) at the Lines
// opacity, each electrode in its stage's paint; the hovered stage's
// electrode heavier, opaque. A stage with no section drawn (null) is left
// out.
export function stageLayers(
  parts: readonly (Section2d | null)[],
  paint: (k: number) => StagePaint,
  metalOpacity: number,
  split: number,
  hovered: { part: number; label: number } | null,
  lineOpacity: number = 1,
): Layers {
  const out: Layers = {};
  parts.forEach((section, k) => {
    if (section === null) return;
    const p = paint(k);
    if (metalOpacity > 0) {
      if (section.kind === "cells") out[`stage${k}:cells`] = translucent(cellsLayer(section, p.fill), metalOpacity);
      else out[`stage${k}:fill`] = translucent(fillLayer2d(section, p.fill), metalOpacity);
    }
    const o = outlineLayers(section.runs, p.outline, split, hovered?.part === k ? hovered.label : null);
    for (const [key, layer] of Object.entries(edgesAt(o.layers, lineOpacity))) out[`stage${k}:${key}`] = layer;
    out[`stage${k}:hovered`] = o.selected;
  });
  return out;
}

// A staged assembly's seams in a 2-D view: a dashed line across the view
// at each seam's declared exit (world coordinates) where its axis is one of
// the view's, in the seam color, with its words near the bottom.
export function seamsLayer2d(view: ViewInfo, seams: readonly SeamMark[], color: string | null): { seams: LineLayer | null; labels: MarkLabel[] } {
  const ext = view.extent_mm;
  const h = view.h_axis;
  const v = view.v_axis;
  if (ext === null || ext.length < 4 || h === null || v === null) return { seams: null, labels: [] };
  const [h0, h1, v0, v1] = ext as [number, number, number, number];
  const segs: Segment2[] = [];
  const labels: MarkLabel[] = [];
  for (const s of seams) {
    if (s.axis === h.deck_axis) {
      segs.push({ a: [s.at_mm, v0], b: [s.at_mm, v1], color });
      labels.push({ text: s.text, h: s.at_mm, v: v0 + 0.12 * (v1 - v0), color });
    } else if (s.axis === v.deck_axis) {
      segs.push({ a: [h0, s.at_mm], b: [h1, s.at_mm], color });
      labels.push({ text: s.text, h: h1, v: s.at_mm, color });
    }
  }
  return { seams: linesOf(segs, LINE.bound_width, BOUND_DASH), labels };
}

// Each stage's words over its own span, at its top right: its label, its
// own stamp and its field state (the engine's text).
export function stageLabels(stages: readonly AssemblyStage[]): MarkLabel[] {
  return stages.filter((s) => s.extent_mm.length >= 4).map((s) => ({ text: s.text, h: s.extent_mm[1]!, v: s.extent_mm[3]!, color: null }));
}

// The whole assembly in its 3-D view (board R12_Whole_assembly, option B):
// each stage's own surface and cut faces, each electrode filled in its
// stage's paint, and its feature edges in its edge, every layer carrying
// the stage's matrix, so the renderer places the stage's own arrays as the
// engine says (nothing is moved or resampled here); the edges at the Lines
// opacity. A stage with no surface or no matrix is left out.
export function stageMeshLayers(
  meshes: readonly (Mesh3d | null)[],
  stages: readonly AssemblyStage[],
  paint: (k: number) => StagePaint,
  metalOpacity: number,
  split: number,
  lineOpacity: number = 1,
): Layers {
  const out: Layers = {};
  meshes.forEach((mesh, k) => {
    const matrix = stages[k]?.matrix;
    if (mesh === null || matrix === undefined) return;
    const p = paint(k);
    const placed = <T extends MeshLayer | LineLayer>(layer: T | null): T | null => (layer === null ? null : { ...layer, matrix });
    for (const [prefix, part] of [
      ["surface", mesh],
      ["caps", mesh.caps],
    ] as [string, MeshPart | null][]) {
      for (const [key, layer] of Object.entries(meshFillLayers(part, p.fill, metalOpacity, `stage${k}:${prefix}:`))) out[key] = placed(layer as MeshLayer | null);
    }
    const parts: [string, MeshPart | null][] = [
      ["outline", mesh],
      ["capoutline", mesh.caps],
    ];
    for (const [name, part] of parts) {
      if (part === null) continue;
      const o = outlineLayers(segmentRuns(part.edges, part.edgeLabel), p.outline, split, null);
      for (const [key, layer] of Object.entries(edgesAt(o.layers, lineOpacity))) out[`stage${k}:${name}:${key.split(":")[1] ?? key}`] = placed(layer);
    }
  });
  return out;
}

// Show's outline of the other drawing over the whole assembly's metal:
// each stage's solved (or preview) surface's edges, or its section's
// outline, dashed in the Design overlay's ink and dash (as a deck's
// "solved:over"), placed by the stage's matrix in 3-D.
export function stageOverLayers(meshes: readonly (Mesh3d | null)[] | null, parts: readonly (Section2d | null)[] | null, stages: readonly AssemblyStage[], color: string | null, width: number, dash: number[]): Layers {
  const out: Layers = {};
  (meshes ?? []).forEach((mesh, k) => {
    const matrix = stages[k]?.matrix;
    if (mesh === null || matrix === undefined) return;
    for (const [name, part] of [
      ["edges", mesh],
      ["capedges", mesh.caps],
    ] as [string, MeshPart | null][]) {
      if (part === null) continue;
      const l = authoredLayer(segmentRuns(part.edges, part.edgeLabel), color, width, dash);
      out[`stage${k}:over:${name}`] = l === null ? null : { ...l, matrix };
    }
  });
  (parts ?? []).forEach((section, k) => {
    if (section !== null) out[`stage${k}:over`] = authoredLayer(section.runs, color, width, dash);
  });
  return out;
}

// The whole assembly's seams (dashed, in the seam color) and stations (in
// their kind's color) in its 3-D view: each the closed world outline the
// engine sent. A seam with no outline is left out.
export function assemblyMarks3d(seams: readonly SeamMark[], stations: readonly Station3d[], palette: ViewPalette): { seams: LineLayer | null; stations: LineLayer | null } {
  const loops = (items: { outline: Outline3d; color: string | null }[], dash: Dash | null): LineLayer | null => {
    const kept = items.filter((x) => rgbOf(x.color) !== null && x.outline.length > 1);
    const n = kept.reduce((a, x) => a + x.outline.length, 0);
    if (n === 0) return null;
    const positions = new Float32Array(n * 6);
    const colors = new Float32Array(n * 6);
    let s = 0;
    for (const { outline, color } of kept) {
      const c = rgbOf(color)!;
      outline.forEach((p, i) => {
        const q = outline[(i + 1) % outline.length]!;
        positions.set([p[0]!, p[1]!, p[2]!, q[0]!, q[1]!, q[2]!], s * 6);
        colors.set([...c, ...c], s * 6);
        s++;
      });
    }
    return { type: "lines", positions, colors, width: LINE.bound_width, dash };
  };
  return {
    seams: loops(
      seams.flatMap((m) => (m.outline_mm == null ? [] : [{ outline: m.outline_mm, color: palette.seam }])),
      BOUND_DASH,
    ),
    stations: loops(
      stations.map((m) => ({ outline: m.outline_mm, color: palette.station(m.kind) })),
      null,
    ),
  };
}

export interface PathLayers {
  paths: PathsLayer | null;
  dots: PointsLayer | null;
  crosses: PointsLayer | null;
  // A dot at every record (the Markers and Both styles).
  markers?: PointsLayer | null;
  // Why the paths are not drawn in this view, when they are not.
  why: string | null;
}

// How the paths are drawn (the Paths menu): all of it by the client, with
// no request. A path colored by a recorded channel takes each record's
// color from its value (`vertexColor`, the engine's scale over its range),
// a record with no value the `missing` color.
export interface PathDraw {
  width: number;
  style: string;
  ends: boolean;
  endSize: number;
  vertexColor: ((v: number) => Rgb) | null;
  missing: Rgb | null;
}

// A marker's radius per px of line width, and the least radius (CSS px).
export const MARKER_RADIUS_PER_WIDTH = 0.9;
export const MARKER_MIN_RADIUS_PX = 1;

export function markerSizeOf(width: number): number {
  return 2 * Math.max(MARKER_MIN_RADIUS_PX, MARKER_RADIUS_PER_WIDTH * width);
}

// One recorded channel of every point: a position column, or a channel the
// engine derived (an r-z deck's r = sqrt(y^2 + z^2)).
export function channelOf(paths: PathsData, name: string): ((i: number) => number) | null {
  const a = paths.arrays;
  if (a === null) return null;
  const col = paths.channels?.[name];
  if (col !== undefined) {
    const p = a.positions.data;
    const w = a.positions.shape[1] ?? 3;
    return (i) => p[i * w + col]!;
  }
  const d = a.derived[name];
  return d === undefined ? null : (i) => d.data[i]!;
}

// A run's paths in one view, as the engine says that view draws them: on
// each screen axis the channel paths.views names (a 2-D view: h and v; the
// 3-D view: x, y and z), each path's points joined in record order and
// colored by its series (or, by a recorded channel, each record by its
// value), and its end marked as the engine's end_marks say for its fate (a
// dot or a cross, in the color of its last record). `draw` sets the width,
// the style (lines, markers or both) and the end marks.
export function pathLayers(paths: PathsData, viewId: string, dims: 2 | 3, mode: Mode, opacity: number, draw?: PathDraw): PathLayers {
  const none = (why: string): PathLayers => ({ paths: null, dots: null, crosses: null, why });
  const a = paths.arrays;
  if (a === null) return none(paths.reason ?? "the run is not drawable");
  const axes = paths.views?.[viewId];
  if (axes === undefined) return none(`view.paths names no channels for the view ${viewId}`);
  const names = dims === 2 ? [axes["h"], axes["v"]] : [axes["x"], axes["y"], axes["z"]];
  const get = names.map((n) => (n === undefined ? null : channelOf(paths, n)));
  if (get.some((g) => g === null)) return none(`view.paths sends no channel ${names.join(", ")} for the view ${viewId}`);
  const off = a.offsets.data;
  const n = off.length - 1;
  const total = off[n] ?? 0;
  const positions = new Float32Array(total * 3);
  for (let i = 0; i < total; i++) {
    positions[3 * i] = get[0]!(i);
    positions[3 * i + 1] = get[1]!(i);
    positions[3 * i + 2] = dims === 3 ? get[2]!(i) : 0;
  }
  const info = paths.series_info ?? [];
  const seriesRgb = info.map((s) => rgbOf(pick(s.color, mode)));
  if (paths.color_scale !== undefined && draw !== undefined && draw.vertexColor === null) return none(`no stops are stated for the ${paths.color_scale.kind} scale the paths' channel takes (view.scene path_scales)`);
  const values = draw?.vertexColor != null ? (a.values?.data ?? null) : null;
  if (draw?.vertexColor != null && (values === null || values.length !== total)) return none("view.paths sent no value for every record of the channel the paths are colored by");
  if (values !== null && draw?.missing == null && values.some((v) => !Number.isFinite(v))) return none("view.paths sent no color for the records with no value");
  const colors = new Float32Array(total * 3);
  let segs = 0;
  for (let p = 0; p < n; p++) segs += Math.max(0, off[p + 1]! - off[p]! - 1);
  const index = new Uint32Array(segs * 2);
  const ends: { at: number; shape: string }[] = [];
  const drawn: [number, number][] = [];
  let k = 0;
  let lined = 0;
  for (let p = 0; p < n; p++) {
    const rgb = values !== null ? null : (seriesRgb[a.series.data[p]!] ?? null);
    const lo = off[p]!;
    const hi = off[p + 1]!;
    if ((values === null && rgb === null) || hi <= lo) continue;
    for (let i = lo; i < hi; i++) colors.set(values !== null ? vertexRgb(values[i]!, draw!) : rgb!, 3 * i);
    for (let i = lo; i < hi - 1; i++) {
      index[k++] = i;
      index[k++] = i + 1;
    }
    if (hi - lo > 1) lined++;
    drawn.push([lo, hi]);
    ends.push({ at: hi - 1, shape: paths.end_marks?.[String(a.fate.data[p])] ?? "dot" });
  }
  const size = draw?.endSize;
  const marks = (shape: "dot" | "cross"): PointsLayer | null => {
    const mine = ends.filter((e) => e.shape === shape);
    if (mine.length === 0 || draw?.ends === false) return null;
    const pos = new Float32Array(mine.length * 3);
    const col = new Float32Array(mine.length * 3);
    mine.forEach((e, j) => {
      pos.set(positions.subarray(3 * e.at, 3 * e.at + 3), 3 * j);
      col.set(colors.subarray(3 * e.at, 3 * e.at + 3), 3 * j);
    });
    return { type: "points", positions: pos, colors: col, shape, opacity, ...(size !== undefined ? { size } : {}) };
  };
  const style = draw?.style ?? "lines";
  const lines = style !== "markers" && k > 0;
  return {
    paths: !lines ? null : { type: "paths", positions, index: k === index.length ? index : index.slice(0, k), colors, opacity, count: lined, ...(draw !== undefined ? { width: draw.width } : {}) },
    dots: marks("dot"),
    crosses: marks("cross"),
    markers: style === "lines" || draw === undefined ? null : recordMarkers(positions, colors, drawn, opacity, markerSizeOf(draw.width)),
    why: null,
  };
}

// Every view draws the run's and a flight's live paths as plain one-pixel
// lines, at rest as well as while it moves, unless the viewer asks for the
// Paths width when the view is still (Preferences › General; prefs.pathRuleOf).
// Even then a view drawing more than this many points (run and live paths
// together) keeps them plain: a still frame of wide paths costs one
// screen-space segment (6 triangles) per step drawn, and the 2-D views' casing
// as many again, so it grows with the points, not with the ions. The picked
// path keeps the Paths width. The default, adjustable in the same place: the
// one slow frame on record (a 750-ion run, its first draw) held the page
// 1084 ms for 21.2 M triangles, about 0.3 µs a wide segment; four views
// (three 2-D, cased, and the 3-D one) at 100,000 points each draw 700,000
// wide segments, about 220 ms, under the 250 ms the views call slow
// (motion.SLOW_FRAME_MS). One machine's measure: a browser confirms it.
export const WIDE_PATHS_POINTS = 100_000;

// How a view draws its paths at rest: wide (at the Paths width) when the
// viewer asks for it, up to `limit` points; plain otherwise.
export interface PathRule {
  wide: boolean;
  limit: number;
}

function pathCountOf(layer: Layer | null): number {
  return layer?.type === "paths" ? (layer.count ?? 0) : 0;
}

// The points a paths layer draws as lines: each lined path's steps and its
// first point.
function pathPointsOf(layer: Layer | null): number {
  return layer?.type === "paths" ? layer.index.length / 2 + (layer.count ?? 0) : 0;
}

// A paths layer drawn plain: no width, so the renderer draws one-pixel
// lines over its arrays and builds no wide copy.
function plainOf(layer: Layer | null): Layer | null {
  if (layer?.type !== "paths" || layer.width === undefined) return layer;
  const plain: PathsLayer = { ...layer };
  delete plain.width;
  return plain;
}

// A view's run and live paths layers as it draws them (every view, 2-D and
// 3-D), by the viewer's rule: both plain unless the rule asks for wide paths
// and the points drawn (run and live together) are at most its limit.
// `over`: wide paths were asked for and the points are over the limit (the
// view's note says so). `cased`: the points are at most the limit, so the
// run's paths may be cased at rest, wide or plain (a casing costs a wide
// segment per step, as wide paths do; board R20 Q3).
export interface PathsAsDrawn {
  run: Layer | null;
  live: Layer | null;
  count: number;
  points: number;
  plain: boolean;
  over: boolean;
  cased: boolean;
}

export function pathsAsDrawn(run: Layer | null, live: Layer | null, rule: PathRule): PathsAsDrawn {
  const count = pathCountOf(run) + pathCountOf(live);
  const points = pathPointsOf(run) + pathPointsOf(live);
  const cased = points <= rule.limit;
  const over = rule.wide && !cased;
  const plain = !rule.wide || over;
  return plain ? { run: plainOf(run), live: plainOf(live), count, points, plain, over, cased } : { run, live, count, points, plain, over, cased };
}

// A record's color by its value; a value that is not a number takes the
// missing color (pathLayers has checked the engine sent one).
function vertexRgb(v: number, draw: PathDraw): Rgb {
  return Number.isFinite(v) ? draw.vertexColor!(v) : draw.missing!;
}

// A dot at every record of the paths drawn, in its record's color.
function recordMarkers(positions: Float32Array, colors: Float32Array, drawn: [number, number][], opacity: number, size: number): PointsLayer | null {
  const n = drawn.reduce((s, [lo, hi]) => s + hi - lo, 0);
  if (n === 0) return null;
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);
  let j = 0;
  for (const [lo, hi] of drawn) {
    pos.set(positions.subarray(3 * lo, 3 * hi), 3 * j);
    col.set(colors.subarray(3 * lo, 3 * hi), 3 * j);
    j += hi - lo;
  }
  return { type: "points", positions: pos, colors: col, shape: "dot", opacity, size };
}

const AXES = ["x", "y", "z"] as const;

// A bound or station in the 3-D view: the outline of its plane across the
// view's extent (a station over its window).
export function marksLayer3d(
  extent: readonly number[] | null,
  marks: { bounds: BoundMark[]; stations: StationMark[] },
  palette: ViewPalette,
): { bounds: LineLayer | null; stations: LineLayer | null } {
  if (extent === null || extent.length < 6) return { bounds: null, stations: null };
  const span = (a: string): [number, number] => {
    const i = AXES.indexOf(a as (typeof AXES)[number]);
    return [extent[2 * i] ?? 0, extent[2 * i + 1] ?? 0];
  };
  const rect = (axis: string, at: number, window: Record<string, number[]>, color: string | null): number[][] | null => {
    const i = AXES.indexOf(axis as (typeof AXES)[number]);
    if (i < 0 || rgbOf(color) === null) return null;
    const [p, q] = AXES.filter((a) => a !== axis) as [string, string];
    const [p0, p1] = (window[p] ?? span(p)) as [number, number];
    const [q0, q1] = (window[q] ?? span(q)) as [number, number];
    const pt = (pv: number, qv: number) => {
      const o = [0, 0, 0];
      o[i] = at;
      o[AXES.indexOf(p as (typeof AXES)[number])] = pv;
      o[AXES.indexOf(q as (typeof AXES)[number])] = qv;
      return o;
    };
    const c = [pt(p0, q0), pt(p1, q0), pt(p1, q1), pt(p0, q1)];
    return [0, 1, 2, 3].flatMap((k) => [...c[k]!, ...c[(k + 1) % 4]!]).reduce<number[][]>((acc, x, n) => {
      if (n % 6 === 0) acc.push([]);
      acc[acc.length - 1]!.push(x);
      return acc;
    }, []);
  };
  const layer = (segs: { seg: number[]; color: string | null }[], dash: Dash | null): LineLayer | null => {
    if (segs.length === 0) return null;
    const positions = new Float32Array(segs.length * 6);
    const colors = new Float32Array(segs.length * 6);
    segs.forEach((s, n) => {
      positions.set(s.seg, n * 6);
      const c = rgbOf(s.color)!;
      colors.set([...c, ...c], n * 6);
    });
    return { type: "lines", positions, colors, width: LINE.bound_width, dash };
  };
  const b: { seg: number[]; color: string | null }[] = [];
  for (const m of marks.bounds) for (const seg of rect(m.axis, m.at_mm, {}, palette.killBound) ?? []) b.push({ seg, color: palette.killBound });
  const s: { seg: number[]; color: string | null }[] = [];
  for (const m of marks.stations) {
    const color = palette.station(m.kind);
    for (const seg of rect(m.axis, m.pos_mm, m.window, color) ?? []) s.push({ seg, color });
  }
  return { bounds: layer(b, BOUND_DASH), stations: layer(s, null) };
}

// ---------------------------------------------------------------- field

// A value's color on the engine's scale: its stops equally spaced from lo
// to hi, linear between them, a value beyond either end at the end color
// (the interpolation view.field states). Null when a stop is not a color.
export function scaleColorOf(stops: readonly string[], lo: number, hi: number): ((v: number) => Rgb) | null {
  const rgbs = stops.map(rgbOf);
  if (rgbs.length < 2 || rgbs.some((c) => c === null)) return null;
  const cs = rgbs as Rgb[];
  const span = hi - lo;
  return (v) => {
    const t = span > 0 ? Math.min(1, Math.max(0, (v - lo) / span)) : 0.5;
    const x = t * (cs.length - 1);
    const i = Math.min(cs.length - 2, Math.floor(x));
    const f = x - i;
    const a = cs[i]!;
    const b = cs[i + 1]!;
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}

// The field's cells as a texture: one texel per solved node, in its value's
// color, clear on metal (NaN); drawn nearest-neighbor over the engine's
// extent, so each node fills exactly its cell (nothing smoothed).
export function fieldCellsLayer(values: Nd<Float32Array>, extent: [number, number, number, number], color: (v: number) => Rgb, opacity: number): CellsLayer | null {
  if (values.shape.length !== 2) return null;
  const [nb, na] = values.shape as [number, number];
  const image = new Uint8Array(na * nb * 4);
  const src = values.data;
  for (let i = 0; i < src.length; i++) {
    const v = src[i]!;
    if (!Number.isFinite(v)) continue;
    const c = color(v);
    const o = i * 4;
    image[o] = Math.round(c[0] * 255);
    image[o + 1] = Math.round(c[1] * 255);
    image[o + 2] = Math.round(c[2] * 255);
    image[o + 3] = 255;
  }
  return { type: "cells", image, width: na, height: nb, extent, opacity };
}

// An r-z end-on view's field rings: the engine's triangles, each vertex in
// the color of the node its ring is.
export function fieldRingsLayer(positions: Nd<Float32Array>, index: Nd<Uint32Array>, vertexNode: Nd<Int16Array>, values: Nd<Float32Array>, color: (v: number) => Rgb, opacity: number): ColorMeshLayer | null {
  const p = positions.data;
  const n = p.length / 2;
  if (n === 0 || index.data.length === 0) return null;
  const pos = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    pos[3 * i] = p[2 * i]!;
    pos[3 * i + 1] = p[2 * i + 1]!;
    colors.set(color(values.data[vertexNode.data[i]!]!), 3 * i);
  }
  return { type: "colormesh", positions: pos, index: index.data, colors, opacity };
}

// Contour lines: the engine's segments ((S, 2, 2) in mm), each in the
// color its level takes (the scale's when drawn alone, one neutral ink over
// shading).
export function contourLayer(segments: Nd<Float32Array>, segmentLevel: Nd<Int16Array>, colorOfLevel: (level: number) => Rgb | null, width: number, opacity: number): LineLayer | null {
  const s = segments.data;
  const lv = segmentLevel.data;
  const n = lv.length;
  if (n === 0 || s.length < n * 4) return null;
  const positions = new Float32Array(n * 6);
  const colors = new Float32Array(n * 6);
  let k = 0;
  for (let i = 0; i < n; i++) {
    const c = colorOfLevel(lv[i]!);
    if (c === null) continue;
    positions.set([s[4 * i]!, s[4 * i + 1]!, 0, s[4 * i + 2]!, s[4 * i + 3]!, 0], k * 6);
    colors.set([...c, ...c], k * 6);
    k++;
  }
  if (k === 0) return null;
  return { type: "lines", positions: positions.slice(0, k * 6), colors: colors.slice(0, k * 6), width, dash: null, opacity };
}

// A casing under ion paths: the same steps, wider, in one ink.
export function casingLayer(paths: PathsLayer | null, color: string | null, width: number, opacity: number): LineLayer | null {
  const rgb = rgbOf(color);
  if (paths === null || rgb === null) return null;
  const idx = paths.index;
  const n = idx.length / 2;
  if (n === 0) return null;
  const positions = new Float32Array(n * 6);
  const p = paths.positions;
  for (let i = 0; i < n; i++) {
    const a = idx[2 * i]!;
    const b = idx[2 * i + 1]!;
    positions.set([p[3 * a]!, p[3 * a + 1]!, p[3 * a + 2]!, p[3 * b]!, p[3 * b + 1]!, p[3 * b + 2]!], i * 6);
  }
  return { type: "lines", positions, colors: solidColors(n, rgb), width, dash: null, opacity };
}

// The glow under ion paths (board R13 Q3; the theme's ui.glow): the same
// steps, wider (path_width_px), each in its own path's color, faint
// (path_alpha times the paths' opacity). Drawn only while the glow is (the
// caller asks glowDrawn); the paths over it keep their colors and width.
// None for paths drawn plain (no width: thin 3-D paths, a moving view).
export function pathGlowLayer(paths: Layer | null): LineLayer | null {
  if (paths === null || paths.type !== "paths" || paths.width === undefined) return null;
  const idx = paths.index;
  const n = idx.length / 2;
  if (n === 0) return null;
  const positions = new Float32Array(n * 6);
  const colors = new Float32Array(n * 6);
  const p = paths.positions;
  const c = paths.colors;
  for (let i = 0; i < n; i++) {
    const a = idx[2 * i]!;
    const b = idx[2 * i + 1]!;
    positions.set([p[3 * a]!, p[3 * a + 1]!, p[3 * a + 2]!, p[3 * b]!, p[3 * b + 1]!, p[3 * b + 2]!], i * 6);
    colors.set([c[3 * a]!, c[3 * a + 1]!, c[3 * a + 2]!, c[3 * b]!, c[3 * b + 1]!, c[3 * b + 2]!], i * 6);
  }
  return { type: "lines", positions, colors, width: GLOW.path_width_px, dash: null, opacity: GLOW.path_alpha * paths.opacity };
}

// A 2-D section's metal drawn filled at the Metal menu's opacity: its cells
// (a raster section) or its triangles (an r-z end-on view's rings, a view's
// declared shapes), each electrode in its fill color; neither at opacity 0
// (outline only).
export function metalFill2d(section: Section2d | null, metal: string | null | FillOf, opacity: number): { cells: CellsLayer | null; fill: ColorMeshLayer | null } {
  if (section === null || opacity <= 0) return { cells: null, fill: null };
  if (section.kind === "cells") return { cells: translucent(cellsLayer(section, metal), opacity), fill: null };
  return { cells: null, fill: translucent(fillLayer2d(section, metal), opacity) };
}

// The casing under a view's ion paths, in the theme's path_casing ink:
// drawn while anything filled lies behind the paths, the field's shading
// (2-D) or metal drawn solid or see-through (`metal`: the view's metal fill
// layers), so a path whose hue is near the metal's or the field's keeps an
// edge (board R20 Q3: every view, the 3-D one included). Every step is
// cased, not only those over metal: the paths are drawn projected, and one
// rule reads the same in every theme. None while nothing filled is drawn
// (no shading, metal as outline only).
export function pathCasing(paths: PathsLayer | null, color: string | null, under: { shaded: boolean; metal: readonly (Layer | null | undefined)[] }): LineLayer | null {
  if (!casingWanted(under)) return null;
  return casingLayer(paths, color, LINE.path_casing_width, LINE.path_casing_alpha);
}

// Whether anything filled lies behind a view's paths (pathCasing's rule).
export function casingWanted(under: { shaded: boolean; metal: readonly (Layer | null | undefined)[] }): boolean {
  return under.shaded || under.metal.some((l) => l !== null && l !== undefined);
}

// The cuts the sections show, as the 3-D view marks them: each closed
// outline the engine sends (deck frame), dashed.
export function framesLayer(frames: readonly CutFrame[], color: string | null, width: number, dash: Dash | null): LineLayer | null {
  const rgb = rgbOf(color);
  if (rgb === null || frames.length === 0) return null;
  const segs: number[] = [];
  for (const f of frames) {
    const p = f.points.data;
    const w = f.points.shape[1] ?? 3;
    const m = p.length / w;
    for (let i = 0; i < m - 1; i++) segs.push(p[i * w]!, p[i * w + 1]!, p[i * w + 2]!, p[(i + 1) * w]!, p[(i + 1) * w + 1]!, p[(i + 1) * w + 2]!);
  }
  if (segs.length === 0) return null;
  const positions = new Float32Array(segs);
  return { type: "lines", positions, colors: solidColors(positions.length / 6, rgb), width, dash };
}
