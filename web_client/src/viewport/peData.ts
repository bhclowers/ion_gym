// physics.pe_surface's result as the PE surface tab draws it: the node grid
// in the map's frame (the axial axis horizontal, as the engine names it),
// the scale's colors, and the drawing helpers of the map (the cells as an
// image at one pixel per node, the contour lines through the engine's
// levels, each electrode's outline along its cells). Every value, label,
// unit and color is the engine's; nothing is resampled or converted.

import { ProtocolError } from "../protocol/decode";
import type { ThemedColor } from "./sceneTypes";
import { f32, f64, i16, i32 } from "./wire";

export interface PeAxis {
  name: string;
  unit: string;
  axial: boolean;
}

export interface PeScale {
  name: string;
  quantity: string;
  unit: string;
  lo: number;
  hi: number;
  step: number | null;
  levels: number[];
  // [position 0..1, "#rrggbb"], from lo to hi.
  stops: [number, string][];
  scaleName: string;
}

export interface PePlateau {
  label: number;
  electrodes: string[];
  value_ev: number | null;
}

export interface PeDrape {
  drawn: boolean;
  reason: string | null;
  run: string | null;
  scope: string | null;
  scopeReason: string | null;
  slabMm: number | null;
  notes: string[];
  decimationNote: string | null;
  color: ThemedColor | null;
  // (a, b) per point, the heights of its nearest node, and where each
  // segment starts (offsets[k] to offsets[k + 1]).
  points: Float32Array | null;
  height: Float32Array | null;
  heightAsinh: Float32Array | null;
  offsets: number[];
  // Each segment's ion and fate code, and the engine's name of each fate;
  // the paths draped (a path may be several segments: a slab, or on r-z
  // a break where it goes round the axis), or null when the engine does
  // not say.
  ion: Int32Array | null;
  fate: Int16Array | null;
  fateNames: Record<string, string>;
  paths: number | null;
}

// The grid in the map's frame: h runs left to right, v bottom to top.
export interface PeGrid {
  nh: number;
  nv: number;
  h: number[];
  v: number[];
  hAxis: PeAxis;
  vAxis: PeAxis;
  pitch: number;
  // The node at (ih, iv) is index(ih, iv) of the engine's [na, nb] arrays.
  index(ih: number, iv: number): number;
  // Where a point given in the engine's (a, b) lies in (h, v).
  hv(a: number, b: number): [number, number];
  pe: Float32Array;
  peAsinh: Float32Array;
  labels: Int16Array;
  metal: Uint8Array;
  ring: Uint8Array;
}

export interface PeData {
  grid: PeGrid;
  scale: PeScale;
  electrodesTitle: string;
  plateaus: PePlateau[];
  heights: { linear: string; asinh: string };
  landscapeNote: string;
  stride: number;
  // The landscape's mesh as the engine spaces it (landscape.mesh: every
  // `every` solved nodes, its note naming the step in mm); null when the
  // result states none.
  mesh: { every: number; note: string } | null;
  drape: PeDrape | null;
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function need<T>(o: Record<string, unknown>, key: string, ok: (v: unknown) => v is T, what: string): T {
  const v = o[key];
  if (!ok(v)) throw new ProtocolError(`physics.pe_surface: ${what}${key} is missing or of the wrong type`);
  return v;
}

const isNum = (v: unknown): v is number => typeof v === "number";
const isStr = (v: unknown): v is string => typeof v === "string";
const isNumList = (v: unknown): v is number[] => Array.isArray(v) && v.every((x) => typeof x === "number");

function axisOf(v: unknown, what: string): PeAxis {
  if (!isObject(v)) throw new ProtocolError(`physics.pe_surface: axes.${what} is not an object`);
  return { name: need(v, "name", isStr, `axes.${what}.`), unit: need(v, "unit", isStr, `axes.${what}.`), axial: v["axial"] === true };
}

// A boolean mask: a JSON list of lists (small) or a frame of 0 and 1.
function maskOf(v: unknown, n: number, what: string): Uint8Array {
  const out = new Uint8Array(n);
  if (Array.isArray(v)) {
    const flat = v.flat(2) as unknown[];
    if (flat.length !== n) throw new ProtocolError(`physics.pe_surface: ${what} holds ${flat.length} values for ${n} nodes`);
    flat.forEach((x, i) => (out[i] = x === true || x === 1 ? 1 : 0));
    return out;
  }
  const typed = (v as { data?: unknown } | null)?.data;
  if (typed instanceof Uint8Array && typed.length === n) return Uint8Array.from(typed, (x) => (x !== 0 ? 1 : 0));
  throw new ProtocolError(`physics.pe_surface: ${what} is neither a list nor a frame of ${n} nodes`);
}

function stopsOf(scale: Record<string, unknown>): { stops: [number, string][]; name: string } {
  const colors = scale["colors"];
  if (!isObject(colors) || !Array.isArray(colors["stops"])) throw new ProtocolError("physics.pe_surface: scale.colors.stops is missing");
  const stops = (colors["stops"] as unknown[]).map((s) => {
    if (!Array.isArray(s) || typeof s[0] !== "number" || typeof s[1] !== "string") throw new ProtocolError("physics.pe_surface: a scale stop is not [position, color]");
    return [s[0], s[1]] as [number, string];
  });
  if (stops.length < 2) throw new ProtocolError("physics.pe_surface: the scale has fewer than two stops");
  return { stops, name: typeof colors["name"] === "string" ? colors["name"] : "" };
}

function drapeOf(v: unknown): PeDrape | null {
  if (!isObject(v)) return null;
  const drawn = v["drawn"] === true;
  const dec = v["decimation"];
  // Segment starts: a list when short, an i4 frame when long (protocol
  // ARRAY_MIN_BYTES); either is read, never dropped.
  const offsets = drawn ? Array.from(i32(v["offsets"], "drape.offsets").data) : [];
  const color = isObject(v["color"]) && isStr(v["color"]["light"]) && isStr(v["color"]["dark"]) ? (v["color"] as unknown as ThemedColor) : null;
  const names = v["fate_names"];
  const fateNames = isObject(names) ? Object.fromEntries(Object.entries(names).filter((e): e is [string, string] => isStr(e[1]))) : {};
  return {
    drawn,
    reason: isStr(v["reason"]) ? v["reason"] : null,
    run: isStr(v["run"]) ? v["run"] : null,
    scope: isStr(v["scope"]) ? v["scope"] : null,
    scopeReason: isStr(v["scope_reason"]) ? v["scope_reason"] : null,
    slabMm: isNum(v["slab_mm"]) ? v["slab_mm"] : null,
    notes: Array.isArray(v["notes"]) ? (v["notes"] as unknown[]).filter(isStr) : [],
    decimationNote: isObject(dec) && isStr(dec["note"]) ? dec["note"] : null,
    color,
    points: drawn ? f32(v["points"], "drape.points").data : null,
    height: drawn ? f32(v["height"], "drape.height").data : null,
    heightAsinh: drawn ? f32(v["height_asinh"], "drape.height_asinh").data : null,
    offsets,
    ion: drawn ? i32(v["ion"], "drape.ion").data : null,
    fate: drawn ? i16(v["fate"], "drape.fate").data : null,
    fateNames,
    paths: isNum(v["paths"]) ? v["paths"] : null,
  };
}

// The draped segment a point belongs to (offsets[k] <= point < offsets[k + 1]).
export function drapeSegmentOf(offsets: readonly number[], point: number): number {
  let lo = 0;
  let hi = offsets.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if ((offsets[mid] as number) <= point) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// The result, with its arrays resolved (wire.resolveArrays), as the tab
// draws it.
export function peDataOf(result: unknown): PeData {
  if (!isObject(result)) throw new ProtocolError("physics.pe_surface returned no object");
  const shape = need(result, "shape", isNumList, "");
  const [na, nb] = shape as [number, number];
  // The node coordinates: a list on a small grid, an f8 frame once an axis
  // holds 128 nodes or more (protocol ARRAY_MIN_BYTES); either is read.
  const a = Array.from(f64(result["a_mm"], "physics.pe_surface a_mm").data);
  const b = Array.from(f64(result["b_mm"], "physics.pe_surface b_mm").data);
  if (a.length !== na || b.length !== nb) throw new ProtocolError(`physics.pe_surface: a_mm and b_mm do not match the shape ${na} × ${nb}`);
  const axes = result["axes"];
  if (!isObject(axes)) throw new ProtocolError("physics.pe_surface: axes is missing");
  const axA = axisOf(axes["a"], "a");
  const axB = axisOf(axes["b"], "b");
  const hIsA = axes["horizontal"] !== "b";
  const n = na * nb;
  const pe = f32(result["pe"], "pe").data;
  const peAsinh = f32(result["pe_asinh"], "pe_asinh").data;
  const labels = i16(result["labels"], "labels").data;
  if (pe.length !== n || peAsinh.length !== n || labels.length !== n) throw new ProtocolError(`physics.pe_surface: an array does not hold the ${n} nodes of the shape`);
  const grid: PeGrid = {
    nh: hIsA ? na : nb,
    nv: hIsA ? nb : na,
    h: hIsA ? a : b,
    v: hIsA ? b : a,
    hAxis: hIsA ? axA : axB,
    vAxis: hIsA ? axB : axA,
    pitch: need(result, "pitch_mm", isNum, ""),
    index: hIsA ? (ih, iv) => ih * nb + iv : (ih, iv) => iv * nb + ih,
    hv: hIsA ? (pa, pb) => [pa, pb] : (pa, pb) => [pb, pa],
    pe,
    peAsinh,
    labels,
    metal: maskOf(result["metal"], n, "metal"),
    ring: maskOf(result["trust_ring"], n, "trust_ring"),
  };
  const sc = result["scale"];
  if (!isObject(sc)) throw new ProtocolError("physics.pe_surface: scale is missing");
  const { stops, name } = stopsOf(sc);
  const scale: PeScale = {
    name: need(sc, "name", isStr, "scale."),
    quantity: need(sc, "quantity", isStr, "scale."),
    unit: need(sc, "unit", isStr, "scale."),
    lo: need(sc, "lo", isNum, "scale."),
    hi: need(sc, "hi", isNum, "scale."),
    step: isNum(sc["step"]) ? sc["step"] : null,
    // A list or a frame alike; anything else is refused, never read as none.
    levels: Array.from(f64(sc["levels"], "physics.pe_surface scale.levels").data),
    stops,
    scaleName: name,
  };
  const el = isObject(result["electrodes"]) ? result["electrodes"] : {};
  const plateaus = Array.isArray(el["plateaus"])
    ? (el["plateaus"] as unknown[]).filter(isObject).map((p) => ({
        label: isNum(p["label"]) ? p["label"] : 0,
        electrodes: Array.isArray(p["electrodes"]) ? (p["electrodes"] as unknown[]).filter(isStr) : [],
        value_ev: isNum(p["value_ev"]) ? p["value_ev"] : null,
      }))
    : [];
  const land = isObject(result["landscape"]) ? result["landscape"] : {};
  const hs = isObject(land["heights"]) ? land["heights"] : {};
  const hl = (k: string) => (isObject(hs[k]) && isStr(hs[k]["label"]) ? hs[k]["label"] : k);
  const mesh = land["mesh"];
  return {
    grid,
    scale,
    electrodesTitle: isStr(el["title"]) ? el["title"] : "electrodes",
    plateaus,
    heights: { linear: hl("linear"), asinh: hl("asinh") },
    landscapeNote: isStr(land["note"]) ? land["note"] : "",
    stride: isNum(land["stride"]) && land["stride"] >= 1 ? Math.round(land["stride"]) : 1,
    mesh: isObject(mesh) && isNum(mesh["every"]) && mesh["every"] >= 1 && isStr(mesh["note"]) ? { every: Math.round(mesh["every"]), note: mesh["note"] } : null,
    drape: drapeOf(result["drape"]),
  };
}

// ------------------------------------------------------------------ colors

export function rgbOfHex(hex: string): [number, number, number] {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (m === null || m[1] === undefined) throw new ProtocolError(`physics.pe_surface: ${hex} is not a #rrggbb color`);
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// The scale's color at t in [0, 1], between the engine's neighboring stops.
export function colorAt(stops: [number, string][], t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  let k = 0;
  while (k < stops.length - 2 && (stops[k + 1] as [number, string])[0] < x) k++;
  const [p0, c0] = stops[k] as [number, string];
  const [p1, c1] = stops[k + 1] as [number, string];
  const f = p1 > p0 ? (x - p0) / (p1 - p0) : 0;
  const a = rgbOfHex(c0);
  const b = rgbOfHex(c1);
  return [0, 1, 2].map((i) => Math.round((a[i] as number) + ((b[i] as number) - (a[i] as number)) * f)) as [number, number, number];
}

export function scaleT(scale: PeScale, v: number): number {
  return scale.hi > scale.lo ? (v - scale.lo) / (scale.hi - scale.lo) : 0.5;
}

// What a node is: drawn vacuum, metal at its plateau (or a hole), or the
// trust ring (not drawn).
export type NodeKind = "vacuum" | "metal" | "trust_ring";

export function nodeKind(g: PeGrid, k: number): NodeKind {
  if (g.metal[k] === 1) return "metal";
  if (g.ring[k] === 1 || !Number.isFinite(g.pe[k] as number)) return "trust_ring";
  return "vacuum";
}

// ------------------------------------------------------------------ image

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (const x of bytes) c = (CRC_TABLE[(c ^ x) & 255] as number) ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function be32(out: number[], v: number): void {
  out.push((v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255);
}

function chunk(out: number[], type: string, data: Uint8Array): void {
  be32(out, data.length);
  const body = new Uint8Array(4 + data.length);
  for (let i = 0; i < 4; i++) body[i] = type.charCodeAt(i);
  body.set(data, 4);
  for (const x of body) out.push(x);
  be32(out, crc32(body));
}

// An RGBA image (rows top to bottom) as a PNG data URL, deflated with
// stored blocks: exact pixels, no canvas needed.
export function pngDataUrl(width: number, height: number, rgba: Uint8Array): string {
  const raw = new Uint8Array(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    raw[y * (1 + width * 4)] = 0;
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), y * (1 + width * 4) + 1);
  }
  const z: number[] = [0x78, 0x01];
  const BLOCK = 65535;
  for (let at = 0; at < raw.length || at === 0; at += BLOCK) {
    const len = Math.min(BLOCK, raw.length - at);
    const last = at + BLOCK >= raw.length ? 1 : 0;
    z.push(last, len & 255, (len >>> 8) & 255, ~len & 255, (~len >>> 8) & 255);
    for (let i = 0; i < len; i++) z.push(raw[at + i] as number);
    if (raw.length === 0) break;
  }
  let s1 = 1;
  let s2 = 0;
  for (const x of raw) {
    s1 = (s1 + x) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  be32(z, ((s2 << 16) | s1) >>> 0);
  const out: number[] = [137, 80, 78, 71, 13, 10, 26, 10];
  const ihdr: number[] = [];
  be32(ihdr, width);
  be32(ihdr, height);
  ihdr.push(8, 6, 0, 0, 0);
  chunk(out, "IHDR", Uint8Array.from(ihdr));
  chunk(out, "IDAT", Uint8Array.from(z));
  chunk(out, "IEND", new Uint8Array(0));
  let bin = "";
  for (const x of out) bin += String.fromCharCode(x);
  return `data:image/png;base64,${btoa(bin)}`;
}

// The map's cells: one pixel per node, top row the highest v; drawn vacuum
// and metal at a plateau in the scale's color, the trust ring and a hole
// clear (the plot's surface shows through).
export function cellImage(g: PeGrid, scale: PeScale): string {
  const rgba = new Uint8Array(g.nh * g.nv * 4);
  for (let iv = 0; iv < g.nv; iv++) {
    const row = g.nv - 1 - iv;
    for (let ih = 0; ih < g.nh; ih++) {
      const k = g.index(ih, iv);
      const v = g.pe[k] as number;
      if (nodeKind(g, k) === "trust_ring" || !Number.isFinite(v)) continue;
      const c = colorAt(scale.stops, scaleT(scale, v));
      rgba.set([c[0], c[1], c[2], 255], (row * g.nh + ih) * 4);
    }
  }
  return pngDataUrl(g.nh, g.nv, rgba);
}

// ------------------------------------------------------------------ lines

function allIndices(n: number): number[] {
  return Array.from({ length: n }, (_, i) => i);
}

// Marching squares on the node values over the squares of neighboring
// nodes in hs × vs (a square is contoured only when all four nodes are
// drawn vacuum): each crossing at [h, v], or [h, v, z] with the heights
// array read at the crossing as the value is (linearly along the edge).
function marchSquares(g: PeGrid, hs: readonly number[], vs: readonly number[], level: number, heights: Float32Array | null): number[] {
  const out: number[] = [];
  const val = (ih: number, iv: number): number => {
    const k = g.index(ih, iv);
    return nodeKind(g, k) === "vacuum" && (heights === null || Number.isFinite(heights[k] as number)) ? (g.pe[k] as number) : Number.NaN;
  };
  const per = heights === null ? 2 : 3;
  for (let a = 0; a + 1 < hs.length; a++) {
    for (let b = 0; b + 1 < vs.length; b++) {
      const corners: [number, number][] = [
        [hs[a] as number, vs[b] as number],
        [hs[a + 1] as number, vs[b] as number],
        [hs[a + 1] as number, vs[b + 1] as number],
        [hs[a] as number, vs[b + 1] as number],
      ];
      const vals = corners.map(([i, j]) => val(i, j));
      if (!vals.every(Number.isFinite)) continue;
      const pts: number[] = [];
      for (let e = 0; e < 4; e++) {
        const d0 = (vals[e] as number) - level;
        const d1 = (vals[(e + 1) % 4] as number) - level;
        if (d0 < 0 === d1 < 0) continue;
        const t = d0 / (d0 - d1);
        const [i0, j0] = corners[e] as [number, number];
        const [i1, j1] = corners[(e + 1) % 4] as [number, number];
        const h0 = g.h[i0] as number;
        const v0 = g.v[j0] as number;
        pts.push(h0 + t * ((g.h[i1] as number) - h0), v0 + t * ((g.v[j1] as number) - v0));
        if (heights !== null) {
          const z0 = heights[g.index(i0, j0)] as number;
          pts.push(z0 + t * ((heights[g.index(i1, j1)] as number) - z0));
        }
      }
      for (let q = 0; q + 2 * per - 1 < pts.length; q += 2 * per) for (let c = 0; c < 2 * per; c++) out.push(pts[q + c] as number);
    }
  }
  return out;
}

// Line segments [h0, v0, h1, v1] of one contour level through the drawn
// vacuum nodes (a square of four nodes is contoured only when all four
// are drawn vacuum), by marching squares on the node values.
export function contourSegments(g: PeGrid, level: number): number[] {
  return marchSquares(g, allIndices(g.nh), allIndices(g.nv), level, null);
}

// The nodes the landscape draws along an axis of n nodes: every stride-th
// node, and the last.
export function sampledIndices(n: number, stride: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n; i += stride) out.push(i);
  if (out[out.length - 1] !== n - 1) out.push(n - 1);
  return out;
}

// The engine's contour levels on the landscape's drawn nodes (hs × vs), as
// segments [h0, v0, z0, h1, v1, z1]: z is the heights array read at each
// crossing, so a line lies on the sheet in either height.
export function sheetContourSegments(g: PeGrid, hs: readonly number[], vs: readonly number[], heights: Float32Array, levels: readonly number[]): number[] {
  const out: number[] = [];
  for (const L of levels) for (const x of marchSquares(g, hs, vs, L, heights)) out.push(x);
  return out;
}

// The landscape's mesh (the engine's landscape.mesh): along each drawn row
// and column whose node is a multiple of `every`, and along the last, each
// piece between neighboring drawn nodes that both have a height, as
// [h0, v0, z0, h1, v1, z1].
export function meshSegments(g: PeGrid, hs: readonly number[], vs: readonly number[], heights: Float32Array, every: number): number[] {
  const out: number[] = [];
  const lined = (list: readonly number[]) => list.filter((i, k) => i % every === 0 || k === list.length - 1);
  const piece = (i0: number, j0: number, i1: number, j1: number) => {
    const z0 = heights[g.index(i0, j0)] as number;
    const z1 = heights[g.index(i1, j1)] as number;
    if (Number.isFinite(z0) && Number.isFinite(z1)) out.push(g.h[i0] as number, g.v[j0] as number, z0, g.h[i1] as number, g.v[j1] as number, z1);
  };
  for (const i of lined(hs)) for (let b = 0; b + 1 < vs.length; b++) piece(i, vs[b] as number, i, vs[b + 1] as number);
  for (const j of lined(vs)) for (let a = 0; a + 1 < hs.length; a++) piece(hs[a] as number, j, hs[a + 1] as number, j);
  return out;
}

// Each electrode label's cells as rectangles [h0, v0, h1, v1] (the node's
// cell, a pitch wide), and its outline as the cell edges it shares with
// anything else, by label.
export function metalCells(g: PeGrid): { cells: Map<number, number[]>; edges: Map<number, number[]> } {
  const cells = new Map<number, number[]>();
  const edges = new Map<number, number[]>();
  const half = g.pitch / 2;
  const labelAt = (ih: number, iv: number): number => {
    if (ih < 0 || iv < 0 || ih >= g.nh || iv >= g.nv) return -1;
    const k = g.index(ih, iv);
    return g.metal[k] === 1 ? (g.labels[k] as number) : -1;
  };
  for (let ih = 0; ih < g.nh; ih++) {
    for (let iv = 0; iv < g.nv; iv++) {
      const L = labelAt(ih, iv);
      if (L < 0) continue;
      const h = g.h[ih] as number;
      const v = g.v[iv] as number;
      const box = [h - half, v - half, h + half, v + half] as const;
      (cells.get(L) ?? cells.set(L, []).get(L)!).push(...box);
      const e = edges.get(L) ?? edges.set(L, []).get(L)!;
      if (labelAt(ih - 1, iv) !== L) e.push(box[0], box[1], box[0], box[3]);
      if (labelAt(ih + 1, iv) !== L) e.push(box[2], box[1], box[2], box[3]);
      if (labelAt(ih, iv - 1) !== L) e.push(box[0], box[1], box[2], box[1]);
      if (labelAt(ih, iv + 1) !== L) e.push(box[0], box[3], box[2], box[3]);
    }
  }
  return { cells, edges };
}
