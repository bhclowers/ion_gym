// The hot-spot map as the Hotspots tab draws it: the engine's
// map block (analysis.hotspots map) read into typed arrays, and the layers,
// frames and hover words made from it. No GL here, so every rule of what is
// drawn where can be checked without a browser. Every word, unit and color
// is the engine's; the client formats numbers only.

import type { Mode } from "../theme/palettes";
import { fieldCellsLayer, scaleColorOf, type CellsLayer, type PathsLayer } from "./build";
import { rgbOf } from "./palette";
import type { Nd } from "./sceneTypes";
import { f32, f64, i32 } from "./wire";

export interface MapAxisWords {
  name: string;
  unit: string;
}

export interface HotspotMetal {
  // The View's id of the view the map lies on, and the radial choice to ask
  // view.scene with (null off r-z).
  view: string;
  radial: string | null;
  drawn: boolean;
  reason: string | null;
  text: string;
}

export interface HotspotMap {
  hEdges: Float64Array;
  vEdges: Float64Array;
  // every cell's maximum, v rows by h columns, row 0 the lowest; NaN where
  // no point was recorded
  values: Nd<Float32Array>;
  extent: [number, number, number, number];
  floor: number;
  hottest: number | null;
  nHot: number;
  hotExtent: [number, number, number, number] | null;
  // the frame the map opens on (the engine's)
  openFrame: [number, number, number, number];
  // why the map has no hot cell, in the engine's words; null when it has
  noHot: string | null;
  scale: { title: string; label: string; unit: string; stops: Partial<Record<Mode, string[]>> };
  legend: { title: string; floor: string; metal: Record<string, string>; paths: string };
  hover: { h: MapAxisWords; v: MapAxisWords; value: { label: string; unit: string }; cell: string; to: string; hot: string; under: string; empty: string };
  metal: HotspotMetal;
  paths: { points: Nd<Float32Array>; offsets: Nd<Int32Array>; note: string };
}

function obj(v: unknown, what: string): Record<string, unknown> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error(`analysis.hotspots map: ${what} is not an object`);
  return v as Record<string, unknown>;
}

function str(o: Record<string, unknown>, key: string, what: string): string {
  const v = o[key];
  if (typeof v !== "string") throw new Error(`analysis.hotspots map: ${what}.${key} is not text`);
  return v;
}

function box(v: unknown, what: string): [number, number, number, number] {
  if (!Array.isArray(v) || v.length !== 4 || !v.every((x) => typeof x === "number")) throw new Error(`analysis.hotspots map: ${what} is not four numbers`);
  return v as [number, number, number, number];
}

function words(v: unknown, what: string): MapAxisWords {
  const o = obj(v, what);
  return { name: str(o, "name", what), unit: str(o, "unit", what) };
}

// The map block of an analysis.hotspots result whose arrays are resolved
// (wire.resolveArrays); a block that is not the engine's map is refused by
// what is missing.
export function hotspotMapOf(result: Record<string, unknown>): HotspotMap {
  const m = obj(result["map"], "the result's map");
  const sc = obj(m["scale"], "scale");
  const lg = obj(m["legend"], "legend");
  const hv = obj(m["hover"], "hover");
  const mt = obj(m["metal"], "metal");
  const pa = obj(m["paths"], "paths");
  const stops = obj(sc["stops"], "scale.stops") as Partial<Record<Mode, string[]>>;
  const values = f32(m["values"], "map.values");
  const hEdges = f64(m["h_edges"], "map.h_edges").data;
  const vEdges = f64(m["v_edges"], "map.v_edges").data;
  if (values.shape.length !== 2 || values.shape[0] !== vEdges.length - 1 || values.shape[1] !== hEdges.length - 1) {
    throw new Error(`analysis.hotspots map: values are ${values.shape.join(" × ")}, not ${vEdges.length - 1} × ${hEdges.length - 1} (the edges' cells)`);
  }
  const value = obj(hv["value"], "hover.value");
  return {
    hEdges,
    vEdges,
    values,
    extent: box(m["extent"], "extent"),
    floor: Number(m["floor_ev"]),
    hottest: typeof m["hottest_ev"] === "number" ? m["hottest_ev"] : null,
    nHot: Number(m["n_hot"]),
    hotExtent: m["hot_extent"] == null ? null : box(m["hot_extent"], "hot_extent"),
    openFrame: box(m["open_frame"], "open_frame"),
    noHot: typeof m["no_hot"] === "string" ? m["no_hot"] : null,
    scale: { title: str(sc, "title", "scale"), label: str(sc, "label", "scale"), unit: str(sc, "unit", "scale"), stops },
    legend: { title: str(lg, "title", "legend"), floor: str(lg, "floor", "legend"), metal: obj(lg["metal"], "legend.metal") as Record<string, string>, paths: str(lg, "paths", "legend") },
    hover: {
      h: words(hv["h"], "hover.h"),
      v: words(hv["v"], "hover.v"),
      value: { label: str(value, "label", "hover.value"), unit: str(value, "unit", "hover.value") },
      cell: str(hv, "cell", "hover"),
      to: str(hv, "to", "hover"),
      hot: str(hv, "hot", "hover"),
      under: str(hv, "under", "hover"),
      empty: str(hv, "empty", "hover"),
    },
    metal: {
      view: str(mt, "view", "metal"),
      radial: typeof mt["radial"] === "string" ? mt["radial"] : null,
      drawn: mt["drawn"] === true,
      reason: typeof mt["reason"] === "string" ? mt["reason"] : null,
      text: str(mt, "text", "metal"),
    },
    paths: { points: f32(pa["points"], "map.paths.points"), offsets: i32(pa["offsets"], "map.paths.offsets"), note: str(pa, "note", "paths") },
  };
}

// The scale's stops in a theme mode (Electric Bugaloo takes the dark cut
// unless the engine sends its own).
export function stopsIn(map: HotspotMap, mode: Mode): string[] {
  return map.scale.stops[mode] ?? map.scale.stops.dark ?? [];
}

// The hot cells as one texture over the map's extent: a cell at or above
// the floor in its value's color on the scale (the floor to the hottest),
// every other cell clear (under the floor, or no recorded point); null when
// no cell is hot or a stop is not a color.
export function hotCellsLayer(map: HotspotMap, stops: readonly string[]): CellsLayer | null {
  if (map.nHot === 0 || map.hottest === null) return null;
  const color = scaleColorOf(stops, map.floor, map.hottest);
  if (color === null) return null;
  const src = map.values.data;
  const kept = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const v = src[i]!;
    kept[i] = v >= map.floor ? v : Number.NaN;
  }
  return fieldCellsLayer({ data: kept, shape: map.values.shape }, map.extent, color, 1);
}

// The mapped ions' paths on the plane in one ink (the text ink; the halo
// under them is build.casingLayer of these).
export function mapPathsLayer(map: HotspotMap, ink: string): PathsLayer | null {
  const rgb = rgbOf(ink);
  const p = map.paths.points.data;
  const off = map.paths.offsets.data;
  const n = p.length / 2;
  if (rgb === null || n === 0) return null;
  const positions = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    positions[3 * i] = p[2 * i]!;
    positions[3 * i + 1] = p[2 * i + 1]!;
    colors.set(rgb, 3 * i);
  }
  const index: number[] = [];
  let lined = 0;
  for (let k = 0; k + 1 < off.length; k++) {
    const lo = off[k]!;
    const hi = off[k + 1]!;
    if (hi - lo > 1) lined++;
    for (let i = lo; i < hi - 1; i++) index.push(i, i + 1);
  }
  if (index.length === 0) return null;
  return { type: "paths", positions, index: Uint32Array.from(index), colors, opacity: 1, count: lined };
}

// The frame the map opens on: the engine's (the hot cells' box padded by
// half its size on every side); null with no hot cell.
export function hotFrame(map: HotspotMap): [number, number, number, number] | null {
  return map.hotExtent === null ? null : map.openFrame;
}

// The cell under a point (mm): its column, row, value (NaN: no recorded
// point) and edges; null outside the map.
export interface MapCell {
  i: number;
  j: number;
  value: number;
  h: [number, number];
  v: [number, number];
}

function binOf(edges: Float64Array, x: number): number {
  const n = edges.length - 1;
  if (n < 1 || !(x >= edges[0]!) || !(x <= edges[n]!)) return -1;
  let lo = 0;
  let hi = n;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x >= edges[mid]!) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function cellAt(map: HotspotMap, h: number, v: number): MapCell | null {
  const i = binOf(map.hEdges, h);
  const j = binOf(map.vEdges, v);
  if (i < 0 || j < 0) return null;
  const nh = map.hEdges.length - 1;
  return { i, j, value: map.values.data[j * nh + i]!, h: [map.hEdges[i]!, map.hEdges[i + 1]!], v: [map.vEdges[j]!, map.vEdges[j + 1]!] };
}

// A number as the hover shows it, with a true minus.
function shown(v: number, precision: number): string {
  return String(Number(v.toPrecision(precision))).replace("-", "−");
}

// The hover readout of a cell, in the engine's words: its
// center, its maximum and whether it is hot, under the floor (not drawn) or
// holds no recorded point, and its edges.
export function hoverLines(map: HotspotMap, cell: MapCell, precision: number): string[] {
  const w = map.hover;
  const f = (x: number) => shown(x, precision);
  const hc = (cell.h[0] + cell.h[1]) / 2;
  const vc = (cell.v[0] + cell.v[1]) / 2;
  const state = !Number.isFinite(cell.value)
    ? w.empty
    : `${w.value.label} ${f(cell.value)} ${w.value.unit} · ${cell.value >= map.floor ? w.hot : w.under}`;
  return [
    `${w.h.name} ${f(hc)} ${w.h.unit} · ${w.v.name} ${f(vc)} ${w.v.unit}`,
    state,
    `${w.cell} ${w.h.name} ${f(cell.h[0])} ${w.to} ${f(cell.h[1])} ${w.h.unit}, ${w.v.name} ${f(cell.v[0])} ${w.to} ${f(cell.v[1])} ${w.v.unit}`,
  ];
}
