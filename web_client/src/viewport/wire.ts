// The view results off the wire. An array arrives in one of two forms
// (ion_gym.web.protocol): a JSON list when it is small, or a reference to a
// binary frame, fetched once and viewed in place. Both are read into typed
// arrays with their shape here; nothing is converted, only packaged. Triangle
// indices come as i4 and are viewed as Uint32 in place (they are never
// negative), so the renderer takes them as they are.

import { ArrayRef, ProtocolError, type DecodedArray, type TypedArray } from "../protocol/decode";
import type { Transport } from "../protocol/transport";
import type {
  CutFrame,
  DensityData,
  DensityView,
  EndOnHover,
  FeatureEdges,
  FieldData,
  FieldView,
  Mesh3d,
  MeshPart,
  Nd,
  ViewCut,
  PathArrays,
  PathsData,
  PathsMeta,
  SceneArrays,
  SceneData,
  SceneMeta,
  Section2d,
} from "./sceneTypes";

type Ctor<T> = { new (n: number): T; readonly name: string };

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

// A resolved frame: the typed array the frame holds, with its shape.
export class Resolved {
  constructor(
    readonly data: TypedArray,
    readonly shape: number[],
  ) {}
}

// Every array reference in a value, by id.
export function arrayRefsOf(v: unknown, out: Map<string, ArrayRef> = new Map()): Map<string, ArrayRef> {
  if (v instanceof ArrayRef) out.set(v.id, v);
  else if (Array.isArray(v)) v.forEach((x) => arrayRefsOf(x, out));
  else if (isObject(v)) Object.values(v).forEach((x) => arrayRefsOf(x, out));
  return out;
}

// The value with every array reference replaced by its fetched frame.
function substitute(v: unknown, frames: Map<string, DecodedArray>): unknown {
  if (v instanceof ArrayRef) {
    const f = frames.get(v.id);
    if (f === undefined) throw new ProtocolError(`array ${v.id} was referenced but not fetched`);
    return new Resolved(f.data, f.header.shape);
  }
  if (Array.isArray(v)) return v.map((x) => substitute(x, frames));
  if (isObject(v)) return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, substitute(x, frames)]));
  return v;
}

// Fetches every frame a result references (once per id) and checks each
// against its reference before it is used.
export async function resolveArrays(transport: Transport, value: unknown): Promise<unknown> {
  const refs = arrayRefsOf(value);
  const frames = new Map<string, DecodedArray>();
  await Promise.all(
    [...refs.values()].map(async (ref) => {
      const f = await transport.array(ref.id);
      if (f.header.dtype !== ref.dtype || f.header.shape.join(",") !== ref.shape.join(",")) {
        throw new ProtocolError(
          `array ${ref.id}: the frame is ${f.header.dtype} [${f.header.shape.join(", ")}], the result announced ${ref.dtype} [${ref.shape.join(", ")}]`,
        );
      }
      frames.set(ref.id, f);
    }),
  );
  return substitute(value, frames);
}

function shapeOfList(v: unknown[]): number[] {
  const shape = [v.length];
  let first: unknown = v[0];
  while (Array.isArray(first)) {
    shape.push(first.length);
    first = first[0];
  }
  return shape;
}

function flatten(v: unknown, out: number[], what: string): void {
  if (Array.isArray(v)) {
    for (const x of v) flatten(x, out, what);
    return;
  }
  if (typeof v !== "number") throw new ProtocolError(`${what}: an element is ${JSON.stringify(v)}, not a number`);
  out.push(v);
}

// One array field as the typed array the renderer takes. A frame already of
// that type is used in place; a JSON list is packed into a new one.
function ndAs<T extends TypedArray | Uint32Array>(v: unknown, ctor: Ctor<T>, what: string): Nd<T> {
  if (v instanceof Resolved) {
    if (v.data instanceof ctor) return { data: v.data as T, shape: v.shape };
    throw new ProtocolError(`${what}: a ${v.data.constructor.name} frame where ${ctor.name} is read`);
  }
  if (Array.isArray(v)) {
    const flat: number[] = [];
    flatten(v, flat, what);
    const shape = v.length === 0 ? [0] : shapeOfList(v);
    if (shape.reduce((a, b) => a * b, 1) !== flat.length) throw new ProtocolError(`${what}: a ragged list`);
    const data = new ctor(flat.length);
    (data as unknown as { set(a: ArrayLike<number>): void }).set(flat);
    return { data, shape };
  }
  throw new ProtocolError(`${what}: neither an array frame nor a list (${JSON.stringify(v)?.slice(0, 60)})`);
}

export function f32(v: unknown, what: string): Nd<Float32Array> {
  return ndAs(v, Float32Array, what);
}

export function f64(v: unknown, what: string): Nd<Float64Array> {
  return ndAs(v, Float64Array, what);
}

export function i16(v: unknown, what: string): Nd<Int16Array> {
  return ndAs(v, Int16Array, what);
}

export function i32(v: unknown, what: string): Nd<Int32Array> {
  return ndAs(v, Int32Array, what);
}

// A 1-D array of numbers in whichever form it came, of whatever typed dtype
// its frame holds (a table or a CSV reads the values, not the bytes).
export function numbers(v: unknown, what: string): ArrayLike<number> {
  if (v instanceof Resolved) {
    if (v.shape.length !== 1) throw new ProtocolError(`${what}: a frame of shape [${v.shape.join(", ")}] where a 1-D array is read`);
    // An i8 frame holds bigints; each is read as the number it is.
    return v.data instanceof BigInt64Array ? Array.from(v.data, Number) : v.data;
  }
  if (Array.isArray(v)) {
    if (!v.every((x) => typeof x === "number")) throw new ProtocolError(`${what}: a list holding something other than numbers`);
    return v as number[];
  }
  throw new ProtocolError(`${what}: neither an array frame nor a list (${JSON.stringify(v)?.slice(0, 60)})`);
}

// Whether a value is an array in either wire form (a resolved frame or a list).
export function isWireArray(v: unknown): boolean {
  return v instanceof Resolved || Array.isArray(v);
}

// Triangle indices: i4 on the wire, the same bytes viewed as Uint32.
export function indexU32(v: unknown, what: string): Nd<Uint32Array> {
  const n = i32(v, what);
  return { data: new Uint32Array(n.data.buffer, n.data.byteOffset, n.data.length), shape: n.shape };
}

function need(o: Record<string, unknown>, key: string, what: string): unknown {
  if (!(key in o)) throw new ProtocolError(`${what}: no "${key}" in the result`);
  return o[key];
}

function extentOf(v: unknown, what: string): [number, number, number, number] {
  if (!Array.isArray(v) || v.length !== 4 || !v.every((x) => typeof x === "number")) {
    throw new ProtocolError(`${what}: extent_mm is not four numbers`);
  }
  return [v[0], v[1], v[2], v[3]] as [number, number, number, number];
}

function sectionOf(o: unknown, what: string): Section2d {
  if (!isObject(o)) throw new ProtocolError(`${what} is not an object`);
  const kind = need(o, "kind", what);
  if (typeof kind !== "string") throw new ProtocolError(`${what}: kind is not text`);
  const cell = o["cell_mm"];
  const has = (k: string) => k in o && o[k] !== null;
  return {
    kind,
    extent: extentOf(need(o, "extent_mm", what), what),
    cell: Array.isArray(cell) && cell.length === 2 ? [cell[0] as number, cell[1] as number] : null,
    labels: has("labels") ? i16(o["labels"], `${what}.labels`) : null,
    positions: has("positions") ? f32(o["positions"], `${what}.positions`) : null,
    index: has("index") ? indexU32(o["index"], `${what}.index`) : null,
    triLabel: has("tri_label") ? i16(o["tri_label"], `${what}.tri_label`) : null,
    runs: {
      points: f32(need(o, "runs", what), `${what}.runs`),
      offsets: i32(need(o, "run_offsets", what), `${what}.run_offsets`),
      labels: i16(need(o, "run_label", what), `${what}.run_label`),
    },
    hover: isObject(o["hover"]) ? (o["hover"] as unknown as EndOnHover) : null,
  };
}

function meshPartOf(o: Record<string, unknown>, what: string): MeshPart {
  return {
    positions: f32(need(o, "positions", what), `${what}.positions`),
    index: indexU32(need(o, "index", what), `${what}.index`),
    triLabel: i16(need(o, "tri_label", what), `${what}.tri_label`),
    edges: f32(need(o, "edges", what), `${what}.edges`),
    edgeLabel: i16(need(o, "edge_label", what), `${what}.edge_label`),
  };
}

function mesh3dOf(o: unknown): Mesh3d | null {
  if (o === null || o === undefined) return null;
  if (!isObject(o)) throw new ProtocolError("view.scene mesh3d is not an object");
  const caps = o["caps"];
  return {
    ...meshPartOf(o, "mesh3d"),
    caps: isObject(caps) ? meshPartOf(caps, "mesh3d.caps") : null,
    stamp: typeof o["stamp"] === "string" ? o["stamp"] : "",
    note: typeof o["note"] === "string" ? o["note"] : "",
    featureEdges: isObject(o["feature_edges"]) ? (o["feature_edges"] as unknown as FeatureEdges) : null,
  };
}

const SCENE_KEYS = ["geometry_id", "arrays_omitted", "field_key", "views", "electrodes", "drives", "colors", "marks", "sections"];

const AUTHORED_ARRAYS = ["runs", "run_offsets", "run_label"];

// The authored overlay's views as the result sends them.
function authoredViewsOf(result: Record<string, unknown>): Record<string, Record<string, unknown>> {
  const a = need(result, "authored", "view.scene");
  if (!isObject(a) || !isObject(a["views"])) throw new ProtocolError("view.scene: authored has no views");
  return a["views"] as Record<string, Record<string, unknown>>;
}

// The arrays of a view's declared metal and of the declared 3-D bodies.
const DECLARED_ARRAYS = ["positions", "index", "tri_label", "runs", "run_offsets", "run_label", "ghost_runs", "ghost_run_offsets", "ghost_run_label"];
const MESH_ARRAYS = ["positions", "index", "tri_label", "edges", "edge_label", "caps", "feature_edges"];

function without(o: Record<string, unknown>, keys: readonly string[]): Record<string, unknown> {
  return Object.fromEntries(Object.entries(o).filter(([k]) => !keys.includes(k)));
}

// The declared metal's metadata: each view and the 3-D bodies without their
// arrays (absent from an engine without it).
function declaredMetaOf(d: unknown): Record<string, unknown> | undefined {
  if (!isObject(d)) return undefined;
  const views = isObject(d["views"]) ? Object.fromEntries(Object.entries(d["views"]).map(([id, v]) => [id, isObject(v) ? without(v, DECLARED_ARRAYS) : v])) : {};
  const mesh = isObject(d["mesh3d"]) ? without(d["mesh3d"], MESH_ARRAYS) : null;
  return { ...d, views, mesh3d: mesh };
}

// view.scene's metadata, checked for the fields the viewport reads; the
// authored overlay keeps each view's stamp, note and reason, not its runs.
export function sceneMetaOf(result: unknown): SceneMeta {
  if (!isObject(result)) throw new ProtocolError("view.scene returned no object");
  for (const k of SCENE_KEYS) need(result, k, "view.scene");
  if (!Array.isArray(result["views"])) throw new ProtocolError("view.scene: views is not a list");
  const { sections: _s, mesh3d: _m, stage_sections: _st, stage_meshes: _sm, stage_declared: _sd, stage_declared_sections: _sds, declared, ...meta } = result;
  const views = Object.fromEntries(
    Object.entries(authoredViewsOf(result)).map(([id, v]) => [id, Object.fromEntries(Object.entries(v).filter(([k]) => !AUTHORED_ARRAYS.includes(k)))]),
  );
  const dec = declaredMetaOf(declared);
  return { ...meta, ...(dec !== undefined ? { declared: dec } : {}), authored: { ...(result["authored"] as Record<string, unknown>), views } } as unknown as SceneMeta;
}

// The declared metal's arrays: each 2-D view's triangles and outlines (with
// its ghosts' outlines), and the 3-D bodies; views that have none left out.
function declaredArraysOf(d: unknown): { views: NonNullable<SceneArrays["declared"]>; mesh: Mesh3d | null } {
  const views: NonNullable<SceneArrays["declared"]> = {};
  if (!isObject(d)) return { views, mesh: null };
  if (isObject(d["views"])) {
    for (const [id, v] of Object.entries(d["views"])) {
      if (!isObject(v) || !("runs" in v)) continue;
      const what = `view.scene declared.${id}`;
      const ghosts =
        "ghost_runs" in v
          ? { points: f32(v["ghost_runs"], `${what}.ghost_runs`), offsets: i32(need(v, "ghost_run_offsets", what), `${what}.ghost_run_offsets`), labels: i16(need(v, "ghost_run_label", what), `${what}.ghost_run_label`) }
          : null;
      views[id] = { ...sectionOf(v, what), ghosts };
    }
  }
  const m = d["mesh3d"];
  return { views, mesh: isObject(m) && "positions" in m ? mesh3dOf(m) : null };
}

// The arrays of a view.scene result whose arrays were sent (frames already
// resolved): each 2-D view's section, the 3-D surface and each view's
// authored outlines.
export function sceneArraysOf(result: Record<string, unknown>): SceneArrays {
  const secs = result["sections"];
  if (!isObject(secs)) throw new ProtocolError("view.scene: sections is not an object");
  const sections: Record<string, Section2d> = {};
  for (const [id, s] of Object.entries(secs)) sections[id] = sectionOf(s, `view.scene sections.${id}`);
  const authored: SceneArrays["authored"] = {};
  for (const [id, v] of Object.entries(authoredViewsOf(result))) {
    if (!("runs" in v)) continue;
    const what = `view.scene authored.${id}`;
    authored[id] = { points: f32(v["runs"], `${what}.runs`), offsets: i32(need(v, "run_offsets", what), `${what}.run_offsets`), labels: i16(need(v, "run_label", what), `${what}.run_label`) };
  }
  const out: SceneArrays = { sections, mesh3d: mesh3dOf(result["mesh3d"]), authored };
  // The declared metal (Draw › As designed), when the engine sends it.
  if (result["declared"] !== undefined && result["declared"] !== null) {
    const dec = declaredArraysOf(result["declared"]);
    out.declared = dec.views;
    out.declaredMesh = dec.mesh;
  }
  // The whole assembly: each stage's placed section, per view.
  const staged = result["stage_sections"];
  if (staged !== undefined && staged !== null) {
    if (!isObject(staged)) throw new ProtocolError("view.scene: stage_sections is not an object");
    out.stageSections = {};
    for (const [id, list] of Object.entries(staged)) {
      if (!Array.isArray(list)) throw new ProtocolError(`view.scene: stage_sections.${id} is not a list`);
      out.stageSections[id] = list.map((s, k) => sectionOf(s, `view.scene stage_sections.${id}[${k}]`));
    }
  }
  // The whole assembly's 3-D view: each stage's own surface, in its deck
  // frame (its matrix, in assembly.stages, places it).
  const meshes = result["stage_meshes"];
  if (meshes !== undefined && meshes !== null) {
    if (!Array.isArray(meshes)) throw new ProtocolError("view.scene: stage_meshes is not a list");
    out.stageMeshes = meshes.map((m) => mesh3dOf(m));
  }
  // Under As designed: each stage's declared bodies, and its declared fill
  // per section (null: none for that stage).
  const dmeshes = result["stage_declared"];
  if (dmeshes !== undefined && dmeshes !== null) {
    if (!Array.isArray(dmeshes)) throw new ProtocolError("view.scene: stage_declared is not a list");
    out.stageDeclared = dmeshes.map((m) => (isObject(m) && "positions" in m ? mesh3dOf(m) : null));
  }
  const dsecs = result["stage_declared_sections"];
  if (dsecs !== undefined && dsecs !== null) {
    if (!isObject(dsecs)) throw new ProtocolError("view.scene: stage_declared_sections is not an object");
    out.stageDeclaredSections = {};
    for (const [id, list] of Object.entries(dsecs)) {
      if (!Array.isArray(list)) throw new ProtocolError(`view.scene: stage_declared_sections.${id} is not a list`);
      out.stageDeclaredSections[id] = list.map((s, k) => (isObject(s) && "runs" in s ? sectionOf(s, `view.scene stage_declared_sections.${id}[${k}]`) : null));
    }
  }
  return out;
}

// A metadata-only answer (have = geometry_id): every view the answer lists
// (sections, each stage's sections, and authored outlines without a reason)
// must be in the held arrays, or they are not the arrays of this answer.
export function heldCovers(result: Record<string, unknown>, held: SceneArrays): boolean {
  const secs = result["sections"];
  if (!isObject(secs)) return false;
  const authored = isObject(result["authored"]) && isObject(result["authored"]["views"]) ? (result["authored"]["views"] as Record<string, Record<string, unknown>>) : {};
  const staged = isObject(result["stage_sections"]) ? (result["stage_sections"] as Record<string, unknown[]>) : {};
  const meshes = Array.isArray(result["stage_meshes"]) ? result["stage_meshes"] : null;
  const dmeshes = Array.isArray(result["stage_declared"]) ? result["stage_declared"] : null;
  const dstaged = isObject(result["stage_declared_sections"]) ? (result["stage_declared_sections"] as Record<string, unknown[]>) : {};
  const dec = isObject(result["declared"]) && isObject(result["declared"]["views"]) ? (result["declared"]["views"] as Record<string, unknown>) : {};
  return (
    Object.keys(secs).every((id) => id in held.sections) &&
    Object.keys(dec).every((id) => held.declared !== undefined && id in held.declared) &&
    Object.entries(staged).every(([id, list]) => held.stageSections?.[id]?.length === list.length) &&
    Object.entries(dstaged).every(([id, list]) => held.stageDeclaredSections?.[id]?.length === list.length) &&
    (meshes === null || held.stageMeshes?.length === meshes.length) &&
    (dmeshes === null || held.stageDeclared?.length === dmeshes.length) &&
    Object.entries(authored).every(([id, v]) => "reason" in v || id in held.authored)
  );
}

export function sceneOf(meta: SceneMeta, arrays: SceneArrays): SceneData {
  return { ...meta, arrays };
}

function fieldViewOf(o: unknown, what: string): FieldView {
  if (!isObject(o)) throw new ProtocolError(`${what} is not an object`);
  const kind = need(o, "kind", what);
  if (kind !== "cells" && kind !== "rings" && kind !== "none") throw new ProtocolError(`${what}: kind ${JSON.stringify(kind)} is not cells, rings or none`);
  const has = (k: string) => k in o && o[k] !== null && o[k] !== undefined;
  const cut = isObject(o["cut"]) ? (o["cut"] as unknown as ViewCut) : null;
  if (kind === "none") {
    return { kind, reason: typeof o["reason"] === "string" ? o["reason"] : null, values: null, extent: null, positions: null, index: null, vertexNode: null, segments: null, segmentLevel: null, cut, note: null, metal: null };
  }
  return {
    kind,
    reason: null,
    values: f32(need(o, "values", what), `${what}.values`),
    extent: extentOf(need(o, "extent_mm", what), what),
    positions: has("positions") ? f32(o["positions"], `${what}.positions`) : null,
    index: has("index") ? indexU32(o["index"], `${what}.index`) : null,
    vertexNode: has("vertex_node") ? i16(o["vertex_node"], `${what}.vertex_node`) : null,
    segments: f32(need(o, "segments", what), `${what}.segments`),
    segmentLevel: i16(need(o, "segment_level", what), `${what}.segment_level`),
    cut,
    note: typeof o["note"] === "string" ? o["note"] : null,
    metal: has("metal") ? sectionOf(o["metal"], `${what}.metal`) : null,
  };
}

// view.field, frames resolved: each view's field, the 3-D view's cut
// frames, and the metadata as the engine sent it.
export function fieldOf(result: unknown): FieldData {
  if (!isObject(result)) throw new ProtocolError("view.field returned no object");
  for (const k of ["quantity", "drive", "scale", "legend", "views", "staleness", "zero"]) need(result, k, "view.field");
  const views = result["views"];
  if (!isObject(views)) throw new ProtocolError("view.field: views is not an object");
  const kind = isObject(result["scale"]) ? result["scale"]["kind"] : undefined;
  if (kind !== "magnitude" && kind !== "signed") throw new ProtocolError(`view.field: scale.kind ${JSON.stringify(kind)} is neither "magnitude" nor "signed"`);
  const frames = Array.isArray(result["cut_frames"]) ? result["cut_frames"] : [];
  const { views: _v, cut_frames: _f, units: _u, ...meta } = result;
  return {
    ...(meta as unknown as Omit<FieldData, "views" | "cutFrames">),
    views: Object.fromEntries(Object.entries(views).map(([id, v]) => [id, fieldViewOf(v, `view.field views.${id}`)])),
    cutFrames: frames.map((f, i) => {
      const o = f as Record<string, unknown>;
      return { ...(o as unknown as CutFrame), points: f32(need(o, "points", `view.field cut_frames[${i}]`), `view.field cut_frames[${i}].points`) };
    }),
  };
}

// view.paths: the metadata, and the arrays when the run is drawable.
export function pathsOf(result: unknown): PathsData {
  if (!isObject(result)) throw new ProtocolError("view.paths returned no object");
  for (const k of ["run", "drawable", "field_key"]) need(result, k, "view.paths");
  const { positions, derived, offsets, series, fate, values, ion, times, stage, mass: _mass, ...meta } = result;
  if (result["drawable"] !== true) return { ...(meta as unknown as PathsMeta), arrays: null };
  const der: Record<string, Nd<Float32Array>> = {};
  if (isObject(derived)) for (const [k, v] of Object.entries(derived)) der[k] = f32(v, `view.paths derived.${k}`);
  const arrays: PathArrays = {
    positions: f32(positions, "view.paths positions"),
    derived: der,
    offsets: i32(offsets, "view.paths offsets"),
    series: i16(series, "view.paths series"),
    fate: i16(fate, "view.paths fate"),
    values: values === undefined || values === null ? null : f32(values, "view.paths values"),
    ion: ion === undefined || ion === null ? null : i32(ion, "view.paths ion"),
    times: times === undefined || times === null ? null : f32(times, "view.paths times"),
    stage: stage === undefined || stage === null ? null : i16(stage, "view.paths stage"),
  };
  return { ...(meta as unknown as PathsMeta), arrays };
}

// view.density, frames resolved: each 2-D view's cells (their log10 level,
// NaN where empty) and range, the end of every ion as view.paths ends, and
// the metadata as the engine sent it.
export function densityOf(result: unknown): DensityData {
  if (!isObject(result)) throw new ProtocolError("view.density returned no object");
  for (const k of ["run", "drawable", "field_key"]) need(result, k, "view.density");
  const none = { views: {}, species: null, weight: null, scale: null, cell_note: "", status: "", ends: null };
  const meta = { run: result["run"] as string, field_key: result["field_key"] as string, drawable: result["drawable"] === true, reason: typeof result["reason"] === "string" ? result["reason"] : null };
  if (!meta.drawable) return { ...meta, ...none };
  const views = need(result, "views", "view.density");
  if (!isObject(views)) throw new ProtocolError("view.density: views is not an object");
  const out: Record<string, DensityView> = {};
  for (const [id, v] of Object.entries(views)) {
    const what = `view.density views.${id}`;
    if (!isObject(v)) throw new ProtocolError(`${what} is not an object`);
    out[id] = {
      level: f32(need(v, "level", what), `${what}.level`),
      extent: extentOf(need(v, "extent_mm", what), what),
      lo: typeof v["lo"] === "number" ? v["lo"] : null,
      hi: typeof v["hi"] === "number" ? v["hi"] : null,
      text: String(need(v, "text", what)),
      label: String(need(v, "label", what)),
      normalization: String(need(v, "normalization", what)),
    };
  }
  return {
    ...meta,
    views: out,
    species: need(result, "species", "view.density") as DensityData["species"],
    weight: need(result, "weight", "view.density") as DensityData["weight"],
    scale: need(result, "scale", "view.density") as DensityData["scale"],
    cell_note: String(need(result, "cell_note", "view.density")),
    status: String(need(result, "status", "view.density")),
    ends: pathsOf(need(result, "ends", "view.density")),
  };
}
