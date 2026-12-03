// Hover, picking and the 3-D cut in the views (boards R8 Hover and picking,
// R8 Capped cuts): the readout beside the pointer, the Selection card
// docked at the right of the views, the Cut menu, and the layers the picked
// path and the cut plane are drawn with. What lies under the pointer is
// found among what the engine already sent; a click asks the engine
// (view.ion, view.probe). Every label, unit and name is the engine's.

import { useEffect, useMemo, useState } from "react";
import { formatNumber } from "../format";
import type { Envelope } from "../protocol/types";
import { withLabels } from "../state/commands";
import { useApp, useAppStore } from "../state/context";
import { AS_SOLVED } from "../state/pathLook";
import { cut3dOf } from "../state/pick";
import { withoutDefaults } from "../state/viewData";
import { casingLayer, outlineLayers, pathLayers, segmentRuns, type LineLayer, type Layers, type PathDraw } from "../viewport/build";
import { pick, rgbOf, type ViewPalette } from "../viewport/palette";
import {
  PICK_PX,
  fieldNodeAt,
  labelAt,
  labelsAtMesh,
  nearestInGrid,
  nearestOnScreen,
  nearestRecord,
  onePath,
  pathOfIon,
  pathOfRecord,
  pickBox,
  stepIon,
  type Px,
  type RecordGrid,
  type ScreenIndex,
} from "../viewport/pick";
import type { AssemblyStage, FieldData, Mesh3d, PathsData, SceneData, Section2d, ViewCut, ViewInfo } from "../viewport/sceneTypes";
import { stampWords } from "../viewport/status";
import { CutStepper } from "./FieldLayer";
import { ToolbarMenu } from "./ToolbarMenu";

// The picked path: drawn on top, opaque, this wide, over a casing this wide
// (board R8 Hover and picking); the others keep their opacity.
export const PICKED_PATH_PX = 2.5;
export const PICKED_CASING_PX = 5;
const PICKED_CASING_ALPHA = 0.85;
// A click is a press and release within this many CSS px.
export const CLICK_PX = 3;
// Shift with comma or period steps the cut this many nodes.
export const CUT_SHIFT_NODES = 5;
// An end-on hover names at most this many electrodes, then "and n more".
export const END_ON_NAMES = 8;

// What the readout says under the pointer, and where its marks go (CSS px
// from the plot's top left): a ring on a record, a square on a node.
export interface Hover {
  at: Px;
  lines: string[];
  ring: Px | null;
  node: Px | null;
  label: number | null;
  record: number | null;
  // The whole assembly: the stage (an index of its parts) whose metal is
  // under the pointer.
  part?: number;
}

// One stage of the whole assembly as the hover reads it: its placed
// section, and its label, stamp and electrodes in the engine's words.
export interface HoverPart {
  section: Section2d;
  stage: AssemblyStage;
}

function fmt(v: number, precision: number): string {
  return formatNumber(v, precision).replace("-", "−");
}

function pathLines(paths: PathsData, record: number, place: string, precision: number): string[] {
  const a = paths.arrays!;
  const p = pathOfRecord(a.offsets.data, record);
  const ion = a.ion?.data[p];
  const series = paths.color_by === "mass" ? paths.series_info?.[a.series.data[p]!]?.label : undefined;
  const t = a.times?.data[record];
  const tUnit = (paths as unknown as { units?: Record<string, string> }).units?.["times"] ?? "";
  const lo = a.offsets.data[p]!;
  const hi = a.offsets.data[p + 1]!;
  const fate = paths.fate_names?.[String(a.fate.data[p])] ?? `fate ${a.fate.data[p]}`;
  const thinned = paths.decimation !== undefined && Number(paths.decimation["path_stride"] ?? 1) > 1 ? ` · ${String(paths.decimation["path_rule"] ?? "")}` : "";
  // the whole assembly's paths: the stage the record lies in, by the
  // engine's label ("2 lens2")
  const k = a.stage?.data[record];
  const stage = k === undefined ? null : (paths.stages?.[k]?.label ?? `stage ${k + 1}`);
  return [
    `Ion ${ion ?? p}${series !== undefined ? ` · ${series}` : ""}`,
    `${t !== undefined ? `t ${fmt(t, precision)} ${tUnit} at ` : ""}${place}`,
    ...(stage !== null ? [`Stage: ${stage}`] : []),
    `Fate: ${fate}`,
    `record ${record - lo + 1} of ${hi - lo} sent${thinned}`,
  ];
}

// The readout in a 2-D view: the nearest drawn record within PICK_PX, else
// the metal (the electrode's drives as the engine words them), else the
// field's value at the nearest node (view.field, exact at the node), else
// the position alone.
export function hover2d(o: {
  view: ViewInfo;
  scene: SceneData;
  section: Section2d | null;
  field: FieldData | null;
  paths: PathsData | null;
  coords: Float32Array | null;
  shown: (path: number) => boolean;
  toScreen: (h: number, v: number) => Px;
  at: Px;
  h: number;
  v: number;
  precision: number;
  // The whole assembly: each stage's placed section (the metal is read
  // per stage, never across them).
  parts?: readonly HoverPart[];
  // The records' grid (recordGrid over `coords`) and the view's scales in
  // CSS px per mm: the pick visits only the records near the pointer.
  // Without them every record is visited; the record found is the same.
  grid?: { grid: RecordGrid; pxPerMm: readonly [number, number] } | null;
}): Hover {
  const hn = o.view.h_axis?.name ?? "h";
  const vn = o.view.v_axis?.name ?? "v";
  const unit = o.view.h_axis?.unit ?? "";
  const where = (h: number, v: number) => `${hn} ${fmt(h, o.precision)}, ${vn} ${fmt(v, o.precision)} ${unit}`;
  const off = o.paths?.arrays?.offsets.data;
  if (o.paths !== null && o.coords !== null && off !== undefined) {
    const c = o.coords;
    const g = o.grid ?? null;
    const rec =
      g === null
        ? nearestRecord(c, 2, (p) => o.toScreen(p[0]!, p[1]!), o.at, PICK_PX, off, o.shown)
        : nearestInGrid(g.grid, pickBox(o.h, o.v, PICK_PX, g.pxPerMm[0], g.pxPerMm[1]), (i) => o.toScreen(c[2 * i]!, c[2 * i + 1]!), o.at, PICK_PX, o.shown);
    if (rec !== null) {
      const ring = o.toScreen(c[2 * rec]!, c[2 * rec + 1]!);
      return { at: o.at, lines: pathLines(o.paths, rec, where(c[2 * rec]!, c[2 * rec + 1]!), o.precision), ring, node: null, label: null, record: rec };
    }
  }
  for (const [k, part] of (o.parts ?? []).entries()) {
    const l = labelAt(part.section, o.h, o.v);
    if (l === null || l === 0) continue;
    const e = part.stage.electrodes.find((x) => x.label === l);
    const lines = [`${e?.name ?? `label ${l}`} · label ${l} · ${part.stage.label}`, ...(e?.hover_text ?? []), `${where(o.h, o.v)} · ${part.stage.stamp}`];
    return { at: o.at, lines, ring: null, node: null, label: l, record: null, part: k };
  }
  const label = labelAt(o.section, o.h, o.v);
  if (label !== null && label > 0) {
    const e = o.scene.electrodes.find((x) => x.label === label);
    const lines = [`${e?.name ?? `label ${label}`} · label ${label}`, ...(e?.hover_text ?? []), `${where(o.h, o.v)} · ${stampWords(o.scene, AS_SOLVED)}`];
    return { at: o.at, lines, ring: null, node: null, label, record: null };
  }
  // An r-z end-on view's rings (board R11 View leftovers): every electrode
  // whose ring is under the pointer, in the engine's axial order, at the
  // radius of the point shown, with the engine's note while the view stacks
  // every axial node.
  const rings = labelsAtMesh(o.section, o.h, o.v);
  if (rings.length > 0) {
    const hov = o.section?.hover ?? null;
    const order = hov?.axial_order ?? [];
    const rank = (l: number) => (order.includes(l) ? order.indexOf(l) : order.length + l);
    const names = [...rings].sort((a, b) => rank(a) - rank(b)).map((l) => o.scene.electrodes.find((x) => x.label === l)?.name ?? `label ${l}`);
    const listed = names.length > END_ON_NAMES ? `${names.slice(0, END_ON_NAMES).join(", ")} and ${names.length - END_ON_NAMES} more` : names.join(", ");
    const radius = hov !== null ? `${hov.radius} ${fmt(Math.hypot(o.h, o.v), o.precision)} ${unit}: ` : "";
    const note = hov?.note != null ? ` (${hov.note})` : "";
    return { at: o.at, lines: [`${where(o.h, o.v)} · ${radius}${listed}${note}`], ring: null, node: null, label: rings.length === 1 ? rings[0]! : null, record: null };
  }
  const fv = o.field?.views[o.view.id] ?? null;
  const n = fieldNodeAt(fv, o.h, o.v);
  if (n !== null && o.field !== null) {
    const q = o.field.quantity;
    return {
      at: o.at,
      lines: [`${q.label} ${fmt(n.value, o.precision)} ${q.unit}`, `at the node ${where(n.h, n.v)}`, `pointer ${where(o.h, o.v)}`, "click: the exact value (view.probe)"],
      ring: null,
      node: o.toScreen(n.h, n.v),
      label: null,
      record: null,
    };
  }
  return { at: o.at, lines: [where(o.h, o.v), `no path or metal within ${PICK_PX} px`], ring: null, node: null, label: null, record: null };
}

// The readout in the 3-D view: the nearest drawn record on the screen
// within PICK_PX (picked in screen space); null when none is. With `index`
// (the records' screen positions at this camera, screenIndexOf) only the
// records near the pointer are visited; the record found is the same.
export function hover3d(o: { scene: SceneData; paths: PathsData; coords: Float32Array; shown: (path: number) => boolean; project: (p: number[]) => Px | null; at: Px; precision: number; index?: ScreenIndex | null }): Hover | null {
  const off = o.paths.arrays?.offsets.data;
  if (off === undefined) return null;
  const rec = o.index != null ? nearestOnScreen(o.index, o.at, PICK_PX, o.shown) : nearestRecord(o.coords, 3, o.project, o.at, PICK_PX, off, o.shown);
  if (rec === null) return null;
  const c = o.coords;
  const names = ["x", "y", "z"].map((a) => o.scene.axes3d.find((x) => x.deck_axis === a)?.name ?? a);
  const place = `${names.map((n, d) => `${n} ${fmt(c[3 * rec + d]!, o.precision)}`).join(", ")} ${o.scene.axes3d[0]?.unit ?? ""}`;
  const lines = pathLines(o.paths, rec, place, o.precision).slice(0, 3);
  return { at: o.at, lines, ring: o.project([c[3 * rec]!, c[3 * rec + 1]!, c[3 * rec + 2]!]), node: null, label: null, record: rec };
}

// The readout box's widest, and its gap from the point it reads.
const TIP_MAX_PX = 320;
const TIP_GAP_PX = 14;

// The readout box beside the pointer, placed so it never covers the point
// and never runs past the view: it opens on the right of the point unless
// its widest would cross the edge, and wraps a line longer than the room
// it has on that side.
export function HoverTip({ hover, width, pinned = false }: { hover: { at: Px; lines: string[] }; width: number; pinned?: boolean }) {
  const [x, y] = hover.at;
  const right = x > width - TIP_MAX_PX - TIP_GAP_PX;
  const below = y < 90;
  const room = (right ? x : width - x) - TIP_GAP_PX;
  const style: React.CSSProperties = {
    left: right ? undefined : x + TIP_GAP_PX,
    right: right ? width - x + TIP_GAP_PX : undefined,
    top: below ? y + TIP_GAP_PX : undefined,
    bottom: below ? undefined : `calc(100% - ${y - 10}px)`,
    maxWidth: Math.max(Math.min(TIP_MAX_PX, room), 0),
  };
  return (
    <div className="view-tip" role="status" aria-live="polite" data-pinned={pinned || undefined} style={style}>
      {hover.lines.map((l, i) => (
        <div key={i} className={i === 0 ? "view-tip-head" : undefined}>
          {l}
        </div>
      ))}
    </div>
  );
}

// A picked electrode's corner brackets (board R11 View leftovers, as R8
// drew them): this far outside its solved extent, arms this long, this
// wide, in axis ink, over the metal and the paths, never filled. Hover
// keeps the heavier outline, so selection and hover are two marks.
export const BRACKET_GAP_PX = 5;
export const BRACKET_ARM_PX = 8;
export const BRACKET_WIDTH_PX = 2;

type Box = [number, number, number, number];

// The solved extent of an electrode in a 2-D view, as boxes (h0, h1, v0,
// v1 in mm): one per piece of its outline (an r-z section's two halves are
// two pieces), a loop inside another (a hole, a ring's inner circle) not
// counted again. Empty when the view does not draw it.
export function bracketBoxes(section: Section2d | null, label: number | null): Box[] {
  if (section === null || label === null) return [];
  const { points, offsets, labels } = section.runs;
  const p = points.data;
  const boxes: Box[] = [];
  for (let r = 0; r + 1 < offsets.data.length; r++) {
    if (labels.data[r] !== label) continue;
    const b: Box = [Infinity, -Infinity, Infinity, -Infinity];
    for (let i = offsets.data[r]!; i < offsets.data[r + 1]!; i++) {
      b[0] = Math.min(b[0], p[2 * i]!);
      b[1] = Math.max(b[1], p[2 * i]!);
      b[2] = Math.min(b[2], p[2 * i + 1]!);
      b[3] = Math.max(b[3], p[2 * i + 1]!);
    }
    if (b[0] <= b[1]) boxes.push(b);
  }
  const same = (a: Box, b: Box) => a.every((v, k) => v === b[k]);
  const within = (a: Box, b: Box) => a[0] >= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] <= b[3];
  const out: Box[] = [];
  for (const a of boxes) {
    if (boxes.some((b) => within(a, b) && !same(a, b))) continue;
    if (!out.some((b) => same(a, b))) out.push(a);
  }
  return out;
}

// The four corner brackets of a box on screen (CSS px corners), as one SVG
// path: each corner BRACKET_GAP_PX outside, its two arms BRACKET_ARM_PX.
export function bracketPath(a: Px, b: Px): string {
  const g = BRACKET_GAP_PX;
  const k = BRACKET_ARM_PX;
  const x0 = Math.min(a[0], b[0]) - g;
  const x1 = Math.max(a[0], b[0]) + g;
  const y0 = Math.min(a[1], b[1]) - g;
  const y1 = Math.max(a[1], b[1]) + g;
  return `M${x0} ${y0 + k}V${y0}H${x0 + k}M${x1 - k} ${y0}H${x1}V${y0 + k}M${x1} ${y1 - k}V${y1}H${x1 - k}M${x0 + k} ${y1}H${x0}V${y1 - k}`;
}

// The marks under the readout, a picked electrode's brackets and the 3-D
// cut's line in a section, in axis ink, over the plot (CSS px from the
// plot's top left).
export function MarksOverlay({
  hover,
  ink,
  cutLine,
  onCutDown,
  brackets = [],
}: {
  hover: Hover | null;
  ink: string | null;
  cutLine: { a: Px; b: Px; handle: Px; dragging: boolean; text: string } | null;
  onCutDown?: (e: React.PointerEvent) => void;
  brackets?: readonly string[];
}) {
  const stroke = ink ?? "currentColor";
  return (
    <svg className="view-marks" aria-hidden="true" width="100%" height="100%">
      {brackets.map((d, i) => (
        <path key={i} d={d} stroke={stroke} strokeWidth={BRACKET_WIDTH_PX} fill="none" data-bracket="" />
      ))}
      {cutLine !== null && (
        <g>
          <path d={`M${cutLine.a[0]} ${cutLine.a[1]}L${cutLine.b[0]} ${cutLine.b[1]}`} stroke={stroke} strokeWidth={1.5} strokeDasharray={cutLine.dragging ? "5 3" : undefined} fill="none" />
          <circle className="view-cut-handle" cx={cutLine.handle[0]} cy={cutLine.handle[1]} r={6} stroke={stroke} strokeWidth={1.5} onPointerDown={onCutDown}>
            <title>{cutLine.text}</title>
          </circle>
          {cutLine.dragging && (
            <text className="view-cut-readout" x={cutLine.handle[0] + 10} y={cutLine.handle[1] + 4}>
              {cutLine.text}
            </text>
          )}
        </g>
      )}
      {hover?.ring != null && <circle cx={hover.ring[0]} cy={hover.ring[1]} r={5} fill="none" stroke={stroke} strokeWidth={1.6} />}
      {hover?.node != null && <rect x={hover.node[0] - 3} y={hover.node[1] - 3} width={6} height={6} fill="none" stroke={stroke} strokeWidth={1.4} />}
    </svg>
  );
}

// The picked path's layers: its casing, the path at PICKED_PATH_PX and
// opaque, and its end mark; nothing when the run as drawn has no such ion.
export function pickedLayers(paths: PathsData | null, ion: number | null, viewId: string, dims: 2 | 3, palette: ViewPalette, draw: PathDraw | undefined): Layers {
  if (paths === null || ion === null) return {};
  const p = pathOfIon(paths, ion);
  const one = p === null ? null : onePath(paths, p);
  if (one === null) return {};
  const l = pathLayers(one, viewId, dims, palette.mode, 1, draw === undefined ? undefined : { ...draw, width: PICKED_PATH_PX, style: "lines" });
  return {
    pickcasing: casingLayer(l.paths, palette.pathCasing, PICKED_CASING_PX, PICKED_CASING_ALPHA),
    pick: l.paths,
    pickends: l.dots ?? l.crosses,
  };
}

// A hovered electrode's outline, heavier, in its own drive color.
export function hoveredLayer(section: Section2d | null, palette: ViewPalette, label: number | null): LineLayer | null {
  if (section === null || label === null) return null;
  return outlineLayers(section.runs, palette.outline, palette.split, label).selected;
}

// The cut faces: the section itself, the metal with each electrode's
// staircase in its drive color, as every 2-D section draws it.
export function capOutlineLayers(mesh: Mesh3d | null, palette: ViewPalette, selected: number | null): Record<string, LineLayer> {
  const caps = mesh?.caps ?? null;
  if (caps === null) return {};
  const o = outlineLayers(segmentRuns(caps.edges, caps.edgeLabel), palette.outline, palette.split, selected);
  return Object.fromEntries(Object.entries(o.layers).map(([k, v]) => [`outline:cap${k.split(":")[1] ?? ""}`, v]));
}

// The 3-D cut plane's outline across the 3-D view's extent at a position,
// in axis ink, dashed while dragged.
export function cutPlaneLayer(extent: readonly number[] | null, axis: string | null, at: number | null, ink: string | null, dragging: boolean): LineLayer | null {
  const rgb = rgbOf(ink);
  const i = axis === null ? -1 : ["x", "y", "z"].indexOf(axis);
  if (rgb === null || extent === null || extent.length < 6 || i < 0 || at === null) return null;
  const [p, q] = [0, 1, 2].filter((j) => j !== i) as [number, number];
  const pt = (pv: number, qv: number) => {
    const o = [0, 0, 0];
    o[i] = at;
    o[p] = pv;
    o[q] = qv;
    return o;
  };
  const c = [pt(extent[2 * p]!, extent[2 * q]!), pt(extent[2 * p + 1]!, extent[2 * q]!), pt(extent[2 * p + 1]!, extent[2 * q + 1]!), pt(extent[2 * p]!, extent[2 * q + 1]!)];
  const positions = new Float32Array([0, 1, 2, 3].flatMap((k) => [...c[k]!, ...c[(k + 1) % 4]!]));
  const colors = new Float32Array(24);
  for (let k = 0; k < 8; k++) colors.set(rgb, 3 * k);
  return { type: "lines", positions, colors, width: 1.3, dash: dragging ? { on: 6, off: 3, offset: 0 } : null };
}

// The middle of the plane's far edge, where its handle sits.
export function cutHandlePoint(extent: readonly number[], axis: string, at: number): number[] {
  const i = ["x", "y", "z"].indexOf(axis);
  const [p, q] = [0, 1, 2].filter((j) => j !== i) as [number, number];
  const o = [0, 0, 0];
  o[i] = at;
  o[p] = (extent[2 * p]! + extent[2 * p + 1]!) / 2;
  o[q] = extent[2 * q + 1]!;
  return o;
}

// The cut of a deck axis as a section view states it (its node, count and
// step), from the views of the scene; on the whole assembly, whose sections
// take no cut, its world plane as the engine states it (the nodes it steps
// through).
export function axisCutOf(scene: SceneData | null, axis: string | null, cutOf?: (v: ViewInfo) => ViewCut | null): ViewCut | null {
  if (scene === null || axis === null) return null;
  for (const v of scene.views) {
    const c = cutOf !== undefined ? cutOf(v) : v.cut;
    if (c?.axis === axis && c.node !== undefined) return c;
  }
  const w = scene.cut3d;
  if (w != null && w.axis === axis && w.at_mm !== null && w.node !== null && w.n_nodes !== undefined) {
    return { axis, at_mm: w.at_mm, node: w.node, n_nodes: w.n_nodes, step_mm: w.step_mm, first_mm: w.first_mm, last_mm: w.last_mm, name: w.name, why: w.why, text: w.text };
  }
  return null;
}

// ---------------------------------------------------------------- card

interface Row {
  label: string;
  text: string;
}

// The card's answer from the engine, by the pick it was asked for.
function useAnswer(name: string, args: Record<string, unknown> | null): Envelope | null {
  const send = useApp((s) => s.send);
  const key = args === null ? null : JSON.stringify(args);
  const [answer, setAnswer] = useState<{ key: string; env: Envelope } | null>(null);
  useEffect(() => {
    if (key === null) return;
    let live = true;
    void send(name, JSON.parse(key) as Record<string, unknown>).then((env) => {
      if (live) setAnswer({ key, env });
    });
    return () => {
      live = false;
    };
  }, [name, key, send]);
  return answer !== null && answer.key === key ? answer.env : null;
}

function resultOf(env: Envelope | null): Record<string, unknown> | null {
  return env !== null && env.ok && typeof env.result === "object" && env.result !== null ? (env.result as Record<string, unknown>) : null;
}

// The radial choice the requests carry (the store's radialArgs), or null at
// the engine's default.
function useRadial(): string | null {
  return useApp((s) => (s.radialArgs()["radial"] as string | undefined) ?? null);
}

// The View's Show the requests carry (the store's subjectArgs), or null for
// the loaded deck.
function useSubject(): string | null {
  return useApp((s) => (s.subjectArgs()["subject"] as string | undefined) ?? null);
}

// The subject an ion's card is read with: view.paths's (a stage's part of
// the assembly flight names the stage being edited too).
function usePathsSubject(): string | null {
  return useApp((s) => (s.pathsSubjectArgs()["subject"] as string | undefined) ?? null);
}

// What view.probe answered for the pinned point, shared by the pinned
// readout and the electrode's card.
export function useProbe(): { env: Envelope | null; view: string | null; at: [number, number] | null } {
  const pick = useApp((s) => s.viewPick);
  const cuts = useApp((s) => s.viewCuts[s.cutKey()]);
  const quantity = useApp((s) => s.fieldSettings()?.quantity ?? null);
  const drive = useApp((s) => s.fieldSettings()?.drive ?? null);
  const info = useApp((s) => s.command("view.probe"));
  const radial = useRadial();
  const subject = useSubject();
  const args = useMemo(() => {
    if (pick?.kind !== "point") return null;
    const a: Record<string, unknown> = { view: pick.view, h_mm: pick.h, v_mm: pick.v };
    if (quantity !== null) a["quantity"] = quantity;
    if (drive !== null) a["drive"] = drive;
    if (cuts !== undefined && Object.keys(cuts).length > 0) a["cut_mm"] = { ...cuts };
    // the r-z section's axis named as the paths are placed
    if (radial !== null) a["radial"] = radial;
    // what the View shows (the whole assembly: the engine says why there is
    // no one field to read)
    if (subject !== null) a["subject"] = subject;
    // the engine's default wherever the field layer keeps it
    return withoutDefaults(info, a);
  }, [pick, cuts, quantity, drive, info, radial, subject]);
  const env = useAnswer("view.probe", args);
  return { env, view: pick?.kind === "point" ? pick.view : null, at: pick?.kind === "point" ? [pick.h, pick.v] : null };
}

// A click in the metal selects that electrode (the app's selection); a
// click in the gap clears it. The engine says which (view.probe).
export function useProbeSelects(env: Envelope | null): void {
  const store = useAppStore();
  useEffect(() => {
    const r = resultOf(env);
    if (r === null) return;
    const e = r["electrode"] as { name?: string } | null;
    store.getState().select(e?.name !== undefined ? { kind: "electrode", name: e.name } : null);
  }, [env, store]);
}

export function probeLines(env: Envelope | null): string[] | null {
  if (env === null) return ["view.probe is reading the point…"];
  if (!env.ok) return [env.message];
  const r = resultOf(env);
  if (r === null || r["electrode"] != null) return null;
  return Array.isArray(r["lines"]) ? (r["lines"] as string[]) : null;
}

function CardRows({ rows }: { rows: Row[] }) {
  return (
    <dl className="pick-rows">
      {rows.map((r, i) => (
        <div key={i} className="pick-row">
          <dt>{r.label}</dt>
          <dd>{r.text}</dd>
        </div>
      ))}
    </dl>
  );
}

function CloseButton() {
  const clear = useClearPick();
  return (
    <button type="button" className="icon-btn pick-close" aria-label="Clear the selection (Esc)" title="Clear (Esc)" onClick={() => clear()}>
      ×
    </button>
  );
}

// Clears what is picked in the views and the electrode selection; true when
// there was something to clear (Esc clears a selection before it restores a
// maximized view).
export function useClearPick(): () => boolean {
  const store = useAppStore();
  return () => {
    const s = store.getState();
    if (s.viewPick === null && s.selection?.kind !== "electrode") return false;
    s.setViewPick(null);
    if (s.selection?.kind === "electrode") s.select(null);
    return true;
  };
}

function PathCard({ paths, palette, run, ion, only }: { paths: PathsData | null; palette: ViewPalette; run: string; ion: number; only: boolean }) {
  const setViewPick = useApp((s) => s.setViewPick);
  // the card shows only the active run's ions: the engine's default run;
  // an r-z position in the axes the paths are drawn at
  const radial = useRadial();
  const subject = usePathsSubject();
  // the species named as the "Name species by" preference says (asked
  // again when it changes)
  const ionCmd = useApp((s) => s.command("view.ion"));
  const labels = useApp((s) => s.prefs.ionLabels);
  const args = useMemo(
    () => withLabels(ionCmd, { ion, ...(radial === null ? {} : { radial }), ...(subject === null ? {} : { subject }) }, labels),
    [ion, radial, subject, ionCmd, labels],
  );
  const env = useAnswer("view.ion", args);
  const r = resultOf(env);
  const p = pathOfIon(paths, ion);
  const info = p === null ? undefined : paths?.series_info?.[paths.arrays?.series.data[p] ?? -1];
  const color = pick(info?.color, palette.mode);
  const step = (dir: -1 | 1) => {
    const next = stepIon(paths, ion, dir);
    if (next !== null) setViewPick({ kind: "path", run, ion: next, only });
  };
  const title = typeof r?.["title"] === "string" ? r["title"] : `Ion ${ion}`;
  return (
    <aside className="pick-card" aria-label="Selection">
      <div className="pick-head">
        <span className="pick-swatch-line" aria-hidden="true" style={{ borderTopColor: color ?? undefined }} />
        <strong>{title}</strong>
        <span className="muted">{typeof r?.["species"] === "string" ? `${r["species"]} · ${run}` : run}</span>
        <span className="spacer" />
        <CloseButton />
      </div>
      {env !== null && !env.ok && <p className="pick-note" data-tone="error">{env.message}</p>}
      {env === null && <p className="pick-note muted">view.ion is reading the ion…</p>}
      {r !== null && <CardRows rows={r["rows"] as Row[]} />}
      {typeof r?.["note"] === "string" && <p className="pick-note" data-tone="caution">{r["note"]}</p>}
      <div className="pick-actions">
        <div role="group" aria-label="Step through the ions" className="field-stepper">
          <button type="button" aria-label="Previous ion ([)" title="Previous ion ([)" onClick={() => step(-1)}>
            ‹
          </button>
          <span aria-live="polite" className="num">
            {title}
          </span>
          <button type="button" aria-label="Next ion (])" title="Next ion (])" onClick={() => step(1)}>
            ›
          </button>
        </div>
        <button type="button" className="btn" aria-pressed={only} title="Hides the other paths until the selection is cleared (Esc)" onClick={() => setViewPick({ kind: "path", run, ion, only: !only })}>
          Show only this ion
        </button>
      </div>
    </aside>
  );
}

function ElectrodeCard({ scene, palette, name, probe }: { scene: SceneData; palette: ViewPalette; name: string; probe: Envelope | null }) {
  const setWorkspace = useApp((s) => s.setWorkspace);
  const e = scene.electrodes.find((x) => x.name === name);
  const r = resultOf(probe);
  const card = (r?.["electrode"] ?? null) as { name: string; kind: string; rows: Row[]; note: string } | null;
  const mine = card !== null && card.name === name ? card : null;
  const style = e === undefined ? null : palette.outline(e.label);
  const edge = style?.colors[0] ?? null;
  const rows: Row[] = mine?.rows ?? (e?.hover_text ?? []).map((t) => ({ label: "Drive", text: t }));
  return (
    <aside className="pick-card" aria-label="Selection">
      <div className="pick-head">
        <span className="pick-swatch-box" aria-hidden="true" style={{ background: (e === undefined ? palette.metal : palette.fill(e.label)) ?? undefined, borderColor: edge ?? undefined }} />
        <strong>{name}</strong>
        <span className="muted">{mine?.kind ?? (e !== undefined ? `electrode · label ${e.label}` : "")}</span>
        <span className="spacer" />
        <CloseButton />
      </div>
      <CardRows rows={rows} />
      {mine !== null && <p className="pick-note muted">{mine.note}</p>}
      <div className="pick-actions">
        <button type="button" className="btn" title={`Opens Drives with ${name} selected`} onClick={() => setWorkspace("drives")}>
          Edit in Drives
        </button>
      </div>
    </aside>
  );
}

// The Selection card, docked at the right of the views while a path or an
// electrode is picked in them; Esc or × clears it.
export function SelectionCard({ scene, palette, paths, probe }: { scene: SceneData; palette: ViewPalette; paths: PathsData | null; probe: Envelope | null }) {
  const pick = useApp((s) => s.viewPick);
  const selection = useApp((s) => s.selection);
  const run = useApp((s) => s.pathsRun());
  if (pick?.kind === "path" && pick.run === run) return <PathCard paths={paths} palette={palette} run={pick.run} ion={pick.ion} only={pick.only} />;
  if (pick?.kind === "point" && selection?.kind === "electrode") return <ElectrodeCard scene={scene} palette={palette} name={selection.name} probe={probe} />;
  return null;
}

// ---------------------------------------------------------------- the Cut menu

function Radios({ name, choices, value, onPick }: { name: string; choices: { id: string; label: string; help: string }[]; value: string; onPick: (id: string) => void }) {
  return (
    <div role="radiogroup" aria-label={name} className="cut-radios">
      {choices.map((c) => (
        <button key={c.id} type="button" role="radio" aria-checked={c.id === value} title={c.help} className="view-cam" onClick={() => onPick(c.id)}>
          {c.label}
        </button>
      ))}
    </div>
  );
}

function CutBody({ scene, close }: { scene: SceneData; close: () => void }) {
  const menu = scene.cut_menu!;
  const chosen = useApp((s) => s.viewCut3d[s.cutKey()]);
  const set = useApp((s) => s.setViewCut3d);
  const cut = cut3dOf(scene, chosen);
  const axisCut = axisCutOf(scene, cut.axis);
  return (
    <div className="field-pop-body">
      <div className="field-pop-head">
        <strong>{menu.title}</strong>
        <span className="muted">{scene.assembly !== undefined ? "the whole assembly · not saved in the assembly" : "the 3-D view and the sections · not saved in the deck"}</span>
        <span className="spacer" />
        <button type="button" className="icon-btn field-pop-close" aria-label="Close the cut settings (Esc)" title="Close (Esc)" onClick={close}>
          ×
        </button>
      </div>
      {menu.planes.length > 0 && (
        <>
          <div className="field-row">
            <span>Plane</span>
            <Radios name="Plane" choices={menu.planes} value={cut.axis ?? "none"} onPick={(id) => set({ axis: id === "none" ? null : id })} />
          </div>
          <div className="field-row">
            <span>Keep</span>
            <Radios name="Keep" choices={menu.keeps} value={cut.keep} onPick={(keep) => set({ keep })} />
          </div>
          {/* what the plane found is a view advisory, in the status bar's
              advisories (PI ruling 2026-11-29) */}
          <div className="field-row">
            <span>Position</span>
            {axisCut !== null && cut.axis !== null ? <CutStepper cut={axisCut} /> : <span className="muted">—</span>}
            <span className="muted">, and . step</span>
          </div>
        </>
      )}
      {menu.openings.length > 0 && (
        <div className="field-row">
          <span>Opening</span>
          <Radios name="Opening" choices={menu.openings} value={cut.opening ?? menu.opening_default ?? ""} onPick={(opening) => set({ opening })} />
        </div>
      )}
      <p className="muted metal-note">{menu.note}</p>
    </div>
  );
}

export function CutMenuButton({ scene, refused, short = false }: { scene: SceneData | null; refused: string | null; short?: boolean }) {
  const menu = scene?.cut_menu;
  const text = scene?.cut3d?.text ?? "none";
  // the whole assembly takes no cut: the engine's reason (refused)
  const why = scene === null ? "nothing is drawn" : refused !== null ? refused : menu == null || (menu.planes.length === 0 && menu.openings.length === 0) ? "this deck's 3-D view takes no cut" : null;
  return (
    <ToolbarMenu label={`Cut: ${text}`} shortLabel={short ? "Cut" : null} name="Cut" title={refused ?? "Cut the 3-D view: the plane, the side kept, an r-z deck's opening"} disabledReason={why} on={scene?.cut3d?.axis != null || (scene?.assembly !== undefined && scene.cut3d?.opening != null)}>
      {(close) => (scene === null ? null : <CutBody scene={scene} close={close} />)}
    </ToolbarMenu>
  );
}
