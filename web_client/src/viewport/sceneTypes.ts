// The engine's view.scene and view.paths results as the client holds them
// (ion_gym/engine/commands/view.py, ion_gym/viz/view_scene.py). Every name,
// label, unit, color, stamp and reason in them is the engine's; the client
// draws them as they come and converts nothing. Arrays are held as typed
// arrays with their shape (wire.ts reads both wire forms into them).

import type { TypedArray } from "../protocol/decode";
import type { Advisory } from "../protocol/types";
import type { Mode } from "../theme/palettes";

// An array with its shape, C order.
export interface Nd<T extends TypedArray | Uint32Array = TypedArray> {
  data: T;
  shape: number[];
}

// The kinds of field scale (theme scales.choices): a magnitude, or a signed
// quantity about a neutral 0.
export type ScaleKind = "magnitude" | "signed";

// A color in each theme, resolved by the engine from its tokens (a theme
// absent from an engine without it, such as Electric Bugaloo or a CAD
// theme from an older engine: drawn as missing there).
export type ThemedColor = { token?: string; light: string; dark: string } & Partial<Record<Mode, string>>;

export interface ViewAxis {
  name: string;
  unit: string;
  deck_axis: string;
  channel: string;
  axial: boolean;
}

// A view's cut: the deck axis, its name on screen, the node and its
// position, the node count and the step (one node), the first and last
// nodes' positions, and its text ("y = 5 mm (node 10)"); whether its plane
// crosses metal, why it is drawn elsewhere than put (at the domain's
// nearest edge: board R16_Cut_reclamp), and its advisory, shown with the
// advisories, never over the views (PI ruling 2026-11-29: a slice that
// crosses no metal stays where it was put and says so).
export interface ViewCut {
  axis: string;
  at_mm: number;
  why?: string;
  crosses_metal?: boolean;
  moved?: string | null;
  advisory?: string | null;
  name?: string;
  node?: number;
  n_nodes?: number;
  step_mm?: number;
  first_mm?: number;
  last_mm?: number;
  text?: string;
}

// The Field menu as the engine states it (view.scene field_layer).
export interface FieldChoice {
  id: string;
  label: string;
  help: string;
}

export interface FieldMenu {
  off: { label: string; help: string };
  // Each quantity with the kind of scale it is drawn on.
  quantities: (FieldChoice & { kind: ScaleKind })[];
  drives: FieldChoice[];
  ranges: FieldChoice[];
  line_steps: number[];
  opacity_steps: number[];
  defaults: { quantity: string; drive: string; range: string; lines: number; shading: boolean; contours: boolean; opacity: number };
  note: string;
}

// A cut as the 3-D view marks it: a closed outline in the deck frame.
export interface CutFrame {
  axis: string;
  node: number;
  at_mm: number;
  text: string;
  points: Nd<Float32Array>;
}

export interface ViewInfo {
  id: string;
  label: string;
  kind: string;
  h_axis: ViewAxis | null;
  v_axis: ViewAxis | null;
  cut: ViewCut | null;
  extent_mm: number[] | null;
  enabled: boolean;
  reason: string | null;
  stamp: string;
  note: string;
  primary: boolean;
}

export interface ElectrodeInfo {
  label: number;
  name: string;
  is_grid: boolean;
  dc_v: number;
  // Its RF groups and DC ladder as the deck states them.
  groups: string[];
  dc_group: string | null;
  // Its groups in each drive dimension, in slot order (empty: in none).
  drives: Record<string, string[]>;
  in_labels: boolean;
  note: string | null;
  // Its drives as the engine words them, one line each (hover and the
  // Selection card); absent from an engine without them.
  hover_text?: string[];
  // Its fill colors under Colors › DC voltage (on the engine's symmetric DC
  // scale) and Colors › Each electrode (a drive slot's color, deck order),
  // resolved by the engine (absent from an engine without Colors).
  colors?: { dc_voltage: ThemedColor; each: SlotColor };
  // On the whole assembly: its stage, its key ("stage › name"), its name
  // with the stage's label, and its own label in its stage (label numbers
  // every stage's electrodes across the assembly: the stage's label_offset
  // plus local_label).
  stage?: string;
  key?: string;
  full_name?: string;
  local_label?: number;
}

// A drive slot's color with its slot (null past the eighth: the gray) and
// dash (CSS px, null: solid); own: the viewer picked it (board R22).
export interface SlotColor extends DriveColor {
  slot: number | null;
  dash_px: number[] | null;
  own?: boolean;
}

// A legend entry's words for the color popover (board R22, the engine's):
// whether the viewer picked its color, its legend text ("name · your
// color"), the popover's title and note, and whether the note warns.
export interface PickEntry {
  own: boolean;
  text: string;
  pick_title: string;
  pick_note: string;
  pick_warn: boolean;
}

// The Metal menu's Draw (view.scene draw): its words and choices, whether
// it applies (and why not), the stamp said for every view under each
// choice, and Show's toggle under each (the other drawing's outline).
export interface DrawChoice {
  id: string;
  label: string;
  help: string;
}

export interface DrawOverlay {
  label: string;
  help: string;
  reason: string | null;
}

export interface DrawMeta {
  label: string;
  choices: DrawChoice[];
  default: string;
  enabled: boolean;
  reason: string | null;
  stamp_labels: Record<string, StampLabel> | null;
  overlay: Record<string, DrawOverlay>;
  designed_reason: string | null;
}

// The Colors menu (view.scene electrode_colors): each choice with where its
// color goes (the engine fills the electrode under every choice; "edge"
// is an older engine's drive choice), whether the deck can use it and why
// not; the default; the legends of DC voltage and Each electrode.
export interface ColorsChoice {
  id: string;
  label: string;
  help: string;
  target: "edge" | "fill";
  enabled: boolean;
  reason: string | null;
}

export interface DcLegend {
  title: string;
  unit: string;
  lo_v: number;
  hi_v: number;
  stops: Record<string, string[]>;
  rule: string;
  ticks: { value: number; text: string }[];
  marks: { value: number; at: number; names: string[]; text: string }[];
  text: string;
  // The line saying the viewer's picks under the other choices are kept
  // (DC voltage takes none); null or absent when none is drawn.
  kept?: string | null;
}

// A legend entry on the whole assembly names its stage and the key a pick
// names it by within that stage (absent on a deck).
export interface StageKeyed {
  stage?: string | null;
  pick_key?: string;
}

export type EachItem = { label: number; name: string; color: SlotColor } & Partial<PickEntry> & StageKeyed;
export type EachRest = { count: number; text: string; names: string[]; color: SlotColor } | null;

export interface EachLegend {
  title: string;
  items: EachItem[];
  rest: EachRest;
  // The whole assembly: each stage's own items and rest, in flight order.
  stages?: { stage: string; label: string; items: EachItem[]; rest: EachRest }[];
}

// The color popover's words and colors (view.scene electrode_colors.pick):
// its words, the scope line per Colors choice, the electrode family's
// colors (a slot pick follows the theme) and the neutral in force.
export interface PickMeta {
  words: { hint: string; palette: string; neutral: string; custom: string; choose: string; reset: string; close: string };
  scopes: Record<string, string>;
  palette: (ThemedColor & { slot: number })[];
  neutral: ThemedColor;
  family: string;
}

// What the engine says about the picks it drew (view.scene
// electrode_colors.picks): each pick's statement, the picks it left out
// with why, the count per choice and the legend's Reset words per choice.
export interface PickStatement {
  choice: string;
  key: string;
  label: string;
  source: "slot" | "neutral" | "custom";
  slot: number | null;
  color: ThemedColor;
  warning: string | null;
  note: string;
  short: string;
}

export interface PicksMeta {
  statements: PickStatement[];
  dropped: { choice: string; key: string; text: string }[];
  counts: Record<string, number>;
  reset: Record<string, string>;
}

// The viewer's electrode schemes as the engine drew them (view.scene
// electrode_colors.scheme): the DC voltage scale and the fill set, each
// named, the fill set's count, and the Colors menu's foot (the schemes in
// force and the words of the link to Preferences).
export interface SchemeNamed {
  id: string;
  label: string;
  library: string;
  name: string;
  default: boolean;
}

export interface SchemeMeta {
  dc: SchemeNamed;
  fills: SchemeNamed & { count: number };
  foot: { text: string; link: string; title: string };
}

export interface ColorsMeta {
  label: string;
  title: string;
  scope: string;
  foot: string;
  choices: ColorsChoice[];
  default: string | null;
  legends: { dc_voltage: DcLegend; each: EachLegend } | null;
  // Absent from an engine without picks.
  pick?: PickMeta;
  picks?: PicksMeta;
  // Absent from an engine without electrode schemes.
  scheme?: SchemeMeta;
}

// The declared metal's metadata (view.scene declared): each 2-D view's stamp,
// note (its header under As designed) and what was not drawn, or why it has
// none; why no view has any; the 3-D bodies' reason when not drawn.
export interface DeclaredView {
  kind?: string;
  extent_mm?: number[];
  stamp?: string;
  note?: string;
  reported?: string[];
  reason?: string;
}

export interface DeclaredMeta {
  views: Record<string, DeclaredView>;
  reason: string | null;
  note: string;
  reason_3d: string | null;
  mesh3d?: { stamp?: string; note?: string; reported?: string[] } | null;
}

// A drive slot's color in every mode (the electrodes' fill under a drive
// choice and Each electrode).
export type DriveColor = ThemedColor;

// One group of a drive dimension: its slot's color and the dash of its
// edge (dash_px in CSS pixels, null: solid), or the neutral past the eighth
// (slot null).
export interface DriveGroup extends Partial<PickEntry>, StageKeyed {
  key: string;
  label: string;
  slot: number | null;
  color: DriveColor;
  dash_px: number[] | null;
  n_electrodes: number;
  note: string | null;
}

// A dimension the electrodes are colored by (a drive choice of Colors).
export interface DriveDimension {
  id: string;
  label: string;
  help: string;
  legend_title: string;
  none_label: string;
  groups: DriveGroup[];
  n_none: number;
  multi_label: string;
  n_multi: number;
  note: string | null;
}

export interface Drives {
  dimensions: DriveDimension[];
  default: string | null;
  // Why there is no dimension, when there is none.
  reason: string | null;
  // The color of an electrode in no group of the dimension (the neutral).
  none: ThemedColor;
  // Each color's segment along an outline in two or more groups (CSS px).
  split_px: number;
  waves: string[];
}

export interface BoundMark {
  axis: string;
  at_mm: number;
  label: string;
}

export interface StationMark {
  name: string;
  kind: string;
  axis: string;
  pos_mm: number;
  on_hit?: string;
  window: Record<string, number[]>;
}

export interface Pooled {
  note: string;
  [key: string]: unknown;
}

export interface Axis3d {
  deck_axis: string;
  name: string;
  unit: string;
}

// Outlines as closed joined runs: run r is points offsets[r] to
// offsets[r + 1] (its last point repeats its first), of electrode labels[r].
export interface Runs {
  points: Nd<Float32Array>;
  offsets: Nd<Int32Array>;
  labels: Nd<Int16Array>;
}

// A 2-D view's electrodes: the label image as cells, or (an r-z deck's
// end-on view) rings as a triangle mesh; with each electrode's outline as
// closed runs along the exact staircase.
export interface Section2d {
  kind: string;
  extent: [number, number, number, number];
  cell: [number, number] | null;
  labels: Nd<Int16Array> | null;
  positions: Nd<Float32Array> | null;
  index: Nd<Uint32Array> | null;
  triLabel: Nd<Int16Array> | null;
  runs: Runs;
  // An r-z end-on view's rings: what a hover over them names (the engine's
  // view_scene.end_on_hover); null on other views, or from an engine
  // without it.
  hover?: EndOnHover | null;
}

// The radius's name, every electrode label in axial order (the order a
// hover lists the rings under the pointer in), and the note while the view
// stacks every axial node (null at one node).
export interface EndOnHover {
  radius: string;
  axial_order: number[];
  note: string | null;
}

// A part of the 3-D surface: triangles (not wound consistently: drawn from
// both sides) and their feature edges, each labeled by electrode.
export interface MeshPart {
  positions: Nd<Float32Array>;
  index: Nd<Uint32Array>;
  triLabel: Nd<Int16Array>;
  edges: Nd<Float32Array>;
  edgeLabel: Nd<Int16Array>;
}

export interface Mesh3d extends MeshPart {
  caps: MeshPart | null;
  stamp: string;
  note: string;
  // Each body's feature edges, as the metal drawn as outlines only shows
  // them (absent from an engine without them).
  featureEdges?: FeatureEdges | null;
}

export interface FeatureEdges {
  bodies: { label: number; n_edges: number; n_cap_edges: number }[];
  n_edges: number;
  bare: number[];
  note: string;
}

// The authored overlay of one view (SCHEMATIC): its stamp, note and what
// it could not outline; or, when the view draws none, the engine's reason.
export interface AuthoredView {
  stamp?: string;
  note?: string;
  reported?: string[];
  reason?: string;
}

// The authored overlay's metadata: each view's entry, the reason when no
// view draws one, and how it is drawn (width and dash in CSS px; its color
// is colors.authored).
export interface AuthoredMeta {
  views: Record<string, AuthoredView>;
  reason: string | null;
  width: number;
  dash_px: number[];
}

// The arrays of one geometry_id: what a `have` request leaves out.
export interface SceneArrays {
  sections: Record<string, Section2d>;
  mesh3d: Mesh3d | null;
  // Each drawn view's authored outlines: 2-D views [h, v] points, the 3-D
  // view deck-frame points.
  authored: Record<string, Runs>;
  // The declared metal (Draw › As designed): each 2-D view's shapes as
  // triangles with their outlines, and the cutouts drawn as outlines only
  // (ghosts); the 3-D view's declared bodies (absent from an engine without
  // them).
  declared?: Record<string, Section2d & { ghosts: Runs | null }>;
  declaredMesh?: Mesh3d | null;
  // The whole assembly (subject "assembly"): each stage's own section placed
  // in the world by its declared pose, per view, aligned with
  // assembly.stages (absent for a deck).
  stageSections?: Record<string, Section2d[]>;
  // The whole assembly's 3-D view: each stage's own 3-D surface in its deck
  // frame, aligned with assembly.stages (null: none sent), placed by the
  // stage's matrix (absent for a deck).
  stageMeshes?: (Mesh3d | null)[];
  // Under Draw › As designed: each stage's declared bodies (null: it has
  // none, so its solved surface is drawn) and each stage's declared fill
  // per section, placed as stageSections are.
  stageDeclared?: (Mesh3d | null)[];
  stageDeclaredSections?: Record<string, (Section2d | null)[]>;
}

// A closed outline in world coordinates: four points [x, y, z] in mm.
export type Outline3d = number[][];

// A station of the whole assembly drawn in its 3-D view: its plane over its
// window as a world outline, named with its stage.
export interface Station3d {
  name: string;
  kind: string;
  on_hit: string;
  stage: string;
  outline_mm: Outline3d;
}

// A seam of a staged assembly in world coordinates: the declared exit's
// deck axis and position, and its words.
export interface SeamMark {
  index: number;
  label: string;
  from_stage: string;
  to_stage: string;
  axis: string;
  at_mm: number;
  sign: number;
  text: string;
  // The seam's plane over the two stages it joins, in world coordinates
  // (absent from an engine without the whole assembly's 3-D view; null
  // when that view is not drawn).
  outline_mm?: Outline3d | null;
}

// One stage of the whole assembly as view.scene states it: its place, its
// own stamp and field state, and its electrodes for hover.
export interface AssemblyStage {
  index: number;
  name: string;
  label: string;
  pose_text: string;
  offset_mm: number[];
  stamp: string;
  source: string;
  pitch_mm: number;
  solve_pitch_mm: number;
  banner: string | null;
  field_key: string;
  field: { state: string; label: string; tone: string };
  extent_mm: number[];
  note: string;
  text: string;
  electrodes: { label: number; name: string; hover_text: string[] }[];
  // Its deck kind, the 4 x 4 matrix (row-major) that places its deck frame
  // in the world, and its world box (absent from an engine without them).
  kind?: string;
  matrix?: number[][];
  box_mm?: number[] | null;
  // Where its electrodes start in the assembly's numbering (scene
  // electrodes: label_offset plus its own label), and whether its declared
  // bodies are drawn under As designed (null: not drawn at all).
  label_offset?: number;
  designed?: { drawn: boolean; reason: string | null; note: string | null } | null;
}

// view.scene's whole assembly (subject "assembly"): the stages, the seams,
// the status line and the engine's reason for each tool it does not draw.
export interface AssemblyScene {
  name: string;
  stages: AssemblyStage[];
  seams: SeamMark[];
  // The stations as world outlines (the 3-D view), the world axis the 3-D
  // view runs along, and why the sections are not drawn (null: they are).
  stations3d?: Station3d[];
  axial?: string;
  sections_reason?: string | null;
  status: string;
  unavailable: Record<string, string>;
}

export interface StampLabel {
  stamp: string;
  text: string;
  title: string;
}

// view.scene's metadata: everything but the arrays.
export interface SceneMeta {
  geometry_id: string;
  arrays_omitted: boolean;
  field_key: string;
  source: string;
  stamp: string;
  // The stamp in words, said once for every view at the Show row's right
  // end (board R14): the stamp it stands for, the text and its tooltip
  // (absent from an engine without it).
  stamp_label?: StampLabel;
  // The Metal menu's Draw, the Colors menu and the declared metal's
  // metadata (absent from an engine without them: the views draw the
  // solved metal by drive).
  draw?: DrawMeta;
  electrode_colors?: ColorsMeta;
  declared?: DeclaredMeta;
  pitch_mm: number;
  solve_pitch_mm: number;
  banner: string | null;
  route: string;
  coords: string;
  field_dims: number;
  deck_kind: string;
  default_layout: string;
  axes3d: Axis3d[];
  views: ViewInfo[];
  electrodes: ElectrodeInfo[];
  drives: Drives;
  colors: Record<string, ThemedColor>;
  pooled: Pooled | null;
  authored: AuthoredMeta;
  marks: { bounds: BoundMark[]; stations: StationMark[]; seams?: SeamMark[] };
  notes: string[];
  // The view advisories (scope "view"): one per view and slice, where the
  // views are cut and what a slice found there, shown with the deck's
  // advisories in the status bar's advisory list (absent from an engine
  // without them).
  advisories?: Advisory[];
  // The View's Show on an assembly: "assembly" for the whole assembly, with
  // its statement (absent for a deck or one stage).
  subject?: string;
  assembly?: AssemblyScene;
  units: Record<string, string>;
  // Present on engines that draw the field layer.
  field_layer?: FieldMenu;
  // The stops of each scale kind's default (magnitude, signed), for paths
  // colored by a recorded channel.
  path_scales?: Record<string, { name?: string; token?: string; light?: string[]; dark?: string[] }>;
  // The Cut menu (board R8 Capped cuts) and the 3-D cut drawn (absent from
  // an engine without them; the menu null where the whole assembly takes no
  // cut, its reason in assembly.unavailable).
  cut_menu?: CutMenuInfo | null;
  cut3d?: Cut3dInfo | null;
  // The Paths menu's Radial row on an r-z deck (null on any other; absent
  // from an engine without it): where the axial section draws the paths
  // across the axis, each choice with the vertical axis and the title it
  // gives the view.
  path_radial?: RadialMenu | null;
  // The preview of staged meshes before a deck is made of them
  // (view.mesh_preview; absent from view.scene): the banner that nothing is
  // loaded, the note on what is drawn, and the frame the meshes are drawn
  // in, in the engine's words.
  pending?: PendingPreview;
}

export interface PendingPreview {
  banner: string;
  note?: string;
  frame_note: string;
  frame_offset_mm: number[];
}

export interface RadialChoice {
  id: string;
  label: string;
  help: string;
  v_axis: ViewAxis;
  paths_note: string;
  // The section's title under this choice ("z–x section", "z–r section");
  // the views list already carries it (absent from an engine without it).
  section_label?: string;
}

export interface RadialMenu {
  label: string;
  help: string;
  view: string;
  default: string;
  chosen: string;
  choices: RadialChoice[];
}

export interface CutChoice {
  id: string;
  label: string;
  help: string;
}

// The Cut menu's choices and words, as the engine states them for the deck:
// the planes (none, and the axes its sections cut), the side kept, an r-z
// deck's openings, and the menu's note.
export interface CutMenuInfo {
  planes: CutChoice[];
  keeps: CutChoice[];
  openings: CutChoice[];
  opening_default: string | null;
  keep_default: string;
  title: string;
  note: string;
  // The whole assembly: the plane drawn when none is chosen, and whether the
  // plane and the opening are one or the other (absent on a deck).
  plane_default?: string | null;
  exclusive?: boolean;
}

// The 3-D cut view.scene drew: the plane, the side kept, its node and
// position, and its text ("z ≤ 3 mm (node 6)"); an r-z deck's opening. The
// whole assembly's cut is one world plane: it also states the nodes it
// steps through (as a section's cut does) and where each stage lies
// against it, in the engine's words.
export interface Cut3dInfo {
  axis: string | null;
  keep: string | null;
  node: number | null;
  at_mm: number | null;
  text: string;
  opening: string | null;
  name?: string;
  why?: string;
  n_nodes?: number;
  step_mm?: number;
  first_mm?: number;
  last_mm?: number;
  stages?: { name: string; label: string; side: string; text: string }[];
  // The whole assembly: whether the plane crosses metal, and its advisory
  // (a plane through no metal, one at the assembly's nearest node, or the
  // default drawn as none), leading with the 3-D view, shown with the
  // advisories; the quarter's long words; whether no cut was asked (the
  // default plane).
  crosses_metal?: boolean;
  moved?: string | null;
  advisory?: string | null;
  detail?: string;
  default?: boolean;
}

export interface SceneData extends SceneMeta {
  arrays: SceneArrays;
}

// One view's field (view.field): the node values on its cut as cells (rows
// on the vertical axis, NaN on metal), or an r-z end-on view's rings (a
// mesh whose vertices name their node, and that node's metal); the contour
// lines as segments with their level; or nothing, with the reason.
export interface FieldView {
  kind: "cells" | "rings" | "none";
  reason: string | null;
  values: Nd<Float32Array> | null;
  extent: [number, number, number, number] | null;
  positions: Nd<Float32Array> | null;
  index: Nd<Uint32Array> | null;
  vertexNode: Nd<Int16Array> | null;
  segments: Nd<Float32Array> | null;
  segmentLevel: Nd<Int16Array> | null;
  cut: ViewCut | null;
  note: string | null;
  metal: Section2d | null;
}

export interface FieldStaleness {
  stale: boolean;
  field_weights: string;
  deck_weights: string;
  reason: string | null;
  banner: string | null;
  action: { command: string; label: string; help: string } | null;
}

export interface FieldData {
  quantity: { id: string; label: string; legend: string; symbol: string; unit: string; signed: boolean };
  drive: { id: string; label: string; phrase: string; help: string; text: string };
  range: { id: string; label: string; rule: string; text: string | null };
  lines: { asked: number; drawn: number; step: number | null; levels: number[] };
  // kind: the scale the viewer's choice of that kind colors (no stops sent).
  scale: { lo: number; hi: number; lim: number; top: number; clipped: number; n_nodes: number; signed: boolean; kind: ScaleKind; default_choice: string; over: string };
  legend: { name: string; lo_text: string; hi_text: string; lines_text: string; neutral: string | null };
  zero: boolean;
  zero_reason: string | null;
  // Why the cuts cannot be exported as CSV now (null: they can); absent
  // from an engine that does not say.
  csv_refused?: string | null;
  views: Record<string, FieldView>;
  cutFrames: CutFrame[];
  stamp: string;
  pitch_mm: number;
  field_key: string;
  weights_signature: string;
  staleness: FieldStaleness;
  cells_note: string;
  notes: string[];
  status: string;
}

export interface SeriesInfo {
  key: string;
  label: string;
  color: ThemedColor;
}

export interface Decimation {
  note: string;
  points_sent: number;
  points_total: number;
  paths_sent: number;
  paths_total: number;
  [key: string]: unknown;
}

// view.paths's metadata; the arrays are present only when drawable.
export interface PathsMeta {
  run: string;
  geometry_key: string | null;
  field_key: string;
  drawable: boolean;
  reason: string | null;
  n_paths: number;
  color_by?: string;
  scheme?: string;
  channels?: Record<string, number>;
  views?: Record<string, Record<string, string>>;
  // An r-z deck's radial choice the section's paths were placed by.
  radial?: string | null;
  fate_names?: Record<string, string>;
  end_marks?: Record<string, string>;
  series_info?: SeriesInfo[];
  decimation?: Decimation;
  charge_note?: string;
  // The channels a path can be colored by, the phrase and legend title of
  // the coloring drawn, and its statement (a channel's scale and range, or
  // one color's contrast).
  color_channels?: ColorChannel[];
  color_phrase?: string;
  legend_title?: string;
  color_scale?: ColorScale;
  one_color?: OneColorStatement;
  // A live batch's statement (view.paths live): the flight's ions finished
  // and in all, the batch, the thinning and the fate counts.
  live?: LiveStatement;
  // The whole assembly's paths (subject "assembly"): the stages a record's
  // stage indexes, and why the flight is stale (null: current).
  subject?: string;
  stages?: { index: number; name: string; label: string }[];
  stale?: string | null;
  // One stage's part of the last assembly flight (subject a stage of a
  // flown assembly), in the stage's own frame, with the words naming it.
  part?: { stage: string; label: string; text: string };
}

export interface LiveStatement {
  run: string;
  done: number;
  total: number;
  since: number;
  batch: number;
  stored: boolean;
  j: number | null;
  k: number | null;
  fates: Record<string, number>;
  note: string;
  // What the Paths menu cannot offer these live paths, and why, in the
  // engine's words: a recorded channel; the density while no run is stored
  // (null when it can). Absent from an engine without it.
  disabled?: { channel: string | null; density: string | null };
}

// One 2-D view's path density (view.density): the log10 of each cell's
// ion-time (NaN where none: drawn clear) over the view's extent, its range
// and the engine's words.
export interface DensityView {
  level: Nd<Float32Array>;
  extent: [number, number, number, number];
  lo: number | null;
  hi: number | null;
  text: string;
  label: string;
  normalization: string;
}

export interface DensitySpecies {
  id: string;
  label: string;
  n_ions: number;
}

export interface DensityData {
  run: string;
  field_key: string;
  drawable: boolean;
  reason: string | null;
  views: Record<string, DensityView>;
  species: { chosen: string; label: string; choices: DensitySpecies[] } | null;
  weight: { id: string; label: string; unit: string; note: string } | null;
  scale: { kind: string; log: boolean; from_surface: boolean; text: string } | null;
  cell_note: string;
  status: string;
  // The end of every ion of the species, as view.paths ends sends it.
  ends: PathsData | null;
}

export interface ColorChannel {
  id: string;
  label: string;
  phrase: string;
  unit: string | null;
}

export interface ColorScale {
  kind: string;
  lo: number;
  hi: number;
  signed: boolean;
  text: string;
  channel: string;
  label: string;
  unit: string | null;
  n_missing: number;
  missing_color: ThemedColor;
}

export interface OneColorStatement {
  source: string;
  slot: number | null;
  color: Record<string, string>;
  contrast: Record<string, number>;
  warning: string | null;
  note: string;
}

export interface PathArrays {
  positions: Nd<Float32Array>;
  derived: Record<string, Nd<Float32Array>>;
  offsets: Nd<Int32Array>;
  series: Nd<Int16Array>;
  fate: Nd<Int16Array>;
  // Colored by a channel: its value at every record (absent otherwise).
  values?: Nd<Float32Array> | null;
  // Each path's ion number, and each record's time (units.t), for hover
  // and picking (absent from an engine without them).
  ion?: Nd<Int32Array> | null;
  times?: Nd<Float32Array> | null;
  // The whole assembly's paths: each record's stage (an index of
  // PathsMeta.stages; absent for a run).
  stage?: Nd<Int16Array> | null;
}

export interface PathsData extends PathsMeta {
  arrays: PathArrays | null;
}
