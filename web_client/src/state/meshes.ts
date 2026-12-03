// I/O › Meshes (boards R15_STL_meshes, R15_STL_after): the meshes dropped
// for a new deck, as the mesh upload answered for each file, the settings
// typed for the deck they make, and what the engine was asked of them
// (deck.mesh_sizing, view.mesh_preview, deck.from_meshes). Every word a
// person reads about a mesh, a cost, a refusal or the deck made is the
// engine's; this module holds the rows and builds the arguments, and
// computes nothing about the meshes.

import { argsOmittingDefaults, defaultFormValue, fieldOf, type BuiltArgs, type FieldModel, type FormValue } from "../forms/schema";
import type { CommandInfo } from "../protocol/types";
import type { Raw } from "./deck";
import type { Tone } from "./files";

export const SIZING_COMMAND = "deck.mesh_sizing";
export const PREVIEW_COMMAND = "view.mesh_preview";
export const MAKE_COMMAND = "deck.from_meshes";

// The settings the form shows, from deck.from_meshes' schema, in its order
// on the board (the meshes and the electrode names come from the table).
export const MESH_FORM_FIELDS = ["name", "pitch_mm", "margin_mm", "solve_as"] as const;

// The deck key the View's tiles, cameras and cuts use while they draw the
// preview: never a deck's name (a name never holds a NUL).
export const MESH_PREVIEW_DECK = "\u0000meshes";

// The source a preview states when it draws the meshes as their files give
// them (view.mesh_preview show 'meshes'; the raster states "preview").
export const MESH_SOURCE = "meshes";

// One file as the mesh upload answered for it (POST /api/upload, the mesh
// form): staged by its content, or not read, with the parser's reason.
export interface MeshUploadRow {
  file: string;
  sha256: string | null;
  staged: boolean;
  faces: number | null;
  reason: string | null;
}

// The mesh upload's answer.
export interface MeshUpload {
  meshes: MeshUploadRow[];
  manifest: Record<string, string>;
  notes: string[];
}

// deck.mesh_sizing's answer: what the client lays out (the rest is kept as
// the engine sent it).
export interface MeshSizingRow {
  label: number;
  name: string;
  file: string;
  faces: number;
  extent_text: string;
}

export interface MeshSizing {
  meshes: MeshSizingRow[];
  deck_name: string;
  units_line: string;
  rows: { key: string; label: string; text: string }[];
  warnings: string[];
  // information beside the cost, each in the engine's tone (cost advice,
  // such as declaring a symmetry fold)
  notes: { text: string; tone: Tone }[];
  text: string;
  pitch_mm: number | null;
  cost: { est_range_s: number[] | null } | null;
}

// The deck made (deck.from_meshes): the engine's summary, shown at the top
// of Drives › Electrodes until the next edit (board R15_STL_after, decided
// a), with the deck and history it belongs to.
export interface MeshesMade {
  // null: the engine's answer carried no summary
  summary: string | null;
  deckSerial: number;
  historyLength: number;
}

export interface MeshDraft {
  // Every file dropped, by name: a file dropped again under a name already
  // here replaces its row (decided d).
  rows: MeshUploadRow[];
  // The files of the last drop that replaced a row of the same name.
  replaced: string[];
  // An upload in flight.
  reading: boolean;
  // The upload's refusal or failure, in the server's (or the transport's)
  // words; or the client's, for a file I/O › Meshes does not send.
  problem: string | null;
  // Electrode names typed in the table, by file (empty: the file's name),
  // and the settings as typed, by deck.from_meshes argument (form text; a
  // field not typed is absent and shows its default); and both as they
  // stood once typing paused: what the queries are asked with.
  names: Record<string, string>;
  form: Record<string, string>;
  settled: { names: Record<string, string>; form: Record<string, string> };
  // What the View's preview shows (view.mesh_preview's show).
  show: string;
  // deck.from_meshes refused, in the engine's words, for these arguments.
  refusal: { message: string; args: string } | null;
  making: boolean;
  // The arguments the deck loaded was made with (JSON), or null.
  made: string | null;
}

export function emptyDraft(): MeshDraft {
  return { rows: [], replaced: [], reading: false, problem: null, names: {}, form: {}, settled: { names: {}, form: {} }, show: "meshes", refusal: null, making: false, made: null };
}

// The settings fields, read from deck.from_meshes' schema (labels, units,
// defaults, choices, help and what is required are the engine's).
export function settingsFieldsOf(info: CommandInfo | undefined): FieldModel[] {
  const props = info?.schema.properties ?? {};
  const required = new Set(info?.schema.required ?? []);
  return MESH_FORM_FIELDS.flatMap((n) => (props[n] !== undefined ? [fieldOf(n, props[n], required.has(n))] : []));
}

// The form's values: what was typed over each field's default.
export function settingsValues(fields: FieldModel[], typed: Record<string, string>): Record<string, FormValue> {
  return Object.fromEntries(fields.map((f) => [f.name, typed[f.name] ?? defaultFormValue(f)]));
}

// The settings' arguments (defaults left out, the engine applies them) and
// each field that does not parse, with the reason. Each is parsed as
// optional: an empty pitch is no pitch to the queries, and Make waits for
// one.
export function parseSettings(info: CommandInfo | undefined, typed: Record<string, string>): BuiltArgs {
  const fields = settingsFieldsOf(info).map((f) => ({ ...f, required: false }));
  return argsOmittingDefaults(fields, settingsValues(fields, typed));
}

// Whether a file name is one I/O › Meshes sends to the mesh upload.
export function isMeshFile(name: string): boolean {
  return name.toLowerCase().endsWith(".stl");
}

// The rows after a drop: each answered file replaces the row of its name,
// or joins the table; the names it replaced.
export function mergeRows(rows: MeshUploadRow[], answered: MeshUploadRow[]): { rows: MeshUploadRow[]; replaced: string[] } {
  const replaced = answered.filter((a) => rows.some((r) => r.file === a.file)).map((a) => a.file);
  const kept = rows.filter((r) => !answered.some((a) => a.file === r.file));
  return { rows: [...kept, ...answered], replaced };
}

// The staged meshes as the engine takes them: {file name: sha256}.
export function manifestOf(rows: MeshUploadRow[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const r of rows) if (r.staged && r.sha256 !== null) out[r.file] = r.sha256;
  return out;
}

export function unreadRows(rows: MeshUploadRow[]): MeshUploadRow[] {
  return rows.filter((r) => !r.staged);
}

// The electrode names typed, as the engine takes them ({file: name}); null
// when none is typed (every electrode takes its file's name).
export function namesArg(rows: MeshUploadRow[], names: Record<string, string>): Record<string, string> | null {
  const staged = new Set(rows.filter((r) => r.staged).map((r) => r.file));
  const out: Record<string, string> = {};
  for (const [file, name] of Object.entries(names)) if (staged.has(file) && name.trim() !== "") out[file] = name.trim();
  return Object.keys(out).length > 0 ? out : null;
}

// The arguments every query and the command share: the staged meshes, the
// names typed, and the settings that parse (`settings`: the form's
// arguments, defaults left out, as parseSettings builds them from the
// schema). The deck name is deck.from_meshes' alone.
export function sharedArgs(rows: MeshUploadRow[], names: Record<string, string>, settings: Raw): Raw {
  const { name: _name, ...rest } = settings;
  const named = namesArg(rows, names);
  return { meshes: manifestOf(rows), ...(named !== null ? { names: named } : {}), ...rest };
}

// What view.mesh_preview is asked for, from the shared arguments, or null
// with no staged mesh: the meshes as their files give them need no pitch
// (the engine's own statement of show 'meshes'), so the pitch is sent only
// for the raster, which needs one.
export function previewArgsOf(shared: Raw, show: string): Raw | null {
  if (Object.keys(shared["meshes"] as Record<string, string>).length === 0) return null;
  const { pitch_mm: pitch, ...rest } = shared;
  if (show !== "meshes" && pitch !== undefined) return { ...rest, pitch_mm: pitch, show };
  return rest;
}

// The arguments the raster's refusal is read with while no pitch is set
// (the engine's reason Show › Raster is off).
export function rasterWithoutPitchArgs(shared: Raw): Raw {
  const { pitch_mm: _pitch, ...rest } = shared;
  return { ...rest, show: "raster" };
}
