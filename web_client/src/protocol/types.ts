// Wire types of the ion_gym web protocol (version PROTOCOL_VERSION). The
// server's encoder is ion_gym.web.protocol; these mirror its envelopes and
// the shapes recorded in web_client/fixtures.

export const PROTOCOL_VERSION = 1;

export interface Hello {
  protocol: number;
  ion_gym: string;
  [key: string]: unknown;
}

// One property of a command's JSON schema (Registry.json_schema). The unit
// is "x-unit" only; "x-choices-from" names a deck.choices source (for a
// list, each item's); "description" is the help text.
export interface SchemaProperty {
  type?: string | string[];
  description?: string;
  default?: unknown;
  enum?: unknown[];
  items?: SchemaProperty;
  "x-unit"?: string;
  "x-choices-from"?: string;
  // The form the engine declares for showing the value ({base, steps}).
  "x-display"?: unknown;
  // The short name a front end shows for the argument.
  "x-label"?: string;
  // What an empty value means, short enough for a selector; the full
  // meaning is in the description.
  "x-empty"?: string;
  // A list's count, when it is fixed, and what each value is.
  minItems?: number;
  maxItems?: number;
  "x-parts"?: string[];
  // How a short form (Source's Simple) shows the argument; absent when it
  // is set only in the full form.
  "x-simple"?: unknown;
  // When the argument is read, and the reason a form dims it otherwise.
  "x-applies"?: unknown;
  // The short name shown while another argument holds a value:
  // {argument: {value: label}}.
  "x-label-when"?: unknown;
  // Each value of a fixed set with the short name a control shows for it.
  "x-choice-labels"?: unknown;
  // A list's written form: "ranges", inclusive [first, last] pairs typed
  // "0-99, 200-299".
  "x-list"?: string;
  // The deck.values derived value whose note a form shows with the field:
  // {command, derived}.
  "x-note-from"?: unknown;
}

export interface CommandSchema {
  type: "object";
  properties: Record<string, SchemaProperty>;
  required?: string[];
  additionalProperties?: boolean;
}

export interface CommandInfo {
  name: string;
  summary: string;
  doc: string;
  query: boolean;
  effect: boolean;
  destructive: boolean;
  job: boolean;
  edits_deck: boolean;
  // The first pipeline stage the command makes stale, if any.
  invalidates?: string | null;
  // A setting: a session setting (session.set_options) or the viewer's
  // preference profiles (prefs.*, also an effect: they write the
  // preferences file); run, not recorded.
  setting?: boolean;
  // The short texts of the table a client sets the command from: "section"
  // (what its rows are) and notes keyed by argument name; null when none.
  texts?: Record<string, string> | null;
  schema: CommandSchema;
}

// deck.choices: each source's values in the deck's order, or why it is empty.
export interface ChoiceSource {
  values: string[];
  why: string | null;
  // The masses source only: the active run's ion count of each value,
  // parallel to values.
  counts?: number[];
  // The deck_masses source only: each value as the engine names it ("m/z
  // 100 (100 Da, 1+)"), parallel to values.
  labels?: string[];
  // The masses source only: each value as the engine names it in each
  // label_mode ({"mass": ["100 Da, 1+"], "m/z": ["m/z 100 (1+)"]}).
  mode_labels?: Record<string, string[]>;
}
export type ChoiceSources = Record<string, ChoiceSource>;

// A log line from the server or the engine (the old status line).
export interface LogLine {
  text: string;
  level?: string;
  source?: string;
}

// An advisory: the deck's (deck.advisories, scope "deck") or a view's
// (view.scene's advisories, scope "view": where a slice is and what it
// found), with the engine's label for its kind and, for a view's, the view
// it is about (absent from an engine without them).
export interface Advisory {
  text: string;
  level?: string;
  scope?: string;
  label?: string;
  view?: string;
}

export interface Registry {
  commands: CommandInfo[];
}

export const STAGES = ["geometry", "raster", "solve", "weights", "fly", "analyze"] as const;
export type StageName = (typeof STAGES)[number];

export interface StageStatus {
  status: string;
  reason: string;
}

export interface Capabilities {
  coords: string;
  drive_groups: number;
  field_dims: number;
  gas: unknown;
  has_grids: boolean;
  has_volume: boolean;
  rf: boolean;
  route: string;
  stations: number;
  // Whether the deck states its ion source; while it does not, what the
  // source form shows and why fly.run refuses (the engine's words; absent
  // from an engine without them).
  source_set?: boolean;
  source_note?: string | null;
  // While it does not: what the source form's Apply does with nothing
  // changed (it sets the source as shown).
  source_apply?: string | null;
  fly_why?: string | null;
  [key: string]: unknown;
}

export interface JobProgress {
  done?: number;
  total?: number;
  elapsed_s?: number;
  [key: string]: unknown;
}

// A job record. In a `job` event only name, status and progress are sent;
// the record in a `job_end` envelope also has stop_reason, error ("Type:
// message" or null) and, when the job produced one, result.
export interface JobInfo {
  name: string;
  status: string;
  progress?: JobProgress;
  error?: string | null;
  result?: unknown;
  stop_reason?: string | null;
  [key: string]: unknown;
}

export interface EngineState {
  active: string | null;
  // Why no run is on display ("no run is stored"), in the engine's words;
  // null while one is (absent from an engine without it).
  active_why?: string | null;
  can_redo: boolean;
  can_undo: boolean;
  capabilities: Capabilities | null;
  deck: string | null;
  // Moves each time a command replaces the deck with another (a load, from
  // this client or any other of the session); never on an edit or an undo.
  deck_serial: number;
  history_length: number;
  job: JobInfo | null;
  pipeline: Partial<Record<string, StageStatus>>;
  runs: string[];
  // The deck the session started with (session.revert_launch goes back to
  // it); null when it started with none.
  launch?: { name: string | null; loaded_from: string | null } | null;
  // The session settings (session.set_options) and, while the memory log
  // runs, its latest reading (null otherwise).
  options?: SessionOptions | null;
  memory?: MemoryReading | null;
  // The open assembly (engine.assembly.summary), or null: its name, the
  // stage being edited, its stages, and the line under its name.
  assembly?: AssemblySummary | null;
  [key: string]: unknown;
}

export interface AssemblySummary {
  name: string;
  editing: string;
  stages: { name: string; born_here: boolean }[];
  birth: string | null;
  edited: boolean;
  line: string;
  // The last assembly flight's run name (null before any; absent from an
  // engine without it): the whole assembly's paths are read again when it
  // changes.
  flight?: string | null;
  // The View's Show (board R6_Assemblies): its words, the default and each
  // choice, the whole assembly then each stage (absent from an engine
  // without it).
  show?: { label: string; help: string; default: string; choices: { id: string; label: string }[] };
  // The whole assembly's Fly and Analyze (engine flight_pipeline), shown
  // in place of the stage's own while the whole assembly is what flies
  // (absent from an engine without it).
  pipeline?: { fly: StageStatus; analyze: StageStatus };
  // Why assembly.fly refuses before anything is built (the birth stage's
  // ion source is not set), in the engine's words; null when it does not.
  fly_why?: string | null;
}

// --- track D: diagnostics ---
// The session settings the Activity panel's header switches.
export interface SessionOptions {
  build_log: string;
  memory_log: string;
  memory_log_every_s: number;
}

// The memory log's latest reading, as the engine shows it (text) and says
// what it is (note).
export interface MemoryReading {
  rss_mb: number;
  label: string;
  at: string;
  fallback: boolean;
  text: string;
  note: string;
}

// session.diagnostics: the report as copied (text) and as data.
export interface DiagnosticsReport {
  text: string;
  data: unknown;
}

// session.about (board R25): what the About window shows, every word the
// engine's. A document as the summary names it: found, its line (file,
// lines, size, path); missing, why. Read with document, its text.
export interface AboutDocument {
  id: string;
  label: string;
  file: string;
  path: string;
  found: boolean;
  lines?: number;
  size_kb?: number;
  line?: string;
  why?: string;
  text?: string;
}

export interface AboutBlock {
  id: string;
  heading: string;
  paragraphs: string[];
}

export interface AboutLink {
  id: string;
  label: string;
  // the documents it opens: the first at once, the others as tabs
  documents: string[];
}

export interface AboutSummary {
  title: string;
  name: string;
  tagline: string;
  version_line: string;
  versions: Record<string, string>;
  blocks: AboutBlock[];
  documents: AboutDocument[];
  links: AboutLink[];
}

export interface OkEnvelope {
  ok: true;
  command: string;
  result: unknown;
  state?: EngineState;
  history_length?: number;
}

export interface RefusedEnvelope {
  ok: false;
  kind: "refused";
  command: string;
  message: string;
  // A refusal of one argument: its name, and the engine's words without the
  // command's name, shown under that argument's field.
  arg?: string;
  reason?: string;
}

export interface FailedEnvelope {
  ok: false;
  kind: "failed";
  command: string;
  type: string;
  message: string;
  // The engine's short traceback (the last frames); absent from a failure
  // below the engine.
  traceback?: string;
}

export type ErrorEnvelope = RefusedEnvelope | FailedEnvelope;
export type Envelope = OkEnvelope | ErrorEnvelope;

export interface JobSubmitted {
  ok: true;
  command: string;
  job: JobInfo;
}

export type JobEnvelope = JobSubmitted | ErrorEnvelope;

// The data of a `job_end` event: the envelope of the job's command, with the
// final job record and the engine state. A job that ended "done" or
// "stopped" is ok (a stopped flight keeps its result); one that raised is a
// refused or failed envelope whose job status is "failed".
export type JobEndEnvelope =
  | { ok: true; command: string; job: JobInfo; state: EngineState }
  | (RefusedEnvelope & { job: JobInfo; state: EngineState })
  | (FailedEnvelope & { job: JobInfo; state: EngineState });

export interface ScriptEntry {
  cmd: string;
  args: Record<string, unknown>;
  // a front end's word on what became of the command's result (a save sent
  // "to this computer: name (size)"); a replay reads only cmd and args
  note?: string;
  // GET /api/script only: each path argument that lies in a folder the
  // server knows, named from that folder as the engine names it
  // ("examples/einzel_round_r-z.json"), for the line on screen; args keep
  // the exact path. An argument not here is shown as sent.
  shown?: Record<string, string>;
}

export interface Script {
  script: ScriptEntry[];
}

export interface StopResult {
  stopped: boolean;
}

// The answer to POST /api/shutdown: ok (the server then exits; stopped_job
// names the job a forced quit stopped), or a refusal (409 while a job runs
// without force, 501 when no launcher started the server, 422 for a bad
// body) or a failure (500: a forced stop did not end the job in time).
export type ShutdownEnvelope = { ok: true; command: string; stopped_job: string | null } | ErrorEnvelope;

export type ServerEvent =
  | { event: "state"; data: EngineState }
  | { event: "job"; data: JobInfo }
  | { event: "job_end"; data: JobEndEnvelope }
  | { event: "history"; data: ScriptEntry }
  | { event: "array_ready"; data: { id: string; kind: string } }
  | { event: "log"; data: LogLine }
  | { event: "shutdown"; data: { text: string } };

export interface ExampleDeck {
  coords: string | null;
  // The engine's display name of the coordinates ("r-z", "x-y", "3-D").
  coords_label?: string | null;
  depth_mm: number | null;
  name: string;
  path: string;
  rel: string;
  summary: string;
  problem?: string;
  [key: string]: unknown;
}

export type ConnectionState = "connecting" | "open" | "closed" | "mock";
