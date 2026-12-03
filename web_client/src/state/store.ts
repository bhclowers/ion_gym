// The client's one store: a mirror of the engine (registry, state, history,
// job, the result of each result tab) and the view state (workspace and its
// section, the pane's tab, selection, preferences, layout). The engine is the only authority; this store holds what the
// engine said and what the user is looking at, nothing computed.

import { createStore, type StoreApi } from "zustand/vanilla";
import { TransportError, checkProtocol, type Transport } from "../protocol/transport";
import type {
  AboutDocument,
  AboutSummary,
  CommandInfo,
  ConnectionState,
  EngineState,
  Envelope,
  ErrorEnvelope,
  ExampleDeck,
  Hello,
  JobEndEnvelope,
  JobEnvelope,
  JobInfo,
  RefusedEnvelope,
  ScriptEntry,
  ServerEvent,
} from "../protocol/types";
import { deckViewOf, type DeckView, type Raw, type Selection } from "./deck";
import {
  LAYOUT_KEY,
  SHARED_LAYOUT,
  containerOf,
  defaultLayout,
  loadLayouts,
  type LayoutContainer,
  type LayoutRecord,
} from "./layout";
import { paletteOf } from "../theme/palettes";
import { withLabels, withRadial, withScheme } from "./commands";
import { PREFS_KEY, defaultPrefs, validatePrefs, type Prefs } from "./prefs";
import { readJson } from "./storage";
import { ACTIVATE_PROFILE, PROFILES, SAVE_DELAY_MS, SAVE_PROFILE, activeName, profilesOf, type ProfilesAnswer } from "./profiles";
import type { FormRefusal, FormValue } from "../forms/schema";
import { PE_COMMAND, PE_MAP_PATHS_DEFAULT, peCacheKey, type PeDrapeLook, type PeFigures } from "./peSurface";
import { TAB_SECTION, refusesInTab, resultTabOf, sectionTab, type PaneTab, type ResultTabId, type StoredResult } from "./results";
import { fieldArgsOf, fieldSettingsOf, sceneCutArgsOf, type FieldSettings } from "./fieldLayer";
import { cut3dArgsOf, cut3dOf, cutKeyOf, cutPatchOf, wholeCutArgsOf, type ViewCut3d, type ViewPick } from "./pick";
import { createViewLoader, menusOf, type DensityEntry, type FieldEntry, type PathsEntry, type SceneEntry } from "./viewData";
import type { LiveEntry } from "./livePaths";
import { WORKSPACES, paletteRoute, sectionOf, workspaceOf, type WorkspaceId } from "./workspaces";
import type { Cam2, ZoomEnd } from "../viewport/camera2d";
import type { Preset3d } from "../viewport/camera3d";
import { presetOfEngine } from "../viewport/layout";
import { colorsChoiceOf } from "../viewport/palette";
import type { ViewLayout } from "./prefs";
// --- track V: viewport extras ---
import { densityArgsOf, densityDrawn, drawOf, lineArgsOf, metalLookOf, metalOpacityOf, pathColorArgsOf, pathLookOf, radialArgsOf, type MetalLook, type PathLook } from "./pathLook";
import { PE_SHEET, colorChoicesOf, neutralArgsOf, pathPaletteId, schemeArgsOf } from "./colorChoices";
import { pickScopeOf, scopedPicksArgsOf, withPick, withoutChoiceScoped, type PickMemory, type PickValue, type ScopedPicks } from "./electrodePicks";
import { pathPaletteColors } from "./pathColors";
// --- end track V ---
// --- track D: diagnostics ---
import { clientLines, offlineReport, offlineWhyOf, type OfflineWhy } from "./diagnostics";
import type { BeamDraft } from "./beam";
import type { FolderChoice } from "./folders";
import { WHOLE_ASSEMBLY, drawsAssemblyFlight, pathsRunOf, pathsSubjectArgsOf, showOf, showsWhole, subjectArgsOf } from "./viewShow";
// --- track C: capture ---
import { CAPTURE_COMMAND, captureArgsOf } from "./capture";
import { effectiveMode } from "./appearance";
// --- end track C ---
import {
  MAKE_COMMAND,
  MESH_PREVIEW_DECK,
  emptyDraft,
  isMeshFile,
  manifestOf,
  mergeRows,
  parseSettings,
  previewArgsOf,
  sharedArgs,
  type MeshDraft,
  type MeshUpload,
  type MeshesMade,
} from "./meshes";

// The commands whose refusal shows in their own section (R6_Assemblies:
// I/O › Assembly shows why an assembly did not open), by command.
const SECTION_REFUSALS: Readonly<Record<string, { ws: WorkspaceId; section: string }>> = {
  "assembly.load": { ws: "load", section: "assembly" },
  "assembly.set_beam": { ws: "ions", section: "beam" },
};
const ASSEMBLY_LOAD = "assembly.load";

// The View tab's layers, each shown or hidden by the toolbar's Show group in
// every view, the 3-D view included (board R14: one Design toggle, on to
// start; `authored` is the Design overlay's key). Session memory, never
// stored: a layer set that still carries the old 3-D toggle (authored3d) is
// read for the keys here and the rest ignored.
// `solved` is Show's toggle while the views draw the declared shapes (Draw ›
// As designed): the solver's grid outlined over them, off to start; `authored`
// is its toggle under As solved, on to start; each kept on its own (board
// R19, decided d).
export interface ViewLayers {
  authored: boolean;
  solved: boolean;
  paths: boolean;
  marks: boolean;
}

export interface ErrorReport {
  kind: "refused" | "failed";
  command: string;
  // The exception type for a failure; null for a refusal.
  type: string | null;
  message: string;
  // Who produced the message: the engine (verbatim) or the client itself.
  origin: "engine" | "client" | "transport";
  // The engine's short traceback of a failure (track D); absent otherwise.
  traceback?: string;
}

export interface Outcome {
  command: string;
  status: string;
  text: string;
}

export interface ActiveCommand {
  name: string;
  prefill: Raw;
  // Changes whenever the form must start afresh.
  serial: number;
}

export type Panel = "palette" | "prefs" | "history" | "help" | "activity" | "advisories" | "cache" | "about";
// The places a control can open Preferences at.
export type PrefsFocus = "field-scales" | "ion-labels" | "thin-paths" | "electrode-colors";

// One line of the session's activity: the engine's and the server's log
// events, and the client's own notes on reads that failed.
export interface ActivityEntry {
  at: number;
  level: string;
  source: string;
  text: string;
}

// A query the panels read (deck.values, deck.choices, deck.advisories,
// drive.list_tw, ...), cached until the deck or the history changes.
export interface QueryEntry {
  // The deck epoch the entry was requested for.
  epoch: number;
  status: "loading" | "ok" | "error";
  result?: unknown;
  problem?: string;
}

export function queryKey(name: string, args: Raw): string {
  return `${name} ${JSON.stringify(args)}`;
}

export interface AppState {
  transport: Transport;
  connection: ConnectionState;
  hello: Hello | null;
  fatal: string | null;
  started: boolean;
  registry: CommandInfo[];
  state: EngineState | null;
  script: ScriptEntry[] | null;
  scriptProblem: string | null;
  deck: DeckView | null;
  deckProblem: string | null;
  examples: ExampleDeck[] | null;
  examplesProblem: string | null;
  job: JobInfo | null;
  // The latest result of each result tab; a new one replaces its tab's.
  results: Partial<Record<ResultTabId, StoredResult>>;
  // The analysis each result tab is waiting for, if any.
  pending: Partial<Record<ResultTabId, string>>;
  lastOutcome: Outcome | null;
  log: ActivityEntry | null;
  activity: ActivityEntry[];
  // Bumped whenever the deck or the history changes; queries re-read then.
  epoch: number;
  queries: Record<string, QueryEntry>;
  errors: ErrorReport[];
  confirm: { name: string; args: Raw } | null;
  notices: string[];
  // The quit confirmation, with the job that was running when it opened.
  quitConfirm: { job: string | null } | null;
  // Set once the server has quit: its own text (from the shutdown event)
  // and the job a forced quit stopped (from the answer).
  stopped: { text: string | null; stoppedJob: string | null } | null;
  // When the last engine state arrived, and when the connection closed or
  // the server stopped (client clock, ms; null: not yet, or open again):
  // the offline Copy diagnostics record says when it last heard.
  stateAt: number | null;
  connectionEndedAt: number | null;

  workspace: WorkspaceId;
  // The section chosen in each workspace; a workspace not listed shows its
  // first section.
  sections: Partial<Record<WorkspaceId, string>>;
  // The right-hand pane's chosen tab.
  paneTab: PaneTab;
  // The stored run the analyses read; "" for the active run.
  analysisRun: string;
  selection: Selection | null;
  activeCommand: ActiveCommand | null;
  // The control the palette sent a person to (goToCommand): the section
  // pane focuses the control that sends `command` once it is drawn.
  focusRequest: { ws: WorkspaceId; section: string; command: string; settings: boolean; serial: number } | null;
  prefs: Prefs;
  layoutBase: LayoutContainer;
  layouts: Record<string, LayoutRecord>;
  // The viewer's preference profiles as the engine last gave them (prefs.*;
  // the preferences and layout above are the active one's), or null before
  // they are read; and why they could not be read, if so (changes then apply
  // to this page only).
  profiles: ProfilesAnswer | null;
  profilesProblem: string | null;
  // Sends the active profile's pending save now, if one is waiting.
  flushProfile(): Promise<void>;
  // Runs a profile command from Preferences' profile picker (new, rename,
  // duplicate, delete, activate, export, import, reset): the pending save
  // first, then the command, as a dialog sends one. Its answer replaces the
  // profiles and, when it changed the active profile (or set the file
  // aside), applies that profile's preferences and layout at once. The
  // envelope comes back for the picker to show.
  profileCommand(name: string, args: Raw): Promise<Envelope>;
  // The view chosen by a tab, a click or a key (an engine view id); null
  // until one is chosen: the deck's primary view, or the preference's.
  activeView: string | null;
  open: Record<Panel, boolean>;
  // What the View tab draws (view.scene, view.paths), read when it shows.
  viewScene: SceneEntry | null;
  viewPaths: PathsEntry | null;
  // A running flight's live paths, joined batch by batch (board
  // R8_Live_paths), and the active run's density while the paths are
  // drawn as one (board R8_Density).
  viewLive: LiveEntry | null;
  viewDensity: DensityEntry | null;
  // The View tab's display state: none of it is sent to the engine.
  viewLayers: ViewLayers;
  viewStretch: boolean;
  // Each 2-D view's camera and each 3-D view's preset, by deck and view;
  // a view without one is fitted to the instrument.
  viewCams: Record<string, Cam2>;
  viewPresets: Record<string, Preset3d>;
  // Bumped by Fit: every view fits the instrument again.
  viewFitSerial: number;
  // The view maximized in each workspace (it fills the workspace below the
  // top bar; the parameters and the other views are hidden). Not saved.
  maximized: Partial<Record<WorkspaceId, string>>;
  // The PE surface section's settings as chosen (form values over the
  // schema's defaults; session memory), and the key of the request whose
  // answer the PE surface tab holds (peCacheKey).
  peForm: Record<string, FormValue>;
  peKey: string | null;
  // The arguments of the PE surface the tab shows (its Export CSV asks
  // physics.pe_surface again with them and csv); null: none shown.
  peArgs: Raw | null;
  // The arguments a result tab's analysis was last asked with (the Hotspots
  // tab's Capture asks analysis.hotspots again with them and a frame); null
  // when the tab holds none.
  analysisArgs(tab: ResultTabId): Raw | null;
  // The PE result's map or landscape maximized or minimized (null: side by
  // side). Not saved.
  peFigures: PeFigures;
  // The Map's Paths toggle: the drape drawn on the map. Not saved.
  peMapPaths: boolean;
  // The Landscape's sheet opacity (one of the engine's steps). Not saved.
  peOpacity: number;
  // The PE result's Paths menu (board R22 part C): the drape's one color on
  // the Map and the Landscape (over the engine's defaults) and its halo.
  // Session memory, never saved in the deck.
  peDrape: Partial<PeDrapeLook>;
  setPeDrape(patch: Partial<PeDrapeLook>): void;
  // The field layer chosen in each workspace's Field menu (over the
  // engine's defaults), the cuts moved by the section steppers by deck
  // (axis: mm), and the layer as read (view.field). Not saved.
  viewField: Partial<Record<WorkspaceId, Partial<FieldSettings>>>;
  viewCuts: Record<string, Record<string, number>>;
  viewFieldEntry: FieldEntry | null;
  // What is picked in the views besides an electrode, and each deck's 3-D
  // cut (boards R8 Hover and picking, R8 Capped cuts). Not saved.
  viewPick: ViewPick | null;
  setViewPick(pick: ViewPick | null): void;
  // Pick ion (the view toolbar): while on, a click on a path in a view
  // picks that ion and [ and ] step; off (the default), a click on a path
  // acts as a click on empty space. Session memory: kept across deck
  // loads, never saved. Turning it off clears an ion pick.
  viewPickMode: boolean;
  setViewPickMode(on: boolean): void;
  // The end of the zoom range the last zoom in a view was held at (board
  // R16_View_small_things, Q1): the status line says so until a zoom that
  // is not held, or a fit. Not saved.
  viewZoomHeld: ZoomEnd;
  setViewZoomHeld(end: ZoomEnd): void;
  viewCut3d: Record<string, ViewCut3d>;
  setViewCut3d(patch: Partial<ViewCut3d>): void;
  // The one save dialog (board R6 Files), open on what it saves; null: shut.
  saveDialog: SaveTarget | null;
  // The last folder chosen in each save dialog, by the dialog's key
  // (SaveTarget's `what`, or "cache" for Field cache › Export selected…;
  // board R21 Q6): it joins that dialog's Folder select and is where
  // Browse… opens. Session memory: a reload forgets it.
  saveFolders: Record<string, FolderChoice>;
  setSaveFolder(dialog: string, folder: FolderChoice): void;
  // I/O › Files' Folder filter: null for every allowed folder, else one
  // allowed folder or a folder inside one (board R21 Q8); Show in Files
  // sets it to the saved file's folder. Session memory.
  filesFolder: FolderChoice | null;
  setFilesFolder(folder: FolderChoice | null): void;
  // The import picker (board R11 Deck files): drive.import_groups opens it
  // in place of its form; and the last import's answer in the engine's
  // words, shown in Drives › RF groups.
  importPicker: boolean;
  closeImportPicker(): void;
  driveImport: DriveImport | null;
  setDriveImport(d: DriveImport | null): void;
  // The confirmation before File › Revert to the launch deck.
  revertConfirm: boolean;
  // The Deck JSON tab's text as edited; null: the loaded deck's own text.
  jsonText: string | null;
  // Fly › Flight's option: each Fly drops the stored runs first (session
  // memory, off to start).
  flyReplaceRuns: boolean;
  // The Stats result's "Statistics for" (R10 Stats stations): the
  // where-table shown, the bounding planes or the declared stations.
  // Session memory, Planes to start; switching sends no request.
  statsFor: "planes" | "stations";
  setStatsFor(view: "planes" | "stations"): void;
  // --- assemblies (R6_Assemblies, R7_Beam) ---
  // What flies (Fly › Flight): the whole assembly or the stage being
  // edited alone; the top bar's Fly flies what it says.
  flyScope: "all" | "one";
  setFlyScope(scope: "all" | "one"): void;
  // A line of this client's own for the Activity panel (and so for Copy
  // diagnostics): a measurement the engine never sees, such as a slow view
  // frame.
  clientNote(level: "info" | "warning", text: string): void;
  // Fly: assembly.fly for the whole assembly, else fly.run.
  runFly(): void;
  // A command's refusal shown in its own section (assembly.load in I/O ›
  // Assembly), by command, until it next succeeds.
  sectionRefusals: Record<string, ErrorReport>;
  // Ions › Beam's form while it is edited or fitted (shared with the Beam
  // tab, which draws its declaration), or null: the engine's own.
  beamDraft: BeamDraft | null;
  setBeamDraft(draft: BeamDraft | null): void;
  // View › Show (R6_Assemblies): the whole assembly or a stage, chosen in
  // the View's toolbar and applied at once; null: the engine's default.
  // Session memory, never sent but as each view request's subject.
  viewShow: string | null;
  setViewShow(show: string): void;
  // The subject every view request carries for Show ({} on a deck, or for
  // the stage being edited), and the run whose paths the views draw.
  subjectArgs(): Raw;
  pathsRun(): string | null;
  // The subject view.paths and view.ion carry (the stage being edited is
  // named while its part of the assembly flight is drawn), and whether the
  // paths are the last assembly flight's (whole, or a stage's part).
  pathsSubjectArgs(): Raw;
  drawsAssemblyFlight(): boolean;

  start(): Promise<void>;
  shutdown(): void;
  command(name: string): CommandInfo | undefined;
  // Runs a command from a section's form or control (an inspector): its
  // answer fills its result tab and opens it (an analysis's tab, else
  // Result; a deck edit's answer is kept without opening it), a refusal
  // shows there or in the error dialog. A dialog never calls this: it sends
  // with send or submit and shows the answer itself (CHARTER_ui 2a,
  // housekeeping dialogs). With refusalToForm, a refusal (of the command, or
  // of a job at its submission) is not reported: it is returned, for the
  // form to show under the field it names or at its foot; a failure is
  // reported as always. Otherwise it returns null.
  run(name: string, args: Raw, opts?: { confirmed?: boolean; refusalToForm?: boolean }): Promise<FormRefusal | null>;
  confirmRun(): void;
  cancelConfirm(): void;
  stopJob(): Promise<void>;
  requestQuit(): void;
  cancelQuit(): void;
  confirmQuit(): Promise<void>;
  upload(files: File[]): Promise<void>;
  refreshDeck(): Promise<void>;
  refreshScript(): Promise<void>;
  refreshExamples(): Promise<void>;
  // Reads a query for the current epoch unless already read or in flight.
  // A failed read is logged as a warning, except an engine refusal asked
  // for on purpose (`refusalIsAnswer`: its words are the answer, shown
  // where it is read, as Show › Raster's disabled reason).
  ensureQuery(name: string, args: Raw, opts?: { refusalIsAnswer?: boolean }): Promise<void>;
  dismissError(): void;
  dismissNotice(index: number): void;
  setWorkspace(ws: WorkspaceId): void;
  // A workspace key (its top-bar tab, its key 1 to 7, the palette's Go to):
  // the workspace with its parameters shown, its maximized view restored
  // and a folded parameter column unfolded, also when it is the workspace
  // already shown.
  openWorkspace(ws: WorkspaceId): void;
  setSection(ws: WorkspaceId, section: string): void;
  setPaneTab(tab: PaneTab): void;
  setAnalysisRun(run: string): void;
  select(sel: Selection | null): void;
  openCommand(name: string, prefill?: Raw): void;
  // The palette's choice (paletteRoute): the section with the command's
  // control, focusing it; the dialog that holds it; else its form.
  goToCommand(name: string): void;
  clearFocusRequest(serial: number): void;
  closeCommand(): void;
  setPrefs(patch: Partial<Prefs>): void;
  layoutKey(): string;
  layout(): LayoutRecord;
  updateLayout(patch: Partial<LayoutRecord>): void;
  resetLayout(): void;
  setActiveView(v: string): void;
  // The workspace's view layout: the user's choice, else the engine's
  // default for the deck kind, else the record's.
  viewLayout(): ViewLayout;
  setViewLayout(l: ViewLayout): void;
  setViewLayer(layer: keyof ViewLayers, on: boolean): void;
  setViewStretch(on: boolean): void;
  setViewCams(cams: Record<string, Cam2 | null>): void;
  setViewPreset(key: string, preset: Preset3d): void;
  fitViews(): void;
  // The view maximized in this workspace, if the deck draws it; else null.
  maximizedView(): string | null;
  // Maximizes a drawn view in this workspace, or restores (null).
  setMaximized(view: string | null): void;
  setOpen(panel: Panel, open: boolean): void;
  // The field layer settings in force in this workspace (null: the engine
  // has no field layer), and a change to them (no request by itself).
  fieldSettings(): FieldSettings | null;
  setViewField(patch: Partial<FieldSettings>): void;
  // Moves a cut (deck axis, mm) for the loaded deck, or under View › Show ›
  // Whole assembly the whole assembly's world plane (world axis, mm).
  setViewCut(axis: string, atMm: number): void;
  // The key the cuts are kept under: what View › Show draws (pick.ts
  // cutKeyOf).
  cutKey(): string;
  // What view.scene and view.field are asked for, as things stand.
  sceneArgs(): Raw;
  fieldArgs(): Raw | null;
  // What view.density is asked for beyond the run and scheme; null when the
  // paths are not drawn as a density.
  densityArgs(): Raw | null;
  // Reads the scene and the active run's paths for the engine state as it
  // stands, unless already read (or reading) for it.
  ensureView(): Promise<void>;
  setPeForm(patch: Record<string, FormValue>): void;
  setPeFigures(figures: PeFigures): void;
  setPeMapPaths(on: boolean): void;
  setPeOpacity(opacity: number): void;
  // Computes the PE surface, or, when the tab holds the answer to the same
  // request in the same engine state, opens the tab on it.
  computePe(args: Raw): Promise<void>;
  // Sends a command for a surface that shows its own answer (every dialog:
  // the save dialog, the field cache, the import and folder pickers; and
  // the JSON and Grid sections): the state it carries is applied, nothing
  // else, so neither the workspace nor the right pane moves and no result
  // tab is filled; the engine records it in History as any command. A
  // refusal, or a failure below the engine (as a failed envelope), comes
  // back to the caller, which shows it; nothing else reports it.
  send(name: string, args: Raw): Promise<Envelope>;
  // send for a job (a dialog's long step, the cache purges): submitted as
  // run submits one, the store's job record following it (the top bar's
  // readout, Stop, the job's end, whose result fills its tab without
  // opening it); the submission's refusal comes back to the caller.
  submit(name: string, args: Raw): Promise<JobEnvelope>;
  // Reads a query again now (Rescan), whatever the epoch.
  rereadQuery(name: string, args: Raw): Promise<void>;
  openSave(target: SaveTarget): void;
  closeSave(): void;
  requestRevert(): void;
  cancelRevert(): void;
  confirmRevert(): Promise<void>;
  setJsonText(text: string | null): void;
  setFlyReplaceRuns(on: boolean): void;
  // What Fly sends: fly.run's arguments under the Flight options.
  flyArgs(): Raw;

  // --- track V: viewport extras ---
  // The Paths and Metal menus' settings chosen in each workspace, over the
  // theme's defaults (board R7 Viewport extras; session memory, never
  // saved in the deck), the settings in force, and what view.paths is
  // asked for beyond the scheme (the color settings only).
  viewPathLook: Partial<Record<WorkspaceId, Partial<PathLook>>>;
  viewMetal: Partial<Record<WorkspaceId, Partial<MetalLook>>>;
  // The colors picked for the electrodes' legend entries in each workspace
  // (board R22 part B; electrodePicks.ts), per stage on an assembly (one
  // memory shared by the whole assembly and Show › that stage, R23 Q5):
  // cleared by a new deck.
  viewPicks: Partial<Record<WorkspaceId, ScopedPicks>>;
  // The picks held for what Show draws (a stage, or the deck), or for the
  // stage an entry of the whole assembly names.
  picksOf(stage?: string | null): PickMemory | undefined;
  // Sets (or with null removes) one entry's pick in this workspace (an
  // entry of the whole assembly names its stage); Reset colors drops one
  // Colors choice's picks (on the whole assembly, every stage's).
  setPick(choice: string, key: string, pick: PickValue | null, stage?: string | null): void;
  resetPicks(choice: string): void;
  // The View's informational notes hidden in each workspace, {key: text}
  // (R23 Q12-Q13): a note stays hidden while its text is the same; cleared
  // by a new deck. A slice's words are not a note: they are view advisories
  // (PI ruling 2026-11-29).
  viewNotesHidden: Partial<Record<WorkspaceId, Record<string, string>>>;
  hideNote(key: string, text: string): void;
  // What view.scene and view.capture are asked for the electrodes' colors:
  // the viewer's neutral per theme and DC voltage scale and fill set
  // (Preferences) and this workspace's picks, each left out at its default.
  electrodeColorArgs(): Raw;
  pathLook(): PathLook;
  setPathLook(patch: Partial<PathLook>): void;
  resetPathLook(): void;
  // The Metal and Colors menus' settings in force in this workspace.
  metalLook(): MetalLook;
  setMetalLook(patch: Partial<MetalLook>): void;
  pathArgs(): Raw;
  // The radial choice every request that places a path carries (view.scene,
  // view.field, view.paths, view.density, view.probe, view.ion): {} on a
  // deck whose scene offers none, or at the engine's default.
  radialArgs(): Raw;
  // --- end track V ---
  // --- track F: field colors ---
  // Where Preferences opens when a control links to it (the Field menu's
  // Change… opens it at the field scales, Plot's and Impact's "Preferences
  // › Numbers" at Name species by, the 3-D view's thin-paths note at Thin
  // 3-D paths above); null: its first section.
  prefsFocus: PrefsFocus | null;
  // Opens Preferences at a place (null: as it opens by itself).
  openPrefsAt(focus: PrefsFocus | null): void;
  // --- track D: diagnostics ---
  // The Copy diagnostics report (board R7 Diagnostics), shown before it is
  // copied; null while shut.
  diagnostics: DiagnosticsView | null;
  // Opens the report and reads it (session.diagnostics) with the client's
  // own lines; from the error dialog, that error is closed and, when the
  // engine never saw it, added to those lines.
  openDiagnostics(fromError?: ErrorReport): Promise<void>;
  closeDiagnostics(): void;
  // --- About (board R25) ---
  // session.about's summary: asked when the About window first opens and
  // kept for the session (it cannot change while the server runs); asked
  // again only after a failed read. null: never asked.
  about: AboutRead<AboutSummary> | null;
  // A document's text by id (session.about with document): asked once,
  // when its link or tab is first followed; a refusal (a missing file) is
  // the answer, shown in the text's place.
  aboutDocs: Record<string, AboutRead<AboutDocument>>;
  readAbout(): Promise<void>;
  readAboutDocument(id: string): Promise<void>;
  // Sets a session setting (session.set_options: the build log, the memory
  // log); its answer's note goes to the status bar, a refusal to the error
  // dialog.
  setOptions(args: Raw): Promise<void>;
  // --- track C: capture ---
  // The Capture button: true while view.capture draws.
  capturing: boolean;
  // Captures the views on screen (view.capture, state/capture.ts): the
  // engine's note goes to the status bar and Activity, a refusal to the
  // error dialog, and the browser downloads the file it wrote.
  captureViews(views: string[]): Promise<void>;
  // --- end track C ---

  // --- I/O › Meshes (boards R15_STL_meshes, R15_STL_after) ---
  // The meshes dropped for a new deck and the settings typed (session
  // memory; Clear empties it), and the last deck made from meshes.
  meshes: MeshDraft;
  meshesMade: MeshesMade | null;
  // Sends .stl files to the mesh upload; each answered file joins the
  // table or replaces the row of its name.
  addMeshFiles(files: File[]): Promise<void>;
  setMeshName(file: string, name: string): void;
  // A typed setting (form text by argument); the queries follow once
  // typing pauses.
  setMeshForm(patch: Record<string, string>): void;
  setMeshShow(show: string): void;
  // One file out of the table (read or not), with its typed name; the
  // queries follow the files left. The last one out empties the section,
  // as Clear does.
  removeMeshFile(file: string): void;
  clearMeshes(): void;
  // deck.from_meshes with the settings as typed: refused, its words under
  // the form (the preview kept); made, the workspace moves to Drives ›
  // Electrodes with the engine's summary.
  makeDeckFromMeshes(): Promise<void>;
  // The settings as the queries are asked them (settled), or as typed.
  meshSettings(typed?: boolean): { args: Raw; errors: Record<string, string> };
  // What the queries of the meshes share (meshes, names, settings).
  meshArgs(): Raw;
  // What deck.from_meshes is sent: the shared arguments as typed and the
  // deck name.
  meshMakeArgs(): Raw;
  // The last deck made from meshes is the one loaded, unedited.
  meshesMadeNow(): boolean;
  // ... and it was made from the meshes and settings the section holds.
  meshesMadeHere(): boolean;
  // What the View draws in place of the loaded deck (view.mesh_preview),
  // or null: only while I/O › Meshes is shown, holds staged meshes, and
  // its deck is not yet made.
  meshPreviewArgs(): Raw | null;
}

// --- track D: diagnostics ---
export interface DiagnosticsView {
  status: "loading" | "ok" | "error";
  text: string | null;
  problem: string | null;
  // Set when the engine could not be asked and the text is this client's
  // own record (board R11 Offline palette note): why.
  offline?: OfflineWhy | null;
}

// --- About (board R25) ---
// One read of session.about: loading, its answer, or the engine's words
// (problem) when it refused or could not be asked.
export interface AboutRead<T> {
  status: "loading" | "ok" | "error";
  result: T | null;
  problem: string | null;
}

// What the save dialog saves: the deck, the Deck JSON tab's text (deck.save
// text, with the check's line), the solved field, a stored run as its
// trajectory file, or a run's export.
export type SaveTarget =
  | { what: "deck" }
  | { what: "deckText"; text: string; note: string }
  | { what: "field" }
  | { what: "run"; run: string | null }
  | { what: "export"; run: string | null }
  | { what: "assembly" };

// The last drive.import_groups answer: the engine's one-line summary and
// the refusals the deck met then, with the deck (deck_serial) and history
// they belong to.
export interface DriveImport {
  summary: string;
  refusals: string[];
  deckSerial: number;
  historyLength: number;
}

// The command whose form is the import picker.
export const IMPORT_GROUPS = "drive.import_groups";

export type AppStore = StoreApi<AppState>;

const RUNNING = new Set(["running", "queued", "pending", "submitted"]);

// The commands that replace the deck (an upload answers as deck.load_json).
const DECK_LOADS = new Set(["deck.load", "deck.load_json"]);

// A new deck is the engine's to say: the state's deck_serial moves when a
// command replaces the deck with another (Load, a file, an example or the
// JSON text, an assembly, a saved field opened with its own deck, the launch
// deck again), whichever client of the session ran it; an edit, its Undo or
// Redo, selecting another stage of the loaded assembly, and loading a field
// or a run into the loaded deck do not move it. It clears the result tabs
// below, every tab that holds a result computed from the deck or assembly
// it replaces: the analyses, the PE surface, and the assembly's handoff and
// beam phase. The Result tab, the last command's answer, is kept.
const CLEARED_BY_NEW_DECK: readonly ResultTabId[] = ["plot", "stats", "thermal", "hotspots", "impact", "pe", "handoff", "beam"];
const clearedByNewDeck = (command: string) => CLEARED_BY_NEW_DECK.includes(resultTabOf(command));
// The tabs that belong to an open assembly, cleared when it closes.
const ASSEMBLY_TABS: readonly ResultTabId[] = ["handoff", "beam"];

// The flight job, whose end refreshes the statistics.
const FLIGHT = "fly.run";

// I/O › Meshes, and how long its settings wait after typing before the
// sizing and the preview are asked again (as Solve › Grid's sizing).
export const MESHES_SECTION = "meshes";
export const MESH_SETTLE_MS = 400;

export function isJobRunning(job: JobInfo | null): boolean {
  return job !== null && RUNNING.has(job.status);
}

// Why the engine refuses a flight before anything is built, in its words
// (a deck whose ion source is not set): fly.run's from the deck's
// capabilities, assembly.fly's from the assembly summary; null when it
// does not refuse, or an engine without the field.
export function flyRefusalOf(state: EngineState | null, command: string): string | null {
  if (state === null) return null;
  const why = command === "assembly.fly" ? state.assembly?.fly_why : state.capabilities?.fly_why;
  return typeof why === "string" ? why : null;
}

function formRefusalOf(env: RefusedEnvelope): FormRefusal {
  const arg = typeof env.arg === "string" && env.arg !== "" ? env.arg : null;
  return { message: env.message, arg, reason: arg !== null && typeof env.reason === "string" ? env.reason : null };
}

function errorOfEnvelope(env: ErrorEnvelope): ErrorReport {
  return {
    kind: env.kind,
    command: env.command,
    type: env.kind === "failed" ? env.type : null,
    message: env.message,
    origin: env.kind === "failed" && env.type === "MockTransport" ? "transport" : "engine",
    ...(env.kind === "failed" && env.traceback ? { traceback: env.traceback } : {}),
  };
}

function errorOfThrown(command: string, e: unknown): ErrorReport {
  if (e instanceof TransportError) {
    return { kind: "failed", command, type: e.status === null ? e.name : `HTTP ${e.status}`, message: e.message, origin: "transport" };
  }
  const type = e instanceof Error ? e.name : typeof e;
  return { kind: "failed", command, type, message: e instanceof Error ? e.message : String(e), origin: "client" };
}

function okText(env: Extract<Envelope, { ok: true }>): string {
  const r = env.result;
  if (typeof r === "object" && r !== null && !Array.isArray(r)) {
    const keys = Object.keys(r);
    return keys.length === 0 ? "done" : `done: ${keys.slice(0, 4).join(", ")}${keys.length > 4 ? ", ..." : ""}`;
  }
  return `done: ${JSON.stringify(r)}`;
}

// The preferences this browser kept before they moved to the engine's
// profiles (browser storage, per origin), read once at construction: what
// the client starts on until the engine answers, and what it carries into
// the engine's profile when the engine has no preferences file yet. Storage
// is no longer written.
function loadPrefs(notices: string[]): { prefs: Prefs; kept: boolean } {
  const read = readJson(PREFS_KEY);
  if (!read.ok) {
    notices.push(`Preferences: ${read.problem}. The defaults apply.`);
    return { prefs: defaultPrefs(), kept: false };
  }
  if (read.value === null) return { prefs: defaultPrefs(), kept: false };
  const v = validatePrefs(read.value);
  if (!v.ok) {
    notices.push(`This browser's saved preferences were not used: ${v.problem}. The defaults apply.`);
    return { prefs: defaultPrefs(), kept: false };
  }
  (v.value.retired ?? []).forEach((r) => notices.push(`This browser's saved preferences: ${r}.`));
  return { prefs: v.value.value, kept: true };
}

// The workspaces a layout record may be kept for.
const LAYOUT_KEYS = [...WORKSPACES, SHARED_LAYOUT];

export function createAppStore(transport: Transport): AppStore {
  const notices: string[] = [];
  const local = loadPrefs(notices);
  const prefs = local.prefs;
  const freshLayout = () => defaultLayout(prefs.inspector, prefs.viewLayout);
  const read = readJson(LAYOUT_KEY);
  if (!read.ok) notices.push(`Layout: ${read.problem}. The default layout applies.`);
  const loaded = loadLayouts(read.ok ? read.value : null, LAYOUT_KEYS, freshLayout);
  notices.push(...loaded.problems);
  // what this browser kept, to carry into the engine's first profile
  const keptLocally = local.kept || (read.ok && read.value !== null && loaded.problems.length === 0);
  let unsubscribe: (() => void) | null = null;
  let serial = 0;
  let scriptInFlight = false;
  let generation = 0;
  let jobEnds = 0;
  // Each analysis tab's last answered request, so a palette change can ask
  // for the drawn result again in the new scheme; and the palette change
  // an answer belongs to (a newer change supersedes it).
  const analysisRequests: Partial<Record<ResultTabId, { command: string; args: Raw }>> = {};
  let recolorSerial = 0;
  let meshTimer: ReturnType<typeof setTimeout> | null = null;
  // The active profile's save waiting to be sent, and whether saves go to
  // the engine at all: only once its profiles were read and its file can be
  // used, so a save never replaces a profile the client has not read.
  let saveTimer: ReturnType<typeof setTimeout> | null = null;
  let saving = false;

  return createStore<AppState>()((set, get) => {
    const notice = (text: string) => {
      if (!get().notices.includes(text)) set({ notices: [...get().notices, text] });
    };
    const report = (r: ErrorReport) => set({ errors: [...get().errors, r] });

    // Sends the preferences and the layout, whole, to the active profile; a
    // refusal or a failure is a notice, and the change stays on this page.
    const saveProfile = async () => {
      if (!saving) return;
      const args = { prefs: get().prefs, layout: containerOf(get().layoutBase, get().layouts) };
      let problem: string | null = null;
      try {
        const env = await transport.command(SAVE_PROFILE, args);
        if (!env.ok) problem = env.message;
      } catch (e) {
        problem = errorOfThrown(SAVE_PROFILE, e).message;
      }
      if (problem !== null) notice(`Preferences: ${problem}. The change applies to this page only.`);
    };
    const scheduleSave = () => {
      if (!saving) return;
      if (saveTimer !== null) clearTimeout(saveTimer);
      saveTimer = setTimeout(() => {
        saveTimer = null;
        void saveProfile();
      }, SAVE_DELAY_MS);
    };
    // What a change of preferences asks of the engine again: the drawn
    // analyses in a new palette or path palette, the views in a new way of
    // naming species; and a new single-view choice drops the chosen view.
    const prefsEffects = (before: Prefs, next: Prefs) => {
      if (next.palette !== before.palette) void recolorAnalyses();
      // the path palette colors the PE surface's drape (asked again)
      else if (next.pathPalette !== before.pathPalette) void recolorAnalyses();
      // Name species by: the drawn analyses and views are asked again in
      // the new mode (reads of stored runs; board R10_Ion_labels, Q6)
      if (next.ionLabels !== before.ionLabels) {
        void recolorAnalyses();
        void get().ensureView();
      }
      if (next.singleView !== before.singleView) set({ activeView: null });
    };

    // A profile's records applied: its preferences (the defaults when it
    // holds none; refused by name and the defaults when this client does
    // not read them) and its layout, at once. A record of an older version
    // is migrated and saved back in this version.
    const applyProfileRecords = (a: ProfilesAnswer, effects: boolean) => {
      const before = get().prefs;
      let next = defaultPrefs();
      let migrated = false;
      if (a.prefs !== null) {
        const v = validatePrefs(a.prefs);
        if (v.ok) {
          next = v.value.value;
          // a retired electrode scheme is said once: the record is saved
          // back without it
          (v.value.retired ?? []).forEach((r) => notice(`Profile ${activeName(a)}: ${r}.`));
          migrated = v.value.migratedFrom !== null || v.value.retired !== undefined;
        } else {
          notice(`The preferences of profile ${activeName(a)} were not used: ${v.problem}. The defaults apply.`);
        }
      }
      const lay = loadLayouts(a.layout, LAYOUT_KEYS, () => defaultLayout(next.inspector, next.viewLayout));
      lay.problems.forEach((p) => notice(`Profile ${activeName(a)}: ${p}`));
      set({ prefs: next, layoutBase: lay.container, layouts: lay.records });
      // before the shell has started nothing is drawn to ask for again
      if (effects) prefsEffects(before, next);
      if (migrated) scheduleSave();
    };

    // The engine's profiles, or why they could not be read.
    const readProfiles = async (): Promise<{ ok: true; value: ProfilesAnswer } | { ok: false; problem: string }> => {
      try {
        const env = await transport.command(PROFILES, {});
        return env.ok ? profilesOf(env.result) : { ok: false, problem: env.message };
      } catch (e) {
        return { ok: false, problem: errorOfThrown(PROFILES, e).message };
      }
    };

    // The engine's profiles as an answer gives them. A file that cannot be
    // used is a notice in the engine's words, the defaults apply and nothing
    // is saved until it is set aside (Preferences › Profile). With no
    // preferences file yet, what this page has is kept: at start, this
    // browser's records (carried into the engine's profile once: `carry`
    // saves them at once, and the engine is the source from then on) or the
    // defaults, saved with the first change. Otherwise the active profile's
    // records are applied when `apply` (at start, and when the active
    // profile changed).
    const adoptProfiles = async (a: ProfilesAnswer, opts: { carry: boolean; apply: boolean; effects: boolean }) => {
      set({ profiles: a, profilesProblem: null });
      if (a.problem !== null) {
        saving = false;
        notice(`Preferences: ${a.problem}. The defaults apply, and changes apply to this page only until the file is set aside (Preferences › Profile).`);
        applyProfileRecords({ ...a, prefs: null, layout: null }, opts.effects);
        return;
      }
      saving = true;
      if (!a.found) {
        if (opts.carry) await saveProfile();
        return;
      }
      if (opts.apply) applyProfileRecords(a, opts.effects);
    };

    // The end of a job: its final record, the state after it, and, when it
    // raised, its envelope reported once (the record's error string repeats
    // the envelope's message and is not reported again).
    const applyJobEnd = (env: JobEndEnvelope) => {
      jobEnds += 1;
      const job = env.job;
      set({ job });
      if (!env.ok) report(errorOfEnvelope(env));
      const why = job.stop_reason ? ` (${job.stop_reason})` : "";
      const text = env.ok ? `job ${job.status}${why}` : `job ${job.status}${why}: ${env.message}`;
      set({ lastOutcome: { command: env.command, status: job.status, text } });
      // The state first: a new deck it names clears the tabs before the
      // job's result fills its own. A job's result fills its tab without
      // switching to it: the user may be watching the views while it runs.
      applyState(env.state);
      if (job.result !== undefined && job.result !== null) storeResult(env.command, job.result, false);
      // Every flight that ends done refreshes the Stats tab.
      if (env.ok && env.command === FLIGHT && job.status === "done") void statsAfterFlight();
      // the stored run replaces the flight's live paths once its paths are
      // read (board R8_Live_paths)
      if (env.command === FLIGHT) void get().ensureView();
    };

    // A result goes to its own tab, replacing what that tab held; the pane
    // switches to it when asked to.
    const storeResult = (command: string, result: unknown, show: boolean) => {
      const tab = resultTabOf(command);
      set({ results: { ...get().results, [tab]: { command, result } } });
      if (show) set({ paneTab: tab });
    };

    // A new deck that loaded, from any front end (charter 3): the tabs it
    // clears go back to their empty text, and are not asked for again in a
    // new palette; Compute PE surface asks the engine again; Ions › Beam's
    // draft belonged to the deck before, so the form reads the engine's
    // beam afresh; the views' cut positions belonged to it too, so the new
    // deck starts at the engine's cuts, even under the same name (board
    // R16_Cut_reclamp Q4, ruled). The Cut menu's plane and side are view
    // settings (session memory, charter 2a) and stay. The colors picked for
    // its electrodes' legend entries were the deck's too (board R22, Q9),
    // and so were the View notes hidden (a new deck's notes are new texts).
    const clearForNewDeck = () => {
      const results = { ...get().results };
      for (const tab of CLEARED_BY_NEW_DECK) {
        delete results[tab];
        delete analysisRequests[tab];
      }
      set({ results, peKey: null, peArgs: null, beamDraft: null, viewCuts: {}, viewPicks: {}, viewNotesHidden: {} });
    };

    // The assembly closed (the state says no assembly is open where one
    // was; board R16_Assembly_close, Q1 ruled B): what this client held for
    // it goes, its Handoff and Beam entries and the Beam draft; the stage
    // deck stays loaded, so its own results stay. The Handoff's table is
    // the engine's (assembly.show) whenever an assembly is open.
    const clearForClosedAssembly = () => {
      const results = { ...get().results };
      for (const tab of ASSEMBLY_TABS) {
        delete results[tab];
        delete analysisRequests[tab];
      }
      set({ results, beamDraft: null });
    };

    // The deck this client knows is loaded (the state's deck_serial); null
    // before the first state.
    const deckSerial = () => get().state?.deck_serial ?? null;
    // An answer for a tab a new deck clears, asked while another deck was
    // loaded: that deck was replaced (by this client or another) before the
    // answer came, so it is not shown, and the Activity says why.
    const answerIsLate = (command: string, sent: number | null): boolean => {
      if (!clearedByNewDeck(command) || deckSerial() === sent) return false;
      const text = "answered for the deck since replaced; not shown";
      addActivity("info", "client", `${command} ${text}`);
      // the status bar still waiting on it says so too (a newer outcome stays)
      const last = get().lastOutcome;
      if (last?.command === command && last.status === "sent") set({ lastOutcome: { command, status: "dropped", text } });
      return true;
    };

    // An analysis that was refused or failed: its tab shows the reason, in
    // place of what it held, and opens when asked to.
    const storeRefusal = (r: ErrorReport, show: boolean) => {
      const tab = resultTabOf(r.command);
      set({ results: { ...get().results, [tab]: { command: r.command, refusal: { kind: r.kind, type: r.type, message: r.message } } } });
      if (show) set({ paneTab: tab });
    };

    // A refused or failed command: an analysis shows the reason in its own
    // tab; any other command opens the error dialog.
    const reportCommand = (r: ErrorReport) => {
      const home = SECTION_REFUSALS[r.command];
      if (home !== undefined && r.kind === "refused") {
        // shown where its result would be, in the engine's words
        set({ sectionRefusals: { ...get().sectionRefusals, [r.command]: r }, workspace: home.ws });
        get().setSection(home.ws, home.section);
      } else if (refusesInTab(r.command)) storeRefusal(r, true);
      else report(r);
    };

    // An analysis in flight: its tab says it is running until the answer comes.
    const setPending = (command: string, on: boolean) => {
      const tab = resultTabOf(command);
      const next = { ...get().pending };
      if (on) next[tab] = command;
      else delete next[tab];
      set({ pending: next });
    };

    // The color scheme a command is asked in: the PE surface's drape takes
    // the path palette, as paths by mass do in the views (board
    // R11_PE_map_drape, Q2); every other analysis the plot palette's.
    // The Radial choice of one workspace's views (each workspace keeps its
    // own path look): the menu of the loaded deck's scene only (a scene
    // still held for the deck before offers nothing).
    const radialIn = (ws: WorkspaceId): Raw => {
      const s = get();
      const entry = s.viewScene;
      const menu = entry !== null && entry.deck === (s.state?.deck ?? null) ? (entry.scene?.path_radial ?? null) : null;
      return radialArgsOf(pathLookOf(s.viewPathLook[ws], pathPaletteColors(colorChoicesOf(s.prefs), "light")[0] ?? ""), menu);
    };

    const schemeFor = (command: string): string =>
      command === PE_COMMAND ? pathPaletteId(colorChoicesOf(get().prefs)) : paletteOf(get().prefs.palette).scheme;

    // A palette, path palette, Name species by or Radial change: every drawn
    // analysis result whose command takes a color scheme, a label mode or
    // the radial choice (the hot-spot map) is asked for again in its scheme,
    // the new mode and the views' Radial choice (the engine owns the
    // colors and the names; board R10_Ion_labels, question 6), into its tab
    // without switching to it. An answer is dropped when a newer change or a
    // new run of that analysis came after it.
    const recolorAnalyses = async () => {
      const serial = ++recolorSerial;
      const labels = get().prefs.ionLabels;
      const recolor = async (tab: ResultTabId) => {
        const req = analysisRequests[tab];
        const held = get().results[tab];
        if (req === undefined || held?.command !== req.command || held.result === undefined) return;
        const info = get().command(req.command);
        // the hot-spot map lies as Analyze's views draw the paths (its form
        // and its tab are Analyze's)
        const radial = radialIn("analyze")["radial"] as string | undefined;
        const args = withRadial(info, withLabels(info, withScheme(info, req.args, schemeFor(req.command)), labels), radial);
        if (JSON.stringify(args) === JSON.stringify(req.args)) return;
        const current = () => serial === recolorSerial && analysisRequests[tab] === req;
        setPending(req.command, true);
        try {
          const env = await transport.command(req.command, args);
          if (!current()) return;
          if (env.ok) {
            analysisRequests[tab] = { command: req.command, args };
            storeResult(req.command, env.result, false);
            // Compute with these settings shows this answer again
            if (req.command === PE_COMMAND) set({ peKey: peCacheKey(args, get().state) });
          } else storeRefusal(errorOfEnvelope(env), false);
        } catch (e) {
          if (current()) storeRefusal(errorOfThrown(req.command, e), false);
        } finally {
          setPending(req.command, false);
        }
      };
      await Promise.all((Object.keys(analysisRequests) as ResultTabId[]).map(recolor));
    };

    // The statistics of the flight that just ended, into the Stats tab
    // without switching to it. A refusal shows in that tab and the activity.
    const statsAfterFlight = async () => {
      const name = "analysis.stats";
      if (get().command(name) === undefined) {
        addActivity("warning", "client", `${name} is not in the engine's registry; the Stats tab is not refreshed after the flight`);
        return;
      }
      setPending(name, true);
      // the species named as Name species by says; kept, so a change of it
      // asks again
      const args = withLabels(get().command(name), {}, get().prefs.ionLabels);
      const sent = deckSerial();
      try {
        const env = await transport.command(name, args);
        if (answerIsLate(name, sent)) return;
        if (!env.ok) {
          storeRefusal(errorOfEnvelope(env), false);
          addActivity("warning", "client", `${name} after the flight: ${env.message}`);
          return;
        }
        if (env.state !== undefined) applyState(env.state);
        analysisRequests[resultTabOf(name)] = { command: name, args };
        storeResult(name, env.result, false);
        addActivity("info", "client", "stats updated after the flight");
      } catch (e) {
        if (answerIsLate(name, sent)) return;
        const r = errorOfThrown(name, e);
        storeRefusal(r, false);
        readFailed(`${name} after the flight`, r.message);
      } finally {
        setPending(name, false);
      }
    };

    // A line for the Activity panel and the status bar.
    const addActivity = (level: string, source: string, text: string) => {
      const entry: ActivityEntry = { at: Date.now(), level, source, text };
      set({ log: entry, activity: [...get().activity, entry] });
    };
    // A background read that failed: shown where it was needed and in the
    // activity (a command the user ran reports through the error dialog).
    const readFailed = (what: string, message: string) => addActivity("warning", "client", `${what} could not be read: ${message}`);

    // One session.about read (board R25): its answer, or the engine's words
    // (a refusal, or why it could not be asked). Shown in the About window,
    // where the answer would be.
    const askAbout = async (args: Raw): Promise<{ ok: true; result: unknown } | { ok: false; problem: string }> => {
      try {
        const env = await transport.command("session.about", args);
        return env.ok ? { ok: true, result: env.result } : { ok: false, problem: env.message };
      } catch (e) {
        return { ok: false, problem: errorOfThrown("session.about", e).message };
      }
    };

    // I/O › Meshes: a change to its draft; and the settings the queries are
    // asked with, once typing has paused (MESH_SETTLE_MS), then the View.
    const patchMeshes = (patch: Partial<MeshDraft>) => set({ meshes: { ...get().meshes, ...patch } });
    const settleMeshes = () => {
      if (meshTimer !== null) clearTimeout(meshTimer);
      meshTimer = setTimeout(() => {
        meshTimer = null;
        patchMeshes({ settled: { names: get().meshes.names, form: get().meshes.form } });
        void get().ensureView();
      }, MESH_SETTLE_MS);
    };

    const viewLoader = createViewLoader({
      transport,
      getState: get,
      setView: (patch) => set(patch),
      readFailed,
    });

    const applyState = (next: EngineState) => {
      const prev = get().state;
      // a new deck, loaded by this client or another of the session
      if (prev !== null && prev.deck_serial !== next.deck_serial) clearForNewDeck();
      else if (prev != null && prev.assembly != null && next.assembly == null) clearForClosedAssembly();
      set({ state: next, stateAt: Date.now() });
      if (next.job !== null && next.job !== undefined) set({ job: next.job });
      const deckChanged = prev === null || prev.deck !== next.deck || prev.history_length !== next.history_length;
      if (!deckChanged) return;
      set({ epoch: get().epoch + 1 });
      if (next.deck === null) set({ deck: null, deckProblem: null, selection: null });
      else void get().refreshDeck();
      void get().refreshScript();
    };

    // The server has quit (this tab's Quit, or another client's): the event
    // stream closes for good and nothing further is sent.
    const markStopped = (patch: { text?: string; stoppedJob?: string | null }) => {
      const before = get().stopped ?? { text: null, stoppedJob: null };
      set({ stopped: { ...before, ...patch }, quitConfirm: null, connection: "closed", connectionEndedAt: get().connectionEndedAt ?? Date.now() });
      unsubscribe?.();
      unsubscribe = null;
    };

    const onEvent = (ev: ServerEvent) => {
      switch (ev.event) {
        case "state":
          applyState(ev.data);
          return;
        case "job":
          // progress only: name, status, progress; a flight's progress may
          // bring a batch of live paths (board R8_Live_paths)
          set({ job: ev.data });
          void viewLoader.ensureLive();
          return;
        case "job_end":
          applyJobEnd(ev.data);
          return;
        case "history":
          void get().refreshScript();
          return;
        case "log":
          addActivity(ev.data.level ?? "info", ev.data.source ?? "server", ev.data.text);
          return;
        case "shutdown":
          markStopped({ text: ev.data.text });
          return;
        case "array_ready":
          addActivity("info", "server", `array ${ev.data.id} ready (${ev.data.kind})`);
          return;
        default: {
          const unknown = ev as { event: string };
          addActivity("warning", "client", `event "${unknown.event}" is not one this client reads`);
        }
      }
    };

    // A job submitted (run, submit): the submission's envelope; when it was
    // taken, the store's job record follows it. A short job can end before
    // its submission is answered; its job_end then already holds the final
    // record.
    const submitJob = async (name: string, args: Raw): Promise<JobEnvelope> => {
      const endsBefore = jobEnds;
      const env = await transport.job(name, args);
      if (env.ok && jobEnds === endsBefore) set({ job: env.job, lastOutcome: { command: name, status: env.job.status, text: `job ${env.job.status}` } });
      return env;
    };

    const handleEnvelope = (env: Envelope) => {
      if (!env.ok) {
        reportCommand(errorOfEnvelope(env));
        set({ lastOutcome: { command: env.command, status: env.kind, text: env.message } });
        return;
      }
      set({ lastOutcome: { command: env.command, status: "ok", text: okText(env) } });
      // The state first: a new deck it names clears the tabs before this
      // answer fills its own. A deck edit's answer is kept but does not take
      // the pane from the views; a query's or an analysis's answer opens its
      // tab.
      const loads = DECK_LOADS.has(env.command);
      if (env.state !== undefined) applyState(env.state);
      storeResult(env.command, env.result, !loads && get().command(env.command)?.edits_deck !== true);
      // A deck that loaded opens in Drives with the views; a failed load
      // stays put.
      if (loads) set({ workspace: "drives", paneTab: "view" });
      // An assembly that opened lands in I/O › Assembly (R6_Assemblies),
      // with its beam's form read afresh.
      if (env.command === ASSEMBLY_LOAD) {
        const rest = { ...get().sectionRefusals };
        delete rest[ASSEMBLY_LOAD];
        set({ sectionRefusals: rest, workspace: "load", paneTab: "view", beamDraft: null });
        get().setSection("load", "assembly");
      }
      // An applied beam is the engine's again: the form reads it afresh, and
      // the Beam tab draws the new packet (R7_Beam B6).
      if (env.command === "assembly.set_beam") {
        const rest = { ...get().sectionRefusals };
        delete rest["assembly.set_beam"];
        set({ beamDraft: null, sectionRefusals: rest, paneTab: "beam" });
      }
    };

    return {
      transport,
      connection: "connecting",
      hello: null,
      fatal: null,
      started: false,
      registry: [],
      state: null,
      script: null,
      scriptProblem: null,
      deck: null,
      deckProblem: null,
      examples: null,
      examplesProblem: null,
      job: null,
      results: {},
      pending: {},
      lastOutcome: null,
      log: null,
      activity: [],
      // --- track C: capture ---
      capturing: false,
      // --- end track C ---
      epoch: 0,
      queries: {},
      errors: [],
      confirm: null,
      notices,
      quitConfirm: null,
      stopped: null,
      stateAt: null,
      connectionEndedAt: null,

      workspace: "load",
      sections: {},
      paneTab: "view",
      analysisRun: "",
      selection: null,
      activeCommand: null,
      focusRequest: null,
prefs,
      layoutBase: loaded.container,
      layouts: loaded.records,
      profiles: null,
      profilesProblem: null,
      activeView: null,
      open: { palette: false, prefs: false, history: false, help: false, activity: false, advisories: false, cache: false, about: false },
      viewScene: null,
      viewPaths: null,
      viewLive: null,
      viewDensity: null,
      viewLayers: { authored: true, solved: false, paths: true, marks: true },
      viewStretch: false,
      viewCams: {},
      viewPresets: {},
      viewFitSerial: 0,
      maximized: {},
      peForm: {},
      peKey: null,
      peArgs: null,
      peFigures: null,
      peMapPaths: PE_MAP_PATHS_DEFAULT,
      peOpacity: PE_SHEET.opacity.default,
      peDrape: {},
      viewField: {},
      viewCuts: {},
      viewFieldEntry: null,
      viewPick: null,
      viewPickMode: false,
      viewZoomHeld: null,
      viewCut3d: {},
      saveDialog: null,
      saveFolders: {},
      filesFolder: null,
      importPicker: false,
      driveImport: null,
      revertConfirm: false,
      jsonText: null,
      flyReplaceRuns: false,
      statsFor: "planes",
      flyScope: "all",
      sectionRefusals: {},
      beamDraft: null,
      viewShow: null,
      // --- track D: diagnostics ---
      diagnostics: null,

      // --- track F: field colors ---
      prefsFocus: null,
      openPrefsAt(focus) {
        set({ prefsFocus: focus, open: { ...get().open, prefs: true } });
      },

      // A start superseded by shutdown (a remount) ends without subscribing.
      async start() {
        const gen = ++generation;
        try {
          const hello = await checkProtocol(transport);
          const registry = await transport.registry();
          const state = await transport.state();
          const profiles = await readProfiles();
          if (gen !== generation) return;
          // the active profile first, so the shell starts in its look
          if (profiles.ok) await adoptProfiles(profiles.value, { carry: keptLocally, apply: true, effects: false });
          else {
            set({ profilesProblem: profiles.problem });
            notice(`Preferences: the engine's profiles could not be read (${profiles.problem}). Changes apply to this page only.`);
          }
          if (gen !== generation) return;
          set({ hello, registry: registry.commands, started: true, workspace: state.deck === null ? "load" : "drives" });
          unsubscribe = transport.events({
            onEvent,
            onConnection: (connection) =>
              set({ connection, connectionEndedAt: connection === "closed" ? (get().connectionEndedAt ?? Date.now()) : connection === "open" ? null : get().connectionEndedAt }),
            onReconnect: () => {
              void transport.state().then(applyState, (e: unknown) => report(errorOfThrown("state", e)));
              void get().refreshScript();
            },
          });
          applyState(state);
        } catch (e) {
          if (gen !== generation) return;
          set({ fatal: e instanceof Error ? e.message : String(e), connection: "closed", connectionEndedAt: Date.now() });
        }
      },

      shutdown() {
        generation += 1;
        unsubscribe?.();
        unsubscribe = null;
      },

      command(name) {
        return get().registry.find((c) => c.name === name);
      },

      async run(name, args, opts = {}) {
        if (get().stopped !== null) return null;
        const info = get().command(name);
        if (info === undefined) {
          report({ kind: "refused", command: name, type: null, message: `${name} is not in the engine's command registry`, origin: "client" });
          return null;
        }
        if (info.destructive && opts.confirmed !== true) {
          set({ confirm: { name, args } });
          return null;
        }
        set({ lastOutcome: { command: name, status: "sent", text: "waiting for the engine" } });
        // A refusal the form shows itself: the status line says it, and
        // nothing opens the error dialog or another pane.
        // An analysis's refusal keeps its result tab, and a refusal with its
        // own section (an assembly's load, its beam) keeps that section
        // (CHARTER_ui 3), whichever form sent them.
        const formShows = opts.refusalToForm === true && !refusesInTab(name) && SECTION_REFUSALS[name] === undefined;
        const toForm = (env: Envelope | JobEnvelope): FormRefusal | null => {
          if (!formShows || env.ok || env.kind !== "refused") return null;
          set({ lastOutcome: { command: env.command, status: env.kind, text: env.message } });
          return formRefusalOf(env);
        };
        try {
          if (info.job) {
            const env = await submitJob(name, args);
            const mine = toForm(env);
            if (mine !== null) return mine;
            if (!env.ok) handleEnvelope(env);
          } else {
            // An analysis opens its tab at once, saying it is running.
            const analysis = refusesInTab(name);
            if (analysis) {
              setPending(name, true);
              set({ paneTab: resultTabOf(name) });
            }
            // the deck it is asked of: an answer that comes after a new deck
            // is dropped (answerIsLate)
            const sent = deckSerial();
            try {
              const env = await transport.command(name, args);
              if (answerIsLate(name, sent)) return null;
              const mine = toForm(env);
              if (mine !== null) return mine;
              handleEnvelope(env);
              if (analysis && env.ok) analysisRequests[resultTabOf(name)] = { command: name, args };
              // the PE surface's Export CSV asks again with these
              if (name === PE_COMMAND) set({ peArgs: env.ok ? args : null });
            } catch (e) {
              if (answerIsLate(name, sent)) return null;
              throw e;
            } finally {
              if (analysis) setPending(name, false);
            }
          }
        } catch (e) {
          const r = errorOfThrown(name, e);
          reportCommand(r);
          set({ lastOutcome: { command: name, status: "failed", text: r.message } });
        }
        return null;
      },

      confirmRun() {
        const c = get().confirm;
        set({ confirm: null });
        if (c !== null) void get().run(c.name, c.args, { confirmed: true });
      },

      cancelConfirm() {
        const c = get().confirm;
        set({ confirm: null });
        if (c !== null) set({ lastOutcome: { command: c.name, status: "canceled", text: "not run: canceled at the confirmation" } });
      },

      async stopJob() {
        try {
          const r = await transport.stopJob();
          set({ lastOutcome: { command: "stop", status: r.stopped ? "ok" : "nothing to stop", text: r.stopped ? "stop requested" : "the engine had no job running" } });
        } catch (e) {
          report(errorOfThrown("stop", e));
        }
      },

      requestQuit() {
        const job = get().job;
        set({ quitConfirm: { job: isJobRunning(job) && job !== null ? job.name : null } });
      },

      cancelQuit() {
        set({ quitConfirm: null });
      },

      // Force is sent only when the dialog named a running job; a job that
      // started after it opened gets the server's refusal, not a retry.
      async confirmQuit() {
        const q = get().quitConfirm;
        set({ quitConfirm: null });
        if (q === null || get().stopped !== null) return;
        try {
          const env = await transport.shutdown(q.job !== null);
          if (!env.ok) {
            report(errorOfEnvelope(env));
            set({ lastOutcome: { command: "shutdown", status: env.kind, text: env.message } });
            return;
          }
          markStopped({ stoppedJob: env.stopped_job });
        } catch (e) {
          report(errorOfThrown("shutdown", e));
        }
      },

      async upload(files) {
        // .stl files with no deck make a new deck: I/O › Meshes reads them
        // (board R15_STL_meshes), in place of a refusal
        if (files.length > 0 && files.every((f) => isMeshFile(f.name))) {
          set({ workspace: "load" });
          get().setSection("load", MESHES_SECTION);
          await get().addMeshFiles(files);
          return;
        }
        const decks = files.filter((f) => f.name.toLowerCase().endsWith(".json"));
        const others = files.filter((f) => !f.name.toLowerCase().endsWith(".json") && !f.name.toLowerCase().endsWith(".stl"));
        if (decks.length !== 1 || others.length > 0) {
          const names = files.map((f) => f.name).join(", ") || "none";
          report({
            kind: "refused",
            command: "upload",
            type: null,
            message: `an upload is one deck .json plus its .stl meshes; chosen: ${names}`,
            origin: "client",
          });
          return;
        }
        set({ lastOutcome: { command: "upload", status: "sent", text: `uploading ${files.length} file(s)` } });
        try {
          handleEnvelope(await transport.upload(files));
        } catch (e) {
          report(errorOfThrown("upload", e));
        }
      },

      async refreshDeck() {
        if (get().state?.deck === null || get().state === null) {
          set({ deck: null, deckProblem: null });
          return;
        }
        try {
          const env = await transport.command("deck.show", {});
          if (!env.ok) {
            set({ deckProblem: env.message });
            readFailed("The deck (deck.show)", env.message);
            return;
          }
          const deck = deckViewOf(env.result);
          set({ deck, deckProblem: deck === null ? "deck.show returned no deck value" : null });
        } catch (e) {
          const r = errorOfThrown("deck.show", e);
          set({ deckProblem: r.message });
          readFailed("The deck (deck.show)", r.message);
        }
      },

      async ensureQuery(name, args, opts) {
        const key = queryKey(name, args);
        const epoch = get().epoch;
        const have = get().queries[key];
        if (have !== undefined && have.epoch === epoch) return;
        const keep = have?.status === "ok" ? { result: have.result } : {};
        set({ queries: { ...get().queries, [key]: { epoch, status: "loading", ...keep } } });
        let entry: QueryEntry;
        let refused = false;
        try {
          const env = await transport.command(name, args);
          refused = !env.ok && env.kind === "refused";
          entry = env.ok ? { epoch, status: "ok", result: env.result } : { epoch, status: "error", problem: env.message };
        } catch (e) {
          entry = { epoch, status: "error", problem: errorOfThrown(name, e).message };
        }
        // A newer request for this key (a later epoch) wins.
        if (get().queries[key]?.epoch !== epoch) return;
        set({ queries: { ...get().queries, [key]: entry } });
        if (entry.status === "error" && !(refused && opts?.refusalIsAnswer === true)) readFailed(name, entry.problem ?? "");
      },

      async refreshScript() {
        if (scriptInFlight) return;
        scriptInFlight = true;
        try {
          const s = await transport.script();
          set({ script: s.script, scriptProblem: null });
        } catch (e) {
          set({ scriptProblem: errorOfThrown("script", e).message });
        } finally {
          scriptInFlight = false;
        }
      },

      async refreshExamples() {
        try {
          const env = await transport.command("deck.examples", {});
          if (!env.ok) {
            set({ examplesProblem: env.message });
            readFailed("The example list (deck.examples)", env.message);
            return;
          }
          const decks = (env.result as { decks?: unknown } | null)?.decks;
          if (!Array.isArray(decks)) {
            set({ examples: null, examplesProblem: "deck.examples returned no list of decks" });
            return;
          }
          set({ examples: decks as ExampleDeck[], examplesProblem: null });
        } catch (e) {
          const r = errorOfThrown("deck.examples", e);
          set({ examplesProblem: r.message });
          readFailed("The example list (deck.examples)", r.message);
        }
      },

      dismissError() {
        set({ errors: get().errors.slice(1) });
      },

      dismissNotice(index) {
        set({ notices: get().notices.filter((_, i) => i !== index) });
      },

      setWorkspace(workspace) {
        set({ workspace });
      },

      // A maximized view hides the whole parameter column, section tabs
      // included, and is kept per workspace, so the workspace keys are the
      // way back to the controls.
      openWorkspace(workspace) {
        set({ workspace });
        get().setMaximized(null);
        const lay = get().layout();
        if (lay.collapsed.panel) get().updateLayout({ collapsed: { ...lay.collapsed, panel: false } });
      },

      // A section with a result tab of its own opens that tab (R5_Readouts).
      setSection(ws, section) {
        set({ sections: { ...get().sections, [ws]: section } });
        const tab = sectionTab(ws, section);
        if (tab !== null && ws === get().workspace) set({ paneTab: tab });
        // Leaving I/O › JSON leaves its editor tab for the views (R6_Files)
        else if (tab === null && get().paneTab === "json") set({ paneTab: "view" });
      },

      // A section's own result tab selects that section in its workspace.
      setPaneTab(paneTab) {
        set({ paneTab });
        const owner = paneTab === "view" ? undefined : TAB_SECTION[paneTab];
        if (owner !== undefined && owner.ws === get().workspace) set({ sections: { ...get().sections, [owner.ws]: owner.section } });
      },

      setAnalysisRun(analysisRun) {
        set({ analysisRun });
      },

      select(selection) {
        set({ selection });
      },

      openCommand(name, prefill = {}) {
        serial += 1;
        // drive.import_groups with no file chosen: the import picker in
        // place of its form (board R11 Deck files)
        const picker = name === IMPORT_GROUPS && prefill["path"] === undefined;
        set(picker ? { activeCommand: null, importPicker: true } : { activeCommand: { name, prefill, serial } });
        const ws = workspaceOf(name);
        if (ws !== null && ws !== get().workspace) set({ workspace: ws });
        // The form opens in the section that lists the command, when one does.
        const section = sectionOf(get().workspace, name);
        if (section !== null) get().setSection(get().workspace, section);
        const lay = get().layout();
        if (lay.collapsed.panel) get().updateLayout({ collapsed: { ...lay.collapsed, panel: false } });
      },

      goToCommand(name) {
        const route = paletteRoute(name);
        if (route.kind === "form") {
          get().openCommand(name);
          return;
        }
        // a profile command: Preferences, where the profile picker sends it
        if (route.kind === "prefs") {
          get().setOpen("prefs", true);
          return;
        }
        if (route.ws !== get().workspace) set({ workspace: route.ws });
        if (route.kind === "dialog") {
          get().setOpen(route.dialog, true);
          return;
        }
        get().setSection(route.ws, route.section.id);
        const lay = get().layout();
        if (lay.collapsed.panel) get().updateLayout({ collapsed: { ...lay.collapsed, panel: false } });
        serial += 1;
        set({ focusRequest: { ws: route.ws, section: route.section.id, command: route.control, settings: route.settings, serial } });
      },

      clearFocusRequest(at) {
        if (get().focusRequest?.serial === at) set({ focusRequest: null });
      },

      closeCommand() {
        set({ activeCommand: null });
      },

      setPrefs(patch) {
        const before = get().prefs;
        const next: Prefs = { ...before, ...patch };
        // Switching layout memory carries the layout in use across, so the
        // screen does not jump.
        if (patch.perWorkspaceLayout !== undefined && patch.perWorkspaceLayout !== before.perWorkspaceLayout) {
          const current = get().layout();
          const key = patch.perWorkspaceLayout ? get().workspace : SHARED_LAYOUT;
          set({ layouts: { ...get().layouts, [key]: current } });
        }
        set({ prefs: next });
        scheduleSave();
        prefsEffects(before, next);
        const lay: Partial<LayoutRecord> = {};
        if (patch.inspector !== undefined && patch.inspector !== before.inspector) lay.panel = patch.inspector;
        // A layout chosen here is the user's choice, as from the toolbar.
        if (patch.viewLayout !== undefined) {
          lay.viewLayout = patch.viewLayout;
          lay.viewLayoutChosen = true;
        }
        if (Object.keys(lay).length > 0) get().updateLayout(lay);
      },

      layoutKey() {
        return get().prefs.perWorkspaceLayout ? get().workspace : SHARED_LAYOUT;
      },

      layout() {
        const s = get();
        return s.layouts[s.layoutKey()] ?? defaultLayout(s.prefs.inspector, s.prefs.viewLayout);
      },

      updateLayout(patch) {
        const key = get().layoutKey();
        const next = { ...get().layout(), ...patch };
        set({ layouts: { ...get().layouts, [key]: next } });
        scheduleSave();
      },

      resetLayout() {
        set({ layouts: {}, layoutBase: { version: 1, workspaces: {} } });
        scheduleSave();
      },

      async flushProfile() {
        if (saveTimer === null) return;
        clearTimeout(saveTimer);
        saveTimer = null;
        await saveProfile();
      },

      async profileCommand(name, args) {
        await get().flushProfile();
        const before = get().profiles;
        const env = await get().send(name, args);
        if (!env.ok) return env;
        const read = profilesOf(env.result);
        if (!read.ok) {
          set({ profilesProblem: read.problem });
          return env;
        }
        const a = read.value;
        // the profile in force changed (a switch, a new one, a copy, an
        // import, a delete of the active one), or a file set aside: its
        // records apply at once; a rename or an export keeps the page
        const switched = before === null || before.active !== a.active || before.problem !== null || name === ACTIVATE_PROFILE;
        // a file set aside: what this page has starts the new file
        await adoptProfiles(a, { carry: before?.problem != null, apply: switched, effects: true });
        return env;
      },

      setActiveView(activeView) {
        set({ activeView });
        if (get().prefs["lastView"] !== activeView) get().setPrefs({ lastView: activeView });
      },

      viewLayout() {
        const rec = get().layout();
        if (rec.viewLayoutChosen === true) return rec.viewLayout;
        return presetOfEngine(get().viewScene?.scene?.default_layout) ?? rec.viewLayout;
      },

      // A layout button also restores a maximized view.
      setViewLayout(viewLayout) {
        get().setMaximized(null);
        get().updateLayout({ viewLayout, viewLayoutChosen: true });
      },

      maximizedView() {
        const s = get();
        const id = s.maximized[s.workspace];
        if (id === undefined || s.paneTab !== "view") return null;
        return s.viewScene?.scene?.views.some((v) => v.id === id && v.enabled) === true ? id : null;
      },

      setMaximized(view) {
        const ws = get().workspace;
        const next = { ...get().maximized };
        if (view === null) delete next[ws];
        else next[ws] = view;
        set({ maximized: next });
      },

      setViewLayer(layer, on) {
        set({ viewLayers: { ...get().viewLayers, [layer]: on } });
      },

      // Stretch applies to the axial views: their cameras fit again.
      setViewStretch(viewStretch) {
        const deck = get().meshPreviewArgs() !== null ? MESH_PREVIEW_DECK : (get().state?.deck ?? "");
        const axial = (get().viewScene?.scene?.views ?? []).filter((v) => v.h_axis?.axial === true || v.v_axis?.axial === true).map((v) => `${deck}|${v.id}`);
        const cams = Object.fromEntries(Object.entries(get().viewCams).filter(([k]) => !axial.includes(k)));
        set({ viewStretch, viewCams: cams });
      },

      setViewCams(patch) {
        const next = { ...get().viewCams };
        for (const [k, c] of Object.entries(patch)) {
          if (c === null) delete next[k];
          else next[k] = c;
        }
        set({ viewCams: next });
      },

      setViewPreset(key, preset) {
        set({ viewPresets: { ...get().viewPresets, [key]: preset } });
      },

      fitViews() {
        const deck = `${get().meshPreviewArgs() !== null ? MESH_PREVIEW_DECK : (get().state?.deck ?? "")}|`;
        set({
          viewCams: Object.fromEntries(Object.entries(get().viewCams).filter(([k]) => !k.startsWith(deck))),
          viewFitSerial: get().viewFitSerial + 1,
          viewZoomHeld: null,
        });
      },

      setOpen(panel, value) {
        set({ open: { ...get().open, [panel]: value } });
      },

      fieldSettings() {
        const s = get();
        // the whole assembly's scene states no field layer (null)
        return fieldSettingsOf(s.viewField[s.workspace], s.viewScene?.scene?.field_layer ?? undefined);
      },

      setViewField(patch) {
        const s = get();
        set({ viewField: { ...s.viewField, [s.workspace]: { ...(s.viewField[s.workspace] ?? {}), ...patch } } });
      },

      setViewCut(axis, atMm) {
        const key = get().cutKey();
        const cuts = get().viewCuts;
        set({ viewCuts: { ...cuts, [key]: { ...(cuts[key] ?? {}), [axis]: atMm } } });
      },

      cutKey() {
        const s = get();
        // the preview of the meshes keeps its own cameras
        if (s.meshPreviewArgs() !== null) return MESH_PREVIEW_DECK;
        return cutKeyOf(s.state?.deck, (s.subjectArgs()["subject"] as string | undefined) ?? null);
      },

      analysisArgs(tab) {
        const req = analysisRequests[tab];
        return req === undefined ? null : { ...req.args };
      },

      sceneArgs() {
        const s = get();
        // the cuts are checked against the menus they were chosen from, kept
        // across a failed read (a failure must not change what is asked next)
        const scene = menusOf(s.viewScene);
        const key = s.cutKey();
        // the electrodes' neutral and picked colors (board R22), and with
        // picks the path palette a custom pick is checked against
        const colors = s.electrodeColorArgs();
        const withColors = { ...colors, ...(colors["picks"] !== undefined ? { scheme: pathPaletteId(colorChoicesOf(s.prefs)) } : {}) };
        // the whole assembly takes one world cut plane, no section cut
        if (showsWhole(s.state?.assembly, s.viewShow)) return { ...wholeCutArgsOf(scene, s.viewCut3d[key], s.viewCuts[key] ?? {}), ...s.radialArgs(), ...s.subjectArgs(), ...withColors };
        return { ...sceneCutArgsOf(scene, s.viewCuts[key] ?? {}), ...cut3dArgsOf(scene, s.viewCut3d[key]), ...s.radialArgs(), ...s.subjectArgs(), ...withColors };
      },

      setViewShow(viewShow) {
        set({ viewShow, viewPick: null });
        void get().ensureView();
      },

      subjectArgs() {
        const s = get();
        return subjectArgsOf(s.state?.assembly, s.viewShow);
      },

      pathsRun() {
        const s = get();
        return pathsRunOf(s.state?.assembly, s.viewShow, s.state?.active ?? null);
      },

      pathsSubjectArgs() {
        const s = get();
        return pathsSubjectArgsOf(s.state?.assembly, s.viewShow);
      },

      drawsAssemblyFlight() {
        const s = get();
        return drawsAssemblyFlight(s.state?.assembly, s.viewShow);
      },

      setViewPick(viewPick) {
        set({ viewPick });
      },

      setViewPickMode(viewPickMode) {
        const pick = get().viewPick;
        set({ viewPickMode, viewPick: !viewPickMode && pick?.kind === "path" ? null : pick });
      },

      setViewZoomHeld(viewZoomHeld) {
        if (get().viewZoomHeld !== viewZoomHeld) set({ viewZoomHeld });
      },

      setViewCut3d(patch) {
        const s = get();
        const key = s.cutKey();
        const scene = s.viewScene?.scene ?? null;
        set({ viewCut3d: { ...s.viewCut3d, [key]: { ...cut3dOf(scene, s.viewCut3d[key]), ...cutPatchOf(scene, patch) } } });
      },

      fieldArgs() {
        const s = get();
        // The field is off while the density draws (board R8_Density), and
        // the whole assembly draws none (the engine says why).
        // A stage's part of the assembly flight is drawn as paths, over its
        // field (board R12_Whole_assembly Q3).
        if ((!s.drawsAssemblyFlight() && densityDrawn(s.pathLook(), s.pathsRun())) || showsWhole(s.state?.assembly, s.viewShow)) return null;
        const args = fieldArgsOf(s.fieldSettings(), s.viewCuts[s.cutKey()] ?? {});
        // the r-z section's caption names where the paths are drawn
        return args === null ? null : { ...args, ...s.radialArgs(), ...s.subjectArgs() };
      },

      densityArgs() {
        const s = get();
        // the assembly flight's paths (the whole assembly's, or a stage's
        // part) are drawn as paths, never a density
        if (s.drawsAssemblyFlight()) return null;
        return densityDrawn(s.pathLook(), s.state?.active ?? null) ? { ...densityArgsOf(s.pathLook()), ...s.radialArgs(), ...s.subjectArgs() } : null;
      },

      ensureView() {
        if (get().stopped !== null) return Promise.resolve();
        return viewLoader.ensureView();
      },

      setPeForm(patch) {
        set({ peForm: { ...get().peForm, ...patch } });
      },

      setPeFigures(peFigures) {
        set({ peFigures });
      },

      setPeMapPaths(peMapPaths) {
        set({ peMapPaths });
      },

      setPeOpacity(peOpacity) {
        set({ peOpacity });
      },

      setPeDrape(patch) {
        set({ peDrape: { ...get().peDrape, ...patch } });
      },

      // A query: its answer (or refusal) is kept until a setting or the
      // deck changes; a failure below the engine is not kept, so Compute
      // asks again.
      async computePe(form) {
        // the drape in the viewer's path palette (board R11_PE_map_drape, Q2)
        const args = withScheme(get().command(PE_COMMAND), form, schemeFor(PE_COMMAND));
        const key = peCacheKey(args, get().state);
        const held = get().results.pe;
        if (key !== null && key === get().peKey && held !== undefined && held.command === PE_COMMAND) {
          set({ paneTab: "pe" });
          return;
        }
        set({ peKey: key });
        await get().run(PE_COMMAND, args);
        if (get().results.pe?.refusal?.kind === "failed") set({ peKey: null });
      },

      async send(name, args) {
        let env: Envelope;
        try {
          env = await transport.command(name, args);
        } catch (e) {
          const r = errorOfThrown(name, e);
          env = { ok: false, kind: "failed", command: name, type: r.type ?? "Error", message: r.message };
        }
        set({ lastOutcome: env.ok ? { command: name, status: "ok", text: okText(env) } : { command: name, status: env.kind, text: env.message } });
        if (env.ok && env.state !== undefined) applyState(env.state);
        return env;
      },

      async submit(name, args) {
        set({ lastOutcome: { command: name, status: "sent", text: "waiting for the engine" } });
        let env: JobEnvelope;
        try {
          env = await submitJob(name, args);
        } catch (e) {
          const r = errorOfThrown(name, e);
          env = { ok: false, kind: "failed", command: name, type: r.type ?? "Error", message: r.message };
        }
        if (!env.ok) set({ lastOutcome: { command: name, status: env.kind, text: env.message } });
        return env;
      },

      async rereadQuery(name, args) {
        const key = queryKey(name, args);
        const next = { ...get().queries };
        delete next[key];
        set({ queries: next });
        await get().ensureQuery(name, args);
      },

      openSave(saveDialog) {
        set({ saveDialog });
      },

      setSaveFolder(dialog, folder) {
        set({ saveFolders: { ...get().saveFolders, [dialog]: folder } });
      },

      setFilesFolder(filesFolder) {
        set({ filesFolder });
      },

      closeSave() {
        set({ saveDialog: null });
      },

      closeImportPicker() {
        set({ importPicker: false });
      },

      setDriveImport(driveImport) {
        set({ driveImport });
      },

      requestRevert() {
        set({ revertConfirm: true });
      },

      cancelRevert() {
        set({ revertConfirm: false, lastOutcome: { command: "session.revert_launch", status: "canceled", text: "not run: canceled at the confirmation" } });
      },

      clientNote(level, text) {
        addActivity(level, "client", text);
      },

      // The confirmation named the runs dropped, so the command goes out
      // as confirmed.
      async confirmRevert() {
        set({ revertConfirm: false });
        await get().run("session.revert_launch", {}, { confirmed: true });
      },

      setJsonText(jsonText) {
        set({ jsonText });
      },

      setFlyReplaceRuns(flyReplaceRuns) {
        set({ flyReplaceRuns });
      },

      flyArgs() {
        return get().flyReplaceRuns ? { replace_runs: true } : {};
      },

      setStatsFor(statsFor) {
        set({ statsFor });
      },

      setFlyScope(flyScope) {
        set({ flyScope });
      },

      runFly() {
        const whole = get().state?.assembly != null && get().flyScope === "all";
        void get().run(whole ? "assembly.fly" : "fly.run", whole ? {} : get().flyArgs());
      },

      setBeamDraft(beamDraft) {
        set({ beamDraft });
      },

      // --- track V: viewport extras ---
      viewPathLook: {},
      viewMetal: {},
      pathLook() {
        const s = get();
        return pathLookOf(s.viewPathLook[s.workspace], pathPaletteColors(colorChoicesOf(s.prefs), "light")[0] ?? "");
      },
      setPathLook(patch) {
        const s = get();
        const radial = JSON.stringify(radialIn("analyze"));
        set({ viewPathLook: { ...s.viewPathLook, [s.workspace]: { ...(s.viewPathLook[s.workspace] ?? {}), ...patch } } });
        void s.ensureView();
        // during a flight, new colors ask view.paths live again at once
        // (paced as every live read)
        void viewLoader.ensureLive();
        // a new Radial choice in Analyze: the hot-spot map is asked for again
        if (JSON.stringify(radialIn("analyze")) !== radial) void recolorAnalyses();
      },
      resetPathLook() {
        const s = get();
        const radial = JSON.stringify(radialIn("analyze"));
        const next = { ...s.viewPathLook };
        delete next[s.workspace];
        set({ viewPathLook: next });
        void s.ensureView();
        void viewLoader.ensureLive();
        if (JSON.stringify(radialIn("analyze")) !== radial) void recolorAnalyses();
      },
      metalLook() {
        const s = get();
        return metalLookOf(s.viewMetal[s.workspace]);
      },
      setMetalLook(patch) {
        const s = get();
        set({ viewMetal: { ...s.viewMetal, [s.workspace]: { ...(s.viewMetal[s.workspace] ?? {}), ...patch } } });
      },
      viewPicks: {},
      picksOf(stage = null) {
        const s = get();
        return s.viewPicks[s.workspace]?.[pickScopeOf(showOf(s.state?.assembly, s.viewShow), stage)];
      },
      setPick(choice, key, pick, stage = null) {
        const s = get();
        const scope = pickScopeOf(showOf(s.state?.assembly, s.viewShow), stage);
        const mine = s.viewPicks[s.workspace] ?? {};
        set({ viewPicks: { ...s.viewPicks, [s.workspace]: { ...mine, [scope]: withPick(mine[scope], choice, key, pick) } } });
        void get().ensureView();
      },
      resetPicks(choice) {
        const s = get();
        const show = showOf(s.state?.assembly, s.viewShow);
        set({ viewPicks: { ...s.viewPicks, [s.workspace]: withoutChoiceScoped(s.viewPicks[s.workspace], show, WHOLE_ASSEMBLY, choice) } });
        void get().ensureView();
      },
      electrodeColorArgs() {
        const s = get();
        return { ...neutralArgsOf(s.prefs), ...schemeArgsOf(s.prefs), ...scopedPicksArgsOf(s.viewPicks[s.workspace], showOf(s.state?.assembly, s.viewShow), WHOLE_ASSEMBLY) };
      },
      viewNotesHidden: {},
      hideNote(key, text) {
        const s = get();
        set({ viewNotesHidden: { ...s.viewNotesHidden, [s.workspace]: { ...(s.viewNotesHidden[s.workspace] ?? {}), [key]: text } } });
      },
      pathArgs() {
        const s = get();
        return { ...pathColorArgsOf(s.pathLook(), s.viewPaths?.paths?.color_channels?.[0]?.id ?? null), ...s.radialArgs(), ...s.pathsSubjectArgs() };
      },
      radialArgs() {
        return radialIn(get().workspace);
      },
      // --- end track V ---
      // --- track D: diagnostics ---
      async openDiagnostics(fromError) {
        const name = "session.diagnostics";
        if (fromError !== undefined) get().dismissError();
        // The engine cannot be asked: this client's own record of what it
        // holds (board R11 Offline palette note). Reconnected, the next
        // Copy diagnostics asks the engine again.
        const offline = (why: OfflineWhy, also: ErrorReport[] = []) => {
          const s = get();
          const text = offlineReport({
            now: Date.now(),
            why,
            endedAt: s.connectionEndedAt,
            stoppedText: s.stopped?.text ?? null,
            hello: s.hello,
            state: s.state,
            stateAt: s.stateAt,
            activity: s.activity,
            errors: [...also, ...(fromError !== undefined ? [fromError] : []), ...s.errors],
          });
          set({ diagnostics: { status: "ok", text, problem: null, offline: why } });
        };
        const why = offlineWhyOf(get());
        if (why !== null) return offline(why);
        const lines = clientLines(get().activity, fromError ?? null);
        set({ diagnostics: { status: "loading", text: null, problem: null } });
        const fail = (problem: string) => {
          if (get().diagnostics !== null) set({ diagnostics: { status: "error", text: null, problem } });
        };
        try {
          const env = await transport.command(name, lines.length > 0 ? { client_lines: lines } : {});
          if (!env.ok) return fail(env.message);
          const text = (env.result as { text?: unknown } | null)?.text;
          if (typeof text !== "string") return fail(`${name} returned no report text`);
          // A report that arrives after the dialog was closed is dropped.
          if (get().diagnostics !== null) set({ diagnostics: { status: "ok", text, problem: null } });
        } catch (e) {
          // No answer at all while the event stream still reads open: the
          // server is gone before the stream noticed, so this client's own
          // record, with the failure in it (an HTTP status is an answer: its
          // words stand).
          if (e instanceof TransportError && e.status === null) {
            if (get().diagnostics !== null) offline("closed", [errorOfThrown(name, e)]);
            return;
          }
          fail(errorOfThrown(name, e).message);
        }
      },

      closeDiagnostics() {
        set({ diagnostics: null });
      },

      // --- About (board R25) ---
      about: null,
      aboutDocs: {},
      async readAbout() {
        const have = get().about;
        if (have !== null && have.status !== "error") return;
        set({ about: { status: "loading", result: null, problem: null } });
        const read = await askAbout({});
        set({ about: read.ok ? { status: "ok", result: read.result as AboutSummary, problem: null } : { status: "error", result: null, problem: read.problem } });
      },
      async readAboutDocument(id) {
        const have = get().aboutDocs[id];
        if (have !== undefined && have.status !== "error") return;
        set({ aboutDocs: { ...get().aboutDocs, [id]: { status: "loading", result: null, problem: null } } });
        const read = await askAbout({ document: id });
        const doc = read.ok ? (read.result as { document?: AboutDocument } | null)?.document : undefined;
        const entry: AboutRead<AboutDocument> = !read.ok
          ? { status: "error", result: null, problem: read.problem }
          : doc === undefined
            ? { status: "error", result: null, problem: `session.about returned no document ${id}` }
            : { status: "ok", result: doc, problem: null };
        set({ aboutDocs: { ...get().aboutDocs, [id]: entry } });
      },

      async setOptions(args) {
        const name = "session.set_options";
        if (get().stopped !== null) return;
        set({ lastOutcome: { command: name, status: "sent", text: "waiting for the engine" } });
        try {
          const env = await transport.command(name, args);
          if (!env.ok) {
            reportCommand(errorOfEnvelope(env));
            set({ lastOutcome: { command: name, status: env.kind, text: env.message } });
            return;
          }
          const note = (env.result as { note?: unknown } | null)?.note;
          set({ lastOutcome: { command: name, status: "ok", text: typeof note === "string" ? note : okText(env) } });
          if (env.state !== undefined) applyState(env.state);
        } catch (e) {
          const r = errorOfThrown(name, e);
          report(r);
          set({ lastOutcome: { command: name, status: "failed", text: r.message } });
        }
      },

      // --- track C: capture ---
      async captureViews(views) {
        const name = CAPTURE_COMMAND;
        const s = get();
        if (s.stopped !== null || s.capturing) return;
        // The field is held off while the density draws (board R8_Density).
        // The whole assembly draws no field and takes no cut (the engine
        // says why); the capture follows Show and the radial choice.
        const whole = showsWhole(s.state?.assembly, s.viewShow);
        const field = whole || densityDrawn(s.pathLook(), s.state?.active ?? null) ? null : s.fieldSettings();
        // the metal as the views draw it: the Draw, the Colors choice in
        // force, the fill's opacity and the edges' (the whole assembly draws
        // its own)
        const scene = s.viewScene?.scene ?? null;
        const metal = s.metalLook();
        const colorsChoice = scene === null ? null : colorsChoiceOf(scene, metal.colors);
        // with the viewer's neutral and picked colors (board R22: Capture
        // follows, and its note names each pick)
        const metalArgs =
          whole || scene?.draw === undefined
            ? {}
            : { draw: drawOf(scene.draw, metal.draw), opacity: metalOpacityOf(metal), ...lineArgsOf(metal), ...(colorsChoice !== null ? { colors: colorsChoice.id } : {}), ...s.electrodeColorArgs() };
        // the legend names the masses as Name species by says
        const args = withLabels(s.command(name), {
          ...metalArgs,
          ...captureArgsOf({
            views,
            scene: s.viewScene?.scene ?? null,
            cuts: whole ? {} : (s.viewCuts[s.cutKey()] ?? {}),
            paths: s.viewLayers.paths,
            field,
            scheme: paletteOf(s.prefs.palette).scheme,
            pathPalette: colorChoicesOf(s.prefs).pathPalette,
            plotTextScale: s.prefs.plotTextScale,
            mode: effectiveMode(s.prefs.theme),
          }),
          ...s.radialArgs(),
          ...s.subjectArgs(),
        }, s.prefs.ionLabels);
        set({ capturing: true, lastOutcome: { command: name, status: "sent", text: "waiting for the engine" } });
        try {
          const env = await transport.command(name, args);
          if (!env.ok) {
            reportCommand(errorOfEnvelope(env));
            set({ lastOutcome: { command: name, status: env.kind, text: env.message } });
            return;
          }
          const r = (env.result ?? {}) as { path?: unknown; note?: unknown };
          const note = typeof r.note === "string" ? r.note : okText(env);
          set({ lastOutcome: { command: name, status: "ok", text: note } });
          addActivity("info", "engine", `${name}: ${note}`);
          if (env.state !== undefined) applyState(env.state);
          if (typeof r.path !== "string") {
            addActivity("warning", "client", `${name} named no file, so there is nothing to download`);
            return;
          }
          const offer = await transport.offerDownload(r.path);
          if (!offer.ok) {
            addActivity("warning", "server", `${r.path} was written but not downloaded: ${offer.message}`);
            return;
          }
          transport.followDownload(offer.url, offer.filename);
        } catch (e) {
          const r = errorOfThrown(name, e);
          report(r);
          set({ lastOutcome: { command: name, status: "failed", text: r.message } });
        } finally {
          set({ capturing: false });
        }
      },
      // --- end track C ---

      // --- I/O › Meshes ---
      meshes: emptyDraft(),
      meshesMade: null,

      async addMeshFiles(files) {
        if (get().stopped !== null || files.length === 0) return;
        const others = files.filter((f) => !isMeshFile(f.name));
        if (others.length > 0) {
          // a .json here would load as a deck: I/O › Meshes sends meshes only
          patchMeshes({ problem: `I/O › Meshes reads .stl files only; a deck .json with its meshes is uploaded in I/O › Files › Upload…. Not sent: ${others.map((f) => f.name).join(", ")}` });
          return;
        }
        patchMeshes({ reading: true, problem: null, replaced: [] });
        set({ lastOutcome: { command: "upload", status: "sent", text: `reading ${files.length} mesh file(s)` } });
        try {
          const env = await transport.upload(files);
          if (!env.ok) {
            patchMeshes({ reading: false, problem: env.message });
            set({ lastOutcome: { command: env.command, status: env.kind, text: env.message } });
            return;
          }
          const answer = env.result as MeshUpload;
          const merged = mergeRows(get().meshes.rows, answer.meshes);
          patchMeshes({ reading: false, rows: merged.rows, replaced: merged.replaced, refusal: null });
          // the upload's notes: the status bar and Activity
          const text = (answer.notes ?? []).join(" ");
          set({ lastOutcome: { command: "upload", status: "ok", text: text !== "" ? text : okText(env) } });
          if (text !== "") addActivity("info", "server", `upload: ${text}`);
          void get().ensureView();
        } catch (e) {
          const r = errorOfThrown("upload", e);
          patchMeshes({ reading: false, problem: r.message });
          set({ lastOutcome: { command: "upload", status: "failed", text: r.message } });
        }
      },

      setMeshName(file, name) {
        const names = { ...get().meshes.names };
        if (name === "") delete names[file];
        else names[file] = name;
        patchMeshes({ names });
        settleMeshes();
      },

      setMeshForm(patch) {
        patchMeshes({ form: { ...get().meshes.form, ...patch } });
        settleMeshes();
      },

      setMeshShow(show) {
        patchMeshes({ show });
        void get().ensureView();
      },

      removeMeshFile(file) {
        const m = get().meshes;
        const rows = m.rows.filter((r) => r.file !== file);
        if (rows.length === 0) {
          get().clearMeshes();
          return;
        }
        const names = { ...m.names };
        delete names[file];
        // the files left are a different set: a refusal of the set before
        // no longer applies
        patchMeshes({ rows, names, replaced: m.replaced.filter((f) => f !== file), refusal: null });
        settleMeshes();
        void get().ensureView();
      },

      clearMeshes() {
        if (meshTimer !== null) clearTimeout(meshTimer);
        meshTimer = null;
        set({ meshes: emptyDraft() });
        void get().ensureView();
      },

      async makeDeckFromMeshes() {
        const s = get();
        if (s.stopped !== null || s.meshes.making) return;
        const args = s.meshMakeArgs();
        const key = JSON.stringify(args);
        patchMeshes({ making: true, refusal: null });
        set({ lastOutcome: { command: MAKE_COMMAND, status: "sent", text: "waiting for the engine" } });
        try {
          const env = await transport.command(MAKE_COMMAND, args);
          patchMeshes({ making: false });
          if (!env.ok) {
            set({ lastOutcome: { command: MAKE_COMMAND, status: env.kind, text: env.message } });
            // a refusal under the form, the preview kept; a failure is the
            // error dialog's
            if (env.kind === "refused") patchMeshes({ refusal: { message: env.message, args: key } });
            else report(errorOfEnvelope(env));
            return;
          }
          set({ lastOutcome: { command: MAKE_COMMAND, status: "ok", text: okText(env) } });
          if (env.state !== undefined) applyState(env.state);
          storeResult(MAKE_COMMAND, env.result, false);
          const summary = (env.result as { summary?: unknown } | null)?.summary;
          const st = get().state;
          if (st !== null) set({ meshesMade: { summary: typeof summary === "string" ? summary : null, deckSerial: st.deck_serial, historyLength: st.history_length } });
          patchMeshes({ made: key });
          // the deck opens in Drives › Electrodes, the View on it (board
          // R15_STL_after, Q3)
          set({ workspace: "drives", paneTab: "view" });
          get().setSection("drives", "electrodes");
          void get().ensureView();
        } catch (e) {
          patchMeshes({ making: false });
          const r = errorOfThrown(MAKE_COMMAND, e);
          report(r);
          set({ lastOutcome: { command: MAKE_COMMAND, status: "failed", text: r.message } });
        }
      },

      meshSettings(typed = false) {
        const m = get().meshes;
        return parseSettings(get().command(MAKE_COMMAND), typed ? m.form : m.settled.form);
      },

      meshArgs() {
        const m = get().meshes;
        return sharedArgs(m.rows, m.settled.names, get().meshSettings().args);
      },

      meshesMadeNow() {
        const made = get().meshesMade;
        const st = get().state;
        return made !== null && st !== null && made.deckSerial === st.deck_serial && made.historyLength === st.history_length;
      },

      meshPreviewArgs() {
        const s = get();
        if (s.workspace !== "load" || s.sections["load"] !== MESHES_SECTION) return null;
        if (Object.keys(manifestOf(s.meshes.rows)).length === 0) return null;
        // made: the View is the loaded deck's again (board R15_STL_meshes)
        if (s.meshesMadeHere()) return null;
        return previewArgsOf(s.meshArgs(), s.meshes.show);
      },

      meshMakeArgs() {
        const s = get();
        const { args: settings } = s.meshSettings(true);
        return { ...sharedArgs(s.meshes.rows, s.meshes.names, settings), ...(settings["name"] !== undefined ? { name: settings["name"] } : {}) };
      },

      meshesMadeHere() {
        const s = get();
        return s.meshes.made !== null && s.meshesMadeNow() && s.meshes.made === JSON.stringify(s.meshMakeArgs());
      },
    };
  });
}
