// What the file surfaces read from the engine (board R6 Files): the files
// in the allowed folders (files.list), the changes since the deck was loaded
// or saved (deck.changes), a deck text's check (deck.check) and the solve's
// cost at a pitch (geometry.sizing). Every word a person reads about a file,
// a change or a cost is the engine's; these types only name the shapes.

import { useEffect, useState } from "react";
import { useApp } from "./context";
import type { FolderPlace } from "./folders";
import { useQuery } from "./queries";
import { queryKey } from "./store";
import type { Raw } from "./deck";

export type Tone = "ok" | "info" | "warn" | "err" | "plain";

export interface FileAction {
  label: string;
  command: string;
  args: Raw;
  // The reason the command would refuse, in the engine's words; null: it runs.
  disabled: string | null;
  primary: boolean;
  // The arguments the user still gives (field.relabel's label).
  needs: string[];
}

export interface FileRow {
  path: string;
  name: string;
  folder: string;
  folder_path: string;
  read_only: boolean;
  kind: string;
  kind_label: string;
  size_bytes: number;
  modified: number;
  label: string | null;
  problem: string | null;
  chip: { text: string; tone: Tone } | null;
  note: { text: string; tone: Tone } | null;
  actions: FileAction[];
  // A deck row: whether it is the loaded deck's file, and Import drive
  // groups (drive.import_groups) with the engine's note, for the import
  // picker (not one of the row's actions). Absent from an engine without
  // them.
  loaded?: boolean;
  import_action?: ImportAction | null;
  [key: string]: unknown;
}

export interface ImportAction extends FileAction {
  note: string;
}

// An allowed folder (deckfile.folders): the shape files.folders' places
// carry too (state/folders.ts).
export type FolderInfo = FolderPlace;

export interface KindCount {
  kind: string;
  label: string;
  plural: string;
  count: number;
}

export interface FilesListing {
  folders: FolderInfo[];
  files: FileRow[];
  kinds: KindCount[];
  left_out: { folder: string; n: number }[];
}

export interface Listed {
  listing: FilesListing | null;
  loading: boolean;
  problem: string | null;
}

const FILES_KEY = queryKey("files.list", {});

// The files in the allowed folders, read for the current deck epoch, with a
// deck loaded or not.
export function useFiles(): Listed {
  const entry = useApp((s) => s.queries[FILES_KEY]);
  const epoch = useApp((s) => s.epoch);
  const started = useApp((s) => s.started);
  const ensure = useApp((s) => s.ensureQuery);
  useEffect(() => {
    if (started) void ensure("files.list", {});
  }, [epoch, started, ensure]);
  const listing = entry?.status === "ok" ? (entry.result as FilesListing) : null;
  return {
    listing,
    loading: entry === undefined || entry.status === "loading",
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

// The files of one folder inside an allowed folder (files.list directory,
// board R21 Q8): the listing of the allowed folders reaches one level deep
// only. directory null: nothing to read.
export function useFolderFiles(directory: string | null): Listed {
  const entry = useQuery("files.list", directory === null ? null : { directory }, true);
  return {
    listing: entry?.status === "ok" ? (entry.result as FilesListing) : null,
    loading: directory !== null && (entry === undefined || entry.status === "loading"),
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

export interface ChangePart {
  label: string;
  before: unknown;
  after: unknown;
  text: string;
}

export interface ChangeRow {
  command: string;
  args: Raw;
  namespace: string;
  parts: ChangePart[];
}

export interface SaveDefault {
  folder: string;
  name: string;
  path: string;
  why: string;
  exists: boolean;
  // What deck.save writes besides the file, in the engine's words (a deck
  // whose meshes are in the mesh cache: they are written beside it); null
  // or absent: the file alone.
  plan?: string | null;
}

export interface DeckChanges {
  base: { path: string | null; how: string; name: string } | null;
  n_changes: number | null;
  commands: ChangeRow[];
  reproduces: boolean | null;
  other: { path: string; before: unknown; after: unknown }[];
  refused: string[];
  save_default: SaveDefault;
  // Where the Deck JSON tab's text is saved unless told otherwise (deck.save
  // text): the file name with the engine's suffix. Absent from an engine
  // without it.
  save_text_default?: SaveDefault;
  why: string | null;
}

// The changes since the deck was loaded or last saved (null before the
// engine answers, or with no deck).
export function useDeckChanges(): { changes: DeckChanges | null; problem: string | null } {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const entry = useQuery("deck.changes", hasDeck ? {} : null);
  return {
    changes: entry?.status === "ok" ? (entry.result as DeckChanges) : null,
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

// The loaded deck's file as the engine records it (deck.changes' base: the
// file it was loaded from or last saved to), against which a deck text's
// relative files (STL meshes) resolve: deck.check and deck.load_json take it
// as loaded_from. known is false until deck.changes first answers (a re-read
// keeps the last answer); path is null for a deck with no file.
export function useLoadedFrom(): { known: boolean; path: string | null } {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const entry = useQuery("deck.changes", hasDeck ? {} : null);
  const result = entry?.result as DeckChanges | undefined;
  return {
    known: entry !== undefined && (result !== undefined || entry.status === "error"),
    path: result?.base?.path ?? null,
  };
}

export interface CheckProblem {
  kind: "parse" | "refusal" | "advisory";
  line: number | null;
  column: number | null;
  text: string;
}

export interface CheckChange {
  path: string;
  before: unknown;
  after: unknown;
  line: number | null;
  stage: string | null;
  stage_why: string | null;
}

export interface Sizing {
  pitch_mm: number;
  dims: number[];
  grid_text: string;
  n_nodes: number;
  solver_label: string;
  est_text: string;
  mem_bases_text: string;
  fold: string;
  mirror_stored: string;
  min_feature_mm: number | null;
  min_feature_cells: number | null;
  warnings: string[];
  text: string;
  line?: number | null;
}

export interface DeckCheck {
  path: string | null;
  name: string | null;
  parses: boolean;
  valid: boolean;
  passes: boolean;
  problems: CheckProblem[];
  size: Sizing | null;
  size_why: string | null;
  changes: CheckChange[];
  n_changes: number | null;
  in_sync: boolean | null;
  invalidates: string | null;
  refusal?: string;
}

export interface SizingAnswer {
  now: Sizing;
  at: Sizing | null;
  moved: { axis: string; text: string }[];
  changes: boolean;
}

// The deck as the JSON editor starts from it: deck.show's deck, one space
// per level (the same text deck.check reads, so its lines are the editor's).
export function deckText(deck: unknown): string {
  return JSON.stringify(deck, null, 1);
}

// Whether the server serves downloads: null when it does, its reason when
// it does not, undefined while it is being asked.
export function useDownloadsRefused(): string | null | undefined {
  const transport = useApp((s) => s.transport);
  const [reason, setReason] = useState<string | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    transport.downloadsRefused().then(
      (r) => live && setReason(r),
      (e: unknown) => live && setReason(`the server could not be asked whether it serves downloads: ${e instanceof Error ? e.message : String(e)}`),
    );
    return () => {
      live = false;
    };
  }, [transport]);
  return reason;
}

export function downloadReason(refused: string | null | undefined): string | null {
  if (refused === undefined) return "asking the server whether it serves downloads";
  return refused;
}

// A file's last-written time as the table shows it (the engine sends seconds
// since the epoch).
export function whenText(seconds: number): string {
  const d = new Date(seconds * 1000);
  return d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}
