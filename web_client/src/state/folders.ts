// What the folder row and the folder picker read from the engine (board R21,
// Save folder picker): files.folders, the allowed folders (the places), one
// folder inside them with its subfolders and the files a save could replace,
// and whether the server can write there. Every label, note and reason is
// the engine's; these types only name the shapes.

import { useQuery } from "./queries";
import type { Raw } from "./deck";

// An allowed folder (deckfile.folders): its label and note apart, and
// whether the server can write there (why not, in the engine's words).
export interface FolderPlace {
  path: string;
  label: string;
  note?: string | null;
  role: string;
  read_only: boolean;
  exists: boolean;
  writable?: boolean;
  why?: string | null;
}

export interface FolderCrumb {
  label: string;
  path: string;
}

// The folder shown: its crumbs from the place it lies in, whether the server
// can write there (note when it can, why when it cannot), and Up (or why
// there is none).
export interface FolderHere {
  path: string;
  label: string;
  place: string;
  crumbs: FolderCrumb[];
  exists: boolean;
  writable: boolean;
  why: string | null;
  note: string | null;
  up: string | null;
  up_why: string | null;
}

export interface FolderRow {
  name: string;
  path: string;
  label: string;
  opens: boolean;
  open_why: string | null;
  writable: boolean;
  why: string | null;
  note: string | null;
}

export interface FoldersAnswer {
  places: FolderPlace[];
  for_command: string | null;
  kinds_text: string | null;
  here: FolderHere | null;
  folders: FolderRow[];
  files: string[];
  files_note: string | null;
  empty: string | null;
  left_out: number;
  left_out_text: string | null;
  make_folder_why: string | null;
}

// A folder a person chose (in the picker, or typed and saved into), with
// the engine's label for it.
export interface FolderChoice {
  path: string;
  label: string;
}

export interface FoldersRead {
  answer: FoldersAnswer | null;
  loading: boolean;
  // The engine's refusal (a folder outside the allowed ones) or the
  // failure, in its words; null when it answered.
  problem: string | null;
}

// files.folders' arguments: the folder (null: the places alone) and the save
// it is for (null: folders only).
export function foldersArgs(directory: string | null, forCommand: string | null): Raw {
  const a: Raw = {};
  if (directory !== null) a["directory"] = directory;
  if (forCommand !== null) a["for_command"] = forCommand;
  return a;
}

// files.folders for a folder, with or without a deck loaded; its refusal is
// the answer (shown where it is read, never logged as a warning). args null:
// nothing to read yet.
export function useFolders(directory: string | null, forCommand: string | null, ask = true): FoldersRead {
  const entry = useQuery("files.folders", ask ? foldersArgs(directory, forCommand) : null, true, true);
  return {
    answer: entry?.status === "ok" ? (entry.result as FoldersAnswer) : null,
    loading: ask && (entry === undefined || entry.status === "loading"),
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

// An allowed folder as a list names it: the engine's label, then its note.
export function placeText(p: { label: string; note?: string | null }): string {
  return p.note ? `${p.label} (${p.note})` : p.label;
}

// The folder a path lies in (a saved file's folder, for Show in Files).
export function parentOf(path: string): string {
  const i = path.lastIndexOf("/");
  return i > 0 ? path.slice(0, i) : path;
}
