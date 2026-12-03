// The folder row of board R21 (Save folder picker), one for every save
// dialog and for Field cache › Export selected…: the Folder select (the
// allowed folders, the read-only ones listed but not offered, the last
// folder chosen in this dialog for the session, and Other folder…),
// Browse… beside it always (Q1), the Other folder field (a folder only,
// Q3), and the check line under them: files.folders on the folder, asked
// once typing pauses (Q2), in the engine's words. Save waits on a typed
// folder until the engine says the server can write there.

import { useEffect, useId, useState } from "react";
import { useApp } from "../state/context";
import { placeText, useFolders, type FolderChoice, type FolderPlace } from "../state/folders";
import { CmdButton } from "./CmdButton";
import { CONNECTION_TEXT } from "./StatusBar";

export const OTHER = "other";
// how long typing pauses before the typed folder is checked
const FOLDER_CHECK_MS = 500;
// the line before anything is typed (the engine has nothing to check)
const TYPE_A_FOLDER = "Type a folder on the server, or choose one with Browse….";
// why Save waits while a typed folder is being checked
const CHECKING = "the check has not answered yet";

export interface FolderCheck {
  tone: "muted" | "ok" | "err";
  text: string;
}

export interface FolderRowState {
  places: FolderPlace[];
  // The select's value: a folder's path, or OTHER.
  selectValue: string;
  setSelect: (v: string) => void;
  other: string;
  setOther: (v: string) => void;
  isOther: boolean;
  // The last folder chosen in this dialog (session memory), shown in the
  // select when it is not an allowed folder itself.
  extra: FolderChoice | null;
  // The folder the save writes into; null: none given yet.
  folder: string | null;
  // The engine's label for that folder, once checked.
  label: string | null;
  check: FolderCheck | null;
  // Why Save waits on the folder, or null.
  saveWhy: string | null;
  // The files of the save's endings in the folder (files.folders, by name):
  // the "file exists" warning reads them.
  files: string[];
  // Where Browse… opens, and why it cannot (the server is gone), or null.
  browseStart: FolderChoice;
  browseWhy: string | null;
  choose: (c: FolderChoice) => void;
  // Keeps a typed folder a save went into as this dialog's last folder.
  remember: () => void;
}

// The folder row's state for one dialog (its key in the store's
// saveFolders), its save command, its default folder and the allowed
// folders (files.list's folders).
export function useFolderRow(dialog: string, forCommand: string, defaultFolder: string | null, places: FolderPlace[]): FolderRowState {
  const remembered = useApp((s) => s.saveFolders[dialog] ?? null);
  const setSaveFolder = useApp((s) => s.setSaveFolder);
  const browseWhy = useApp((s) => (s.connection === "closed" ? `${s.transport.label}: ${CONNECTION_TEXT.closed}` : null));
  const [select, setSelect] = useState<string | null>(null);
  const [other, setOther] = useState("");
  const selectValue = select ?? defaultFolder ?? places.find((p) => !p.read_only)?.path ?? "";
  const isOther = selectValue === OTHER;
  const typed = other.trim();
  const [settled, setSettled] = useState(typed);
  useEffect(() => {
    const t = setTimeout(() => setSettled(typed), FOLDER_CHECK_MS);
    return () => clearTimeout(t);
  }, [typed]);
  const folder = isOther ? (typed === "" ? null : typed) : selectValue === "" ? null : selectValue;
  const asked = isOther ? (settled === "" ? null : settled) : folder;
  const read = useFolders(asked, forCommand, asked !== null);
  const fresh = !isOther || settled === typed;
  const here = fresh ? (read.answer?.here ?? null) : null;
  const isPlace = (path: string) => places.some((p) => p.path === path);
  const extra = remembered !== null && !isPlace(remembered.path) ? remembered : null;

  let check: FolderCheck | null = null;
  let saveWhy: string | null = null;
  if (isOther && typed === "") {
    check = { tone: "muted", text: TYPE_A_FOLDER };
    saveWhy = "give a folder";
  } else if (!fresh || (read.loading && read.answer === null)) {
    saveWhy = isOther ? CHECKING : null;
  } else if (read.problem !== null) {
    // a typed folder the engine refused (outside the allowed folders) or
    // could not check (the server is gone): Save waits; a listed folder's
    // failed check is shown and does not hold Save back
    check = { tone: "err", text: read.problem };
    saveWhy = isOther ? read.problem : null;
  } else if (here !== null) {
    check = here.writable ? { tone: "ok", text: here.note ?? "" } : { tone: "err", text: here.why ?? "" };
    saveWhy = here.writable ? null : (here.why ?? "");
  }

  const labelOf = (path: string): string => places.find((p) => p.path === path)?.label ?? (remembered?.path === path ? remembered.label : path);
  const browseStart: FolderChoice =
    isOther && here !== null && here.exists
      ? { path: here.path, label: here.label }
      : select === null && remembered !== null
        ? remembered
        : !isOther && selectValue !== ""
          ? { path: selectValue, label: labelOf(selectValue) }
          : (remembered ?? { path: defaultFolder ?? places[0]?.path ?? "", label: labelOf(defaultFolder ?? places[0]?.path ?? "") });

  return {
    places,
    selectValue,
    setSelect,
    other,
    setOther,
    isOther,
    extra,
    folder,
    label: here?.label ?? null,
    check,
    saveWhy,
    files: fresh ? (read.answer?.files ?? []) : [],
    browseStart,
    browseWhy,
    choose: (c) => {
      setSaveFolder(dialog, c);
      setSelect(c.path);
      setOther("");
    },
    remember: () => {
      if (here !== null && !isPlace(here.path)) setSaveFolder(dialog, { path: here.path, label: here.label });
    },
  };
}

// The row's fields in a two-column form (label, control): the select with
// Browse…, the Other folder field when chosen, and the check line.
export function FolderRowFields({ row, label, onBrowse }: { row: FolderRowState; label: string; onBrowse: () => void }) {
  const ids = { folder: useId(), other: useId(), check: useId() };
  const toneClass = row.check === null ? "" : row.check.tone === "ok" ? "note-ok" : row.check.tone === "err" ? "field-error" : "muted";
  return (
    <>
      <label htmlFor={ids.folder}>{label}</label>
      <div className="folder-row">
        <select id={ids.folder} value={row.selectValue} onChange={(e) => row.setSelect(e.target.value)}>
          {row.places.map((f) => (
            <option key={f.path} value={f.path} disabled={f.read_only}>
              {placeText(f)}
            </option>
          ))}
          {row.extra !== null && <option value={row.extra.path}>{row.extra.label}</option>}
          <option value={OTHER}>Other folder…</option>
        </select>
        <CmdButton action="browse-folder" label="Browse…" className="btn-cmd" disabledReason={row.browseWhy} onClick={onBrowse}>
          Browse…
        </CmdButton>
      </div>
      {row.isOther && (
        <>
          <label htmlFor={ids.other}>Other folder</label>
          <input
            id={ids.other}
            className="mono"
            value={row.other}
            aria-invalid={row.check?.tone === "err" || undefined}
            aria-describedby={row.check !== null ? ids.check : undefined}
            onChange={(e) => row.setOther(e.target.value)}
          />
        </>
      )}
      {row.check !== null && (
        <>
          <span />
          <span id={ids.check} className={`small folder-check ${toneClass}`} role="status" data-folder-check={row.check.tone}>
            {row.check.text}
          </span>
        </>
      )}
    </>
  );
}
