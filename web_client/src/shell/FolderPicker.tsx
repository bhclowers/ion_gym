// The one folder picker of board R21 (Save folder picker): the places (the
// allowed folders) on the left, the path bar (Up, then the crumbs from the
// place down), the folders here, then the files a save could replace,
// dimmed and not choosable; New folder… (files.make_folder) with its name
// row, the engine's line on the folder Choose picks, and Choose <folder>.
// Everything it lists and every reason is files.folders'. It opens in the
// save dialog (option A: the dialog's body becomes the picker, Back or
// Escape returns with the folder unchanged), in Field cache's export step,
// and over I/O › Files as a dialog of its own (FolderPickerDialog).
//
// Its states: loading (the path bar and Places stay; "Reading <folder>."),
// refused or failed (the engine's words in the list; Back still works),
// empty (the engine's sentence), many entries (the engine's "N more not
// listed"), a read-only place (browsable; Choose and New folder… disabled
// with the engine's reason), a row the server cannot write in (dimmed, its
// reason under its name; a link out of the places does not open), the name
// row (Create busy; a refused name beside the field, the row kept).

import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { IconFile, IconFolder } from "@tabler/icons-react";
import { useApp } from "../state/context";
import { useFolders, type FolderChoice, type FolderRow, type FoldersAnswer } from "../state/folders";
import { CmdButton } from "./CmdButton";
import { Dialog } from "./ui";

const ICON = 16;
const MAKE_FOLDER = "files.make_folder";

export interface PickerOptions {
  // Whether the picker is shown: the dialog that holds it keeps one frame
  // (one focus trap) and swaps its body; each time it opens, it starts
  // again at `start`. Hidden, it reads nothing.
  active: boolean;
  // The folder it opens on, with the engine's label for it when known.
  start: FolderChoice;
  // The save the folder is for (its files are listed); null: folders only.
  forCommand: string | null;
  // Choose takes a folder the server can write in (a save), or any folder
  // that opens (I/O › Files' filter).
  needWritable: boolean;
  onChoose: (folder: FolderChoice) => void;
  onBack: () => void;
  // The way out: "Back" inside a dialog, "Cancel" for a dialog of its own.
  backLabel: string;
  // The line beside the buttons, or null.
  footNote: string | null;
}

// Moves a highlight in a list by a key: Up and Down, Home and End, and a
// letter to the next name starting with it. Returns the new index, or null
// when the key is not one of them.
function moveBy(key: string, at: number, names: string[]): number | null {
  const n = names.length;
  if (n === 0) return null;
  if (key === "ArrowDown") return Math.min(n - 1, at + 1);
  if (key === "ArrowUp") return Math.max(0, at < 0 ? 0 : at - 1);
  if (key === "Home") return 0;
  if (key === "End") return n - 1;
  if (key.length === 1 && /\S/.test(key)) {
    const k = key.toLowerCase();
    for (let i = 1; i <= n; i++) {
      const j = (at + i + n) % n;
      if (names[j]?.toLowerCase().startsWith(k)) return j;
    }
    return at;
  }
  return null;
}

// The folder files.folders shows last, kept while the next one is read so
// the path bar and Places stay.
function useShown(answer: FoldersAnswer | null): FoldersAnswer | null {
  const [shown, setShown] = useState<FoldersAnswer | null>(answer);
  useEffect(() => {
    if (answer !== null) setShown(answer);
  }, [answer]);
  return answer ?? shown;
}

export function useFolderPicker(o: PickerOptions): { body: ReactNode; footer: ReactNode } {
  const send = useApp((s) => s.send);
  const nameLabel = useApp((s) => s.command(MAKE_FOLDER)?.schema.properties["name"]?.["x-label"] ?? "name");
  const [target, setTarget] = useState<FolderChoice>(o.start);
  const [hl, setHl] = useState<string | null>(null);
  const [placeAt, setPlaceAt] = useState(-1);
  const [naming, setNaming] = useState<string | null>(null);
  const [making, setMaking] = useState(false);
  const [makeProblem, setMakeProblem] = useState<string | null>(null);
  const read = useFolders(target.path, o.forCommand, o.active && target.path !== "");
  const shown = useShown(read.answer);
  const here = read.answer?.here ?? null;
  const rows = read.answer?.folders ?? [];
  const hlRow = rows.find((r) => r.path === hl) ?? null;
  const listId = useId();
  const nameId = useId();
  const listRef = useRef<HTMLDivElement>(null);

  // each opening starts again at the start folder, the list focused
  const { active, start } = o;
  useEffect(() => {
    if (!active) return;
    setTarget(start);
    setHl(null);
    setPlaceAt(-1);
    setNaming(null);
    setMakeProblem(null);
    // `start` is read when the picker opens, not followed while it is open
  }, [active]);
  useEffect(() => {
    if (active) listRef.current?.focus();
  }, [active]);

  const open = (to: FolderChoice) => {
    setTarget(to);
    setHl(null);
    setNaming(null);
    setMakeProblem(null);
  };
  const openRow = (r: FolderRow) => {
    if (r.opens) open({ path: r.path, label: r.label });
  };
  const up = () => {
    if (here?.up != null) open({ path: here.up, label: here.crumbs.at(-2)?.label ?? here.up });
  };

  // What Choose picks: the highlighted folder, else the one shown.
  const pick: { name: string; choice: FolderChoice; ok: boolean; why: string | null; note: string | null } | null =
    hlRow !== null
      ? { name: hlRow.name, choice: { path: hlRow.path, label: hlRow.label }, ok: o.needWritable ? hlRow.writable : hlRow.opens, why: o.needWritable ? hlRow.why : hlRow.open_why, note: hlRow.note }
      : here !== null
        ? { name: here.crumbs.at(-1)?.label ?? here.label, choice: { path: here.path, label: here.label }, ok: o.needWritable ? here.writable : here.exists, why: here.why ?? read.answer?.empty ?? null, note: here.note }
        : null;
  const chooseWhy = read.problem ?? (pick === null ? "the check has not answered yet" : pick.ok ? null : (pick.why ?? ""));
  const choose = () => {
    if (pick !== null && chooseWhy === null) o.onChoose(pick.choice);
  };

  const makeFolder = async () => {
    if (here === null || naming === null) return;
    setMaking(true);
    setMakeProblem(null);
    const env = await send(MAKE_FOLDER, { directory: here.path, name: naming });
    setMaking(false);
    if (!env.ok) {
      setMakeProblem(env.message);
      return;
    }
    setNaming(null);
    setHl((env.result as { path: string }).path);
  };

  const onListKey = (e: KeyboardEvent) => {
    const at = rows.findIndex((r) => r.path === hl);
    const to = moveBy(e.key, at, rows.map((r) => r.name));
    if (to !== null) {
      e.preventDefault();
      setHl(rows[to]?.path ?? null);
      return;
    }
    if (e.key === "ArrowRight" && hlRow !== null) {
      e.preventDefault();
      openRow(hlRow);
    } else if ((e.key === "ArrowLeft" || e.key === "Backspace") && here?.up != null) {
      e.preventDefault();
      up();
    } else if (e.key === "Enter") {
      e.preventDefault();
      choose();
    }
  };

  const places = shown?.places ?? [];
  const placeOf = (here ?? shown?.here)?.place ?? null;
  const onPlacesKey = (e: KeyboardEvent) => {
    const at = placeAt < 0 ? places.findIndex((p) => p.path === placeOf) : placeAt;
    const to = moveBy(e.key, at, places.map((p) => p.label));
    if (to !== null) {
      e.preventDefault();
      setPlaceAt(to);
      return;
    }
    const p = places[at];
    if ((e.key === "Enter" || e.key === " ") && p !== undefined) {
      e.preventDefault();
      open({ path: p.path, label: p.label });
    }
  };

  const crumbs = (here ?? shown?.here)?.crumbs ?? [];
  const optId = (i: number) => `${listId}-f${i}`;
  const hlIndex = rows.findIndex((r) => r.path === hl);
  const placeFocus = placeAt < 0 ? places.findIndex((p) => p.path === placeOf) : placeAt;

  if (!active) return { body: null, footer: null };
  const body = (
    <div className="folder-picker">
      <p className="muted small">files.folders{o.forCommand !== null ? ` · for ${o.forCommand}` : ""}</p>
      <div className="picker-path" role="group" aria-label="Path">
        <CmdButton action="folder-up" label="Up" className="btn-cmd picker-up" disabledReason={here === null ? "the check has not answered yet" : here.up === null ? (here.up_why ?? "") : null} onClick={up}>
          ↑
        </CmdButton>
        {crumbs.map((c, i) => {
          const last = i === crumbs.length - 1;
          return (
            <span key={c.path} className="picker-crumb">
              {last ? (
                <strong aria-current="location">{c.label}</strong>
              ) : (
                <button type="button" className="link-btn" onClick={() => open({ path: c.path, label: c.label })}>
                  {c.label}
                </button>
              )}
              {!last && <span aria-hidden="true"> › </span>}
            </span>
          );
        })}
      </div>
      <div className="picker-panes">
        <div className="picker-places">
          <span className="muted small picker-head">Places</span>
          <div role="listbox" aria-label="Places" tabIndex={0} className="picker-place-list" aria-activedescendant={placeFocus >= 0 ? `${listId}-p${placeFocus}` : undefined} onKeyDown={onPlacesKey}>
            {places.map((p, i) => (
              <div
                key={p.path}
                id={`${listId}-p${i}`}
                role="option"
                aria-selected={p.path === placeOf}
                className={`picker-place${p.path === placeOf ? " selected" : ""}${i === placeFocus ? " focus" : ""}${p.read_only ? " read-only" : ""}`}
                title={p.why ?? undefined}
                onClick={() => {
                  setPlaceAt(i);
                  open({ path: p.path, label: p.label });
                }}
              >
                <IconFolder size={ICON} aria-hidden="true" />
                <span className="picker-place-text">
                  <span>{p.label}</span>
                  {p.note ? <span className="muted small">{p.note}</span> : null}
                </span>
              </div>
            ))}
          </div>
        </div>
        <div className="picker-list-pane">
          {naming !== null && (
            <div className="picker-name-row" role="group" aria-label={nameLabel}>
              <IconFolder size={ICON} aria-hidden="true" />
              <input
                aria-label={nameLabel}
                autoFocus
                value={naming}
                aria-invalid={makeProblem !== null || undefined}
                aria-describedby={makeProblem !== null ? nameId : undefined}
                onChange={(e) => setNaming(e.target.value)}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void makeFolder();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    setNaming(null);
                    setMakeProblem(null);
                    listRef.current?.focus();
                  }
                }}
              />
              <CmdButton command={MAKE_FOLDER} label="Create" className="btn-primary" disabledReason={making ? "creating" : null} onClick={() => void makeFolder()}>
                Create
              </CmdButton>
              <CmdButton action="drop-new-folder" label="Cancel" className="icon-btn" onClick={() => setNaming(null)}>
                ×
              </CmdButton>
              {makeProblem !== null && (
                <p id={nameId} className="field-error small picker-name-problem" role="alert">
                  {makeProblem}
                </p>
              )}
            </div>
          )}
          <div className="picker-list" data-picker-folder={target.path}>
            {read.problem !== null && (
              <p className="problem" role="alert">
                {read.problem}
              </p>
            )}
            {read.answer === null && read.problem === null && <p className="muted">Reading {target.label}.</p>}
            <div
              ref={listRef}
              role="listbox"
              aria-label={`Folders in ${here?.label ?? target.label}`}
              tabIndex={0}
              className="picker-rows"
              aria-activedescendant={hlIndex >= 0 ? optId(hlIndex) : undefined}
              onKeyDown={onListKey}
            >
              {rows.map((r, i) => (
                <div
                  key={r.path}
                  id={optId(i)}
                  role="option"
                  aria-selected={r.path === hl}
                  aria-disabled={!r.opens || undefined}
                  data-folder={r.name}
                  title={r.open_why ?? undefined}
                  className={`picker-row${r.path === hl ? " selected" : ""}${r.writable ? "" : " dim"}`}
                  onClick={() => setHl(r.path)}
                  onDoubleClick={() => openRow(r)}
                >
                  <IconFolder size={ICON} aria-hidden="true" />
                  <span className="picker-row-text">
                    <span>{r.name}</span>
                    {!r.writable && r.why !== null && <span className="small muted">{r.why}</span>}
                  </span>
                  <span aria-hidden="true" className="muted">
                    ›
                  </span>
                </div>
              ))}
            </div>
            {read.answer !== null && read.answer.empty !== null && <p className="muted picker-empty">{read.answer.empty}</p>}
            {read.answer !== null && read.answer.files_note !== null && <p className="muted small picker-files-note">{read.answer.files_note}</p>}
            {(read.answer?.files ?? []).length > 0 && (
              <ul className="picker-files" aria-label={read.answer?.files_note ?? undefined}>
                {(read.answer?.files ?? []).map((n) => (
                  <li key={n} aria-disabled="true" className="picker-file" data-file={n}>
                    <IconFile size={ICON} aria-hidden="true" />
                    <span>{n}</span>
                  </li>
                ))}
              </ul>
            )}
            {read.answer?.left_out_text != null && <p className="muted small">{read.answer.left_out_text}</p>}
          </div>
          <div className="picker-under">
            <CmdButton
              command={MAKE_FOLDER}
              label="New folder…"
              className="btn-cmd"
              disabledReason={naming !== null ? "the name row is open" : here === null ? "the check has not answered yet" : read.answer?.make_folder_why ?? null}
              onClick={() => {
                setNaming("");
                setMakeProblem(null);
              }}
            >
              New folder…
            </CmdButton>
            {pick !== null && (pick.note ?? pick.why) !== null && (
              <span className={`small picker-status ${pick.note !== null ? "note-ok" : pick.ok ? "muted" : "field-error"}`} role="status" data-picker-status>
                {pick.note ?? pick.why}
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );

  const footer = (
    <>
      {o.footNote !== null && <span className="muted small dialog-foot-note">{o.footNote}</span>}
      <span className="spacer" />
      <button type="button" className="btn" data-action="picker-back" onClick={o.onBack}>
        {o.backLabel}
      </button>
      <CmdButton action="choose-folder" label={`Choose ${pick?.name ?? ""}`.trim()} className="btn-primary" disabledReason={chooseWhy} onClick={choose}>
        Choose {pick?.name ?? ""}
      </CmdButton>
    </>
  );
  return { body, footer };
}

// Back from the picker inside a dialog: focus returns to Browse… (R21,
// decided g).
export function useBrowseFocus(picking: boolean) {
  const was = useRef(picking);
  useEffect(() => {
    if (was.current && !picking) document.querySelector<HTMLElement>('.dialog [data-action="browse-folder"]')?.focus();
    was.current = picking;
  }, [picking]);
}

// The picker as a dialog of its own (I/O › Files' Folder filter).
export function FolderPickerDialog({ title, ...o }: Omit<PickerOptions, "backLabel" | "footNote" | "active"> & { title: string }) {
  const { body, footer } = useFolderPicker({ ...o, active: true, backLabel: "Cancel", footNote: null });
  return (
    <Dialog title={title} onClose={o.onBack} className="save-dialog folder-picker-dialog" footer={footer}>
      {body}
    </Dialog>
  );
}
