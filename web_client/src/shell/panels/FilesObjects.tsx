// The file surfaces of board R6_Files in the parameter column: the one file
// table (I/O › Files, every kind; Solve › Saved fields, fields only), the
// deck's file and its changes since it was loaded or saved (I/O › Deck),
// the deck JSON's check (I/O › JSON; the editor is the Deck JSON tab on the
// right) and the grid pitch with its cost (Solve › Grid). Every chip, note,
// reason, change and cost is the engine's text (files.list, deck.changes,
// deck.check, geometry.sizing); the client lays them out. And the one
// helper every door uses to send a file to this computer (saveToComputer,
// below).

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { formatBytes } from "../../format";
import { BytesRef } from "../../protocol/decode";
import type { DownloadBody, Transport } from "../../protocol/transport";
import type { Envelope } from "../../protocol/types";
import { useApp } from "../../state/context";
import {
  deckText,
  downloadReason,
  useDeckChanges,
  useDownloadsRefused,
  useFiles,
  useFolderFiles,
  useLoadedFrom,
  whenText,
  type DeckCheck,
  type FileAction,
  type FileRow,
  type SizingAnswer,
  type Tone,
} from "../../state/files";
import { placeText } from "../../state/folders";
import { useQuery } from "../../state/queries";
import { WORKSPACE_LABEL, workspaceOf } from "../../state/workspaces";
import { CmdButton } from "../CmdButton";
import { FolderPickerDialog } from "../FolderPicker";
import { HelpTip } from "../HelpTip";
import { Upload } from "./LoadObjects";

export function toneClass(t: Tone | undefined): string {
  return `tone tone-${t ?? "plain"}`;
}

function rowSub(f: FileRow): string {
  const parts = [f.kind_label, f.folder, formatBytes(f.size_bytes), whenText(f.modified)];
  return parts.join(" · ") + (f.label !== null && f.label !== "" ? ` · “${f.label}”` : "");
}

// The selected file's actions: the engine's commands, each disabled with
// the reason it would refuse, then the file sent to this computer (the
// server offers it from the allowed folders; files.save_name "download"
// says what the system's Save dialog shows).
function RowActions({ row, onRelabel }: { row: FileRow; onRelabel: (a: FileAction) => void }) {
  const run = useApp((s) => s.run);
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const refused = useDownloadsRefused();
  const door = useToComputer();
  const label = toComputerLabel(null);
  const go = () =>
    void door.start({
      transport,
      command: "download",
      local: () => askLocal(send, { for_command: "download", name: row.name }),
      produce: async () => {
        const offer = await transport.offerDownload(row.path);
        return offer.ok ? { url: offer.url, filename: offer.filename, size: offer.n_bytes } : { problem: offer.message };
      },
    });
  return (
    <>
      <div className="button-row file-actions" role="group" aria-label={`Actions on ${row.name}`}>
        {row.actions.map((a) => (
          <CmdButton
            key={a.label}
            command={a.command}
            label={a.label}
            className={a.primary ? "btn-accent" : "btn-cmd"}
            disabledReason={a.disabled}
            title={`Runs ${a.command}`}
            onClick={() => (a.needs.length > 0 ? onRelabel(a) : void run(a.command, a.args))}
          >
            {a.label}
          </CmdButton>
        ))}
        <CmdButton action="to-computer" label={label} className="btn-cmd" disabledReason={downloadReason(refused) ?? door.busyWhy} onClick={go}>
          {label}
        </CmdButton>
      </div>
      <ToComputerLine door={door} history={null} />
    </>
  );
}

function RelabelRow({ action, initial, onDone }: { action: FileAction; initial: string; onDone: () => void }) {
  const run = useApp((s) => s.run);
  const id = useId();
  const [label, setLabel] = useState(initial);
  return (
    <div className="relabel-row">
      <label htmlFor={id} className="small">
        New label
      </label>
      <input id={id} value={label} onChange={(e) => setLabel(e.target.value)} />
      <CmdButton
        command={action.command}
        label="Relabel"
        className="btn-primary"
        disabledReason={label.trim() === "" ? "the label is empty" : null}
        onClick={() => {
          void run(action.command, { ...action.args, label: label.trim() });
          onDone();
        }}
      >
        Relabel
      </CmdButton>
      <button type="button" className="btn" onClick={onDone}>
        Cancel
      </button>
    </div>
  );
}

// A table that picks one file for a dialog (the import picker): the row
// chosen (null: none yet, nothing preselected), what choosing does, and the
// note a row shows (the engine's), or null.
export interface FilePick {
  chosen: string | null;
  onChoose: (row: FileRow) => void;
  noteOf: (row: FileRow, chosen: boolean) => string | null;
}

// The one file table: I/O › Files lists every kind with a kind filter;
// Solve › Saved fields lists the fields (fixedKind); the import picker lists
// the decks and picks one (pick: its dialog acts on the row, so the table
// has no foot). I/O › Files' Folder filter (browse) also takes any folder
// inside the allowed ones, chosen with Browse… in the folder picker or set
// by the save dialog's Show in Files (board R21 Q8); that folder is listed
// by files.list directory.
export function FileTable({ fixedKind, head, ariaLabel, pick, browse = false }: { fixedKind?: string; head: ReactNode; ariaLabel: string; pick?: FilePick; browse?: boolean }) {
  const all = useFiles();
  const reread = useApp((s) => s.rereadQuery);
  const stored = useApp((s) => s.filesFolder);
  const setStored = useApp((s) => s.setFilesFolder);
  const [kind, setKind] = useState("all");
  const [localFolder, setLocalFolder] = useState("all");
  const [browsing, setBrowsing] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const [relabel, setRelabel] = useState<FileAction | null>(null);
  const places = all.listing?.folders ?? [];
  const folder = browse ? (stored?.path ?? "all") : localFolder;
  const inPlaces = folder === "all" || places.some((p) => p.path === folder);
  const sub = useFolderFiles(browse && !inPlaces ? folder : null);
  const { listing, loading, problem } = inPlaces ? all : sub;
  const filt = fixedKind ?? kind;
  const rows = useMemo(
    () => (listing?.files ?? []).filter((f) => (filt === "all" || f.kind === filt) && (folder === "all" || !inPlaces || f.folder_path === folder)),
    [listing, filt, folder, inPlaces],
  );
  const setFolder = (v: string) => {
    if (!browse) setLocalFolder(v);
    else setStored(v === "all" ? null : { path: v, label: places.find((p) => p.path === v)?.label ?? v });
  };
  const browseStart = stored ?? (places[0] !== undefined ? { path: places[0].path, label: places[0].label } : null);
  const selected = pick !== undefined ? (rows.find((r) => r.path === pick.chosen) ?? null) : (rows.find((r) => r.path === picked) ?? rows[0] ?? null);
  const choose = (f: FileRow) => {
    if (pick !== undefined) pick.onChoose(f);
    else {
      setPicked(f.path);
      setRelabel(null);
    }
  };
  const total = listing?.files.length ?? 0;
  return (
    <section className="panel-section file-table" aria-label={ariaLabel}>
      <div className="file-table-head">
        {head}
        <CmdButton command="files.list" label="Rescan" className="btn-cmd" title="files.list again" onClick={() => void reread("files.list", inPlaces ? {} : { directory: folder })}>
          Rescan
        </CmdButton>
        <span className="spacer" />
        <label className="small file-folder">
          Folder
          <select value={folder} onChange={(e) => setFolder(e.target.value)}>
            <option value="all">All allowed folders ({places.length})</option>
            {places.map((f) => (
              <option key={f.path} value={f.path}>
                {placeText(f)}
              </option>
            ))}
            {!inPlaces && stored !== null && <option value={stored.path}>{stored.label}</option>}
          </select>
        </label>
        {browse && (
          <CmdButton action="browse-folder" label="Browse…" className="btn-cmd" disabledReason={browseStart === null ? "the check has not answered yet" : null} onClick={() => setBrowsing(true)}>
            Browse…
          </CmdButton>
        )}
      </div>
      {browsing && browseStart !== null && (
        <FolderPickerDialog
          title="Choose a folder for I/O › Files"
          start={browseStart}
          forCommand={null}
          needWritable={false}
          onChoose={(c) => {
            setStored(c);
            setBrowsing(false);
          }}
          onBack={() => setBrowsing(false)}
        />
      )}
      {fixedKind === undefined && listing !== null && (
        <div className="file-kinds" role="radiogroup" aria-label="Kind of file">
          {[{ kind: "all", plural: "All", count: total }, ...listing.kinds].map((k) => (
            <button key={k.kind} type="button" role="radio" aria-checked={kind === k.kind} className="seg-btn" onClick={() => setKind(k.kind)}>
              {k.plural} <span className="num">{k.count}</span>
            </button>
          ))}
        </div>
      )}
      {problem !== null && (
        <div className="problem" role="alert">
          The files could not be listed: {problem}
        </div>
      )}
      {listing === null && problem === null && loading && <p className="muted">Reading the files in the allowed folders.</p>}
      {listing !== null && rows.length === 0 && (
        <p className="muted">{fixedKind === "field" ? "No saved field in the allowed folders. Solve the deck, then Save field…" : "No file of this kind in the allowed folders."}</p>
      )}
      {listing !== null && listing.left_out.length > 0 && (
        <p className="muted small">{listing.left_out.map((l) => `${l.n} more files in ${l.folder} are not listed`).join("; ")}</p>
      )}
      {rows.length > 0 && (
        <ul className="files" role="listbox" aria-label={ariaLabel}>
          {rows.map((f) => (
            <li
              key={f.path}
              role="option"
              tabIndex={0}
              aria-selected={f === selected}
              data-file={f.name}
              className={`file-row${f === selected ? " selected" : ""}`}
              onClick={() => choose(f)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  choose(f);
                }
              }}
            >
              <div className="file-text">
                <span className="file-name">{f.name}</span>
                <span className="file-sub">{rowSub(f)}</span>
                {pick !== undefined && pick.noteOf(f, f === selected) !== null && (
                  <span className="small file-pick-note" data-pick-note>
                    {pick.noteOf(f, f === selected)}
                  </span>
                )}
              </div>
              {f.chip !== null && <span className={toneClass(f.chip.tone)}>{f.chip.text}</span>}
            </li>
          ))}
        </ul>
      )}
      {pick === undefined && selected !== null && (
        <div className="file-foot">
          <p className="small file-selected">
            <strong>{selected.name}</strong> · {selected.kind_label} · {selected.folder} · {formatBytes(selected.size_bytes)}
          </p>
          {relabel !== null && <RelabelRow action={relabel} initial={selected.label ?? ""} onDone={() => setRelabel(null)} />}
          <RowActions row={selected} onRelabel={setRelabel} />
          {selected.note !== null && <p className={`small file-note note-${selected.note.tone}`}>{selected.note.text}</p>}
        </div>
      )}
    </section>
  );
}

// I/O › Files: the table of every kind, with Upload… for a deck and its
// meshes.
export function FilesSection() {
  const [upload, setUpload] = useState(false);
  return (
    <>
      <FileTable
        ariaLabel="Files in the allowed folders"
        browse
        head={
          <CmdButton action="upload" label="Upload…" className="btn-accent" pressed={upload} title="A deck .json with the .stl files it names: /api/upload, then deck.load_json" onClick={() => setUpload(!upload)}>
            Upload…
          </CmdButton>
        }
      />
      {upload && <Upload />}
    </>
  );
}

// Solve › Saved fields: the same table, fields only, with Save field….
export function SavedFieldsSection() {
  const openSave = useApp((s) => s.openSave);
  const hasDeck = useApp((s) => s.state?.deck != null);
  return (
    <FileTable
      fixedKind="field"
      ariaLabel="Saved fields"
      head={
        <CmdButton command="field.save" label="Save field…" className="btn-accent" disabledReason={hasDeck ? null : "no deck is loaded"} onClick={() => openSave({ what: "field" })}>
          Save field…
        </CmdButton>
      }
    />
  );
}

// ------------------------------------------------------ to this computer
// Every door that sends bytes to this computer goes through saveToComputer:
// the save dialog's "Save to this computer…", File › Download deck and
// Download instrument, I/O › Deck's, I/O › Files' and the Deck JSON
// tab's, and the field layer's and the PE surface's CSV. Where the browser
// has the system's Save dialog (the File System Access API, found by the
// feature, never by the browser's name), the dialog opens within the click,
// the command runs once a file is chosen, and the client writes the bytes
// into it as they arrive, counting them; elsewhere the browser follows the
// link and saves the file itself. Every word about it is the engine's
// (files.save_name's local block, deckfile.local_block); the client counts
// bytes and seconds.

// files.save_name's local block: what is said and asked before a file is
// sent to this computer, and the words of its outcome.
export interface LocalBlock {
  sends: string;
  description: string;
  ending: string;
  media_type: string;
  picker_id: string;
  with_picker: string;
  without_picker: string;
  picker_refused: string;
  several: string | null;
  saved: string;
  saved_text: string;
  handed: string;
  handed_text: string;
  refused_head: string;
  refused_lead: string;
  refused_tail: string;
  history: string;
}

const LOCAL_TEXT_KEYS = ["sends", "description", "ending", "media_type", "picker_id", "with_picker", "without_picker", "picker_refused", "saved", "saved_text", "handed", "handed_text", "refused_head", "refused_lead", "refused_tail", "history"] as const;

export function isLocalBlock(v: unknown): v is LocalBlock {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return LOCAL_TEXT_KEYS.every((k) => typeof o[k] === "string") && (o["several"] === null || typeof o["several"] === "string");
}

// The system's Save dialog and the file it hands back, as far as this
// client uses them (the File System Access API; not in TypeScript's DOM
// library).
interface PickerOptions {
  suggestedName: string;
  types: { description: string; accept: Record<string, string[]> }[];
  id: string;
  startIn: "downloads";
}
interface WritableFile {
  write(data: Uint8Array): Promise<void>;
  close(): Promise<void>;
  abort(reason?: unknown): Promise<void>;
}
interface PickedFile {
  readonly name: string;
  createWritable(): Promise<WritableFile>;
}
type SavePicker = (o: PickerOptions) => Promise<PickedFile>;

// Set once the browser refused its Save dialog here (a policy, a sandboxed
// frame: anything but a cancel); the rest of the session sends by download
// and the line says so.
let pickerRefusedHere = false;

// Inside a frame of another origin the page may not open the dialog; the
// top window's address cannot even be read there.
function inCrossOriginFrame(): boolean {
  if (window.self === window.top) return false;
  try {
    return window.top?.location.href === undefined;
  } catch {
    // reading another origin's address throws: that is the answer
    return true;
  }
}

function savePicker(): SavePicker | null {
  if (pickerRefusedHere) return null;
  const f = (window as unknown as { showSaveFilePicker?: unknown }).showSaveFilePicker;
  if (typeof f !== "function" || window.isSecureContext !== true || inCrossOriginFrame()) return null;
  return (o) => (f as (o: PickerOptions) => Promise<PickedFile>).call(window, o);
}

// Whether a click opens the system's Save dialog (the feature, found now).
export function savePickerFound(): boolean {
  return savePicker() !== null;
}

// A door's label: "Save … to this computer…" when the click opens the
// system's Save dialog (the ellipsis: it asks for more), "Download … to this
// computer" when the browser saves the file itself.
export function toComputerLabel(object: string | null): string {
  const what = object === null ? "" : ` ${object}`;
  return savePickerFound() ? `Save${what} to this computer…` : `Download${what} to this computer`;
}

// The engine's line for what the click does in this browser.
export function toComputerLine(local: LocalBlock): string {
  if (pickerRefusedHere) return local.picker_refused;
  return savePickerFound() ? local.with_picker : local.without_picker;
}

// Where a transfer stands; the dialog and the door lines show it.
export type ToComputer =
  | { kind: "idle" }
  | { kind: "preparing"; since: number }
  | { kind: "saving"; written: number; total: number | null }
  | { kind: "saved"; name: string; size: number; local: LocalBlock }
  | { kind: "handed"; name: string; size: number; local: LocalBlock }
  | { kind: "stopped"; written: number; total: number | null; why: string }
  | { kind: "refused"; head: string; text: string };

export function toComputerBusy(s: ToComputer): boolean {
  return s.kind === "preparing" || s.kind === "saving";
}

// A file ready to be sent: its one-use link, the name it is sent under and
// its size; or why there is none, in the engine's (or the server's) words.
export interface Produced {
  url: string;
  filename: string;
  size: number;
}
export interface Problem {
  problem: string;
}

export interface ToComputerRequest {
  transport: Transport;
  // the command named in a refusal's head ("deck.save refused")
  command: string;
  // the local block (asked of files.save_name, or already known)
  local: () => Promise<LocalBlock | Problem>;
  // the command (or the offer) that makes the file and its link
  produce: () => Promise<Produced | Problem>;
  // the file's name is the command's own answer (the CSV exports): the
  // command runs first, then the system's Save dialog opens with that name
  commandFirst?: boolean;
  onStatus: (s: ToComputer) => void;
  signal: AbortSignal;
}

// the byte count is shown at most this often (four times a second)
const PROGRESS_EVERY_MS = 250;

// The browser's own words of an error: its message (a DOMException is not
// an Error in every environment), else its text.
function messageOf(e: unknown): string {
  const m = typeof e === "object" && e !== null ? (e as { message?: unknown }).message : undefined;
  return typeof m === "string" && m !== "" ? m : String(e);
}

function isAbort(e: unknown): boolean {
  return typeof e === "object" && e !== null && (e as { name?: unknown }).name === "AbortError";
}

// What happened after the click: the person cancelled the system's Save
// dialog (nothing was sent), or the transfer ended (its status says how).
export type ToComputerEnd = "cancelled" | "ended";

// Sends a file to this computer. With the system's Save dialog: the dialog
// first (within the click), then the command, then the bytes written into
// the chosen file as they arrive; a cancel is silent; a write the computer
// refuses, Stop, or a broken connection aborts the write, so nothing partial
// replaces the file. Without it (or refused here): the command, then the
// link handed to the browser.
export async function saveToComputer(r: ToComputerRequest): Promise<ToComputerEnd> {
  const pick = savePicker();
  let made: Produced | null = null;
  if (r.commandFirst === true) {
    r.onStatus({ kind: "preparing", since: Date.now() });
    const got = await r.produce();
    if ("problem" in got) return refuse(r, `${r.command} refused`, got.problem);
    made = got;
  }
  const local = await r.local();
  if ("problem" in local) return refuse(r, "files.save_name refused", local.problem);
  let handle: PickedFile | null = null;
  if (pick !== null) {
    try {
      handle = await pick({
        suggestedName: made?.filename ?? local.sends,
        types: [{ description: local.description, accept: { [local.media_type]: [local.ending] } }],
        id: local.picker_id,
        startIn: "downloads",
      });
    } catch (e) {
      if (isAbort(e)) {
        r.onStatus({ kind: "idle" });
        return "cancelled";
      }
      // the browser has the dialog but would not open it here: the
      // download instead, and the line says so from now on
      pickerRefusedHere = true;
    }
  }
  if (made === null) {
    r.onStatus({ kind: "preparing", since: Date.now() });
    const got = await r.produce();
    if ("problem" in got) return refuse(r, `${r.command} refused`, got.problem);
    made = got;
  }
  if (handle === null) {
    r.transport.followDownload(made.url, made.filename);
    r.onStatus({ kind: "handed", name: made.filename, size: made.size, local });
    return "ended";
  }
  return writeInto(r, handle, made, local);
}

function refuse(r: ToComputerRequest, head: string, text: string): ToComputerEnd {
  r.onStatus({ kind: "refused", head, text });
  return "ended";
}

// The browser's refusal of a write, in the engine's words around its own.
function refusedWrite(local: LocalBlock, e: unknown): string {
  return `${local.refused_lead} “${messageOf(e)}” ${local.refused_tail}`;
}

// The bytes fetched and written into the chosen file, counted as they go.
async function writeInto(r: ToComputerRequest, handle: PickedFile, made: Produced, local: LocalBlock): Promise<ToComputerEnd> {
  let file: WritableFile;
  try {
    file = await handle.createWritable();
  } catch (e) {
    return refuse(r, local.refused_head, refusedWrite(local, e));
  }
  let got: DownloadBody;
  try {
    got = await r.transport.fetchDownload(made.url, r.signal);
  } catch (e) {
    const closing = await settle(file.abort());
    if (r.signal.aborted) return stopped(r, 0, made.size, "stopped", closing);
    return refuse(r, `${r.command}: the file was not sent`, messageOf(e) + closing);
  }
  const total = got.total ?? made.size;
  const reader = got.body.getReader();
  let written = 0;
  let shown = Date.now();
  r.onStatus({ kind: "saving", written, total });
  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>;
    try {
      chunk = await reader.read();
    } catch (e) {
      const closing = await settle(file.abort());
      return stopped(r, written, total, r.signal.aborted ? "stopped" : `the connection closed (${messageOf(e)})`, closing);
    }
    if (chunk.done) break;
    try {
      await file.write(chunk.value);
    } catch (e) {
      const closing = (await settle(reader.cancel())) + (await settle(file.abort()));
      return refuse(r, local.refused_head, refusedWrite(local, e) + closing);
    }
    written += chunk.value.byteLength;
    if (Date.now() - shown >= PROGRESS_EVERY_MS) {
      shown = Date.now();
      r.onStatus({ kind: "saving", written, total });
    }
  }
  try {
    await file.close();
  } catch (e) {
    return refuse(r, local.refused_head, refusedWrite(local, e));
  }
  r.onStatus({ kind: "saved", name: handle.name, size: written, local });
  return "ended";
}

// A clean-up step's failure, as a clause for the outcome text; "" when it
// worked (a clean-up that fails is said, never dropped).
async function settle(p: Promise<unknown>): Promise<string> {
  try {
    await p;
    return "";
  } catch (e) {
    return ` (closing it also failed: ${messageOf(e)})`;
  }
}

function stopped(r: ToComputerRequest, written: number, total: number | null, why: string, closing: string): ToComputerEnd {
  r.onStatus({ kind: "stopped", written, total, why: why + closing });
  return "ended";
}

// files.save_name's local block for a door, asked on the click (a query).
export async function askLocal(send: (name: string, args: Record<string, unknown>) => Promise<Envelope>, args: Record<string, unknown>): Promise<LocalBlock | Problem> {
  const env = await send("files.save_name", args);
  if (!env.ok) return { problem: env.message };
  const r = env.result as { local?: unknown; problem?: string | null } | null;
  if (typeof r?.problem === "string") return { problem: r.problem };
  return isLocalBlock(r?.local) ? r.local : { problem: "files.save_name gave no local block" };
}

// A command run with no path: its bytes' one-use link (protocol $download).
export async function produceBytes(send: (name: string, args: Record<string, unknown>) => Promise<Envelope>, name: string, args: Record<string, unknown>): Promise<Produced | Problem> {
  const env = await send(name, args);
  if (!env.ok) return { problem: env.message };
  const data = (env.result as { data?: unknown } | null)?.data;
  const link = data instanceof BytesRef ? data.download : null;
  if (link === null || !(data instanceof BytesRef)) return { problem: `${name} gave no download link for its bytes` };
  return { url: link.url, filename: link.filename, size: data.size };
}

// The words of a transfer's state: the head, the text, the tone, and the
// byte count shown beside the head while bytes are written. `history`: the
// command History records (null: nothing is recorded).
export function toComputerWords(s: ToComputer, history: string | null): { head: string; text: string; tone: string; count: string | null } | null {
  const recorded = (local: LocalBlock) => (history === null ? "" : ` Recorded in History as ${history}, ${local.history}.`);
  switch (s.kind) {
    case "idle":
      return null;
    case "preparing":
      return { head: "Preparing…", text: "", tone: "busy", count: null };
    case "saving":
      return { head: "Saving to this computer…", text: "", tone: "busy", count: `${formatBytes(s.written)}${s.total !== null ? ` of ${formatBytes(s.total)}` : ""}` };
    case "saved":
      return { head: s.local.saved, text: `${s.name} (${formatBytes(s.size)}), ${s.local.saved_text}${recorded(s.local)}`, tone: "ok", count: null };
    case "handed":
      return { head: s.local.handed, text: `${s.name} (${formatBytes(s.size)}) ${s.local.handed_text}${recorded(s.local)}`, tone: "ok", count: null };
    case "stopped":
      return { head: "Stopped", text: `Stopped at ${formatBytes(s.written)}${s.total !== null ? ` of ${formatBytes(s.total)}` : ""}: ${s.why}. Nothing partial replaced the file.`, tone: "warn", count: null };
    case "refused":
      return { head: s.head, text: s.text, tone: "err", count: null };
  }
}

// One transfer at a time from a door: its state, Start, Stop, and the
// reason the door waits while it runs. Leaving the door (unmounting) stops
// a transfer still running.
export function useToComputer() {
  const [status, setStatus] = useState<ToComputer>({ kind: "idle" });
  const ctrl = useRef<AbortController | null>(null);
  useEffect(() => () => ctrl.current?.abort(), []);
  const start = async (req: Omit<ToComputerRequest, "onStatus" | "signal">): Promise<ToComputerEnd> => {
    const c = new AbortController();
    ctrl.current = c;
    setStatus({ kind: "idle" });
    try {
      return await saveToComputer({ ...req, onStatus: setStatus, signal: c.signal });
    } catch (e) {
      setStatus({ kind: "refused", head: `${req.command}: the file was not sent`, text: messageOf(e) });
      return "ended";
    } finally {
      if (ctrl.current === c) ctrl.current = null;
    }
  };
  const busy = toComputerBusy(status);
  return {
    status,
    start,
    stop: () => ctrl.current?.abort(),
    clear: () => setStatus({ kind: "idle" }),
    // a door that cannot start says why on its line
    refuse: (head: string, text: string) => setStatus({ kind: "refused", head, text }),
    busy,
    busyWhy: busy ? "sending the file to this computer" : null,
  };
}

export type ToComputerDoor = ReturnType<typeof useToComputer>;

// The whole seconds since `since`, updated each second; hidden from
// assistive technology so a status region announces the start and the end,
// not every tick.
export function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <span className="save-elapsed" aria-hidden="true" data-save-elapsed>
      {Math.max(0, Math.floor((now - since) / 1000))} s
    </span>
  );
}

// The bar of bytes written of the total, hidden from assistive technology
// (the count beside the head says it).
export function ToComputerBar({ s }: { s: ToComputer }) {
  if (s.kind !== "saving" || s.total === null || s.total <= 0) return null;
  const pct = Math.min(100, (100 * s.written) / s.total);
  return (
    <span className="to-computer-bar" aria-hidden="true" data-to-computer-bar>
      <span style={{ width: `${pct}%` }} />
    </span>
  );
}

// A door's line under it: the transfer's state, Stop while it runs, and a
// close button on its outcome. The status region announces the start and
// the end (the count and the seconds are hidden from it).
export function ToComputerLine({ door, history }: { door: ToComputerDoor; history: string | null }) {
  const words = toComputerWords(door.status, history);
  if (words === null) return null;
  const s = door.status;
  return (
    <div className={`save-msg save-msg-${words.tone} to-computer-line`} data-to-computer={s.kind}>
      <div role="status">
        <strong>{words.head}</strong>
        {s.kind === "preparing" && <Elapsed since={s.since} />}
        {words.count !== null && (
          <span className="to-computer-count" aria-hidden="true" data-to-computer-count>
            {words.count}
          </span>
        )}
        {words.text !== "" && <div>{words.text}</div>}
      </div>
      <ToComputerBar s={s} />
      {door.busy ? (
        <button type="button" className="btn" onClick={door.stop}>
          Stop
        </button>
      ) : (
        <button type="button" className="icon-btn" aria-label="Close this message" onClick={door.clear}>
          ×
        </button>
      )}
    </div>
  );
}

// I/O › Deck: the file the deck came from, what changed since, and Save.
export function DeckFile() {
  const { changes, problem } = useDeckChanges();
  const openSave = useApp((s) => s.openSave);
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const refused = useDownloadsRefused();
  const door = useToComputer();
  const name = changes?.save_default.name ?? null;
  const label = toComputerLabel("deck");
  const sendDeck = () => {
    if (name === null) return;
    void door.start({
      transport,
      command: "deck.save",
      local: () => askLocal(send, { for_command: "deck.save", name }),
      produce: () => produceBytes(send, "deck.save", { filename: name }),
    });
  };
  const n = changes?.n_changes ?? null;
  return (
    <section className="panel-section deck-file" aria-label="Deck file">
      <dl className="readout">
        <div className="readout-row">
          <dt>{changes?.base?.how === "saved" ? "Saved to" : "Loaded from"}</dt>
          <dd className="file-path">{changes?.base?.path ?? <span className="null">{changes?.why ?? "no file"}</span>}</dd>
        </div>
        <div className="readout-row">
          <dt>Since then</dt>
          <dd>
            {problem !== null && <span className="field-error">deck.changes: {problem}</span>}
            {n !== null && (
              <span className="changes-head">
                {n === 0 ? "No changes" : `${n} change${n === 1 ? "" : "s"}, not saved`} (deck.changes)
              </span>
            )}
            <ul className="changes-list">
              {(changes?.commands ?? []).map((c, i) => {
                const ws = workspaceOf(c.command);
                return (
                  <li key={i} data-change={c.command}>
                    <span className="muted">{ws !== null ? `${WORKSPACE_LABEL[ws]} ›` : `${c.namespace} ›`}</span> {c.parts.map((p) => p.text).join(", ")} ({c.command})
                  </li>
                );
              })}
              {(changes?.other ?? []).map((o, i) => (
                <li key={`o${i}`} className="muted">
                  {o.path}: {JSON.stringify(o.before)} → {JSON.stringify(o.after)}
                </li>
              ))}
            </ul>
          </dd>
        </div>
      </dl>
      <div className="button-row">
        <CmdButton command="deck.save" label="Save deck…" className="btn-accent" onClick={() => openSave({ what: "deck" })}>
          Save deck…
        </CmdButton>
        <CmdButton command="deck.save" label={label} className="btn-cmd" disabledReason={downloadReason(refused) ?? (name === null ? "deck.changes has not answered yet" : door.busyWhy)} onClick={sendDeck}>
          {label}
        </CmdButton>
      </div>
      <ToComputerLine door={door} history="deck.save" />
    </section>
  );
}

// ------------------------------------------------------------------ JSON

const CHECK_DELAY_MS = 500;

// The deck.check (or deck.load_json) arguments of a deck text: with the
// loaded deck's file as loaded_from when it has one, so the text's relative
// meshes resolve beside that file, as Apply reads them.
export function textArgs(text: string, loadedFrom: string | null): { text: string; loaded_from?: string } {
  return loadedFrom !== null ? { text, loaded_from: loadedFrom } : { text };
}

// The editor's text and its check: the edited text, or the loaded deck's
// own; deck.check of it once typing has paused, at the loaded deck's file
// (asked once deck.changes has said which file that is).
export function useJsonCheck() {
  const raw = useApp((s) => s.deck?.raw ?? null);
  const edited = useApp((s) => s.jsonText);
  const loadedFrom = useLoadedFrom();
  const loaded = useMemo(() => (raw === null ? null : deckText(raw)), [raw]);
  const text = edited ?? loaded;
  const [settled, setSettled] = useState(text);
  useEffect(() => {
    const t = setTimeout(() => setSettled(text), CHECK_DELAY_MS);
    return () => clearTimeout(t);
  }, [text]);
  const entry = useQuery("deck.check", settled === null || !loadedFrom.known ? null : textArgs(settled, loadedFrom.path));
  const check = entry?.status === "ok" && settled === text ? (entry.result as DeckCheck) : null;
  return {
    text,
    loaded,
    loadedFrom: loadedFrom.path,
    edited: edited !== null && edited !== loaded,
    check,
    checking: settled !== text || entry === undefined || entry.status === "loading",
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

function firstLine(check: DeckCheck, kind: string): number | null {
  return check.problems.find((p) => p.kind === kind)?.line ?? null;
}

// The check as chips: valid or not, and in sync or how many changes.
export function checkChips(check: DeckCheck): { text: string; tone: Tone }[] {
  if (!check.parses) {
    const ln = firstLine(check, "parse");
    return [{ text: `Does not parse${ln !== null ? `: line ${ln}` : ""}`, tone: "err" }];
  }
  if (!check.valid) {
    const n = check.problems.filter((p) => p.kind === "refusal").length;
    const ln = firstLine(check, "refusal");
    return [{ text: `${n} refusal${n === 1 ? "" : "s"}${ln !== null ? `: line ${ln}` : ""}`, tone: "err" }];
  }
  const out: { text: string; tone: Tone }[] = [{ text: "Valid", tone: "ok" }];
  if (check.in_sync === true) out.push({ text: "In sync with the loaded deck", tone: "info" });
  else if (check.n_changes !== null) out.push({ text: `${check.n_changes} change${check.n_changes === 1 ? "" : "s"} not applied`, tone: "warn" });
  return out;
}

function shown(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v);
}

// The save dialog's line for the Deck JSON tab's text: the check passes it,
// with deck.check's count of changes against the loaded deck.
export function textCheckNote(check: DeckCheck): string {
  const n = check.n_changes ?? 0;
  return `deck.check passes the text: ${n === 0 ? "no changes" : `${n} change${n === 1 ? "" : "s"}`} against the loaded deck.`;
}

// The line over Apply: what Apply would do, or why it cannot.
export function checkBar(check: DeckCheck | null, edited: boolean): { text: string; bad: boolean } {
  if (check === null) return { text: edited ? "Checking the text…" : "No changes", bad: false };
  if (!check.parses) return { text: `The text does not parse${firstLine(check, "parse") !== null ? `: fix line ${firstLine(check, "parse")}` : ""}`, bad: true };
  if (!check.valid) return { text: `Refused${firstLine(check, "refusal") !== null ? `: fix line ${firstLine(check, "refusal")}` : ""}`, bad: true };
  if (check.in_sync === true || check.n_changes === 0) return { text: "No changes", bad: false };
  const listed = check.changes.slice(0, 3).map((c) => `${c.path} ${shown(c.before)} → ${shown(c.after)}${c.stage !== null ? ` (${c.stage})` : ""}`);
  const more = (check.n_changes ?? 0) > listed.length ? `, and ${(check.n_changes ?? 0) - listed.length} more` : "";
  return { text: `${check.n_changes} change${check.n_changes === 1 ? "" : "s"}: ${listed.join("; ")}${more}`, bad: false };
}

// I/O › JSON: where the text comes from, its check, the solve size, and
// Revert / Apply JSON. The text itself is edited in the Deck JSON tab.
export function JsonSection() {
  const { text, loadedFrom, edited, check, checking, problem } = useJsonCheck();
  const setJsonText = useApp((s) => s.setJsonText);
  const setPaneTab = useApp((s) => s.setPaneTab);
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const openSave = useApp((s) => s.openSave);
  const refused = useDownloadsRefused();
  const { changes } = useDeckChanges();
  const door = useToComputer();
  const [applyProblem, setApplyProblem] = useState<string | null>(null);
  const hasDeck = useApp((s) => s.state?.deck != null);
  if (!hasDeck || text === null) return <p className="muted">The deck's JSON shows once a deck is loaded. Open one in Examples or Files.</p>;
  const bar = checkBar(check, edited);
  // Keep a copy (board R11 Deck files): deck.save text, only for text the
  // check passes (it would load); the loaded deck stays as it is
  const keepWhy = check !== null && check.passes ? null : "the check must pass first";
  const saveText = () => {
    if (check === null || keepWhy !== null) return;
    openSave({ what: "deckText", text, note: textCheckNote(check) });
  };
  // the text sent to this computer under deck.changes' name for it
  const textName = changes?.save_text_default?.name ?? null;
  const textLabel = toComputerLabel("text");
  const sendText = () => {
    if (keepWhy !== null || textName === null) return;
    void door.start({
      transport,
      command: "deck.save",
      local: () => askLocal(send, { for_command: "deck.save", name: textName, text }),
      produce: () => produceBytes(send, "deck.save", { text, filename: textName }),
    });
  };
  const canApply = check !== null && check.passes && edited && (check.n_changes ?? 0) > 0;
  const applyWhy = !edited ? "no changes" : check === null ? "the check has not answered yet" : !check.passes ? "the check must pass first" : null;
  const apply = async () => {
    setApplyProblem(null);
    const env = await send("deck.load_json", textArgs(text, loadedFrom));
    if (env.ok) setJsonText(null);
    else setApplyProblem(env.message);
  };
  return (
    <section className="panel-section json-section" aria-label="Deck JSON">
      <dl className="readout">
        <div className="readout-row">
          <dt>Text</dt>
          <dd>{edited ? "Edited here; the loaded deck is unchanged until Apply JSON." : "The loaded deck (deck.show), in sync."}</dd>
        </div>
        <div className="readout-row">
          <dt>Check</dt>
          <dd className="chips" data-check={check === null ? "pending" : check.passes ? "passes" : "fails"}>
            {check === null && <span className="muted">{problem !== null ? `deck.check: ${problem}` : checking ? "checking…" : ""}</span>}
            {check !== null &&
              checkChips(check).map((c) => (
                <span key={c.text} className={toneClass(c.tone)}>
                  {c.text}
                </span>
              ))}
          </dd>
        </div>
        <div className="readout-row">
          <dt>Solve size</dt>
          <dd>{check === null ? "" : (check.size?.text ?? check.size_why ?? "")}</dd>
        </div>
        <div className="readout-row">
          <dt>Keep a copy</dt>
          <dd className="button-row keep-copy">
            <CmdButton command="deck.save" label="Save text as a deck file…" className="btn-cmd" disabledReason={keepWhy} title="deck.save text: writes this text as a deck file on the server; the loaded deck is unchanged" onClick={saveText}>
              Save text as a deck file…
            </CmdButton>
            <CmdButton
              command="deck.save"
              label={textLabel}
              className="btn-cmd"
              disabledReason={keepWhy ?? downloadReason(refused) ?? (textName === null ? "deck.changes has not answered yet" : door.busyWhy)}
              title="deck.save text: the text sent to this computer; the loaded deck is unchanged"
              onClick={sendText}
            >
              {textLabel}
            </CmdButton>
          </dd>
        </div>
      </dl>
      <ToComputerLine door={door} history="deck.save" />
      <div className="button-row">
        <CmdButton action="open-json" label="Edit in the Deck JSON tab" className="btn-cmd" onClick={() => setPaneTab("json")}>
          Edit in the Deck JSON tab
        </CmdButton>
      </div>
      <div className="change-bar">
        <span className={`change-summary${bar.bad ? " field-error" : ""}`} data-json-bar>
          {bar.text}
        </span>
        <span className="spacer" />
        <CmdButton action="json-revert" label="Revert" disabledReason={edited ? null : "no changes"} onClick={() => setJsonText(null)}>
          Revert
        </CmdButton>
        <CmdButton
          command="deck.load_json"
          label="Apply JSON"
          className="btn-primary"
          disabledReason={canApply ? null : (applyWhy ?? "no changes")}
          title="deck.load_json: replaces the deck with this text (one undoable command)"
          onClick={() => void apply()}
        >
          Apply JSON
        </CmdButton>
      </div>
      {applyProblem !== null && (
        <p className="field-error small" role="alert">
          {applyProblem}
        </p>
      )}
    </section>
  );
}

// ------------------------------------------------------------------ Grid

const SIZING_DELAY_MS = 400;

function numberOrNull(text: string): number | null {
  const v = Number(text);
  return text.trim() !== "" && Number.isFinite(v) ? v : null;
}

// Solve › Grid: the pitch, its cost before Apply (geometry.sizing), and
// Apply (geometry.set_pitch), which drops the solved field.
export function GridSection() {
  const pitchNow = useApp((s) => {
    const g = s.deck?.geometry;
    const v = g?.["mm_per_gu"];
    return typeof v === "number" ? v : null;
  });
  const send = useApp((s) => s.send);
  // the engine's help for each field (its argument's description)
  const pitchHelp = useApp((s) => s.command("geometry.set_pitch")?.schema.properties["pitch_mm"]?.description ?? null);
  const featHelp = useApp((s) => s.command("geometry.sizing")?.schema.properties["min_feature_mm"]?.description ?? null);
  const pitchId = useId();
  const featId = useId();
  const [pitchText, setPitchText] = useState<string | null>(null);
  const [featText, setFeatText] = useState("");
  const [applyProblem, setApplyProblem] = useState<string | null>(null);
  const shownPitch = pitchText ?? (pitchNow === null ? "" : String(pitchNow));
  const pitch = numberOrNull(shownPitch);
  const feat = numberOrNull(featText);
  const args = useMemo(() => {
    const a: Record<string, unknown> = {};
    if (pitch !== null && pitch !== pitchNow) a["pitch_mm"] = pitch;
    if (feat !== null) a["min_feature_mm"] = feat;
    return a;
  }, [pitch, pitchNow, feat]);
  const [settled, setSettled] = useState(args);
  useEffect(() => {
    const t = setTimeout(() => setSettled(args), SIZING_DELAY_MS);
    return () => clearTimeout(t);
  }, [args]);
  const hasDeck = useApp((s) => s.state?.deck != null);
  const entry = useQuery("geometry.sizing", hasDeck ? settled : null);
  if (!hasDeck) return <p className="muted">The grid shows once a deck is loaded.</p>;
  const answer = entry?.status === "ok" && JSON.stringify(settled) === JSON.stringify(args) ? (entry.result as SizingAnswer) : null;
  const changed = pitch !== null && pitchNow !== null && pitch !== pitchNow;
  const now = answer?.now ?? null;
  const at = answer?.at ?? null;
  const cells = (at ?? now)?.min_feature_cells ?? null;
  const featWarn = (at ?? now)?.warnings.find((w) => w.includes("smallest declared feature")) ?? null;
  const mirror = now === null ? null : now.fold !== "" ? `mirror ${now.fold}, folded in the solve` : now.mirror_stored !== "" ? `mirror ${now.mirror_stored}, the stored half` : "None";
  let bar: string;
  if (!changed) bar = "No changes";
  else if (entry?.status === "error") bar = entry.problem ?? "";
  else if (at === null || now === null) bar = "Sizing the solve at this pitch…";
  else bar = `${pitchNow} → ${pitch} mm: ${now.grid_text} → ${at.text}. Apply changes the geometry: the solved field is dropped (the cache keeps the old one).`;
  const apply = async () => {
    if (pitch === null) return;
    setApplyProblem(null);
    const env = await send("geometry.set_pitch", { pitch_mm: pitch });
    if (env.ok) setPitchText(null);
    else setApplyProblem(env.message);
  };
  return (
    <section className="panel-section grid-section" aria-label="Grid">
      <div className="grid-form">
        <label htmlFor={pitchId}>Grid pitch</label>
        <div className="grid-field">
          <span className="grid-input">
            <input id={pitchId} inputMode="decimal" value={shownPitch} aria-invalid={pitch === null || undefined} onChange={(e) => setPitchText(e.target.value)} />
            <span className="unit">mm per node</span>
          </span>
          <span className="muted small" data-sizing="now">
            {now === null ? "" : `Now ${now.pitch_mm} mm: ${now.grid_text} = ${now.n_nodes.toLocaleString("en-US")} nodes (${now.solver_label}).`}
          </span>
        </div>
        <HelpTip label="Grid pitch" text={pitchHelp} cost={null} />
        <label htmlFor={featId}>Smallest feature</label>
        <div className="grid-field">
          <span className="grid-input">
            <input id={featId} inputMode="decimal" value={featText} onChange={(e) => setFeatText(e.target.value)} />
            <span className="unit">mm, optional</span>
          </span>
          {cells !== null && (
            <span className={`small ${featWarn !== null ? "note-warn" : "muted"}`} data-sizing="feature">
              = {cells.toFixed(1)} cells{featWarn !== null ? `: ${featWarn}` : ""}
            </span>
          )}
        </div>
        <HelpTip label="Smallest feature" text={featHelp} cost={null} />
        <span>Mirror planes</span>
        <span className="muted small">{mirror === null ? "" : `${mirror}. Set in Solve › Symmetry.`}</span>
        <span />
      </div>
      <div className="change-bar">
        <span className={`change-summary${entry?.status === "error" && changed ? " field-error" : ""}`} data-grid-bar>
          {bar}
        </span>
        <span className="spacer" />
        <CmdButton action="grid-revert" label="Revert" disabledReason={changed ? null : "no changes"} onClick={() => setPitchText(null)}>
          Revert
        </CmdButton>
        <CmdButton
          command="geometry.set_pitch"
          label="Apply"
          className="btn-primary"
          disabledReason={!changed ? "no changes" : at === null ? "the cost is not stated yet" : null}
          title="geometry.set_pitch (one undoable command)"
          onClick={() => void apply()}
        >
          Apply
        </CmdButton>
      </div>
      {applyProblem !== null && (
        <p className="field-error small" role="alert">
          {applyProblem}
        </p>
      )}
    </section>
  );
}
