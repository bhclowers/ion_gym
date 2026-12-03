// The one save dialog of board R6_Files, for the deck (deck.save), the Deck
// JSON tab's text (deck.save text, board R11 Deck files), the solved field
// (field.save), a run's trajectory file (run.save), a run's
// export (run.export) and an assembly (assembly.save, R6_Assemblies'
// Save instrument…): what is saved, the file name, the folder row of board
// R21 (the allowed folders, the last folder chosen here, Other folder…,
// Browse… and the engine's check line), the full path it writes, and two
// actions: Save, the primary, into the folder shown, and
// "Save to this computer…" beside it (the system's Save dialog where the
// browser has one; "Download to this computer" where it does not), with the
// engine's line saying, before the click, what that button does. The file
// name written is the engine's (files.save_name, asked once typing pauses:
// the save's ending added, or why the save would refuse the name, and what
// is sent to this computer), so the path shown, the "file exists" warning,
// the save itself and the file sent all use the name the engine writes.
// Browse… turns the dialog's body into the folder picker (R21 Q4, option
// A); Back or Escape returns with the folder unchanged. Its states: ready
// (with a warning when the file exists, from files.folders), nothing to
// save, saving (the seconds it has run), saved (with the path and the bytes
// written; Show in Files opens I/O › Files on the saved file's folder),
// refused (the engine's words); and sending to this computer: preparing
// (seconds), saving (bytes of the total, a bar, Stop), saved to this
// computer or handed to the browser (the name and the size), stopped, and
// refused by this computer (the browser's words). And the confirmation
// before File › Revert to the launch deck, naming the runs it drops.

import { useEffect, useId, useState } from "react";
import { formatBytes } from "../format";
import { useApp } from "../state/context";
import { useAssemblyShow } from "../state/assembly";
import { downloadReason, useDeckChanges, useDownloadsRefused, useFiles, type FolderInfo } from "../state/files";
import { parentOf } from "../state/folders";
import { useQuery } from "../state/queries";
import type { SaveTarget } from "../state/store";
import { CmdButton } from "./CmdButton";
import { FolderRowFields, useFolderRow, type FolderRowState } from "./FolderField";
import { useBrowseFocus, useFolderPicker } from "./FolderPicker";
import { Elapsed, isLocalBlock, produceBytes, toComputerLabel, toComputerLine, toComputerWords, ToComputerBar, useToComputer, type LocalBlock } from "./panels/FilesObjects";
import { Dialog } from "./ui";

type Status =
  | { kind: "ready" }
  | { kind: "saving"; since: number }
  | { kind: "saved"; path: string; text: string }
  | { kind: "refused"; message: string };

// how long typing pauses before the typed file name is checked
const NAME_CHECK_MS = 300;
// why Save waits while the typed name is being checked
const NAME_CHECKING = "the file name check has not answered yet";

// files.save_name's answer: the name the save writes, or why it would
// refuse the name given, and what is sent to this computer instead
interface SaveNameAnswer {
  name: string | null;
  problem: string | null;
  local: unknown;
}

// A save's result: the file written, every byte the save wrote (n_bytes)
// and each file it wrote, the one it is named for first (written).
interface SaveResult {
  path?: string;
  n_bytes?: number;
  written?: { path: string; n_bytes: number }[];
  notes?: string[];
}

interface SaveName {
  // The file name the engine writes; null while checking, on a problem,
  // and when no name is given.
  name: string | null;
  // Why Save waits on the name (the engine's refusal, or the check still
  // running), or null.
  why: string | null;
  // The engine's refusal of the name, shown under the field, or null.
  problem: string | null;
  // What is sent to this computer (files.save_name's local block), or null
  // with the reason the button waits (localWhy).
  local: LocalBlock | null;
  localWhy: string | null;
}

// why "Save to this computer…" waits when the File name row is empty: the
// system's Save dialog is opened with a name
const GIVE_A_NAME = "give a file name";

// The local block out of an answer, or why there is none.
function localOf(answer: SaveNameAnswer): { local: LocalBlock | null; localWhy: string | null } {
  return isLocalBlock(answer.local) ? { local: answer.local, localWhy: null } : { local: null, localWhy: "files.save_name gave no local block" };
}

// The name the save writes for the typed name (files.save_name, asked once
// typing pauses); kind: run.export's format, else null; text: the Deck JSON
// tab's text (deck.save of it may send a zip), else null. named false: the
// engine names the file (field.save): nothing is typed, and files.save_name
// is asked for the file sent to this computer once there is one to save
// (ready).
function useSaveName(command: string, typed: string, kind: string | null, text: string | null, named: boolean, ready: boolean): SaveName {
  const [settled, setSettled] = useState(typed);
  useEffect(() => {
    const t = setTimeout(() => setSettled(typed), NAME_CHECK_MS);
    return () => clearTimeout(t);
  }, [typed]);
  const asks = named ? settled !== "" : ready;
  const args = named ? { for_command: command, name: settled, ...(kind !== null ? { kind } : {}), ...(text !== null ? { text } : {}) } : { for_command: command };
  const entry = useQuery("files.save_name", asks ? args : null, true, true);
  if (!named) {
    // field.save: Save needs no name; only the file sent waits for it
    if (!ready) return { name: null, why: null, problem: null, local: null, localWhy: null };
    if (entry === undefined || entry.status === "loading") return { name: null, why: null, problem: null, local: null, localWhy: NAME_CHECKING };
    if (entry.status === "error") return { name: null, why: null, problem: null, local: null, localWhy: entry.problem ?? "files.save_name failed" };
    return { name: null, why: null, problem: null, ...localOf(entry.result as SaveNameAnswer) };
  }
  if (typed === "") return { name: null, why: null, problem: null, local: null, localWhy: GIVE_A_NAME };
  if (settled !== typed || entry === undefined || entry.status === "loading") return { name: null, why: NAME_CHECKING, problem: null, local: null, localWhy: NAME_CHECKING };
  if (entry.status === "error") {
    const problem = entry.problem ?? "files.save_name failed";
    return { name: null, why: problem, problem, local: null, localWhy: problem };
  }
  const answer = entry.result as SaveNameAnswer;
  return answer.problem !== null ? { name: null, why: answer.problem, problem: answer.problem, local: null, localWhy: answer.problem } : { name: answer.name, why: null, problem: null, ...localOf(answer) };
}

// The last part of a path (a written file's name).
function baseName(path: string): string {
  return path.slice(path.lastIndexOf("/") + 1);
}

// The size after "Saved <path>": the file's bytes, and when the save wrote
// more than one file (meshes beside a deck, a field's deck JSON), each
// other one by name and the bytes in all; empty when the engine gives none.
function sizeText(r: SaveResult): string {
  if (typeof r.n_bytes !== "number") return "";
  const files = r.written ?? [];
  const [first, ...rest] = files;
  if (first === undefined || rest.length === 0) return ` (${formatBytes(r.n_bytes)})`;
  const others = rest.map((f) => `${baseName(f.path)} (${formatBytes(f.n_bytes)})`).join(", ");
  return ` (${formatBytes(first.n_bytes)}) and ${rest.length} file${rest.length === 1 ? "" : "s"} beside it: ${others}; ${formatBytes(r.n_bytes)} in all`;
}

interface Spec {
  title: string;
  command: string;
  what: string;
  // A line under the title saying what the dialog writes, or null.
  intro?: string;
  // What the save writes besides the file, in the engine's words (board
  // R15_STL_after, Q1 A: a deck's cached meshes beside it); shown until saved.
  plan?: string | null;
  // The file name; null when the engine names the file (field.save).
  defaultName: string | null;
  defaultFolder: string | null;
  // Why there is nothing to save, or null.
  empty: string | null;
}

function folderOf(folders: FolderInfo[], role: string): string | null {
  return folders.find((f) => f.role === role)?.path ?? null;
}

function join(folder: string, name: string): string {
  return folder.endsWith("/") ? folder + name : `${folder}/${name}`;
}

function useSpec(target: SaveTarget, folders: FolderInfo[]): Spec {
  const deck = useApp((s) => s.state?.deck ?? null);
  const active = useApp((s) => s.state?.active ?? null);
  const runs = useApp((s) => s.state?.runs ?? []);
  const solve = useApp((s) => s.state?.pipeline?.["solve"] ?? null);
  const { changes } = useDeckChanges();
  const { show } = useAssemblyShow();
  if (target.what === "assembly") {
    // the instrument: the document with every stage's current deck inline
    // (R6_Assemblies); saved beside its own file, never into the examples
    const file = show?.file ?? null;
    const own = file !== null ? file.slice(0, file.lastIndexOf("/")) : null;
    const ownAllowed = own !== null && folders.some((f) => f.path === own && !f.read_only);
    return {
      title: "Save instrument",
      command: "assembly.save",
      what: `${show?.name ?? "the assembly"} · ${show?.chip.text ?? ""}`,
      defaultName: show?.file_name ?? "assembly.json",
      defaultFolder: ownAllowed ? own : folderOf(folders, "outputs"),
      empty: show === null ? "no assembly is loaded" : null,
    };
  }
  if (target.what === "deck") {
    const n = changes?.n_changes ?? null;
    const base = changes?.base ?? null;
    const since = base?.path ? ` since it was ${base.how} ${base.how === "saved" ? "to" : "from"} ${base.path}` : "";
    return {
      title: "Save deck",
      command: "deck.save",
      what: `${deck ?? "no deck"}${n !== null ? ` · ${n} change${n === 1 ? "" : "s"}${since}` : ""}`,
      defaultName: changes?.save_default.name ?? null,
      defaultFolder: changes?.save_default.folder ?? null,
      plan: changes?.save_default.plan ?? null,
      empty: deck === null ? "no deck is loaded" : null,
    };
  }
  if (target.what === "deckText") {
    // the Deck JSON tab's text (board R11 Deck files): deck.save text; the
    // loaded deck and its file stay as they are
    const d = changes?.save_text_default ?? null;
    return {
      title: "Save the JSON text",
      intro: "Writes the text of the Deck JSON tab as a deck file. The loaded deck is unchanged, and so is what I/O › Deck says it was loaded from.",
      command: "deck.save",
      what: target.note,
      defaultName: d?.name ?? "",
      defaultFolder: d?.folder ?? null,
      empty: deck === null ? "no deck is loaded" : null,
    };
  }
  if (target.what === "field") {
    return {
      title: "Save solved field",
      command: "field.save",
      what: `The solved field of ${deck ?? "no deck"}, with its deck JSON beside it`,
      defaultName: null,
      defaultFolder: folderOf(folders, "fields"),
      empty: deck === null ? "no deck is loaded" : solve !== null && solve.status !== "fresh" ? `field.save needs the deck's solved field: the solve is ${solve.status} (${solve.reason})` : null,
    };
  }
  const run = target.run ?? active;
  const empty = runs.length === 0 ? "no run is stored: fly the ions first" : null;
  if (target.what === "run") {
    return {
      title: "Save run",
      command: "run.save",
      what: `Run ${run ?? "(the active one)"} as a trajectory file`,
      defaultName: "",
      defaultFolder: folderOf(folders, "trajectories"),
      empty,
    };
  }
  return { title: "Export run", command: "run.export", what: `Run ${run ?? "(the active one)"}`, defaultName: "", defaultFolder: folderOf(folders, "outputs"), empty };
}

// The folder Show in Files opens, with the engine's label: the folder the
// dialog checked, an allowed folder, or the path itself.
function savedFolder(path: string, row: FolderRowState, folders: FolderInfo[]): { path: string; label: string } {
  if (row.folder === path && row.label !== null) return { path, label: row.label };
  return { path, label: folders.find((f) => f.path === path)?.label ?? path };
}

function SaveDialogBody({ target }: { target: SaveTarget }) {
  const close = useApp((s) => s.closeSave);
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const setSection = useApp((s) => s.setSection);
  const setFilesFolder = useApp((s) => s.setFilesFolder);
  const active = useApp((s) => s.state?.active ?? null);
  const { listing } = useFiles();
  const folders = listing?.folders ?? [];
  const spec = useSpec(target, folders);
  const refused = useDownloadsRefused();
  const ids = { name: useId(), msg: useId(), nameCheck: useId() };
  const [name, setName] = useState<string | null>(null);
  const [format, setFormat] = useState<"csv" | "npz">("csv");
  const [dtype, setDtype] = useState<"float64" | "float32">("float64");
  const [status, setStatus] = useState<Status>({ kind: "ready" });
  const [picking, setPicking] = useState(false);
  const row = useFolderRow(target.what, spec.command, spec.defaultFolder, folders);
  const back = () => setPicking(false);
  const picker = useFolderPicker({
    active: picking,
    start: row.browseStart,
    forCommand: spec.command,
    needWritable: true,
    onChoose: (c) => {
      row.choose(c);
      back();
    },
    onBack: back,
    backLabel: "Back",
    footNote: `Escape or Back: to ${spec.title}, the folder unchanged`,
  });
  useBrowseFocus(picking);
  const shownName = name ?? spec.defaultName ?? "";
  const run = target.what === "run" || target.what === "export" ? (target.run ?? active) : null;
  const folder = row.folder;
  const fileName = shownName.trim();
  // the name the engine writes (its ending added), never the typed one
  const saveName = useSaveName(spec.command, fileName, target.what === "export" ? format : null, target.what === "deckText" ? target.text : null, spec.defaultName !== null, spec.empty === null);
  const door = useToComputer();
  const written = saveName.name;
  const path = spec.defaultName === null || written === null || folder === null ? null : join(folder, written);
  const exists = path !== null && written !== null && row.files.includes(written);

  // The arguments of the command that saves on the server.
  const saveArgs = (): Record<string, unknown> | string => {
    if (folder === null) return "give a folder";
    if (target.what === "field") return { directory: folder };
    if (saveName.why !== null) return saveName.why;
    if (target.what === "run") {
      const a: Record<string, unknown> = run !== null ? { name: run } : {};
      if (path !== null) a["path"] = path;
      else if (folderOf(folders, "trajectories") !== folder) return "give a file name (empty: run.save names it, in the trajectories folder)";
      if (dtype !== "float64") a["dtype"] = dtype;
      return a;
    }
    if (path === null) return "give a file name";
    if (target.what === "deck" || target.what === "assembly") return { path };
    if (target.what === "deckText") return { path, text: target.text };
    const a: Record<string, unknown> = { kind: format, path };
    if (run !== null) a["name"] = run;
    if (format === "npz" && dtype !== "float64") a["dtype"] = dtype;
    return a;
  };
  const args = saveArgs();
  const saveWhy = spec.empty ?? row.saveWhy ?? (typeof args === "string" ? args : status.kind === "saving" ? "saving" : door.busyWhy);

  // The arguments of the same command sent to this computer: no folder,
  // the File name row's name as the engine writes it (field.save names its
  // own file).
  const sendArgs = (): Record<string, unknown> | string => {
    if (target.what === "field") return { send: true };
    if (saveName.localWhy !== null || written === null) return saveName.localWhy ?? NAME_CHECKING;
    if (target.what === "deck" || target.what === "assembly") return { filename: written };
    if (target.what === "deckText") return { text: target.text, filename: written };
    const a: Record<string, unknown> = target.what === "run" ? { send: true, filename: written } : { kind: format, filename: written };
    if (run !== null) a["name"] = run;
    if ((target.what === "run" || format === "npz") && dtype !== "float64") a["dtype"] = dtype;
    return a;
  };
  const toArgs = sendArgs();
  const local = saveName.local;
  const toLabel = toComputerLabel(null);
  const toWhy = spec.empty ?? downloadReason(refused) ?? (typeof toArgs === "string" ? toArgs : null) ?? (local === null ? (saveName.localWhy ?? NAME_CHECKING) : null) ?? (status.kind === "saving" ? "saving" : door.busyWhy);

  // Save to this computer… (or Download to this computer): the one helper
  // every door uses; a cancel in the system's Save dialog leaves the dialog
  // as it was, the focus back on this button
  const toComputer = async () => {
    if (typeof toArgs === "string" || toWhy !== null || local === null) return;
    setStatus({ kind: "ready" });
    const end = await door.start({
      transport,
      command: spec.command,
      local: () => Promise.resolve(local),
      produce: () => produceBytes(send, spec.command, toArgs),
    });
    if (end === "cancelled") document.querySelector<HTMLElement>(".save-dialog [data-action=to-computer]")?.focus();
  };

  const save = async () => {
    if (typeof args === "string" || saveWhy !== null) return;
    door.clear();
    setStatus({ kind: "saving", since: Date.now() });
    const env = await send(spec.command, args);
    if (!env.ok) {
      setStatus({ kind: "refused", message: env.message });
      return;
    }
    // a typed folder saved into is this dialog's last folder (R21 Q6)
    row.remember();
    const r = env.result as SaveResult;
    const where = r.path ?? path ?? "";
    const size = sizeText(r);
    const notes = (r.notes ?? []).join(" ");
    const after =
      target.what === "deck"
        ? " Recorded in History as deck.save; the deck now counts as saved."
        : target.what === "deckText"
          ? " Recorded in History as deck.save."
        : target.what === "assembly"
          ? " Recorded in History as assembly.save; the assembly now counts as saved."
          : ` Recorded in History as ${spec.command}.`;
    setStatus({ kind: "saved", path: where, text: `Saved ${where}${size}.${after}${notes !== "" ? ` ${notes}` : ""}` });
  };

  // I/O › Files on the saved file's folder (R21 Q8)
  const showInFiles = (saved: string) => {
    setFilesFolder(savedFolder(parentOf(saved), row, folders));
    close();
    setWorkspace("load");
    setSection("load", "files");
  };

  const sent = door.status;
  const sentWords = toComputerWords(sent, spec.command);
  const sentDone = sent.kind === "saved" || sent.kind === "handed";
  let msg: { head: string; text: string; tone: string; count?: string | null } | null = null;
  if (sentWords !== null) msg = sentWords;
  else if (status.kind === "saving") msg = { head: "Saving…", text: `${spec.command}: writing ${path ?? "the file"}.`, tone: "busy" };
  else if (status.kind === "saved") msg = { head: "Saved", text: status.text, tone: "ok" };
  else if (status.kind === "refused") msg = { head: `${spec.command} refused`, text: status.message, tone: "err" };
  else if (spec.empty !== null) msg = { head: "Nothing to save", text: spec.empty, tone: "info" };
  else if (exists) msg = { head: "A file with this name exists", text: "Save replaces it. Change the name to keep both.", tone: "warn" };
  const msgState = sent.kind !== "idle" ? `to-computer-${sent.kind}` : status.kind === "ready" ? (spec.empty !== null ? "empty" : exists ? "exists" : "ready") : status.kind;
  // the line before the click: what the second button does in this browser
  // (the engine's sentence, picked by the feature found), and what one file
  // stands for when the save writes several
  const line = local !== null && spec.empty === null && !door.busy && !sentDone ? `${toComputerLine(local)}${local.several !== null ? ` ${local.several}` : ""}` : null;

  const footer =
    sentDone ? (
      <>
        <span className="spacer" />
        <button type="button" className="btn btn-primary" data-action="done" autoFocus onClick={close}>
          Done
        </button>
      </>
    ) : door.busy ? (
      <>
        <span className="spacer" />
        <button type="button" className="btn" data-action="stop" autoFocus onClick={door.stop}>
          Stop
        </button>
        <CmdButton command={spec.command} label="Save" className="btn-primary" disabledReason={saveWhy} onClick={() => void save()}>
          Save
        </CmdButton>
      </>
    ) : status.kind === "saved" ? (
      <>
        <span className="spacer" />
        <CmdButton action="copy-path" label="Copy path" onClick={() => void navigator.clipboard?.writeText(status.path)}>
          Copy path
        </CmdButton>
        <CmdButton action="show-in-files" label="Show in Files" onClick={() => showInFiles(status.path)}>
          Show in Files
        </CmdButton>
        <CmdButton action="done" label="Done" className="btn-primary" onClick={close}>
          Done
        </CmdButton>
      </>
    ) : (
      <>
        <span className="muted small dialog-foot-note">
          {target.what === "field" ? "A field is saved from the cache, never solved again to save it. Save writes into the folder above, where I/O › Files finds it." : "Save writes into the folder above, where I/O › Files finds it."}
        </span>
        <span className="spacer" />
        <button type="button" className="btn" onClick={close}>
          Cancel
        </button>
        <CmdButton action="to-computer" label={toLabel} disabledReason={toWhy} onClick={() => void toComputer()}>
          {toLabel}
        </CmdButton>
        <CmdButton command={spec.command} label={status.kind === "saving" ? "Saving…" : "Save"} className="btn-primary" disabledReason={saveWhy} onClick={() => void save()}>
          {status.kind === "saving" ? "Saving…" : "Save"}
        </CmdButton>
      </>
    );

  if (picking) {
    return (
      <Dialog title={`${spec.title} · Choose a folder`} onClose={close} onEscape={back} className="save-dialog" footer={picker.footer}>
        {picker.body}
      </Dialog>
    );
  }
  // Escape does not close the dialog while bytes are being written: Stop
  // does, so a transfer is never left running behind a closed dialog by a
  // stray key; the no-op is deliberate
  const holdEscape = door.busy ? () => undefined : undefined;
  return (
    <Dialog title={spec.title} onClose={close} onEscape={holdEscape} className="save-dialog" footer={footer}>
      <p className="muted small">{spec.command}</p>
      {spec.intro !== undefined && (
        <p className="muted small" data-save-intro>
          {spec.intro}
        </p>
      )}
      <div className="save-form">
        <span>What</span>
        <span>{spec.what}</span>
        {target.what === "export" && (
          <>
            <span>Format</span>
            <div className="segmented-btns" role="radiogroup" aria-label="Format">
              {(["csv", "npz"] as const).map((f) => (
                <button key={f} type="button" role="radio" aria-checked={format === f} className="seg-btn" onClick={() => setFormat(f)}>
                  {f.toUpperCase()}
                </button>
              ))}
            </div>
            <span>Number type</span>
            <div className="segmented-btns" role="radiogroup" aria-label="Number type">
              {(["float64", "float32"] as const).map((d) => (
                <button key={d} type="button" role="radio" aria-checked={dtype === d} aria-disabled={format !== "npz" || undefined} className="seg-btn" title={format !== "npz" ? "CSV is written in full float64" : undefined} onClick={() => format === "npz" && setDtype(d)}>
                  {d}
                </button>
              ))}
            </div>
          </>
        )}
        {target.what === "run" && (
          <>
            <span>Number type</span>
            <div className="segmented-btns" role="radiogroup" aria-label="Number type">
              {(["float64", "float32"] as const).map((d) => (
                <button key={d} type="button" role="radio" aria-checked={dtype === d} className="seg-btn" onClick={() => setDtype(d)}>
                  {d}
                </button>
              ))}
            </div>
          </>
        )}
        <label htmlFor={ids.name}>File name</label>
        {spec.defaultName === null ? (
          <span className="muted small">Named by {spec.command} from the deck's name and its field key</span>
        ) : (
          <input id={ids.name} value={shownName} aria-invalid={saveName.problem !== null || undefined} aria-describedby={saveName.problem !== null ? ids.nameCheck : undefined} onChange={(e) => setName(e.target.value)} />
        )}
        {saveName.problem !== null && (
          <>
            <span />
            <span id={ids.nameCheck} className="small field-error" role="status" data-name-check>
              {saveName.problem}
            </span>
          </>
        )}
        <FolderRowFields row={row} label="Folder" onBrowse={() => setPicking(true)} />
        <span>Writes</span>
        <span className="mono small file-path" data-writes>
          {path ?? (folder === null ? "—" : spec.defaultName === null ? `${folder}/…` : "")}
        </span>
      </div>
      {spec.plan != null && status.kind !== "saved" && (
        <p className="muted small" data-save-plan>
          {spec.plan}
        </p>
      )}
      {line !== null && (
        <div className="save-msg save-msg-info" data-to-computer-line>
          <strong>{toLabel}</strong>
          <div>{line}</div>
        </div>
      )}
      {msg !== null && (
        <div id={ids.msg} className={`save-msg save-msg-${msg.tone}`} data-save-state={msgState}>
          <div role="status">
            <strong>{msg.head}</strong>
            {sent.kind === "idle" && status.kind === "saving" && <Elapsed since={status.since} />}
            {sent.kind === "preparing" && <Elapsed since={sent.since} />}
            {msg.count != null && (
              <span className="to-computer-count" aria-hidden="true" data-to-computer-count>
                {msg.count}
              </span>
            )}
            {msg.text !== "" && <div>{msg.text}</div>}
          </div>
          <ToComputerBar s={sent} />
        </div>
      )}
    </Dialog>
  );
}

export function SaveDialog() {
  const target = useApp((s) => s.saveDialog);
  if (target === null) return null;
  return <SaveDialogBody key={JSON.stringify(target)} target={target} />;
}

// File › Revert to the launch deck: what goes back and the runs it drops.
export function RevertDialog() {
  const open = useApp((s) => s.revertConfirm);
  const launch = useApp((s) => s.state?.launch ?? null);
  const runs = useApp((s) => s.state?.runs ?? []);
  const cancel = useApp((s) => s.cancelRevert);
  const confirm = useApp((s) => s.confirmRevert);
  if (!open) return null;
  const n = runs.length;
  const label = n === 0 ? "Revert" : `Revert and drop ${n} run${n === 1 ? "" : "s"}`;
  return (
    <Dialog
      role="alertdialog"
      title="Revert to the launch deck?"
      onClose={cancel}
      initialFocus="[data-action=cancel-revert]"
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" data-action="cancel-revert" onClick={cancel}>
            Cancel
          </button>
          <button type="button" className="btn btn-danger" data-command="session.revert_launch" onClick={() => void confirm()}>
            {label}
          </button>
        </>
      }
    >
      <p>
        The deck goes back to <strong>{launch?.name ?? "the launch deck"}</strong> as it was when the session started
        {launch?.loaded_from ? ` (${launch.loaded_from})` : ""}. Undo brings the current deck back.
      </p>
      {n === 0 ? (
        <p className="muted">No run is stored, so none is dropped.</p>
      ) : (
        <p data-revert-runs>
          {n} stored run{n === 1 ? " is" : "s are"} dropped, which Undo does not bring back: {runs.join(", ")}.
        </p>
      )}
    </Dialog>
  );
}
