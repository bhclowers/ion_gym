// The field cache, as a dialog (CHARTER_ui 2a: housekeeping in dialogs), as
// on the R2_Cache board: one row per solved field (cache.list): the deck
// that produced it, its grid, electrodes, size, when it was created and its
// key, sortable by size and date (newest first), filtered by Find. Select
// rows to export them (cache.export, into the folder of the export step's
// folder row, board R21: the allowed folders, Other folder…, Browse… and
// the engine's check line; Browse… turns the dialog's body into the folder
// picker, Back or Escape returns; each entry is one cache.export) or remove
// them, after a confirmation naming them; Clear all empties the cache, after
// its own confirmation. Remove and Clear all are one job each (cache.remove
// with the keys chosen, cache.clear for the whole cache), shown with the
// app's job readout and Stop in the footer, the engine's progress note
// beside them; the dialog can be closed while it runs. As in every
// housekeeping dialog (CHARTER_ui 2a), its commands go out with the store's
// send and submit: nothing moves the user's workspace or pane, and each
// step's outcome (the export's count and folder, a purge's note, a refusal
// in the engine's words) shows in the footer until the selection changes.
// The list is read when the dialog opens and after every action.
//
// The date shown is `created`: `modified` moves every time the field is
// reused, so it does not say when the field was solved.

import { useCallback, useEffect, useId, useRef, useState } from "react";
import { formatBytes, formatNumber, formatWhen } from "../format";
import type { JobInfo } from "../protocol/types";
import { useApp, useAppStore } from "../state/context";
import { useFiles } from "../state/files";
import { isJobRunning } from "../state/store";
import { CmdButton } from "./CmdButton";
import { FolderRowFields, useFolderRow } from "./FolderField";
import { useBrowseFocus, useFolderPicker } from "./FolderPicker";
import { JobProgress } from "./TopBar";
import { Dialog } from "./ui";

// the folder row's key in the store's saveFolders and its save command
const EXPORT_DIALOG = "cache";
const EXPORT = "cache.export";
const REMOVE = "cache.remove";
const CLEAR = "cache.clear";
// the purge jobs this dialog starts and follows
const PURGES: readonly string[] = [REMOVE, CLEAR];
const DIALOG_TITLE = "Field cache";

const isPurge = (job: JobInfo | null): job is JobInfo => job !== null && PURGES.includes(job.name);

// A purge job's progress note, as the engine words it, or null.
function noteOf(job: JobInfo): string | null {
  const n = job.progress?.["note"];
  return typeof n === "string" ? n : null;
}

// A step's outcome in the footer: the engine's words, a problem marked as
// one.
interface Outcome {
  text: string;
  problem: boolean;
}

// How a purge job ended, in the engine's words: its result's note, else its
// error, else its status.
function outcomeOf(job: JobInfo): Outcome {
  const problem = job.status === "failed";
  const r = job.result as { note?: unknown } | null | undefined;
  if (r !== null && r !== undefined && typeof r.note === "string") return { text: r.note, problem };
  if (typeof job.error === "string" && job.error !== "") return { text: `${job.name} ${job.status}: ${job.error}`, problem };
  return { text: `${job.name} ${job.status}`, problem };
}

const entriesText = (n: number) => `${n} entr${n === 1 ? "y" : "ies"}`;

// How an export ended: how many entries went to the folder, and each one
// refused in the engine's words.
function exportOutcome(done: number, total: number, folder: string, refused: string[]): Outcome {
  const head = done === total ? `Exported ${entriesText(total)} to ${folder}.` : `Exported ${done} of ${entriesText(total)} to ${folder}.`;
  const history = done > 0 ? ` Recorded in History as ${EXPORT}.` : "";
  const tail = refused.length > 0 ? ` Refused: ${refused.join("; ")}` : "";
  return { text: `${head}${history}${tail}`, problem: refused.length > 0 };
}

// The purge job this dialog follows: one it started, or one it found
// running when it opened. `before` is the job record the store held when it
// was started (a newer purge record is this purge's). Submitted with the
// store's submit, so a refusal comes back here and goes to the footer; when
// the job ends, its outcome goes to the footer and the list is read again.
function usePurge(reload: () => Promise<void>, report: (o: Outcome | null) => void) {
  const store = useAppStore();
  const submit = useApp((s) => s.submit);
  const job = useApp((s) => s.job);
  const followed = useRef<{ before: JobInfo | null } | null>(null);
  const running = isPurge(job) && isJobRunning(job);
  if (running && followed.current === null) followed.current = { before: null };
  useEffect(() => {
    const f = followed.current;
    if (f === null || !isPurge(job) || job === f.before || isJobRunning(job)) return;
    followed.current = null;
    report(outcomeOf(job));
    void reload();
  }, [job, reload, report]);
  const start = async (name: string, args: Record<string, unknown>) => {
    report(null);
    followed.current = { before: store.getState().job };
    const env = await submit(name, args);
    if (env.ok) return;
    // refused at submission: no job of ours started
    followed.current = null;
    report({ text: `${name} ${env.kind}: ${env.message}`, problem: true });
  };
  return { job, running, start };
}

export interface CacheEntry {
  key: string;
  deck: string | null;
  produced_by?: string[];
  shape?: number[] | null;
  pitch_mm?: number | null;
  n_electrodes?: number | null;
  bytes?: number | null;
  arrays?: number | null;
  created?: string | null;
  modified?: string | null;
  descriptor?: string | null;
  problems?: string[];
}

interface Listing {
  entries: CacheEntry[];
  total_bytes?: number;
  root?: string;
}

type ListState = { kind: "loading" } | { kind: "ok"; listing: Listing } | { kind: "error"; message: string };

type SortKey = "deck" | "bytes" | "created";
type Sort = { key: SortKey; dir: "ascending" | "descending" };

function gridText(e: CacheEntry, precision: number): string {
  const shape = Array.isArray(e.shape) && e.shape.length > 0 ? e.shape.join(" × ") : null;
  const pitch = typeof e.pitch_mm === "number" ? `${formatNumber(e.pitch_mm, precision)} mm` : null;
  return [shape, pitch].filter((x) => x !== null).join(" · ") || (e.descriptor ?? "not recorded");
}

// What Find matches: the deck, every deck that used the entry, the grid
// and the key.
function haystack(e: CacheEntry, precision: number): string {
  return [e.deck ?? "", ...(e.produced_by ?? []), gridText(e, precision), e.descriptor ?? "", e.key].join(" ").toLowerCase();
}

function compare(a: CacheEntry, b: CacheEntry, sort: Sort): number {
  const sign = sort.dir === "ascending" ? 1 : -1;
  if (sort.key === "bytes") return sign * ((a.bytes ?? -1) - (b.bytes ?? -1));
  if (sort.key === "created") return sign * (a.created ?? "").localeCompare(b.created ?? "");
  return sign * (a.deck ?? "").localeCompare(b.deck ?? "");
}

function useListing() {
  const transport = useApp((s) => s.transport);
  const [state, setState] = useState<ListState>({ kind: "loading" });
  const reload = useCallback(async () => {
    setState({ kind: "loading" });
    try {
      const env = await transport.command("cache.list", {});
      if (!env.ok) {
        setState({ kind: "error", message: env.message });
        return;
      }
      const r = env.result as Partial<Listing> | null;
      if (r === null || !Array.isArray(r.entries)) {
        setState({ kind: "error", message: "cache.list returned no list of entries" });
        return;
      }
      setState({ kind: "ok", listing: r as Listing });
    } catch (e) {
      setState({ kind: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }, [transport]);
  useEffect(() => {
    void reload();
  }, [reload]);
  return { state, reload };
}

export function CacheDialog() {
  const open = useApp((s) => s.open.cache);
  return open ? <CacheDialogBody /> : null;
}

function CacheDialogBody() {
  const setOpen = useApp((s) => s.setOpen);
  const send = useApp((s) => s.send);
  const precision = useApp((s) => s.prefs.precision);
  const { state, reload } = useListing();
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const purge = usePurge(reload, setOutcome);
  const stopJob = useApp((s) => s.stopJob);
  const [find, setFind] = useState("");
  const [sort, setSort] = useState<Sort>({ key: "created", dir: "descending" });
  const [selected, setSelectedKeys] = useState<string[]>([]);
  const [step, setStep] = useState<"none" | "confirm-remove" | "confirm-clear" | "export">("none");
  const [busy, setBusy] = useState(false);
  // the export under way: entries sent of the total
  const [exporting, setExporting] = useState<{ done: number; total: number } | null>(null);
  // A new selection is a new task: the last step's outcome gives way to it.
  const setSelected = (next: string[] | ((old: string[]) => string[])) => {
    setOutcome(null);
    setSelectedKeys(next);
  };
  const [picking, setPicking] = useState(false);
  const findId = useId();
  const close = () => setOpen("cache", false);
  const places = useFiles().listing?.folders ?? [];
  const row = useFolderRow(EXPORT_DIALOG, EXPORT, places.find((f) => f.role === "outputs")?.path ?? null, places);
  const back = () => setPicking(false);
  const picker = useFolderPicker({
    active: picking,
    start: row.browseStart,
    forCommand: EXPORT,
    needWritable: true,
    onChoose: (c) => {
      row.choose(c);
      back();
    },
    onBack: back,
    backLabel: "Back",
    footNote: `Escape or Back: to ${DIALOG_TITLE}, the folder unchanged`,
  });
  useBrowseFocus(picking);

  const entries = state.kind === "ok" ? state.listing.entries : [];
  const shown = entries.filter((e) => find.trim() === "" || haystack(e, precision).includes(find.trim().toLowerCase())).sort((a, b) => compare(a, b, sort));
  const chosen = entries.filter((e) => selected.includes(e.key));
  const chosenBytes = chosen.reduce((n, e) => n + (e.bytes ?? 0), 0);
  const allShown = shown.length > 0 && shown.every((e) => selected.includes(e.key));
  const toggle = (k: string, on: boolean) => setSelected((old) => (on ? [...old, k] : old.filter((x) => x !== k)));
  const sortBy = (key: SortKey) => setSort((s) => ({ key, dir: s.key === key && s.dir === "descending" ? "ascending" : "descending" }));
  const ariaSort = (key: SortKey) => (sort.key === key ? sort.dir : "none");

  // Remove and Clear all start one purge job; the list is read again when
  // it ends (usePurge). Export sends one cache.export per entry and counts
  // the answers for the footer; no answer goes to the pane.
  const startPurge = async (name: string, args: Record<string, unknown>) => {
    setSelectedKeys([]);
    setStep("none");
    await purge.start(name, args);
  };
  const removeChosen = () => startPurge(REMOVE, { keys: chosen.map((e) => e.key) });
  const clearAll = () => startPurge(CLEAR, {});
  const exportChosen = async () => {
    const folder = row.folder;
    if (folder === null) return;
    setBusy(true);
    setOutcome(null);
    const refused: string[] = [];
    let done = 0;
    for (const [i, e] of chosen.entries()) {
      setExporting({ done: i, total: chosen.length });
      const env = await send(EXPORT, { key: e.key, out_dir: folder });
      if (env.ok) done += 1;
      else refused.push(`${e.key}: ${env.message}`);
    }
    // a folder written into is this dialog's last folder
    if (done > 0) row.remember();
    setExporting(null);
    setBusy(false);
    setStep("none");
    setOutcome(exportOutcome(done, chosen.length, folder, refused));
  };
  // Why Remove and Clear all wait: a step of this dialog, or any job (the
  // engine runs one at a time). Export waits only for a purge, whose
  // entries it could be reading.
  const job = purge.job;
  const purgeWhy = busy ? "a step is running" : isJobRunning(job) && job !== null ? `a job is running (${job.name})` : null;
  const exportWhy = busy ? "a step is running" : purge.running && job !== null ? `${job.name} is running` : null;
  // The footer's line: a running purge's note; else the export under way;
  // else the last step's outcome, until the selection changes; else the
  // selection.
  const selection = `${chosen.length} selected${chosen.length > 0 ? ` · ${formatBytes(chosenBytes)}` : ""}`;
  const status =
    purge.running && job !== null
      ? (noteOf(job) ?? `${job.name} running`)
      : exporting !== null
        ? `Exporting ${exporting.done + 1} of ${entriesText(exporting.total)} (${EXPORT})`
        : (outcome?.text ?? selection);

  const sortHeader = (key: SortKey, label: string, className?: string) => (
    <th scope="col" aria-sort={ariaSort(key)} className={className}>
      <button type="button" className="sort-btn" onClick={() => sortBy(key)}>
        {label}
        {sort.key === key && <span aria-hidden="true">{sort.dir === "descending" ? " ▾" : " ▴"}</span>}
      </button>
    </th>
  );

  const summary =
    state.kind === "ok"
      ? `${entries.length} solved field${entries.length === 1 ? "" : "s"}${typeof state.listing.total_bytes === "number" ? ` · ${formatBytes(state.listing.total_bytes)} on disk` : ""}`
      : "";

  if (picking) {
    return (
      <Dialog title={`${DIALOG_TITLE} · Choose a folder`} onClose={close} onEscape={back} className="cache-dialog" footer={picker.footer}>
        {picker.body}
      </Dialog>
    );
  }
  return (
    <Dialog
      title={DIALOG_TITLE}
      onClose={close}
      className="cache-dialog"
      footer={
        <>
          <span className={status === outcome?.text && outcome.problem ? "problem" : "muted"} role="status">
            {status}
          </span>
          {purge.running && (
            <>
              <JobProgress job={job} precision={precision} />
              <CmdButton action="job.stop" label="Stop" onClick={() => void stopJob()}>
                Stop
              </CmdButton>
            </>
          )}
          <span className="spacer" />
          <CmdButton
            command="cache.export"
            label="Export selected…"
            disabledReason={chosen.length === 0 ? "select the entries to export" : exportWhy}
            pressed={step === "export"}
            onClick={() => setStep(step === "export" ? "none" : "export")}
          >
            Export selected…
          </CmdButton>
          <CmdButton
            command={REMOVE}
            label={`Remove ${chosen.length} entr${chosen.length === 1 ? "y" : "ies"}…`}
            className="btn-danger"
            disabledReason={chosen.length === 0 ? "select the entries to remove" : purgeWhy}
            onClick={() => setStep("confirm-remove")}
          >
            Remove {chosen.length} entr{chosen.length === 1 ? "y" : "ies"}…
          </CmdButton>
          <CmdButton command={CLEAR} label="Clear all…" className="btn-danger-quiet" disabledReason={purgeWhy} onClick={() => setStep("confirm-clear")}>
            Clear all…
          </CmdButton>
        </>
      }
    >
      <div className="cache-head">
        <span className="muted">{summary}</span>
        <span className="spacer" />
        <label htmlFor={findId} className="muted small">
          Find
        </label>
        <input id={findId} type="search" placeholder="deck or grid" value={find} onChange={(e) => setFind(e.target.value)} />
      </div>
      {state.kind === "loading" && <p className="muted">Reading the cache.</p>}
      {state.kind === "error" && (
        <p className="problem" role="alert">
          The cache could not be listed: {state.message}
        </p>
      )}
      {state.kind === "ok" && entries.length === 0 && <p className="pane-empty">The cache is empty. Solving a deck stores its field here.</p>}
      {state.kind === "ok" && entries.length > 0 && (
        <div className="cache-scroll">
          <table className="data-table cache-table" aria-label="Cache entries">
            <thead>
              <tr>
                <th scope="col" className="cache-check">
                  <input
                    type="checkbox"
                    aria-label="Select all shown"
                    checked={allShown}
                    onChange={(e) => setSelected(e.target.checked ? Array.from(new Set([...selected, ...shown.map((x) => x.key)])) : selected.filter((k) => !shown.some((x) => x.key === k)))}
                  />
                </th>
                {sortHeader("deck", "Produced by")}
                <th scope="col">Grid</th>
                <th scope="col" className="num">
                  Electrodes
                </th>
                {sortHeader("bytes", "Size", "num")}
                {sortHeader("created", "Created")}
                <th scope="col">Key</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((e) => {
                const on = selected.includes(e.key);
                const others = (e.produced_by ?? []).filter((d) => d !== e.deck);
                return (
                  <tr key={e.key} data-cache-key={e.key} className={on ? "selected" : undefined}>
                    <td className="cache-check">
                      <input type="checkbox" aria-label={`Select ${e.deck ?? e.key}`} checked={on} onChange={(ev) => toggle(e.key, ev.target.checked)} />
                    </td>
                    <th scope="row" className="cache-deck" title={(e.produced_by ?? []).join("\n") || undefined}>
                      {e.deck ?? <span className="null">deck not recorded</span>}
                      {others.length > 0 && <span className="muted small"> and {others.length} more</span>}
                      {(e.problems ?? []).length > 0 && <span className="field-error small cache-problem">{(e.problems ?? []).join("; ")}</span>}
                    </th>
                    <td>{gridText(e, precision)}</td>
                    <td className="num">{typeof e.n_electrodes === "number" ? e.n_electrodes : <span className="null">not recorded</span>}</td>
                    <td className="num">{typeof e.bytes === "number" ? formatBytes(e.bytes) : <span className="null">not recorded</span>}</td>
                    <td title={e.modified !== undefined && e.modified !== null ? `last used ${formatWhen(e.modified)}` : undefined}>
                      {typeof e.created === "string" ? formatWhen(e.created) : <span className="null">not recorded</span>}
                    </td>
                    <td>
                      <code className="muted">{e.key}</code>
                    </td>
                  </tr>
                );
              })}
              {shown.length === 0 && (
                <tr>
                  <td colSpan={7} className="muted">
                    No entry matches "{find}".
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
      {step === "export" && (
        <div className="cache-step cache-export-step" role="group" aria-label="Export the selected entries">
          <div className="save-form">
            <FolderRowFields row={row} label="Folder to export to" onBrowse={() => setPicking(true)} />
          </div>
          <CmdButton
            command={EXPORT}
            label={`Export ${chosen.length} entr${chosen.length === 1 ? "y" : "ies"}`}
            className="btn-primary"
            disabledReason={row.folder === null ? "give a folder" : (row.saveWhy ?? exportWhy)}
            onClick={() => void exportChosen()}
          >
            Export {chosen.length}
          </CmdButton>
        </div>
      )}
      {step === "confirm-clear" && (
        <div className="cache-step cache-confirm" role="alertdialog" aria-label="Confirm clearing the cache">
          <p>
            Clear the whole field cache ({entries.length} entr{entries.length === 1 ? "y" : "ies"}
            {state.kind === "ok" && typeof state.listing.total_bytes === "number" ? `, ${formatBytes(state.listing.total_bytes)}` : ""}) and the
            fields held in memory? This can't be undone; every deck's next solve recomputes its field.
          </p>
          <div className="button-row">
            <button type="button" className="btn" onClick={() => setStep("none")}>
              Cancel
            </button>
            <CmdButton command={CLEAR} label="Clear the cache" className="btn-danger" disabledReason={purgeWhy} onClick={() => void clearAll()}>
              Clear the cache
            </CmdButton>
          </div>
        </div>
      )}
      {step === "confirm-remove" && (
        <div className="cache-step cache-confirm" role="alertdialog" aria-label="Confirm the removal">
          <p>
            Remove {chosen.length} cache entr{chosen.length === 1 ? "y" : "ies"}? This can't be undone; the next solve of each deck recomputes its field.
          </p>
          <ul className="cache-confirm-list">
            {chosen.map((e) => (
              <li key={e.key}>
                {e.deck ?? "deck not recorded"} <code className="muted">{e.key}</code>
              </li>
            ))}
          </ul>
          <div className="button-row">
            <button type="button" className="btn" onClick={() => setStep("none")}>
              Cancel
            </button>
            <CmdButton
              command={REMOVE}
              label={`Remove ${chosen.length} entr${chosen.length === 1 ? "y" : "ies"}`}
              className="btn-danger"
              disabledReason={purgeWhy}
              onClick={() => void removeChosen()}
            >
              Remove {chosen.length} entr{chosen.length === 1 ? "y" : "ies"}
            </CmdButton>
          </div>
        </div>
      )}
    </Dialog>
  );
}
