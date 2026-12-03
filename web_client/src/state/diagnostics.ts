// Diagnostics (board R7 Diagnostics): the Activity panel's Source filter,
// its empty texts, the client's own lines that go into the Copy diagnostics
// report, and what Copy says it copied. The report itself is the engine's
// (session.diagnostics); the client adds only the lines that never reached
// the engine. When the engine cannot be asked, the client's own record
// (offlineReport, board R11 Offline palette note).

import type { EngineState, Hello } from "../protocol/types";
import type { ActivityEntry, ErrorReport } from "./store";

// The sources a log line carries: the engine's output, a build's verbose
// lines, the memory log, the server's messages and this client's notes.
export const SOURCES = ["engine", "build", "memory", "server", "client"] as const;

// A line's clock time, as the Activity panel shows it.
export function clockOf(ms: number): string {
  const d = new Date(ms);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
}

// The sources to offer: the known ones, then any other the lines carry.
export function sourcesOf(lines: ActivityEntry[]): string[] {
  const extra = [...new Set(lines.map((l) => l.source))].filter((s) => !(SOURCES as readonly string[]).includes(s));
  return [...SOURCES, ...extra];
}

export function filterActivity(lines: ActivityEntry[], level: string, source: string): ActivityEntry[] {
  return lines.filter((l) => (level === "all" || l.level === level) && (source === "all" || l.source === source));
}

// What the panel says when no line shows: nothing yet, or nothing under the
// filters (with what to do about it).
export function emptyText(total: number, level: string, source: string, memoryLogOn: boolean): string {
  if (total === 0) return "Nothing yet. Lines arrive as commands run; the build log and the memory log add theirs here.";
  const what = [level, source].filter((x) => x !== "all").join(" ");
  const head = `No ${what} lines.`;
  if (source === "all") return head;
  if (source === "memory" && !memoryLogOn) return `${head} The memory log is off; switch it on above.`;
  return `${head} Choose another source.`;
}

// The client's own lines for the report: its Activity notes (source
// "client"), and the error the report was opened from when the engine never
// saw it (a failure in this client or its connection).
export function clientLines(activity: ActivityEntry[], fromError: ErrorReport | null): string[] {
  const lines = activity.filter((a) => a.source === "client").map((a) => `${clockOf(a.at)} ${a.level} ${a.text}`);
  if (fromError !== null && fromError.origin !== "engine") {
    const kind = fromError.kind === "refused" ? "Refused" : "Failed";
    lines.push(`${kind}: ${fromError.command}${fromError.type !== null ? ` (${fromError.type})` : ""}: ${fromError.message} [${fromError.origin}]`);
  }
  return lines;
}

// --- offline: the client's own record (board R11 Offline palette note) ---
// When the engine cannot be asked (the connection closed, or the server
// stopped), Copy diagnostics shows a record this client writes from what it
// holds: the last state the engine sent, every line it received, the
// errors, and how the connection ended. The one report the client words
// (charter 1c exception, granted by the PI): it keeps the engine's section
// names and line forms (engine/diagnostics.py _text), says plainly it is
// the client's record, gives each section's time of receipt, and never
// claims what it did not receive.

// The log lines the record shows, the newest last: as many as the engine's
// own report shows (engine/diagnostics.py LOG_SHOWN).
export const LOG_SHOWN = 50;

export type OfflineWhy = "closed" | "stopped";

// Why the engine cannot be asked now, or null when it can: the server has
// stopped, or the connection is closed.
export function offlineWhyOf(s: { stopped: unknown; connection: string }): OfflineWhy | null {
  if (s.stopped !== null) return "stopped";
  return s.connection === "closed" ? "closed" : null;
}

// Why the engine cannot be asked, in the words the buttons' tooltips use.
export function offlineWords(why: OfflineWhy): string {
  return why === "stopped" ? "the server has stopped" : "not connected";
}

// The dialog's note over the record.
export function offlineNote(why: OfflineWhy): string {
  return `The engine cannot be asked (${offlineWords(why)}): this is what this client holds.`;
}

// Copy diagnostics' tooltip while the engine cannot be asked.
export function offlineTitle(why: OfflineWhy): string {
  return `this client's own record: the engine cannot be asked (${offlineWords(why)})`;
}

export interface OfflineInput {
  // the client's clock at Copy (ms)
  now: number;
  why: OfflineWhy;
  // when the connection closed or the server stopped (ms); null: not seen
  endedAt: number | null;
  // the server's own words at its shutdown, when it sent them
  stoppedText: string | null;
  hello: Hello | null;
  state: EngineState | null;
  // when the last state arrived (ms)
  stateAt: number | null;
  activity: ActivityEntry[];
  errors: ErrorReport[];
}

function dateTimeOf(ms: number): string {
  const d = new Date(ms);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${clockOf(ms)}`;
}

// The record's text, in the engine report's forms.
export function offlineReport(r: OfflineInput): string {
  const at = (ms: number | null) => (ms === null ? "" : ` at ${clockOf(ms)}`);
  const out = [`ion_gym diagnostics · ${dateTimeOf(r.now)} (this client's own record: session.diagnostics could not be asked, ${offlineWords(r.why)})`];
  if (r.hello !== null) {
    out.push(`ion_gym ${r.hello.ion_gym} (as the server announced it)`);
    out.push(`front end: web protocol ${r.hello.protocol}`);
  }
  out.push(r.why === "stopped" ? `connection: the server stopped${at(r.endedAt)}${r.stoppedText ? `: ${r.stoppedText}` : ""}` : `connection: closed${at(r.endedAt)}`);
  const st = r.state;
  if (st === null) {
    out.push("engine: never answered; nothing was received from it");
  } else {
    const when = r.stateAt === null ? "" : `, ${clockOf(r.stateAt)}`;
    out.push(st.deck === null ? `deck: none loaded (as the engine last reported it${when})` : `deck: ${st.deck} (as the engine last reported it${when})`);
    out.push("pipeline (as last reported):");
    for (const [stage, s] of Object.entries(st.pipeline)) {
      if (s !== undefined) out.push(`  ${stage}: ${s.status}${s.reason ? ` (${s.reason})` : ""}`);
    }
    const sig = (st["signatures"] as Record<string, unknown> | undefined)?.["solve"];
    if (typeof sig === "string") out.push(`field: the deck's solve signature ${sig} (as last reported)`);
    if (st.memory != null) out.push(`memory: memory log ${st.memory.text} at ${st.memory.at} (as last reported)`);
  }
  out.push("");
  out.push(r.errors.length > 0 ? `errors (${r.errors.length}):` : "errors: none reported to this client");
  for (const e of r.errors) {
    out.push(`  ${e.kind === "refused" ? "Refused" : "Failed"}: ${e.command}${e.type !== null ? ` (${e.type})` : ""} [${e.origin}]`);
    out.push(`  ${e.message}`);
    if (e.traceback) out.push(...e.traceback.split("\n").map((l) => `    ${l}`));
  }
  const received = r.activity.filter((a) => a.source !== "client");
  const log = received.slice(-LOG_SHOWN);
  out.push("");
  out.push(`log (the last ${log.length} of ${received.length} lines this client received):`);
  out.push(...log.map((a) => `  ${clockOf(a.at)} ${a.level} ${a.source} ${a.text}`));
  const own = r.activity.filter((a) => a.source === "client");
  if (own.length > 0) {
    const shown = own.slice(-LOG_SHOWN);
    out.push("");
    out.push(`client (last ${shown.length} of ${own.length}):`);
    out.push(...shown.map((a) => `  ${clockOf(a.at)} ${a.level} ${a.text}`));
  }
  return out.join("\n");
}

// What Copy reports after copying the text (Copy diagnostics, and About's
// version line).
export function copiedText(text: string): string {
  const lines = text.split("\n").length;
  return `Copied ${lines} line${lines === 1 ? "" : "s"} (${(new TextEncoder().encode(text).length / 1024).toFixed(1)} KB).`;
}

// What Copy says when the browser has no clipboard, and when it refused.
export const NO_CLIPBOARD = "Copy is not available in this browser; select the text above instead.";
export function copyFailedText(e: unknown): string {
  return `Copy failed: ${String(e)}. Select the text above instead.`;
}
