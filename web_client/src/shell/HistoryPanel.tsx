// The history panel: the session's history as the script the engine
// exports (GET /api/script), one recorded command per line, with the
// server's note where it gave one (a save sent "to this computer"). A path
// in a folder the server knows reads as the engine names it (the entry's
// `shown`: "examples/einzel_round_r-z.json"); the line's tooltip and its
// copy keep the exact path. Copy all in the header copies the commands as
// sent, one per line; each line's own button copies that command.

import { IconX } from "@tabler/icons-react";
import { useEffect, useRef } from "react";
import { displayStep, formatArgs, formatInStep, isDisplayForm } from "../format";
import type { ScriptEntry } from "../protocol/types";
import { useApp } from "../state/context";
import { CopyAllButton, CopyLineButton, CopyStatus, useCopyText } from "./CopyText";
import { ICON_SIZE, ICON_STROKE } from "./ui";

// A recorded command as one line of plain text, as it was sent: its name
// and its exact arguments in base units (formatArgs, the line's tooltip),
// then the server's note in parentheses where it gave one.
export function historyLine(e: { cmd: string; args: Record<string, unknown>; note?: string }): string {
  const args = formatArgs(e.args);
  return `${e.cmd}${args !== "" ? ` ${args}` : ""}${e.note !== undefined ? ` (${e.note})` : ""}`;
}

export function HistoryPanel() {
  const open = useApp((s) => s.open.history);
  const script = useApp((s) => s.script);
  const problem = useApp((s) => s.scriptProblem);
  const refresh = useApp((s) => s.refreshScript);
  const setOpen = useApp((s) => s.setOpen);
  const registry = useApp((s) => s.registry);
  const precision = useApp((s) => s.prefs.precision);
  const ref = useRef<HTMLElement>(null);
  const { message, copy } = useCopyText();
  // An argument the engine declares a display form for reads in its step
  // ("frequency_hz=2 MHz"); a path the engine names from its folder reads
  // in that form (the entry's `shown`); the exact call, in base units with
  // full paths, is the tooltip.
  const shownArgs = (e: ScriptEntry) =>
    Object.entries(e.args)
      .map(([k, v]) => {
        const named = e.shown?.[k];
        if (named !== undefined) return `${k}=${JSON.stringify(named)}`;
        const form = registry.find((c) => c.name === e.cmd)?.schema.properties[k]?.["x-display"];
        const step = typeof v === "number" && isDisplayForm(form) ? displayStep(form, v) : null;
        return `${k}=${step !== null && typeof v === "number" ? formatInStep(v, step, precision) : JSON.stringify(v)}`;
      })
      .join(", ");

  useEffect(() => {
    if (!open) return;
    void refresh();
    ref.current?.focus();
  }, [open, refresh]);

  if (!open) return null;
  const lines = (script ?? []).map(historyLine);
  const nothing = script === null ? (problem !== null ? "the history could not be read" : "the history is being read") : script.length === 0 ? "nothing is recorded yet" : null;
  return (
    <aside
      className="history-panel"
      aria-label="History"
      tabIndex={-1}
      ref={ref}
      onKeyDown={(e) => e.key === "Escape" && setOpen("history", false)}
    >
      <header className="dialog-head">
        <h2>History script</h2>
        <CopyAllButton label="Copy all commands" lines={lines} reason={nothing} copy={copy} />
        <button type="button" className="icon-btn" aria-label="Close the history" onClick={() => setOpen("history", false)}>
          <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
        </button>
      </header>
      {problem !== null && <p className="problem">The history could not be read: {problem}</p>}
      {script === null && problem === null && <p className="muted">Reading the history.</p>}
      {script !== null && script.length === 0 && <p className="muted">Nothing recorded yet.</p>}
      {script !== null && script.length > 0 && (
        <ol className="script copy-lines">
          {script.map((e, i) => (
            <li key={i}>
              <code className="script-cmd">{e.cmd}</code>{" "}
              <span className="script-args" title={`sent: ${formatArgs(e.args)}`}>
                {shownArgs(e)}
              </span>
              {e.note !== undefined && (
                <span className="script-note muted" data-script-note>
                  {" "}
                  ({e.note})
                </span>
              )}
              <CopyLineButton label={`Copy command ${i + 1}`} text={lines[i]!} copy={copy} />
            </li>
          ))}
        </ol>
      )}
      <CopyStatus message={message} />
    </aside>
  );
}
