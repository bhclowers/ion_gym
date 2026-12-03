// The error dialog (every refused and failed envelope, the engine's message
// verbatim), the confirmation before a destructive command, the help
// dialog, and the notices about preferences and layout.

import { IconX } from "@tabler/icons-react";
import { COST_LINE, KINDS, KIND_HELP, firstLine } from "../state/commands";
import { useApp } from "../state/context";
import { offlineTitle, offlineWhyOf } from "../state/diagnostics";
import { WORKSPACES, WORKSPACE_HELP, WORKSPACE_LABEL, workspaceKey } from "../state/workspaces";
import { Dialog, ICON_SIZE, ICON_STROKE } from "./ui";

const ORIGIN_NOTE = {
  engine: "The engine's message:",
  client: "This client's message:",
  transport: "The connection's message:",
} as const;

// The number of frames in an engine traceback, as Python prints them.
function framesIn(traceback: string): number {
  return traceback.split("\n").filter((l) => l.startsWith("  File ")).length;
}

export function ErrorDialog() {
  const errors = useApp((s) => s.errors);
  const dismiss = useApp((s) => s.dismissError);
  // --- track D: diagnostics --- (Copy diagnostics replaces the error-only
  // Copy: one report, board R7 Diagnostics)
  const openDiagnostics = useApp((s) => s.openDiagnostics);
  // Offline, Copy diagnostics opens this client's own record (board R11
  // Offline palette note), never off.
  const offline = useApp(offlineWhyOf);
  const hasReport = useApp((s) => s.command("session.diagnostics") !== undefined);
  const err = errors[0];
  if (err === undefined) return null;
  const title = err.kind === "refused" ? `Refused: ${err.command}` : `Failed: ${err.command}`;
  const close = () => dismiss();
  const reportOff = offline === null && !hasReport ? "session.diagnostics is not in the engine's registry" : null;
  const reportTitle = offline !== null ? offlineTitle(offline) : (reportOff ?? undefined);
  return (
    <Dialog
      role="alertdialog"
      className="error-dialog"
      title={title}
      onClose={close}
      initialFocus="[data-action=close-error]"
      footer={
        <>
          {errors.length > 1 && <span className="muted">{errors.length - 1} more after this one</span>}
          <span className="muted small">Copy diagnostics adds this error to the session's report.</span>
          <span className="spacer" />
          <button
            type="button"
            className="btn"
            data-action="copy-diagnostics"
            aria-disabled={reportOff !== null || undefined}
            title={reportTitle}
            onClick={() => {
              if (reportOff === null) void openDiagnostics(err);
            }}
          >
            Copy diagnostics
          </button>
          <button type="button" className="btn btn-primary" data-action="close-error" onClick={close}>
            Close
          </button>
        </>
      }
    >
      <p className="error-kind" data-kind={err.kind}>
        {err.kind === "refused" ? "The command was refused." : "The command failed."}
        {err.type !== null && (
          <>
            {" "}
            Type: <code className="error-type">{err.type}</code>
          </>
        )}
      </p>
      <p className="muted small">{ORIGIN_NOTE[err.origin]}</p>
      <pre className="error-message">{err.message}</pre>
      {err.traceback !== undefined && err.traceback !== "" && (
        <details className="error-traceback">
          <summary>The engine's traceback (last {framesIn(err.traceback)} frames)</summary>
          <pre>{err.traceback}</pre>
        </details>
      )}
    </Dialog>
  );
}

export function ConfirmDialog() {
  const confirm = useApp((s) => s.confirm);
  const info = useApp((s) => (s.confirm === null ? undefined : s.command(s.confirm.name)));
  const ok = useApp((s) => s.confirmRun);
  const cancel = useApp((s) => s.cancelConfirm);
  if (confirm === null) return null;
  return (
    <Dialog
      role="alertdialog"
      title={`Run ${confirm.name}?`}
      onClose={cancel}
      initialFocus="[data-action=cancel]"
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" data-action="cancel" onClick={cancel}>
            Cancel
          </button>
          <button type="button" className="btn btn-danger" data-command={confirm.name} aria-label={`Confirm ${confirm.name}`} onClick={ok}>
            Run {confirm.name}
          </button>
        </>
      }
    >
      <p>
        <code>{confirm.name}</code> is destructive: it deletes something that Undo does not bring back.
      </p>
      {info !== undefined && <p className="muted">{firstLine(info.doc)}</p>}
    </Dialog>
  );
}

export function QuitDialog() {
  const quit = useApp((s) => s.quitConfirm);
  const confirm = useApp((s) => s.confirmQuit);
  const cancel = useApp((s) => s.cancelQuit);
  if (quit === null) return null;
  return (
    <Dialog
      role="alertdialog"
      title="Quit ion_gym?"
      onClose={cancel}
      initialFocus="[data-action=cancel-quit]"
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" data-action="cancel-quit" onClick={cancel}>
            Cancel
          </button>
          <button type="button" className="btn btn-danger" data-command="shutdown" aria-label="Confirm quit" onClick={() => void confirm()}>
            Quit
          </button>
        </>
      }
    >
      <p>The server stops; unsaved changes to the deck are lost.</p>
      {quit.job !== null && (
        <p className="quit-job" data-job={quit.job}>
          <code>{quit.job}</code> is running; quitting stops it.
        </p>
      )}
    </Dialog>
  );
}

export function HelpDialog() {
  const open = useApp((s) => s.open.help);
  const workspace = useApp((s) => s.workspace);
  const setOpen = useApp((s) => s.setOpen);
  if (!open) return null;
  return (
    <Dialog title="Help" onClose={() => setOpen("help", false)} className="help-dialog">
      <h3 className="section-title">{WORKSPACE_LABEL[workspace]}</h3>
      <p>{WORKSPACE_HELP[workspace]}</p>
      <h3 className="section-title">Keys</h3>
      <dl className="readout">
        <div className="readout-row">
          <dt>Ctrl+K / Cmd+K</dt>
          <dd>the command palette</dd>
        </div>
        <div className="readout-row">
          <dt>1 to {WORKSPACES.length}</dt>
          <dd>open a workspace, in tab order, with its parameters shown: its maximized view restored and a folded parameter column unfolded, as a click on its tab does (outside text fields)</dd>
        </div>
        <div className="readout-row">
          <dt>Ctrl+Z / Cmd+Z</dt>
          <dd>Undo (outside text fields)</dd>
        </div>
        <div className="readout-row">
          <dt>Ctrl+Shift+Z / Cmd+Shift+Z</dt>
          <dd>Redo (outside text fields)</dd>
        </div>
        <div className="readout-row">
          <dt>Escape</dt>
          <dd>closes a dialog or panel</dd>
        </div>
        <div className="readout-row">
          <dt>V / Shift+V</dt>
          <dd>in the View, step to the next or the previous view, wrapping, views not drawn skipped; a maximized view maximizes the next (outside text fields)</dd>
        </div>
        <div className="readout-row">
          <dt>Arrow keys</dt>
          <dd>move between the workspace tabs and the result tabs (Left, Right), in the browser tree and the palette (Up, Down)</dd>
        </div>
      </dl>
      <h3 className="section-title">Settings and the ? buttons</h3>
      <p>
        Each workspace lists its sections on the left; the selected section shows its settings, filled with the deck's current values. A changed
        field is marked with •; Apply sends only the changed fields as one command (one Undo step), and Revert restores the deck's values. Results
        open in their tab on the right.
      </p>
      <p>
        The ? beside a field shows, on hover or keyboard focus, the engine's help for it and what a change costs: "{COST_LINE["raster"]}", "
        {COST_LINE["weights"]}" or "{COST_LINE["fly"]}".
      </p>
      <h3 className="section-title">Command kinds</h3>
      <dl className="readout">
        {KINDS.map((k) => (
          <div key={k} className="readout-row">
            <dt>
              <span className={`kind kind-${k}`}>{k}</span>
            </dt>
            <dd>{KIND_HELP[k]}</dd>
          </div>
        ))}
      </dl>
      <h3 className="section-title">Workspaces</h3>
      <dl className="readout">
        {WORKSPACES.map((w) => (
          <div key={w} className="readout-row" data-workspace={w}>
            <dt>
              {WORKSPACE_LABEL[w]} <kbd className="key-hint">{workspaceKey(w)}</kbd>
            </dt>
            <dd>{WORKSPACE_HELP[w]}</dd>
          </div>
        ))}
      </dl>
    </Dialog>
  );
}

export function Notices() {
  const notices = useApp((s) => s.notices);
  const dismiss = useApp((s) => s.dismissNotice);
  if (notices.length === 0) return null;
  return (
    <div className="notices" role="status" aria-label="Notices">
      {notices.map((n, i) => (
        <div key={n} className="notice">
          <span>{n}</span>
          <button type="button" className="icon-btn" aria-label="Dismiss this notice" onClick={() => dismiss(i)}>
            <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
          </button>
        </div>
      ))}
    </div>
  );
}
