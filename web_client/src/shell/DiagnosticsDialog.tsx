// Copy diagnostics (board R7 Diagnostics): the engine's report
// (session.diagnostics, with the client's own lines) shown before it is
// copied, so it can be read first and selected by hand when the clipboard
// is not available. Opened from the Activity panel and from the error
// dialog. When the engine cannot be asked, this client's own record, under
// a note saying so (board R11 Offline palette note).

import { useState } from "react";
import { useApp } from "../state/context";
import { NO_CLIPBOARD, copiedText, copyFailedText, offlineNote } from "../state/diagnostics";
import { Dialog } from "./ui";

export function DiagnosticsDialog() {
  const view = useApp((s) => s.diagnostics);
  const close = useApp((s) => s.closeDiagnostics);
  const [message, setMessage] = useState<{ text: string; ok: boolean } | null>(null);
  if (view === null) return null;
  const clip = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
  const noClip = clip === undefined ? NO_CLIPBOARD : null;
  const text = view.text;
  const copy = () => {
    if (text === null || clip === undefined) return;
    clip.writeText(text).then(
      () => setMessage({ text: copiedText(text), ok: true }),
      (e: unknown) => setMessage({ text: copyFailedText(e), ok: false }),
    );
  };
  const shut = () => {
    setMessage(null);
    close();
  };
  const copyOff = view.status === "error" ? "the report could not be read" : text === null ? "the report has not arrived" : noClip;
  return (
    <Dialog
      title="Copy diagnostics"
      className="diag-dialog"
      onClose={shut}
      initialFocus="[data-action=copy-report]"
      footer={
        <>
          {message !== null ? (
            <span className={message.ok ? "diag-copied" : "problem"} role="status">
              {message.text}
            </span>
          ) : (
            noClip !== null && <span className="muted">{noClip}</span>
          )}
          <span className="spacer" />
          <button type="button" className="btn" data-action="close-report" onClick={shut}>
            Close
          </button>
          <button type="button" className="btn btn-primary" data-action="copy-report" aria-disabled={copyOff !== null || undefined} title={copyOff ?? undefined} onClick={copy}>
            Copy
          </button>
        </>
      }
    >
      <p className="muted small">shown first; select it by hand if Copy is not available</p>
      {view.offline != null && (
        <p className="diag-own-record small" role="note" data-offline={view.offline}>
          {offlineNote(view.offline)}
        </p>
      )}
      {view.status === "loading" && (
        <p className="muted" role="status">
          Reading the report (session.diagnostics)…
        </p>
      )}
      {view.status === "error" && <p className="problem">The report could not be read: {view.problem}</p>}
      {text !== null && (
        <pre className="diag-report" aria-label="Diagnostics text" tabIndex={0}>
          {text}
        </pre>
      )}
    </Dialog>
  );
}
