// Copying text to the clipboard, the one pattern of Copy diagnostics and
// About's version line: the text is copied as plain text and the outcome is
// said beside the control that copied it, in diagnostics.ts's words (how many
// lines and bytes were copied; no clipboard in this browser; the browser's
// refusal). Used by the Advisories and History panels' Copy all and their
// per-line copy buttons.

import { IconCopy } from "@tabler/icons-react";
import { useState } from "react";
import { NO_CLIPBOARD, copiedText, copyFailedText } from "../state/diagnostics";
import { ICON_STROKE } from "./ui";

export interface CopyMessage {
  text: string;
  ok: boolean;
}

// The outcome of the last copy, and copy(text), which writes the text and
// sets the outcome: copied, no clipboard, or refused.
export function useCopyText(): { message: CopyMessage | null; copy: (text: string) => void } {
  const [message, setMessage] = useState<CopyMessage | null>(null);
  const copy = (text: string) => {
    const clip = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
    if (clip === undefined) {
      setMessage({ text: NO_CLIPBOARD, ok: false });
      return;
    }
    clip.writeText(text).then(
      () => setMessage({ text: copiedText(text), ok: true }),
      (e: unknown) => setMessage({ text: copyFailedText(e), ok: false }),
    );
  };
  return { message, copy };
}

// The outcome of a copy, at the foot of what was copied (so "select the
// text above" points at it).
export function CopyStatus({ message }: { message: CopyMessage | null }) {
  if (message === null) return null;
  return (
    <p className={`small copy-status ${message.ok ? "diag-copied" : "problem"}`} role="status">
      {message.text}
    </p>
  );
}

// A panel header's Copy all: every line of the list as plain text, one per
// line; off, with the reason, while there is nothing to copy.
export function CopyAllButton({ label, lines, reason, copy }: { label: string; lines: readonly string[]; reason: string | null; copy: (text: string) => void }) {
  const off = reason !== null;
  return (
    <button
      type="button"
      className="btn copy-all"
      data-action="copy-all"
      aria-label={label}
      aria-disabled={off || undefined}
      title={reason ?? label}
      onClick={() => {
        if (!off) copy(lines.join("\n"));
      }}
    >
      <IconCopy size={14} stroke={ICON_STROKE} aria-hidden="true" /> Copy all
    </button>
  );
}

// A line's own copy button: shown while the pointer is over the line or the
// focus is in it (styles: .copy-line), and always in the tab order.
export function CopyLineButton({ label, text, copy }: { label: string; text: string; copy: (text: string) => void }) {
  return (
    <button type="button" className="icon-btn copy-line" data-action="copy-line" aria-label={label} title={label} onClick={() => copy(text)}>
      <IconCopy size={14} stroke={ICON_STROKE} aria-hidden="true" />
    </button>
  );
}
