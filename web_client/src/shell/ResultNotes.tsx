// A result's notes (board R11 Result tabs; CHARTER_ui 1c: every note is shown
// with the result): the engine's `notes` list, under the figure and its
// legend, folded to one line, "Notes (N): " and the engine's labels of the
// notes, each label once, in the order the engine sent them (a note with no
// label counts toward N only). One click opens the list in place: each note's
// text with its tag (what the note is about, the engine's label) in the
// note's tone. A note in a warning tone opens the block from the start, so
// no warning is folded away unseen. The engine orders them, the notes about
// the deck a run flew first. No notes, no block.

import { Fragment, useId, useState } from "react";

export interface ResultNote {
  text: string;
  tone: string;
  about: string;
  label: string;
}

// The tones that open the block from the start: the warning tones of the
// engine's vocabulary (ok, info, warn, err, plain; analysis.NOTE_ABOUT gives a
// note its tone).
export const OPEN_TONES: readonly string[] = ["warn", "err"];

// The result's notes as the engine sent them; an entry that is not a note
// is shown by its text when it has one, never dropped.
export function notesOf(result: Record<string, unknown>): ResultNote[] {
  const sent = result["notes"];
  if (!Array.isArray(sent)) return [];
  return sent.map((n) => {
    if (typeof n === "string") return { text: n, tone: "plain", about: "", label: "" };
    const o = (n ?? {}) as Record<string, unknown>;
    const str = (k: string) => (typeof o[k] === "string" ? (o[k] as string) : "");
    return { text: str("text") || JSON.stringify(n), tone: str("tone") || "plain", about: str("about"), label: str("label") };
  });
}

// The labels the folded line names: each once, in the engine's order, in the
// tone of its first note.
function labelsOf(notes: readonly ResultNote[]): { label: string; tone: string }[] {
  const seen = new Map<string, string>();
  for (const n of notes) if (n.label !== "" && !seen.has(n.label)) seen.set(n.label, n.tone);
  return [...seen].map(([label, tone]) => ({ label, tone }));
}

// hidden: out of sight while its result's figure is maximized, its fold kept.
export function ResultNotes({ result, hidden = false }: { result: Record<string, unknown>; hidden?: boolean }) {
  const listId = useId();
  // the viewer's own fold or unfold, kept for the notes it was made on: a new
  // result opens or folds by its own tones again
  const [chosen, setChosen] = useState<{ sent: unknown; open: boolean } | null>(null);
  const notes = notesOf(result);
  if (notes.length === 0) return null;
  const sent = result["notes"];
  const open = chosen !== null && chosen.sent === sent ? chosen.open : notes.some((n) => OPEN_TONES.includes(n.tone));
  const labels = labelsOf(notes);
  return (
    <section className="result-notes" aria-label="Notes" data-open={open} hidden={hidden}>
      <button type="button" className="result-notes-head" aria-expanded={open} aria-controls={listId} onClick={() => setChosen({ sent, open: !open })}>
        <span className="result-notes-caret" aria-hidden="true" />
        <span className="result-notes-line">
          Notes ({notes.length})
          {labels.length > 0 && ": "}
          {labels.map((l, i) => (
            <Fragment key={l.label}>
              {i > 0 && " · "}
              <span className="result-notes-label" data-tone={l.tone}>
                {l.label}
              </span>
            </Fragment>
          ))}
        </span>
      </button>
      <ul className="result-notes-list" id={listId} hidden={!open}>
        {notes.map((n, i) => (
          <li key={i} className="result-note" data-tone={n.tone} data-about={n.about}>
            {n.label !== "" && <span className="result-note-tag">{n.label}</span>}
            <span className="result-note-text">{n.text}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
