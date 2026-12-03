// About ion_gym (board R25): a window on the one Dialog, opened from the
// foot of Preferences' section nav (over Preferences: the first stacked
// dialog, Escape closing only the top one) and from the ion_gym menu after
// Help (alone). Every word in it is the engine's (session.about): the name
// and the package's one-line description, the version line Copy
// diagnostics carries (with Copy), the copyright, acknowledgment and
// license texts under their headings, and two links that open a document
// in the same window, as the file reads (plain text, unchanged): the full
// license text, and the third-party notices with the files they point to as
// tabs, each under the engine's line naming the file, its lines, size and
// path; a missing file in the engine's words. Escape or Back returns from a
// document to the summary (focus on its link), Escape or Close then closes
// it (focus back on the opener). The summary is asked once, when the window
// first opens, and a document when it is first shown; both are kept for
// the session.

import { useEffect, useRef, useState } from "react";
import type { AboutDocument, AboutLink, AboutSummary } from "../protocol/types";
import { useApp } from "../state/context";
import type { AboutRead } from "../state/store";
import { offlineWhyOf, offlineWords } from "../state/diagnostics";
import { useCopyText } from "./CopyText";
import { Dialog } from "./ui";

// The opener's name (the Preferences button, the ion_gym menu item): client
// text, as the menu's other items are; the window's own title is the
// engine's.
export const ABOUT_LABEL = "About ion_gym";
const ABOUT_COMMAND = "session.about";

// Why the About window cannot open now (null: it can): the engine cannot
// be asked and has never answered, or it has no session.about.
export function useOpenAbout(): { reason: string | null; open: () => void } {
  const offline = useApp(offlineWhyOf);
  const read = useApp((s) => s.about?.status === "ok");
  const known = useApp((s) => s.command(ABOUT_COMMAND) !== undefined);
  const setOpen = useApp((s) => s.setOpen);
  const reason = read ? null : offline !== null ? offlineWords(offline) : known ? null : `${ABOUT_COMMAND} is not in the engine's registry`;
  return { reason, open: () => setOpen("about", true) };
}

export function AboutDialog() {
  const open = useApp((s) => s.open.about);
  return open ? <AboutWindow /> : null;
}

interface Shown {
  link: AboutLink;
  // the document on screen (the link's first, or one of its tabs)
  doc: string;
}

function AboutWindow() {
  const setOpen = useApp((s) => s.setOpen);
  const about = useApp((s) => s.about);
  const readAbout = useApp((s) => s.readAbout);
  const [shown, setShown] = useState<Shown | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  // where the focus goes after the view changes: a document's text (or its
  // refusal) once shown, or the link a document was opened from
  const focusNext = useRef<{ text: true } | { link: string } | null>(null);
  useEffect(() => {
    void readAbout();
  }, [readAbout]);

  const summary = about?.status === "ok" ? about.result : null;
  const title = summary?.title ?? ABOUT_LABEL;
  const close = () => setOpen("about", false);
  const back = () => {
    if (shown !== null) focusNext.current = { link: shown.link.id };
    setShown(null);
  };
  const openLink = (link: AboutLink) => {
    const first = link.documents[0];
    if (first === undefined) return;
    focusNext.current = { text: true };
    setShown({ link, doc: first });
  };

  // Back on the summary: the focus on the link the document was opened from
  // (a document's own text takes the focus in AboutDocumentText, once it
  // arrives).
  useEffect(() => {
    const want = focusNext.current;
    if (want === null || !("link" in want)) return;
    const target = bodyRef.current?.querySelector<HTMLElement>(`[data-about-link="${want.link}"]`) ?? null;
    if (target === null) return;
    target.focus();
    focusNext.current = null;
  });

  return (
    <Dialog
      title={shown === null ? title : `${title} · ${shown.link.label}`}
      onClose={close}
      onEscape={shown === null ? undefined : back}
      className="about-dialog"
      initialFocus="[data-action=close-about]"
      footer={
        <>
          {shown !== null && <span className="muted small">{`Escape or Back: to ${title}`}</span>}
          <span className="spacer" />
          {shown !== null && (
            <button type="button" className="btn" data-action="about-back" onClick={back}>
              Back
            </button>
          )}
          <button type="button" className="btn btn-primary" data-action="close-about" onClick={close}>
            Close
          </button>
        </>
      }
    >
      <div className="about-body" ref={bodyRef}>
        {about === null || about.status === "loading" ? (
          <p className="muted" role="status">
            Reading {ABOUT_COMMAND}…
          </p>
        ) : about.status === "error" || summary === null ? (
          <p className="problem">The About text could not be read: {about.problem}</p>
        ) : shown === null ? (
          <AboutSummaryView summary={summary} onOpen={openLink} />
        ) : (
          <AboutDocumentView summary={summary} shown={shown} focusNext={focusNext} onTab={(doc) => setShown({ link: shown.link, doc })} />
        )}
      </div>
    </Dialog>
  );
}

// Why a document cannot be read now (the engine cannot be asked and has not
// sent it yet), or null.
function useDocReason(id: string): string | null {
  const offline = useApp(offlineWhyOf);
  const read = useApp((s) => s.aboutDocs[id]?.status === "ok");
  return read || offline === null ? null : offlineWords(offline);
}

function AboutSummaryView({ summary, onOpen }: { summary: AboutSummary; onOpen: (link: AboutLink) => void }) {
  const { message, copy: copyText } = useCopyText();
  const line = summary.version_line;
  const copy = () => copyText(line);
  return (
    <div className="about-summary">
      <div>
        <p className="about-name">{summary.name}</p>
        <p className="muted">{summary.tagline}</p>
      </div>
      <div className="about-version">
        <code className="about-version-line">{line}</code>
        <button type="button" className="btn" data-action="copy-version" onClick={copy}>
          Copy
        </button>
      </div>
      {message !== null && (
        <p className={`small ${message.ok ? "diag-copied" : "problem"}`} role="status">
          {message.text}
        </p>
      )}
      {summary.blocks.map((b) => (
        <section key={b.id} className="about-block" aria-label={b.heading}>
          <h3>{b.heading}</h3>
          {b.paragraphs.map((p, i) => (
            <p key={i}>{p}</p>
          ))}
        </section>
      ))}
      <p className="about-links">
        {summary.links.map((l) => (
          <AboutLinkButton key={l.id} link={l} onOpen={onOpen} />
        ))}
      </p>
    </div>
  );
}

function AboutLinkButton({ link, onOpen }: { link: AboutLink; onOpen: (link: AboutLink) => void }) {
  const reason = useDocReason(link.documents[0] ?? "");
  return (
    <button
      type="button"
      className="link-btn"
      data-about-link={link.id}
      aria-disabled={reason !== null || undefined}
      title={reason ?? undefined}
      onClick={() => {
        if (reason === null) onOpen(link);
      }}
    >
      {link.label} ›
    </button>
  );
}

type FocusNext = React.MutableRefObject<{ text: true } | { link: string } | null>;

function AboutDocumentView({ summary, shown, focusNext, onTab }: { summary: AboutSummary; shown: Shown; focusNext: FocusNext; onTab: (doc: string) => void }) {
  const docs = summary.documents;
  const infoOf = (id: string): AboutDocument | undefined => docs.find((d) => d.id === id);
  const tabs = shown.link.documents;
  const tabsRef = useRef<HTMLDivElement>(null);
  // Left and Right move between the tabs, showing each.
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const i = tabs.indexOf(shown.doc);
    const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    if (next === undefined) return;
    onTab(next);
    tabsRef.current?.querySelector<HTMLElement>(`[data-about-tab="${next}"]`)?.focus();
  };
  return (
    <div className="about-document">
      {tabs.length > 1 && (
        <div className="about-tabs" role="tablist" aria-label={shown.link.label} ref={tabsRef} onKeyDown={onKeyDown}>
          {tabs.map((id) => (
            <button
              key={id}
              type="button"
              role="tab"
              className="about-tab"
              data-about-tab={id}
              aria-selected={id === shown.doc}
              tabIndex={id === shown.doc ? 0 : -1}
              onClick={() => onTab(id)}
            >
              {infoOf(id)?.label ?? id}
            </button>
          ))}
        </div>
      )}
      <AboutDocumentText key={shown.doc} id={shown.doc} info={infoOf(shown.doc)} focusNext={focusNext} />
    </div>
  );
}

function AboutDocumentText({ id, info, focusNext }: { id: string; info: AboutDocument | undefined; focusNext: FocusNext }) {
  const entry = useApp((s) => s.aboutDocs[id]);
  const readDoc = useApp((s) => s.readAboutDocument);
  const reason = useDocReason(id);
  const boxRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (reason === null) void readDoc(id);
  }, [id, reason, readDoc]);
  // Opened from a link: the focus on the text (or the refusal) once shown.
  useEffect(() => {
    const want = focusNext.current;
    if (want === null || !("text" in want)) return;
    const target = boxRef.current?.querySelector<HTMLElement>("[data-about-focus]") ?? null;
    if (target === null) return;
    target.focus();
    focusNext.current = null;
  }, [entry, focusNext]);
  return (
    <div className="about-doc-body" ref={boxRef}>
      <AboutDocumentState entry={entry} label={info?.label ?? id} line={info?.line} reason={reason} />
    </div>
  );
}

// A document's state: not readable now, loading (its line from the
// summary), refused (the engine's words), or its text under its line.
function AboutDocumentState({ entry, label, line, reason }: { entry: AboutRead<AboutDocument> | undefined; label: string; line: string | undefined; reason: string | null }) {
  if (reason !== null) {
    return <p className="muted">{`${label} cannot be read: ${reason}.`}</p>;
  }
  if (entry === undefined || entry.status === "loading") {
    return (
      <>
        {line !== undefined && <p className="muted small about-doc-line">{line}</p>}
        <p className="muted" role="status">
          Reading {label} ({ABOUT_COMMAND})…
        </p>
      </>
    );
  }
  if (entry.status === "error" || entry.result === null) {
    return (
      <p className="problem about-doc-missing" role="alert" tabIndex={-1} data-about-focus="">
        {entry.problem}
      </p>
    );
  }
  return (
    <>
      <p className="muted small about-doc-line">{entry.result.line}</p>
      <pre className="about-doc-text" tabIndex={0} aria-label={label} data-about-focus="">
        {entry.result.text}
      </pre>
    </>
  );
}
