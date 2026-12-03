// The Deck JSON tab (board R6_Files): the whole deck as deck.show returns
// it, editable; deck.check reads the text half a second after typing stops,
// and its parse error, refusals, advisories, changes and size sit under the
// editor by line, in the engine's words. Nothing changes the deck until
// Apply JSON (I/O › JSON).

import { useMemo, useRef, useState } from "react";
import { useApp } from "../state/context";
import { COST_LINE } from "../state/commands";
import { useJsonCheck, toneClass } from "./panels/FilesObjects";
import { CmdButton } from "./CmdButton";
import type { DeckCheck } from "../state/files";

interface Mark {
  kind: "err" | "edit";
  tag: string;
}

function shown(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v);
}

// What the check says about each line of the text.
function marksOf(check: DeckCheck | null): Map<number, Mark> {
  const out = new Map<number, Mark>();
  if (check === null) return out;
  for (const c of check.changes) if (c.line !== null) out.set(c.line, { kind: "edit", tag: `was ${shown(c.before)}` });
  for (const p of check.problems) if (p.line !== null && p.kind !== "advisory") out.set(p.line, { kind: "err", tag: p.text });
  return out;
}

const KIND_LABEL = { parse: "Parse error", refusal: "Refusal", advisory: "Advisory" } as const;

// The rows of the check table: problems, changes, then the size.
function rowsOf(check: DeckCheck): { kind: string; tone: string; line: string; text: string }[] {
  const rows: { kind: string; tone: string; line: string; text: string }[] = check.problems.map((p) => ({
    kind: KIND_LABEL[p.kind],
    tone: p.kind === "advisory" ? "warn" : "err",
    line: p.line === null ? "—" : String(p.line),
    text: p.text,
  }));
  if (check.passes && check.problems.length === 0) rows.push({ kind: "Valid", tone: "ok", line: "—", text: "No refusals, no advisories (deck.check)." });
  for (const c of check.changes) {
    const cost = c.stage !== null ? (COST_LINE[c.stage] ?? c.stage) : (c.stage_why ?? "");
    rows.push({ kind: "Change", tone: "warn", line: c.line === null ? "—" : String(c.line), text: `${c.path} ${shown(c.before)} → ${shown(c.after)}${cost !== "" ? `: ${cost}` : ""}` });
  }
  rows.push({
    kind: "Size",
    tone: "plain",
    line: check.size?.line != null ? String(check.size.line) : "—",
    text: check.size !== null ? `${check.size.text} (sizing_for)` : (check.size_why ?? ""),
  });
  return rows;
}

export function DeckJsonTab() {
  const { text, edited, check, checking, problem } = useJsonCheck();
  const setJsonText = useApp((s) => s.setJsonText);
  const name = useApp((s) => s.state?.deck ?? null);
  const area = useRef<HTMLTextAreaElement>(null);
  const gutter = useRef<HTMLDivElement>(null);
  const [find, setFind] = useState("");
  const marks = useMemo(() => marksOf(check), [check]);
  if (text === null) return <p className="pane-empty">No deck is loaded. Open one in I/O › Examples or I/O › Files; its JSON shows here.</p>;
  const lines = text.split("\n").length;
  let parsed: unknown = null;
  let parses = true;
  try {
    parsed = JSON.parse(text);
  } catch {
    // the text does not parse: Format has nothing to format, and says so
    parses = false;
  }
  const findNext = () => {
    const el = area.current;
    if (el === null || find === "") return;
    const from = el.selectionEnd;
    const at = text.indexOf(find, from) >= 0 ? text.indexOf(find, from) : text.indexOf(find);
    if (at >= 0) {
      el.focus();
      el.setSelectionRange(at, at + find.length);
    }
  };
  const sub = !parses && check !== null && !check.parses
    ? `${lines} lines · does not parse`
    : check !== null && !check.valid
      ? `${lines} lines · refused`
      : edited
        ? `${lines} lines · changed, not applied`
        : `${lines} lines · as deck.show returns it`;
  return (
    <section className="deck-json" aria-label="Deck JSON">
      <div className="deck-json-head">
        <strong>Deck JSON · {name}</strong>
        <span className="muted small deck-json-sub">{sub}</span>
        <CmdButton
          action="json-format"
          label="Format"
          disabledReason={parses ? null : "the text does not parse"}
          onClick={() => setJsonText(JSON.stringify(parsed, null, 1))}
        >
          Format
        </CmdButton>
        <label className="small deck-json-find">
          Find
          <input
            type="search"
            value={find}
            onChange={(e) => setFind(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                findNext();
              }
            }}
          />
        </label>
      </div>
      <div className="deck-json-editor">
        <div className="deck-json-gutter" ref={gutter} aria-hidden="true">
          {Array.from({ length: lines }, (_, i) => {
            const m = marks.get(i + 1);
            return (
              <div key={i} className={m === undefined ? "" : `mark-${m.kind}`} title={m?.tag}>
                {i + 1}
              </div>
            );
          })}
        </div>
        <textarea
          ref={area}
          aria-label="Deck JSON, editable"
          spellCheck={false}
          value={text}
          onChange={(e) => setJsonText(e.target.value)}
          onScroll={(e) => {
            if (gutter.current !== null) gutter.current.scrollTop = e.currentTarget.scrollTop;
          }}
        />
      </div>
      <div className="deck-json-check">
        <div className="deck-json-check-head">
          <strong>Check</strong>
          <span className="muted small">{problem !== null ? `deck.check: ${problem}` : checking ? "deck.check, 0.5 s after typing stops: checking…" : "deck.check, 0.5 s after typing stops"}</span>
        </div>
        {check !== null && (
          <table className="data-table" aria-label="Check">
            <thead>
              <tr>
                <th scope="col">Kind</th>
                <th scope="col">Line</th>
                <th scope="col">What the engine says</th>
              </tr>
            </thead>
            <tbody>
              {rowsOf(check).map((r, i) => (
                <tr key={i} data-check-row={r.kind}>
                  <td>
                    <span className={toneClass(r.tone as "ok")}>{r.kind}</span>
                  </td>
                  <td className="num">{r.line}</td>
                  <td>{r.text}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
