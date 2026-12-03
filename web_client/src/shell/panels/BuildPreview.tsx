// A builder's engine preview (the DC ladder's, the traveling wave's): the
// builder's command asked with dry_run once the form has been still for a
// moment, and its answer drawn as the engine gives it: a summary, every
// refusal, and a row per member under the engine's column heads, labels and
// units (the ladder's number and voltage, the wave's phase group and
// phase). One component for the pattern (charter 2a).

import { useEffect, useId, useState } from "react";
import { formatNumber } from "../../format";
import { useApp } from "../../state/context";
import type { Raw } from "../../state/deck";
import { useQuery } from "../../state/queries";

// How long the form stays still before the preview is asked, in ms: one
// ask per pause in typing, not one per key.
const PREVIEW_DELAY_MS = 300;

export interface PreviewColumn {
  key: string;
  label: string;
  unit: string | null;
}

// The engine's answer to a builder's dry run, as far as the preview reads
// it; preview_why is the engine's reason there are no rows yet.
export interface BuildAnswer {
  members?: Record<string, unknown>[];
  columns?: PreviewColumn[];
  summary?: string | null;
  refusals?: { electrodes?: string[]; why?: string }[];
  preview_why?: string | null;
}

// The preview's ask of `command`, made once the form has been still for
// PREVIEW_DELAY_MS; the last answer stays (shown dimmed) until the new one
// comes, and an answer to an older ask is never shown for a newer one (each
// ask is its own query).
export function useBuildPreview<A extends BuildAnswer>(command: string, args: Raw | null): { answer: A | null; loading: boolean; problem: string | null } {
  const key = args === null ? null : JSON.stringify(args);
  const [asked, setAsked] = useState<Raw | null>(null);
  useEffect(() => {
    if (args === null) {
      setAsked(null);
      return;
    }
    const t = setTimeout(() => setAsked(args), PREVIEW_DELAY_MS);
    return () => clearTimeout(t);
    // `key` stands for `args` (a fresh object on every render).
  }, [key]);
  const entry = useQuery(command, asked, false, true);
  const [last, setLast] = useState<A | null>(null);
  useEffect(() => {
    if (entry?.status === "ok") setLast(entry.result as A);
  }, [entry]);
  const current = asked !== null && JSON.stringify(asked) === key;
  const settled = current && (entry?.status === "ok" || entry?.status === "error");
  return {
    answer: args === null ? null : current && entry?.status === "ok" ? (entry.result as A) : last,
    loading: args !== null && !settled,
    problem: current && entry?.status === "error" ? (entry.problem ?? "") : null,
  };
}

// The preview: `title` names what is built ("The ladder, as the engine will
// build it"); `empty`, when given, is shown in place of the answer (the
// builder has nothing to ask about yet). A column whose values are numbers
// is set as numbers.
export function BuildPreview({ title, answer, loading, problem, empty }: { title: string; answer: BuildAnswer | null; loading: boolean; problem: string | null; empty: string | null }) {
  const precision = useApp((s) => s.prefs.precision);
  const id = useId();
  const head = (
    <span className="field-name" id={id}>
      {title}
    </span>
  );
  const why = typeof answer?.preview_why === "string" ? answer.preview_why : null;
  if (empty !== null) {
    return (
      <div className="build-preview" aria-labelledby={id}>
        {head}
        <p className="build-preview-empty muted">{empty}</p>
      </div>
    );
  }
  const rows = answer?.members ?? [];
  const cols = answer?.columns ?? [];
  const numeric = (c: PreviewColumn) => rows.length > 0 && rows.every((r) => typeof r[c.key] === "number" || r[c.key] === null);
  const cell = (v: unknown) => (typeof v === "number" ? formatNumber(v, precision) : v === null || v === undefined ? "—" : String(v));
  return (
    <div className="build-preview" aria-labelledby={id} aria-busy={loading || undefined}>
      {head}
      {problem !== null && <p className="problem">The engine could not preview it: {problem}</p>}
      <div className={`build-preview-body${loading ? " build-dim" : ""}`}>
        {typeof answer?.summary === "string" && (
          <p className="build-summary" role="status" aria-live="polite">
            {answer.summary}
          </p>
        )}
        {why !== null && <p className="build-preview-empty muted">{why}</p>}
        {/* while the engine says why there is nothing to preview yet, the
            build's refusals say the same; they show once it can preview */}
        {why === null && (answer?.refusals ?? []).map((r, i) => (
          <p key={i} className="field-error build-refusal">
            {r.why ?? JSON.stringify(r)}
          </p>
        ))}
        {rows.length > 0 && (
          <div className="build-preview-scroll">
            <table className="data-table build-preview-table">
              <caption className="sr-only">{title}</caption>
              <thead>
                <tr>
                  {cols.map((c) => (
                    <th key={c.key} scope="col" className={numeric(c) ? "num" : undefined}>
                      {c.unit !== null ? `${c.label} (${c.unit})` : c.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i} data-member={String(r["electrode"] ?? "")}>
                    {cols.map((c) => (
                      <td key={c.key} className={numeric(c) ? "num" : undefined}>
                        {cell(r[c.key])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {rows.length > 10 && <p className="muted small">{rows.length} rows; the list scrolls for the rest</p>}
      </div>
      {loading && answer !== null && <span className="build-asking">Asking the engine…</span>}
    </div>
  );
}
