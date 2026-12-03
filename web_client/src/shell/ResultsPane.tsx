// The right-hand pane: the views and the results as tabs. The View tab holds
// the viewport; each result tab holds the latest result of its command (a
// figure drawn with Plotly, with the plot's values as a table and as CSV;
// the statistics as on the R2_Analyze board; any other result as a
// readout; the hot-spot map drawn by the View's renderer, HotspotsMap), the
// engine's reason when it refused an analysis, or says what fills it. While
// an analysis runs, its tab says so. The PE surface tab
// draws its own (PeSurfaceView); an assembly's Handoff and Beam tabs theirs
// (AssemblyResults).

import { useId, useMemo, useRef, useState, type ReactNode } from "react";
import { formatNumber } from "../format";
import { FigureView, isFigure, type FigureDict } from "../plot/FigureView";
import { PlotTableView, csvOf, hasTables, resultTablesOf, saveCsv } from "../plot/PlotData";
import { useApp } from "../state/context";
import { EMPTY_TEXT, PANE_TAB_LABEL, paneTabs, type PaneTab, type ResultTabId } from "../state/results";
import { BeamTab, HandoffTab } from "./AssemblyResults";
import { DeckJsonTab } from "./DeckJsonTab";
import { HotspotsResult } from "./HotspotsMap";
import { PeSurfaceTab } from "./PeSurfaceView";
import { Readout } from "./Readout";
import { ResultNotes, notesOf } from "./ResultNotes";
import { StatsView } from "./StatsView";
import { CmdButton } from "./CmdButton";
import { ViewStamp, Viewport } from "./Viewport";

// The figure's own title text, or null when it has none.
function titleOf(figure: FigureDict): string | null {
  const title = figure.layout["title"];
  const text = typeof title === "string" ? title : typeof title === "object" && title !== null ? (title as { text?: unknown }).text : undefined;
  return typeof text === "string" && text !== "" ? text : null;
}

// What the figure shows, in words: a plot's axes from the labels the engine
// resolved, else the figure's own title.
function figureLabel(command: string, result: Record<string, unknown>, figure: FigureDict): string {
  const x = result["x_label"];
  const y = result["y_label"];
  const kind = result["kind"];
  if (command === "analysis.plot" && typeof x === "string") {
    return typeof kind === "string" && kind.startsWith("hist") ? `histogram of ${x}` : `${typeof y === "string" ? y : "y"} against ${x}`;
  }
  return titleOf(figure) ?? `the ${command} figure`;
}

// The figure as the tab draws it: the result header names the plot and
// carries the engine's title, so no title is drawn inside the figure
// (CHARTER_ui section 4). The stored result keeps it.
function untitled(figure: FigureDict): FigureDict {
  if (titleOf(figure) === null) return figure;
  const title = figure.layout["title"];
  const kept = typeof title === "object" && title !== null ? { ...(title as Record<string, unknown>), text: "" } : { text: "" };
  return { ...figure, layout: { ...figure.layout, title: kept } };
}

// The keys whose text the Notes block under the figure shows (the engine's
// notes list holds them again), so the facts line does not repeat them.
const NOTE_KEYS = ["note", "charge_note", "deck_note"];

// The result's plain values, for the line under the tab's title: text and
// numbers, and flags that are set; a flag that is false says nothing there
// (the full result is in the readout below the figure). The notes are not
// facts: the Notes block shows them.
function scalarsOf(result: Record<string, unknown>): [string, string | number | boolean][] {
  const noted = Array.isArray(result["notes"]);
  return Object.entries(result).filter(
    (e): e is [string, string | number | boolean] =>
      (typeof e[1] === "string" || typeof e[1] === "number" || e[1] === true) && !(noted && NOTE_KEYS.includes(e[0])),
  );
}

// Export CSV: the result's tables, every row, at full precision, under "#"
// lines naming the command and the run, then the result's notes; the file
// is named for the run and the tab.
function ExportCsv({ command, result, tab }: { command: string; result: Record<string, unknown>; tab: ResultTabId }) {
  const transport = useApp((s) => s.transport);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = typeof result["run"] === "string" ? result["run"] : null;
  const save = async () => {
    setBusy(true);
    setProblem(null);
    try {
      const tables = await resultTablesOf(transport, command, result);
      const head = [run !== null ? `${command} · run “${run}”` : command, ...notesOf(result).map((n) => n.text)];
      saveCsv(csvOf(tables, head), `${(run ?? tab).replace(/[^\w.-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60)}_${tab}.csv`);
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <CmdButton action="export-csv" label="Export CSV" disabledReason={busy ? "writing the CSV" : null} onClick={() => void save()}>
        Export CSV
      </CmdButton>
      {problem !== null && (
        <span role="alert" className="field-error small">
          The CSV could not be written: {problem}
        </span>
      )}
    </>
  );
}

function FigureResult({ command, result, precision, tab }: { command: string; result: Record<string, unknown>; precision: number; tab: ResultTabId }) {
  const figure = result["figure"] as FigureDict;
  const label = figureLabel(command, result, figure);
  const title = titleOf(figure);
  const shown = useMemo(() => untitled(figure), [figure]);
  const rest = Object.fromEntries(Object.entries(result).filter(([k]) => k !== "figure"));
  const tabular = hasTables(command, result);
  const [asTable, setAsTable] = useState(false);
  return (
    <>
      {tabular && (
        <div className="result-actions">
          <CmdButton action="table-view" label="Table view" pressed={asTable} onClick={() => setAsTable(!asTable)}>
            Table view
          </CmdButton>
          <ExportCsv command={command} result={result} tab={tab} />
        </div>
      )}
      <p className="result-subtitle">
        <span className="result-what">{label}</span>
        {title !== null && title !== label && (
          <span className="result-fact" data-fact="title">
            {title}
          </span>
        )}
        {scalarsOf(result)
          .filter(([k]) => !["x_label", "y_label", "run"].includes(k))
          .map(([k, v]) => (
            <span key={k} className="result-fact" data-fact={k}>
              {k} <span className="num">{typeof v === "number" ? formatNumber(v, precision) : String(v)}</span>
            </span>
          ))}
      </p>
      {asTable && tabular ? <PlotTableView command={command} result={result} /> : <FigureView figure={shown} label={label} />}
      <ResultNotes result={result} />
      <details className="form-help">
        <summary>Everything {command} returned, besides the figure</summary>
        <Readout value={rest} precision={precision} />
      </details>
    </>
  );
}

// While the tab's analysis runs: what is running; the previous result
// stays below until the answer replaces it.
function Running({ command }: { command: string }) {
  return (
    <p className="result-running" role="status">
      <span className="spinner" aria-hidden="true" /> Running {command}…
    </p>
  );
}

function ResultBody({ tab }: { tab: ResultTabId }) {
  const stored = useApp((s) => s.results[tab]);
  const pending = useApp((s) => s.pending[tab]);
  const precision = useApp((s) => s.prefs.precision);
  if (stored === undefined && pending !== undefined) {
    return (
      <section className="result" aria-busy="true" aria-label={`Running ${pending}`}>
        <Running command={pending} />
      </section>
    );
  }
  if (stored === undefined) return <p className="pane-empty">{EMPTY_TEXT[tab]}</p>;
  const result = stored.result;
  const asObject = typeof result === "object" && result !== null && !Array.isArray(result) ? (result as Record<string, unknown>) : null;
  let body: ReactNode;
  if (stored.refusal !== undefined) {
    body = (
      <div className="result-refusal" role="alert" data-refusal={stored.refusal.kind}>
        <p>
          {stored.refusal.kind === "refused" ? "The engine refused this analysis:" : "This analysis failed"}
          {stored.refusal.type !== null && (
            <>
              {" "}
              (<code>{stored.refusal.type}</code>)
            </>
          )}
        </p>
        <pre className="error-message">{stored.refusal.message}</pre>
        <p className="muted">Change its settings in the Analyze workspace and run it again.</p>
      </div>
    );
  } else if (stored.command === "analysis.stats") {
    body = <StatsView result={result} />;
  } else if (stored.command === "analysis.hotspots" && asObject !== null && typeof asObject["map"] === "object" && asObject["map"] !== null) {
    // the hot-spot map, drawn by the View's renderer
    body = <HotspotsResult result={asObject} precision={precision} />;
  } else if (asObject !== null && isFigure(asObject["figure"])) {
    body = <FigureResult command={stored.command} result={asObject} precision={precision} tab={tab} />;
  } else {
    // a result without a figure (Thermal with no motion) keeps its notes,
    // before the readout of everything it returned
    body = (
      <>
        {asObject !== null && <ResultNotes result={asObject} />}
        <Readout value={result} precision={precision} />
      </>
    );
  }
  return (
    <section className="result" aria-label={`Result of ${stored.command}`} aria-busy={pending !== undefined || undefined}>
      {pending !== undefined && <Running command={pending} />}
      <h2 className="result-title">
        {PANE_TAB_LABEL[tab]} <code>{stored.command}</code>
      </h2>
      {body}
    </section>
  );
}

export function ResultsPane() {
  const workspace = useApp((s) => s.workspace);
  const results = useApp((s) => s.results);
  const pending = useApp((s) => s.pending);
  const chosen = useApp((s) => s.paneTab);
  const setPaneTab = useApp((s) => s.setPaneTab);
  const assembly = useApp((s) => s.state?.assembly != null);
  const base = useId();
  const listRef = useRef<HTMLDivElement>(null);
  const tabs = paneTabs(workspace, results, assembly);
  // A tab this workspace does not show falls back to the views.
  const active: PaneTab = tabs.includes(chosen) ? chosen : "view";

  // Left and Right move between the tabs and select them.
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const i = tabs.indexOf(active);
    const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    if (next === undefined) return;
    e.preventDefault();
    setPaneTab(next);
    listRef.current?.querySelector<HTMLButtonElement>(`[data-pane-tab="${next}"]`)?.focus();
  };

  return (
    <main className="results-pane" aria-label="Views and results">
      <div className="pane-tab-row">
      <div className="pane-tabs" role="tablist" aria-label="Views and results" ref={listRef} onKeyDown={onKeyDown}>
        {tabs.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            id={`${base}-${t}-tab`}
            className="pane-tab"
            data-pane-tab={t}
            aria-selected={t === active}
            aria-controls={`${base}-${t}-panel`}
            tabIndex={t === active ? 0 : -1}
            onClick={() => setPaneTab(t)}
          >
            {PANE_TAB_LABEL[t]}
            {t !== "view" && t !== "json" && pending[t] !== undefined && <span className="spinner tab-spinner" aria-hidden="true" />}
            {t !== "view" && t !== "json" && pending[t] !== undefined && <span className="sr-only"> (running)</span>}
            {t !== "view" && t !== "json" && pending[t] === undefined && results[t] === undefined && <span className="sr-only"> (empty)</span>}
          </button>
        ))}
      </div>
      {/* the stamp of the metal every view draws, in the tab row above the
          View's toolbar while the View tab is open (board R19 part 2) */}
      {active === "view" && <ViewStamp />}
      </div>
      <div className="pane-body" role="tabpanel" id={`${base}-${active}-panel`} aria-labelledby={`${base}-${active}-tab`}>
        {active === "view" ? (
          <Viewport />
        ) : active === "pe" ? (
          <PeSurfaceTab />
        ) : active === "json" ? (
          <DeckJsonTab />
        ) : active === "handoff" ? (
          <HandoffTab />
        ) : active === "beam" ? (
          <BeamTab />
        ) : (
          <ResultBody tab={active} />
        )}
      </div>
    </main>
  );
}
