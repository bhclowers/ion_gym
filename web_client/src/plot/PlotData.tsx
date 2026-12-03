// A result's data as tables and as CSV (board R11 Result tabs): the one
// table component and the one CSV writer for Plot, Thermal, Hotspots,
// Impact and the PE surface. The engine states every table: a result's
// `tables` (each with its title, caption and columns, every column's label
// and unit), or for analysis.plot its series (one per ion or species, each
// with its x and y arrays) under `series_columns`, one row per plotted
// point. An array arrives as a binary frame held by the server (an array of
// 1024 bytes or more, protocol ARRAY_MIN_BYTES) or inline as a list; the
// frames are fetched when the table opens or the export starts, and both
// forms are read alike. Values are the engine's, written at full precision
// in the CSV; the table shows them at the preferred precision.

import { useEffect, useState } from "react";
import { formatNumber } from "../format";
import { ProtocolError } from "../protocol/decode";
import type { Transport } from "../protocol/transport";
import { useApp } from "../state/context";
import { isWireArray, numbers, resolveArrays } from "../viewport/wire";

// A cell: a number, a word, or null where the engine gives no value.
export type Cell = string | number | null;

export interface PlotTable {
  // The table's name and what its rows are, the engine's; null when the
  // engine names none.
  title: string | null;
  caption: string | null;
  columns: string[];
  rows: Cell[][];
  // The number of rows the table has, when `rows` holds only its first
  // ones; null: `rows` is every row.
  total?: number | null;
  // What a row is, in the count above the table ("rows" unless given).
  rowNoun?: string;
}

// A column as the engine states it.
interface Column {
  key: string;
  label: string;
  unit: string | null;
}

function columnsOf(v: unknown, what: string): Column[] {
  if (!Array.isArray(v)) throw new ProtocolError(`${what}: the columns are not a list`);
  return v.map((c, i) => {
    const o = c as Record<string, unknown> | null;
    if (o === null || typeof o !== "object" || typeof o["key"] !== "string" || typeof o["label"] !== "string") {
      throw new ProtocolError(`${what}: column ${i} is not {key, label, unit}`);
    }
    const unit = o["unit"];
    return { key: o["key"], label: o["label"], unit: typeof unit === "string" && unit !== "" ? unit : null };
  });
}

// A column's head: its label, with its unit in parentheses.
export function columnHead(label: string, unit: string | null): string {
  return unit === null ? label : `${label} (${unit})`;
}

// One column's values: numbers (a frame or a list of numbers) or a list
// holding words, numbers and nulls.
function cellsOf(v: unknown, what: string): ArrayLike<Cell> {
  if (Array.isArray(v) && !v.every((x) => typeof x === "number")) {
    if (!v.every((x) => x === null || typeof x === "string" || typeof x === "number")) throw new ProtocolError(`${what}: a list holding something other than words and numbers`);
    return v as Cell[];
  }
  return numbers(v, what);
}

// The tables a result states (its `tables`), with their arrays fetched.
async function engineTablesOf(transport: Transport, command: string, result: Record<string, unknown>): Promise<PlotTable[]> {
  const sent = result["tables"];
  if (!Array.isArray(sent) || sent.length === 0) throw new ProtocolError(`${command}: the result holds no tables`);
  const tables = (await resolveArrays(transport, sent)) as Record<string, unknown>[];
  return tables.map((t, ti) => {
    const what = `${command} tables[${ti}]`;
    const cols = columnsOf(t["columns"], what);
    const data = t["data"] as Record<string, unknown> | undefined;
    if (data === undefined || data === null || typeof data !== "object") throw new ProtocolError(`${what}: no data`);
    const values = cols.map((c) => cellsOf(data[c.key], `${what}.${c.key}`));
    const n = values[0]?.length ?? 0;
    if (values.some((v) => v.length !== n)) throw new ProtocolError(`${what}: its columns differ in length`);
    const rows: Cell[][] = [];
    for (let i = 0; i < n; i += 1) rows.push(values.map((v) => (v[i] ?? null) as Cell));
    return {
      title: typeof t["title"] === "string" ? t["title"] : null,
      caption: typeof t["caption"] === "string" ? t["caption"] : null,
      columns: cols.map((c) => columnHead(c.label, c.unit)),
      rows,
    };
  });
}

// analysis.plot's series as one table: the columns the engine names
// (series_columns), the ones no series holds left out; a series without a
// value shows an empty cell there. Each array column holds an array in
// either form, or nothing, in every series.
export async function plotTableOf(transport: Transport, result: Record<string, unknown>): Promise<PlotTable> {
  const sent = Array.isArray(result["series"]) ? (result["series"] as unknown[]) : [];
  if (sent.length === 0) throw new Error("the plot result holds no series to tabulate");
  const cols = columnsOf(result["series_columns"], "analysis.plot series_columns");
  const series = (await resolveArrays(transport, sent)) as Record<string, unknown>[];
  const held = cols.filter((c) => series.some((s) => s[c.key] !== undefined && s[c.key] !== null));
  const arrays = held.filter((c) => series.some((s) => isWireArray(s[c.key])));
  const plain = held.filter((c) => !arrays.includes(c));
  if (arrays.length === 0) throw new ProtocolError("analysis.plot: no series holds an array to tabulate");
  const rows: Cell[][] = [];
  series.forEach((s, j) => {
    const a = arrays.map((c) => (s[c.key] === undefined || s[c.key] === null ? null : numbers(s[c.key], `analysis.plot series[${j}].${c.key}`)));
    const n = Math.max(0, ...a.map((x) => x?.length ?? 0));
    const cell = (k: string): Cell => (typeof s[k] === "string" || typeof s[k] === "number" ? (s[k] as string | number) : null);
    for (let i = 0; i < n; i += 1) {
      rows.push([...plain.map((c) => cell(c.key)), ...a.map((x) => (x !== null && i < x.length ? Number(x[i]) : null))]);
    }
  });
  return { title: null, caption: null, columns: [...plain, ...arrays].map((c) => columnHead(c.label, c.unit)), rows };
}

// Whether a result states a table: its `tables`, or a plot's series.
export function hasTables(command: string, result: Record<string, unknown>): boolean {
  if (Array.isArray(result["tables"]) && result["tables"].length > 0) return true;
  return command === "analysis.plot" && Array.isArray(result["series"]);
}

// Every table a result states, read.
export async function resultTablesOf(transport: Transport, command: string, result: Record<string, unknown>): Promise<PlotTable[]> {
  if (Array.isArray(result["tables"])) return engineTablesOf(transport, command, result);
  if (command === "analysis.plot") return [await plotTableOf(transport, result)];
  throw new ProtocolError(`${command}: the result holds no tables`);
}

function csvField(v: Cell): string {
  const text = v === null ? "" : String(v);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

// "#" lines: every line of every head text starts with "# ", so a line
// break in a name (a run's, a deck's) cannot start a row a CSV reader takes
// for data (the engine's CSV heads follow the same rule).
function headLines(texts: string[]): string[] {
  return texts.flatMap((t) => t.split(/\r\n|\r|\n/).map((part) => `# ${part}`));
}

// The CSV of one or more tables: `head` as "#" lines (what the file is,
// the result's notes), then each table's columns and every row; with more
// than one table, a "#" line naming each above its columns and a blank line
// between them.
export function csvOf(tables: PlotTable | PlotTable[], head: string[] = []): string {
  const list = Array.isArray(tables) ? tables : [tables];
  const lines = headLines(head);
  list.forEach((t, i) => {
    if (list.length > 1) {
      if (i > 0) lines.push("");
      lines.push(...headLines([[t.title, t.caption].filter((x) => x !== null && x !== "").join(": ")]));
    }
    lines.push(t.columns.map(csvField).join(","));
    for (const r of t.rows) lines.push(r.map(csvField).join(","));
  });
  return lines.join("\n") + "\n";
}

// Hands the CSV to the browser as a file to save.
export function saveCsv(text: string, fileName: string): void {
  if (typeof URL.createObjectURL !== "function") throw new Error("this browser cannot save a file from the page");
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export const SHOWN_ROWS = 200;

// One table as the tab shows it: its title and caption (the engine's), how
// many rows it has and how many are shown, then the first SHOWN_ROWS rows.
function OneTable({ table }: { table: PlotTable }) {
  const precision = useApp((s) => s.prefs.precision);
  const n = table.total ?? table.rows.length;
  const name = table.title ?? "Plotted values";
  return (
    <div className="plot-table" data-table={name}>
      {(table.title !== null || table.caption !== null) && (
        <p className="plot-table-head small">
          {table.title !== null && <strong>{table.title}</strong>} {table.caption !== null && <span className="muted">{table.caption}</span>}
        </p>
      )}
      <p className="muted small">
        {n} {table.rowNoun ?? "rows"}
        {n > SHOWN_ROWS ? `; the first ${SHOWN_ROWS} are shown, Export CSV writes all of them` : ""}.
      </p>
      <div className="plot-table-scroll">
        <table className="data-table" aria-label={name}>
          <thead>
            <tr>
              {table.columns.map((c, i) => (
                <th key={`${i}-${c}`} scope="col" className="num">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.slice(0, SHOWN_ROWS).map((r, i) => (
              <tr key={i}>
                {r.map((v, j) => (
                  <td key={j} className="num">
                    {v === null ? "—" : typeof v === "number" ? formatNumber(v, precision) : v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// The tables, one after another.
export function TablesView({ tables }: { tables: PlotTable[] }) {
  return (
    <div className="plot-tables">
      {tables.map((t, i) => (
        <OneTable key={i} table={t} />
      ))}
    </div>
  );
}

type TableState = { kind: "loading" } | { kind: "ok"; tables: PlotTable[] } | { kind: "error"; message: string };

// A result's tables, read when the view opens: loading, failed, or shown.
export function PlotTableView({ command, result }: { command: string; result: Record<string, unknown> }) {
  const transport = useApp((s) => s.transport);
  const [state, setState] = useState<TableState>({ kind: "loading" });
  useEffect(() => {
    let alive = true;
    setState({ kind: "loading" });
    resultTablesOf(transport, command, result).then(
      (tables) => alive && setState({ kind: "ok", tables }),
      (e: unknown) => alive && setState({ kind: "error", message: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      alive = false;
    };
  }, [transport, command, result]);
  if (state.kind === "loading") return <p className="muted">Reading the plotted values.</p>;
  if (state.kind === "error") {
    return (
      <p className="problem" role="alert">
        The plotted values could not be read: {state.message}
      </p>
    );
  }
  return <TablesView tables={state.tables} />;
}
