// The Stats result's choice of where-table and the declared stations' table
// (board R10 Stats stations): "Statistics for: Planes | Stations" at the
// head of the result, with the delivered-spread line under it; the station
// table (viz_core.station_stats rows, as analysis.stats returns them) with
// Export CSV. analysis.stats returns both tables, so the switch sends no
// request; the choice is session memory (store statsFor), Planes to start.
// Every word, unit and text form is the engine's; the client composes only
// "n of N" for the hits.

import { useId, useMemo } from "react";
import { fieldsOf } from "../forms/schema";
import { formatNumber, shortUnit } from "../format";
import { saveCsv } from "../plot/PlotData";
import type { CommandInfo } from "../protocol/types";
import { useApp } from "../state/context";
import { CmdButton } from "./CmdButton";
import { kindText } from "./panels/StationsTable";

type Row = Record<string, unknown>;
type Units = Record<string, unknown>;

export interface StationPart {
  stations: Row[];
  note: string | null;
  columns: [string, string][];
  help: Record<string, string>;
  footnote: string | null;
  spread: { text: string; advisory: string | null } | null;
  words: { label: string; planes: string; stations: string };
}

const text = (v: unknown): string | null => (typeof v === "string" ? v : null);

// A station's kind as the table and the CSV write it: station.set's label
// for the value (the stations table in Fly shows it the same way), else the
// value as it is.
export function kindWords(info: CommandInfo | undefined): (v: unknown) => string {
  const kind = info === undefined ? undefined : fieldsOf(info.schema).find((f) => f.name === "kind");
  return (v) => kindText(kind, v);
}

// The station part of an analysis.stats result, or null when the result
// carries none (then the result shows its where-table as before).
export function stationPart(result: Row): StationPart | null {
  const w = result["statistics_for"];
  if (typeof w !== "object" || w === null) return null;
  const words = w as Row;
  const label = text(words["label"]);
  const planes = text(words["planes"]);
  const stations = text(words["stations"]);
  if (label === null || planes === null || stations === null) return null;
  const ds = result["delivered_spread"];
  const spreadText = typeof ds === "object" && ds !== null ? text((ds as Row)["text"]) : null;
  const columns = Array.isArray(result["station_columns"])
    ? (result["station_columns"] as unknown[]).filter((c): c is [string, string] => Array.isArray(c) && typeof c[0] === "string" && typeof c[1] === "string")
    : [];
  const help = result["station_column_help"];
  return {
    stations: Array.isArray(result["stations"]) ? (result["stations"] as Row[]) : [],
    note: text(result["station_note"]),
    columns,
    help: typeof help === "object" && help !== null ? (help as Record<string, string>) : {},
    footnote: text(result["station_footnote"]),
    spread: spreadText === null ? null : { text: spreadText, advisory: text((ds as Row)["advisory"]) },
    words: { label, planes, stations },
  };
}

// The where-table shown: the session's choice, or Planes when the run has
// no station rows to show (the Stations choice is then off, with the
// engine's reason).
export function shownView(part: StationPart, chosen: "planes" | "stations"): "planes" | "stations" {
  return part.stations.length === 0 ? "planes" : chosen;
}

// The switch and the delivered-spread line, at the head of the result.
export function StatisticsFor({ part }: { part: StationPart }) {
  const id = useId();
  const chosen = useApp((s) => s.statsFor);
  const setStatsFor = useApp((s) => s.setStatsFor);
  const view = shownView(part, chosen);
  // the engine's reason; a dash if it gave none (never filled in)
  const off = part.stations.length === 0 ? (part.note ?? "—") : null;
  const choices: ["planes" | "stations", string][] = [
    ["planes", part.words.planes],
    ["stations", part.words.stations],
  ];
  return (
    <div className="stats-for">
      <div className="stats-for-row">
        <span id={id} className="stats-for-label">
          {part.words.label}
        </span>
        <div role="radiogroup" aria-labelledby={id} className="diag-seg">
          {choices.map(([v, label]) => {
            const disabled = v === "stations" && off !== null;
            return (
              <button
                key={v}
                type="button"
                role="radio"
                className="diag-seg-btn"
                data-choice={v}
                aria-checked={view === v}
                aria-disabled={disabled || undefined}
                title={disabled ? (off ?? undefined) : undefined}
                onClick={() => {
                  if (!disabled) setStatsFor(v);
                }}
              >
                {label}
              </button>
            );
          })}
        </div>
        {off !== null && (
          <span className="muted small stats-for-note" data-station-note>
            {off}
          </span>
        )}
      </div>
      {part.spread !== null && (
        <p className="stats-spread" data-spread>
          <span>{part.spread.text}</span>
          {part.spread.advisory !== null && (
            <span role="note" className="stats-spread-advisory">
              <strong>Advisory</strong> {part.spread.advisory}
            </span>
          )}
        </p>
      )}
    </div>
  );
}

const unitOf = (units: Units, key: string): string | null => text(units[key]);

const NUMERIC = new Set(["n_hit", "t_us", "fwhm_ns", "R"]);
// the columns a reason row's reason may span: it starts at the first of the
// arrival time, the width and R that the engine gave no number for (a row
// nothing reached, or of mixed masses, has none of them; a one-hit row has
// its time) and runs to the end
const SPANNED = ["t_us", "fwhm_ns", "R", "k_families"];
const spannedOf = (row: Row): string[] => {
  if (text(row["reason"]) === null) return [];
  const first = SPANNED.findIndex((k) => typeof row[k] !== "number");
  return SPANNED.slice(first);
};

const isMassRow = (row: Row) => typeof row["mz"] === "number";
const hitsText = (row: Row, num: (v: unknown) => string) => `${num(row["n_hit"])} of ${num(row["n_total"])}`;
const families = (row: Row, num: (v: unknown) => string) => (Array.isArray(row["k_families"]) ? (row["k_families"] as unknown[]).map(num).join(", ") : "");

// One cell of the table as shown, numbers through num: the per-mass row
// names its species in the Station column and leaves the station's kind,
// plane and window to the row above it.
function cellText(row: Row, key: string, num: (v: unknown) => string, kind: (v: unknown) => string): string {
  const mass = isMassRow(row);
  if (key === "name") return mass ? (text(row["species"]) ?? num(row["mz"])) : String(row["name"] ?? "");
  if (mass && (key === "kind" || key === "plane" || key === "window_text")) return "";
  if (key === "kind") return kind(row["kind"]);
  if (key === "n_hit") return hitsText(row, num);
  if (key === "k_families") return families(row, num);
  const v = row[key];
  if (typeof v === "number") return num(v);
  return typeof v === "string" ? v : "";
}

// The station table as CSV, built as the Handoff table's is: the run and
// the engine's footnote in "#" lines, the columns' labels with the engine's
// whole units, then the rows as the table shows them, every number at full
// precision; a reason row writes its reason where the table starts it.
export function stationCsv(part: StationPart, units: Units, run: string, kind: (v: unknown) => string): string {
  const q = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const full = (v: unknown) => (typeof v === "number" ? String(v) : "");
  const lines = [`# run: ${run}`];
  if (part.footnote !== null) lines.push(`# ${part.footnote}`);
  lines.push(
    part.columns
      .map(([key, label]) => {
        const unit = unitOf(units, key);
        return unit === null ? label : `${label} (${unit})`;
      })
      .map(q)
      .join(","),
  );
  for (const row of part.stations) {
    const reason = text(row["reason"]);
    const span = spannedOf(row);
    lines.push(
      part.columns
        .map(([key]) => {
          if (reason !== null && span.includes(key)) return key === span[0] ? reason : "";
          return cellText(row, key, full, kind);
        })
        .map(q)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function StationTable({ part, units, run }: { part: StationPart; units: Units; run: string }) {
  const precision = useApp((s) => s.prefs.precision);
  const setStation = useApp((s) => s.command("station.set"));
  const kind = useMemo(() => kindWords(setStation), [setStation]);
  const num = (v: unknown) => (typeof v === "number" ? formatNumber(v, precision) : "");
  const caption = "Stations (declared detection planes)";
  return (
    <div className="stats-stations">
      <div className="result-actions">
        <span className="stats-caption">{caption}</span>
        <span className="spacer" />
        <CmdButton
          action="export-stations"
          label="Export CSV"
          title="Every row at full precision, with the engine's column names and units in the header"
          onClick={() => saveCsv(stationCsv(part, units, run, kind),`${run.replace(/[^\w.-]+/g, "_").slice(0, 60)}_stations.csv`)}
        >
          Export CSV
        </CmdButton>
      </div>
      <table className="data-table stats-station-table" aria-label={caption}>
        <thead>
          <tr>
            {part.columns.map(([key, label]) => {
              const unit = unitOf(units, key);
              return (
                <th key={key} scope="col" className={NUMERIC.has(key) ? "num" : undefined} title={part.help[key] ?? unit ?? undefined}>
                  {label}
                  {unit !== null && ` (${shortUnit(unit)})`}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {part.stations.map((row, i) => {
            const reason = text(row["reason"]);
            const mass = isMassRow(row);
            const span = spannedOf(row);
            const firstSpanned = part.columns.findIndex(([k]) => span.includes(k));
            const spanned = part.columns.filter(([k]) => span.includes(k)).length;
            return (
              <tr key={i} data-station={String(row["name"] ?? "")} data-mass={mass ? String(row["mz"]) : undefined} className={mass ? "stats-station-mass" : undefined}>
                {part.columns.map(([key], j) => {
                  if (reason !== null && span.includes(key)) {
                    return j === firstSpanned ? (
                      <td key={key} colSpan={spanned} className="stats-station-reason">
                        {reason}
                      </td>
                    ) : null;
                  }
                  const value = cellText(row, key, num, kind);
                  return j === 0 ? (
                    <th key={key} scope="row">
                      {value}
                    </th>
                  ) : (
                    <td key={key} className={NUMERIC.has(key) ? "num" : undefined}>
                      {value}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      {part.footnote !== null && <p className="small stats-footnote">{part.footnote}</p>}
    </div>
  );
}
