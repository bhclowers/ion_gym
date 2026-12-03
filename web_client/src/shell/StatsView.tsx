// The statistics of a run (analysis.stats), as on the R2_Analyze board:
// four tiles (transmission, time of flight, resolving power, final radius),
// the statistics by mass, and where the ions ended; everything the engine
// returned below them. Every number is the engine's, shown with the unit
// its units map gives, or in the display form the engine declares for it.
// Statistics for (StatsStations.tsx) swaps where the ions ended for the
// declared stations' table.

import type { ReactNode } from "react";
import { displayStep, formatNumber, isDisplayForm, shortUnit, toDisplay, type DisplayForm } from "../format";
import { useApp } from "../state/context";
import { Readout } from "./Readout";
import { StationTable, StatisticsFor, shownView, stationPart } from "./StatsStations";

type Units = Record<string, unknown>;
type Row = Record<string, unknown>;

// How a quantity reads: the engine's value at the preferred precision with
// the engine's unit, or, when the engine declares a display form for it
// (transmission as a percent), the value in the form's step with that
// step's unit. The one place a display form is applied; nothing else is
// converted.
export function quantityText(value: unknown, unit: string | null, precision: number, form: DisplayForm | null = null): { value: string; unit: string | null } {
  if (typeof value !== "number") return { value: "not reported", unit: null };
  const step = form === null ? null : displayStep(form, value);
  if (step !== null) return { value: formatNumber(toDisplay(value, step), precision), unit: step.unit };
  return { value: formatNumber(value, precision), unit };
}

function unitOf(units: Units, key: string): string | null {
  const u = units[key];
  return typeof u === "string" ? u : null;
}

function Tile({ label, value, unit, sub }: { label: string; value: string; unit: string | null; sub: ReactNode }) {
  return (
    <div className="stat-tile" data-tile={label}>
      <div className="stat-label">{label}</div>
      <div className="stat-value num">
        {value}
        {unit !== null && <span className="stat-unit"> {shortUnit(unit)}</span>}
      </div>
      <div className="stat-sub">{sub}</div>
    </div>
  );
}

// The by-mass columns a row's reason (no FWHM or R) is written across.
const WIDTH_KEYS = ["tof_fwhm", "resolving_power"];

// The by-mass table's columns as the engine names them (mass_columns:
// [row key, label], in order); its FWHM label names the estimator.
function massColumns(v: unknown): [string, string][] {
  if (!Array.isArray(v)) return [];
  return v.filter((c): c is [string, string] => Array.isArray(c) && typeof c[0] === "string" && typeof c[1] === "string");
}

// The unit a column head shows: a fixed display form's one unit (the
// widths in ns), else the engine's unit.
function headUnit(unit: string | null, form: DisplayForm | null): string | null {
  return form !== null && form.steps.length === 1 ? (form.steps[0]?.unit ?? unit) : unit;
}

function Head({ label, unit }: { label: string; unit: string | null }) {
  const short = shortUnit(unit);
  return (
    <th scope="col" title={unit ?? undefined} className={label === "Fate" || label === "Plane" ? undefined : "num"}>
      {label}
      {short !== null && ` (${short})`}
    </th>
  );
}

export function StatsView({ result }: { result: unknown }) {
  const precision = useApp((s) => s.prefs.precision);
  const active = useApp((s) => s.state?.active ?? null);
  const r = (result ?? {}) as { all?: Row; units?: Units; display?: Record<string, unknown>; fate_names?: Record<string, string>; by_mass_note?: string; species_heading?: string; mass_columns?: unknown };
  const columns = massColumns(r.mass_columns);
  const fwhmLabel = columns.find(([k]) => k === "tof_fwhm")?.[1] ?? "";
  const all = r.all ?? {};
  const units = r.units ?? {};
  const formOf = (key: string): DisplayForm | null => {
    const f = r.display?.[key];
    return isDisplayForm(f) ? f : null;
  };
  const fates = r.fate_names ?? {};
  const perMz = Array.isArray(all["per_mz"]) ? (all["per_mz"] as Row[]) : [];
  const landing = typeof all["landing"] === "object" && all["landing"] !== null ? (all["landing"] as Record<string, Row>) : {};
  const one = perMz.length === 1 ? (perMz[0] as Row) : null;
  const q = (v: unknown, key: string) => quantityText(v, unitOf(units, key), precision, formOf(key));
  const num = (v: unknown) => (typeof v === "number" ? formatNumber(v, precision) : "not reported");
  // Each species as the engine names it in the "Name species by" mode, under
  // the engine's heading; a result without them shows the mass key.
  const heading = typeof r.species_heading === "string" ? r.species_heading : null;
  const species = (row: Row) => (typeof row["label"] === "string" ? row["label"] : num(row["mz"]));
  const fateName = (code: unknown) => (typeof code === "number" || typeof code === "string" ? (fates[String(code)] ?? `fate ${String(code)}`) : "not reported");

  const transmission = q(all["transmission"], "transmission");
  const tof = q(one?.["tof_mean"], "tof_mean");
  const fwhm = q(one?.["tof_fwhm"], "tof_fwhm");
  const rp = q(one?.["resolving_power"], "resolving_power");
  // why the one species has no width (one arrival, or all at one instant)
  const oneReason = typeof one?.["tof_note"] === "string" ? (one["tof_note"] as string) : null;
  const radius = q(all["r_end_mean"], "r_end_mean");
  const bySpecies = "by mass, in the table below";
  // Statistics for: the where-table shown (R10 Stats stations)
  const stations = stationPart(r as Row);
  const chosen = useApp((s) => s.statsFor);
  const view = stations === null ? "planes" : shownView(stations, chosen);

  return (
    <div className="stats-view">
      <p className="result-subtitle">
        <span className="result-what">{active ?? "the active run"}</span>
        <span>{num(all["n_total"])} ions</span>
        {one !== null && <span>{typeof one["label"] === "string" ? one["label"] : `${num(one["mz"])} ${shortUnit(unitOf(units, "mz")) ?? ""}`}</span>}
        <span>transmitted = {fateName(all["transmitted_fate"])}</span>
      </p>
      {stations !== null && <StatisticsFor part={stations} />}
      <div className="stat-tiles">
        <Tile
          label="Transmission"
          value={transmission.value}
          unit={transmission.unit}
          sub={`${num(all["n_transmitted"])} of ${num(all["n_total"])} ions`}
        />
        <Tile
          label="Time of flight, mean"
          value={one === null ? bySpecies : tof.value}
          unit={one === null ? null : tof.unit}
          sub={one === null ? "" : (oneReason ?? `${fwhmLabel} ${fwhm.value} ${shortUnit(fwhm.unit) ?? ""}`)}
        />
        <Tile
          label="Resolving power"
          value={one === null ? bySpecies : oneReason !== null ? "–" : rp.value}
          unit={null}
          sub={oneReason ?? unitOf(units, "resolving_power") ?? ""}
        />
        <Tile
          label="Final radius"
          value={radius.value}
          unit={radius.unit}
          sub={`σ ${num(all["r_end_sigma"])} ${shortUnit(unitOf(units, "r_end_sigma")) ?? ""}`}
        />
      </div>
      <table className="data-table stats-by-mass" aria-label="By mass">
        <caption>By mass</caption>
        <thead>
          <tr>
            {columns.map(([k, label]) =>
              k === "mz" && heading !== null ? <Head key={k} label={heading} unit={null} /> : <Head key={k} label={label} unit={headUnit(unitOf(units, k), formOf(k))} />,
            )}
          </tr>
        </thead>
        <tbody>
          {perMz.map((row, i) => {
            // a row the engine gives no width for says why, in the engine's
            // words, across the cells it left out (as a station row does)
            const reason = typeof row["tof_note"] === "string" ? row["tof_note"] : null;
            const spanned = reason === null ? [] : columns.map(([k]) => k).filter((k) => WIDTH_KEYS.includes(k) && typeof row[k] !== "number");
            return (
              <tr key={i}>
                {columns.map(([k], j) => {
                  if (j === 0) {
                    return (
                      <th key={k} scope="row" className="num">
                        {species(row)}
                      </th>
                    );
                  }
                  if (spanned.includes(k)) {
                    return k === spanned[0] ? (
                      <td key={k} colSpan={spanned.length} className="stats-station-reason">
                        {reason}
                      </td>
                    ) : null;
                  }
                  return (
                    <td key={k} className="num">
                      {formOf(k) === null ? num(row[k]) : q(row[k], k).value}
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {perMz.length === 0 && (
            <tr>
              <td colSpan={Math.max(columns.length, 1)} className="muted">
                {r.by_mass_note ?? "The engine reports no statistics by mass."}
              </td>
            </tr>
          )}
        </tbody>
      </table>
      {view === "stations" && stations !== null ? (
        <StationTable part={stations} units={units} run={active ?? "the active run"} />
      ) : (
        <table className="data-table stats-landing" aria-label="Where the ions ended">
          <caption>Where the ions ended</caption>
          <thead>
            <tr>
              <Head label="Fate" unit={null} />
              <Head label="Plane" unit={null} />
              <Head label="Ions" unit={null} />
              <Head label="Centroid" unit={unitOf(units, "centroid")} />
              <Head label="r rms" unit={unitOf(units, "r_rms")} />
            </tr>
          </thead>
          <tbody>
            {Object.entries(landing).map(([key, row]) => {
              const axes = Array.isArray(row["in_plane"]) ? (row["in_plane"] as unknown[]).map(String) : [];
              const centroid = Array.isArray(row["centroid"]) ? (row["centroid"] as unknown[]) : [];
              return (
                <tr key={key} data-landing={key}>
                  <th scope="row">{fateName(row["fate"])}</th>
                  <td>{typeof row["plane_label"] === "string" ? row["plane_label"] : key}</td>
                  <td className="num">{num(row["n"])}</td>
                  <td className="num">{centroid.length > 0 ? `${axes.join(", ")}: ${centroid.map(num).join(", ")}` : "not reported"}</td>
                  <td className="num">{num(row["r_rms"])}</td>
                </tr>
              );
            })}
            {Object.keys(landing).length === 0 && (
              <tr>
                <td colSpan={5} className="muted">
                  No ion reached a plane the engine reports.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      )}
      <details className="form-help">
        <summary>Everything analysis.stats returned</summary>
        <Readout value={result} precision={precision} />
      </details>
    </div>
  );
}
