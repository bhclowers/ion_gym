// The Physics workspace's readouts (R10_Physics_readouts): under the
// Integration form the Δt guidance (physics.dt_limits), under the Gas form
// the cross section each species flies (physics.cross_sections). Each is a
// query of the deck, read for the current deck epoch, so a deck edit, undo,
// redo or load re-reads it and a value typed in a form moves nothing. Every
// word, label, verdict and unit is the engine's; the client formats numbers
// at the precision preference. Use puts the engine's suggested step in Time
// step as a typed change: Apply sends it.

import type { SettingsEdit } from "../../forms/SettingsForm";
import { fixedUnitOf, formValueOf, labelText } from "../../forms/schema";
import { formatNumber } from "../../format";
import { useApp } from "../../state/context";
import { useQuery, useWithLabels } from "../../state/queries";

export const DT_LIMITS = "physics.dt_limits";
export const CROSS_SECTIONS = "physics.cross_sections";

type Obj = Record<string, unknown>;

function obj(v: unknown): Obj | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Obj) : null;
}
function str(o: Obj | null, k: string): string | null {
  const v = o?.[k];
  return typeof v === "string" ? v : null;
}
function num(o: Obj | null, k: string): number | null {
  const v = o?.[k];
  return typeof v === "number" ? v : null;
}
function list(o: Obj | null, k: string): Obj[] {
  const v = o?.[k];
  return Array.isArray(v) ? v.map(obj).filter((x): x is Obj => x !== null) : [];
}

// A number with the unit the result's units map gives its key.
function withUnit(v: number | null, key: string, units: Obj | null, precision: number): string {
  if (v === null) return "—";
  const u = str(units, key);
  return u === null ? formatNumber(v, precision) : `${formatNumber(v, precision)} ${u}`;
}

type Readout = { result: Obj } | { reading: true } | { problem: string } | null;

// The query's entry for the readout: its result, reading, or the engine's
// refusal in its words; null with no deck. Species are named by the "Name
// species by" preference (label_mode), as everywhere else.
function useReadout(name: string): Readout {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const withLabels = useWithLabels(name);
  const entry = useQuery(name, hasDeck ? withLabels({}) : null);
  if (!hasDeck) return null;
  if (entry === undefined || entry.status === "loading") return { reading: true };
  if (entry.status === "error") return { problem: entry.problem ?? `${name} failed` };
  const result = obj(entry.result);
  return result === null ? { problem: `${name} returned no result` } : { result };
}

// The readout's place while it has no result: reading, or the refusal.
function Pending({ r, label, name }: { r: Readout; label: string; name: string }) {
  if (r === null || "result" in r) return null;
  return (
    <section className="readout-box" aria-label={label} data-readout={name}>
      {"problem" in r ? <p className="problem">{r.problem}</p> : <p className="muted small">Reading.</p>}
    </section>
  );
}

function Head({ title, name }: { title: string; name: string }) {
  return (
    <div className="readout-box-head">
      <h4 className="readout-box-title">{title}</h4>
      <code className="small muted">{name}</code>
    </div>
  );
}

const VERDICT_TONE: Record<string, string> = { over_flag: "warn", unbounded: "quiet" };

// Under the Integration form: the verdict on the deck's step, the
// recommended step with Use, every clock in play (the one that sets Δt
// marked, a clock the step is over in the warning fill), and the clocks not
// in play with why.
export function DtGuidance({ edit }: { edit: SettingsEdit }) {
  const precision = useApp((s) => s.prefs.precision);
  const r = useReadout(DT_LIMITS);
  if (r === null || !("result" in r)) return <Pending r={r} label="Δt guidance" name={DT_LIMITS} />;
  const result = r.result;
  const units = obj(result["units"]);
  const verdict = str(result, "verdict") ?? "";
  const title = str(result, "title") ?? DT_LIMITS;
  const rec = str(result, "recommended_text");
  const suggest = num(result, "suggest_ns");
  const setter = obj(result["setter"]);
  const field = edit.fields.find((f) => f.name === str(setter, "argument"));
  const columns = obj(result["columns"]);
  const limits = list(result, "limits");
  const off = str(result, "not_in_play_text");
  // Use: offered while the deck's step is above the recommended one.
  const offer = suggest !== null && field !== undefined && (verdict === "above_recommended" || verdict === "over_flag");
  const suggestValue = field === undefined || suggest === null ? null : formValueOf(field, suggest);
  // Use names exactly the value it puts in the field (two digits by the
  // engine's rounding), never one rounded again at the precision preference.
  const suggestUnit = str(units, "suggest_ns");
  const suggestText = typeof suggestValue !== "string" ? "" : suggestUnit === null ? suggestValue : `${suggestValue} ${suggestUnit}`;
  const typed = field !== undefined && edit.changed.includes(field) ? edit.form[field.name] : undefined;
  const shows = suggestValue !== null && typed === suggestValue;
  const fieldLabel = field === undefined ? "" : labelText(field);
  return (
    <section className="readout-box" aria-label={title} data-readout={DT_LIMITS} data-verdict={verdict}>
      <Head title={title} name={DT_LIMITS} />
      <div role="status" className={`readout-verdict ${VERDICT_TONE[verdict] ?? ""}`}>
        {str(result, "verdict_text")}
      </div>
      {rec !== null && (
        <div className="readout-line">
          <span>{rec}</span>
          {offer && (
            <button
              type="button"
              className="btn btn-use"
              aria-disabled={shows || undefined}
              title={shows ? `${fieldLabel} already shows ${suggestText}; Apply sends it` : `Puts ${suggestText} in ${fieldLabel}: ${str(result, "suggest_note") ?? ""}. Apply sends it.`}
              onClick={() => {
                if (field === undefined || suggestValue === null || shows) return;
                edit.setField(field.name, suggestValue);
              }}
            >
              Use {suggestText}
            </button>
          )}
        </div>
      )}
      {typeof typed === "string" && field !== undefined && (
        <div className="readout-typed small">
          {fieldLabel} shows {typed.trim()}
          {fixedUnitOf(field) !== null ? ` ${fixedUnitOf(field)}` : ""}, not applied: the guidance still reads the deck. Apply, then it re-reads.
        </div>
      )}
      {limits.length > 0 && (
        <div role="table" aria-label="The clocks that bound the time step" className="readout-table clocks">
          <div role="row" className="readout-row readout-row-head">
            <span role="columnheader">{str(columns, "clock")}</span>
            <span role="columnheader" className="num">
              {str(columns, "recommended_ns")}
            </span>
            <span role="columnheader" className="num">
              {str(columns, "flag_above_ns")}
            </span>
          </div>
          {limits.map((l) => (
            <div role="row" key={str(l, "id")} className={`readout-row${l["over"] === true ? " warn" : ""}`} data-clock={str(l, "id")}>
              <span role="rowheader" className="readout-clock">
                <strong>{str(l, "label")}</strong>
                {l["governs"] === true && <span className="readout-mark">{str(columns, "governs")}</span>}
                <br />
                <span className="small">{str(l, "sentence")}</span>
              </span>
              <span role="cell" className="num">
                {withUnit(num(l, "recommended_ns"), "recommended_ns", units, precision)}
              </span>
              <span role="cell" className="num">
                {withUnit(num(l, "flag_above_ns"), "flag_above_ns", units, precision)}
              </span>
            </div>
          ))}
        </div>
      )}
      {off !== null && <div className="small muted">{off}</div>}
    </section>
  );
}

const KIND_TONE: Record<string, string> = { fallback: "warn", sds: "quiet", off: "quiet" };

// Under the Gas form: per species the cross section the hard-sphere kernel
// flies, the CCS behind it and its source; gas off and SDS say why none is
// flown.
export function CrossSectionsReadout() {
  const precision = useApp((s) => s.prefs.precision);
  const r = useReadout(CROSS_SECTIONS);
  if (r === null || !("result" in r)) return <Pending r={r} label="Cross section flown" name={CROSS_SECTIONS} />;
  const result = r.result;
  const units = obj(result["units"]);
  const kind = str(result, "kind") ?? "";
  const title = str(result, "title") ?? CROSS_SECTIONS;
  const columns = obj(result["columns"]);
  const species = list(result, "species");
  const foot = str(result, "foot");
  const flagged = (r: Obj) => r["extrapolated"] === true || r["source"] === "fallback";
  return (
    <section className="readout-box" aria-label={title} data-readout={CROSS_SECTIONS} data-kind={kind}>
      <Head title={title} name={CROSS_SECTIONS} />
      <div role="status" className={`readout-verdict ${KIND_TONE[kind] ?? ""}`}>
        {str(result, "head")}
      </div>
      {species.length > 0 && (
        <div role="table" aria-label="Cross section flown per species" className="readout-table sigmas">
          <div role="row" className="readout-row readout-row-head">
            <span role="columnheader">{str(columns, "species")}</span>
            <span role="columnheader" className="num">
              {str(columns, "sigma_m2")}
            </span>
            <span role="columnheader" className="num">
              {str(columns, "ccs_A2")}
            </span>
            <span role="columnheader">{str(columns, "source")}</span>
          </div>
          {species.map((r, i) => (
            <div role="row" key={i} className={`readout-row${flagged(r) ? " warn" : ""}`} data-source={str(r, "source")}>
              <span role="rowheader">{str(r, "label")}</span>
              <span role="cell" className="num">
                {withUnit(num(r, "sigma_m2"), "sigma_m2", units, precision)}
              </span>
              <span role="cell" className="num">
                {withUnit(num(r, "ccs_A2"), "ccs_A2", units, precision)}
              </span>
              <span role="cell" className={flagged(r) ? undefined : "muted"}>
                {flagged(r) ? <strong>{str(r, "source")}</strong> : str(r, "source")}
              </span>
            </div>
          ))}
        </div>
      )}
      {foot !== null && <div className="small muted">{foot}</div>}
    </section>
  );
}
