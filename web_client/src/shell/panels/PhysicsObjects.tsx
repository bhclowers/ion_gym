// The PE surface section (board R5_Readouts), in the Analyze workspace (the
// file keeps the name of the command's physics namespace): the settings of
// physics.pe_surface, each row the engine's label, a control
// and its help, and Compute PE surface, which opens the PE surface tab on
// the right. Every label, choice name, default and reason is the engine's:
// the choices are named by the registry's choice labels, a setting the
// deck does not read is dimmed with the engine's note, and the lab time is
// dimmed with the reason the last surface gave. The settings are kept for
// the session; a Compute with the same settings in the same engine state
// shows the kept surface again (a query: nothing changes).

import { useId, useMemo, useState, type ReactNode } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { FieldControl } from "../../forms/FieldControl";
import {
  argsOmittingDefaults,
  choiceState,
  choiceText,
  defaultFormValue,
  emptyMeaningOf,
  fieldsOf,
  fixedUnitOf,
  labelText,
  notApplying,
  type FieldModel,
  type FormValue,
} from "../../forms/schema";
import { formatNumber } from "../../format";
import type { EngineState } from "../../protocol/types";
import { useApp } from "../../state/context";
import { PE_COMMAND, peStale } from "../../state/peSurface";
import { useChoices } from "../../state/queries";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { firstStaleField } from "../PipelineStrip";

// The settings the section shows, in the board's order (the run whose paths
// are draped is the active run: drape_run is left to the engine).
const SHOWN = ["species", "component", "plane", "cut_node", "cut_mm", "electrodes", "trust_cells", "lab_time_us", "drape", "drape_scope"] as const;

type Values = Record<string, FormValue>;

function Row({ f, labelFor, children }: { f: FieldModel; labelFor?: string; children: ReactNode }) {
  return (
    <div className="analysis-row" data-pe-row={f.name}>
      {labelFor !== undefined ? (
        <label htmlFor={labelFor} className="analysis-label">
          <ArgLabel f={f} />
        </label>
      ) : (
        <span className="analysis-label">
          <ArgLabel f={f} />
        </span>
      )}
      <div className="analysis-control">{children}</div>
      <HelpTip label={labelText(f)} text={f.help} cost={null} />
    </div>
  );
}

// A fixed set as one segmented control, each value named by the engine;
// dimmed, with the reason beside it, when the setting is not read.
function Segments({ f, value, onChange, shown, why }: { f: FieldModel; value: FormValue; onChange: (v: string) => void; shown: number[]; why: string | null }) {
  const name = useId();
  const whyId = `${name}-why`;
  return (
    <>
      <fieldset className="pref segmented pe-seg" disabled={why !== null} title={why ?? undefined} aria-describedby={why !== null ? whyId : undefined} data-choices={f.name}>
        <legend className="sr-only">{labelText(f)}</legend>
        {shown.map((i) => (
          <label key={i} className="radio">
            <input type="radio" name={name} value={String(i)} checked={value === String(i)} onChange={() => onChange(String(i))} /> {choiceText(f, f.options[i])}
          </label>
        ))}
      </fieldset>
      {why !== null && (
        <span id={whyId} className="small muted pe-why">
          {why}
        </span>
      )}
    </>
  );
}

// A whole number stepped one at a time; the engine refuses a value outside
// its range in its own words.
function Stepper({ label, text, onStep, disabledWhy }: { label: string; text: string; onStep: (d: number) => void; disabledWhy: string | null }) {
  return (
    <span className="pe-stepper" role="group" aria-label={label}>
      <CmdButton action="step-down" label={`${label}: one fewer`} className="pe-step" disabledReason={disabledWhy} onClick={() => onStep(-1)}>
        −
      </CmdButton>
      <span className="pe-step-text num" aria-live="polite">
        {text}
      </span>
      <CmdButton action="step-up" label={`${label}: one more`} className="pe-step" disabledReason={disabledWhy} onClick={() => onStep(1)}>
        +
      </CmdButton>
    </span>
  );
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

// Why Compute cannot run now, from the engine's state; null when it can.
function computeReason(info: unknown, state: EngineState | null, pending: boolean): string | null {
  if (info === undefined) return `${PE_COMMAND} is not in the engine's command registry`;
  if (state === null) return "waiting for the engine";
  if (state.deck === null) return state.pipeline["geometry"]?.reason || "no deck is loaded";
  const stage = firstStaleField(state);
  if (stage !== null) {
    const st = state.pipeline[stage];
    return `${stage} is ${st?.status ?? "not reported"}${st?.reason ? `, ${st.reason}` : ""}: Solve (top bar) first`;
  }
  if (pending) return "the PE surface is being computed";
  return null;
}

export function PeSurfaceSection() {
  const info = useApp((s) => s.command(PE_COMMAND));
  const state = useApp((s) => s.state);
  const peForm = useApp((s) => s.peForm);
  const setPeForm = useApp((s) => s.setPeForm);
  const computePe = useApp((s) => s.computePe);
  const pending = useApp((s) => s.pending.pe !== undefined);
  const stored = useApp((s) => s.results.pe);
  const precision = useApp((s) => s.prefs.precision);
  const { sources, problem } = useChoices();
  const [errors, setErrors] = useState<Record<string, string>>({});
  const base = useId();
  const fields = useMemo(() => {
    if (info === undefined) return [];
    const all = fieldsOf(info.schema);
    return SHOWN.map((n) => all.find((f) => f.name === n)).filter((f): f is FieldModel => f !== undefined);
  }, [info]);
  const values: Values = useMemo(() => ({ ...Object.fromEntries(fields.map((f) => [f.name, defaultFormValue(f)])), ...peForm }), [fields, peForm]);
  if (info === undefined) return <p className="problem">{PE_COMMAND} is not in the engine's command registry.</p>;

  const last = stored?.command === PE_COMMAND ? asRecord(stored.result) : null;
  const stale = last !== null && peStale(last, state);
  const caps = state?.capabilities ?? null;
  const why = (f: FieldModel) => notApplying(f, fields, values, caps);
  const field = (n: string) => fields.find((f) => f.name === n);
  const set = (n: string, v: FormValue) => setPeForm({ [n]: v });
  const reason = computeReason(info, state, pending);

  const compute = () => {
    const read = fields.filter((f) => why(f) === null);
    const built = argsOmittingDefaults(read, values);
    setErrors(built.errors);
    if (Object.keys(built.errors).length === 0) void computePe(built.args);
  };

  const enumRow = (n: string, shown?: (f: FieldModel) => number[]) => {
    const f = field(n);
    if (f === undefined) return null;
    return (
      <Row key={n} f={f}>
        <Segments f={f} value={values[n] ?? ""} onChange={(v) => set(n, v)} shown={shown?.(f) ?? f.options.map((_, i) => i)} why={why(f)} />
      </Row>
    );
  };

  // Species: the deck's masses, each as the engine names it; with one mass
  // an empty choice is that mass (the engine's empty).
  const species = field("species");
  const masses = sources?.["deck_masses"];
  const speciesChoice = species === undefined ? null : choiceState(species, sources, problem);
  const speciesRow =
    species === undefined || speciesChoice === null ? null : (
      <Row key="species" f={species}>
        {"why" in speciesChoice || masses === undefined ? (
          <span className="small muted">{"why" in speciesChoice ? speciesChoice.why : ""}</span>
        ) : (
          <fieldset className="pref segmented pe-seg" data-choices="species">
            <legend className="sr-only">{labelText(species)}</legend>
            {masses.values.map((m, i) => {
              const held = values["species"] ?? "";
              const on = held === m || (held === "" && masses.values.length === 1);
              return (
                <label key={m} className="radio">
                  <input type="radio" name={`${base}-species`} value={m} checked={on} onChange={() => set("species", m)} /> {masses.labels?.[i] ?? m}
                </label>
              );
            })}
          </fieldset>
        )}
      </Row>
    );

  // Plane: the planes the last surface listed for this deck, else every
  // choice; on a deck that has one plane, the engine's note (and the plane
  // the last surface was drawn on).
  const plane = field("plane");
  const planes = Array.isArray(last?.["planes"]) ? (last["planes"] as unknown[]) : null;
  const planeRow =
    plane === undefined ? null : why(plane) !== null ? (
      <Row key="plane" f={plane}>
        <span className="small">{typeof last?.["plane_label"] === "string" ? `${last["plane_label"]}; ` : ""}</span>
        <span className="small muted">{why(plane)}</span>
      </Row>
    ) : (
      enumRow("plane", (f) => f.options.map((_, i) => i).filter((i) => planes === null || planes.includes(f.options[i])))
    );

  // Cut: the node along the plane's normal, stepped from the node the last
  // surface was cut at, or a position typed in mm (cut_mm: the engine takes
  // the nearest node); its count and position are the engine's. Stepping
  // clears a typed position and typing clears a stepped node, so one is
  // sent.
  const cutF = field("cut_node");
  const cutMmF = field("cut_mm");
  const cut = asRecord(last?.["cut"]);
  const nNodes = typeof cut?.["n_nodes"] === "number" ? cut["n_nodes"] : null;
  const cutHeld = values["cut_node"] ?? "";
  const cutNode = typeof cutHeld === "string" && cutHeld.trim() !== "" ? Number(cutHeld) : typeof cut?.["node"] === "number" ? cut["node"] : null;
  const cutText =
    cutNode === null
      ? cutF !== undefined
        ? (emptyMeaningOf(cutF) ?? "")
        : ""
      : cut !== null && cut["node"] === cutNode && typeof cut["position_mm"] === "number"
        ? `${String(cut["axis"])} = ${formatNumber(cut["position_mm"], precision)} mm (node ${cutNode})`
        : `node ${cutNode}${nNodes !== null ? ` of 0 to ${nNodes - 1}` : ""}`;
  const cutRow =
    cutF === undefined || why(cutF) !== null ? null : (
      <Row key="cut_node" f={cutF}>
        <Stepper
          label={labelText(cutF)}
          text={cutText}
          disabledWhy={cutNode === null || nNodes === null ? "compute once: the surface states the nodes along the normal" : null}
          onStep={(d) => {
            if (cutNode === null || nNodes === null) return;
            setPeForm({ cut_node: String(Math.min(nNodes - 1, Math.max(0, cutNode + d))), cut_mm: "" });
          }}
        />
        {cutMmF !== undefined && why(cutMmF) === null && (
          <>
            <label htmlFor={`${base}-cut-mm`} className="small muted">
              {labelText(cutMmF)}
            </label>
            <FieldControl
              f={cutMmF}
              id={`${base}-cut-mm`}
              value={values["cut_mm"] ?? ""}
              onChange={(v) => setPeForm({ cut_mm: v, cut_node: "" })}
              choice={{ values: [] }}
              mode="form"
              invalid={errors["cut_mm"] !== undefined}
              empty={typeof cut?.["first_mm"] === "number" && typeof cut["last_mm"] === "number" ? `${formatNumber(cut["first_mm"], precision)} to ${formatNumber(cut["last_mm"], precision)}` : undefined}
            />
            {fixedUnitOf(cutMmF) !== null && <span className="unit">{fixedUnitOf(cutMmF)}</span>}
          </>
        )}
        {errors["cut_mm"] !== undefined && (
          <span role="alert" className="field-error small">
            {errors["cut_mm"]}
          </span>
        )}
      </Row>
    );

  // Trust radius: whole cells; its width in mm as the last surface stated it.
  const trustF = field("trust_cells");
  const trustHeld = Number(values["trust_cells"] ?? "");
  const trust = asRecord(last?.["trust"]);
  const trustRow =
    trustF === undefined ? null : (
      <Row key="trust_cells" f={trustF}>
        <Stepper
          label={labelText(trustF)}
          text={Number.isFinite(trustHeld) ? `${trustHeld} ${trustHeld === 1 ? "cell" : "cells"}` : String(values["trust_cells"])}
          disabledWhy={null}
          onStep={(d) => set("trust_cells", String((Number.isFinite(trustHeld) ? trustHeld : 0) + d))}
        />
        {trust !== null && trust["cells"] === trustHeld && typeof trust["trust_mm"] === "number" && (
          <span className="small muted">= {formatNumber(trust["trust_mm"], precision)} mm</span>
        )}
        {errors["trust_cells"] !== undefined && (
          <span role="alert" className="field-error small">
            {errors["trust_cells"]}
          </span>
        )}
      </Row>
    );

  // Lab time: dimmed with the reason the last surface gave when no drive
  // is drawn at a lab time.
  const labF = field("lab_time_us");
  const lab = asRecord(last?.["lab_time"]);
  const labWhy = lab !== null && lab["available"] === false && typeof lab["reason"] === "string" ? lab["reason"] : null;
  const labRow =
    labF === undefined ? null : (
      <Row key="lab_time_us" f={labF} labelFor={`${base}-lab`}>
        <FieldControl
          f={labF}
          id={`${base}-lab`}
          value={values["lab_time_us"] ?? ""}
          onChange={(v) => set("lab_time_us", v)}
          choice={{ values: [] }}
          mode="form"
          disabled={labWhy !== null}
          invalid={errors["lab_time_us"] !== undefined}
          describedBy={labWhy !== null ? `${base}-lab-why` : undefined}
          empty={emptyMeaningOf(labF) !== null ? `default: ${emptyMeaningOf(labF) as string}` : undefined}
        />
        {fixedUnitOf(labF) !== null && <span className="unit">{fixedUnitOf(labF)}</span>}
        {labWhy !== null && (
          <span id={`${base}-lab-why`} className="small muted pe-why">
            {labWhy}
          </span>
        )}
        {errors["lab_time_us"] !== undefined && (
          <span role="alert" className="field-error small">
            {errors["lab_time_us"]}
          </span>
        )}
      </Row>
    );

  // The paths: the drape on or off, its scope, and what the last surface
  // draped, in its words.
  const drapeF = field("drape");
  const drape = asRecord(last?.["drape"]);
  const drapeNote =
    drape === null
      ? null
      : drape["drawn"] === true
        ? `Run “${String(drape["run"] ?? "")}”: ${String(drape["scope_reason"] ?? drape["scope"] ?? "")}${typeof drape["slab_mm"] === "number" ? `; slab ±${formatNumber(drape["slab_mm"], precision)} mm about the cut` : ""}.`
        : typeof drape["reason"] === "string"
          ? drape["reason"]
          : null;
  const drapeRow =
    drapeF === undefined ? null : (
      <Row key="drape" f={drapeF} labelFor={`${base}-drape`}>
        <FieldControl f={drapeF} id={`${base}-drape`} value={values["drape"] ?? false} onChange={(v) => set("drape", v)} choice={{ values: [] }} mode="settings" />
      </Row>
    );

  return (
    <section className="panel-section analysis-form pe-section" aria-label="PE surface settings">
      {speciesRow}
      {enumRow("component")}
      {planeRow}
      {cutRow}
      {enumRow("electrodes")}
      {trustRow}
      {labRow}
      {drapeRow}
      {enumRow("drape_scope")}
      {drapeNote !== null && <p className="small muted pe-drape-note">{drapeNote}</p>}
      <div className="form-actions pe-compute">
        <span className="small pe-foot">{stale ? "The drive changed since this result: compute again to update." : `${PE_COMMAND} · kept until a setting or the deck changes`}</span>
        <CmdButton command={PE_COMMAND} label="Compute PE surface" className="btn-primary" disabledReason={reason} onClick={compute}>
          Compute PE surface
        </CmdButton>
      </div>
    </section>
  );
}
