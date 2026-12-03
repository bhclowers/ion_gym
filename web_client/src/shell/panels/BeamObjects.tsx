// Ions › Beam (board R7_Beam): the assembly's beam. Format chooses the
// fields, distribution fills them (beam_spec's tables, through the engine);
// a beam envelope shows its planes with the engine's emittance (and, in
// Advanced, beta and alpha); Fit to packet fits the packet's rows and fills
// the form; Apply regenerates and stamps the packet (assembly.set_beam, one
// undoable command). States: no assembly; born from a stage (explained,
// read-only); a literal packet with no stamp; declared; edited; fitted
// (with each plane's curvature); a field refused (next to it, in the
// engine's words); applying; Apply refused.

import { useState } from "react";
import { useApp } from "../../state/context";
import { toneClass, useAssembly } from "../../state/assembly";
import {
  ENVELOPE,
  emptyForm,
  formChanges,
  outgoing,
  pickFormat,
  sameForm,
  scalarKeys,
  transverse,
  type BeamCheck,
  type BeamFit,
  type BeamForm,
  type BeamInfo,
  type BeamTables,
  type Dist,
  type Refusal,
} from "../../state/beam";
import { useQuery } from "../../state/queries";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";

const BEAM = "assembly.beam";
const CHECK = "assembly.beam_check";
const FIT = "assembly.beam_fit";
const SET = "assembly.set_beam";

export function useBeam(): { beam: BeamInfo | null; problem: string | null } {
  const asm = useAssembly();
  const entry = useQuery(BEAM, asm === null ? null : {});
  // the last answer stays while the beam is read again
  return {
    beam: entry === undefined || entry.status === "error" || entry.result === undefined ? null : (entry.result as BeamInfo),
    problem: entry?.status === "error" ? (entry.problem ?? null) : null,
  };
}

export function BeamSection() {
  const asm = useAssembly();
  const { beam, problem } = useBeam();
  if (asm === null) {
    return (
      <div className="beam-note" data-beam-state="none">
        <strong>No assembly is loaded</strong>
        <span>Beam declares the packet an assembly flies: its formats, distributions and envelope. A single deck's ions are set in Ions › Source. Open an assembly in I/O › Assembly.</span>
      </div>
    );
  }
  if (problem !== null) return <p className="problem">The beam could not be read ({BEAM}): {problem}</p>;
  if (beam === null) return <p className="muted">Reading the beam.</p>;
  if (beam.kind === "from_stage" && beam.from_stage !== null) return <BornFromStage info={beam.from_stage} />;
  return <BeamFormView key={`${asm.name}|${beam.status}`} beam={beam} />;
}

// A beam born from a stage: explained, read-only (R7 B3).
function BornFromStage({ info }: { info: NonNullable<BeamInfo["from_stage"]> }) {
  const asm = useAssembly();
  const run = useApp((s) => s.run);
  const setSection = useApp((s) => s.setSection);
  const edit = async () => {
    if (asm !== null && asm.editing !== info.stage) await run("assembly.select", { stage: info.stage });
    setSection("ions", "source");
  };
  return (
    <div className="beam-note" data-beam-state="stage">
      <strong>{info.title}</strong>
      <span>{info.text}</span>
      <CmdButton action="edit-stage-source" label={`Edit ${info.stage}'s source`} onClick={() => void edit()}>
        Edit {info.stage}'s source
      </CmdButton>
    </div>
  );
}

function BeamFormView({ beam }: { beam: BeamInfo }) {
  const t = beam.tables;
  const draft = useApp((s) => s.beamDraft);
  const setDraft = useApp((s) => s.setBeamDraft);
  const send = useApp((s) => s.send);
  const run = useApp((s) => s.run);
  const setPaneTab = useApp((s) => s.setPaneTab);
  const outcome = useApp((s) => s.lastOutcome);
  const applyRefusal = useApp((s) => s.sectionRefusals[SET] ?? null);
  const [advanced, setAdvanced] = useState(false);
  const [fitProblem, setFitProblem] = useState<string | null>(null);
  const base = beam.form;
  const form: BeamForm = draft?.form ?? base ?? emptyForm(t);
  const fitted = draft?.fitted ?? null;
  const edited = draft !== null && !sameForm(draft.form, base);
  const declaredNow = beam.kind === "declared" || edited || fitted !== null;
  const check = useQuery(CHECK, declaredNow ? outgoing(t, form) : null);
  const checked = check?.status === "ok" ? (check.result as BeamCheck) : null;
  const refusals = checked?.refusals ?? [];
  const applying = outcome?.command === SET && outcome.status === "sent";
  const env = form.position_format === ENVELOPE;

  const update = (next: BeamForm) => setDraft({ form: next, base, fitted });
  const fit = async () => {
    setFitProblem(null);
    const r = await send(FIT, {});
    if (!r.ok) {
      setFitProblem(r.message);
      return;
    }
    const d = r.result as BeamFit;
    setDraft({ form: d.form, base, fitted: d });
    setPaneTab("beam");
  };

  const changes = fitted !== null ? [] : formChanges(t, base, form);
  const hasChanges = edited || fitted !== null;
  const n = form.n ?? 0;
  let barText = "No changes";
  if (fitted !== null) barText = `Fitted to the packet: ${fitted.filled} fields filled. Apply regenerates ${n} ions from the fit and replaces the packet.`;
  else if (hasChanges && refusals.length > 0) barText = `${changes.length} change${changes.length === 1 ? "" : "s"}; ${refusals[0]?.label ?? "a field"} is refused (see the field). Apply is off until it passes.`;
  else if (hasChanges) barText = `${changes.length} change${changes.length === 1 ? "" : "s"}: ${changes.join("; ")}. Apply regenerates ${n} ions and stamps them.`;
  else if (beam.kind === "literal") barText = `This packet is ${beam.n_rows} literal rows with no stamp: Fit to packet fills the form from them.`;
  const applyWhy = !hasChanges
    ? "no changes"
    : applying
      ? "applying"
      : check === undefined || check.status === "loading"
        ? "checking the declaration"
        : check.status === "error"
          ? `the declaration could not be checked (${CHECK}: ${check.problem ?? "no answer"})`
          : refusals.length > 0
            ? `${refusals[0]?.label ?? "a field"} is refused`
            : null;
  const chip = applying
    ? { text: "applying", tone: "info" }
    : fitted !== null
      ? { text: "fitted, not applied", tone: "info" }
      : edited
        ? { text: "edited, not applied", tone: "info" }
        : beam.chip;
  const fitWhy = beam.kind === "single" ? "the beam is one ion; a spread needs at least 3" : null;

  return (
    <div className="beam-form" data-beam-state={applying ? "applying" : fitted !== null ? "fitted" : edited ? (refusals.length > 0 ? "refused" : "edited") : beam.kind}>
      <div className="beam-head">
        <span className="small">The assembly's beam: what Fly › Whole assembly flies. Apply regenerates the packet and writes it into the assembly.</span>
        <span className={toneClass(chip.tone)} data-chip="beam">
          {chip.text}
        </span>
      </div>
      <div className="beam-row">
        <div className="segmented-btns" role="radiogroup" aria-label="Beam form">
          {(["simple", "advanced"] as const).map((m) => (
            <button key={m} type="button" role="radio" aria-checked={advanced === (m === "advanced")} className="seg-btn" onClick={() => setAdvanced(m === "advanced")}>
              {m === "simple" ? "Simple" : "Advanced"}
            </button>
          ))}
        </div>
        <span className="muted small">{advanced ? "Every field, with β and α." : "The main fields; Advanced shows every one."}</span>
      </div>
      <div className="beam-grid">
        <NumberRow label="Ions" value={form.n} integer onChange={(v) => update({ ...form, n: v })} refusal={refusals.find((r) => r.field === "n")} note={`${beam.mass_label ?? "no mass (beam.mz)"} · seed ${beam.seed ?? "random"} from Ions › Run seed`} />
        <FormatRow label="Position" list={t.position_formats} value={form.position_format} onPick={(id) => update(pickFormat(form, "position_format", id, t))} />
        <FormatRow label="Velocity" list={t.velocity_formats} value={form.velocity_format} onPick={(id) => update(pickFormat(form, "velocity_format", id, t))} />
        {env && <AxisRow t={t} form={form} advanced={advanced} onChange={update} />}
      </div>
      {env && <PlanesTable t={t} form={form} advanced={advanced} checked={checked} refusals={refusals} onChange={update} />}
      <ScalarsTable t={t} form={form} advanced={advanced} refusals={refusals} onChange={update} />
      <div className="beam-row">
        <CmdButton command={FIT} label="Fit to packet" className={beam.kind === "literal" ? "btn-accent" : undefined} disabledReason={fitWhy} title={`${FIT}: fit an envelope to the packet's ${beam.n_rows} rows (beam.ions)`} onClick={() => void fit()}>
          Fit to packet
        </CmdButton>
        <span className="muted small">
          {beam.kind === "literal" ? `Fits a declaration to the ${beam.n_rows} rows, so the same beam can be drawn at any count.` : "Fits an envelope to the packet's rows; the form fills, nothing is written."}
        </span>
      </div>
      {hasChanges && <GeneralRefusals refusals={refusals} />}
      {fitted !== null && (
        <div role="status" className="beam-fit" data-curvature={fitted.warning !== null ? "warn" : "ok"}>
          {fitted.text}
          {fitted.warning !== null && ` ${fitted.warning}`}
        </div>
      )}
      {fitProblem !== null && (
        <div role="alert" className="asm-refused">
          {fitProblem}
        </div>
      )}
      {applyRefusal !== null && (
        <div role="alert" className="asm-refused" data-apply-refused>
          {applyRefusal.message.replace(/^assembly\.set_beam: /, `${SET} refused: `)}
        </div>
      )}
      <div className="change-bar" data-beam-bar>
        <span className="change-summary">{barText}</span>
        <span className="spacer" />
        <CmdButton action="revert" label="Revert" disabledReason={hasChanges ? null : "no changes"} onClick={() => setDraft(null)}>
          Revert
        </CmdButton>
        <CmdButton command={SET} label={applying ? "Applying…" : "Apply"} className="btn-primary" disabledReason={applyWhy} title={`${SET}: regenerate the packet from this declaration and stamp it (one undoable command)`} onClick={() => void run(SET, outgoing(t, form))}>
          {applying ? "Applying…" : "Apply"}
        </CmdButton>
      </div>
    </div>
  );
}

// The refusals no field of the form carries (the run seed, the ion mass, a
// format, the declaration as a whole), each by its label, in the engine's
// words.
function GeneralRefusals({ refusals }: { refusals: Refusal[] }) {
  const own = (f: string | null) => f !== null && (f === "n" || f.startsWith("planes.") || f.startsWith("scalars."));
  const rest = refusals.filter((r) => !own(r.field));
  if (rest.length === 0) return null;
  return (
    <div role="alert" className="asm-refused" data-general-refusals>
      {rest.map((r) => (
        <span key={`${r.field ?? ""}|${r.message}`}>
          {r.label}: {r.message}
        </span>
      ))}
    </div>
  );
}

function FieldError({ refusal }: { refusal: Refusal | undefined }) {
  if (refusal === undefined) return null;
  return (
    <span role="alert" className="field-error" data-refused={refusal.field ?? ""}>
      {refusal.message}
    </span>
  );
}

// A number typed as text: committed when it reads as a number; while it
// does not, the field says so and the form keeps its last number.
function NumInput({ value, label, integer, invalid, onChange }: { value: number | null | undefined; label: string; integer?: boolean; invalid?: boolean; onChange: (v: number | null) => void }) {
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? (value === null || value === undefined ? "" : String(value));
  const parse = (s: string): number | null | undefined => {
    if (s.trim() === "") return null;
    const v = Number(s);
    if (!Number.isFinite(v) || (integer === true && !Number.isInteger(v))) return undefined;
    return v;
  };
  const bad = text !== null && parse(text) === undefined;
  return (
    <input
      aria-label={label}
      value={shown}
      inputMode="decimal"
      aria-invalid={bad || invalid || undefined}
      title={bad ? `not ${integer === true ? "a whole number" : "a number"}` : undefined}
      className="beam-num"
      onChange={(e) => {
        setText(e.target.value);
        const v = parse(e.target.value);
        if (v !== undefined) onChange(v);
      }}
      onBlur={() => setText(null)}
    />
  );
}

function NumberRow({ label, value, integer, note, refusal, onChange }: { label: string; value: number | null; integer?: boolean; note: string; refusal: Refusal | undefined; onChange: (v: number | null) => void }) {
  return (
    <>
      <span className="asm-label">{label}</span>
      <span className="beam-value">
        <NumInput label={label} value={value} integer={integer} invalid={refusal !== undefined} onChange={onChange} />
        <span className="muted small">{note}</span>
        <FieldError refusal={refusal} />
      </span>
      <HelpTip label={label} text="How many ions the declaration draws. The mass and charge are the assembly's (beam.mz); every random draw takes the run seed, so one seed governs every draw." cost={null} />
    </>
  );
}

function FormatRow({ label, list, value, onPick }: { label: string; list: BeamTables["position_formats"]; value: string | null; onPick: (id: string) => void }) {
  return (
    <>
      <span className="asm-label">{label}</span>
      <span className="segmented-btns" role="radiogroup" aria-label={`${label} format`}>
        {list.map((f) => (
          <button key={f.id} type="button" role="radio" aria-checked={value === f.id} className="seg-btn" title={f.help} onClick={() => onPick(f.id)}>
            {f.label}
          </button>
        ))}
      </span>
      <span />
    </>
  );
}

function AxisRow({ t, form, advanced, onChange }: { t: BeamTables; form: BeamForm; advanced: boolean; onChange: (f: BeamForm) => void }) {
  const sign = form.axis_sign >= 0 ? "+" : "−";
  return (
    <>
      <span className="asm-label">Axis</span>
      <span className="beam-value">
        <span className="segmented-btns" role="radiogroup" aria-label="Propagation axis">
          {t.axes.map((a) => (
            <button key={a} type="button" role="radio" aria-checked={form.axis === a} className="seg-btn" onClick={() => onChange({ ...form, axis: a })}>
              {a}
            </button>
          ))}
        </span>
        {advanced ? (
          <span className="segmented-btns" role="radiogroup" aria-label="Direction of travel">
            {[1, -1].map((s) => (
              <button key={s} type="button" role="radio" aria-checked={Math.sign(form.axis_sign) === s} className="seg-btn" onClick={() => onChange({ ...form, axis_sign: s })}>
                {s > 0 ? "+" : "−"}
              </button>
            ))}
          </span>
        ) : (
          <span className="muted small">
            travels toward {sign}
            {form.axis ?? "?"} (direction of travel in Advanced)
          </span>
        )}
      </span>
      <HelpTip label="axis" text="The direction the beam travels; divergences are angles relative to it. The direction of travel (axis_sign) is set in Advanced." cost={null} />
    </>
  );
}

function PlanesTable({ t, form, advanced, checked, refusals, onChange }: { t: BeamTables; form: BeamForm; advanced: boolean; checked: BeamCheck | null; refusals: Refusal[]; onChange: (f: BeamForm) => void }) {
  const fields = t.plane_fields.filter((f) => advanced || f.simple);
  const eps = t.twiss_units["emittance"] ?? "";
  const set = (ax: string, key: string, v: unknown) => onChange({ ...form, planes: { ...form.planes, [ax]: { ...(form.planes[ax] ?? {}), [key]: v } } });
  const toggle = (ax: string, on: boolean) => {
    const planes = { ...form.planes };
    if (on) planes[ax] = planes[ax] ?? {};
    else delete planes[ax];
    onChange({ ...form, planes });
  };
  return (
    <div className="beam-block">
      <h3 className="section-title">Envelope, per transverse plane</h3>
      <table className="data-table beam-planes" aria-label="Envelope planes">
        <thead>
          <tr>
            <th scope="col">Plane</th>
            <th scope="col">On</th>
            {fields.map((f) => (
              <th key={f.key} scope="col" title={`${f.label}${f.unit !== null ? `, ${f.unit}` : ""}`}>
                {f.label}
                {f.unit !== null ? ` (${f.unit})` : ""}
              </th>
            ))}
            {!advanced && <th scope="col">ε ({eps})</th>}
          </tr>
        </thead>
        <tbody>
          {transverse(t, form.axis).flatMap((ax) => {
            const p = form.planes[ax];
            const tw = checked?.planes[ax];
            const mine = refusals.filter((r) => r.field?.startsWith(`planes.${ax}`) === true);
            const rows = [
              <tr key={ax} data-plane={ax}>
                <th scope="row">{ax}</th>
                <td>
                  <input type="checkbox" aria-label={`Plane ${ax} on`} checked={p !== undefined} onChange={(e) => toggle(ax, e.target.checked)} />
                </td>
                {fields.map((f) => (
                  <td key={f.key}>
                    {f.key === "distribution" ? (
                      <select aria-label={`${ax} ${f.label.toLowerCase()}`} value={String(p?.[f.key] ?? f.default ?? "")} disabled={p === undefined} onChange={(e) => set(ax, f.key, e.target.value)}>
                        {t.plane_distributions.map((d) => (
                          <option key={d.id} value={d.id}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <NumInput
                        label={`${ax} ${f.label.toLowerCase()}${f.unit !== null ? `, ${f.unit}` : ""}`}
                        value={(p?.[f.key] as number | undefined) ?? (typeof f.default === "number" ? f.default : null)}
                        invalid={mine.some((r) => r.field === `planes.${ax}.${f.key}`)}
                        onChange={(v) => set(ax, f.key, v)}
                      />
                    )}
                  </td>
                ))}
                {!advanced && (
                  <td className="num" data-eps={ax}>
                    {mine.length > 0 ? "—" : (tw?.emittance_text.replace(` ${eps}`, "") ?? "—")}
                  </td>
                )}
              </tr>,
            ];
            if (advanced && p !== undefined)
              rows.push(
                <tr key={`${ax}-twiss`} className="beam-sub">
                  <td colSpan={fields.length + 2}>{mine.length > 0 ? "ε, β, α: none while a field is refused" : tw !== undefined ? `ε ${tw.emittance_text} · β ${tw.beta_text} · α ${tw.alpha_text}` : "ε, β, α: —"}</td>
                </tr>,
              );
            for (const r of mine)
              rows.push(
                <tr key={`${ax}-err-${r.field ?? ""}`} className="beam-sub">
                  <td colSpan={fields.length + 2}>
                    <FieldError refusal={r} />
                  </td>
                </tr>,
              );
            return rows;
          })}
        </tbody>
      </table>
      <p className="muted small">size: half-width · divergence: half-angle · focus at: distance to the waist (0: at it, +: converging downstream) · ε, β, α from the engine</p>
    </div>
  );
}

function ScalarsTable({ t, form, advanced, refusals, onChange }: { t: BeamTables; form: BeamForm; advanced: boolean; refusals: Refusal[]; onChange: (f: BeamForm) => void }) {
  const keys = scalarKeys(t, form, advanced);
  const env = form.position_format === ENVELOPE;
  const set = (key: string, d: Dist) => onChange({ ...form, scalars: { ...form.scalars, [key]: d } });
  const title = env ? "Energy and time of birth" : "Scalars of the chosen formats";
  return (
    <div className="beam-block">
      <h3 className="section-title">{title}</h3>
      <table className="data-table beam-scalars" aria-label="Scalars">
        <thead>
          <tr>
            <th scope="col">Scalar</th>
            <th scope="col">Distribution</th>
            <th scope="col">Parameters</th>
          </tr>
        </thead>
        <tbody>
          {keys.map((k) => {
            const lab = t.scalars[k];
            const d = form.scalars[k];
            const kind = d?.kind;
            const info = t.distributions.find((x) => x.id === kind);
            const mine = refusals.filter((r) => r.field === `scalars.${k}` || r.field?.startsWith(`scalars.${k}.`) === true);
            return (
              <tr key={k} data-scalar={k}>
                <th scope="row" title={k}>
                  {lab?.label ?? k}
                  {env && k === `${form.axis ?? ""}_mm` ? ", along the axis" : ""} {lab?.unit != null && <span className="muted">({lab.unit})</span>}
                </th>
                <td>
                  {kind === "list" ? (
                    <span className="muted small">{t.list_note}</span>
                  ) : (
                    <select aria-label={`${lab?.label ?? k} distribution`} value={kind ?? ""} onChange={(e) => set(k, { kind: e.target.value })}>
                      <option value="" disabled>
                        —
                      </option>
                      {t.distributions
                        .filter((x) => x.in_form)
                        .map((x) => (
                          <option key={x.id} value={x.id}>
                            {x.label}
                          </option>
                        ))}
                    </select>
                  )}
                </td>
                <td>
                  {kind === "list" ? (
                    <span className="muted small">list of {String(d?.["n_values"] ?? "?")} values: edit in the JSON</span>
                  ) : (
                    <span className="beam-params">
                      {(info?.params ?? []).map((p) => (
                        <label key={p.key} className="beam-param">
                          <span className="muted small">
                            {p.label}
                            {p.unit !== null ? ` (${p.unit})` : ""}
                          </span>
                          <NumInput label={`${lab?.label ?? k} ${p.label}`} value={d?.[p.key] as number | undefined} invalid={mine.length > 0} onChange={(v) => set(k, { ...(d ?? {}), [p.key]: v })} />
                        </label>
                      ))}
                    </span>
                  )}
                  {mine.map((r) => (
                    <FieldError key={r.field ?? ""} refusal={r} />
                  ))}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
