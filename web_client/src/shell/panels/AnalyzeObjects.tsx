// The Analyze workspace's sections: Plot, Stats, Thermal, Hotspots and
// Impact, each a settings form filled from the engine schema's defaults
// with a button that runs its analysis; the result opens in the analysis's
// own tab on the right. The run they read is chosen once, under the
// section list.
//
// Plot opens on the engine's defaults (x and y as the schema gives them,
// group empty so the engine chooses it); the controls then show what it
// resolved, with its reasons. The data colors of Plot, Thermal and Impact
// follow the palette's scheme (Hotspots is a continuous map and takes
// none). Thermal and Hotspots pick a mass from the run's masses with their
// ion counts.

import { useEffect, useId, useMemo, useState, type ReactNode } from "react";
import { FieldControl } from "../../forms/FieldControl";
import { MassPicker, massProblem, massesOf, shownMass } from "../../forms/MassPicker";
import { TagSelector } from "../../forms/TagSelector";
import {
  labelText,
  fixedUnitOf,
  argsOmittingDefaults,
  choiceState,
  defaultFormValue,
  emptyMeaningOf,
  fieldsOf,
  formValueOf,
  fullEmptyMeaningOf,
  type FieldModel,
  type FormValue,
} from "../../forms/schema";
import type { ChoiceSources } from "../../protocol/types";
import { useApp } from "../../state/context";
import { withRadial, withScheme } from "../../state/commands";
import { useChoices, useLabelMode, useWithLabels } from "../../state/queries";
import { paletteOf } from "../../theme/palettes";
import { ArgLabel } from "../../forms/ArgLabel";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";

type Values = Record<string, FormValue>;

function useFields(command: string, names: readonly string[]): FieldModel[] {
  const info = useApp((s) => s.command(command));
  return useMemo(() => {
    if (info === undefined) return [];
    const all = fieldsOf(info.schema);
    return names.map((n) => all.find((f) => f.name === n)).filter((f): f is FieldModel => f !== undefined);
  }, [info, names]);
}

// A form's starting values: each field at the schema's default.
function defaultsOf(fields: FieldModel[]): Values {
  return Object.fromEntries(fields.map((f) => [f.name, defaultFormValue(f)]));
}

// The arguments to send: the filled fields, leaving out each one that holds
// the schema's default (the engine applies it), plus the run when one is
// chosen.
function argsOf(fields: FieldModel[], values: Values, run: string): { args: Record<string, unknown>; errors: Record<string, string> } {
  const built = argsOmittingDefaults(fields, values);
  if (run !== "") built.args["name"] = run;
  return built;
}

function useAnalysisForm(command: string, names: readonly string[]) {
  const fields = useFields(command, names);
  const [values, setValues] = useState<Values>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const defaults = useMemo(() => defaultsOf(fields), [fields]);
  const value = (n: string): FormValue => (n in values ? (values[n] as FormValue) : (defaults[n] ?? ""));
  const set = (n: string, v: FormValue) => setValues((old) => ({ ...old, [n]: v }));
  const merged = { ...defaults, ...values };
  return { fields, values: merged, value, set, setValues, errors, setErrors };
}

// One labeled row of a section's form: the label, the control and the
// engine's help on hover and focus.
function Row({ id, f, help, children }: { id: string; f: FieldModel; help: string | null; children: ReactNode }) {
  return (
    <div className="analysis-row">
      <label htmlFor={id} className="analysis-label">
        <ArgLabel f={f} />
      </label>
      <div className="analysis-control">{children}</div>
      <HelpTip label={labelText(f)} text={help} cost={null} />
    </div>
  );
}

function FieldRow({
  f,
  value,
  onChange,
  sources,
  problem,
  error,
  base,
}: {
  f: FieldModel;
  value: FormValue;
  onChange: (v: FormValue) => void;
  sources: ChoiceSources | null;
  problem: string | null;
  error: string | undefined;
  base: string;
}) {
  const id = `${base}-${f.name}`;
  // The selector shows the engine's short form; the full meaning is the
  // control's tooltip (and in the "?" with the rest of the help).
  const meaning = emptyMeaningOf(f);
  const full = fullEmptyMeaningOf(f);
  return (
    <Row id={id} f={f} help={f.help}>
      <FieldControl
        f={f}
        id={id}
        value={value}
        onChange={onChange}
        choice={choiceState(f, sources, problem)}
        mode="form"
        invalid={error !== undefined}
        empty={meaning !== null ? `default: ${meaning}` : undefined}
        emptyTitle={full !== null && full !== meaning ? `default: ${full}` : undefined}
      />
      {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
      {error !== undefined && (
        <span role="alert" className="field-error small">
          {error}
        </span>
      )}
    </Row>
  );
}

// An analysis's arguments with the plot-colors palette's scheme (its data
// colors are the engine's, in that scheme); unchanged for a command that
// takes no scheme. A palette change re-requests the drawn result (store).
function useWithScheme(command: string): (args: Record<string, unknown>) => Record<string, unknown> {
  const info = useApp((s) => s.command(command));
  const scheme = useApp((s) => paletteOf(s.prefs.palette).scheme);
  return (args) => withScheme(info, args, scheme);
}

function missing(command: string) {
  return <p className="problem">{command} is not in the engine's command registry.</p>;
}

// Where Plot and Impact's species names are set (board R10_Ion_labels,
// question 2): the preference, named in the engine's words, with a link
// that opens Preferences there.
function SpeciesNamedBy() {
  const { mode, arg, names } = useLabelMode();
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  if (arg === undefined) return null;
  const noun = mode === null ? null : (names[mode] ?? mode);
  return (
    <p className="pref-note" data-species-named-by={mode ?? ""}>
      Species are named by {noun ?? <code className="arg-name">label_mode</code>}:{" "}
      <button type="button" className="link-btn" onClick={() => openPrefsAt("ion-labels")}>
        Preferences › Numbers
      </button>
    </p>
  );
}

// The stored run every analysis reads, under the section list.
export function AnalysisRunPicker() {
  const runs = useApp((s) => s.state?.runs ?? []);
  const active = useApp((s) => s.state?.active ?? null);
  const run = useApp((s) => s.analysisRun);
  const setRun = useApp((s) => s.setAnalysisRun);
  const id = useId();
  return (
    <div className="nav-extra">
      <label htmlFor={id} className="nav-extra-label">
        Run
      </label>
      {runs.length === 0 ? (
        <span className="muted small">No stored run. Fly the ions first.</span>
      ) : (
        <select id={id} value={run} onChange={(e) => setRun(e.target.value)}>
          <option value="">the active run{active !== null ? ` (${active})` : ""}</option>
          {runs.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
          {run !== "" && !runs.includes(run) && <option value={run}>{run} (no longer stored)</option>}
        </select>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ Plot

const PLOT_MAIN = ["x", "y", "mode", "group"] as const;
// label_mode is the "Name species by" preference, sent with every request
// (useWithLabels), not a row here (board R10_Ion_labels).
const PLOT_MORE = ["line_mode", "bins", "alpha"] as const;
const PLOT_FIELDS = [...PLOT_MAIN, ...PLOT_MORE, "masses", "scheme"] as const;

// The resolved x, y and group of a plot result, as form values.
function resolvedOf(fields: FieldModel[], result: unknown): Values {
  const r = (result ?? {}) as Record<string, unknown>;
  const out: Values = {};
  for (const n of ["x", "y", "group"]) {
    const f = fields.find((x) => x.name === n);
    if (f !== undefined && typeof r[n] === "string") out[n] = formValueOf(f, r[n]);
  }
  return out;
}

export function PlotBuilder() {
  const run = useApp((s) => s.run);
  const analysisRun = useApp((s) => s.analysisRun);
  const scheme = useApp((s) => paletteOf(s.prefs.palette).scheme);
  const colored = useWithScheme("analysis.plot");
  const labeled = useWithLabels("analysis.plot");
  const { mode } = useLabelMode();
  const plotResult = useApp((s) => s.results.plot);
  const { sources, problem } = useChoices();
  const form = useAnalysisForm("analysis.plot", PLOT_FIELDS);
  const base = useId();
  const { fields, setValues } = form;

  // A new plot result shows the x, y and group the engine resolved.
  const resolved = plotResult?.result;
  useEffect(() => {
    if (resolved !== undefined) setValues((old) => ({ ...old, ...resolvedOf(fields, resolved) }));
  }, [resolved, fields, setValues]);

  if (fields.length === 0) return missing("analysis.plot");
  const byName = (n: string) => fields.find((f) => f.name === n);
  const masses = massesOf(sources?.["masses"], mode);
  const chosen = Array.isArray(form.value("masses")) ? (form.value("masses") as string[]) : [];
  const defaults = ((resolved ?? {}) as { defaults?: Record<string, string> }).defaults ?? {};
  const plot = () => {
    const built = argsOf(
      fields.filter((f) => f.name !== "scheme"),
      form.values,
      analysisRun,
    );
    form.setErrors(built.errors);
    if (Object.keys(built.errors).length === 0) void run("analysis.plot", colored(labeled(built.args)));
  };
  const row = (n: string) => {
    const f = byName(n);
    return f === undefined ? null : (
      <FieldRow
        key={n}
        f={f}
        value={form.value(n)}
        onChange={(v) => form.set(n, v)}
        sources={sources}
        problem={problem}
        error={form.errors[n]}
        base={base}
      />
    );
  };
  return (
    <section className="panel-section analysis-form" aria-label="Plot builder">
      {PLOT_MAIN.map(row)}
      <div className="analysis-row">
        <span className="analysis-label">{byName("masses") !== undefined ? <ArgLabel f={byName("masses") as FieldModel} /> : <code className="arg-name">masses</code>}</span>
        <div className="analysis-control">
          <TagSelector
            label={byName("masses") !== undefined ? labelText(byName("masses") as FieldModel) : "masses"}
            options={masses.map((m) => ({ value: m.key, label: shownMass(m), detail: m.count === null ? undefined : `${m.count} ions` }))}
            value={chosen}
            onChange={(next) => form.set("masses", next)}
            emptyText={`All masses (${masses.length})`}
            disabledWhy={problem !== null ? `the masses could not be listed: ${problem}` : masses.length === 0 ? (sources?.["masses"]?.why ?? "listing the run's masses") : null}
          />
        </div>
        <HelpTip label={byName("masses") !== undefined ? labelText(byName("masses") as FieldModel) : "masses"} text={byName("masses")?.help ?? null} cost={null} />
      </div>
      <details className="analysis-more">
        <summary>More plot settings</summary>
        {PLOT_MORE.map(row)}
        <SpeciesNamedBy />
      </details>
      {Object.keys(defaults).length > 0 && (
        <p className="pref-note analysis-defaults" data-defaults={Object.keys(defaults).join(" ")}>
          Chosen by the engine for the last plot:{" "}
          {Object.entries(defaults)
            .map(([k, why]) => `${byName(k) !== undefined ? labelText(byName(k) as FieldModel) : k}, ${why}`)
            .join("; ")}
          .
        </p>
      )}
      <div className="form-actions">
        <CmdButton command="analysis.plot" label="Plot" className="btn-primary" onClick={plot}>
          Plot
        </CmdButton>
        <span className="muted small">Data colors: the {scheme} scheme of the palette.</span>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ Stats

const STATS_FIELDS = ["transmitted_fate"] as const;

export function StatsSection() {
  const run = useApp((s) => s.run);
  const { sources, problem } = useChoices();
  const form = useAnalysisForm("analysis.stats", STATS_FIELDS);
  const labeled = useWithLabels("analysis.stats");
  const base = useId();
  const compute = () => {
    const built = argsOf(form.fields, form.values, "");
    form.setErrors(built.errors);
    if (Object.keys(built.errors).length === 0) void run("analysis.stats", labeled(built.args));
  };
  return (
    <section className="panel-section analysis-form" aria-label="Statistics">
      <p className="pref-note">The statistics fill in after every flight. Change what counts as transmitted and compute them again.</p>
      {form.fields.map((f) => (
        <FieldRow
          key={f.name}
          f={f}
          value={form.value(f.name)}
          onChange={(v) => form.set(f.name, v)}
          sources={sources}
          problem={problem}
          error={form.errors[f.name]}
          base={base}
        />
      ))}
      <div className="form-actions">
        <CmdButton command="analysis.stats" label="Compute statistics" className="btn-primary" onClick={compute}>
          Compute statistics
        </CmdButton>
      </div>
    </section>
  );
}

// --------------------------------------------------------- Thermal, Hotspots

function useMassChoice(): { value: string; set: (v: string) => void } {
  const [value, set] = useState("");
  return { value, set };
}

// The mass field shows what an empty value means in the engine's short form
// (x-empty), with the full meaning as its tooltip.
function MassRow({ base, f, mass }: { base: string; f: FieldModel; mass: ReturnType<typeof useMassChoice> }) {
  const { sources, problem } = useChoices();
  const id = `${base}-mass`;
  const meaning = emptyMeaningOf(f);
  const full = fullEmptyMeaningOf(f);
  return (
    <Row id={id} f={f} help={f.help}>
      <MassPicker
        id={id}
        source={sources?.["masses"]}
        problem={problem}
        value={mass.value}
        onChange={mass.set}
        emptyLabel={meaning ?? ""}
        emptyTitle={full !== null && full !== meaning ? full : undefined}
      />
    </Row>
  );
}

// The masses argument of a one-mass choice: the typed or picked key, or
// nothing (the engine's choice).
function massArgs(value: string): Record<string, unknown> {
  return value.trim() === "" ? {} : { masses: [value.trim()] };
}

const MASSES_FIELD = ["masses"] as const;
const THERMAL_FIELDS = ["tail_pctl", "bins"] as const;

export function ThermalSection() {
  const run = useApp((s) => s.run);
  const analysisRun = useApp((s) => s.analysisRun);
  const last = useApp((s) => s.results.thermal?.result) as Record<string, unknown> | undefined;
  const { sources, problem } = useChoices();
  const form = useAnalysisForm("analysis.thermal", THERMAL_FIELDS);
  const massesField = useFields("analysis.thermal", MASSES_FIELD)[0];
  const colored = useWithScheme("analysis.thermal");
  const labeled = useWithLabels("analysis.thermal");
  const mass = useMassChoice();
  const base = useId();
  if (form.fields.length === 0) return missing("analysis.thermal");
  const bad = massProblem(mass.value, sources?.["masses"]);
  const assess = () => {
    const built = argsOf(form.fields, form.values, analysisRun);
    form.setErrors(built.errors);
    if (Object.keys(built.errors).length === 0 && bad === null) void run("analysis.thermal", colored(labeled({ ...massArgs(mass.value), ...built.args })));
  };
  return (
    <section className="panel-section analysis-form" aria-label="Thermal assessment">
      {massesField !== undefined && <MassRow base={base} f={massesField} mass={mass} />}
      {form.fields.map((f) => (
        <FieldRow
          key={f.name}
          f={f}
          value={form.value(f.name)}
          onChange={(v) => form.set(f.name, v)}
          sources={sources}
          problem={problem}
          error={form.errors[f.name]}
          base={base}
        />
      ))}
      {last !== undefined && typeof last["mass_label"] === "string" && (
        <p className="pref-note" data-mass-choice={String(last["mass_choice"] ?? "")}>
          Last assessed: {last["mass_label"]}
          {typeof last["mass_choice"] === "string" ? ` (${last["mass_choice"]})` : ""}.
        </p>
      )}
      <div className="form-actions">
        <CmdButton
          command="analysis.thermal"
          label="Assess temperature"
          className="btn-primary"
          disabledReason={bad !== null ? `the mass: ${bad}` : null}
          onClick={assess}
        >
          Assess temperature
        </CmdButton>
      </div>
    </section>
  );
}

// The plane is the engine's choice of the deck's 2-D views, named as the
// viewport names them; empty: the deck's first view.
const HOTSPOT_FIELDS = ["plane", "threshold_ev", "cell_mm", "n_ions"] as const;

export function HotspotsSection() {
  const run = useApp((s) => s.run);
  const analysisRun = useApp((s) => s.analysisRun);
  const { sources, problem } = useChoices();
  const form = useAnalysisForm("analysis.hotspots", HOTSPOT_FIELDS);
  const massesField = useFields("analysis.hotspots", MASSES_FIELD)[0];
  const labeled = useWithLabels("analysis.hotspots");
  const info = useApp((s) => s.command("analysis.hotspots"));
  // on an r-z deck the records lie as the views beside the form draw the
  // paths (their Radial choice)
  const radial = useApp((s) => s.radialArgs()["radial"] as string | undefined);
  const mass = useMassChoice();
  const base = useId();
  if (form.fields.length === 0) return missing("analysis.hotspots");
  const bad = massProblem(mass.value, sources?.["masses"]);
  const map = () => {
    const built = argsOf(form.fields, form.values, analysisRun);
    form.setErrors(built.errors);
    if (Object.keys(built.errors).length === 0 && bad === null) void run("analysis.hotspots", withRadial(info, labeled({ ...massArgs(mass.value), ...built.args }), radial));
  };
  return (
    <section className="panel-section analysis-form" aria-label="Hot spots">
      {massesField !== undefined && <MassRow base={base} f={massesField} mass={mass} />}
      {form.fields.map((f) => (
        <FieldRow
          key={f.name}
          f={f}
          value={form.value(f.name)}
          onChange={(v) => form.set(f.name, v)}
          sources={sources}
          problem={problem}
          error={form.errors[f.name]}
          base={base}
        />
      ))}
      <div className="form-actions">
        <CmdButton command="analysis.hotspots" label="Map hot spots" className="btn-primary" disabledReason={bad !== null ? `the mass: ${bad}` : null} onClick={map}>
          Map hot spots
        </CmdButton>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ Impact

// label_mode is the "Name species by" preference (as in Plot).
const IMPACT_FIELDS = ["station", "plane", "hist_axis"] as const;

export function ImpactSection() {
  const run = useApp((s) => s.run);
  const analysisRun = useApp((s) => s.analysisRun);
  const { sources, problem } = useChoices();
  const form = useAnalysisForm("analysis.impact", IMPACT_FIELDS);
  const colored = useWithScheme("analysis.impact");
  const labeled = useWithLabels("analysis.impact");
  const base = useId();
  if (form.fields.length === 0) return missing("analysis.impact");
  const show = () => {
    const built = argsOf(form.fields, form.values, analysisRun);
    form.setErrors(built.errors);
    if (Object.keys(built.errors).length === 0) void run("analysis.impact", colored(labeled(built.args)));
  };
  return (
    <section className="panel-section analysis-form" aria-label="Impact">
      {form.fields.map((f) => (
        <FieldRow
          key={f.name}
          f={f}
          value={form.value(f.name)}
          onChange={(v) => form.set(f.name, v)}
          sources={sources}
          problem={problem}
          error={form.errors[f.name]}
          base={base}
        />
      ))}
      <SpeciesNamedBy />
      <div className="form-actions">
        <CmdButton command="analysis.impact" label="Show impacts" className="btn-primary" onClick={show}>
          Show impacts
        </CmdButton>
      </div>
    </section>
  );
}
