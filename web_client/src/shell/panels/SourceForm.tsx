// The Ions workspace's Source tab (R3_Source_simple, R3_Source_advanced):
// Simple or Advanced, the choice kept in this browser.
//
// Advanced is the full source.set settings form, a field the engine reads
// only under a condition dimmed with the engine's reason. Simple shows the
// fields the engine flags for it ("x-simple"), laid out as its flags say: a
// list in a group is a table of rows (the species: each mass, its m/z as
// the engine derives it, read only); a field with a note qualifies that
// table (one charge for every mass); fields that share a group sit on one
// row (the start position); a field that sets others to its value is one
// field (Energy sets the lowest and highest energy). A field that does not
// apply to the deck is left out of Simple. Every other setting in effect is
// listed in one line under the form, so Simple never hides a setting that
// changes the flight. One change bar; Apply sends one source.set. A value
// the engine derives after a field (Total ions after Num Ions,
// R10_Physics_readouts) is a read-only row under it, after Apply only.
// While the deck's source is not set, the engine's note heads the tab, and
// Apply with nothing changed sets the source as shown (both forms).

import { IconPlus, IconX } from "@tabler/icons-react";
import { useId, useMemo, useState } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { FieldControl } from "../../forms/FieldControl";
import { SettingsForm, asShownArgs, derivedScalars, roundingKey, settingValueOf, useInputRounding, withUntouchedEntries, type DerivedScalar } from "../../forms/SettingsForm";
import { choiceState, commaText, fieldsOf, fixedUnitOf, labelText, notApplying, parseText, type FieldModel, type FormValue } from "../../forms/schema";
import { formatNumber } from "../../format";
import type { CommandInfo } from "../../protocol/types";
import { costLineOf } from "../../state/commands";
import { useApp } from "../../state/context";
import type { Raw } from "../../state/deck";
import { useChoices, useDeckValues } from "../../state/queries";
import { readJson, writeJson } from "../../state/storage";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { ICON_SIZE, ICON_STROKE } from "../ui";
import { SourceStageNote } from "./AssemblyObjects";

export const SOURCE_FORM_KEY = "ion_gym.source_form";
const MODES = ["simple", "advanced"] as const;
type Mode = (typeof MODES)[number];
const MODE_LABEL: Record<Mode, string> = { simple: "Simple", advanced: "Advanced" };
const MODE_NOTE: Record<Mode, string> = { simple: "The main settings; Advanced shows every field.", advanced: "Every field of the source." };

// The remembered choice, or Simple; a storage problem is said, not hidden.
function readMode(): { mode: Mode; problem: string | null } {
  const r = readJson(SOURCE_FORM_KEY);
  if (!r.ok) return { mode: "simple", problem: r.problem };
  return { mode: r.value === "advanced" ? "advanced" : "simple", problem: null };
}

export function SourceSettings() {
  const [state, setState] = useState(readMode);
  const name = useId();
  // while the source is not set, Apply with nothing changed sets it as shown
  // (the engine's words: capabilities source_apply)
  const asShown = useApp((s) => s.state?.capabilities?.source_apply ?? null);
  const choose = (mode: Mode) => {
    const w = writeJson(SOURCE_FORM_KEY, mode);
    setState({ mode, problem: w.ok ? null : w.problem });
  };
  // The same segmented choice as Preferences' Theme.
  return (
    <div className="source-settings">
      <SourceStageNote />
      <SourceUnsetNote />
      <div className="source-mode">
        <fieldset className="pref segmented">
          <legend className="sr-only">Source form</legend>
          {MODES.map((m) => (
            <label key={m} className="radio">
              <input type="radio" name={name} value={m} checked={state.mode === m} onChange={() => choose(m)} /> {MODE_LABEL[m]}
            </label>
          ))}
        </fieldset>
        <span className="muted small">{MODE_NOTE[state.mode]}</span>
      </div>
      {state.problem !== null && <p className="muted small">The choice is not kept in this browser: {state.problem}</p>}
      {state.mode === "advanced" ? (
        <SettingsForm command="source.set" title="Ion source" applyAsShown={asShown} />
      ) : (
        <SourceSimple onAdvanced={() => choose("advanced")} asShown={asShown} />
      )}
    </div>
  );
}

// While the deck states no ion source of its own, the engine's words for
// it (capabilities source_note): a flight is refused until it is set.
function SourceUnsetNote() {
  const note = useApp((s) => s.state?.capabilities?.source_note ?? null);
  if (typeof note !== "string") return null;
  return (
    <p className="note-warn small" role="note" data-source-unset>
      {note}
    </p>
  );
}

function SourceSimple({ onAdvanced, asShown }: { onAdvanced: () => void; asShown: string | null }) {
  const info = useApp((s) => s.command("source.set"));
  const current = useDeckValues("source.set", null);
  const rounding = roundingKey(useInputRounding());
  return (
    <section className="settings" aria-label="Ion source, simple (source.set)" data-settings="source.set">
      {info === undefined ? (
        <p className="problem">source.set is not in the engine's command registry.</p>
      ) : current.problem !== null ? (
        <p className="problem">The current values could not be read: {current.problem}</p>
      ) : current.values === null ? (
        <p className="muted">Reading the current values.</p>
      ) : (
        <SimpleBody key={`${rounding}/${JSON.stringify([current.values, current.derived])}`} info={info} values={current.values} derived={current.derived ?? null} onAdvanced={onAdvanced} asShown={asShown} />
      )}
    </section>
  );
}

// A value as the form and the change bar read it: a list as comma text, a
// number at the readout precision, with the field's unit.
function shown(f: FieldModel, v: unknown, precision: number): string {
  const unit = fixedUnitOf(f);
  let text: string;
  if (v === null || v === undefined || v === "") text = "not set";
  else if (Array.isArray(v)) text = v.length === 0 ? "none" : v.map((x) => (typeof x === "number" ? formatNumber(x, precision) : String(x))).join(", ");
  else if (typeof v === "number") text = formatNumber(v, precision);
  else text = String(v);
  return unit !== null && text !== "not set" && text !== "none" ? `${text} ${unit}` : text;
}

interface DerivedColumn {
  label: string;
  values: (number | null)[];
  why: string | null;
}

// The engine's derived column for a table: the derived entry that holds one
// value per row (source.set: each mass's m/z), or null when it sends none.
function derivedColumn(derived: Raw | null, rows: number): DerivedColumn | null {
  for (const d of Object.values(derived ?? {})) {
    if (typeof d !== "object" || d === null) continue;
    const o = d as Record<string, unknown>;
    if (typeof o["label"] !== "string" || !Array.isArray(o["values"]) || o["values"].length !== rows) continue;
    return { label: o["label"], values: o["values"].map((x) => (typeof x === "number" ? x : null)), why: typeof o["why"] === "string" ? o["why"] : null };
  }
  return null;
}

function SimpleBody({ info, values, derived, onAdvanced, asShown }: { info: CommandInfo; values: Raw; derived: Raw | null; onAdvanced: () => void; asShown: string | null }) {
  const run = useApp((s) => s.run);
  const precision = useApp((s) => s.prefs.precision);
  const capabilities = useApp((s) => s.state?.capabilities ?? null);
  const { sources, problem } = useChoices();
  const base = useId();
  const cost = costLineOf(info);
  const fields = useMemo(() => fieldsOf(info.schema), [info]);
  const round = useInputRounding();
  const deckForm = useMemo(() => Object.fromEntries(fields.map((f) => [f.name, settingValueOf(f, values[f.name], round)])), [fields, values, round]);
  const applies = (f: FieldModel) => notApplying(f, fields, deckForm, capabilities as Record<string, unknown> | null) === null;
  const simple = fields.filter((f) => f.simple !== null && applies(f));
  const covered = new Set(simple.flatMap((f) => f.simple?.setsAlso ?? []));
  const byName = (n: string) => fields.find((f) => f.name === n);

  // The layout the flags give: a list in a group is a table; a field with a
  // note qualifies it; fields with no group (a fixed-count list among them,
  // one comma field: the box size), then the grouped rows.
  const tables = simple.filter((f) => f.list !== null && f.simple?.group != null);
  const qualifiers = simple.filter((f) => f.list === null && f.simple?.note != null);
  const singles = simple.filter((f) => f.simple?.group == null && f.simple?.note == null);
  const groups = [...new Set(simple.filter((f) => f.list === null && f.simple?.group != null).map((f) => f.simple?.group as string))];

  const initialRows = (f: FieldModel) => (Array.isArray(values[f.name]) ? (values[f.name] as unknown[]).map(String) : []);
  const [rows, setRows] = useState<Record<string, string[]>>(() => Object.fromEntries(tables.map((f) => [f.name, initialRows(f)])));
  const [form, setForm] = useState<Record<string, FormValue>>(deckForm);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);

  // A field that sets others to its value is one field only while the deck
  // holds one value for all of them; otherwise it shows the range, read only.
  const isRange = (f: FieldModel) => (f.simple?.setsAlso ?? []).some((n) => JSON.stringify(values[n]) !== JSON.stringify(values[f.name]));
  const rowsChanged = (f: FieldModel) => JSON.stringify(rows[f.name]?.map((r) => r.trim())) !== JSON.stringify(initialRows(f));
  const scalarChanged = (f: FieldModel) => !isRange(f) && JSON.stringify(form[f.name]) !== JSON.stringify(deckForm[f.name]);
  const scalars = [...qualifiers, ...singles, ...simple.filter((f) => f.list === null && f.simple?.group != null)];
  const changedTables = tables.filter(rowsChanged);
  const changedScalars = scalars.filter(scalarChanged);
  const changes = [
    ...changedTables.map((f) => `${labelText(f)} ${shown(f, values[f.name], precision)} → ${(rows[f.name] ?? []).map((r) => r.trim()).join(", ") || "none"}${fixedUnitOf(f) !== null ? ` ${fixedUnitOf(f)}` : ""}`),
    ...changedScalars.map((f) => {
      const now = form[f.name];
      return `${f.simple?.label ?? labelText(f)} ${shown(f, values[f.name], precision)} → ${typeof now === "string" && now.trim() !== "" ? `${now.trim()}${fixedUnitOf(f) !== null ? ` ${fixedUnitOf(f)}` : ""}` : "not set"}`;
    }),
  ];

  const revert = () => {
    setRows(Object.fromEntries(tables.map((f) => [f.name, initialRows(f)])));
    setForm(deckForm);
    setErrors({});
  };

  // One source.set with every changed field; a field that sets others sends
  // them the same value.
  const apply = async () => {
    if (changes.length === 0) {
      // nothing changed: only while the engine says Apply sets the source
      // as shown, with every value shown
      if (asShown === null) return;
      setBusy(true);
      await run(info.name, asShownArgs(fields, values));
      setBusy(false);
      return;
    }
    const errs: Record<string, string> = {};
    const args: Raw = {};
    for (const f of changedTables) {
      const list = (rows[f.name] ?? []).map((r) => r.trim());
      const p = parseText(f, list.join(", "));
      if ("error" in p) errs[f.name] = p.error;
      else if ("value" in p) args[f.name] = p.value;
    }
    for (const f of changedScalars) {
      const v = form[f.name];
      const text = typeof v === "string" ? v.trim() : "";
      if (text === "") {
        errs[f.name] = "enter a value, or Revert";
        continue;
      }
      const p = parseText(f, text);
      if ("error" in p) errs[f.name] = p.error;
      else if ("value" in p) {
        // a list goes back with each entry not edited at every digit the
        // deck holds (the shown text rounds), as the full form sends it
        const value = f.list !== null && Array.isArray(p.value) ? withUntouchedEntries(text, p.value, deckForm[f.name], values[f.name]) : p.value;
        args[f.name] = value;
        for (const other of f.simple?.setsAlso ?? []) args[other] = value;
      }
    }
    setErrors(errs);
    if (Object.keys(errs).length > 0) return;
    setBusy(true);
    await run(info.name, args);
    setBusy(false);
  };

  const help = (f: FieldModel) => <HelpTip label={labelText(f)} text={f.help} cost={cost} />;
  const err = (n: string) =>
    errors[n] !== undefined && (
      <div role="alert" className="field-error">
        {errors[n]}
      </div>
    );
  const control = (f: FieldModel, id: string) => (
    <FieldControl
      f={f}
      id={id}
      value={form[f.name] ?? ""}
      onChange={(v) => setForm((old) => ({ ...old, [f.name]: v }))}
      choice={choiceState(f, sources, problem)}
      mode="settings"
      invalid={errors[f.name] !== undefined}
    />
  );

  // A list in a group: one row per value, with the engine's derived column
  // (each mass's m/z) beside the values it was derived from.
  const table = (f: FieldModel) => {
    const list = rows[f.name] ?? [];
    const deckList = initialRows(f);
    const column = derivedColumn(derived, deckList.length);
    const qualifierChanged = qualifiers.some(scalarChanged);
    const label = f.simple?.label ?? labelText(f);
    const group = f.simple?.group ?? labelText(f);
    const unit = fixedUnitOf(f);
    const setRow = (i: number, v: string) => setRows((old) => ({ ...old, [f.name]: (old[f.name] ?? []).map((x, j) => (j === i ? v : x)) }));
    return (
      <div key={f.name} className="simple-table-wrap" data-field={f.name}>
        <h3 className="subsection-title">
          {group} {help(f)}
        </h3>
        <div role="table" aria-label={group} className="simple-table">
          <div role="row" className="simple-grid simple-head">
            <span role="columnheader">{label}</span>
            <span role="columnheader" className="num">
              {column?.label ?? ""}
            </span>
            <span />
          </div>
          {list.map((v, i) => {
            const same = deckList[i] === v.trim() && !qualifierChanged;
            const d = same ? (column?.values[i] ?? null) : null;
            return (
              <div role="row" key={i} className={`simple-grid${v.trim() !== deckList[i] ? " changed" : ""}`}>
                <label role="cell" className="el-cell">
                  <span className="sr-only">
                    {label} {i + 1}
                  </span>
                  <input type="text" inputMode="decimal" className="num" name={`${f.name}.${i}`} value={v} onChange={(e) => setRow(i, e.target.value)} />
                  {unit !== null && <span className="unit">{unit}</span>}
                </label>
                <span role="cell" className="num" title={same ? (d === null ? (column?.why ?? undefined) : undefined) : "shown after Apply"}>
                  {d !== null ? formatNumber(d, precision) : "—"}
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={`Remove ${group.toLowerCase()} ${i + 1}`}
                  onClick={() => setRows((old) => ({ ...old, [f.name]: (old[f.name] ?? []).filter((_, j) => j !== i) }))}
                >
                  <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
                </button>
              </div>
            );
          })}
        </div>
        <button type="button" className="btn btn-add" onClick={() => setRows((old) => ({ ...old, [f.name]: [...(old[f.name] ?? []), ""] }))}>
          <IconPlus size={ICON_SIZE} stroke={ICON_STROKE} /> Add a {group.toLowerCase()}
        </button>
        {err(f.name)}
      </div>
    );
  };

  // A value the engine derives after a field (Total ions after Num Ions,
  // R10_Physics_readouts): read only, and "shown after Apply" while a field
  // it is derived from is changed.
  const fieldChanged = (n: string) => {
    const f = byName(n);
    if (f === undefined) return false;
    if (tables.includes(f)) return rowsChanged(f);
    return scalars.includes(f) && scalarChanged(f);
  };
  const derivedRow = (d: DerivedScalar) => {
    const pending = d.from.some(fieldChanged);
    return (
      <div key={`derived-${d.key}`} className="setting setting-derived" data-derived={d.key}>
        <span className="setting-label">{d.label}</span>
        <div className="setting-control">
          <span role="status" aria-label={d.label} className="derived-value" title={pending ? "shown after Apply" : undefined}>
            <strong className={`num${pending ? " muted" : ""}`}>{pending ? "—" : formatNumber(d.value, precision)}</strong>
            <span className="muted small">{pending ? "shown after Apply" : d.text}</span>
          </span>
        </div>
      </div>
    );
  };
  const derivedAfter = (f: FieldModel) => derivedScalars(derived).filter((d) => d.after === f.name).map(derivedRow);

  const scalarRow = (f: FieldModel) => [scalarField(f), ...derivedAfter(f)];
  const scalarField = (f: FieldModel) => {
    const id = `${base}-${f.name}`;
    const unit = fixedUnitOf(f);
    const range = isRange(f);
    return (
      <div key={f.name} className={`setting${scalarChanged(f) ? " changed" : ""}`} data-field={f.name}>
        <label htmlFor={id} className="setting-label">
          {f.simple?.label ?? <ArgLabel f={f} />}
          {unit !== null && <span className="unit">{unit}</span>}
        </label>
        <div className="setting-control">
          {range ? (
            <span className="muted" id={id}>
              {[f.name, ...(f.simple?.setsAlso ?? [])].map((n) => shown(byName(n) ?? f, values[n], precision)).join(" to ")} · set in Advanced
            </span>
          ) : (
            control(f, id)
          )}
          {f.simple?.note != null && <span className="muted small">{f.simple.note}</span>}
          {help(f)}
        </div>
        {err(f.name)}
      </div>
    );
  };

  const groupRow = (g: string) => {
    const members = simple.filter((f) => f.list === null && f.simple?.group === g);
    const units = [...new Set(members.map(fixedUnitOf))];
    return (
      <div key={g} className="setting setting-group" role="group" aria-label={g} data-group={g}>
        <span className="setting-label">{g}</span>
        <div className="setting-control">
          {members.map((f) => (
            <label key={f.name} className={`group-part${scalarChanged(f) ? " changed" : ""}`} htmlFor={`${base}-${f.name}`}>
              <span className="muted small">{f.simple?.label ?? labelText(f)}</span>
              {control(f, `${base}-${f.name}`)}
            </label>
          ))}
          {units.length === 1 && units[0] !== null && <span className="unit">{units[0]}</span>}
          {members[0] !== undefined && help(members[0])}
        </div>
        {members.map((f) => err(f.name))}
      </div>
    );
  };

  // The settings in effect that Simple does not show: every other field the
  // deck sets and the engine reads now.
  const others = fields.filter((f) => f.simple === null && !covered.has(f.name) && applies(f) && values[f.name] !== null && values[f.name] !== undefined);
  const inEffect = others.map((f) => `${labelText(f)} ${Array.isArray(values[f.name]) ? commaText(values[f.name] as unknown[]) + (fixedUnitOf(f) !== null ? ` ${fixedUnitOf(f)}` : "") : shown(f, values[f.name], precision)}`);

  return (
    <form
      className="settings-form simple-form"
      aria-label="source.set simple settings"
      data-command={info.name}
      noValidate
      onSubmit={(e) => {
        e.preventDefault();
        if (changes.length > 0 || asShown !== null) void apply();
      }}
    >
      {tables.map(table)}
      {qualifiers.map(scalarRow)}
      {singles.map(scalarRow)}
      {groups.map(groupRow)}
      {inEffect.length > 0 && (
        <p className="in-effect" data-in-effect={others.map((f) => f.name).join(" ")}>
          Also in effect, set in Advanced: {inEffect.join("; ")}.{" "}
          <button type="button" className="link-btn" onClick={onAdvanced}>
            Open Advanced
          </button>
        </p>
      )}
      <div className="change-bar" data-changes={changes.length}>
        <span role="status" className="change-summary">
          {changes.length === 0 ? "No changes" : `${changes.length} change${changes.length === 1 ? "" : "s"}: ${changes.join("; ")}`}
        </span>
        <span className="spacer" />
        <button type="button" className="btn" aria-disabled={changes.length === 0 || undefined} onClick={() => changes.length > 0 && revert()}>
          Revert
        </button>
        <CmdButton
          command={info.name}
          label="Apply the source changes"
          className="btn-primary"
          disabledReason={busy ? "applying the changes" : changes.length === 0 && asShown === null ? "nothing changed" : null}
          title={changes.length === 0 ? (asShown ?? undefined) : undefined}
          onClick={() => void apply()}
        >
          Apply
        </CmdButton>
      </div>
      {cost !== null && <p className="pref-note">{cost}.</p>}
    </form>
  );
}
