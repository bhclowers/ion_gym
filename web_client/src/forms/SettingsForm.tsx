// A setter's settings, filled with the deck's current values (deck.values):
// each argument with its control, unit, "?" help (the engine's text and what
// changing it costs) and a changed marker. Apply sends only the changed
// fields, as one command; Revert restores the deck's values. The form starts
// afresh whenever the deck's values change (after any deck edit or undo).

import { ArgLabel } from "./ArgLabel";
import { useId, useMemo, useState, type ReactNode } from "react";
import type { CommandInfo } from "../protocol/types";
import { costLineOf, identityArg } from "../state/commands";
import { useApp } from "../state/context";
import type { Raw } from "../state/deck";
import { useChoices, useDeckValues } from "../state/queries";
import { formatNumber, fromDisplay, inputNumber, toDisplay, type InputRounding } from "../format";
import { inputRoundingOf } from "../state/prefs";
import { HelpTip } from "../shell/HelpTip";
import { FieldControl } from "./FieldControl";
import { RefusalFoot } from "./RefusalFoot";
import {
  NO_REFUSAL,
  editedRefusal,
  labelText,
  fixedUnitOf,
  choiceState,
  fieldStep,
  fieldsOf,
  fixLine,
  formValueOf,
  listProblems,
  notApplying,
  parseText,
  placeRefusal,
  type FieldModel,
  type FormValue,
  type PlacedRefusal,
} from "./schema";

export interface SettingsRow {
  label: string;
  fields: string[];
}

export interface SettingsFormProps {
  command: string;
  // The deck item a named setter acts on (a group, an electrode, a prefix).
  name?: string | null;
  title?: string;
  // Fields grouped into labeled rows (e.g. one bounding axis per row).
  rows?: SettingsRow[];
  // A note per field (e.g. why the deck cannot recover a value).
  notes?: Record<string, string>;
  // Rendered after the Apply row (e.g. a Remove button).
  extra?: ReactNode;
  // Rendered under the form, handed its edit state (R10_Physics_readouts:
  // the Δt guidance, whose Use puts a value in a field as a typed change).
  below?: (edit: SettingsEdit) => ReactNode;
  // When the engine says Apply with nothing changed does something (its
  // words, e.g. capabilities source_apply: it sets the source as shown),
  // Apply stays on with no change, carries these words as its title and
  // sends every value shown (asShownArgs).
  applyAsShown?: string | null;
}

// The arguments that set every value a setter's form shows, as the deck
// holds them (deck.values; a value the deck leaves empty is not sent).
export function asShownArgs(fields: FieldModel[], values: Raw): Raw {
  const out: Raw = {};
  for (const f of fields) {
    const v = values[f.name];
    if (v !== null && v !== undefined) out[f.name] = v;
  }
  return out;
}

// A value the engine derives beside a setter's values that is shown after
// one of its fields (deck.values derived, e.g. source.set's total_ions): its
// label, value and text, the field it follows, and the fields it is derived
// from. While one of those is changed and not applied it is not shown.
export interface DerivedScalar {
  key: string;
  label: string;
  value: number;
  text: string;
  after: string;
  from: string[];
}

export function derivedScalars(derived: Raw | null | undefined): DerivedScalar[] {
  const out: DerivedScalar[] = [];
  for (const [key, d] of Object.entries(derived ?? {})) {
    if (typeof d !== "object" || d === null || Array.isArray(d)) continue;
    const o = d as Record<string, unknown>;
    const { label, value, text, after, from } = o;
    if (typeof label !== "string" || typeof value !== "number" || typeof text !== "string" || typeof after !== "string") continue;
    out.push({ key, label, value, text, after, from: Array.isArray(from) ? from.filter((x): x is string => typeof x === "string") : [after] });
  }
  return out;
}

// The words a derived value is shown in: as a field's hint, or "shown after
// Apply" while a field it is derived from is changed.
export function derivedHint(d: DerivedScalar, pending: boolean, precision: number): string {
  return pending ? `${d.label} shown after Apply` : `${d.label} ${formatNumber(d.value, precision)} (${d.text})`;
}

// The viewer's input rounding (Preferences › Numbers), and the key a
// settings form's body takes from it, so the form starts afresh when the
// rounding changes, as it does after a deck edit (never a field marked
// changed that nobody edited).
export function useInputRounding(): InputRounding {
  const decimals = useApp((s) => inputRoundingOf(s.prefs).decimals);
  const precision = useApp((s) => s.prefs.precision);
  return useMemo(() => ({ decimals, precision }), [decimals, precision]);
}

export const roundingKey = (r: InputRounding): string => `${r.decimals}/${r.precision}`;

// A deck value as a settings field shows it. With `round` (the viewer's
// decimal places), a number shows rounded; a field with a display form is
// rounded in the unit it shows (2.4567891 MHz, not its Hz). The field is
// sent only when edited, and a list's entries the person did not edit go
// back as the deck holds them (parseSetting), so the rounding never reaches
// the deck.
export function settingValueOf(f: FieldModel, v: unknown, round?: InputRounding): FormValue {
  if (f.kind === "boolean") return v === true;
  if (round !== undefined && f.display !== null && typeof v === "number" && Number.isFinite(v)) {
    const step = fieldStep(f, v);
    if (step !== null) return String(fromDisplay(inputNumber(toDisplay(v, step), round), step));
  }
  return formValueOf(f, v, round);
}

export function sameForm(a: FormValue | undefined, b: FormValue | undefined): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

type Parsed = { value: unknown } | { error: string };

// The entries of a comma list as typed and as shown, split as parseCommaList
// splits them.
const entriesOf = (text: string): string[] => (text.trim() === "" ? [] : text.split(",").map((s) => s.trim()));

// A number list as sent: the person's list, with each entry they did not
// edit put back as the deck holds it. The shown text rounds each number
// (Preferences › Numbers); an entry whose shown text is still there, in
// order (the longest common run of the shown and typed entries, so adding
// or removing an entry keeps the others), goes back at every digit the deck
// holds, and an entry typed goes back as typed.
export function withUntouchedEntries(typed: string, parsed: unknown[], shown: FormValue | undefined, deckValue: unknown): unknown[] {
  if (typeof shown !== "string" || !Array.isArray(deckValue)) return parsed;
  const was = entriesOf(shown);
  const now = entriesOf(typed);
  // The shown text is the deck's list entry by entry, and the parsed list
  // the typed one; when either count differs the entries cannot be paired,
  // and the list goes as typed (every entry then reads as edited).
  if (was.length !== deckValue.length || now.length !== parsed.length) return parsed;
  // longest common subsequence of the entries' texts
  const n = now.length;
  const m = was.length;
  const run = new Int32Array((n + 1) * (m + 1));
  const at = (i: number, j: number): number => run[i * (m + 1) + j] ?? 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      run[i * (m + 1) + j] = now[i] === was[j] ? 1 + at(i + 1, j + 1) : Math.max(at(i + 1, j), at(i, j + 1));
    }
  }
  const out = [...parsed];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (now[i] === was[j]) {
      const kept = deckValue[j];
      // an entry the deck holds as a number goes back as the deck holds it;
      // any other entry was shown as it is, so the typed one is the deck's
      if (typeof kept === "number") out[i] = kept;
      i += 1;
      j += 1;
    } else if (at(i + 1, j) >= at(i, j + 1)) i += 1;
    else j += 1;
  }
  return out;
}

// What a settings field sends: its typed value, or a refusal. `shown` is the
// text the field started from (settingValueOf), against which a number
// list's untouched entries are found.
export function parseSetting(f: FieldModel, v: FormValue, deckValue: unknown, shown: FormValue | undefined): Parsed {
  if (f.kind === "boolean") return { value: v === true };
  if (f.kind === "checklist") return { value: Array.isArray(v) ? v : [] };
  const text = typeof v === "string" ? (f.kind === "string" ? v : v.trim()) : "";
  if (text === "") {
    // An empty setter argument means "unchanged"; clearing a set value
    // cannot be sent as a change.
    return deckValue === null || deckValue === undefined ? { error: "no value entered" } : { error: "enter a value, or Revert" };
  }
  const p = parseText(f, text);
  if ("omit" in p) return { error: "no value entered" };
  if ("value" in p && f.list !== null && !f.list.ranges && f.list.item !== "string" && Array.isArray(p.value)) {
    return { value: withUntouchedEntries(text, p.value, shown, deckValue) };
  }
  return p;
}

// The edit state of one setter's settings: the fields (without the one
// that names the deck item), the deck's values as form values, the form,
// which fields changed, and Apply, which sends the changed fields as one
// command. A form that starts afresh when the deck's values change is the
// caller's (key it on the values).
export function useSettingsEdit(info: CommandInfo, name: string | null, values: Raw, asShown: string | null = null) {
  const run = useApp((s) => s.run);
  const identity = identityArg(info);
  const round = useInputRounding();
  const fields = useMemo(() => fieldsOf(info.schema).filter((f) => f.name !== identity), [info, identity]);
  const initial = useMemo(() => Object.fromEntries(fields.map((f) => [f.name, settingValueOf(f, values[f.name], round)])), [fields, values, round]);
  const [form, setForm] = useState<Record<string, FormValue>>(initial);
  const [errors, setErrors] = useState<Record<string, string>>({});
  // The engine's refusal of the last Apply, under the field it names or at
  // the form's foot; the values stay as typed.
  const [refused, setRefused] = useState<PlacedRefusal>(NO_REFUSAL);
  const cost = costLineOf(info);
  const changed = fields.filter((f) => !sameForm(form[f.name], initial[f.name]));
  // A comma list that does not parse is refused in its field as it is
  // typed, and Apply waits for it.
  const live = listProblems(changed, form);
  const toFix = fixLine(live);

  const send = (args: Raw) => {
    if (identity !== null && name !== null) args[identity] = name;
    setRefused(NO_REFUSAL);
    const names = fields.map((f) => f.name);
    void run(info.name, args, { refusalToForm: true }).then((r) => setRefused(placeRefusal(r, names)));
  };
  const apply = () => {
    if (toFix !== null) return;
    if (changed.length === 0) {
      if (asShown === null) return;
      send(asShownArgs(fields, values));
      return;
    }
    const args: Raw = {};
    const errs: Record<string, string> = {};
    for (const f of changed) {
      const p = parseSetting(f, form[f.name] ?? "", values[f.name], initial[f.name]);
      if ("error" in p) errs[f.name] = p.error;
      else args[f.name] = p.value;
    }
    setErrors(errs);
    if (Object.keys(errs).length > 0) return;
    send(args);
  };
  const revert = () => {
    setForm(initial);
    setErrors({});
    setRefused(NO_REFUSAL);
  };
  // An edit of a field takes the engine's refusal of it away.
  const setField = (n: string, v: FormValue) => {
    setForm((old) => ({ ...old, [n]: v }));
    setRefused((old) => editedRefusal(old, n));
  };
  return { fields, form, setForm, setField, initial, errors, setErrors, refused, cost, changed, live, toFix, apply, revert };
}

export type SettingsEdit = ReturnType<typeof useSettingsEdit>;

function SettingsBody({
  info,
  name,
  values,
  derived,
  rows,
  notes,
  extra,
  below,
  applyAsShown,
}: {
  info: CommandInfo;
  name: string | null;
  values: Raw;
  derived: Raw | null;
  rows?: SettingsRow[];
  notes?: Record<string, string>;
  extra?: ReactNode;
  below?: (edit: SettingsEdit) => ReactNode;
  applyAsShown: string | null;
}) {
  const { sources, problem } = useChoices();
  const capabilities = useApp((s) => s.state?.capabilities ?? null);
  const precision = useApp((s) => s.prefs.precision);
  const base = useId();
  const edit = useSettingsEdit(info, name, values, applyAsShown);
  const { fields, form, setField, errors, refused, cost, changed, live, toFix, apply, revert } = edit;
  // A derived value is its field's hint, after Apply only.
  const hints: Record<string, string> = {};
  for (const d of derivedScalars(derived)) hints[d.after] = derivedHint(d, changed.some((f) => d.from.includes(f.name)), precision);

  const fieldView = (f: FieldModel) => {
    const id = `${base}-${f.name}`;
    const isChanged = changed.includes(f);
    const err = live[f.name] ?? errors[f.name] ?? refused.fields[f.name];
    const errId = `${id}-error`;
    const note = notes?.[f.name] ?? hints[f.name];
    // A field the engine reads only under a condition is dimmed, with the
    // engine's reason, while the condition does not hold; never hidden.
    const dim = notApplying(f, fields, form, capabilities);
    const unit = fixedUnitOf(f);
    return (
      <div
        key={f.name}
        className={`setting${isChanged ? " changed" : ""}${dim !== null ? " dimmed" : ""}`}
        data-field={f.name}
        data-changed={isChanged || undefined}
        data-dimmed={dim ?? undefined}
      >
        <label htmlFor={id} className="setting-label">
          <ArgLabel f={f} />
          {(unit !== null || dim !== null) && <span className="unit">{[unit, dim].filter((x) => x !== null).join(", ")}</span>}
          {isChanged && (
            <span className="changed-mark" aria-label="changed" title="changed">
              {" "}
              •
            </span>
          )}
        </label>
        <div className="setting-control">
          <FieldControl
            f={f}
            id={id}
            value={form[f.name] ?? ""}
            onChange={(v) => setField(f.name, v)}
            choice={choiceState(f, sources, problem)}
            mode="settings"
            describedBy={err !== undefined ? errId : undefined}
            invalid={err !== undefined}
            disabled={dim !== null && !isChanged}
          />
          <HelpTip label={labelText(f)} text={f.help} cost={cost} />
        </div>
        {note !== undefined && <div className="field-hint">{note}</div>}
        {err !== undefined && (
          <div role="alert" id={errId} className="field-error">
            {err}
          </div>
        )}
      </div>
    );
  };

  const byName = (n: string) => fields.find((f) => f.name === n);
  const placed = new Set(rows?.flatMap((r) => r.fields) ?? []);
  const formView = (
    <form
      className="settings-form"
      aria-label={`${info.name}${name !== null ? ` ${name}` : ""} settings`}
      data-command={info.name}
      onSubmit={(e) => {
        e.preventDefault();
        apply();
      }}
      noValidate
    >
      {rows?.map((r) => (
        <div key={r.label} className="settings-row" role="group" aria-label={r.label}>
          <span className="settings-row-label">{r.label}</span>
          {r.fields.map((n) => {
            const f = byName(n);
            return f === undefined ? null : fieldView(f);
          })}
        </div>
      ))}
      {fields.filter((f) => !placed.has(f.name)).map(fieldView)}
      <div className="form-actions">
        <button
          type="submit"
          className="btn btn-primary"
          aria-label={`Apply ${info.name}${name !== null ? ` ${name}` : ""}`}
          data-command={info.name}
          aria-disabled={(changed.length === 0 && applyAsShown === null) || toFix !== null || undefined}
          title={changed.length === 0 ? (applyAsShown ?? "nothing changed") : (toFix ?? `sends ${changed.map((f) => f.name).join(", ")}`)}
        >
          Apply
        </button>
        <button type="button" className="btn" aria-disabled={changed.length === 0 || undefined} onClick={revert}>
          Revert
        </button>
        {toFix !== null ? <span className="field-error small">{toFix}</span> : changed.length > 0 && <span className="muted small">{changed.length} changed</span>}
        {extra}
      </div>
      <RefusalFoot text={refused.foot} />
    </form>
  );
  if (below === undefined) return formView;
  return (
    <>
      {formView}
      {below(edit)}
    </>
  );
}

export function SettingsForm({ command, name = null, title, rows, notes, extra, below, applyAsShown = null }: SettingsFormProps) {
  const info = useApp((s) => s.command(command));
  const current = useDeckValues(command, name);
  // the form starts afresh when its shown values change: a deck edit, or a
  // change of the decimal places or digits it rounds them to
  const rounding = roundingKey(useInputRounding());
  const heading = title ?? command;
  return (
    <section className="settings" aria-label={`${heading} (${command})`} data-settings={command}>
      <h3 className="section-title">
        {heading} {title !== undefined && <code className="small muted">{command}</code>}
      </h3>
      {info === undefined ? (
        <p className="problem">{command} is not in the engine's command registry.</p>
      ) : current.problem !== null ? (
        <p className="problem">The current values could not be read: {current.problem}</p>
      ) : current.values === null ? (
        <p className="muted">Reading the current values.</p>
      ) : (
        <SettingsBody
          key={`${rounding}/${JSON.stringify(current.values)}`}
          info={info}
          name={name}
          values={current.values}
          derived={current.derived ?? null}
          rows={rows}
          notes={notes}
          extra={extra}
          below={below}
          applyAsShown={applyAsShown}
        />
      )}
    </section>
  );
}
