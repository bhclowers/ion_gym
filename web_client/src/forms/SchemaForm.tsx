// A command form generated from the command's JSON schema: a number with the
// unit the schema declares (x-unit), a fixed set or a deck-chosen value as a
// select, a deck-chosen list as tags, a boolean as a checkbox (or a
// three-way select when it may be null), a list of numbers or text as
// comma-separated values (checked in the field as it is typed), an untyped
// structure as JSON. Optional fields left empty are not sent; the
// placeholder shows the schema's default.

import { ArgLabel } from "./ArgLabel";
import { useId, useMemo, useState, type FormEvent, type ReactNode } from "react";
import type { ChoiceSources, CommandInfo } from "../protocol/types";
import { firstLine } from "../state/commands";
import { KindBadges } from "../shell/ui";
import { FieldControl, kindNote } from "./FieldControl";
import { RefusalFoot } from "./RefusalFoot";
import {
  NO_REFUSAL,
  editedRefusal,
  fixedUnitOf,
  buildArgs,
  choiceState,
  fieldsOf,
  fixLine,
  initialValue,
  isCheckbox,
  listProblems,
  placeRefusal,
  type FieldModel,
  type FormRefusal,
  type FormValue,
  type PlacedRefusal,
} from "./schema";

export interface SchemaFormProps {
  info: CommandInfo;
  prefill?: Record<string, unknown>;
  // Sends the arguments; when it answers with the engine's refusal (the
  // store's run with refusalToForm), the form shows it under the field it
  // names, or at its foot, and keeps the values as typed.
  onSubmit: (args: Record<string, unknown>) => void | Promise<FormRefusal | null>;
  disabledReason?: string | null;
  // deck.choices, for the deck-chosen fields; null while not loaded.
  choices?: ChoiceSources | null;
  choicesProblem?: string | null;
  // A note about the loaded deck shown under a field that names one
  // (x-note-from), drawn by the caller, which reads the deck; null for none.
  noteOf?: (f: FieldModel) => ReactNode;
}

function submitLabel(info: CommandInfo): string {
  if (info.job) return "Start job";
  if (info.query) return "Run query";
  if (info.destructive) return "Run (asks first)";
  return "Apply";
}

function Field({
  f,
  id,
  value,
  error,
  onChange,
  choices,
  choicesProblem,
  note,
}: {
  f: FieldModel;
  id: string;
  value: FormValue;
  error: string | undefined;
  onChange: (v: FormValue) => void;
  choices: ChoiceSources | null | undefined;
  choicesProblem: string | null | undefined;
  note: ReactNode;
}) {
  const hintId = `${id}-hint`;
  const choice = choiceState(f, choices, choicesProblem);
  const notes = [f.help, kindNote(f), "why" in choice && f.source !== null ? choice.why : null].filter((x): x is string => x !== null);
  return (
    <div className={`field${isCheckbox(f) ? " field-check" : ""}`}>
      <label htmlFor={id}>
        <ArgLabel f={f} />
        {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
        {f.required && (
          <span className="req" aria-label="required">
            *
          </span>
        )}
      </label>
      <div className="field-control">
        <FieldControl f={f} id={id} value={value} onChange={onChange} choice={choice} mode="form" describedBy={hintId} invalid={error !== undefined} />
      </div>
      <div id={hintId} className="field-hint">
        {notes.join("; ")}
        {error !== undefined && (
          <span role="alert" className="field-error">
            {notes.length > 0 ? " " : ""}
            {error}
          </span>
        )}
      </div>
      {note}
    </div>
  );
}

export function SchemaForm({ info, prefill = {}, onSubmit, disabledReason = null, choices, choicesProblem, noteOf }: SchemaFormProps) {
  const fields = useMemo(() => fieldsOf(info.schema), [info]);
  const [values, setValues] = useState<Record<string, FormValue>>(() =>
    Object.fromEntries(fields.map((f) => [f.name, initialValue(f, prefill)])),
  );
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [refused, setRefused] = useState<PlacedRefusal>(NO_REFUSAL);
  const base = useId();
  // A comma list that does not parse is refused in its field as it is typed.
  const live = listProblems(fields, values);
  const toFix = fixLine(live);
  const blocked = disabledReason ?? toFix;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (blocked !== null) return;
    const built = buildArgs(fields, values, prefill);
    setErrors(built.errors);
    if (Object.keys(built.errors).length > 0) return;
    setRefused(NO_REFUSAL);
    const answer = onSubmit(built.args);
    if (answer instanceof Promise) {
      const names = fields.map((f) => f.name);
      void answer.then((r) => setRefused(placeRefusal(r, names)));
    }
  };

  const rest = info.doc.trim() === firstLine(info.doc) ? null : info.doc;
  return (
    <form className="schema-form" aria-label={`${info.name} form`} data-command={info.name} onSubmit={submit} noValidate>
      <div className="form-head">
        <code className="form-name">{info.name}</code>
        <KindBadges info={info} />
      </div>
      <p className="form-summary">{firstLine(info.doc)}</p>
      {rest !== null && (
        <details className="form-help">
          <summary>Help</summary>
          <p className="doc">{rest}</p>
        </details>
      )}
      {fields.length === 0 && <p className="muted">This command takes no arguments.</p>}
      {fields.map((f) => (
        <Field
          key={f.name}
          f={f}
          id={`${base}-${f.name}`}
          value={values[f.name] ?? ""}
          error={live[f.name] ?? errors[f.name] ?? refused.fields[f.name]}
          onChange={(v) => {
            setValues((old) => ({ ...old, [f.name]: v }));
            // an edit of the field takes the engine's refusal of it away
            setRefused((old) => editedRefusal(old, f.name));
          }}
          choices={choices}
          choicesProblem={choicesProblem}
          note={f.noteFrom !== null ? (noteOf?.(f) ?? null) : null}
        />
      ))}
      <div className="form-actions">
        <button
          type="submit"
          className={`btn ${info.destructive ? "btn-danger" : "btn-primary"}`}
          aria-label={`Run ${info.name}`}
          data-command={info.name}
          aria-disabled={blocked !== null}
          title={blocked ?? undefined}
        >
          {submitLabel(info)}
        </button>
        {blocked !== null && <span className={toFix !== null && disabledReason === null ? "field-error" : "muted"}>{blocked}</span>}
      </div>
      <RefusalFoot text={refused.foot} />
    </form>
  );
}
