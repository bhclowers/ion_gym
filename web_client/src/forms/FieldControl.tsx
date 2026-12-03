// The control for one argument, by its type: a select for a fixed set or a
// deck-chosen value, tags for a deck-chosen list, a checkbox (or a
// switch in the settings), a number or text input, comma-separated values
// for a list of numbers or text ("100, 200, 300"), JSON text for an untyped
// structure. A deck source with no values is a disabled control saying why.

import { useEffect, useState } from "react";
import { fromDisplay, toDisplay, type DisplayForm, type DisplayStep } from "../format";
import { labelText, choiceText, displayValue, emptyMeaningOf, fieldStep, isCheckbox, listNote, placeholderOf, type ChoiceState, type FieldModel, type FormValue } from "./schema";
import { TagSelector } from "./TagSelector";

export interface FieldControlProps {
  f: FieldModel;
  id: string;
  value: FormValue;
  onChange: (v: FormValue) => void;
  choice: ChoiceState;
  // "settings": a filled setter form (booleans are switches; an empty
  // value is one the deck does not set).
  mode: "form" | "settings";
  describedBy?: string;
  invalid?: boolean;
  // What an empty select means here, when the schema's default does not say
  // it (e.g. "the active run").
  empty?: string;
  // The full meaning of an empty value, the control's tooltip while it is
  // empty, when `empty` shows a short form of it.
  emptyTitle?: string;
  // The field is not read now (the engine's "applies"); the form shows why.
  disabled?: boolean;
}

function emptyLabel(f: FieldModel, mode: FieldControlProps["mode"], empty?: string): string {
  if (empty !== undefined) return empty;
  if (f.required) return "choose...";
  if (mode === "settings") return f.hasDefault && f.defaultValue !== null ? `default: ${displayValue(f.defaultValue)}` : "not set";
  return placeholderOf(f);
}

// A list of deck values: the chosen ones as tags, the rest in the add box.
// A chosen value the deck no longer lists stays as a tag, marked, so nothing
// is dropped unseen.
function Tags({ f, id, value, onChange, choice, mode }: FieldControlProps) {
  const chosen = Array.isArray(value) ? value : [];
  const meaning = emptyMeaningOf(f);
  const empty = mode === "settings" ? "none" : meaning !== null ? `none chosen: ${meaning}` : "none chosen";
  return (
    <TagSelector
      id={id}
      label={labelText(f)}
      options={"why" in choice ? [] : choice.values.map((v) => ({ value: v, label: v }))}
      value={chosen}
      onChange={onChange}
      emptyText={empty}
      disabledWhy={"why" in choice && chosen.length === 0 ? choice.why : null}
    />
  );
}

// A number the engine declares a display form for (a frequency in Hz shown
// in kHz or MHz). The step is chosen once, from the value the field opens
// with (or its default), so the unit does not jump while typing; the form
// keeps the value in the engine's base unit.
function DisplayNumber(props: FieldControlProps & { form: DisplayForm }) {
  const { f, id, value, onChange, describedBy, invalid, empty, mode, form, disabled } = props;
  const [step] = useState<DisplayStep | null>(() => fieldStep(f, value));
  const shownOf = (base: FormValue): string => {
    if (typeof base !== "string" || base.trim() === "" || step === null) return typeof base === "string" ? base : "";
    const n = Number(base);
    return Number.isFinite(n) ? String(toDisplay(n, step)) : base;
  };
  const [text, setText] = useState(() => shownOf(value));
  // The form's value changed from outside (Revert, a fresh read): show it.
  useEffect(() => {
    const typed = Number(text);
    const same = text.trim() === "" ? value === "" : step !== null && Number.isFinite(typed) && String(fromDisplay(typed, step)) === value;
    if (!same && value !== text) setText(shownOf(value));
    // `text` is left out: this follows the form's value, not the typing.
  }, [value]);
  if (step === null) return <span className="problem">the display form of {f.name} declares no step</span>;
  const def = typeof f.defaultValue === "number" ? `default: ${toDisplay(f.defaultValue, step)} ${step.unit}` : null;
  const placeholder = empty ?? (f.required ? "required" : mode === "settings" ? "not set" : (def ?? "optional"));
  return (
    <span className="display-number">
      <input
        id={id}
        name={f.name}
        aria-describedby={describedBy}
        aria-invalid={invalid === true}
        data-unit={step.unit}
        data-base-unit={form.base}
        disabled={disabled}
        type="text"
        inputMode="decimal"
        autoComplete="off"
        spellCheck={false}
        className="num"
        placeholder={placeholder}
        value={text}
        onChange={(e) => {
          const t = e.target.value;
          setText(t);
          const n = Number(t);
          onChange(t.trim() === "" ? "" : Number.isFinite(n) ? String(fromDisplay(n, step)) : t);
        }}
      />
      <span className="unit">{step.unit}</span>
    </span>
  );
}

export function FieldControl(props: FieldControlProps) {
  const { f, id, value, onChange, choice, mode, describedBy, invalid, empty, emptyTitle, disabled } = props;
  if (f.display !== null && (f.kind === "number" || f.kind === "integer")) return <DisplayNumber {...props} form={f.display} />;
  const common = {
    id,
    name: f.name,
    "aria-describedby": describedBy,
    "aria-invalid": invalid === true,
    "data-unit": f.unit ?? undefined,
    title: value === "" ? emptyTitle : undefined,
    disabled,
  };
  if (f.kind === "checklist") return <Tags {...props} />;
  if (f.kind === "choice") {
    if ("why" in choice) {
      return (
        <select {...common} disabled title={choice.why} data-why={choice.why}>
          <option value="">{choice.why}</option>
        </select>
      );
    }
    const text = typeof value === "string" ? value : "";
    const options = text !== "" && !choice.values.includes(text) ? [...choice.values, text] : choice.values;
    return (
      <select {...common} value={text} onChange={(e) => onChange(e.target.value)}>
        <option value="" title={emptyTitle}>
          {emptyLabel(f, mode, empty)}
        </option>
        {options.map((o) => (
          <option key={o} value={o}>
            {o}
            {choice.values.includes(o) ? "" : ` (not among the deck's ${f.source ?? "choices"})`}
          </option>
        ))}
      </select>
    );
  }
  if (f.kind === "boolean" && mode === "settings") {
    return <input {...common} type="checkbox" role="switch" className="switch" checked={value === true} onChange={(e) => onChange(e.target.checked)} />;
  }
  if (isCheckbox(f)) {
    return <input {...common} type="checkbox" checked={value === true} onChange={(e) => onChange(e.target.checked)} />;
  }
  if (f.kind === "enum" || f.kind === "boolean") {
    const options = f.kind === "boolean" ? [true, false] : f.options;
    return (
      <select {...common} value={typeof value === "string" ? value : ""} onChange={(e) => onChange(e.target.value)}>
        <option value="" title={emptyTitle}>
          {emptyLabel(f, mode, empty)}
        </option>
        {options.map((o, i) => (
          <option key={i} value={f.kind === "boolean" ? String(o) : String(i)}>
            {f.kind === "enum" ? choiceText(f, o) : String(o)}
          </option>
        ))}
      </select>
    );
  }
  // A fixed-count list says what its values are ("x, y, z") while empty; an
  // optional field the engine gives an empty meaning ("every ion") says it.
  const emptyMeaning = !f.required ? f.emptyLabel : null;
  const placeholder = empty ?? (f.list?.parts != null ? f.list.parts.join(", ") : (emptyMeaning ?? (mode === "settings" && !f.required ? emptyLabel(f, mode, empty) : placeholderOf(f))));
  if (f.kind === "object" || f.kind === "json") {
    return <textarea {...common} rows={4} spellCheck={false} placeholder={placeholder} value={String(value)} onChange={(e) => onChange(e.target.value)} />;
  }
  const numeric = f.kind === "number" || f.kind === "integer";
  return (
    <input
      {...common}
      type="text"
      inputMode={numeric ? (f.kind === "integer" ? "numeric" : "decimal") : undefined}
      autoComplete="off"
      spellCheck={false}
      className={numeric ? "num" : undefined}
      placeholder={placeholder}
      value={String(value)}
      onChange={(e) => onChange(e.target.value)}
    />
  );
}

export function kindNote(f: FieldModel): string | null {
  if (f.list !== null) return listNote(f.list);
  if (f.kind === "array") return "a list, written as JSON";
  if (f.kind === "object") return "an object, written as JSON";
  if (f.kind === "json") return "written as JSON";
  return null;
}
