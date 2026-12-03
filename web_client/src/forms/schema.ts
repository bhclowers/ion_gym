// The field model of a command form, read from the command's JSON schema,
// and the arguments a filled form sends. An empty optional field is left
// out, so the engine applies the schema's default (shown as "default: X").

import { displayStep, inputNumber, isDisplayForm, type DisplayForm, type DisplayStep, type InputRounding } from "../format";
import type { ChoiceSources, CommandSchema, SchemaProperty } from "../protocol/types";
import { choicesFromOf, helpOf, unitOf } from "../state/commands";

// enum: a fixed set (select); choice: one of a deck.choices source (select);
// checklist: a list of a deck.choices source (checkboxes).
export type FieldKind = "number" | "integer" | "string" | "boolean" | "array" | "object" | "enum" | "choice" | "checklist" | "json";

export interface FieldModel {
  name: string;
  kind: FieldKind;
  nullable: boolean;
  required: boolean;
  unit: string | null;
  help: string | null;
  source: string | null;
  hasDefault: boolean;
  defaultValue: unknown;
  options: unknown[];
  // The display form the engine declares (e.g. Hz shown as kHz or MHz);
  // null when it declares none, and then nothing is converted.
  display: DisplayForm | null;
  // The engine's short name for the argument ("Time step"); null when it
  // gives none, and then the argument's own name shows, in monospace.
  label: string | null;
  // The engine's short form of what an empty value means, for a selector;
  // null when it gives none.
  emptyLabel: string | null;
  // A plain list whose items the engine types: written as comma-separated
  // values ("100, 200, 300"), never brackets. null for any other field (a
  // list of an untyped structure stays JSON).
  list: ListModel | null;
  // How a short form shows the field (the engine's "x-simple"); null when
  // the field is set only in the full form.
  simple: SimpleSpec | null;
  // When the field is read (the engine's "x-applies"); null when always.
  applies: AppliesSpec | null;
  // The engine's short name for the field while another field holds a
  // value ("x-label-when": {field: {value: label}}); null when it gives
  // none, and then label always shows.
  labelWhen: Record<string, Record<string, string>> | null;
  // The engine's short name for each value of a fixed set ("x-choice-
  // labels"), by the value as text; null when it gives none, and then the
  // values show as they are.
  choiceLabels: Record<string, string> | null;
  // The deck.values derived value whose note the form shows with the field
  // (the engine's "x-note-from"); null when it names none.
  noteFrom: NoteFrom | null;
}

export interface NoteFrom {
  command: string;
  derived: string;
}

function noteFromOf(v: unknown): NoteFrom | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const command = textOrNull(o["command"]);
  const derived = textOrNull(o["derived"]);
  return command !== null && derived !== null ? { command, derived } : null;
}

export interface SimpleSpec {
  label: string | null;
  group: string | null;
  note: string | null;
  setsAlso: string[];
}

export interface AppliesSpec {
  // Another argument's name, or a capability of the loaded deck, and the
  // values under which the field is read.
  when: Record<string, unknown[]>;
  // Why a form dims it otherwise ("box only").
  note: string;
}

const textOrNull = (v: unknown): string | null => (typeof v === "string" && v.trim() !== "" ? v : null);

function simpleOf(v: unknown): SimpleSpec | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const also = Array.isArray(o["sets_also"]) ? o["sets_also"].filter((x): x is string => typeof x === "string") : [];
  return { label: textOrNull(o["label"]), group: textOrNull(o["group"]), note: textOrNull(o["note"]), setsAlso: also };
}

function appliesOf(v: unknown): AppliesSpec | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const when = o["when"];
  const note = textOrNull(o["note"]);
  if (typeof when !== "object" || when === null || Array.isArray(when) || note === null) return null;
  const out: Record<string, unknown[]> = {};
  for (const [k, vals] of Object.entries(when as Record<string, unknown>)) if (Array.isArray(vals)) out[k] = vals;
  return { when: out, note };
}

function labelWhenOf(v: unknown): Record<string, Record<string, string>> | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const out: Record<string, Record<string, string>> = {};
  for (const [k, labels] of Object.entries(v as Record<string, unknown>)) {
    const l = choiceLabelsOf(labels);
    if (l !== null) out[k] = l;
  }
  return Object.keys(out).length > 0 ? out : null;
}

// An argument's name while the other arguments hold `held` (by name): the
// engine's name for that value ("x-label-when"), else labelText.
export function labelTextAt(f: FieldModel, held: Record<string, unknown>): string {
  for (const [key, labels] of Object.entries(f.labelWhen ?? {})) {
    const v = held[key];
    const t = typeof v === "string" ? labels[v] : undefined;
    if (t !== undefined) return t;
  }
  return labelText(f);
}

export function choiceLabelsOf(v: unknown): Record<string, string> | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const out: Record<string, string> = {};
  for (const [k, x] of Object.entries(v as Record<string, unknown>)) {
    const t = textOrNull(x);
    if (t !== null) out[k] = t;
  }
  return Object.keys(out).length > 0 ? out : null;
}

// A value of a fixed set as a control shows it: the engine's short name for
// it, else the value itself.
export function choiceText(f: FieldModel, v: unknown): string {
  const key = typeof v === "string" ? v : JSON.stringify(v);
  return f.choiceLabels?.[key] ?? key;
}

// The value a form field holds, as the engine would take it, or undefined
// when it does not parse (for a condition on another field).
function heldValue(f: FieldModel, v: FormValue | undefined): unknown {
  if (v === undefined) return undefined;
  if (f.kind === "enum") return typeof v === "string" && v !== "" ? f.options[Number(v)] : undefined;
  if (typeof v !== "string") return v;
  if (v.trim() === "") return undefined;
  const p = parseText(f, v.trim());
  return "value" in p ? p.value : undefined;
}

// Why a field is not read now (its "applies" note), or null when it is:
// each condition names another field of the form (its value as held) or a
// capability of the loaded deck.
export function notApplying(f: FieldModel, fields: FieldModel[], form: Record<string, FormValue>, capabilities: Record<string, unknown> | null): string | null {
  if (f.applies === null) return null;
  for (const [key, values] of Object.entries(f.applies.when)) {
    const sibling = fields.find((g) => g.name === key);
    const held = sibling !== undefined ? heldValue(sibling, form[key]) : capabilities?.[key];
    if (held === undefined || !values.some((x) => JSON.stringify(x) === JSON.stringify(held))) return f.applies.note;
  }
  return null;
}

export interface ListModel {
  item: "number" | "integer" | "string";
  // What each value is, for a list of a fixed count ("x", "y", "z").
  parts: string[] | null;
  // The engine's "x-list" "ranges": inclusive [first, last] pairs of whole
  // numbers, written "0-99, 200-299" ("7" is the one ion 7).
  ranges: boolean;
}

function listModelOf(p: SchemaProperty, types: string[]): ListModel | null {
  if (!types.includes("array")) return null;
  if (p["x-list"] === "ranges") return { item: "integer", parts: null, ranges: true };
  const item = p.items?.type;
  if (item !== "number" && item !== "integer" && item !== "string") return null;
  const parts = Array.isArray(p["x-parts"]) && p["x-parts"].every((x) => typeof x === "string") ? p["x-parts"] : null;
  return { item, parts, ranges: false };
}

// What a comma list holds, as its field says it: "3 values: x, y, z", or
// "values separated by commas". A list of ranges says nothing here: its
// help, the engine's, says how it is written.
export function listNote(l: ListModel): string | null {
  if (l.ranges) return null;
  return l.parts === null ? "values separated by commas" : `${l.parts.length} values: ${l.parts.join(", ")}`;
}

// A field's value as the form holds it: text for text inputs and selects,
// a flag for a checkbox, the ticked values of a checklist.
export type FormValue = string | boolean | string[];

function typesOf(p: SchemaProperty): string[] {
  if (p.type === undefined) return [];
  return Array.isArray(p.type) ? p.type : [p.type];
}

export function fieldOf(name: string, p: SchemaProperty, required: boolean): FieldModel {
  const types = typesOf(p);
  const nonNull = types.filter((t) => t !== "null");
  const enumValues = p.enum ?? null;
  const source = choicesFromOf(p);
  const nullable = types.includes("null") || (enumValues?.includes(null) ?? false);
  let kind: FieldKind;
  if (enumValues !== null) kind = "enum";
  else if (source !== null) kind = nonNull.includes("array") ? "checklist" : "choice";
  else if (nonNull.length === 1 && ["number", "integer", "string", "boolean", "array", "object"].includes(nonNull[0] as string)) {
    kind = nonNull[0] as FieldKind;
  } else kind = "json";
  return {
    name,
    kind,
    nullable,
    required,
    unit: unitOf(p),
    help: helpOf(p),
    source,
    hasDefault: "default" in p,
    defaultValue: p.default,
    options: (enumValues ?? []).filter((x) => x !== null),
    display: (nonNull.includes("number") || nonNull.includes("integer")) && isDisplayForm(p["x-display"]) ? p["x-display"] : null,
    label: typeof p["x-label"] === "string" && p["x-label"].trim() !== "" ? p["x-label"] : null,
    emptyLabel: typeof p["x-empty"] === "string" && p["x-empty"].trim() !== "" ? p["x-empty"] : null,
    list: source === null && enumValues === null ? listModelOf(p, nonNull) : null,
    simple: simpleOf(p["x-simple"]),
    applies: appliesOf(p["x-applies"]),
    labelWhen: labelWhenOf(p["x-label-when"]),
    choiceLabels: enumValues !== null ? choiceLabelsOf(p["x-choice-labels"]) : null,
    noteFrom: noteFromOf(p["x-note-from"]),
  };
}

// An argument's name as text (a change bar, a summary): the engine's label,
// else the argument's own name.
export function labelText(f: FieldModel): string {
  return f.label ?? f.name;
}

// The step a field with a display form shows its values in: chosen from the
// value it opens with (the deck's), else its default, else zero. The field's
// control and every echo of its values (the change bar) use this one choice,
// so "1 MHz → 2 MHz" reads in the unit the field shows.
export function fieldStep(f: FieldModel, opening: unknown): DisplayStep | null {
  if (f.display === null) return null;
  const n = typeof opening === "number" ? opening : typeof opening === "string" && opening.trim() !== "" ? Number(opening) : NaN;
  const v = Number.isFinite(n) ? n : typeof f.defaultValue === "number" ? f.defaultValue : 0;
  return displayStep(f.display, v);
}

// The unit to print beside a field's control: none when the field has a
// display form, whose control prints the unit of the step it shows.
export function fixedUnitOf(f: FieldModel): string | null {
  return f.display === null ? f.unit : null;
}

// Required fields first, then the rest, each group in schema order.
export function fieldsOf(schema: CommandSchema): FieldModel[] {
  const required = new Set(schema.required ?? []);
  const all = Object.entries(schema.properties).map(([n, p]) => fieldOf(n, p, required.has(n)));
  return [...all.filter((f) => f.required), ...all.filter((f) => !f.required)];
}

// A checkbox is used for a boolean that cannot be null; a nullable boolean
// is a three-way select (empty: leave it out).
export function isCheckbox(f: FieldModel): boolean {
  return f.kind === "boolean" && !f.nullable;
}

function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function displayValue(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v);
}

// A list as a comma list shows it: "100, 200, 300".
export function commaText(v: unknown[]): string {
  return v.map((x) => (typeof x === "string" ? x : String(x))).join(", ");
}

// Inclusive [first, last] pairs as they are typed: "0-99, 7".
export function rangesText(v: unknown[]): string {
  return v.map((r) => (Array.isArray(r) && r.length === 2 ? (r[0] === r[1] ? String(r[0]) : `${String(r[0])}-${String(r[1])}`) : JSON.stringify(r))).join(", ");
}

// Typed ranges to the pairs the engine takes: "0-99, 200-299" is
// [[0, 99], [200, 299]] and "7" is [[7, 7]]. Only the typing is checked here
// (whole numbers, a hyphen between first and last, single commas); the
// order, overlaps and the deck's count are the engine's to refuse.
function parseRanges(text: string): Parsed {
  const raw = text.trim() === "" ? [] : text.split(",").map((s) => s.trim());
  const out: number[][] = [];
  for (const [i, s] of raw.entries()) {
    if (s === "") return { error: `range ${i + 1} is empty; separate the ranges with single commas` };
    const m = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(s);
    if (m === null) return { error: `“${s}” is not a range of whole numbers; write first-last, as 0-99, or one ion, as 7` };
    const first = Number(m[1]);
    out.push([first, m[2] === undefined ? first : Number(m[2])]);
  }
  return { value: out };
}

// Comma text to the list the engine takes, refused in the field's own words:
// a value that is not of the item type, or the wrong count ("Direction takes
// 3 values (x, y, z); this has 2.").
export function parseCommaList(f: FieldModel, l: ListModel, text: string): Parsed {
  if (l.ranges) return parseRanges(text);
  const raw = text.trim() === "" ? [] : text.split(",").map((s) => s.trim());
  const out: unknown[] = [];
  for (const [i, s] of raw.entries()) {
    if (s === "") return { error: `value ${i + 1} is empty; separate the values with single commas` };
    if (l.item === "string") {
      out.push(s);
      continue;
    }
    const n = Number(s);
    if (!Number.isFinite(n)) return { error: `"${s}" is not a number` };
    if (l.item === "integer" && !Number.isInteger(n)) return { error: `"${s}" is not a whole number` };
    out.push(n);
  }
  if (l.parts !== null && out.length !== l.parts.length) {
    return { error: `${labelText(f)} takes ${l.parts.length} values (${l.parts.join(", ")}); this has ${out.length}.` };
  }
  return { value: out };
}

// The form value that shows a deck or prefill value. With `round`, a number
// (and each number of a number list) shows as inputNumber rounds it; only
// forms that send a field when it is edited pass it (settings forms), never
// a dialog that sends its prefilled values.
export function formValueOf(f: FieldModel, v: unknown, round?: InputRounding): FormValue {
  if (f.kind === "checklist") return Array.isArray(v) ? v.map((x) => String(x)) : [];
  if (isCheckbox(f)) return v === true;
  if (v === null || v === undefined) return "";
  if (f.list !== null && f.list.ranges && Array.isArray(v)) return rangesText(v);
  if (f.list !== null && Array.isArray(v)) return commaText(round === undefined || f.list.item === "string" ? v : v.map((x) => (typeof x === "number" ? inputNumber(x, round) : x)));
  switch (f.kind) {
    case "boolean":
      return v === true ? "true" : "false";
    case "enum": {
      const i = f.options.findIndex((o) => sameValue(o, v));
      return i < 0 ? "" : String(i);
    }
    case "string":
    case "choice":
      return typeof v === "string" ? v : JSON.stringify(v);
    case "number":
    case "integer":
      return typeof v === "number" ? String(round === undefined ? v : inputNumber(v, round)) : JSON.stringify(v);
    default:
      return JSON.stringify(v, null, f.kind === "object" ? 2 : 0);
  }
}

export function initialValue(f: FieldModel, prefill: Record<string, unknown>): FormValue {
  if (f.name in prefill) return formValueOf(f, prefill[f.name]);
  if (isCheckbox(f)) return f.defaultValue === true;
  return f.kind === "checklist" ? [] : "";
}

// What the engine does with an empty argument, as a control shows it: the
// engine's short form when it gives one, else the full meaning.
export function emptyMeaningOf(f: FieldModel): string | null {
  return f.emptyLabel ?? fullEmptyMeaningOf(f);
}

// The full meaning of an empty argument, from its help text ("Empty: 'mass'
// when the run holds more than one recorded mass, else 'ion'"), or null
// when the help does not say; a control's tooltip.
export function fullEmptyMeaningOf(f: FieldModel): string | null {
  const help = f.help ?? "";
  const at = help.search(/\bempty: /i);
  if (at < 0) return null;
  const rest = help.slice(at + "empty: ".length);
  const end = rest.search(/[.;](\s|$)/);
  const text = (end < 0 ? rest : rest.slice(0, end)).trim();
  return text === "" ? null : text;
}

// The value an analysis form starts from: the schema's default (an empty
// field for a null default, whose meaning the field shows).
export function defaultFormValue(f: FieldModel): FormValue {
  return f.hasDefault ? formValueOf(f, f.defaultValue) : initialValue(f, {});
}

// What an empty field means: required, the schema's default, or optional;
// a fixed-count list shows what its values are ("x, y, z").
export function placeholderOf(f: FieldModel): string {
  if (f.list?.parts != null) return f.list.parts.join(", ");
  if (f.required) return "required";
  if (f.hasDefault && f.defaultValue !== null && f.defaultValue !== undefined) {
    return `default: ${f.list !== null && Array.isArray(f.defaultValue) ? commaText(f.defaultValue) : displayValue(f.defaultValue)}`;
  }
  return "optional";
}

export type Parsed = { value: unknown } | { error: string } | { omit: true };

function parseJsonText(text: string, want: "array" | "object" | "any"): Parsed {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    return { error: want === "array" ? "not a JSON list, e.g. [1, 2]" : "not valid JSON" };
  }
  if (want === "array" && !Array.isArray(v)) return { error: "a list is needed, written as JSON: [ ... ]" };
  if (want === "object" && (typeof v !== "object" || v === null || Array.isArray(v))) {
    return { error: "an object is needed, written as JSON: { ... }" };
  }
  return { value: v };
}

export function parseText(f: FieldModel, text: string): Parsed {
  switch (f.kind) {
    case "number":
    case "integer": {
      const n = Number(text);
      if (!Number.isFinite(n)) return { error: "not a finite number" };
      if (f.kind === "integer" && !Number.isInteger(n)) return { error: "a whole number is needed" };
      return { value: n };
    }
    case "string":
    case "choice":
      return { value: text };
    case "boolean":
      return { value: text === "true" };
    case "enum": {
      const o = f.options[Number(text)];
      return o === undefined ? { error: "not one of the choices" } : { value: o };
    }
    case "array":
      return f.list !== null ? parseCommaList(f, f.list, text) : parseJsonText(text, "array");
    case "object":
      return parseJsonText(text, "object");
    case "json":
    case "checklist":
      return parseJsonText(text, "any");
  }
}

// What is wrong with a comma list as typed, shown in its field before Apply;
// null when it parses, or when the field is not a comma list or is empty.
export function listProblem(f: FieldModel, v: FormValue | undefined): string | null {
  if (f.list === null || typeof v !== "string" || v.trim() === "") return null;
  const p = parseCommaList(f, f.list, v);
  return "error" in p ? p.error : null;
}

// The fields of a form whose comma lists do not parse, with the reason.
export function listProblems(fields: FieldModel[], form: Record<string, FormValue>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of fields) {
    const p = listProblem(f, form[f.name]);
    if (p !== null) out[f.name] = p;
  }
  return out;
}

// "1 field to fix before Apply", or null when none.
export function fixLine(problems: Record<string, string>): string | null {
  const n = Object.keys(problems).length;
  return n === 0 ? null : `${n} field${n === 1 ? "" : "s"} to fix before Apply`;
}

export function parseField(f: FieldModel, raw: FormValue, prefilled: boolean): Parsed {
  if (f.kind === "checklist") {
    const ticked = Array.isArray(raw) ? raw : [];
    if (ticked.length === 0 && !f.required && !prefilled) return { omit: true };
    return { value: ticked };
  }
  if (isCheckbox(f)) {
    const flag = raw === true;
    const unchanged = f.hasDefault && flag === (f.defaultValue === true);
    if (unchanged && !prefilled && !f.required) return { omit: true };
    return { value: flag };
  }
  const text = typeof raw === "string" ? (f.kind === "string" ? raw : raw.trim()) : "";
  if (text === "") return f.required ? { error: "required" } : { omit: true };
  return parseText(f, text);
}

// A refusal a form shows itself (the store's run with refusalToForm): the
// engine's whole message, and, when it concerns one argument, that argument
// and the words for under its field.
export interface FormRefusal {
  message: string;
  arg: string | null;
  reason: string | null;
}

// Where a form shows the engine's refusal of what it sent: under the field
// the refusal names (its words without the command's name), or, when it
// names none of the form's fields, at the form's foot (the whole message).
export interface PlacedRefusal {
  fields: Record<string, string>;
  foot: string | null;
}

export const NO_REFUSAL: PlacedRefusal = { fields: {}, foot: null };

export function placeRefusal(r: FormRefusal | null, names: readonly string[]): PlacedRefusal {
  if (r === null) return NO_REFUSAL;
  if (r.arg !== null && names.includes(r.arg)) return { fields: { [r.arg]: r.reason ?? r.message }, foot: null };
  return { fields: {}, foot: r.message };
}

// The placed refusal after an edit of one field: that field's refusal goes
// (the next Apply asks the engine again); the others and the foot stay.
export function editedRefusal(p: PlacedRefusal, name: string): PlacedRefusal {
  if (!(name in p.fields)) return p;
  const rest = { ...p.fields };
  delete rest[name];
  return { fields: rest, foot: p.foot };
}

export interface BuiltArgs {
  args: Record<string, unknown>;
  errors: Record<string, string>;
}

export function buildArgs(fields: FieldModel[], values: Record<string, FormValue>, prefill: Record<string, unknown>): BuiltArgs {
  const args: Record<string, unknown> = {};
  const errors: Record<string, string> = {};
  for (const f of fields) {
    const p = parseField(f, values[f.name] ?? "", f.name in prefill);
    if ("error" in p) errors[f.name] = p.error;
    else if ("value" in p) args[f.name] = p.value;
  }
  return { args, errors };
}

// A settings form's arguments: the filled fields, leaving out each one that
// holds the schema's default (the engine applies it).
export function argsOmittingDefaults(fields: FieldModel[], values: Record<string, FormValue>): BuiltArgs {
  const built = buildArgs(fields, values, {});
  for (const f of fields) {
    if (f.hasDefault && f.name in built.args && JSON.stringify(built.args[f.name]) === JSON.stringify(f.defaultValue)) delete built.args[f.name];
  }
  return built;
}

// The options of a deck-chosen field: the source's values, or why there
// are none, or that the choices are not loaded.
export type ChoiceState = { values: string[] } | { why: string };

export function choiceState(f: FieldModel, choices: ChoiceSources | null | undefined, problem?: string | null): ChoiceState {
  if (f.source === null) return { values: [] };
  if (choices === null || choices === undefined) {
    return { why: problem ? `the deck's ${f.source} could not be listed: ${problem}` : `listing the deck's ${f.source}` };
  }
  const src = choices[f.source];
  if (src === undefined) return { why: `deck.choices has no source "${f.source}"` };
  if (src.values.length === 0) return { why: src.why ?? `the deck has no ${f.source}` };
  return { values: src.values };
}
