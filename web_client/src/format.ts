// Text formatting of engine values for readouts. Formatting only: no number
// is converted or derived.

// A number at the preferred significant digits; integers are shown whole.
export function formatNumber(v: number, precision: number): string {
  if (Number.isNaN(v)) return "NaN";
  if (v === Number.POSITIVE_INFINITY) return "Infinity";
  if (v === Number.NEGATIVE_INFINITY) return "-Infinity";
  if (Number.isInteger(v) && Math.abs(v) < 1e15) return String(v);
  return String(Number(v.toPrecision(precision)));
}

// The decimal places an input shows its value to (Preferences › Numbers,
// "Decimal places in inputs") and the significant digits it never drops
// below. Display only: a settings field is sent only when it is edited, and
// then as typed, so the deck keeps every digit it holds.
export interface InputRounding {
  decimals: number;
  precision: number;
}

// A number as an input shows it: at most `decimals` places, except that a
// small value keeps `precision` significant digits rather than reading as
// 0 (0.0004123 at 3 places and 4 digits stays 0.0004123). Integers and
// non-finite values are as given.
export function inputNumber(v: number, r: InputRounding): number {
  if (!Number.isFinite(v) || Number.isInteger(v)) return v;
  const lead = Math.floor(Math.log10(Math.abs(v)));
  const places = Math.min(100, Math.max(r.decimals, r.precision - 1 - lead));
  return Number(v.toFixed(places));
}

// A unit's short form for a column head ("Da (the ion's mass)" -> "Da"); the
// whole text is the head's tooltip.
export function shortUnit(unit: string | null): string | null {
  if (unit === null) return null;
  const cut = unit.search(/[ :(]/);
  return cut > 0 ? unit.slice(0, cut) : unit;
}

export function formatSeconds(s: number | undefined, precision: number): string | null {
  return typeof s === "number" ? `${formatNumber(s, precision)} s` : null;
}

// A display form the engine declares for a quantity (its unit metadata):
// the base unit, and steps tried in order; the first whose at_least is at
// most |value| gives the unit shown and the scale from the base. The client
// converts only by a declared form, never on its own.
export interface DisplayStep {
  at_least: number;
  unit: string;
  scale: number;
}

export interface DisplayForm {
  base: string;
  steps: DisplayStep[];
}

export function isDisplayForm(v: unknown): v is DisplayForm {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return (
    typeof o["base"] === "string" &&
    Array.isArray(o["steps"]) &&
    (o["steps"] as unknown[]).every((s) => {
      const t = s as Record<string, unknown>;
      return typeof t["at_least"] === "number" && typeof t["unit"] === "string" && typeof t["scale"] === "number" && t["scale"] !== 0;
    })
  );
}

// The step a value is shown in: the first whose threshold it reaches, or
// the last step for a value below every threshold.
export function displayStep(form: DisplayForm, value: number): DisplayStep | null {
  const v = Math.abs(value);
  return form.steps.find((s) => s.at_least <= v) ?? form.steps[form.steps.length - 1] ?? null;
}

// Scaling by a declared step, with the float noise of the multiplication
// removed (40000 x 0.001 is 40, not 40.00000000000001).
const CLEAN_DIGITS = 12;

export function toDisplay(value: number, step: DisplayStep): number {
  return Number((value * step.scale).toPrecision(CLEAN_DIGITS));
}

export function fromDisplay(shown: number, step: DisplayStep): number {
  return Number((shown / step.scale).toPrecision(CLEAN_DIGITS));
}

// A base value as text in a declared step: "2 MHz", "100 %".
export function formatInStep(value: number, step: DisplayStep, precision: number): string {
  return `${formatNumber(toDisplay(value, step), precision)} ${step.unit}`;
}

// A byte count in decimal units (kB = 1000 B), three significant digits:
// "656 kB", "12.2 MB", "2.69 GB".
const BYTE_UNITS = ["B", "kB", "MB", "GB", "TB"] as const;

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return `${bytes} B`;
  let i = 0;
  let v = bytes;
  while (v >= 1000 && i < BYTE_UNITS.length - 1) {
    v /= 1000;
    i += 1;
  }
  return i === 0 ? `${bytes} B` : `${Number(v.toPrecision(3))} ${BYTE_UNITS[i]}`;
}

// An ISO 8601 time as the browser's local short date and time, e.g. "Nov 22,
// 22:02"; the text as given when it is not a time.
export function formatWhen(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }).format(d);
}

export function formatArgs(args: Record<string, unknown>): string {
  const parts = Object.entries(args).map(([k, v]) => `${k}=${JSON.stringify(v)}`);
  return parts.join(", ");
}
