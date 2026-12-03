// The assembly's beam as the engine shows it (assembly.beam), the tables
// its form is built from (every label and unit is beam_spec's, through the
// engine), and the form's own draft: a declaration as assembly.beam_check,
// assembly.set_beam and assembly.beam_phase take it.

export type Dist = Record<string, unknown> & { kind?: string };
export type Plane = Record<string, unknown>;

export interface BeamForm {
  n: number | null;
  position_format: string | null;
  velocity_format: string | null;
  axis: string | null;
  axis_sign: number;
  scalars: Record<string, Dist>;
  planes: Record<string, Plane>;
}

export interface FormatInfo {
  id: string;
  label: string;
  help: string;
}

export interface DistInfo {
  id: string;
  label: string;
  params: { key: string; label: string; unit: string | null }[];
  seeded: boolean;
  in_form: boolean;
}

export interface PlaneField {
  key: string;
  label: string;
  unit: string | null;
  simple: boolean;
  default: number | string | null;
}

export interface BeamTables {
  position_formats: FormatInfo[];
  velocity_formats: FormatInfo[];
  format_scalars: Record<string, string[]>;
  scalars: Record<string, { label: string; unit: string | null }>;
  distributions: DistInfo[];
  plane_fields: PlaneField[];
  plane_distributions: { id: string; label: string }[];
  axes: string[];
  axis_sign_default: number;
  twiss_units: Record<string, string | null>;
  curvature_warn: number;
  curvature_min_ions: number;
  list_note: string;
}

export interface BeamInfo {
  kind: "from_stage" | "declared" | "literal" | "single";
  n_rows: number;
  mz: number | null;
  charge: number;
  mass_label: string | null;
  seed: number | null;
  seed_from: string;
  form: BeamForm | null;
  from_stage: { stage: string; title: string; text: string } | null;
  chip: { text: string; tone: string };
  status: string;
  tables: BeamTables;
}

export interface Refusal {
  field: string | null;
  label: string;
  message: string;
}

export interface PlaneTwiss {
  emittance_text: string;
  beta_text: string;
  alpha_text: string;
}

export interface BeamCheck {
  ok: boolean;
  refusals: Refusal[];
  planes: Record<string, PlaneTwiss>;
  status: string;
}

// Below min_ions the curvature is not read: each plane's curvature is null,
// curvature_unread says why and text says so; worst is null and warning is
// null. The client shows text and warning as the engine words them.
export interface BeamFit {
  form: BeamForm;
  curvature: Record<string, number | null>;
  curvature_unread: string | null;
  curvature_text: Record<string, string>;
  min_ions: number;
  worst: number | null;
  warn_above: number;
  warning: string | null;
  text: string;
  n_rows: number;
  filled: number;
  status: string;
}

// The form's draft: the declaration being edited, where it came from, and
// the fit it came from when Fit to packet filled it.
export interface BeamDraft {
  form: BeamForm;
  base: BeamForm | null;
  fitted: BeamFit | null;
}

export const ENVELOPE = "beam_envelope";

export function emptyForm(t: BeamTables): BeamForm {
  return { n: null, position_format: ENVELOPE, velocity_format: ENVELOPE, axis: t.axes[0] ?? null, axis_sign: t.axis_sign_default, scalars: {}, planes: {} };
}

// The transverse planes of a beam travelling along `axis`.
export function transverse(t: BeamTables, axis: string | null): string[] {
  return t.axes.filter((a) => a !== axis);
}

// The scalars a form shows for its formats: an envelope's energy and time
// of birth (Advanced adds its position along the axis); otherwise each
// format's scalars and the time of birth (beam_spec.FORMAT_SCALARS).
export function scalarKeys(t: BeamTables, form: BeamForm, advanced: boolean): string[] {
  if (form.position_format === ENVELOPE) return ["ke_ev", "tob_us", ...(advanced && form.axis !== null ? [`${form.axis}_mm`] : [])];
  return [...(t.format_scalars[form.position_format ?? ""] ?? []), ...(t.format_scalars[form.velocity_format ?? ""] ?? []), "tob_us"];
}

// Beam envelope is one statement of position and velocity together: choosing
// it in either moves both; leaving it moves the other off it too (the
// pairing beam_spec.generate_packet refuses otherwise).
export function pickFormat(form: BeamForm, which: "position_format" | "velocity_format", id: string, t: BeamTables): BeamForm {
  if (id === ENVELOPE) return { ...form, position_format: ENVELOPE, velocity_format: ENVELOPE };
  const other = which === "position_format" ? "velocity_format" : "position_format";
  const otherList = which === "position_format" ? t.velocity_formats : t.position_formats;
  const keep = form[other] !== ENVELOPE ? form[other] : (otherList.find((f) => f.id !== ENVELOPE)?.id ?? null);
  return { ...form, [which]: id, [other]: keep };
}

// The declaration sent: scalars and planes of the chosen formats only.
export function outgoing(t: BeamTables, form: BeamForm): Record<string, unknown> {
  const env = form.position_format === ENVELOPE;
  const keys = scalarKeys(t, form, true);
  const scalars = Object.fromEntries(Object.entries(form.scalars).filter(([k]) => keys.includes(k)));
  const planes = env ? Object.fromEntries(Object.entries(form.planes).filter(([k]) => transverse(t, form.axis).includes(k))) : {};
  return { n: form.n, position_format: form.position_format, velocity_format: form.velocity_format, axis: env ? form.axis : null, axis_sign: form.axis_sign, scalars, planes };
}

export function sameForm(a: BeamForm | null, b: BeamForm | null): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

// The fields that differ between two forms, as "label old → new" lines.
export function formChanges(t: BeamTables, base: BeamForm | null, form: BeamForm): string[] {
  const out: string[] = [];
  const show = (v: unknown) => (v === undefined || v === null || v === "" ? "—" : String(v));
  if (base?.n !== form.n) out.push(`Ions ${show(base?.n)} → ${show(form.n)}`);
  if (base?.position_format !== form.position_format) out.push(`position ${show(base?.position_format)} → ${show(form.position_format)}`);
  if (base?.velocity_format !== form.velocity_format) out.push(`velocity ${show(base?.velocity_format)} → ${show(form.velocity_format)}`);
  if (base?.axis !== form.axis) out.push(`axis ${show(base?.axis)} → ${show(form.axis)}`);
  for (const ax of transverse(t, form.axis)) {
    for (const f of t.plane_fields) {
      const a = base?.planes[ax]?.[f.key];
      const b = form.planes[ax]?.[f.key];
      if (show(a) !== show(b)) out.push(`${ax} ${f.label.toLowerCase()} ${show(a)} → ${show(b)}${f.unit !== null ? ` ${f.unit}` : ""}`);
    }
  }
  const keys = new Set([...Object.keys(base?.scalars ?? {}), ...Object.keys(form.scalars)]);
  for (const k of keys) {
    if (JSON.stringify(base?.scalars[k]) !== JSON.stringify(form.scalars[k])) out.push(`${t.scalars[k]?.label ?? k} changed`);
  }
  return out;
}
