// Traveling waves: each wave the deck holds (drive.list_tw) as a card: its
// phase count, waveform, phase groups and where it moves (the engine's
// toward, or why it names none), its amplitude, frequency, offset,
// waveform, electrodes up and start phase (drive.retune_tw, filled; Retune
// sends the changed ones), its phase step, its ladder in order, Reverse direction and
// Rebuild. New traveling wave opens the builder (drive.build_tw): the
// ladder picked in order (one at a time, or by a name pattern with Add by
// name, its matches added in the deck's order), the phase count, waveform, electrodes up (square
// only), frequency, amplitude, offset, phase step, start phase and prefix; Rebuild opens
// it filled from the wave. Groups named like a wave that the engine says are
// not one (a confinement pair RF1, RF2) get no card, only the engine's note.

import { ArgLabel } from "../../forms/ArgLabel";
import { useId, useMemo, useState } from "react";
import { FieldControl } from "../../forms/FieldControl";
import { roundingKey, useInputRounding, useSettingsEdit } from "../../forms/SettingsForm";
import { TagSelector } from "../../forms/TagSelector";
import { RefusalFoot } from "../../forms/RefusalFoot";
import {
  NO_REFUSAL,
  editedRefusal,
  labelText,
  fixedUnitOf,
  buildArgs,
  choiceState,
  fieldsOf,
  initialValue,
  placeRefusal,
  type FieldModel,
  type FormValue,
  type PlacedRefusal,
} from "../../forms/schema";
import { formatNumber } from "../../format";
import { useApp } from "../../state/context";
import type { Raw } from "../../state/deck";
import { useChoices, useDeckValues, useQuery } from "../../state/queries";
import { costLineOf } from "../../state/commands";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { AddByName } from "./AddByName";
import { BuildPreview, useBuildPreview, type BuildAnswer } from "./BuildPreview";

export interface Wave {
  prefix: string;
  groups?: string[];
  electrodes?: string[];
  n_phases?: number;
  waveform?: string;
  electrodes_up?: number | null;
  frequency_hz?: number | null;
  amplitude_v?: number | null;
  offset_v?: number | null;
  phase_step_deg?: number | null;
  // The first group's phase, the start the step counts from.
  start_phase_deg?: number | null;
  not_recoverable?: Record<string, string>;
  // The electrode the wave moves toward, or null with the engine's reason.
  toward?: string | null;
  toward_why?: string | null;
  [key: string]: unknown;
}

// Where the wave moves, in the engine's words: "moves toward tw1", or why it
// names no electrode ("standing pattern"); nothing when the engine says
// neither.
function Direction({ wave }: { wave: Wave }) {
  if (typeof wave.toward === "string" && wave.toward !== "") return <span data-toward={wave.toward}> · moves toward {wave.toward}</span>;
  if (typeof wave.toward_why === "string" && wave.toward_why !== "") {
    return (
      <span className="muted" data-toward-why="">
        {" "}
        · {wave.toward_why}
      </span>
    );
  }
  return null;
}

// The waves the deck holds, the engine's notes on groups named like a wave
// that are not one, or why they could not be listed.
export function useWaves(): { waves: Wave[] | null; notWaves: string[]; problem: string | null; loading: boolean } {
  const list = useQuery("drive.list_tw", {});
  const result = list?.result as { travelling_waves?: Wave[]; not_waves?: { note?: unknown }[] } | undefined;
  const waves = result?.travelling_waves ?? null;
  const notWaves = (result?.not_waves ?? []).map((t) => t.note).filter((n): n is string => typeof n === "string" && n !== "");
  return { waves, notWaves, problem: list?.status === "error" ? (list.problem ?? "") : null, loading: list === undefined || list.status === "loading" };
}

const DRAFT_KEYS = ["n_phases", "waveform", "electrodes_up", "frequency_hz", "amplitude_v", "offset_v", "phase_step_deg", "start_phase_deg", "prefix"] as const;

// The builder's starting values for rebuilding a wave: what the deck holds.
function draftOf(w: Wave): Raw {
  const d: Raw = { electrodes: w.electrodes ?? [] };
  for (const k of DRAFT_KEYS) if (w[k] !== null && w[k] !== undefined) d[k] = w[k];
  return d;
}

// "TW1–TW8" for a run of groups, else the list.
function groupsText(groups: string[]): string {
  if (groups.length === 0) return "none";
  if (groups.length <= 2) return groups.join(", ");
  return `${groups[0]}–${groups[groups.length - 1]}`;
}

// The card's editable parameters, in the board's order; their names are the
// engine's labels.
const RETUNE_FIELDS = ["amplitude_v", "frequency_hz", "offset_v", "waveform", "electrodes_up", "start_phase_deg"] as const;

function Retune({ wave, values, onRebuild }: { wave: Wave; values: Raw; onRebuild: (w: Wave) => void }) {
  const run = useApp((s) => s.run);
  const precision = useApp((s) => s.prefs.precision);
  const info = useApp((s) => s.command("drive.retune_tw"));
  const { sources, problem } = useChoices();
  const base = useId();
  const p = wave.prefix;
  const edit = useSettingsEdit(info as NonNullable<typeof info>, p, values);
  const cost = info === undefined ? null : costLineOf(info);
  const byName = (n: string) => edit.fields.find((f) => f.name === n);
  const stepField = byName("phase_step_deg");
  const notes = wave.not_recoverable ?? {};
  const step = wave.phase_step_deg;
  return (
    <form
      className="tw-retune"
      aria-label={`drive.retune_tw ${p} settings`}
      data-command="drive.retune_tw"
      onSubmit={(e) => {
        e.preventDefault();
        edit.apply();
      }}
      noValidate
    >
      <div className="tw-grid">
        {RETUNE_FIELDS.map((n) => {
          const f = byName(n);
          if (f === undefined) return null;
          const id = `${base}-${n}`;
          const changed = edit.changed.includes(f);
          const err = edit.errors[n] ?? edit.refused.fields[n];
          return (
            <div key={n} className={`tw-field${changed ? " changed" : ""}`} data-field={n} data-changed={changed || undefined}>
              <span className="tw-label">
                <label htmlFor={id}>
                  <ArgLabel f={f} />
                </label>{" "}
                <HelpTip label={labelText(f)} text={f.help} cost={cost} />
              </span>
              <span className="tw-control">
                <FieldControl
                  f={f}
                  id={id}
                  value={edit.form[n] ?? ""}
                  onChange={(v) => edit.setField(n, v)}
                  choice={choiceState(f, sources, problem)}
                  mode="settings"
                  describedBy={err !== undefined ? `${id}-error` : undefined}
                  invalid={err !== undefined}
                />
                {n === "electrodes_up" ? (
                  <span className="unit">of {wave.n_phases ?? "?"}</span>
                ) : (
                  fixedUnitOf(f) !== null && f.kind !== "enum" && <span className="unit">{fixedUnitOf(f)}</span>
                )}
              </span>
              {notes[n] !== undefined && <span className="field-hint">The deck cannot recover this: {notes[n]}</span>}
              {err !== undefined && (
                <span role="alert" id={`${id}-error`} className="field-error small">
                  {err}
                </span>
              )}
            </div>
          );
        })}
        <div className="tw-field" data-field="phase_step_deg">
          <span className="tw-label">
            {stepField !== undefined ? (
              <>
                <ArgLabel f={stepField} /> <HelpTip label={labelText(stepField)} text={stepField.help} cost={null} />
              </>
            ) : (
              <code className="arg-name">phase_step_deg</code>
            )}
          </span>
          <span className="tw-control tw-readonly num">
            {typeof step === "number" ? `${formatNumber(step, precision)} deg` : <span className="null">not recoverable</span>}
          </span>
          {notes["phase_step_deg"] !== undefined && <span className="field-hint">The deck cannot recover this: {notes["phase_step_deg"]}</span>}
        </div>
      </div>
      <div className="tw-ladder">
        <span className="tw-label">Ladder, in order</span>
        <ol className="tags" aria-label={`${p} ladder`}>
          {(wave.electrodes ?? []).map((e, i) => (
            <li key={e} className="tag tag-plain" data-member={e}>
              <span className="tag-index num">{i + 1}</span>
              {e}
            </li>
          ))}
        </ol>
      </div>
      <footer className="tw-actions">
        <CmdButton command="drive.reverse_tw" label={`Reverse ${p}`} onClick={() => void run("drive.reverse_tw", { prefix: p })}>
          Reverse direction
        </CmdButton>
        <CmdButton command="drive.build_tw" label={`Rebuild ${p}`} onClick={() => onRebuild(wave)}>
          Rebuild…
        </CmdButton>
        <span className="spacer" />
        {edit.changed.length > 0 && (
          <button type="button" className="btn" onClick={edit.revert}>
            Revert
          </button>
        )}
        <button
          type="submit"
          className="btn btn-primary"
          aria-label={`Apply drive.retune_tw ${p}`}
          data-command="drive.retune_tw"
          aria-disabled={edit.changed.length === 0 || undefined}
          title={edit.changed.length === 0 ? "nothing changed" : `sends ${edit.changed.map((f) => f.name).join(", ")}`}
        >
          Retune
        </button>
      </footer>
      <RefusalFoot text={edit.refused.foot} />
    </form>
  );
}

function TwCard({ wave, onRebuild }: { wave: Wave; onRebuild: (w: Wave) => void }) {
  const info = useApp((s) => s.command("drive.retune_tw"));
  const current = useDeckValues("drive.retune_tw", wave.prefix);
  const rounding = roundingKey(useInputRounding());
  const p = wave.prefix;
  return (
    <article className="card tw-card" aria-label={`Traveling wave ${p}`} data-wave={p}>
      <header className="tw-head">
        <span className="tw-prefix">{p}</span>
        <span className="muted small">
          {wave.n_phases ?? "?"} phases · {wave.waveform ?? "waveform not recoverable"} · groups {groupsText(wave.groups ?? [])}
          <Direction wave={wave} />
        </span>
      </header>
      {info === undefined ? (
        <p className="problem">drive.retune_tw is not in the engine's command registry.</p>
      ) : current.problem !== null ? (
        <p className="problem">The current values could not be read: {current.problem}</p>
      ) : current.values === null ? (
        <p className="muted">Reading the current values.</p>
      ) : (
        <Retune key={`${rounding}/${JSON.stringify(current.values)}`} wave={wave} values={current.values} onRebuild={onRebuild} />
      )}
    </article>
  );
}

const BUILDER_FIELDS = ["n_phases", "waveform", "electrodes_up", "frequency_hz", "amplitude_v", "offset_v", "phase_step_deg", "start_phase_deg", "prefix", "replace_existing"];

function TwBuilder({ draft, onClose }: { draft: Raw | null; onClose: () => void }) {
  const run = useApp((s) => s.run);
  const info = useApp((s) => s.command("drive.build_tw"));
  const { sources, problem } = useChoices();
  const fields = useMemo(() => {
    const all = info === undefined ? [] : fieldsOf(info.schema);
    return BUILDER_FIELDS.map((n) => all.find((f) => f.name === n)).filter((f): f is FieldModel => f !== undefined);
  }, [info]);
  const prefill = useMemo(() => draft ?? {}, [draft]);
  const [electrodes, setElectrodes] = useState<string[]>(() => (Array.isArray(prefill["electrodes"]) ? (prefill["electrodes"] as string[]) : []));
  const [values, setValues] = useState<Record<string, FormValue>>(() =>
    Object.fromEntries(
      fields.map((f) => {
        // The waveform select starts on the schema's default and is sent as shown.
        if (f.name === "waveform" && !(f.name in prefill)) return [f.name, initialValue(f, { waveform: f.defaultValue })];
        return [f.name, initialValue(f, prefill)];
      }),
    ),
  );
  const [errors, setErrors] = useState<Record<string, string>>({});
  // The engine's refusal of the last Build: under the field it names (the
  // ladder, Phases, ...) or at the foot; the values stay as typed.
  const [refused, setRefused] = useState<PlacedRefusal>(NO_REFUSAL);
  const base = useId();
  const waveformField = fields.find((f) => f.name === "waveform");
  const waveform = waveformField === undefined ? null : waveformField.options[Number(values["waveform"])];
  const square = waveform === "square";
  const nPhases = Number(values["n_phases"]);
  const shown = fields.filter((f) => f.name !== "electrodes_up" || square);
  // The engine's preview of the wave (each electrode's phase group and
  // phase), asked with the form as it stands; held back while a field does
  // not parse.
  const typed = buildArgs(shown, values, prefill);
  const preview = useBuildPreview<BuildAnswer>("drive.build_tw", info !== undefined && Object.keys(typed.errors).length === 0 ? { electrodes, ...typed.args, dry_run: true } : null);
  if (info === undefined) return <p className="problem">drive.build_tw is not in the engine's command registry.</p>;
  const electrodeChoices = sources?.["electrodes"];
  const build = () => {
    const built = buildArgs(shown, values, prefill);
    setErrors(built.errors);
    if (Object.keys(built.errors).length > 0) return;
    setRefused(NO_REFUSAL);
    const names = ["electrodes", ...shown.map((f) => f.name)];
    void run("drive.build_tw", { electrodes, ...built.args }, { refusalToForm: true }).then((r) => setRefused(placeRefusal(r, names)));
  };
  // An edit of a field takes the engine's refusal of it away.
  const setLadder = (next: string[] | ((old: string[]) => string[])) => {
    setElectrodes(next);
    setRefused((old) => editedRefusal(old, "electrodes"));
  };
  const ladderError = refused.fields["electrodes"];
  return (
    <section className="card" aria-label="New traveling wave">
      <div className="section-head">
        <h4 className="subsection-title">{draft === null ? "New traveling wave" : `Rebuild traveling wave ${String(draft["prefix"] ?? "")}`}</h4>
        <button type="button" className="btn btn-cmd" onClick={onClose}>
          Close
        </button>
      </div>
      <div className="field-block" data-field="electrodes">
        <span className="field-name">electrodes, in order along the wave</span>
        <TagSelector
          label="the wave"
          options={(electrodeChoices?.values ?? []).map((e) => ({ value: e, label: e }))}
          value={electrodes}
          onChange={setLadder}
          emptyText="No electrode yet"
          ordered
          addLabel="Add electrode"
          disabledWhy={electrodeChoices === undefined || electrodeChoices.values.length === 0 ? (electrodeChoices?.why ?? problem ?? "listing the electrodes") : null}
        />
        {ladderError !== undefined && (
          <span role="alert" className="field-error">
            {ladderError}
          </span>
        )}
      </div>
      <AddByName
        command="drive.build_tw"
        args={{}}
        picked={electrodes}
        hint
        buttonLabel="Add matching to the wave"
        onAdd={(added) => setLadder((old) => [...old, ...added.filter((a) => !old.includes(a))])}
      />
      {shown.map((f) => {
        const id = `${base}-${f.name}`;
        const hintId = `${id}-hint`;
        const hint = f.name === "electrodes_up" && Number.isInteger(nPhases) && nPhases >= 2 ? `1 to ${nPhases - 1}` : null;
        const err = errors[f.name] ?? refused.fields[f.name];
        return (
          <div key={f.name} className={`field${f.kind === "boolean" ? " field-check" : ""}`}>
            <label htmlFor={id}>
              <ArgLabel f={f} />
              {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
              {f.required && <span className="req" aria-label="required">*</span>}
            </label>
            <div className="field-control">
              <FieldControl
                f={f}
                id={id}
                value={values[f.name] ?? ""}
                onChange={(v) => {
                  setValues((old) => ({ ...old, [f.name]: v }));
                  setRefused((old) => editedRefusal(old, f.name));
                }}
                choice={choiceState(f, sources, problem)}
                mode="form"
                describedBy={hintId}
                invalid={err !== undefined}
              />
            </div>
            <div id={hintId} className="field-hint">
              {[f.help, hint].filter((x) => x !== null).join("; ")}
              {err !== undefined && (
                <span role="alert" className="field-error">
                  {" "}
                  {err}
                </span>
              )}
            </div>
          </div>
        );
      })}
      <BuildPreview
        title="The wave, as the engine will build it"
        answer={preview.answer}
        loading={preview.loading}
        problem={preview.problem}
        empty={Object.keys(typed.errors).length > 0 ? "A field above does not parse; the preview waits for it." : null}
      />
      <div className="form-actions">
        <CmdButton command="drive.build_tw" label="Build the traveling wave" className="btn-primary" onClick={build}>
          Build
        </CmdButton>
      </div>
      <RefusalFoot text={refused.foot} />
    </section>
  );
}

export function TravellingWaves() {
  const { waves, notWaves, problem, loading } = useWaves();
  // The builder is closed until asked for; Rebuild opens it filled.
  const [builder, setBuilder] = useState<{ open: boolean; draft: Raw | null; serial: number }>({ open: false, draft: null, serial: 0 });
  return (
    <section className="panel-section" aria-label="Traveling waves">
      <div className="section-head">
        <span className="muted small">{waves === null ? "" : `${waves.length} wave${waves.length === 1 ? "" : "s"}`}</span>
        <CmdButton
          command="drive.build_tw"
          label="New traveling wave"
          onClick={() => setBuilder((b) => ({ open: true, draft: null, serial: b.serial + 1 }))}
        >
          New traveling wave…
        </CmdButton>
      </div>
      {problem !== null && <p className="problem">The traveling waves could not be listed: {problem}</p>}
      {loading && waves === null && <p className="muted">Listing the traveling waves.</p>}
      {waves !== null && waves.length === 0 && !builder.open && (
        <p className="muted">The deck has no traveling wave. New traveling wave lays one on a ladder of electrodes.</p>
      )}
      {builder.open && (
        <TwBuilder key={builder.serial} draft={builder.draft} onClose={() => setBuilder((b) => ({ ...b, open: false }))} />
      )}
      {waves?.map((w) => (
        <TwCard key={w.prefix} wave={w} onRebuild={(x) => setBuilder((b) => ({ open: true, draft: draftOf(x), serial: b.serial + 1 }))} />
      ))}
      {notWaves.map((n) => (
        <p key={n} className="muted small" data-not-wave="">
          {n}
        </p>
      ))}
    </section>
  );
}
