// The choice of one mass of a run, from deck.choices' masses (each with its
// ion count in the active run and its name in each label mode). With
// several masses: pick from the list (each named as the "Name species by"
// preference names it, with its ion count) or type a mass the run holds
// (the mass key, in Da, whatever the mode: the key is what the engine
// matches); empty leaves the choice to the engine, and the field says
// what empty means. With one mass it is plain text; with none, the reason.

import { useId } from "react";
import type { ChoiceSource } from "../protocol/types";
import { useLabelMode } from "../state/queries";

// The mode a typed mass key is in: the mass in Da (label_mode's "mass").
const KEY_MODE = "mass";

// The engine's names of the masses in one label mode, parallel to values;
// null when the engine gives none for that mode.
function labelsIn(src: ChoiceSource, mode: string | null): string[] | null {
  return mode === null ? null : (src.mode_labels?.[mode] ?? null);
}

// The run's masses with their ion counts and the engine's name of each in
// the mode (null where it gives none: the key is shown bare).
export function massesOf(src: ChoiceSource | undefined, mode: string | null): { key: string; count: number | null; label: string | null }[] {
  if (src === undefined) return [];
  const names = labelsIn(src, mode);
  return src.values.map((key, i) => ({ key, count: typeof src.counts?.[i] === "number" ? (src.counts[i] as number) : null, label: names?.[i] ?? null }));
}

// How a mass reads: the engine's name, or the bare key when it gives none.
export function shownMass(m: { key: string; label: string | null }): string {
  return m.label ?? m.key;
}

function ionsText(n: number | null): string {
  return n === null ? "ion count not given" : `${n} ion${n === 1 ? "" : "s"}`;
}

export interface MassPickerProps {
  id: string;
  source: ChoiceSource | undefined;
  // Why the masses are not listed (the choices could not be read), if so.
  problem: string | null;
  value: string;
  onChange: (key: string) => void;
  // What an empty field means, in the engine's short form ("all masses").
  emptyLabel: string;
  // Its full meaning, the field's tooltip while it is empty.
  emptyTitle?: string;
}

// A typed value the run does not hold, with the masses it does (named by
// mass: a typed value is a mass key), or null.
export function massProblem(value: string, src: ChoiceSource | undefined): string | null {
  const keys = src?.values ?? [];
  if (value.trim() === "" || keys.includes(value.trim())) return null;
  return `the run holds ${massesOf(src, KEY_MODE).map(shownMass).join("; ") || "no mass"}; ${value.trim()} is not one of them`;
}

export function MassPicker({ id, source, problem, value, onChange, emptyLabel, emptyTitle }: MassPickerProps) {
  const listId = useId();
  const errId = useId();
  const mode = useLabelMode().mode;
  if (problem !== null) return <span className="problem">The run's masses could not be listed: {problem}</span>;
  if (source === undefined) return <span className="muted">Listing the run's masses.</span>;
  const masses = massesOf(source, mode);
  if (masses.length === 0) return <span className="muted" data-mass-state="none">{source.why ?? "The run holds no recorded mass."}</span>;
  if (masses.length === 1) {
    const only = masses[0] as { key: string; label: string | null };
    return (
      <span data-mass-state="one" data-mass={only.key}>
        {shownMass(only)} <span className="muted small">the only mass in this run</span>
      </span>
    );
  }
  const bad = massProblem(value, source);
  return (
    <span className="mass-picker" data-mass-state="several">
      <span className="field-inline">
        <input
          id={id}
          className="num"
          list={listId}
          inputMode="decimal"
          autoComplete="off"
          placeholder={emptyLabel}
          title={value === "" ? emptyTitle : undefined}
          value={value}
          aria-invalid={bad !== null}
          aria-describedby={bad !== null ? errId : undefined}
          onChange={(e) => onChange(e.target.value)}
        />
        <span className="unit">Da</span>
      </span>
      <datalist id={listId}>
        {masses.map((m) => (
          <option key={m.key} value={m.key}>
            {`${shownMass(m)}, ${ionsText(m.count)}`}
          </option>
        ))}
      </datalist>
      <span className="muted small mass-list">{masses.map((m) => `${shownMass(m)}: ${ionsText(m.count)}`).join(" · ")}</span>
      {bad !== null && (
        <span id={errId} role="alert" className="field-error small">
          {bad}
        </span>
      )}
    </span>
  );
}
