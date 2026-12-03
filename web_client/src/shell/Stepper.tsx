// The one stepper of the view toolbar's menus (Paths, Metal, Field): − and +
// walk a list of steps the engine gives (the theme tokens, view.field's
// menu), with the value between them. Its range, the first step to the last,
// is stated on the stepper; an end button is disabled at its end and says
// so; a stepper disabled as a whole states why and does not act.

import { stepAlong } from "../state/fieldLayer";

export function Stepper({
  name,
  format,
  less,
  more,
  steps,
  value,
  onStep,
  disabledReason = null,
}: {
  name: string;
  // The value as the stepper shows it (its unit included); also the range's ends.
  format: (v: number) => string;
  less: string;
  more: string;
  steps: readonly number[];
  value: number;
  onStep: (v: number) => void;
  // Why the stepper does not apply now, or null.
  disabledReason?: string | null;
}) {
  const off = disabledReason !== null;
  const down = stepAlong(steps, value, -1);
  const up = stepAlong(steps, value, 1);
  const first = steps[0];
  const last = steps[steps.length - 1];
  const range = first === undefined || last === undefined ? null : `from ${format(first)} to ${format(last)}`;
  const endWhy = (end: "smallest" | "largest") => `${name} is at its ${end} step${range !== null ? `; the steps run ${range}` : ""}`;
  const button = (sign: string, label: string, to: number, end: "smallest" | "largest") => {
    const atEnd = to === value;
    return (
      <button type="button" aria-label={label} title={off ? disabledReason : atEnd ? endWhy(end) : label} aria-disabled={off || atEnd || undefined} onClick={() => !off && !atEnd && onStep(to)}>
        {sign}
      </button>
    );
  };
  return (
    <div role="group" aria-label={name} aria-disabled={off || undefined} title={off ? disabledReason : range !== null ? `${name}: ${range}` : undefined} className="field-stepper">
      {button("−", less, down, "smallest")}
      <span aria-live="polite" className="num">
        {format(value)}
      </span>
      {button("+", more, up, "largest")}
    </div>
  );
}
