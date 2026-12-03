// The selected deck item's properties, each with the unit the schema of the
// command that sets it declares.

import { useMemo } from "react";
import { fieldUnit } from "../../state/commands";
import { useApp } from "../../state/context";
import { propertiesOf, type Selection } from "../../state/deck";
import { Readout, Scalar } from "../Readout";

export const SELECTION_TITLE: Record<Selection["kind"], string> = {
  instrument: "Instrument",
  electrode: "Electrode",
  rf_group: "RF drive group",
  dc_group: "DC ladder",
  source: "Ion source",
  station: "Station",
  run: "Run",
};

export function Properties({ selection }: { selection: Selection | null }) {
  const deck = useApp((s) => s.deck);
  const state = useApp((s) => s.state);
  const precision = useApp((s) => s.prefs.precision);
  const command = useApp((s) => s.command);
  const props = useMemo(
    () => (selection === null ? null : propertiesOf(selection, deck, state?.runs ?? [], state?.active ?? null)),
    [selection, deck, state],
  );
  if (selection === null) return <p className="muted">Nothing selected.</p>;
  const name = "name" in selection ? selection.name : null;
  if (props === null) {
    return (
      <p className="problem">
        {SELECTION_TITLE[selection.kind]} {name !== null ? `"${name}" ` : ""}is not in the deck data the engine returned.
      </p>
    );
  }
  return (
    <dl className="readout props" aria-label="Selection properties">
      {Object.entries(props).map(([k, v]) => {
        const unit = fieldUnit(selection.kind, k, command);
        const simple = v === null || typeof v !== "object";
        return (
          <div key={k} className="readout-row" data-prop={k}>
            <dt>{k}</dt>
            <dd>{simple ? <Scalar value={v} unit={unit} precision={precision} /> : <Readout value={v} precision={precision} name={k} />}</dd>
          </div>
        );
      })}
    </dl>
  );
}
