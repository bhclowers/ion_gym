// Choosing one color (board R22): a row of swatches and a Custom color
// with the browser's color input, as Paths › Color offers them (decided d),
// shared by a legend entry's popover under the views (part B) and the PE
// result's Paths menu (part C). Every color, word and note is the engine's;
// the client keeps which one is chosen.

import { useId, useState, type ReactNode } from "react";
import { useEffectiveMode } from "../state/appearance";
import { useApp } from "../state/context";
import { pickOf, type PickValue } from "../state/electrodePicks";
import { pick } from "../viewport/palette";
import type { PickEntry, PickMeta } from "../viewport/sceneTypes";
import { ToolbarMenu } from "./ToolbarMenu";

export interface Swatch {
  id: string;
  color: string;
  // Words drawn beside the swatch (a named choice), or null (a bare swatch,
  // named in its tooltip).
  text: string | null;
  title: string;
}

// A row of swatches, one of them chosen (radio buttons, arrow keys between
// them as a radio group's).
export function SwatchRow({ swatches, chosen, onPick, labelledBy }: { swatches: Swatch[]; chosen: string | null; onPick: (id: string) => void; labelledBy: string }) {
  return (
    <div role="radiogroup" aria-labelledby={labelledBy} className="paths-swatches">
      {swatches.map((s) =>
        s.text === null ? (
          <button key={s.id} type="button" role="radio" className="paths-swatch" data-swatch={s.id} aria-checked={chosen === s.id} aria-label={s.title} title={s.title} style={{ background: s.color }} onClick={() => onPick(s.id)} />
        ) : (
          <button key={s.id} type="button" role="radio" className="btn field-seg-btn paths-custom" data-swatch={s.id} aria-checked={chosen === s.id} title={s.title} onClick={() => onPick(s.id)}>
            <span aria-hidden="true" className="paths-custom-swatch" style={{ background: s.color }} />
            {s.text}
          </button>
        ),
      )}
    </div>
  );
}

// Custom: the color as typed into the browser's color input, drawn as given
// in every theme; the button chooses it, the input changes and chooses it.
export function CustomColor({ label, chooseLabel, value, chosen, onPick }: { label: string; chooseLabel: string; value: string; chosen: boolean; onPick: (color: string) => void }) {
  return (
    <div className="paths-swatches">
      <button type="button" role="radio" className="btn field-seg-btn paths-custom" data-swatch="custom" aria-checked={chosen} onClick={() => onPick(value)}>
        <span aria-hidden="true" className="paths-custom-swatch" style={{ background: value }} />
        {label} {value}
      </button>
      <input type="color" aria-label={chooseLabel} title={chooseLabel} className="paths-color-input" value={value} onChange={(e) => onPick(e.target.value)} />
    </div>
  );
}

// ---------------------------------------------------------------- legend

// The swatch id of a pick (or, with none, the entry's own slot).
function chosenOf(p: PickValue | null, baseSlot: number | null): string | null {
  if (p === null) return baseSlot === null ? "neutral" : `slot${baseSlot}`;
  if ("slot" in p) return `slot${p.slot}`;
  if ("neutral" in p) return "neutral";
  return "custom";
}

// `stage`: the stage an entry of the whole assembly names (its pick is held
// in that stage's memory, R23 Q5); null for what Show draws.
function EntryColorBody({ choice, entryKey, stage, entry, meta, baseSlot, current, close }: { choice: string; entryKey: string; stage: string | null; entry: PickEntry; meta: PickMeta; baseSlot: number | null; current: string | null; close: () => void }) {
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const held = useApp((s) => pickOf(s.picksOf(stage), choice, entryKey));
  const store = useApp((s) => s.setPick);
  const setPick = (c: string, k: string, p: PickValue | null) => store(c, k, p, stage);
  const w = meta.words;
  const first = pick(meta.palette[0] ?? null, mode) ?? "";
  const [custom, setCustom] = useState(held !== null && "color" in held ? held.color : (current ?? first));
  const paletteId = useId();
  const customId = useId();
  const swatches: Swatch[] = [
    ...meta.palette.map((c) => {
      const col = pick(c, mode) ?? "";
      return { id: `slot${c.slot}`, color: col, text: null, title: `${meta.family} slot ${c.slot}, ${col}` };
    }),
    { id: "neutral", color: pick(meta.neutral, mode) ?? "", text: w.neutral, title: `${w.neutral}, ${pick(meta.neutral, mode) ?? ""}` },
  ];
  const onSwatch = (id: string) => setPick(choice, entryKey, id === "neutral" ? { neutral: true } : { slot: Number(id.slice(4)) });
  const onCustom = (color: string) => {
    setCustom(color);
    setPick(choice, entryKey, { color });
  };
  const chosen = chosenOf(held, baseSlot);
  return (
    <div className="field-pop-body" data-pick-entry={entryKey}>
      <div className="field-pop-head">
        <strong>{entry.pick_title}</strong>
        <span className="muted">{meta.scopes[choice] ?? ""}</span>
        <span className="spacer" />
        <button type="button" className="icon-btn field-pop-close" aria-label={`Close (${w.close})`} title={w.close} onClick={close}>
          ×
        </button>
      </div>
      <div className="field-grid">
        <span id={paletteId} className="field-row-label">
          {w.palette}
        </span>
        <SwatchRow swatches={swatches} chosen={chosen === "custom" ? null : chosen} onPick={onSwatch} labelledBy={paletteId} />
        <span id={customId} className="field-row-label">
          {w.custom}
        </span>
        <CustomColor label={w.custom} chooseLabel={w.choose} value={custom} chosen={chosen === "custom"} onPick={onCustom} />
        <span />
        <span className="paths-note" data-tone={entry.pick_warn ? "warn" : undefined} data-pick-note="">
          {entry.pick_note}
        </span>
      </div>
      <div className="field-pop-foot">
        <button type="button" className="btn" data-action="pick-reset" aria-disabled={!entry.own || undefined} title={entry.own ? undefined : entry.pick_note} onClick={() => entry.own && setPick(choice, entryKey, null)}>
          {w.reset}
        </button>
        <span className="muted">{w.close}</span>
      </div>
    </div>
  );
}

// A legend entry's swatch as a button (board R22, Q8: a ring on hover; the
// entry's own color ringed in the accent) opening the popover that colors
// it: the family's eight in the theme, the neutral, Custom, Reset to the
// palette, and the engine's note on the pick.
export function EntryColorMenu({ choice, entryKey, stage = null, entry, meta, baseSlot, current, swatch }: { choice: string; entryKey: string; stage?: string | null; entry: PickEntry; meta: PickMeta; baseSlot: number | null; current: string | null; swatch: ReactNode }) {
  return (
    <ToolbarMenu
      label={`${entry.pick_title}: ${meta.words.hint}`}
      name={entry.pick_title}
      title={meta.words.hint}
      disabledReason={null}
      on={entry.own}
      face={swatch}
      buttonClass="legend-pick"
      popClass="field-pop paths-pop legend-pick-pop"
    >
      {(close) => <EntryColorBody choice={choice} entryKey={entryKey} stage={stage} entry={entry} meta={meta} baseSlot={baseSlot} current={current} close={close} />}
    </ToolbarMenu>
  );
}
