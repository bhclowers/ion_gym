// Preferences › Appearance rows of board R7_Palettes, each coloring only its
// own marks: the Path palette ("Same as plot palette" by default, or one of
// the plot palettes) and the Field scales (Magnitude: |E| and the PE
// surface; Signed: the potential and E axial), each choice shown in its
// light and its dark version, and after Magnitude the PE surface's look in
// Light (Topo or the Magnitude scale); and Electrode colors: the DC voltage
// scale and the electrode fills, then board R22's Electrode neutral. Every
// label, note and color is the engine's (the generated
// fieldColors.json and the palette registry); a choice is kept in the
// preferences, and only the Electrode colors ask the engine again (the
// views' colors are its).

import { Fragment, useEffect, useId, useRef, useState } from "react";
import { useEffectiveMode } from "../state/appearance";
import {
  NEUTRALS,
  PATH_PALETTES,
  PE_SHEET,
  SCALES,
  SCALE_KINDS,
  SCHEMES,
  SCHEME_KINDS,
  SURFACE,
  isNeutralRecord,
  isSchemeRecord,
  neutralChoiceOf,
  pathPalette,
  peSurfaceChoiceOf,
  schemeChoiceOf,
  splitImported,
  type ColorChoices,
  type ScaleChoice,
  type ScaleKind,
  type SchemeKind,
  type SchemeLook,
  type SchemeRow,
} from "../state/colorChoices";
import { useApp } from "../state/context";
import { MODE_LABEL, PALETTES, type Mode } from "../theme/palettes";
import { useColorChoices } from "./FieldLayer";
import { HelpTip } from "./HelpTip";

const SWATCHES = 6;

function Strip({ colors, mode, follows }: { colors: string[]; mode: Mode; follows: boolean }) {
  return (
    <span className="cc-strip" data-cc-mode={mode} data-follows={follows || undefined} aria-hidden="true" style={{ background: SURFACE[mode] }}>
      {colors.slice(0, SWATCHES).map((c, i) => (
        <span key={i} style={{ background: c }} />
      ))}
    </span>
  );
}

function Bar({ stops, label }: { stops: string[]; label: string }) {
  const id = useId().replace(/:/g, "");
  return (
    <svg className="cc-bar" width={84} height={10} role="img" aria-label={label}>
      <defs>
        <linearGradient id={`c${id}`}>
          {stops.map((c, i) => (
            <stop key={i} offset={(i / Math.max(1, stops.length - 1)).toFixed(3)} stopColor={c} />
          ))}
        </linearGradient>
      </defs>
      <rect width={84} height={10} fill={`url(#c${id})`} />
    </svg>
  );
}

// The colors a path palette choice draws with, in both modes: "Same as plot
// palette" shows the plot palette it follows now.
function pathColorsOf(id: string, choices: ColorChoices): { light: string[]; dark: string[] } {
  const c = { ...choices, pathPalette: id };
  return { light: pathPalette("light", c), dark: pathPalette("dark", c) };
}

export function PathPaletteChoices() {
  const choices = useColorChoices();
  const setPrefs = useApp((s) => s.setPrefs);
  const base = useId();
  const plotLabel = PALETTES.find((p) => p.id === choices.plotPalette)?.label ?? choices.plotPalette;
  return (
    <fieldset className="pref color-choice" data-pref="path-palette">
      <legend>{PATH_PALETTES.label}</legend>
      {PATH_PALETTES.choices.map((p) => {
        const on = choices.pathPalette === p.id;
        const cols = pathColorsOf(p.id, choices);
        const isDefault = p.id === PATH_PALETTES.default;
        return (
          <label key={p.id} className={`cc-row${on ? " chosen" : ""}`} data-path-palette={p.id}>
            <input type="radio" name={`${base}-path`} value={p.id} checked={on} aria-labelledby={`${base}-${p.id}`} aria-describedby={`${base}-${p.id}-sub`} onChange={() => setPrefs({ pathPalette: p.id })} />
            <span className="cc-name">
              <span id={`${base}-${p.id}`}>{p.label}</span>
              <span className="muted small" id={`${base}-${p.id}-sub`}>
                {p.same ? `${isDefault ? "(default) · " : ""}now ${plotLabel}` : isDefault ? "(default)" : ""}
              </span>
            </span>
            <Strip colors={cols.light} mode="light" follows={p.same} />
            <Strip colors={cols.dark} mode="dark" follows={p.same} />
          </label>
        );
      })}
      <p className="pref-note">{PATH_PALETTES.help}</p>
    </fieldset>
  );
}

// The label over a menu's imported choices (the imported palettes board):
// shipped unreviewed, from the projects named (the engine's words).
function ImportedLabel({ projects }: { projects: string[] }) {
  const names = Array.from(new Set(projects));
  return (
    <span className="pref-group muted small" data-choice-group="imported">
      More, imported and not reviewed ({names.join("; ")})
    </span>
  );
}

function ScaleRows({ kind, chosen, name }: { kind: ScaleKind; chosen: string; name: string }) {
  const setPrefs = useApp((s) => s.setPrefs);
  const info = SCALES[kind];
  const groupId = useId();
  const pick = (c: ScaleChoice) => setPrefs(kind === "magnitude" ? { magnitudeScale: c.id } : { signedScale: c.id });
  const split = splitImported(info.choices);
  const row = (c: ScaleChoice) => {
    const on = chosen === c.id;
    return (
      <label key={c.id} className={`cc-row${on ? " chosen" : ""}`} data-scale-choice={c.id} title={info.help}>
        <input type="radio" name={name} value={c.id} checked={on} aria-labelledby={`${name}-${c.id}`} onChange={() => pick(c)} />
        <span className="cc-name">
          <span id={`${name}-${c.id}`}>{c.label}</span>
          <span className="muted small">
            {c.id === info.default ? "(default) · " : ""}
            {c.note ?? ""}
          </span>
        </span>
        <Bar stops={c.light} label={`${c.label}, light: ${c.light[0] ?? ""} to ${c.light[c.light.length - 1] ?? ""}`} />
        <Bar stops={c.dark} label={`${c.label}, dark: ${c.dark[0] ?? ""} to ${c.dark[c.dark.length - 1] ?? ""}`} />
      </label>
    );
  };
  return (
    <div className="cc-kind" data-scale-kind={kind}>
      <span id={groupId} className="cc-kind-label">
        <strong>{info.label}</strong> · {info.applies}
      </span>
      <div role="radiogroup" aria-labelledby={groupId} className="cc-rows">
        {split.core.map(row)}
        {split.imported.length > 0 ? <ImportedLabel projects={split.imported.map((c) => c.imported!.project)} /> : null}
        {split.imported.map(row)}
      </div>
    </div>
  );
}

// The PE surface's look where the theme's look is topo (Light): Topo or the
// Magnitude scale, the engine's words (scales.choices.pe_surface), its help
// in the tooltip. Kept in the preferences; sends no request.
function PeSurfaceChoice() {
  const chosen = useApp((s) => peSurfaceChoiceOf(s.prefs));
  const setPrefs = useApp((s) => s.setPrefs);
  const name = useId();
  const c = PE_SHEET.choice;
  return (
    <fieldset className="pref segmented cc-pe-surface" data-pref="pe-surface" title={c.help}>
      <legend>{c.label}</legend>
      {c.choices.map((x) => (
        <label key={x.id} className="radio" data-pe-surface={x.id}>
          <input type="radio" name={name} value={x.id} checked={chosen === x.id} onChange={() => setPrefs({ peSurface: x.id })} /> {x.label}
        </label>
      ))}
    </fieldset>
  );
}

// Electrode neutral (board R22 part A): the color of an electrode at 0 V
// under DC voltage and of one in no group under a drive choice, chosen per
// theme among the engine's checked choices for the theme in effect (each
// with its name and color, the DC scale through it in the tooltip), the
// chosen one's note under the row; in a theme that offers no choice the
// row is disabled with the engine's reason. Kept in the preferences, each
// theme its own; it changes engine colors, so the views ask view.scene
// again.
export function ElectrodeNeutralChoice() {
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const prefs = useApp((s) => s.prefs);
  const setPrefs = useApp((s) => s.setPrefs);
  const name = useId();
  const m = NEUTRALS.modes[mode];
  const label = `${NEUTRALS.label} (${MODE_LABEL[mode]})`;
  if (m === undefined || !m.enabled) {
    return (
      <fieldset className="pref color-choice" data-pref="electrode-neutral" aria-disabled="true" title={NEUTRALS.help}>
        <legend>{label}</legend>
        <p className="pref-note" data-neutral-reason="">
          {m?.reason ?? `${MODE_LABEL[mode]}: no electrode neutral is offered`}
        </p>
      </fieldset>
    );
  }
  const chosen = neutralChoiceOf(prefs, mode);
  const note = m.choices.find((c) => c.id === chosen)?.note ?? "";
  const pickOne = (id: string) => {
    const held = isNeutralRecord(prefs.electrodeNeutral) ? prefs.electrodeNeutral : {};
    setPrefs({ electrodeNeutral: { ...held, [mode]: id } });
  };
  return (
    <fieldset className="pref color-choice" data-pref="electrode-neutral">
      <legend>
        {label} <HelpTip label={NEUTRALS.label} text={NEUTRALS.help} cost={null} />
      </legend>
      <div role="radiogroup" aria-label={label} className="paths-swatches">
        {m.choices.map((c) => (
          <label key={c.id} className={`cc-neutral${chosen === c.id ? " chosen" : ""}`} data-neutral={c.id} title={`${c.hex} · DC scale ${c.stops[0] ?? ""} to ${c.hex} to ${c.stops.at(-1) ?? ""}`}>
            <input type="radio" name={name} value={c.id} checked={chosen === c.id} onChange={() => pickOne(c.id)} />
            <span aria-hidden="true" className="cc-neutral-swatch" style={{ background: c.hex }} />
            {c.label}
            {c.id === m.default ? " (default)" : ""}
          </label>
        ))}
      </div>
      <p className="pref-note" data-neutral-note="">
        {note}
      </p>
    </fieldset>
  );
}

// One scheme's chip: its strip in the theme in effect through the neutral in
// force (a DC scale as a bar, a fill set as its swatches, the neutral past
// its last color), its name ("(default)" on the default), its library, and
// ⚠ where the engine warns; the engine's note in its tooltip.
function SchemeChip({ kind, choice, look, on, isDefault, name, pick }: { kind: SchemeKind; choice: SchemeRow["choices"][number]; look: SchemeLook | undefined; on: boolean; isDefault: boolean; name: string; pick: () => void }) {
  const strip = look?.strip ?? [];
  return (
    <label className={`cc-scheme${on ? " chosen" : ""}`} data-scheme={choice.id} title={look?.text}>
      <input type="radio" name={name} value={choice.id} checked={on} onChange={pick} />
      {kind === "dc" ? (
        <Bar stops={strip} label={`${choice.name}: ${strip[0] ?? ""} to ${strip[strip.length - 1] ?? ""}`} />
      ) : (
        <span className="cc-scheme-swatches" aria-hidden="true">
          {strip.map((c, i) => (
            <span key={i} style={{ background: c }} />
          ))}
        </span>
      )}
      <span className="cc-scheme-name">
        {choice.label}
        {isDefault ? " (default)" : ""}
      </span>
      <span className="muted small">{choice.library}</span>
      {look?.warn === true && (
        <span className="cc-scheme-warn" data-scheme-warn="" role="img" aria-label="warning: see the note">
          ⚠
        </span>
      )}
    </label>
  );
}

// One row of Electrode colors (the DC voltage scale, or the electrode
// fills): the engine's choices for the theme in effect through the neutral
// in force, the chosen one's note under the row (warn-toned where the
// engine warns), the help in a "?" tip; in a theme that offers no choice
// the row is disabled with the engine's reason.
function SchemeRowChoice({ kind, mode }: { kind: SchemeKind; mode: Mode }) {
  const prefs = useApp((s) => s.prefs);
  const setPrefs = useApp((s) => s.setPrefs);
  const name = useId();
  const labelId = useId();
  const row = SCHEMES.rows[kind];
  const menu = SCHEMES.modes[mode];
  if (menu === undefined || !menu.enabled) {
    return (
      <div className="cc-kind" data-scheme-kind={kind} aria-disabled="true">
        <span className="cc-kind-label">
          <strong>{row.label}</strong>
        </span>
        <p className="pref-note" data-scheme-reason="">
          {menu?.reason ?? `${MODE_LABEL[mode]}: no electrode colors are offered`}
        </p>
      </div>
    );
  }
  const neutral = neutralChoiceOf(prefs, mode) ?? NEUTRALS.modes[mode]?.default ?? "";
  const lookOf = (id: string): SchemeLook | undefined => menu[kind][id]?.[neutral];
  const chosen = schemeChoiceOf(prefs, kind);
  const note = lookOf(chosen);
  const pick = (id: string) => {
    const held = isSchemeRecord(prefs.electrodeScheme) ? prefs.electrodeScheme : {};
    setPrefs({ electrodeScheme: { ...held, [kind]: id } });
  };
  const split = splitImported(row.choices);
  const chip = (c: SchemeRow["choices"][number]) => (
    <SchemeChip key={c.id} kind={kind} choice={c} look={lookOf(c.id)} on={chosen === c.id} isDefault={c.id === row.default} name={name} pick={() => pick(c.id)} />
  );
  return (
    <div className="cc-kind" data-scheme-kind={kind}>
      <span id={labelId} className="cc-kind-label">
        <strong>{row.label}</strong> <HelpTip label={row.label} text={row.help} cost={null} />
      </span>
      <div role="radiogroup" aria-labelledby={labelId} className="cc-schemes">
        {split.core.map(chip)}
        {split.imported.length > 0 ? <ImportedLabel projects={split.imported.map((c) => c.imported!.project)} /> : null}
        {split.imported.map(chip)}
      </div>
      <p className={`pref-note${note?.warn === true ? " note-warn" : ""}`} data-scheme-note={kind}>
        {note?.text ?? ""}
      </p>
    </div>
  );
}

// Where Preferences puts the focus when the Colors menu's Preferences link
// opens it: the chosen DC voltage scale.
export const ELECTRODE_COLORS_FOCUS = '[data-pref="electrode-colors"] [data-scheme-kind="dc"] input:checked';

// Electrode colors (Preferences › Appearance): the DC voltage scale and the
// electrode fills, two rows chosen apart, one choice for every theme that
// offers them (each theme draws its own version), then the Electrode
// neutral, per theme. Every word, strip and note is the engine's (the
// generated fieldColors.json). Kept in the preferences, never in the deck;
// the views ask view.scene again (the views' colors are the engine's).
// Opened from the Colors menu's link, it is scrolled to and marked.
export function ElectrodeColorChoices() {
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const focus = useApp((s) => s.prefsFocus);
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const ref = useRef<HTMLFieldSetElement>(null);
  const [flash, setFlash] = useState(false);
  useEffect(() => {
    if (focus !== "electrode-colors") return;
    ref.current?.scrollIntoView?.({ block: "nearest" });
    setFlash(true);
    openPrefsAt(null);
  }, [focus, openPrefsAt]);
  return (
    <fieldset ref={ref} className="pref color-choice electrode-colors" data-pref="electrode-colors" data-flash={flash || undefined}>
      <legend>
        {SCHEMES.label} <span className="muted small">{SCHEMES.scope}</span>
      </legend>
      {SCHEME_KINDS.map((kind) => (
        <SchemeRowChoice key={kind} kind={kind} mode={mode} />
      ))}
      <ElectrodeNeutralChoice />
    </fieldset>
  );
}

// Where Preferences puts the focus when the Field menu's Change… opens it:
// the chosen magnitude scale.
export const FIELD_SCALES_FOCUS = '[data-pref="field-scales"] input:checked';

// The field scales; Preferences opened from the Field menu's Change… lands
// here, scrolled to and marked.
export function FieldScaleChoices() {
  const choices = useColorChoices();
  const focus = useApp((s) => s.prefsFocus);
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const base = useId();
  const ref = useRef<HTMLFieldSetElement>(null);
  const [flash, setFlash] = useState(false);
  useEffect(() => {
    if (focus !== "field-scales") return;
    ref.current?.scrollIntoView?.({ block: "nearest" });
    setFlash(true);
    openPrefsAt(null);
  }, [focus, openPrefsAt]);
  return (
    <fieldset ref={ref} className="pref color-choice field-scales" data-pref="field-scales" data-flash={flash || undefined}>
      <legend>Field scales</legend>
      {SCALE_KINDS.map((kind) => (
        <Fragment key={kind}>
          <ScaleRows kind={kind} chosen={choices[kind]} name={`${base}-${kind}`} />
          {kind === "magnitude" && <PeSurfaceChoice />}
        </Fragment>
      ))}
      <p className="pref-note">The colors of shading and contours. Showing them, and the shading’s opacity, are in the Field menu.</p>
    </fieldset>
  );
}
