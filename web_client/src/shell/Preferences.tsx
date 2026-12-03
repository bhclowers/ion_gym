// The Preferences dialog, in four sections. Appearance: the theme (light,
// dark, Electric Bugaloo, follow the system) with a noted theme's failed
// checks in the engine's words, the glow, the plot colors (the engine's palettes, each
// with a light and a dark preview), the path palette, the field scales and
// the electrode neutral of the theme in effect (ColorChoices.tsx), the text
// size, and Plot and view text. Views: where
// the sections and parameters sit, the view
// layout, what the single view shows, per-workspace layout memory, the
// display grid, and Reset layout. Numbers: the precision of readouts, the
// decimal places settings fields show, and how species are named (by mass
// or m/z). General: the settings that are
// none of these (Drawing: paths at the Paths width when the view is still,
// and the most points a view draws wide or cased).
// Changes apply at once and are saved to the active preference profile,
// which the engine keeps on this computer; the profile picker sits above the
// sections (ProfilePicker.tsx). At the foot of the section nav, About ion_gym
// opens the About window over Preferences.

import { useEffect, useId, useState, type CSSProperties, type ReactNode } from "react";
import tokensCss from "../theme/tokens.css?raw";
import type { ChoiceSource } from "../protocol/types";
import { LABEL_MODE_ARG, LABEL_MODE_SOURCE } from "../state/commands";
import { useApp } from "../state/context";
import { useChoices, useLabelMode } from "../state/queries";
import { HelpTip } from "./HelpTip";
import {
  GRID_STYLES,
  GRID_STYLE_LABEL,
  INPUT_DECIMALS,
  INSPECTOR_LABEL,
  INSPECTOR_POSITIONS,
  PLOT_TEXT_SCALE,
  PRECISION_MAX,
  PRECISION_MIN,
  SINGLE_VIEWS,
  SINGLE_VIEW_LABEL,
  TEXT_SCALE,
  THEME_CYCLE,
  THEME_LABEL,
  type Theme,
  VIEW_LAYOUTS,
  VIEW_LAYOUT_LABEL,
  WIDE_PATHS_LIMIT,
  glowDrawn,
  glowOf,
  inputRoundingOf,
  pathRuleOf,
} from "../state/prefs";
import type { PrefsFocus } from "../state/store";
import { CORE_MODES, IMPORTED_MODES, MODE_LABEL, PALETTES, PALETTE_HELP, THEMES_BY_ID, THEME_NOTES, tokenValues, type Mode, type PaletteDef } from "../theme/palettes";
import { Dialog } from "./ui";
import { ABOUT_LABEL, useOpenAbout } from "./AboutDialog";
import { ProfilePicker } from "./ProfilePicker";
import { activeName } from "../state/profiles";
import { ELECTRODE_COLORS_FOCUS, ElectrodeColorChoices, FIELD_SCALES_FOCUS, FieldScaleChoices, PathPaletteChoices } from "./ColorChoices";

function Choice<T extends string>({
  label,
  name,
  value,
  options,
  labels,
  onChange,
  segmented = false,
}: {
  label: string;
  name: string;
  value: T;
  options: readonly T[];
  labels: Record<T, string>;
  onChange: (v: T) => void;
  segmented?: boolean;
}) {
  return (
    <fieldset className={`pref${segmented ? " segmented" : ""}`}>
      <legend>{label}</legend>
      {options.map((o) => (
        <label key={o} className="radio">
          <input type="radio" name={name} value={o} checked={value === o} onChange={() => onChange(o)} /> {labels[o]}
        </label>
      ))}
    </fieldset>
  );
}

// A plot palette in one mode (R3_Palettes): its series as a strip and three
// curves on the plot surface of that mode, every color the engine's (the
// palette's series; the surface and axis from the generated tokens.css).
function PalettePreview({ palette, mode }: { palette: PaletteDef; mode: Mode }) {
  const t = tokenValues(tokensCss, palette, mode);
  const v = (name: string) => t[`--${name}`];
  const series = palette[mode];
  return (
    <figure className="palette-preview" data-preview-mode={mode} style={{ background: v("ig-ui-raised"), borderColor: v("ig-ui-border") }}>
      <div className="pp-strip" aria-hidden="true">
        {series.map((c, i) => (
          <span key={i} style={{ background: c }} />
        ))}
      </div>
      <svg className="pp-plot" viewBox="0 0 220 56" aria-hidden="true">
        <path d="M4 50H216M4 4V50" fill="none" stroke={v("ig-ui-border-strong")} strokeWidth="1" />
        <path d="M6 46C50 44 80 16 214 10" fill="none" stroke={series[0]} strokeWidth="2" />
        <path d="M6 46C50 42 90 32 214 26" fill="none" stroke={series[1]} strokeWidth="2" />
        <path d="M6 46C60 46 100 42 214 40" fill="none" stroke={series[2]} strokeWidth="2" />
      </svg>
      <figcaption style={{ color: v("ig-ui-muted") }}>{MODE_LABEL[mode]}</figcaption>
    </figure>
  );
}

// The glow (board R13 Q3): a viewer option, on until turned off, that draws
// only in Electric Bugaloo (glowDrawn); it changes no value, color or size.
function GlowChoice() {
  const prefs = useApp((s) => s.prefs);
  const setPrefs = useApp((s) => s.setPrefs);
  const on = glowOf(prefs);
  return (
    <fieldset className="pref" data-pref="glow">
      <legend>Glow</legend>
      <label className="radio">
        <input type="checkbox" checked={on} onChange={(e) => setPrefs({ glow: e.target.checked })} /> A soft neon glow on the accent, the focus ring, the
        pipeline squares, the progress bar and the ion paths
      </label>
      <p className="pref-note">
        {MODE_LABEL.bugaloo} only; it never changes a value, a color or a size.
        {on && !glowDrawn(prefs.theme, on) ? ` No effect in the theme in use.` : ""}
      </p>
    </fieldset>
  );
}

// Preferences › Theme (the imported palettes board, Q5): the core themes
// and Follow the system, then the imported ones under their own label,
// each with its project and how many checks it misses (the engine's note);
// one radio group.
function ThemeChoice({ name }: { name: string }) {
  const prefs = useApp((s) => s.prefs);
  const setPrefs = useApp((s) => s.setPrefs);
  // an imported theme's project and misses describe its radio; its name
  // stays its label
  const radio = (t: Theme, extra?: string) => (
    <label key={t} className="radio" data-theme-choice={t}>
      <input
        type="radio"
        name={name}
        value={t}
        checked={prefs.theme === t}
        aria-label={THEME_LABEL[t]}
        aria-describedby={extra !== undefined ? `${name}-${t}-about` : undefined}
        onChange={() => setPrefs({ theme: t })}
      />{" "}
      {THEME_LABEL[t]}
      {extra !== undefined ? (
        <span id={`${name}-${t}-about`} className="muted small">
          {extra}
        </span>
      ) : null}
    </label>
  );
  return (
    <fieldset className="pref">
      <legend>Theme</legend>
      {[...CORE_MODES, "system" as const].map((t) => radio(t))}
      {IMPORTED_MODES.length > 0 ? (
        <>
          <span className="pref-group muted small" data-theme-group="imported">
            More themes, imported and not reviewed: each misses some of the checks the themes above pass or state
          </span>
          {IMPORTED_MODES.map((m) => {
            const note = THEME_NOTES[m];
            const misses = note !== undefined ? `, misses ${note.failed.length} of ${note.checks} checks` : "";
            return radio(m, `${THEMES_BY_ID[m].imported?.project ?? ""}${misses}`);
          })}
        </>
      ) : null}
    </fieldset>
  );
}

function AppearanceSection() {
  const prefs = useApp((s) => s.prefs);
  const setPrefs = useApp((s) => s.setPrefs);
  const base = useId();
  return (
    <>
      <ThemeChoice name={`${base}-theme`} />
      <p className="pref-note">
        The theme button in the top bar steps through {THEME_CYCLE.map((m) => MODE_LABEL[m]).join(", ")}, one click each. “{THEME_LABEL.system}” picks{" "}
        {MODE_LABEL.light} or {MODE_LABEL.dark} as the computer does, never another theme.
      </p>
      {prefs.theme !== "system" && THEME_NOTES[prefs.theme] !== undefined ? (
        <p className="pref-note theme-note" data-theme-note={prefs.theme}>
          {THEME_NOTES[prefs.theme]!.text}
        </p>
      ) : null}
      <GlowChoice />
      <fieldset className="pref plot-colors">
        <legend>Plot colors</legend>
        {PALETTES.map((p, i) => (
          <label key={p.id} className={`palette-card${prefs.palette === p.id ? " chosen" : ""}`} data-palette-card={p.id}>
            <input
              type="radio"
              name={`${base}-palette`}
              value={p.id}
              checked={prefs.palette === p.id}
              aria-labelledby={`${base}-${p.id}-name`}
              aria-describedby={`${base}-${p.id}-blurb`}
              onChange={() => setPrefs({ palette: p.id })}
            />
            <span className="palette-card-text">
              <span className="palette-name" id={`${base}-${p.id}-name`}>
                {p.label}
                {i === 0 ? " (default)" : ""}
              </span>
              <span className="muted small" id={`${base}-${p.id}-blurb`}>
                {p.blurb}
              </span>
            </span>
            <span className="palette-previews">
              <PalettePreview palette={p} mode="light" />
              <PalettePreview palette={p} mode="dark" />
            </span>
          </label>
        ))}
        <p className="pref-note" data-palette-help="">
          {PALETTE_HELP}
        </p>
      </fieldset>
      <PathPaletteChoices />
      <FieldScaleChoices />
      <ElectrodeColorChoices />
      <div className="pref-field">
        <label htmlFor={`${base}-scale`} className="pref-label">
          Text size
        </label>
        <div className="pref-row">
          <span className="text-size-small" aria-hidden="true">
            A
          </span>
          <input
            id={`${base}-scale`}
            type="range"
            min={TEXT_SCALE.min}
            max={TEXT_SCALE.max}
            step={TEXT_SCALE.step}
            value={prefs.textScale}
            aria-valuetext={`${prefs.textScale}%`}
            onChange={(e) => setPrefs({ textScale: Number(e.target.value) })}
          />
          <span className="text-size-large" aria-hidden="true">
            A
          </span>
          <span className="num pref-value">{prefs.textScale}%</span>
          <button
            type="button"
            className="btn"
            data-action="reset-text-size"
            aria-disabled={prefs.textScale === TEXT_SCALE.base || undefined}
            title={prefs.textScale === TEXT_SCALE.base ? `the text is at ${TEXT_SCALE.base}%` : undefined}
            onClick={() => prefs.textScale !== TEXT_SCALE.base && setPrefs({ textScale: TEXT_SCALE.base })}
          >
            Reset to {TEXT_SCALE.base}%
          </button>
        </div>
        <p className="pref-note">
          Scales the interface’s text and controls, {TEXT_SCALE.min} to {TEXT_SCALE.max}%. Ctrl + and Ctrl − change it in {TEXT_SCALE.step}% steps
          from anywhere; Ctrl 0 resets.
        </p>
      </div>
      <PlotTextSize />
    </>
  );
}

// Plot and view text (board R9_Plot_text): the size plots, views and
// Capture draw their text at, its own percent, never multiplied by Text
// size; the range and step are the engine's (font.text_scale).
function PlotTextSize() {
  const value = useApp((s) => s.prefs.plotTextScale);
  const setPrefs = useApp((s) => s.setPrefs);
  const id = useId();
  const atBase = value === PLOT_TEXT_SCALE.base;
  return (
    <div className="pref-field" data-pref="plot-text">
      <label htmlFor={id} className="pref-label">
        Plot and view text
      </label>
      <div className="pref-row">
        <span className="text-size-small" aria-hidden="true">
          A
        </span>
        <input
          id={id}
          type="range"
          min={PLOT_TEXT_SCALE.min}
          max={PLOT_TEXT_SCALE.max}
          step={PLOT_TEXT_SCALE.step}
          value={value}
          aria-valuetext={`${value}%`}
          onChange={(e) => setPrefs({ plotTextScale: Number(e.target.value) })}
        />
        <span className="text-size-large" aria-hidden="true">
          A
        </span>
        <span className="num pref-value">{value}%</span>
        <button
          type="button"
          className="btn"
          data-action="reset-plot-text"
          aria-disabled={atBase || undefined}
          title={atBase ? `the plot and view text is at ${PLOT_TEXT_SCALE.base}%` : undefined}
          onClick={() => !atBase && setPrefs({ plotTextScale: PLOT_TEXT_SCALE.base })}
        >
          Reset to {PLOT_TEXT_SCALE.base}%
        </button>
      </div>
      <p className="pref-note">
        Text in plots, views and Capture (ticks, axis names, labels, captions, legends), {PLOT_TEXT_SCALE.min} to {PLOT_TEXT_SCALE.max}%. Separate
        from Text size above.
      </p>
    </div>
  );
}

function ViewsSection() {
  const prefs = useApp((s) => s.prefs);
  const layout = useApp((s) => s.layout());
  const viewLayout = useApp((s) => s.viewLayout());
  const setPrefs = useApp((s) => s.setPrefs);
  const resetLayout = useApp((s) => s.resetLayout);
  const base = useId();
  const [spacing, setSpacing] = useState(prefs.grid.spacing === "auto" ? "" : String(prefs.grid.spacing));
  const spacingValue = Number(spacing);
  const spacingOk = spacing.trim() !== "" && Number.isFinite(spacingValue) && spacingValue > 0;
  return (
    <>
      <Choice
        label="Sections and parameters"
        name={`${base}-inspector`}
        value={layout.panel}
        options={INSPECTOR_POSITIONS}
        labels={INSPECTOR_LABEL}
        onChange={(inspector) => setPrefs({ inspector })}
      />
      <Choice
        label="View layout"
        name={`${base}-layout`}
        value={viewLayout}
        options={VIEW_LAYOUTS}
        labels={VIEW_LAYOUT_LABEL}
        onChange={(viewLayout) => setPrefs({ viewLayout })}
      />
      <Choice
        label="The single view shows"
        name={`${base}-single`}
        value={prefs.singleView}
        options={SINGLE_VIEWS}
        labels={SINGLE_VIEW_LABEL}
        onChange={(singleView) => setPrefs({ singleView })}
      />
      <fieldset className="pref">
        <legend>Layout memory</legend>
        <label className="radio">
          <input type="checkbox" checked={prefs.perWorkspaceLayout} onChange={(e) => setPrefs({ perWorkspaceLayout: e.target.checked })} /> Each
          workspace remembers its own layout
        </label>
      </fieldset>
      <fieldset className="pref">
        <legend>Display grid</legend>
        {GRID_STYLES.map((g) => (
          <label key={g} className="radio">
            <input type="radio" name={`${base}-grid`} checked={prefs.grid.style === g} onChange={() => setPrefs({ grid: { ...prefs.grid, style: g } })} />{" "}
            {GRID_STYLE_LABEL[g]}
          </label>
        ))}
        <div className="pref-row">
          <label className="radio">
            <input type="radio" name={`${base}-spacing`} checked={prefs.grid.spacing === "auto"} onChange={() => setPrefs({ grid: { ...prefs.grid, spacing: "auto" } })} />{" "}
            Spacing auto (1-2-5 mm steps)
          </label>
          <label className="radio">
            <input
              type="radio"
              name={`${base}-spacing`}
              checked={prefs.grid.spacing !== "auto"}
              onChange={() => spacingOk && setPrefs({ grid: { ...prefs.grid, spacing: spacingValue } })}
            />{" "}
            Fixed
          </label>
          <input
            aria-label="Fixed grid spacing"
            className="num short"
            inputMode="decimal"
            value={spacing}
            aria-invalid={spacing !== "" && !spacingOk}
            onChange={(e) => {
              setSpacing(e.target.value);
              const v = Number(e.target.value);
              if (e.target.value.trim() !== "" && Number.isFinite(v) && v > 0) setPrefs({ grid: { ...prefs.grid, spacing: v } });
            }}
          />
          <span className="unit">mm</span>
        </div>
      </fieldset>
      <div className="form-actions">
        <button type="button" className="btn" data-action="reset-layout" onClick={resetLayout}>
          Reset layout
        </button>
        <span className="muted small">Restores panel sizes, positions and view layouts; the deck, fields and results are not touched.</span>
      </div>
    </>
  );
}

// Where Preferences puts the focus when Plot's or Impact's "Preferences ›
// Numbers" opens it: the mode in effect.
const ION_LABELS_FOCUS = '[data-pref="ion-labels"] input:checked';

// The run's masses as the engine names them in one mode (deck.choices
// masses), the sample beside that choice; why there are none otherwise.
function massSample(src: ChoiceSource | undefined, mode: string): string | null {
  const names = src?.mode_labels?.[mode] ?? [];
  return names.length > 0 ? names.join(" · ") : (src?.why ?? null);
}

// Name species by (board R10_Ion_labels): label_mode's choices, named and
// explained by the engine, each with the run's masses as the engine names
// them in that mode. Every request that names a species sends it.
function IonLabelsChoice() {
  const { mode, arg, choices, names } = useLabelMode();
  const setPrefs = useApp((s) => s.setPrefs);
  const focus = useApp((s) => s.prefsFocus);
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const { sources } = useChoices();
  const base = useId();
  // opened from Plot or Impact: landed here (the dialog took the focus)
  useEffect(() => {
    if (focus === "ion-labels") openPrefsAt(null);
  }, [focus, openPrefsAt]);
  if (arg === undefined) {
    return (
      <p className="problem" data-pref="ion-labels">
        {LABEL_MODE_SOURCE} takes no <code className="arg-name">{LABEL_MODE_ARG}</code>, so the engine names species one way only.
      </p>
    );
  }
  const label = arg["x-label"] ?? LABEL_MODE_ARG;
  return (
    <fieldset className="pref ion-labels" data-pref="ion-labels">
      <legend>
        {label} <HelpTip label={label} text={arg.description ?? null} cost={null} />
      </legend>
      {choices.map((c) => (
        <label key={c} className="radio ion-label-choice" data-mode={c}>
          <input type="radio" name={`${base}-ion-labels`} value={c} checked={mode === c} onChange={() => setPrefs({ ionLabels: c })} />{" "}
          <span className="ion-label-name">{names[c] ?? c}</span> <span className="muted small">{massSample(sources?.["masses"], c)}</span>
        </label>
      ))}
      <p className="pref-note">
        Names each species in every legend, filter, table, title and card: the views, Analyze and Capture. Display only: no number, color, order or filter changes. Readouts whose
        physics depends on m/z (PE surface, Mathieu q) always show both.
      </p>
    </fieldset>
  );
}

// A whole-number preference typed in a field: the text stays as typed; a
// whole number from min to max applies at once, anything else is marked
// and named, and the preference keeps its value until a valid one is typed.
function WholeNumberPref({
  label,
  name,
  value,
  min,
  max,
  unit,
  help,
  disabled = false,
  onChange,
}: {
  label: string;
  // the field's accessible name
  name: string;
  value: number;
  min: number;
  max: number;
  unit?: string;
  help?: ReactNode;
  // shown, not editable (the setting it bounds is off)
  disabled?: boolean;
  onChange: (v: number) => void;
}) {
  const [text, setText] = useState(String(value));
  // decimal digits only: Number() alone also reads "1e3" and "0x10"
  const valid = (t: string) => {
    const v = Number(t);
    return /^\s*\d+\s*$/.test(t) && Number.isInteger(v) && v >= min && v <= max;
  };
  const ok = valid(text);
  return (
    <>
      <label>
        {label}{" "}
        <input
          aria-label={name}
          className="num fit-digits"
          // wide enough for the largest allowed value, at any text size
          style={{ "--digits": String(max).length } as CSSProperties}
          inputMode="numeric"
          value={text}
          disabled={disabled}
          aria-invalid={!ok}
          onChange={(e) => {
            setText(e.target.value);
            if (valid(e.target.value)) onChange(Number(e.target.value));
          }}
        />
        {unit !== undefined && (
          <>
            {" "}
            <span className="unit">{unit}</span>
          </>
        )}
      </label>
      {help}
      {!ok && (
        <span role="alert" className="field-error">
          {" "}
          a whole number from {min.toLocaleString("en-US")} to {max.toLocaleString("en-US")}
        </span>
      )}
    </>
  );
}

const INPUT_DECIMALS_HELP =
  "How many decimal places a settings field shows a deck value to: a ladder member's stepped DC, say, shows as 46.667 rather than 46.666666666666664. A value too small for these places keeps its significant digits instead of reading as 0. Display only: a field is sent only when you edit it, and then as you typed it, so the deck keeps every digit. Kept in the active profile, like the other preferences.";

function NumbersSection() {
  const precision = useApp((s) => s.prefs.precision);
  const decimals = useApp((s) => inputRoundingOf(s.prefs).decimals);
  const setPrefs = useApp((s) => s.setPrefs);
  return (
    <>
      <fieldset className="pref">
        <legend>Number precision</legend>
        <WholeNumberPref
          label="Significant digits in readouts"
          name="Significant digits"
          value={precision}
          min={PRECISION_MIN}
          max={PRECISION_MAX}
          onChange={(v) => setPrefs({ precision: v })}
        />
        <WholeNumberPref
          label="Decimal places in inputs"
          name="Decimal places in inputs"
          value={decimals}
          min={INPUT_DECIMALS.min}
          max={INPUT_DECIMALS.max}
          help={<HelpTip label="Decimal places in inputs" text={INPUT_DECIMALS_HELP} cost={null} />}
          onChange={(v) => setPrefs({ inputDecimals: v })}
        />
      </fieldset>
      <IonLabelsChoice />
    </>
  );
}

// Where Preferences puts the focus when a view's thin-paths or uncased-paths
// note opens it: the most points drawn wide or cased.
const THIN_PATHS_FOCUS = '[data-pref="thin-paths"] input[inputmode="numeric"]';

const WIDE_PATHS_LABEL = "Draw paths at the Paths width when the view is still";
const WIDE_LIMIT_NAME = "Most points drawn wide or haloed";

const WIDE_PATHS_HELP =
  "Off (the default), every view draws each ion path as a 1-pixel line, at rest as well as while it moves, so it redraws fast. On, a still view draws the paths at the Paths width unless it draws more points than the number below: then they stay at 1 pixel and the view's header says so. Either way, with Paths › Halo on, a still view draws a halo under the paths while the metal is filled (or, in the 2-D views, the field is shaded) behind them, up to the same number of points. A picked ion keeps the Paths width either way. Kept in the active profile, like the other preferences.";

const WIDE_LIMIT_HELP =
  "The most points (the run's and a running flight's paths together) a still view draws at the Paths width, or with the halo (Paths › Halo) that keeps the paths apart from filled metal. A still frame of wide or haloed paths costs about the same for each point drawn, however many ions they belong to, so the limit counts points. 0 keeps every run at 1 pixel with no halo. Kept in the active profile, like the other preferences.";

// General (asked for by name): settings that are not appearance, views or
// number formats. Drawing: paths at the Paths width when the view is
// still (off by default), and the most points a view draws so or cased
// (the casing applies with wide paths off, so the number always applies).
function GeneralSection() {
  const wide = useApp((s) => pathRuleOf(s.prefs).wide);
  const limit = useApp((s) => pathRuleOf(s.prefs).limit);
  const setPrefs = useApp((s) => s.setPrefs);
  const focus = useApp((s) => s.prefsFocus);
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  // opened from a view's thin-paths note: landed here (the dialog took the focus)
  useEffect(() => {
    if (focus === "thin-paths") openPrefsAt(null);
  }, [focus, openPrefsAt]);
  return (
    <fieldset className="pref" data-pref="thin-paths">
      <legend>Drawing</legend>
      <div className="pref-row">
        <label className="radio">
          <input type="checkbox" checked={wide} onChange={(e) => setPrefs({ widePaths: e.target.checked })} /> {WIDE_PATHS_LABEL}
        </label>
        <HelpTip label={WIDE_PATHS_LABEL} text={WIDE_PATHS_HELP} cost={null} />
      </div>
      <WholeNumberPref
        label="Up to"
        name={WIDE_LIMIT_NAME}
        value={limit}
        min={WIDE_PATHS_LIMIT.min}
        max={WIDE_PATHS_LIMIT.max}
        unit="points a view"
        help={<HelpTip label={WIDE_LIMIT_NAME} text={WIDE_LIMIT_HELP} cost={null} />}
        onChange={(v) => setPrefs({ widePathsPoints: v })}
      />
    </fieldset>
  );
}

const PREF_SECTIONS = ["Appearance", "Views", "Numbers", "General"] as const;
type PrefSection = (typeof PREF_SECTIONS)[number];

const PREF_BODY: Record<PrefSection, () => ReactNode> = {
  Appearance: () => <AppearanceSection />,
  Views: () => <ViewsSection />,
  Numbers: () => <NumbersSection />,
  General: () => <GeneralSection />,
};

// The section a link opens Preferences at (the Field menu's Change… opens
// it at Appearance, its first).
function landingSection(landing: PrefsFocus | null): PrefSection {
  if (landing === "ion-labels") return "Numbers";
  if (landing === "thin-paths") return "General";
  return "Appearance";
}

const LANDING_FOCUS: Record<PrefsFocus, string> = {
  "field-scales": FIELD_SCALES_FOCUS,
  "ion-labels": ION_LABELS_FOCUS,
  "thin-paths": THIN_PATHS_FOCUS,
  "electrode-colors": ELECTRODE_COLORS_FOCUS,
};

// About ion_gym at the foot of the section nav, apart from the sections: it
// opens the About window over Preferences, which keeps its section and
// scroll and takes the focus back on this button when About closes (board
// R25 Q1).
function AboutButton() {
  const { reason, open } = useOpenAbout();
  return (
    <button
      type="button"
      className="btn prefs-about"
      data-command="session.about"
      aria-disabled={reason !== null || undefined}
      title={reason ?? undefined}
      onClick={() => {
        if (reason === null) open();
      }}
    >
      {ABOUT_LABEL}
    </button>
  );
}

export function Preferences() {
  const open = useApp((s) => s.open.prefs);
  return open ? <PreferencesDialog /> : null;
}

function PreferencesDialog() {
  const setOpen = useApp((s) => s.setOpen);
  // Opened from a link (the Field menu's Change…, Plot's and Impact's
  // Preferences › Numbers, the 3-D view's thin-paths note): where the focus
  // lands.
  const [landing] = useState(useApp((s) => s.prefsFocus));
  const [section, setSection] = useState<PrefSection>(landingSection(landing));
  const profile = useApp((s) => (s.profiles === null || s.profiles.problem !== null ? null : activeName(s.profiles)));
  const close = () => setOpen("prefs", false);
  return (
    <Dialog
      title="Preferences"
      onClose={close}
      className="prefs-dialog"
      initialFocus={landing === null ? undefined : LANDING_FOCUS[landing]}
      footer={
        <>
          <span className="muted small">
            {profile !== null ? `Changes apply at once and are saved to the profile ${profile}.` : "Changes apply at once, to this page only: no profile is in use."}
          </span>
          <span className="spacer" />
          <button type="button" className="btn" data-action="close-prefs" onClick={close}>
            Done
          </button>
        </>
      }
    >
      <ProfilePicker />
      <div className="prefs-layout">
        <nav className="prefs-nav" aria-label="Preference sections">
          {PREF_SECTIONS.map((s) => (
            <button key={s} type="button" className="section-item" aria-current={s === section ? "page" : undefined} onClick={() => setSection(s)}>
              {s}
            </button>
          ))}
          <AboutButton />
        </nav>
        <section className="prefs-body" aria-label={section}>
          {PREF_BODY[section]()}
        </section>
      </div>
    </Dialog>
  );
}
