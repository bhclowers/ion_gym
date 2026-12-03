// The View's field layer controls and words (board R5, field layers; boards
// R7 Dark field and R7 Palettes): the Field menu in the view toolbar
// (Shading and Contours each switched on or off, the opacity and the line
// count, one quantity, the scale's name with a link to Preferences), the
// Show group's one-click Shading and Contours and the S and C keys, the
// stepper that moves a section's cut one node, the legend's scale, the
// banner after a drive change, and Export cuts (CSV), a download of
// view.field's CSV of the drawn cuts. Every choice, label, unit, number, color
// and reason is the engine's (view.scene's field_layer, view.field's
// answer, the registry's argument labels, the generated fieldColors.json);
// the client keeps which choice is made and frames the states apart.

import { useId, useMemo, useState } from "react";
import { formatNumber } from "../format";
import { useEffectiveMode } from "../state/appearance";
import { FIELD_CONTROLS, colorChoicesOf, opacityNote, scaleChoice, type ColorChoices, type ScaleKind } from "../state/colorChoices";
import { useApp } from "../state/context";
import { fieldOff, steppedCut, type FieldSettings } from "../state/fieldLayer";
import { downloadReason, useDownloadsRefused } from "../state/files";
import { isJobRunning } from "../state/store";
import { withoutDefaults, type FieldEntry } from "../state/viewData";
import { MODE_LABEL, type Mode } from "../theme/palettes";
import type { FieldData, FieldMenu, ViewCut } from "../viewport/sceneTypes";
import { CmdButton } from "./CmdButton";
import { askLocal, produceBytes, savePickerFound, ToComputerLine, useToComputer } from "./panels/FilesObjects";
import { Stepper } from "./Stepper";
import { ToolbarMenu } from "./ToolbarMenu";

export const FIELD_COMMAND = "view.field";

// What the layer shows as things stand.
export interface FieldShown {
  settings: FieldSettings | null;
  menu: FieldMenu | null;
  // The answer to draw (null: nothing drawn: off, reading, refused, failed).
  data: FieldData | null;
  // Drawn: an answer that is not a zero field.
  drawn: boolean;
  loading: boolean;
  stale: boolean;
  // The legend row's words when nothing is drawn (null: off, or drawn).
  message: { text: string; tone: "muted" | "info" | "refused" } | null;
}

function quantityLabel(menu: FieldMenu | null, id: string): string {
  return menu?.quantities.find((q) => q.id === id)?.label ?? id;
}

// The kind of scale a quantity is drawn on, as the engine's menu says.
function quantityKind(menu: FieldMenu | null, id: string): ScaleKind | null {
  return menu?.quantities.find((q) => q.id === id)?.kind ?? null;
}

export function fieldShownOf(settings: FieldSettings | null, menu: FieldMenu | null, entry: FieldEntry | null): FieldShown {
  const none: FieldShown = { settings, menu, data: null, drawn: false, loading: false, stale: false, message: null };
  if (settings === null || fieldOff(settings) || entry === null) return none;
  const label = quantityLabel(menu, settings.quantity);
  if (entry.status === "loading") return { ...none, loading: true, message: { text: `${label}: loading the cuts from ${FIELD_COMMAND}…`, tone: "muted" } };
  if (entry.status === "error") {
    const text = entry.refused ? (entry.problem ?? `${FIELD_COMMAND} gave no reason`) : `The field layer could not be read: ${entry.problem ?? ""}`;
    return { ...none, message: { text, tone: entry.refused ? "muted" : "refused" } };
  }
  const data = entry.field;
  if (data === null) return none;
  const stale = data.staleness.stale;
  if (data.zero) return { ...none, data, stale, message: { text: data.zero_reason ?? "", tone: "info" } };
  return { ...none, data, drawn: true, stale };
}

// The viewer's color choices (Preferences), held steady between renders.
export function useColorChoices(): ColorChoices {
  const palette = useApp((s) => s.prefs.palette);
  const pathPalette = useApp((s) => s.prefs.pathPalette);
  const magnitudeScale = useApp((s) => s.prefs.magnitudeScale);
  const signedScale = useApp((s) => s.prefs.signedScale);
  return useMemo(() => colorChoicesOf({ palette, pathPalette, magnitudeScale, signedScale }), [palette, pathPalette, magnitudeScale, signedScale]);
}

// The stops the field is drawn in: the viewer's choice of the kind of
// scale view.field names, in the theme's mode.
export function stopsOf(data: FieldData, mode: Mode, choices: ColorChoices): string[] {
  return scaleChoice(data.scale.kind, choices)[mode];
}

// The S and C keys: Shading and Contours on or off in this workspace.
// True when the key was one of them.
export function fieldToggleKey(key: string, settings: FieldSettings | null, set: (patch: Partial<FieldSettings>) => void): boolean {
  if (settings === null) return false;
  const k = key.toUpperCase();
  if (k === FIELD_CONTROLS.shading.key) set({ shading: !settings.shading });
  else if (k === FIELD_CONTROLS.contours.key) set({ contours: !settings.contours });
  else return false;
  return true;
}

// ---------------------------------------------------------------- menu

function Segmented({ label, choices, value, disabledReason, onPick }: { label: string; choices: { id: string; label: string; help: string }[]; value: string; disabledReason: string | null; onPick: (id: string) => void }) {
  const id = useId();
  return (
    <>
      <span id={id} className="field-row-label">
        {label}
      </span>
      <div role="radiogroup" aria-labelledby={id} className="field-seg">
        {choices.map((c) => (
          <button
            key={c.id}
            type="button"
            role="radio"
            className="btn field-seg-btn"
            data-choice={c.id}
            aria-checked={c.id === value}
            aria-disabled={disabledReason !== null || undefined}
            title={disabledReason ?? c.help}
            onClick={() => {
              if (disabledReason === null) onPick(c.id);
            }}
          >
            {c.label}
          </button>
        ))}
      </div>
    </>
  );
}

// An On/Off switch, first in its row (the row's label names it).
function Switch({ on, labelledBy, title, onToggle }: { on: boolean; labelledBy: string; title: string; onToggle: () => void }) {
  return (
    <button type="button" role="switch" className="field-switch" aria-checked={on} aria-labelledby={labelledBy} title={title} onClick={onToggle}>
      <span className="field-switch-track" aria-hidden="true">
        <span className="field-switch-knob" />
      </span>
      {on ? "On" : "Off"}
    </button>
  );
}

// A scale's stops as a small bar.
function ScaleSwatch({ stops, label }: { stops: string[]; label: string }) {
  const id = useId().replace(/:/g, "");
  return (
    <svg className="scale-swatch" width={80} height={10} role="img" aria-label={label}>
      <defs>
        <linearGradient id={`s${id}`}>
          {stops.map((c, i) => (
            <stop key={i} offset={(i / Math.max(1, stops.length - 1)).toFixed(3)} stopColor={c} />
          ))}
        </linearGradient>
      </defs>
      <rect width={80} height={10} fill={`url(#s${id})`} />
    </svg>
  );
}

// A view.field argument's label, as the registry gives it.
function argLabel(schema: Record<string, { "x-label"?: string }> | undefined, arg: string): string {
  return schema?.[arg]?.["x-label"] ?? arg;
}

function MenuBody({ shown, close, downloads }: { shown: FieldShown; close: () => void; downloads: string | null }) {
  const set = useApp((s) => s.setViewField);
  const info = useApp((s) => s.command(FIELD_COMMAND));
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const choices = useColorChoices();
  const ids = { shading: useId(), contours: useId() };
  const settings = shown.settings!;
  const menu = shown.menu!;
  const props = info?.schema.properties as Record<string, { "x-label"?: string }> | undefined;
  const off = fieldOff(settings);
  const offWhy = off ? FIELD_CONTROLS.off.help : null;
  const data = shown.data;
  const sh = FIELD_CONTROLS.shading;
  const ct = FIELD_CONTROLS.contours;
  const lines = settings.lines;
  const unit = data?.quantity.unit ?? "";
  const linesNote = !settings.contours ? "" : data !== null && !data.zero ? `asked; ${data.lines.drawn} drawn${data.lines.step !== null ? `, every ${formatNumber(data.lines.step, 6)} ${unit}` : ""}` : "asked";
  const inkNote = settings.contours ? (settings.shading ? ct.ink_note.ink : ct.ink_note.scale) : "";
  const kind = quantityKind(menu, settings.quantity);
  const scale = kind === null ? null : scaleChoice(kind, choices);
  const note = kind === null ? null : opacityNote(kind, settings.opacity, choices, mode);
  return (
    <div className="field-pop-body">
      <div className="field-pop-head">
        <strong>Field</strong>
        <span className="muted">every view in this workspace · not saved in the deck</span>
        <span className="spacer" />
        <button type="button" className="icon-btn field-pop-close" aria-label="Close the field layer settings (Esc)" title="Close (Esc)" onClick={close}>
          ×
        </button>
      </div>
      <div className="field-grid">
        <span id={ids.shading} className="field-row-label field-row-strong">
          {sh.label}
        </span>
        <div className="field-row">
          <Switch on={settings.shading} labelledBy={ids.shading} title={`${sh.help} (${sh.key})`} onToggle={() => set({ shading: !settings.shading })} />
          <span className="muted">{sh.opacity.label}</span>
          <Stepper
            name={`${sh.label} ${sh.opacity.label.toLowerCase()}`}
            format={(v) => v.toFixed(2)}
            less="Less opaque"
            more="More opaque"
            steps={sh.opacity.steps}
            value={settings.opacity}
            disabledReason={settings.shading ? null : sh.off_note}
            onStep={(opacity) => set({ opacity })}
          />
        </div>
        {note !== null && (
          <>
            <span />
            <div role="status" className="field-op-note" data-warn={note.warn || undefined} data-dim={!settings.shading || undefined}>
              {settings.shading ? note.text : `${sh.off_note} ${note.text}`}
            </div>
          </>
        )}
        <span id={ids.contours} className="field-row-label field-row-strong">
          {ct.label}
        </span>
        <div className="field-row">
          <Switch on={settings.contours} labelledBy={ids.contours} title={`${ct.help} (${ct.key})`} onToggle={() => set({ contours: !settings.contours })} />
          <span className="muted">{ct.lines.label}</span>
          <Stepper
            name={argLabel(props, "lines")}
            format={String}
            less="Fewer contour lines"
            more="More contour lines"
            steps={menu.line_steps}
            value={lines}
            disabledReason={settings.contours ? null : ct.help}
            onStep={(n) => set({ lines: n })}
          />
          <span className="muted" data-lines-note="">
            {linesNote}
          </span>
          <span className="muted" data-ink-note="">
            {inkNote}
          </span>
        </div>
        <Segmented label={argLabel(props, "quantity")} choices={menu.quantities} value={settings.quantity} disabledReason={null} onPick={(quantity) => set({ quantity })} />
        <span className="field-row-label">Scale</span>
        <div className="field-row" data-scale-row="">
          {scale !== null && <ScaleSwatch stops={scale[mode]} label={`${scale.label}, ${MODE_LABEL[mode]} version`} />}
          <strong data-scale-name="">{scale?.label ?? ""}</strong>
          <span className="muted">Preferences › Appearance</span>
          <button
            type="button"
            className="btn"
            data-action="field-scale-change"
            title="Opens Preferences at Field scales"
            onClick={() => {
              close();
              openPrefsAt("field-scales");
            }}
          >
            Change…
          </button>
        </div>
        <Segmented label={argLabel(props, "drive")} choices={menu.drives} value={settings.drive} disabledReason={offWhy} onPick={(drive) => set({ drive })} />
        <Segmented label={argLabel(props, "range")} choices={menu.ranges} value={settings.range} disabledReason={offWhy} onPick={(range) => set({ range })} />
        {!off && data !== null && data.range.text !== null && (
          <span className="muted field-range-note" data-range-note="">
            {data.range.text}
          </span>
        )}
      </div>
      <ExportCuts shown={shown} note={menu.note} downloads={downloads} />
    </div>
  );
}

// Why Export cuts (CSV) is disabled, in the engine's or the server's words:
// the layer off, the layer not drawn (its refusal or its loading note),
// view.field's csv_refused, or downloads not served; null when it can run.
export function exportCutsReason(shown: FieldShown, downloads: string | null): string | null {
  if (fieldOff(shown.settings)) return FIELD_CONTROLS.off.help;
  if (shown.data === null) return shown.message?.text ?? `${FIELD_COMMAND} has not answered`;
  const refused = shown.data.csv_refused;
  if (refused === undefined) return `${FIELD_COMMAND} does not say whether its cuts can be exported (csv_refused)`;
  return refused ?? downloads;
}

// The menu's foot: the engine's note and Export cuts (CSV), which asks
// view.field for the drawn cuts as a CSV with the layer's own arguments and
// hands the file to the browser through the one-use download link, as
// Download deck does.
function ExportCuts({ shown, note, downloads }: { shown: FieldShown; note: string; downloads: string | null }) {
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const fieldArgs = useApp((s) => s.fieldArgs);
  const info = useApp((s) => s.command(FIELD_COMMAND));
  const door = useToComputer();
  const props = info?.schema.properties as Record<string, { "x-label"?: string; description?: string }> | undefined;
  // the engine's label; an ellipsis when the click opens the system's
  // Save dialog (it asks for more)
  const label = `${argLabel(props, "csv")}${savePickerFound() ? "…" : ""}`;
  const why = exportCutsReason(shown, downloads) ?? door.busyWhy;
  // the CSV is named by view.field itself, so it runs first and the system's
  // Save dialog opens with its name (saveToComputer's commandFirst)
  const save = () => {
    const args = fieldArgs();
    if (args === null) {
      door.refuse(`${FIELD_COMMAND} refused`, `${FIELD_COMMAND} is not asked for a layer now, so there are no cuts to export`);
      return;
    }
    let name: string | null = null;
    void door.start({
      transport,
      command: FIELD_COMMAND,
      commandFirst: true,
      produce: async () => {
        const got = await produceBytes(send, FIELD_COMMAND, { ...withoutDefaults(info, args), csv: true });
        if (!("problem" in got)) name = got.filename;
        return got;
      },
      local: () => (name === null ? Promise.resolve({ problem: `${FIELD_COMMAND} named no file` }) : askLocal(send, { for_command: FIELD_COMMAND, name })),
    });
  };
  return (
    <>
      <div className="field-pop-foot">
        <span className="muted">{note}</span>
        <CmdButton command={FIELD_COMMAND} action="field-export" label={label} title={props?.["csv"]?.description} disabledReason={why} onClick={save}>
          {label}
        </CmdButton>
      </div>
      <ToComputerLine door={door} history={null} />
    </>
  );
}

// The toolbar button's words: "Field: Off" with both switched off, else
// the quantity and the scale's name.
export function fieldButtonText(shown: FieldShown, choices: ColorChoices): string {
  const s = shown.settings;
  if (s === null || shown.menu === null) return "";
  if (fieldOff(s)) return `Field: ${shown.menu.off.label}`;
  const kind = quantityKind(shown.menu, s.quantity);
  const scale = kind === null ? "" : ` · ${scaleChoice(kind, choices).label}`;
  return `Field: ${quantityLabel(shown.menu, s.quantity)}${scale}`;
}

// The toolbar's Field button and its settings (the toolbar's one menu
// component: a non-modal dialog that takes the focus and closes on Escape,
// its close button or a click outside it). While another layer holds the
// views' one continuous scale (the path density, board R8_Density), the
// button reads Off with why and opens nothing; the settings return with
// that layer.
export function FieldMenuButton({ shown, heldOff = null, short = false }: { shown: FieldShown; heldOff?: { text: string; help: string } | null; short?: boolean }) {
  const choices = useColorChoices();
  // asked once with the toolbar, not each time the menu opens
  const downloads = useDownloadsRefused();
  const settings = shown.settings;
  // held off (the density, or the whole assembly, which states no layer):
  // Off with the reason, even with no menu to open
  if (heldOff !== null) {
    return (
      <div className="field-menu">
        <button type="button" className="btn view-chip-btn field-btn" aria-haspopup="dialog" aria-expanded={false} aria-disabled={true} data-held-off="" title={heldOff.help}>
          {`Field: ${FIELD_CONTROLS.off.label} (${heldOff.text})`}
        </button>
      </div>
    );
  }
  if (settings === null || shown.menu === null) return null;
  return (
    <ToolbarMenu
      label={fieldButtonText(shown, choices)}
      shortLabel={short ? "Field" : null}
      name="Field layer"
      title={`Field layer: quantity, shading, contours and the scale's name (${FIELD_COMMAND})`}
      disabledReason={null}
      on={!fieldOff(settings)}
      popClass="field-pop"
      focusFirst='[role="switch"]'
    >
      {(close) => <MenuBody shown={shown} close={close} downloads={downloadReason(downloads)} />}
    </ToolbarMenu>
  );
}

// The Show group's Shading and Contours: one click each, the same setting
// as the Field menu's switches; S and C while the views have the focus.
export function ShowFieldToggles({ shown, disabledReason }: { shown: FieldShown; disabledReason: string | null }) {
  const set = useApp((s) => s.setViewField);
  const s = shown.settings;
  if (s === null) return null;
  const parts = [
    ["shading", FIELD_CONTROLS.shading.label, FIELD_CONTROLS.shading.key, s.shading],
    ["contours", FIELD_CONTROLS.contours.label, FIELD_CONTROLS.contours.key, s.contours],
  ] as const;
  return (
    <>
      {parts.map(([id, label, key, on]) => (
        <button
          key={id}
          type="button"
          className="btn view-chip-btn show-row"
          data-action={`view-show-${id}`}
          aria-label={label}
          aria-pressed={disabledReason === null && on}
          aria-disabled={disabledReason !== null || undefined}
          aria-keyshortcuts={key}
          title={disabledReason ?? `${label} on or off (${key})`}
          onClick={() => {
            if (disabledReason === null) set(id === "shading" ? { shading: !on } : { contours: !on });
          }}
        >
          <span className="show-check" aria-hidden="true">
            {disabledReason === null && on ? "✓" : ""}
          </span>
          <span className="show-name">{label}</span>
          <kbd className="key-hint">{key}</kbd>
        </button>
      ))}
    </>
  );
}

// ---------------------------------------------------------------- cuts

// A section's cut stepper: the engine's cut text, and a node down or up.
// What a slice found (no metal, or drawn at the domain's edge) is a view
// advisory, in the status bar's advisories, not a mark here (PI ruling
// 2026-11-29).
export function CutStepper({ cut }: { cut: ViewCut }) {
  const setViewCut = useApp((s) => s.setViewCut);
  if (cut.text === undefined || cut.step_mm === undefined) return null;
  const name = cut.name ?? cut.axis;
  const step = `${formatNumber(cut.step_mm, 6)} mm`;
  const down = steppedCut(cut, -1);
  const up = steppedCut(cut, 1);
  return (
    <div role="group" className="field-stepper view-cut" aria-label={`Cut position along ${name}, node ${cut.node ?? ""}`} title="Moves the metal cut and the field slice together, one node at a time">
      <button type="button" aria-label={`Move the ${name} cut down one node (${step})`} aria-disabled={down === null || undefined} onClick={() => down !== null && setViewCut(cut.axis, down)}>
        −
      </button>
      <span aria-live="polite" className="num">
        {cut.text}
      </span>
      <button type="button" aria-label={`Move the ${name} cut up one node (${step})`} aria-disabled={up === null || undefined} onClick={() => up !== null && setViewCut(cut.axis, up)}>
        +
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- legend

// The scale as drawn: the viewer's stops, a tick at each contour level
// while contours are on, hatched while the field is drawn for an earlier
// drive.
function ScaleBar({ data, stops, ticks: withTicks, hatch }: { data: FieldData; stops: string[]; ticks: boolean; hatch: string | null }) {
  const id = useId().replace(/:/g, "");
  const W = 130;
  const H = 12;
  const span = data.scale.hi - data.scale.lo || 1;
  const ticks = withTicks ? data.lines.levels.map((lv) => `M${(((lv - data.scale.lo) / span) * W).toFixed(1)} 0V${H}`).join("") : "";
  return (
    <svg className="field-bar" width={W} height={H} role="img" aria-label={`${data.legend.name}: ${data.legend.lo_text} to ${data.legend.hi_text}${data.legend.neutral !== null ? `, ${data.legend.neutral}` : ""}${withTicks ? `; ${data.legend.lines_text}` : ""}`}>
      <defs>
        <linearGradient id={`g${id}`}>
          {stops.map((c, i) => (
            <stop key={i} offset={(i / Math.max(1, stops.length - 1)).toFixed(3)} stopColor={c} />
          ))}
        </linearGradient>
        {hatch !== null && (
          <pattern id={`h${id}`} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="1.6" height="5" fill={hatch} fillOpacity="0.45" />
          </pattern>
        )}
      </defs>
      <rect width={W} height={H} fill={`url(#g${id})`} />
      {ticks !== "" && <path d={ticks} className="field-bar-tick" />}
      {hatch !== null && <rect width={W} height={H} fill={`url(#h${id})`} />}
    </svg>
  );
}

export function FieldLegend({ shown, mode, hatch }: { shown: FieldShown; mode: Mode; hatch: string | null }) {
  const choices = useColorChoices();
  if (shown.drawn && shown.data !== null) {
    const d = shown.data;
    const contours = shown.settings?.contours === true;
    return (
      <span className="view-legend-group field-legend" data-field="drawn">
        <span className="muted">{d.legend.name}</span>
        <span className="num view-legend-item">{d.legend.lo_text}</span>
        <ScaleBar data={d} stops={stopsOf(d, mode, choices)} ticks={contours} hatch={shown.stale ? hatch : null} />
        <span className="num view-legend-item">{d.legend.hi_text}</span>
        {contours && <span className="muted">· {d.legend.lines_text}</span>}
      </span>
    );
  }
  if (shown.message === null) return null;
  return (
    <span className="view-legend-group field-legend-note" data-field="note" data-tone={shown.message.tone}>
      {shown.message.text}
    </span>
  );
}

// After a drive change: the engine's words and its re-weight action.
export function FieldBanner({ shown }: { shown: FieldShown }) {
  const run = useApp((s) => s.run);
  const job = useApp((s) => s.job);
  const st = shown.data?.staleness;
  if (st === undefined || !st.stale || st.banner === null) return null;
  const act = st.action;
  return (
    <div className="view-banner field-banner" data-tone="warn" data-banner="field-stale" role="status">
      <span className="field-banner-text">{st.banner}</span>
      {act !== null && (
        <CmdButton command={act.command} label={act.label} title={act.help} className="field-reweight" disabledReason={isJobRunning(job) ? `a job is running (${job?.name ?? ""})` : null} onClick={() => void run(act.command, {})}>
          {act.label}
        </CmdButton>
      )}
    </div>
  );
}
