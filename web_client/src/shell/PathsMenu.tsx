// The view toolbar's Paths menu (board R7 Viewport extras): how the selected
// run's paths are colored (Color by: mass, fate, a recorded channel, or one
// color) and drawn (style, width, opacity, end marks), and the engine's
// decimation, stated; Draw as Paths or Density with the density's species
// (board R8_Density) and the last run under a flight's live paths (board
// R8_Live_paths); on an r-z deck, Radial: where the z–r section draws the
// paths across the axis (view.scene's path_radial). Color by and the one
// color ask view.paths again, Density view.density, Radial every view
// request that places a path; the rest is drawn by the client with no request. Every label, unit, choice,
// range, contrast and reason is the engine's (the registry's view.paths
// schema, view.paths's answer, the theme tokens); the client keeps which
// one is chosen. Session memory, per workspace, never saved in the deck.

import { useId, useMemo } from "react";
import { useEffectiveMode } from "../state/appearance";
import { useApp } from "../state/context";
import type { ColorChoices } from "../state/colorChoices";
import { channelScaleStops, pathPaletteColors } from "../state/pathColors";
import { useColorChoices } from "./FieldLayer";
import { flightRunning, livePathCount } from "../state/livePaths";
import { DENSITY, PATH_TOKENS, pathDefaultsText, pathLookOf, type Choice, type ColorBy, type PathLook } from "../state/pathLook";
import { DENSITY_COMMAND, PATHS_COMMAND, type DensityEntry } from "../state/viewData";
import type { Mode } from "../theme/palettes";
import { scaleColorOf, type PathDraw } from "../viewport/build";
import { pick, rgbOf } from "../viewport/palette";
import type { PathsData, RadialMenu } from "../viewport/sceneTypes";
import { viewStateOf, type ViewState } from "../viewport/status";
import { HelpTip } from "./HelpTip";
import { useDraw } from "./MetalMenu";
import { Stepper } from "./Stepper";
import { ToolbarMenu } from "./ToolbarMenu";

// ---------------------------------------------------------------- state

// The path settings in force in this workspace.
export function usePathLook(): PathLook {
  const chosen = useApp((s) => s.viewPathLook[s.workspace]);
  const choices = useColorChoices();
  return useMemo(() => pathLookOf(chosen, pathPaletteColors(choices, "light")[0] ?? ""), [chosen, choices]);
}

// How the paths are drawn in the theme's mode: the settings, and for a
// path colored by a recorded channel each record's color on the viewer's
// scale of the kind view.paths names, over its range.
export function pathDrawOf(look: PathLook, paths: PathsData | null, choices: ColorChoices, mode: Mode): PathDraw {
  const sc = paths?.color_scale;
  const stops = sc === undefined ? null : channelScaleStops(sc.kind, mode, choices);
  return {
    width: look.width,
    style: look.style,
    ends: look.ends,
    endSize: look.endSize,
    vertexColor: sc === undefined || stops === null ? null : scaleColorOf(stops, sc.lo, sc.hi),
    missing: sc === undefined ? null : rgbOf(pick(sc.missing_color, mode)),
  };
}

// The View's state as the Paths button reads it (the same rule the views
// use: viewStateOf).
function useViewState(): ViewState {
  const deck = useApp((s) => s.state?.deck ?? null);
  const scene = useApp((s) => s.viewScene);
  const paths = useApp((s) => s.viewPaths);
  const job = useApp((s) => s.job);
  const activeWhy = useApp((s) => s.state?.active_why ?? null);
  const draw = useDraw();
  return useMemo(() => viewStateOf(deck, scene, paths, job, draw, activeWhy), [deck, scene, paths, job, draw, activeWhy]);
}

// ---------------------------------------------------------------- parts

// A row of choices; a choice named in `off` is disabled with that reason
// (the engine's words).
function Seg({ label, choices, value, onPick, off = {} }: { label: string; choices: Choice[]; value: string; onPick: (id: string) => void; off?: Record<string, string | null | undefined> }) {
  const id = useId();
  return (
    <>
      <span id={id} className="field-row-label">
        {label}
      </span>
      <div role="radiogroup" aria-labelledby={id} className="field-seg">
        {choices.map((c) => {
          const why = off[c.id] ?? null;
          return (
            <button
              key={c.id}
              type="button"
              role="radio"
              className="btn field-seg-btn"
              data-choice={c.id}
              aria-checked={c.id === value}
              aria-disabled={why !== null || undefined}
              title={why ?? c.help}
              onClick={() => why === null && onPick(c.id)}
            >
              {c.label}
            </button>
          );
        })}
      </div>
    </>
  );
}

// Why the end-mark size does not apply while End marks is Off (board
// R16_View_small_things, Q2 A): the client's own On/Off; the size is kept
// and shown for when they are On.
export const END_MARKS_OFF = "End marks are Off: turn them On to size them.";

// Where Width applies: the views draw paths as 1-pixel lines unless the
// viewer asks for the Paths width when a view is still (Preferences ›
// General, viewport/build pathsAsDrawn).
export const WIDTH_NOTE = "Width sets a picked ion's line and the markers; every other path is a 1-pixel line unless Preferences › General asks for the width in a still view.";

// The end marks' meaning, in the engine's fate names.
function endMarksText(paths: PathsData | null): string {
  const marks = paths?.end_marks ?? {};
  const names = paths?.fate_names ?? {};
  const of = (shape: string) =>
    Object.entries(marks)
      .filter(([, s]) => s === shape)
      .map(([f]) => names[f] ?? `fate ${f}`);
  return [of("cross").length > 0 ? `× ${of("cross").join(", ")}` : "", of("dot").length > 0 ? `● ${of("dot").join(", ")}` : ""].filter((x) => x !== "").join(" · ");
}

function ChannelRow({ paths, look, refusal }: { paths: PathsData | null; look: PathLook; refusal: string | null }) {
  const set = useApp((s) => s.setPathLook);
  const id = useId();
  const offered = paths?.color_channels ?? [];
  const chosen = look.channel ?? offered[0]?.id ?? null;
  const missing = chosen !== null && !offered.some((c) => c.id === chosen);
  return (
    <>
      <span id={id} className="field-row-label">
        Channel
      </span>
      <div className="paths-col">
        <div role="radiogroup" aria-labelledby={id} className="field-seg">
          {offered.map((c) => (
            <button key={c.id} type="button" role="radio" className="btn field-seg-btn" data-choice={c.id} aria-checked={c.id === chosen} title={c.id} onClick={() => set({ channel: c.id })}>
              {c.unit !== null ? `${c.label} (${c.unit})` : c.label}
            </button>
          ))}
          {missing && (
            <button type="button" role="radio" className="btn field-seg-btn" data-refused="" aria-checked={true} title={`${chosen}: not recorded by run “${paths?.run ?? ""}”`}>
              <code>{chosen}</code>
            </button>
          )}
        </div>
        <span className="paths-note" data-tone={refusal !== null ? "refused" : undefined}>
          {refusal ?? `The channels run “${paths?.run ?? ""}” recorded; the range goes to the status line.`}
        </span>
      </div>
    </>
  );
}

function OneRow({ paths, look, recoloring }: { paths: PathsData | null; look: PathLook; recoloring: boolean }) {
  const set = useApp((s) => s.setPathLook);
  const choices = useColorChoices();
  const theme = useApp((s) => s.prefs.theme);
  const mode = useEffectiveMode(theme);
  const id = useId();
  const swatches = pathPaletteColors(choices, mode);
  const one = !recoloring && paths?.color_by === "one" ? (paths.one_color ?? null) : null;
  return (
    <>
      <span id={id} className="field-row-label">
        Color
      </span>
      <div className="paths-col">
        <div role="radiogroup" aria-labelledby={id} className="paths-swatches">
          {swatches.map((c, i) => (
            <button
              key={i}
              type="button"
              role="radio"
              className="paths-swatch"
              aria-checked={look.colorBy === "one" && look.slot === i + 1}
              aria-label={`Palette slot ${i + 1}, ${c}`}
              title={`Palette slot ${i + 1}, ${c}`}
              style={{ background: c }}
              onClick={() => set({ colorBy: "one", slot: i + 1 })}
            />
          ))}
          <button type="button" role="radio" className="btn field-seg-btn paths-custom" aria-checked={look.colorBy === "one" && look.slot === null} onClick={() => set({ colorBy: "one", slot: null })}>
            <span aria-hidden="true" className="paths-custom-swatch" style={{ background: look.custom }} />
            Custom {look.custom}
          </button>
          <input type="color" aria-label="Custom color" className="paths-color-input" value={look.custom} onChange={(e) => set({ colorBy: "one", slot: null, custom: e.target.value })} />
        </div>
        {one !== null && (
          <span className="paths-note" data-tone={one.warning !== null ? "warn" : undefined} data-one-note="">
            {one.note}
          </span>
        )}
      </div>
    </>
  );
}

// Draw as (Paths or Density) and, drawn as a density, its species and cells
// in the engine's words; the last run under live paths (boards R8_Density,
// R8_Live_paths). Every label is the theme's or view.density's.
function DrawRows({ look, density, live }: { look: PathLook; density: DensityEntry | null; live: LiveOnly | null }) {
  const set = useApp((s) => s.setPathLook);
  const d = density?.density ?? null;
  const tokens = PATH_TOKENS;
  const species: Choice[] = (d?.species?.choices ?? []).map((c) => ({ id: c.id, label: c.label, help: `${c.n_ions} ions` }));
  const refusal = density?.status === "error" ? (density.problem ?? "view.density gave no reason") : null;
  // a first flight's live paths: no density until the run is stored (the
  // engine's reason); Last run applies from the next flight
  const noDensity = live?.density ?? null;
  const on = look.drawAs === DENSITY && noDensity === null;
  const densityLabel = tokens.draw_as.choices.find((c) => c.id === DENSITY)?.label ?? DENSITY;
  return (
    <>
      <Seg label={tokens.draw_as.label} choices={tokens.draw_as.choices} value={noDensity !== null ? tokens.draw_as.default : look.drawAs} onPick={(drawAs) => set({ drawAs })} off={{ [DENSITY]: noDensity }} />
      {noDensity !== null && (
        <>
          <span />
          <span className="paths-note" data-live-note="density">
            {densityLabel}: {noDensity}
          </span>
        </>
      )}
      {on && species.length > 0 && <Seg label={tokens.species.label} choices={species} value={look.species ?? d?.species?.chosen ?? ""} onPick={(id) => set({ species: id })} />}
      {on && d !== null && (
        <>
          <span className="field-row-label">Cells</span>
          <span className="muted" data-density-cells="">
            {[d.cell_note, d.weight?.label, d.scale?.log === true ? "log scale" : null].filter((x) => x != null && x !== "").join(" · ")}
          </span>
        </>
      )}
      {on && (
        <>
          <span />
          <span className="paths-note" data-tone={refusal !== null ? "refused" : undefined} data-density-note="">
            {refusal ?? (density?.status === "loading" ? `${DENSITY_COMMAND} is binning every record of the run…` : (d?.weight?.note ?? ""))}
          </span>
        </>
      )}
      <Seg label={tokens.last_run.label} choices={tokens.last_run.choices} value={look.lastRun} onPick={(lastRun) => set({ lastRun })} />
      {live !== null && (
        <>
          <span />
          <span className="paths-note" data-live-note="last-run">
            no stored run yet: applies from the next flight
          </span>
        </>
      )}
    </>
  );
}

// The menu's subject is a first flight's live paths (no stored run drawn):
// what they cannot offer, in the engine's words (view.paths live's
// disabled), and how many ions have finished.
interface LiveOnly {
  channel: string | null;
  density: string | null;
  done: number | null;
}

// An r-z deck's Radial row: where the z–r section draws the paths across
// the axis, in view.scene's words (path_radial); nothing on another deck.
function RadialRow({ menu, look }: { menu: RadialMenu | null; look: PathLook }) {
  const set = useApp((s) => s.setPathLook);
  if (menu === null) return null;
  const choices: Choice[] = menu.choices.map((c) => ({ id: c.id, label: c.label, help: c.help }));
  return (
    <>
      <Seg label={menu.label} choices={choices} value={look.radial ?? menu.default} onPick={(radial) => set({ radial })} />
      <span />
      <span className="paths-note" data-radial-note="">
        {menu.help}
      </span>
    </>
  );
}

function MenuBody({ paths, vs, close, live }: { paths: PathsData | null; vs: ViewState; close: () => void; live: LiveOnly | null }) {
  const look = usePathLook();
  const set = useApp((s) => s.setPathLook);
  const reset = useApp((s) => s.resetPathLook);
  const info = useApp((s) => s.command(PATHS_COMMAND));
  const density = useApp((s) => s.viewDensity);
  const radial = vs.scene?.path_radial ?? null;
  const arg = info?.schema.properties["color_by"] as { enum?: string[]; "x-choice-labels"?: Record<string, string>; description?: string; "x-label"?: string } | undefined;
  const colorBy: Choice[] = (arg?.enum ?? []).map((c) => ({ id: c, label: arg?.["x-choice-labels"]?.[c] ?? c, help: arg?.description ?? "" }));
  const dec = paths?.decimation;
  const marks = endMarksText(paths);
  const massLabel = arg?.["x-choice-labels"]?.["mass"] ?? "mass";
  return (
    <div className="field-pop-body">
      <div className="field-pop-head">
        <strong>Paths</strong>
        <span className="muted">every view in this workspace · not saved in the deck</span>
        <span className="spacer" />
        <button type="button" className="icon-btn field-pop-close" aria-label="Close the path settings (Esc)" title="Close (Esc)" onClick={close}>
          ×
        </button>
      </div>
      <div className="field-grid">
        <DrawRows look={look} density={density} live={live} />
        <RadialRow menu={radial} look={look} />
        <Seg label={arg?.["x-label"] ?? "color_by"} choices={colorBy} value={look.colorBy} onPick={(c) => set({ colorBy: c as ColorBy })} off={{ channel: live?.channel }} />
        {live?.channel != null && (
          <>
            <span />
            <span className="paths-note" data-live-note="channel">
              {arg?.["x-choice-labels"]?.["channel"] ?? "channel"}: {live.channel}
            </span>
          </>
        )}
        {look.colorBy === "channel" && <ChannelRow paths={paths} look={look} refusal={vs.pathsRefusal} />}
        {look.colorBy === "one" && <OneRow paths={paths} look={look} recoloring={vs.recoloring} />}
        <Seg label="Style" choices={PATH_TOKENS.styles} value={look.style} onPick={(style) => set({ style })} />
        <span className="field-row-label">Width</span>
        <div className="field-row">
          <Stepper name="Path width" format={(v) => `${v.toFixed(1)} px`} less="Thinner" more="Thicker" steps={PATH_TOKENS.width_px} value={look.width} onStep={(width) => set({ width })} />
          <span className="muted">Opacity</span>
          <Stepper name="Path opacity" format={(v) => v.toFixed(1)} less="Less opaque" more="More opaque" steps={PATH_TOKENS.opacity} value={look.opacity} onStep={(opacity) => set({ opacity })} />
        </div>
        <span className="field-row-label">End marks</span>
        <div className="field-row">
          <button type="button" className="btn field-seg-btn" aria-pressed={look.ends} title="Mark where each path ends, by its fate (view.paths end_marks)" onClick={() => set({ ends: !look.ends })}>
            {look.ends ? "On" : "Off"}
          </button>
          <Stepper name="End mark size" format={(v) => `${v} px`} less="Smaller end marks" more="Larger end marks" steps={PATH_TOKENS.end_mark_px} value={look.endSize} onStep={(endSize) => set({ endSize })} disabledReason={look.ends ? null : END_MARKS_OFF} />
          {marks !== "" && <span className="muted">{marks}</span>}
        </div>
        <span className="field-row-label">{PATH_TOKENS.halo.label}</span>
        <div className="field-row">
          <button type="button" className="btn field-seg-btn" aria-pressed={look.halo} aria-label={`${PATH_TOKENS.halo.label}: ${look.halo ? "On" : "Off"}`} data-halo="" title={PATH_TOKENS.halo.help} onClick={() => set({ halo: !look.halo })}>
            {look.halo ? "On" : "Off"}
          </button>
        </div>
        <span className="field-row-label">Points</span>
        <div className="field-row">
          <span data-points="">{dec?.note ?? "—"}</span>
          {typeof dec?.["rule"] === "string" && <HelpTip label="points" text={dec["rule"] as string} cost={null} />}
        </div>
      </div>
      <div className="field-pop-foot">
        {live !== null ? (
          <span className="muted" data-live-foot="">
            Mass colors come from Preferences › Appearance. Style, width, opacity, end marks, Halo and Last run send no request; Color by and One color ask view.paths live again and re-read the {live.done ?? "—"} finished ions, then follow the flight. {WIDTH_NOTE}
          </span>
        ) : (
          <span className="muted">Mass colors come from Preferences › Appearance. Style, width, opacity, end marks, Halo and Last run send no request; Color by and One color ask view.paths again, Density and its species view.density{radial !== null ? "; Radial asks the views, the paths and the density again" : ""}. Density draws in the 2-D views; the 3-D view keeps the paths. {WIDTH_NOTE}</span>
        )}
        <button type="button" className="btn" title={`Back to the theme's defaults: ${massLabel}, ${pathDefaultsText()}`} onClick={reset}>
          Reset
        </button>
      </div>
    </div>
  );
}

// The toolbar's Paths button: what the paths are colored by (the engine's
// phrase for the answer drawn), disabled with the engine's reason when no
// run is drawn. During a first flight (no stored run drawn) the menu works
// on the live paths from their first batch (board R11 View leftovers).
export function PathsMenuButton({ short = false }: { short?: boolean }) {
  const vs = useViewState();
  const look = usePathLook();
  const live = useApp((s) => s.viewLive);
  const job = useApp((s) => s.job);
  const density = useApp((s) => s.viewDensity);
  const firstFlight = vs.scene !== null && vs.paths === null && flightRunning(job);
  const livePaths = firstFlight && livePathCount(live?.paths ?? null) > 0 ? (live?.paths ?? null) : null;
  const paths = vs.paths ?? livePaths;
  const liveWhy = live?.refused ? (live.problem ?? `${PATHS_COMMAND} live gave no reason`) : `the live paths are being read (${PATHS_COMMAND} live)`;
  const why = vs.scene === null ? "nothing is drawn" : paths !== null ? null : firstFlight ? liveWhy : (vs.pathsWhy ?? `the paths are being read (${PATHS_COMMAND})`);
  const stmt = livePaths?.live ?? null;
  const liveOnly: LiveOnly | null = livePaths === null ? null : { channel: stmt?.disabled?.channel ?? null, density: stmt?.disabled?.density ?? null, done: stmt?.done ?? null };
  const phrase = paths?.color_phrase ?? paths?.color_by ?? "—";
  const refused = vs.pathsRefusal === null ? "" : look.colorBy === "channel" ? " (channel refused)" : " (refused)";
  // Drawn as a density, or with live paths over the last run (boards
  // R8_Density, R8_Live_paths).
  const drawn = density !== null ? `${DENSITY}${density.status === "loading" ? " …" : density.status === "error" ? " (refused)" : ""}` : `${phrase}${refused}${vs.recoloring ? " …" : ""}${livePathCount(live?.paths ?? null) > 0 && flightRunning(job) ? ", live" : ""}`;
  const name = why !== null ? "—" : drawn;
  return (
    <ToolbarMenu label={`Paths: ${name}`} shortLabel={short ? "Paths" : null} name="Paths" title="How the paths are colored and drawn" disabledReason={why} on={false}>
      {(close) => <MenuBody paths={paths} vs={vs} close={close} live={liveOnly} />}
    </ToolbarMenu>
  );
}
