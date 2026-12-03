// The PE surface tab (board R5_Readouts): physics.pe_surface's answer as a
// map (one cell per solved node, true scale, the axial axis horizontal, the
// engine's scale, the trust ring blank, metal at its plateau hatched,
// outlines by drive group in the view's colors) beside the 3-D landscape
// (the engine's linear or asinh heights, the run's paths draped); both
// figures draw the drape in one color on its halo, the header's Paths menu
// choosing them (board R22 part C: the theme's text ink on the halo by
// default, as R11's map drape; view.pe_drape_color measures the choice),
// the map's Paths toggle hiding its drape, and its hover naming a path's
// ion and fate, then the notes as the engine sends them (one folded line
// under the figures), the readouts and the conventions; or a table of the
// nodes. Both figures take the theme
// mode's look (the engine's pe_sheet: in Light the topo sheet, its greens
// and brown contours, on the landscape its mesh and soft light, unless the
// viewer picks the Magnitude scale in Preferences; elsewhere the Magnitude
// scale); the landscape's Opacity fades its sheet alone, and its Reset (or 0)
// puts its camera back at the starting view. Either figure can be
// maximized (the other hidden) or minimized to its caption bar (the other
// takes the width), from its caption or with M and Escape; a narrow
// caption wraps so its controls stay inside the figure. The tab's states: not
// computed yet, not solved, computing, computed, kept but stale (the drive
// changed: session state's signatures.weights moved), refused in the
// engine's words. Nothing here computes a number for display.

import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { formatNumber } from "../format";
import { useEffectiveMode } from "../state/appearance";
import { useApp } from "../state/context";
import { PE_COMMAND, PE_DRAPE_COMMAND, peDrapeArgsOf, peDrapeLookOf, peStale, type PeDrapeLook, type PeFigureId } from "../state/peSurface";
import { withoutDefaults } from "../state/viewData";
import type { Mode } from "../theme/palettes";
import type { ThemedColor } from "../viewport/sceneTypes";
import { CustomColor, SwatchRow, type Swatch } from "./ColorPick";
import { ToolbarMenu } from "./ToolbarMenu";
import { EMPTY_TEXT } from "../state/results";
import { formatTick, ticksIn } from "../viewport/camera2d";
import { guttersFor, hTickStep, textPlaces, vTickStep, viewFonts, widest, type Gutters } from "../viewport/axisText";
import type { HeightScale, Landscape } from "../viewport/landscape";
import { LINE, drapeInks, pick, viewPalette } from "../viewport/palette";
import { PLOT_TEXT_SCALE } from "../state/prefs";
import { cellImage, contourSegments, drapeSegmentOf, metalCells, nodeKind, peDataOf, type PeData, type PeDrape, type PeGrid } from "../viewport/peData";
import { rendererProblem } from "../viewport/status";
import { resolveArrays } from "../viewport/wire";
import { CmdButton } from "./CmdButton";
import { MaxButton, MinButton } from "./MaxButton";
import { askLocal, produceBytes, savePickerFound, ToComputerLine, useToComputer } from "./panels/FilesObjects";
import { ResultNotes } from "./ResultNotes";
import { SHOWN_ROWS, TablesView, columnHead, type Cell, type PlotTable } from "../plot/PlotData";
import { firstStaleField } from "./PipelineStrip";
import { useColorChoices } from "./FieldLayer";
import { PE_SHEET, SCALES, pathPalette, peSheetLook, peSurfaceChoiceOf, type PeLook } from "../state/colorChoices";
import { Stepper } from "./Stepper";

// A PE sheet colored in its look (the engine's pe_sheet for the theme's
// mode and the viewer's PE surface choice: the topo ramp, or the viewer's
// Magnitude scale): the look's stops, equally spaced.
function withLook(data: PeData, look: PeLook): PeData {
  const n = Math.max(1, look.stops.length - 1);
  return { ...data, scale: { ...data.scale, stops: look.stops.map((s, i) => [i / n, s] as [number, string]), scaleName: look.label } };
}

// The map's least margins for its axes (CSS px; they grow with Plot and
// view text, axisText.ts), and its tallest plot (twice that maximized).
const MAP_GUTTERS = { l: 46, r: 12, t: 8, b: 36 } as const;
const MAP_MAX_PX = 380;
const MAP_MAX_PX_MAXIMIZED = 2 * MAP_MAX_PX;

export const NO_WEBGL_LANDSCAPE = "WebGL 2 is not available in this browser, so the landscape cannot be drawn here; the map, the readouts and the table still read.";

type Loaded = { status: "loading" } | { status: "ok"; data: PeData } | { status: "error"; problem: string };

// The result with its arrays fetched, for one stored answer.
function usePeData(result: unknown): Loaded {
  const transport = useApp((s) => s.transport);
  const [loaded, setLoaded] = useState<Loaded>({ status: "loading" });
  useEffect(() => {
    let live = true;
    setLoaded({ status: "loading" });
    resolveArrays(transport, result)
      .then((r) => {
        if (live) setLoaded({ status: "ok", data: peDataOf(r) });
      })
      .catch((e: unknown) => {
        if (live) setLoaded({ status: "error", problem: e instanceof Error ? e.message : String(e) });
      });
    return () => {
      live = false;
    };
  }, [transport, result]);
  return loaded;
}

// The width of an element in CSS pixels, followed as it changes; the ref
// to put on the element. A callback ref: the element mounts after the
// surface's arrays are read (and again after the table), not with the hook.
function useWidth(fallback: number): [number, (el: HTMLElement | null) => void] {
  const [el, setEl] = useState<HTMLElement | null>(null);
  const [w, setW] = useState(fallback);
  useLayoutEffect(() => {
    if (el === null) return;
    const measure = () => {
      const r = el.getBoundingClientRect().width;
      if (r > 0) setW(r);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [w, setEl];
}

// Why the server serves no downloads, in its words, asked once per view.
function useDownloadsRefused(): string | null | undefined {
  const transport = useApp((s) => s.transport);
  const [reason, setReason] = useState<string | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    transport.downloadsRefused().then(
      (r) => live && setReason(r),
      (e: unknown) => live && setReason(`the server could not be asked whether it serves downloads: ${e instanceof Error ? e.message : String(e)}`),
    );
    return () => {
      live = false;
    };
  }, [transport]);
  return reason;
}

// Why Export CSV cannot be pressed now, or null: the server's reason when it
// serves no downloads (the CSV comes from the engine, as Download deck's
// bytes do), the request the surface answered when it is not known, or the
// CSV being written.
function exportReason(served: string | null | undefined, args: Record<string, unknown> | null, busy: boolean): string | null {
  if (served === undefined) return "asking the server whether it serves downloads";
  if (served !== null) return served;
  if (args === null) return `the request this surface answered is not known; compute it again to export it`;
  return busy ? "writing the CSV" : null;
}

// Export CSV: physics.pe_surface asked again with the surface's own
// arguments and csv, which writes every node at full precision, then sent to
// this computer as every door sends a file (saveToComputer): the command
// names the CSV, so it runs first and the system's Save dialog, where the
// browser has one, opens with that name.
function PeExportCsv({ served }: { served: string | null | undefined }) {
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const args = useApp((s) => s.peArgs);
  const door = useToComputer();
  const label = `Export CSV${savePickerFound() ? "…" : ""}`;
  const save = () => {
    if (args === null) return;
    let name: string | null = null;
    void door.start({
      transport,
      command: PE_COMMAND,
      commandFirst: true,
      produce: async () => {
        const got = await produceBytes(send, PE_COMMAND, { ...args, csv: true });
        if (!("problem" in got)) name = got.filename;
        return got;
      },
      local: () => (name === null ? Promise.resolve({ problem: `${PE_COMMAND} named no file` }) : askLocal(send, { for_command: PE_COMMAND, name })),
    });
  };
  return (
    <>
      <CmdButton action="export-csv" label={label} disabledReason={exportReason(served, args, door.busy)} onClick={save}>
        {label}
      </CmdButton>
      <ToComputerLine door={door} history={null} />
    </>
  );
}

// ---------------------------------------------------------------- outlines

interface Outline {
  color: string;
  dash: string | undefined;
}

// Each electrode label's outline as the View draws it with no fill
// (view.scene's colors by the workspace's Colors choice), found by the
// electrode's name; a label the scene does not color has no outline.
function useOutlines(data: PeData | null): Map<number, Outline> {
  const ensureView = useApp((s) => s.ensureView);
  const state = useApp((s) => s.state);
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const driveBy = useApp((s) => s.viewMetal[s.workspace]?.colors ?? null);
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  useEffect(() => {
    void ensureView();
  }, [ensureView, state]);
  return useMemo(() => {
    const out = new Map<number, Outline>();
    if (data === null || scene === null) return out;
    const pal = viewPalette(scene, mode, driveBy, false);
    const byName = new Map(scene.electrodes.map((e) => [e.name, e.label]));
    for (const p of data.plateaus) {
      const label = p.electrodes.map((n) => byName.get(n)).find((x) => x !== undefined);
      const style = label === undefined ? null : pal.outline(label);
      const color = style?.colors[0];
      if (color !== undefined) out.set(p.label, { color, dash: style?.dash != null ? style.dash.join(" ") : undefined });
    }
    return out;
  }, [data, scene, mode, driveBy]);
}

// ---------------------------------------------------------------- the map

function linePath(seg: number[], X: (h: number) => number, Y: (v: number) => number): string {
  let d = "";
  for (let i = 0; i + 3 < seg.length; i += 4) {
    d += `M${X(seg[i] as number).toFixed(1)} ${Y(seg[i + 1] as number).toFixed(1)}L${X(seg[i + 2] as number).toFixed(1)} ${Y(seg[i + 3] as number).toFixed(1)}`;
  }
  return d;
}

function rectPath(boxes: number[], X: (h: number) => number, Y: (v: number) => number): string {
  let d = "";
  for (let i = 0; i + 3 < boxes.length; i += 4) {
    const x0 = X(boxes[i] as number);
    const y1 = Y(boxes[i + 3] as number);
    d += `M${x0.toFixed(1)} ${y1.toFixed(1)}H${X(boxes[i + 2] as number).toFixed(1)}V${Y(boxes[i + 1] as number).toFixed(1)}H${x0.toFixed(1)}Z`;
  }
  return d;
}

// What the pointer is over: the node's position and value with units, or
// what the node is when it carries none.
function hoverText(data: PeData, ih: number, iv: number, precision: number): string {
  const g = data.grid;
  const k = g.index(ih, iv);
  const at = `${g.hAxis.name} = ${formatNumber(g.h[ih] as number, precision)} ${g.hAxis.unit}, ${g.vAxis.name} = ${formatNumber(g.v[iv] as number, precision)} ${g.vAxis.unit}`;
  const kind = nodeKind(g, k);
  const v = g.pe[k] as number;
  if (kind === "trust_ring") return `${at}: trust ring, not drawn`;
  const value = Number.isFinite(v) ? `${formatNumber(v, precision)} ${data.scale.unit}` : "no plateau";
  return kind === "metal" ? `${at}: electrode, ${value}` : `${at}: ${value}`;
}

// The map's scale (px per mm) inside gutters M, for a pane `width` wide and
// a plot at most `maxPx` tall.
function mapScale(width: number, M: Gutters, H: number, V: number, maxPx: number): number {
  return Math.max(1e-9, Math.min((width - M.l - M.r) / H, maxPx / V));
}

// The drape's words when none is draped (the drape off).
const NO_DRAPE = "no paths draped";

// ---------------------------------------------------------------- the drape's color

// view.pe_drape_color's statement (board R22 part C): the drape's one
// color on the Map and the Landscape in every mode, its halo (on or off,
// its color, width and opacity), the line's width, and per mode and
// Landscape opacity step the menu's note, warned under 3:1.
interface DrapeNote {
  opacity: number;
  text: string;
  warn: boolean;
}

interface DrapeStatement {
  color_by: string;
  label: string;
  slot: number | null;
  color: ThemedColor;
  halo: { on: boolean; width_px: number; alpha: number; color: ThemedColor };
  line_px: number;
  notes: Partial<Record<Mode, DrapeNote[]>>;
}

// How the drape is drawn in the theme in effect: its color, and the halo
// under it (null: off).
export interface DrapeInk {
  line: string;
  width: number;
  halo: { color: string; width: number; alpha: number } | null;
}

function statementOf(v: unknown): DrapeStatement | null {
  const o = typeof v === "object" && v !== null ? (v as Partial<DrapeStatement>) : null;
  return o !== null && typeof o.color === "object" && typeof o.halo === "object" && typeof o.label === "string" ? (o as DrapeStatement) : null;
}

// The statements asked of the engine, by request (a statement holds every
// mode, so a theme switch asks nothing).
const DRAPE_ASKED = new Map<string, DrapeStatement>();

interface DrapeState {
  look: PeDrapeLook;
  // The statement drawn: the result's own for the default look, else the
  // engine's answer for the look (the last one held while it is read).
  statement: DrapeStatement | null;
  // The engine's words when it refused the look, or what failed.
  problem: string | null;
  asking: boolean;
}

// The drape's look as chosen (the Paths menu), its statement and its ink:
// the result states the default look's (drape_color); any other look, or
// another Magnitude scale or PE surface look in Preferences, is asked of
// view.pe_drape_color (cheap: no surface is computed).
function usePeDrape(result: Record<string, unknown>): DrapeState {
  const chosen = useApp((s) => s.peDrape);
  const peArgs = useApp((s) => s.peArgs);
  const transport = useApp((s) => s.transport);
  const info = useApp((s) => s.command(PE_DRAPE_COMMAND));
  const choices = useColorChoices();
  const peSurface = useApp((s) => peSurfaceChoiceOf(s.prefs));
  const dr = PE_SHEET.drape;
  const first = pathPalette("light", choices)[0] ?? "";
  const look = useMemo(() => peDrapeLookOf(chosen, { colorBy: dr.default, halo: dr.halo.default }, first), [chosen, dr.default, dr.halo.default, first]);
  const baseline = statementOf(result["drape_color"]);
  const atDefault = look.colorBy === dr.default && look.halo === dr.halo.default && choices.magnitude === SCALES.magnitude.default && peSurface === PE_SHEET.choice.default;
  const args = useMemo(() => peDrapeArgsOf(look, peArgs, { magnitude: choices.magnitude, peSurface }), [look, peArgs, choices.magnitude, peSurface]);
  const key = JSON.stringify(args);
  const own = atDefault && baseline !== null;
  const [asked, setAsked] = useState<{ key: string; statement: DrapeStatement | null; problem: string | null } | null>(null);
  const held = useRef<DrapeStatement | null>(null);
  useEffect(() => {
    if (own) return;
    if (info === undefined) {
      setAsked({ key, statement: null, problem: atDefault ? null : `${PE_DRAPE_COMMAND} is not in the engine's command registry, so the drape keeps its default color` });
      return;
    }
    const hit = DRAPE_ASKED.get(key);
    if (hit !== undefined) {
      setAsked({ key, statement: hit, problem: null });
      return;
    }
    let live = true;
    transport.command(PE_DRAPE_COMMAND, withoutDefaults(info, JSON.parse(key) as Record<string, unknown>)).then(
      (env) => {
        if (!live) return;
        const st = env.ok ? statementOf(env.result) : null;
        if (st !== null) DRAPE_ASKED.set(key, st);
        setAsked({ key, statement: st, problem: env.ok ? (st === null ? `${PE_DRAPE_COMMAND} answered without a statement` : null) : env.message });
      },
      (e: unknown) => live && setAsked({ key, statement: null, problem: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      live = false;
    };
  }, [own, info, key, atDefault, transport]);
  const answer = own ? baseline : asked?.key === key ? asked.statement : null;
  if (answer !== null) held.current = answer;
  return {
    look,
    statement: answer ?? held.current ?? baseline,
    problem: !own && asked?.key === key ? asked.problem : null,
    asking: !own && asked?.key !== key && info !== undefined,
  };
}

// The drape's ink in `mode`: the statement's color and halo, or from an
// engine without statements the theme's text ink over the path casing
// (R11's map drape) with the look's halo.
function drapeInkOf(st: DrapeStatement | null, look: PeDrapeLook, mode: Mode): DrapeInk {
  const fallback = drapeInks(mode);
  const line = pick(st?.color ?? null, mode) ?? fallback.line;
  const haloOn = st !== null ? st.halo.on : look.halo;
  return {
    line,
    width: st?.line_px ?? LINE.path_width,
    halo: haloOn ? { color: pick(st?.halo.color ?? null, mode) ?? fallback.casing, width: st?.halo.width_px ?? LINE.path_casing_width, alpha: st?.halo.alpha ?? LINE.path_casing_alpha } : null,
  };
}

// The PE result's Paths menu (board R22 part C, Q13): before Chart and
// Table, it colors the drape on both figures: Color (Ink, Species, the path
// palette's eight, Custom) and Halo (On to start, apart from the View's
// Paths › Halo); the engine's note measures the choice against the sheet
// drawn, at the Landscape's opacity. Session memory, never in the deck.
function PeDrapeMenu({ data, drape }: { data: PeData; drape: DrapeState }) {
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const set = useApp((s) => s.setPeDrape);
  const opacity = useApp((s) => s.peOpacity);
  const choices = useColorChoices();
  const colorId = useId();
  const haloId = useId();
  const dr = PE_SHEET.drape;
  const words = Object.fromEntries(dr.choices.map((c) => [c.id, c]));
  const look = drape.look;
  const d = data.drape;
  const why = d !== null && d.drawn && d.points !== null ? null : (d?.reason ?? NO_DRAPE);
  const name = look.colorBy === "slot" ? `${words["slot"]?.label ?? "slot"} ${look.slot}` : (words[look.colorBy]?.label ?? look.colorBy);
  const face = `${dr.label}: ${name}${look.halo ? `, ${dr.halo.label.toLowerCase()}` : ""}${drape.asking ? " …" : ""}`;
  // the theme's text ink (the tokens'), the draped mass's color (the
  // result's drape), the path palette's eight (the engine's palettes)
  const ink = drapeInks(mode).line;
  const species = d?.color?.[mode] ?? null;
  const slots = pathPalette(mode, choices);
  const swatches: Swatch[] = [
    { id: "ink", color: ink, text: words["ink"]?.label ?? "ink", title: words["ink"]?.help ?? "" },
    ...(species !== null ? [{ id: "species", color: species, text: words["species"]?.label ?? "species", title: words["species"]?.help ?? "" }] : []),
    ...slots.map((c, i) => ({ id: `slot${i + 1}`, color: c, text: null, title: `${words["slot"]?.label ?? "slot"} ${i + 1}, ${c}` })),
  ];
  const chosen = look.colorBy === "slot" ? `slot${look.slot}` : look.colorBy === "custom" ? null : look.colorBy;
  const onSwatch = (id: string) => set(id.startsWith("slot") ? { colorBy: "slot", slot: Number(id.slice(4)) } : { colorBy: id });
  const note = (drape.statement?.notes[mode] ?? []).find((n) => n.opacity === opacity) ?? null;
  return (
    <ToolbarMenu label={face} name={dr.head} title={dr.title} disabledReason={why} on={false} popClass="field-pop paths-pop pe-drape-menu">
      {(close) => (
        <div className="field-pop-body" data-pe-drape-menu="">
          <div className="field-pop-head">
            <strong>{dr.head}</strong>
            <span className="muted">{dr.scope}</span>
            <span className="spacer" />
            <button type="button" className="icon-btn field-pop-close" aria-label="Close (Esc)" title="Close (Esc)" onClick={close}>
              ×
            </button>
          </div>
          <div className="field-grid">
            <span id={colorId} className="field-row-label">
              {dr.color_label}
            </span>
            <div className="paths-col">
              <SwatchRow swatches={swatches} chosen={chosen} onPick={onSwatch} labelledBy={colorId} />
              <CustomColor label={words["custom"]?.label ?? "custom"} chooseLabel={words["custom"]?.help ?? ""} value={look.custom} chosen={look.colorBy === "custom"} onPick={(custom) => set({ colorBy: "custom", custom })} />
            </div>
            <span id={haloId} className="field-row-label">
              {dr.halo.label}
            </span>
            <div className="field-row">
              <button type="button" className="btn field-seg-btn" aria-pressed={look.halo} aria-labelledby={haloId} data-pe-halo="" title={dr.halo.help} onClick={() => set({ halo: !look.halo })}>
                {look.halo ? "On" : "Off"}
              </button>
            </div>
            <span className="paths-note" data-tone={drape.problem !== null ? "refused" : note?.warn ? "warn" : undefined} data-pe-drape-note="">
              {drape.problem ?? (drape.asking ? `${PE_DRAPE_COMMAND} is measuring the color against the sheet…` : (note?.text ?? ""))}
            </span>
          </div>
        </div>
      )}
    </ToolbarMenu>
  );
}
// A draped path is hovered within this many screen pixels of a point.
const DRAPE_HOVER_PX = 6;

// The drape the map can draw: the result's draped points, or null when
// none was draped (the engine says why: drape.reason).
function drawnDrape(data: PeData): PeDrape | null {
  const d = data.drape;
  return d !== null && d.drawn && d.points !== null ? d : null;
}

// Each draped point where the map draws it (layout px), in point order.
function drapeXY(d: PeDrape, g: PeGrid, X: (h: number) => number, Y: (v: number) => number): Float32Array {
  const pts = d.points as Float32Array;
  const out = new Float32Array(pts.length);
  for (let i = 0; i + 1 < pts.length; i += 2) {
    const [h, v] = g.hv(pts[i] as number, pts[i + 1] as number);
    out[i] = X(h);
    out[i + 1] = Y(v);
  }
  return out;
}

// The draped segments as one SVG path: each segment its own polyline.
function drapeSvgPath(offsets: readonly number[], xy: Float32Array): string {
  let d = "";
  for (let k = 0; k + 1 < offsets.length; k++) {
    const lo = offsets[k] as number;
    const hi = offsets[k + 1] as number;
    for (let i = lo; i < hi; i++) d += `${i === lo ? "M" : "L"}${(xy[2 * i] as number).toFixed(1)} ${(xy[2 * i + 1] as number).toFixed(1)}`;
  }
  return d;
}

// The draped point nearest (x, y) within `within` layout px; null when none.
function nearestDraped(xy: Float32Array, x: number, y: number, within: number): number | null {
  let best: number | null = null;
  let bestD = within * within;
  for (let i = 0; i + 1 < xy.length; i += 2) {
    const dx = (xy[i] as number) - x;
    const dy = (xy[i + 1] as number) - y;
    const dd = dx * dx + dy * dy;
    if (dd <= bestD) {
      bestD = dd;
      best = i / 2;
    }
  }
  return best;
}

// The hovered path's ion and fate in the engine's words (board
// R11_PE_map_drape, Q3), named before the node's value.
function drapeHover(d: PeDrape, point: number): string {
  const k = drapeSegmentOf(d.offsets, point);
  const code = d.fate?.[k];
  const fate = code === undefined ? "—" : (d.fateNames[String(code)] ?? `fate ${code}`);
  return `ion ${d.ion?.[k] ?? "—"} · ${fate}`;
}

// The Map's Paths toggle (board R11_PE_map_drape): pressed while the drape
// is drawn on the map, its tooltip naming the run and the paths' count (the
// engine's: drape.run, offsets); disabled with the engine's reason when no
// path is draped. It hides the map's drape only.
function PathsToggle({ data }: { data: PeData }) {
  const on = useApp((s) => s.peMapPaths);
  const setOn = useApp((s) => s.setPeMapPaths);
  const d = drawnDrape(data);
  const why = d !== null ? null : (data.drape?.reason ?? NO_DRAPE);
  const n = d?.paths ?? "—";
  const title = d === null ? undefined : `The run’s paths on the map: run “${d.run ?? ""}”, ${n} paths. ${on ? "Click to hide." : "Click to show."}`;
  return (
    <CmdButton action="pe-map-paths" label="Paths" className="pe-paths" pressed={d !== null && on} disabledReason={why} title={title} onClick={() => setOn(!on)}>
      Paths
    </CmdButton>
  );
}

// The map's contour lines in the look: the topo look's ink, opaque, at its
// width; the Magnitude scale's as the field's (the stylesheet's).
function contourStyle(look: PeLook): React.CSSProperties | undefined {
  return look.kind === "topo" ? { stroke: look.contour, strokeOpacity: 1, strokeWidth: look.contourWidth } : undefined;
}

function PeMap({ data, look, width, maxPx, planeLabel, ink }: { data: PeData; look: PeLook; width: number; maxPx: number; planeLabel: string; ink: DrapeInk }) {
  const g = data.grid;
  const outlines = useOutlines(data);
  const showPaths = useApp((s) => s.peMapPaths);
  const precision = useApp((s) => s.prefs.precision);
  const fonts = viewFonts(useApp((s) => s.prefs.plotTextScale) / PLOT_TEXT_SCALE.base);
  const at = textPlaces(fonts);
  const hatch = `pe-hatch-${useId().replace(/[^\w-]/g, "")}`;
  const [hover, setHover] = useState<string | null>(null);
  const half = g.pitch / 2;
  const H0 = (g.h[0] as number) - half;
  const H1 = (g.h[g.nh - 1] as number) + half;
  const V0 = (g.v[0] as number) - half;
  const V1 = (g.v[g.nv - 1] as number) + half;
  // The gutters hold the labels the map draws at the scale the least gutters
  // give; the scale then follows the gutters (a smaller scale never needs
  // wider labels: its steps are coarser).
  const s0 = mapScale(width, MAP_GUTTERS, H1 - H0, V1 - V0, maxPx);
  const h0Step = hTickStep(s0, H0, H1, fonts.tick);
  const v0Step = vTickStep(s0, fonts.tick);
  const M = guttersFor(fonts, { vWidest: widest(V0, V1, v0Step, fonts.tick), hHalf: widest(H0, H1, h0Step, fonts.tick) / 2 }, MAP_GUTTERS);
  const s = mapScale(width, M, H1 - H0, V1 - V0, maxPx);
  const pw = (H1 - H0) * s;
  const ph = (V1 - V0) * s;
  const X = (h: number) => M.l + (h - H0) * s;
  const Y = (v: number) => M.t + (V1 - v) * s;
  const image = useMemo(() => cellImage(g, data.scale), [g, data.scale]);
  const contours = useMemo(() => data.scale.levels.map((L) => contourSegments(g, L)), [g, data.scale.levels]);
  const metal = useMemo(() => metalCells(g), [g]);
  // the drape: the same points the landscape drapes, every one drawn (a
  // position needs no height), unless the Paths toggle hides them
  const drape = showPaths ? drawnDrape(data) : null;
  const ml = M.l;
  const mt = M.t;
  const drapeAt = useMemo(
    () => (drape === null ? null : drapeXY(drape, g, (h) => ml + (h - H0) * s, (v) => mt + (V1 - v) * s)),
    [drape, g, ml, mt, H0, V1, s],
  );
  const drapeD = useMemo(() => (drape === null || drapeAt === null ? "" : drapeSvgPath(drape.offsets, drapeAt)), [drape, drapeAt]);
  const hStep = hTickStep(s, H0, H1, fonts.tick);
  const vStep = vTickStep(s, fonts.tick);
  const W = M.l + pw + M.r;
  const Ht = M.t + ph + M.b;
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    // the drawing may be shown smaller than it is laid out
    const k = r.width > 0 ? W / r.width : 1;
    const x = (e.clientX - r.left) * k;
    const y = (e.clientY - r.top) * k;
    const h = H0 + (x - M.l) / s;
    const v = V1 - (y - M.t) / s;
    const ih = Math.round((h - (g.h[0] as number)) / g.pitch);
    const iv = Math.round((v - (g.v[0] as number)) / g.pitch);
    const node = ih >= 0 && iv >= 0 && ih < g.nh && iv < g.nv ? hoverText(data, ih, iv, precision) : null;
    const near = drape === null || drapeAt === null ? null : nearestDraped(drapeAt, x, y, DRAPE_HOVER_PX * k);
    const path = near === null || drape === null ? null : drapeHover(drape, near);
    setHover(path === null ? node : node === null ? path : `${path} · ${node}`);
  };
  const alt = `${data.scale.name} map, ${planeLabel}, from ${formatNumber(data.scale.lo, precision)} to ${formatNumber(data.scale.hi, precision)} ${data.scale.unit}`;
  return (
    <>
      <svg
        className="pe-map-svg"
        width={W}
        height={Ht}
        viewBox={`0 0 ${W} ${Ht}`}
        role="img"
        aria-label={alt}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          <pattern id={hatch} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="1.6" height="5" className="pe-hatch-ink" />
          </pattern>
        </defs>
        <rect x={M.l} y={M.t} width={pw} height={ph} className="pe-plot-bg" />
        <image href={image} x={M.l} y={M.t} width={pw} height={ph} preserveAspectRatio="none" className="pe-cells" />
        {contours.map((seg, i) => (seg.length > 0 ? <path key={i} d={linePath(seg, X, Y)} className="pe-contour" style={contourStyle(look)} data-level={data.scale.levels[i]} /> : null))}
        {[...metal.cells.entries()].map(([L, boxes]) => (
          <path key={`h${L}`} d={rectPath(boxes, X, Y)} fill={`url(#${hatch})`} data-hatch={L} />
        ))}
        {[...metal.edges.entries()].map(([L, seg]) => {
          const o = outlines.get(L);
          return o === undefined ? null : <path key={`o${L}`} d={linePath(seg, X, Y)} className="pe-outline" style={{ stroke: o.color }} strokeDasharray={o.dash} data-outline={L} />;
        })}
        {drapeD !== "" && (
          <g data-pe-drape="">
            {ink.halo !== null && <path d={drapeD} className="pe-drape" style={{ stroke: ink.halo.color, strokeWidth: ink.halo.width, strokeOpacity: ink.halo.alpha }} data-drape="casing" />}
            <path d={drapeD} className="pe-drape" style={{ stroke: ink.line, strokeWidth: ink.width }} data-drape="line" />
          </g>
        )}
        <path d={`M${M.l} ${M.t}V${M.t + ph}H${M.l + pw}`} className="pe-axis" />
        {ticksIn(H0, H1, hStep).map((t) => (
          <g key={`x${t}`}>
            <path d={`M${X(t).toFixed(1)} ${M.t + ph}v${at.tickLen}`} className="pe-axis" />
            <text x={X(t)} y={M.t + ph + at.tickBase} textAnchor="middle" className="pe-tick">
              {formatTick(t, hStep)}
            </text>
          </g>
        ))}
        {ticksIn(V0, V1, vStep).map((t) => (
          <g key={`y${t}`}>
            <path d={`M${M.l - at.tickLen} ${Y(t).toFixed(1)}h${at.tickLen}`} className="pe-axis" />
            <text x={M.l - at.labelGap} y={Y(t) + at.vTickDy} textAnchor="end" className="pe-tick">
              {formatTick(t, vStep)}
            </text>
          </g>
        ))}
        <text x={M.l + pw / 2} y={M.t + ph + at.nameBase} textAnchor="middle" className="pe-axis-title">
          {g.hAxis.name} ({g.hAxis.unit})
        </text>
        <text transform={`translate(${at.nameX} ${M.t + ph / 2}) rotate(-90)`} textAnchor="middle" className="pe-axis-title">
          {g.vAxis.name} ({g.vAxis.unit})
        </text>
      </svg>
      <p className="pe-hover small muted" aria-live="polite">
        {hover ?? "Point at a node for its value."}
      </p>
    </>
  );
}

function MapLegend({ data, trustCells }: { data: PeData; trustCells: number | null }) {
  const precision = useApp((s) => s.prefs.precision);
  const sc = data.scale;
  const gradient = `linear-gradient(to right, ${sc.stops.map(([p, c]) => `${c} ${(p * 100).toFixed(1)}%`).join(", ")})`;
  return (
    <div className="pe-legend small">
      <span className="num">{formatNumber(sc.lo, precision)}</span>
      <span className="pe-bar" style={{ background: gradient }} role="img" aria-label={`${sc.scaleName} scale from ${formatNumber(sc.lo, precision)} to ${formatNumber(sc.hi, precision)} ${sc.unit}`}>
        {sc.levels.map((L) => (
          <span key={L} className="pe-bar-tick" style={{ left: `${(((L - sc.lo) / (sc.hi - sc.lo || 1)) * 100).toFixed(1)}%` }} />
        ))}
      </span>
      <span className="num">
        {formatNumber(sc.hi, precision)} {sc.unit}
      </span>
      <span className="muted">{sc.step === null ? "no contour lines" : `${sc.levels.length} lines every ${formatNumber(sc.step, precision)} ${sc.unit}`}</span>
      <span className="pe-swatch pe-swatch-metal" aria-hidden="true" />
      <span className="muted">{data.electrodesTitle}</span>
      <span className="pe-swatch pe-swatch-ring" aria-hidden="true" />
      <span className="muted">trust ring{trustCells !== null ? ` (${trustCells} ${trustCells === 1 ? "cell" : "cells"})` : ""}</span>
    </div>
  );
}

// ---------------------------------------------------------------- landscape

// The landscape in its look: the topo look's lighting, mesh (the engine's
// spacing) and contour lines (the engine's levels); the Magnitude scale's
// with the views' lighting and no lines. The sheet at the session's
// opacity, which redraws without rebuilding. Why it cannot be drawn is
// told to `onProblem` (the Opacity stepper is disabled with it).
function PeLandscapeView({
  data,
  look,
  height,
  opacity,
  resets,
  onProblem,
  ink,
}: {
  data: PeData;
  look: PeLook;
  height: HeightScale;
  opacity: number;
  // Reset's count: each new value puts the camera back at its starting view
  resets: number;
  onProblem: (p: string | null) => void;
  // the drape's one color and its halo (the Paths menu, board R22)
  ink: DrapeInk;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [land, setLand] = useState<Landscape | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const metal = useApp((s) => pick(s.viewScene?.scene?.colors["metal"], mode));
  useEffect(() => onProblem(problem), [problem, onProblem]);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) return;
    if (typeof WebGL2RenderingContext === "undefined") {
      setProblem(NO_WEBGL_LANDSCAPE);
      return;
    }
    let disposed = false;
    let made: Landscape | null = null;
    import("../viewport/landscape").then(
      (m) => {
        if (disposed) return;
        try {
          made = m.createLandscape(canvas);
          setLand(made);
        } catch (e) {
          setProblem(`The landscape cannot be drawn: WebGL could not start (${e instanceof Error ? e.message : String(e)}).`);
        }
      },
      (e: unknown) => setProblem(rendererProblem("The landscape", e)),
    );
    return () => {
      disposed = true;
      made?.dispose();
    };
  }, []);
  useEffect(() => {
    if (land === null) return;
    const d = data.drape;
    const heights = height === "asinh" ? d?.heightAsinh : d?.height;
    const topo = look.kind === "topo" ? look : null;
    land.set({
      grid: data.grid,
      scale: data.scale,
      stride: data.stride,
      height,
      metal,
      drape: d !== null && d.drawn && d.points !== null && heights != null ? { points: d.points, heights, offsets: d.offsets, color: ink.line, width: ink.width, halo: ink.halo } : null,
      lighting: topo?.lighting ?? null,
      mesh: topo !== null && data.mesh !== null ? { color: topo.mesh, every: data.mesh.every } : null,
      contours: topo !== null ? { color: topo.contour, levels: data.scale.levels } : null,
    });
  }, [land, data, look, height, metal, ink]);
  useEffect(() => {
    land?.setOpacity(opacity);
  }, [land, opacity]);
  useEffect(() => {
    if (land === null || resets === 0) return;
    land.reset();
    land.render();
  }, [land, resets]);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (land === null || canvas === null || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => land.render());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [land]);
  return (
    <>
      <canvas ref={canvasRef} className="pe-landscape-canvas" aria-label={`${data.scale.name} landscape, height ${height === "asinh" ? data.heights.asinh : data.heights.linear}; drag to orbit`} />
      {problem !== null && (
        <p className="view-gl-problem" role="note">
          {problem}
        </p>
      )}
    </>
  );
}

// The Landscape's Opacity (the engine's pe_sheet.opacity: its label, help,
// steps and default): the one Stepper, as the Field menu draws it, after
// the height buttons; it fades the sheet only and asks the engine for
// nothing. Disabled with the reason when the landscape cannot be drawn.
function SheetOpacity({ value, onStep, disabledReason }: { value: number; onStep: (v: number) => void; disabledReason: string | null }) {
  const op = PE_SHEET.opacity;
  return (
    <span className="pe-opacity" data-pe-opacity="">
      <span className="muted small" title={disabledReason ?? op.help}>
        {op.label}
      </span>
      <Stepper name={op.label} format={(v) => v.toFixed(2)} less="Less opaque" more="More opaque" steps={op.steps} value={value} onStep={onStep} disabledReason={disabledReason} />
    </span>
  );
}

function drapeLine(data: PeData, precision: number): string {
  const d = data.drape;
  if (d === null) return NO_DRAPE;
  if (!d.drawn) return d.reason ?? NO_DRAPE;
  const slab = d.slabMm !== null ? ` (slab ±${formatNumber(d.slabMm, precision)} mm)` : "";
  return `draped: run “${d.run ?? ""}”, ${d.scopeReason ?? d.scope ?? ""}${slab}`;
}

// ---------------------------------------------------------------- table

// The nodes as a table (the shared table component): the first SHOWN_ROWS
// nodes the tab holds (single precision as sent), the axial axis outer;
// Export CSV writes every node at full precision through the engine.
function PeTable({ data }: { data: PeData }) {
  const g = data.grid;
  const table = useMemo((): PlotTable => {
    const rows: Cell[][] = [];
    for (let ih = 0; ih < g.nh && rows.length < SHOWN_ROWS; ih++) {
      for (let iv = 0; iv < g.nv && rows.length < SHOWN_ROWS; iv++) {
        const k = g.index(ih, iv);
        const v = g.pe[k] as number;
        const kind = nodeKind(g, k);
        rows.push([g.h[ih] as number, g.v[iv] as number, Number.isFinite(v) ? v : null, kind === "vacuum" ? "" : kind === "metal" ? "metal" : "trust ring"]);
      }
    }
    return {
      title: null,
      caption: null,
      rowNoun: "nodes",
      columns: [columnHead(g.hAxis.name, g.hAxis.unit), columnHead(g.vAxis.name, g.vAxis.unit), columnHead(data.scale.quantity, data.scale.unit), "node"],
      rows,
      total: g.nh * g.nv,
    };
  }, [g, data.scale.quantity, data.scale.unit]);
  return <TablesView tables={[table]} />;
}

// ---------------------------------------------------------------- result

function textList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

// The readouts and the conventions; the notes (the sheet's and the drape's,
// one list from the engine) are the Notes block above them, under the
// figures.
function Readouts({ result }: { result: Record<string, unknown> }) {
  const readouts = Array.isArray(result["readouts"]) ? (result["readouts"] as Record<string, unknown>[]) : [];
  const conventions = textList(result["conventions"]);
  return (
    <div className="pe-readouts">
      <section aria-label="Readouts">
        <h3 className="pe-sub">Readouts</h3>
        <dl className="pe-dl">
          {readouts.map((r, i) => (
            <div key={typeof r["id"] === "string" ? r["id"] : i} className="pe-dl-row" data-readout={String(r["id"] ?? "")}>
              <dt>{typeof r["label"] === "string" ? r["label"] : <code>{String(r["id"] ?? "readout")}</code>}</dt>
              <dd>{typeof r["text"] === "string" ? r["text"] : "—"}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section aria-label="Conventions">
        <h3 className="pe-sub">
          Conventions, as <code>{PE_COMMAND}</code> states them
        </h3>
        <ul className="pe-list">
          {conventions.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- figure size

const FIGURE_NAME: Record<PeFigureId, string> = { map: "map", landscape: "landscape" };

// A figure's Minimize and Maximize, in its caption bar, after the view
// header's maximize (R4 review): each a toggle whose label says what a press
// does. Minimized, the figure keeps only Minimize, pressed, which restores.
function FigureControls({ id }: { id: PeFigureId }) {
  const figures = useApp((s) => s.peFigures);
  const setFigures = useApp((s) => s.setPeFigures);
  const max = figures?.figure === id && figures.state === "max";
  const min = figures?.figure === id && figures.state === "min";
  const name = FIGURE_NAME[id];
  return (
    <span className="pe-figure-ctl" role="group" aria-label={`The ${name}'s size`}>
      <MinButton on={min} label={min ? "Restore the figures (Esc)" : `Minimize the ${name}`} toggle={() => setFigures(min ? null : { figure: id, state: "min" })} />
      {!min && <MaxButton on={max} label={max ? "Restore the figures (M or Esc)" : `Maximize the ${name} (M)`} toggle={() => setFigures(max ? null : { figure: id, state: "max" })} />}
    </span>
  );
}

// A key typed in a text field is the field's (CHARTER_ui 2a).
function inTextField(t: EventTarget | null): boolean {
  return t instanceof HTMLElement && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName));
}

function PeResult({ result, stale }: { result: Record<string, unknown>; stale: boolean }) {
  const figures = useApp((s) => s.peFigures);
  const setFigures = useApp((s) => s.setPeFigures);
  const minimized = (id: PeFigureId) => figures?.figure === id && figures.state === "min";
  // Maximized, a figure takes the figure area and the other is hidden;
  // minimized, it is its caption bar and the other takes the width.
  const sizeAttrs = (id: PeFigureId) => ({
    "data-pe-figure": id,
    "data-size": figures?.figure === id ? figures.state : undefined,
    hidden: figures !== null && figures.figure !== id && figures.state === "max",
  });
  // M maximizes or restores the figure that holds the focus; Escape
  // restores. Keys in a text field are left to the field.
  const onFigureKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.ctrlKey || e.metaKey || e.altKey || inTextField(e.target)) return;
    const holder = e.target instanceof Element ? e.target.closest("[data-pe-figure]") : null;
    const id = holder?.getAttribute("data-pe-figure") as PeFigureId | null | undefined;
    if ((e.key === "m" || e.key === "M") && id != null) setFigures(figures?.figure === id && figures.state === "max" ? null : { figure: id, state: "max" });
    else if (e.key === "Escape" && figures !== null) setFigures(null);
    else if (e.key === "0" && id === "landscape" && landProblem === null) setResets((n) => n + 1);
    else return;
    e.preventDefault();
    e.stopPropagation();
  };
  const loaded = usePeData(result);
  const precision = useApp((s) => s.prefs.precision);
  const weightsReason = useApp((s) => (s.state?.pipeline["weights"]?.status !== "fresh" ? (s.state?.pipeline["weights"]?.reason ?? null) : null));
  const [asTable, setAsTable] = useState(false);
  const [height, setHeight] = useState<HeightScale>("linear");
  const served = useDownloadsRefused();
  const [mapWidth, mapRef] = useWidth(560);
  const name = useId();
  const title = typeof result["title"] === "string" ? result["title"] : PE_COMMAND;
  const subtitle = typeof result["subtitle"] === "string" ? result["subtitle"] : "";
  const planeLabel = typeof result["plane_label"] === "string" ? result["plane_label"] : "";
  const trust = result["trust"] as { cells?: unknown } | undefined;
  const trustCells = typeof trust?.cells === "number" ? trust.cells : null;
  // The sheet in the theme mode's look: the topo sheet in Light unless the
  // viewer picks the Magnitude scale; the Magnitude scale elsewhere.
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const choices = useColorChoices();
  const peSurface = useApp((s) => peSurfaceChoiceOf(s.prefs));
  const look = useMemo(() => peSheetLook(mode, peSurface, choices), [mode, peSurface, choices]);
  const data = useMemo(() => (loaded.status === "ok" ? withLook(loaded.data, look) : null), [loaded, look]);
  const opacity = useApp((s) => s.peOpacity);
  const setOpacity = useApp((s) => s.setPeOpacity);
  const [landProblem, setLandProblem] = useState<string | null>(null);
  const [resets, setResets] = useState(0);
  // the drape's one color on both figures (board R22 part C)
  const drape = usePeDrape(result);
  const { statement: drapeStatement, look: drapeLook } = drape;
  const ink = useMemo(() => drapeInkOf(drapeStatement, drapeLook, mode), [drapeStatement, drapeLook, mode]);
  return (
    <>
      <div className="pe-head">
        <h2 className="result-title pe-title">{title}</h2>
        <span className="pe-subtitle small muted" title={subtitle}>
          {subtitle}
        </span>
        {typeof result["pitch_mm"] === "number" && <span className="view-chip">h {formatNumber(result["pitch_mm"], precision)} mm</span>}
        {stale && (
          <span className="view-chip" data-stamp="PREVIEW" data-stale="">
            STALE · drive changed
          </span>
        )}
        {data !== null && <PeDrapeMenu data={data} drape={drape} />}
        <fieldset className="pref segmented pe-show">
          <legend className="sr-only">Show as</legend>
          {(["Chart", "Table"] as const).map((v) => (
            <label key={v} className="radio">
              <input type="radio" name={name} checked={asTable === (v === "Table")} onChange={() => setAsTable(v === "Table")} /> {v}
            </label>
          ))}
        </fieldset>
        <PeExportCsv served={served} />
      </div>
      {stale && (
        <p className="view-banner" data-tone="warn" role="status">
          Computed for the drive before an edit: its weights signature is not the deck's now, so this result is kept but stale.
          {weightsReason !== null ? ` The field: ${weightsReason}.` : ""} Solve (top bar) if the field needs it, then compute again to update.
        </p>
      )}
      {loaded.status === "loading" && <p className="muted">Reading the surface's arrays.</p>}
      {loaded.status === "error" && (
        <p className="problem" role="alert">
          The surface could not be read: {loaded.problem}
        </p>
      )}
      {data !== null &&
        (asTable ? (
          <PeTable data={data} />
        ) : (
          <div className="pe-figures" onKeyDown={onFigureKey}>
            <figure className="pe-figure pe-map" aria-label="PE map" ref={mapRef} tabIndex={0} {...sizeAttrs("map")}>
              <figcaption className="pe-caption">
                <span className="pe-caption-name">Map</span>
                {!minimized("map") && <span className="muted small pe-caption-sub">{planeLabel} · one cell per solved node · true scale</span>}
                <span className="pe-caption-gap" />
                {!minimized("map") && <PathsToggle data={data} />}
                <FigureControls id="map" />
              </figcaption>
              <div className="pe-figure-body" hidden={minimized("map")}>
                <PeMap data={data} look={look} width={mapWidth} maxPx={figures?.figure === "map" && figures.state === "max" ? MAP_MAX_PX_MAXIMIZED : MAP_MAX_PX} planeLabel={planeLabel} ink={ink} />
                <MapLegend data={data} trustCells={trustCells} />
              </div>
            </figure>
            <figure className="pe-figure pe-landscape" aria-label="PE landscape" tabIndex={0} {...sizeAttrs("landscape")}>
              <figcaption className="pe-caption">
                <span className="pe-caption-name">Landscape</span>
                {!minimized("landscape") && (
                  <>
                    <span className="muted small pe-caption-sub">drag to orbit</span>
                    <span className="pe-caption-gap" />
                    <span role="group" aria-label="Height" className="pe-heights">
                      {(["linear", "asinh"] as const).map((k) => (
                        <button key={k} type="button" className="btn" aria-pressed={height === k} onClick={() => setHeight(k)}>
                          {data.heights[k]}
                        </button>
                      ))}
                    </span>
                    <SheetOpacity value={opacity} onStep={setOpacity} disabledReason={landProblem} />
                    <CmdButton action="pe-landscape-reset" label="Reset the landscape's view (0)" disabledReason={landProblem} onClick={() => setResets((n) => n + 1)}>
                      Reset
                    </CmdButton>
                  </>
                )}
                {minimized("landscape") && <span className="pe-caption-gap" />}
                <FigureControls id="landscape" />
              </figcaption>
              <div className="pe-figure-body" hidden={minimized("landscape")}>
                <PeLandscapeView data={data} look={look} height={height} opacity={opacity} resets={resets} onProblem={setLandProblem} ink={ink} />
                <p className="pe-land-note small muted" data-drape={data.drape?.drawn === true ? "drawn" : "none"}>
                  {drapeLine(data, precision)} · {data.landscapeNote}
                  {look.kind === "topo" && data.mesh !== null ? `, ${data.mesh.note}` : ""}
                </p>
              </div>
            </figure>
          </div>
        ))}
      <ResultNotes result={result} />
      <Readouts result={result} />
    </>
  );
}

// ---------------------------------------------------------------- the tab

export function PeSurfaceTab() {
  const stored = useApp((s) => s.results.pe);
  const pending = useApp((s) => s.pending.pe);
  const state = useApp((s) => s.state);
  const result = stored?.result;
  const asObject = typeof result === "object" && result !== null && !Array.isArray(result) ? (result as Record<string, unknown>) : null;
  const stale = asObject !== null && peStale(asObject, state);
  const unsolved = state !== null && state.deck !== null ? firstStaleField(state) : null;
  const solveMissing = unsolved === "raster" || unsolved === "solve";

  if (stored === undefined && pending !== undefined) {
    return (
      <section className="result" aria-busy="true" aria-label={`Running ${pending}`} data-pe-state="computing">
        <p className="result-running" role="status">
          <span className="spinner" aria-hidden="true" /> Computing the PE surface: {pending}…
        </p>
      </section>
    );
  }
  if (stored === undefined) {
    if (solveMissing && state !== null) {
      const st = state.pipeline[unsolved];
      return (
        <div className="pane-empty" data-pe-state="unsolved" role="status">
          <p className="pe-empty-head">Needs a solved field</p>
          <p>
            <code>{PE_COMMAND}</code> reads the solved field: {unsolved} is {st?.status ?? "not reported"}
            {st?.reason ? `, ${st.reason}` : ""}. Solve (top bar), then compute. Nothing is drawn rather than a guess.
          </p>
        </div>
      );
    }
    return (
      <p className="pane-empty" data-pe-state="empty">
        {EMPTY_TEXT.pe}
      </p>
    );
  }
  let body;
  let kind: string;
  if (stored.refusal !== undefined) {
    kind = stored.refusal.kind;
    body = (
      <div className="result-refusal" role="alert" data-refusal={stored.refusal.kind}>
        <p>
          {stored.refusal.kind === "refused" ? <code>{PE_COMMAND}</code> : "The PE surface"} {stored.refusal.kind === "refused" ? "refused:" : "failed"}
          {stored.refusal.type !== null && (
            <>
              {" "}
              (<code>{stored.refusal.type}</code>)
            </>
          )}
        </p>
        <pre className="error-message">{stored.refusal.message}</pre>
        <p className="muted">Change its settings in Analyze › PE surface and compute again.</p>
      </div>
    );
  } else if (asObject !== null) {
    kind = stale ? "stale" : "computed";
    body = <PeResult key={stored.command} result={asObject} stale={stale} />;
  } else {
    kind = "computed";
    body = <p className="problem">{PE_COMMAND} returned no object.</p>;
  }
  return (
    <section className="result pe-result" aria-label={`Result of ${PE_COMMAND}`} aria-busy={pending !== undefined || undefined} data-pe-state={kind}>
      {pending !== undefined && (
        <p className="result-running" role="status">
          <span className="spinner" aria-hidden="true" /> Computing the PE surface: {pending}…
        </p>
      )}
      {body}
    </section>
  );
}
