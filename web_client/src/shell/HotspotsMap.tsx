// The Hotspots result tab: the engine's summary line in place
// of the facts line, and the map drawn by the View's 2-D
// renderer in one tile of its own (a ViewRenderer of its own, made when the
// tab first draws a map and disposed with it): true scale filling the tile,
// drag to pan, the wheel and a drawn box (Shift or Z held) to zoom, F or a
// double-click fits the domain, H frames the hot spots, P the paths, the 1:1
// badge, the View's axes, ticks and grid, a hover readout, and Capture (a
// PNG of the framed region by the engine's static renderer); the result's
// notes as one folded line under the map and its legend. The tile maximizes
// as a View tile does (its caption's maximize button, or M with the map
// focused; the button again, M or Escape restores): the tile and its legend
// fill the results pane under the action row, the summary line, the notes
// and the full result hidden; the map refits to its new size as on any
// resize. Only the cells
// at or above the floor are drawn, on the engine's scale for the theme; the
// metal is the View's own section of the map's view (view.scene, under the
// workspace's Metal › Draw, at the View's cut, asked with the map's radial
// choice) in the metal gray with its edge in the axis ink; the paths are the
// mapped ions', in the text ink on a halo. The map opens on the hot cells'
// box with half its size around it (at Fit when no cell is hot); the frame
// is kept while the tab holds the same map. Table view and Export CSV are
// the result tables', as every result tab's. Every word about a value is
// the engine's; the client formats numbers only.

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import "../styles/hotspots.css";
import { formatNumber } from "../format";
import { PlotTableView, csvOf, hasTables, resultTablesOf, saveCsv } from "../plot/PlotData";
import { useEffectiveMode } from "../state/appearance";
import { useApp, useAppStore } from "../state/context";
import { PLOT_TEXT_SCALE, type GridPrefs } from "../state/prefs";
import { SCENE_COMMAND } from "../state/viewData";
import { axisPlan, guttersFor, textPlaces, viewFonts, widerGutters, type Gutters, type ViewFonts } from "../viewport/axisText";
import { casingLayer, metalFill2d, outlineLayers, type Layers } from "../viewport/build";
import {
  GRID_PX,
  PAN_STEP,
  ZOOM_STEP,
  autoStep,
  boxZoomLimited,
  fit2d,
  formatTick,
  fromPx,
  isBox,
  pan2d,
  rangeOf,
  scaleBadge,
  ticksIn,
  toPx,
  zoomAtLimited,
  zoomLimitText,
  type Cam2,
  type Size,
  type ZoomEnd,
} from "../viewport/camera2d";
import type { ViewRenderer } from "../viewport/gl";
import { cellAt, hotCellsLayer, hotFrame, hotspotMapOf, hoverLines, mapPathsLayer, stopsIn, type HotspotMap, type MapCell } from "../viewport/hotspotMap";
import { LINE, drapeInks, viewPalette } from "../viewport/palette";
import type { SceneData, Section2d, ViewInfo } from "../viewport/sceneTypes";
import { rendererProblem } from "../viewport/status";
import { resolveArrays, sceneArraysOf, sceneMetaOf, sceneOf } from "../viewport/wire";
import { CmdButton } from "./CmdButton";
import { MaxButton } from "./MaxButton";
import { HoverTip } from "./ViewPick";
import { askLocal, produceBytes, savePickerFound, ToComputerLine, useToComputer } from "./panels/FilesObjects";
import { useDraw } from "./MetalMenu";
import { Readout } from "./Readout";
import { ResultNotes, notesOf } from "./ResultNotes";
import { AS_DESIGNED } from "../state/pathLook";

const TILE_ID = "hotspots";
// The least grid spacing drawn, and the most dots, as the View's.
const MIN_DRAW_PX = 4;
const MAX_DOTS = 6000;

export const NO_WEBGL_MAP = "WebGL 2 is not available in this browser, so the map cannot be drawn here; Table view, Export CSV and Capture still work.";

// What the tile frames: the hot spots or the domain (each fitted at the
// tile's size until the viewer moves the camera), or the camera as moved.
type Want = "hot" | "fit";
interface MapMemory {
  want: Want;
  cam: Cam2 | null;
  paths: boolean;
  table: boolean;
  // the tile maximized in the results pane
  max: boolean;
}

// The frame, the paths toggle, the Table view and the maximized tile of each
// map, kept while the tab holds the same map: keyed by the result
// itself, so a new map starts again on its hot spots, not maximized.
const memory = new WeakMap<object, MapMemory>();

function memoryOf(result: object, map: HotspotMap | null): MapMemory {
  let m = memory.get(result);
  if (m === undefined) {
    m = { want: map === null || map.hotExtent !== null ? "hot" : "fit", cam: null, paths: false, table: false, max: false };
    memory.set(result, m);
  }
  return m;
}

// The size of an element in CSS pixels, followed as it changes; null while
// it has no area (not laid out).
function useSize(ref: React.RefObject<HTMLElement>): Size | null {
  const [size, setSize] = useState<Size | null>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el === null) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      const next = r.width > 0 && r.height > 0 ? { w: r.width, h: r.height } : null;
      setSize((s) => (s === next || (s !== null && next !== null && s.w === next.w && s.h === next.h) ? s : next));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

// A frame fitted at true scale with no margin (the hot spots' frame already
// carries its own): the tighter axis decides, the other widens.
function frameCam(extent: readonly number[], size: Size): Cam2 {
  const [h0, h1, v0, v1] = extent as [number, number, number, number];
  const s = Math.min(size.w / Math.max(h1 - h0, 1e-9), size.h / Math.max(v1 - v0, 1e-9));
  return { cx: (h0 + h1) / 2, cy: (v0 + v1) / 2, sx: s, sy: s };
}

type Loaded = { kind: "loading" } | { kind: "ok"; map: HotspotMap } | { kind: "error"; message: string };

// The result's map block with its arrays fetched.
function useMapData(result: Record<string, unknown>): Loaded {
  const transport = useApp((s) => s.transport);
  const [loaded, setLoaded] = useState<Loaded>({ kind: "loading" });
  useEffect(() => {
    let live = true;
    setLoaded({ kind: "loading" });
    resolveArrays(transport, { map: result["map"] }).then(
      (r) => live && setLoaded({ kind: "ok", map: hotspotMapOf(r as Record<string, unknown>) }),
      (e: unknown) => live && setLoaded({ kind: "error", message: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      live = false;
    };
  }, [transport, result]);
  return loaded;
}

type SceneState = { scene: SceneData | null; args: Record<string, unknown>; problem: string | null };

// The scene the map's metal is the View's section of: the View's own when it was asked for the loaded deck with the map's
// radial choice, else view.scene asked again with the View's arguments and
// the map's radial. None when the map draws no metal.
function useMapScene(map: HotspotMap | null): SceneState {
  const entry = useApp((s) => s.viewScene);
  const deck = useApp((s) => s.state?.deck ?? null);
  const transport = useApp((s) => s.transport);
  const store = useAppStore();
  const metal = map?.metal ?? null;
  const held = entry !== null && entry.status === "ok" && entry.scene !== null && entry.deck === deck && entry.scene.subject === undefined ? entry.scene : null;
  const fits = held !== null && (metal?.radial == null || held.path_radial == null || held.path_radial.chosen === metal.radial);
  const [own, setOwn] = useState<SceneState>({ scene: null, args: {}, problem: null });
  useEffect(() => {
    if (metal === null || !metal.drawn || fits) return;
    let live = true;
    const args: Record<string, unknown> = { ...store.getState().sceneArgs() };
    delete args["subject"];
    if (metal.radial !== null) args["radial"] = metal.radial;
    transport
      .command(SCENE_COMMAND, args)
      .then(async (env) => {
        if (!env.ok) return { scene: null, args, problem: env.message };
        const r = (await resolveArrays(transport, env.result)) as Record<string, unknown>;
        return { scene: sceneOf(sceneMetaOf(r), sceneArraysOf(r)), args, problem: null };
      })
      .then(
        (s) => live && setOwn(s),
        (e: unknown) => live && setOwn({ scene: null, args, problem: e instanceof Error ? e.message : String(e) }),
      );
    return () => {
      live = false;
    };
  }, [metal, fits, deck, transport, store]);
  if (metal === null || !metal.drawn) return { scene: null, args: {}, problem: null };
  return fits ? { scene: held, args: store.getState().sceneArgs(), problem: null } : own;
}

// The tile's gutters: what the text needs at Plot and view text, never
// narrower than they have been for this map (a gutter that moves the labels
// cannot narrow itself back and forth).
function useGutters(key: object, cam: Cam2 | null, size: Size | null, fonts: ViewFonts): Gutters {
  const held = useRef<{ key: object; m: Gutters } | null>(null);
  const base = held.current?.key === key ? held.current.m : guttersFor(fonts, null);
  const m = widerGutters(base, guttersFor(fonts, cam !== null && size !== null ? axisPlan(cam, size, fonts) : null));
  held.current = { key, m };
  return m;
}

// The display grid under the map, as the View draws it (Show › Grid: the
// viewer's style and spacing, read here, not set).
function gridPath(cam: Cam2, size: Size, grid: GridPrefs, M: Gutters): { dots: string; lines: string } {
  if (grid.style === "off") return { dots: "", lines: "" };
  const gh = grid.spacing === "auto" ? autoStep(cam.sx, GRID_PX) : grid.spacing;
  const gv = grid.spacing === "auto" ? autoStep(cam.sy, GRID_PX) : grid.spacing;
  if (!(gh * cam.sx >= MIN_DRAW_PX && gv * cam.sy >= MIN_DRAW_PX)) return { dots: "", lines: "" };
  const r = rangeOf(cam, size);
  const hs = ticksIn(r.h0, r.h1, gh);
  const vs = ticksIn(r.v0, r.v1, gv);
  if (grid.style === "lines") {
    const d = [...hs.map((h) => `M${toPx(cam, size, h, 0)[0] + M.l} ${M.t}V${M.t + size.h}`), ...vs.map((v) => `M${M.l} ${toPx(cam, size, 0, v)[1] + M.t}H${M.l + size.w}`)].join("");
    return { dots: "", lines: d };
  }
  if (hs.length * vs.length > MAX_DOTS) return { dots: "", lines: "" };
  let d = "";
  for (const h of hs) for (const v of vs) {
    const [x, y] = toPx(cam, size, h, v);
    d += `M${(x + M.l).toFixed(1)} ${(y + M.t).toFixed(1)}h0.01`;
  }
  return { dots: d, lines: "" };
}

function MapAxes({ map, cam, size, M, fonts, box }: { map: HotspotMap; cam: Cam2; size: Size; M: Gutters; fonts: ViewFonts; box: [number, number, number, number] | null }) {
  const r = rangeOf(cam, size);
  const { th, tv } = axisPlan(cam, size, fonts);
  const at = textPlaces(fonts);
  const h = map.hover.h;
  const v = map.hover.v;
  return (
    <svg className="view-axes" width={size.w + M.l + M.r} height={size.h + M.t + M.b} aria-hidden="true">
      <path className="view-axis-line" d={`M${M.l} ${M.t}V${M.t + size.h}H${M.l + size.w}`} />
      {ticksIn(r.h0, r.h1, th).map((x) => {
        const px = toPx(cam, size, x, 0)[0] + M.l;
        return (
          <g key={`h${x}`}>
            <path className="view-axis-line" d={`M${px} ${M.t + size.h}v${at.tickLen}`} />
            <text className="view-tick" x={px} y={M.t + size.h + at.tickBase} textAnchor="middle">
              {formatTick(x, th)}
            </text>
          </g>
        );
      })}
      {ticksIn(r.v0, r.v1, tv).map((y) => {
        const py = toPx(cam, size, 0, y)[1] + M.t;
        return (
          <g key={`v${y}`}>
            <path className="view-axis-line" d={`M${M.l - at.tickLen} ${py}h${at.tickLen}`} />
            <text className="view-tick" x={M.l - at.labelGap} y={py + at.vTickDy} textAnchor="end">
              {formatTick(y, tv)}
            </text>
          </g>
        );
      })}
      <text className="view-axis-name" x={M.l + size.w / 2} y={M.t + size.h + at.nameBase} textAnchor="middle">
        {`${h.name} (${h.unit})`}
      </text>
      <text className="view-axis-name" transform={`translate(${at.nameX} ${M.t + size.h / 2}) rotate(-90)`} textAnchor="middle">
        {`${v.name} (${v.unit})`}
      </text>
      {box !== null && <rect className="view-box" data-box="" x={Math.min(box[0], box[2]) + M.l} y={Math.min(box[1], box[3]) + M.t} width={Math.abs(box[2] - box[0])} height={Math.abs(box[3] - box[1])} />}
    </svg>
  );
}

// The words the status line says about the frame (client words, as the
// View's status words are; the numbers and names the engine's).
function statusOf(map: HotspotMap, want: Want, moved: boolean, held: ZoomEnd, precision: number): string {
  if (held !== null) return zoomLimitText(held);
  const keys = "drag to pan, wheel or a drawn box to zoom";
  if (moved) return `F fits the domain · H frames the hot spots · ${keys}`;
  if (want === "fit") return map.noHot !== null ? `Opened at Fit: ${map.noHot}` : `At Fit: the domain · H frames the hot spots · ${keys}`;
  const b = map.hotExtent;
  if (b === null) return `Opened at Fit: ${map.noHot ?? ""}`;
  const f = (x: number) => formatNumber(x, precision).replace("-", "−");
  return `Opened on the hot spots: their box, ${map.hover.h.name} ${f(b[0])} to ${f(b[1])} ${map.hover.h.unit}, ${map.hover.v.name} ${f(b[2])} to ${f(b[3])} ${map.hover.v.unit}, with half its size around it · F fits the domain · ${keys}`;
}

interface TileProps {
  map: HotspotMap;
  mem: MapMemory;
  setMem: (patch: Partial<MapMemory>) => void;
  scene: SceneState;
  draw: string;
  onCam: (cam: Cam2 | null, size: Size | null) => void;
}

// The map's one tile: the canvas of its own renderer under the axes, the
// grid, the hover outline and readout.
function MapTile({ map, mem, setMem, scene, draw, onCam }: TileProps) {
  const theme = useApp((s) => s.prefs.theme);
  const mode = useEffectiveMode(theme);
  const grid = useApp((s) => s.prefs.grid);
  const precision = useApp((s) => s.prefs.precision);
  const plotScale = useApp((s) => s.prefs.plotTextScale) / PLOT_TEXT_SCALE.base;
  const fonts = useMemo(() => viewFonts(plotScale), [plotScale]);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const size = useSize(plotRef);
  const [gl, setGl] = useState<ViewRenderer | null>(null);
  const [glProblem, setGlProblem] = useState<string | null>(null);
  const [hover, setHover] = useState<{ cell: MapCell; at: [number, number] } | null>(null);
  const [box, setBox] = useState<[number, number, number, number] | null>(null);
  const [held, setHeld] = useState<ZoomEnd>(null);
  const drag = useRef<{ mode: "pan" | "box"; x: number; y: number; cam: Cam2 } | null>(null);

  const view: ViewInfo | null = scene.scene?.views.find((v) => v.id === map.metal.view) ?? null;
  // Fit: the domain of the map's view, padded as the View pads it; with no
  // metal drawn, the map's own extent
  const fitExtent = view?.extent_mm ?? map.extent;
  const fitted = useMemo(() => fit2d(fitExtent, size, false), [fitExtent, size]);
  const hot = useMemo(() => hotFrame(map), [map]);
  const cam = mem.cam ?? (size === null ? null : mem.want === "hot" && hot !== null ? frameCam(hot, size) : fitted);
  const M = useGutters(map, cam, size, fonts);
  const now = useRef({ cam, size, fit: fitted });
  now.current = { cam, size, fit: fitted };
  useEffect(() => onCam(cam, size), [cam, size, onCam]);

  // the renderer, its own, made once and disposed with the tile
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) return;
    if (typeof WebGL2RenderingContext === "undefined") {
      setGlProblem(NO_WEBGL_MAP);
      return;
    }
    let disposed = false;
    let made: ViewRenderer | null = null;
    import("../viewport/gl").then(
      (m) => {
        if (disposed) return;
        try {
          made = m.createRenderer(canvas, () => undefined);
          setGl(made);
        } catch (e) {
          setGlProblem(`The map cannot be drawn: WebGL could not start (${e instanceof Error ? e.message : String(e)}).`);
        }
      },
      (e: unknown) => setGlProblem(rendererProblem("The map", e)),
    );
    return () => {
      disposed = true;
      made?.dispose();
    };
  }, []);

  const palette = useMemo(() => (scene.scene === null ? null : viewPalette(scene.scene, mode, null)), [scene.scene, mode]);
  const section: Section2d | null = useMemo(() => {
    const s = scene.scene;
    if (s === null) return null;
    const declared = draw === AS_DESIGNED ? (s.arrays.declared?.[map.metal.view] ?? null) : null;
    return declared ?? s.arrays.sections[map.metal.view] ?? null;
  }, [scene.scene, draw, map.metal.view]);
  const inks = drapeInks(mode);
  const layers = useMemo<Layers>(() => {
    const gray = palette?.metal ?? null;
    const axis = palette?.axis ?? null;
    const { cells, fill } = metalFill2d(section, gray, 1);
    const edge = axis === null ? null : { colors: [axis], dash: null };
    const outlines = section === null ? {} : outlineLayers(section.runs, () => edge, palette?.split ?? 0, null).layers;
    const paths = mem.paths ? mapPathsLayer(map, inks.line) : null;
    return {
      field: hotCellsLayer(map, stopsIn(map, mode)),
      cells,
      fill,
      ...outlines,
      casing: casingLayer(paths, inks.casing, LINE.path_casing_width, LINE.path_casing_alpha),
      paths,
    };
  }, [map, mode, section, palette, mem.paths, inks.line, inks.casing]);

  // drawn at the next frame after any change of layers, camera or size
  useEffect(() => {
    if (gl === null) return;
    gl.setLayers(TILE_ID, "2d", layers);
    const id = requestAnimationFrame(() => {
      const { cam: c, size: s } = now.current;
      const el = plotRef.current;
      if (c === null || s === null || el === null) return;
      gl.render([{ id: TILE_ID, el, kind: "2d", range: rangeOf(c, s) }]);
    });
    return () => cancelAnimationFrame(id);
  }, [gl, layers, cam, size, M]);

  const setCam = useCallback((next: Cam2 | null) => setMem({ cam: next }), [setMem]);
  const zoomTo = (z: { cam: Cam2; held: ZoomEnd }) => {
    setCam(z.cam);
    setHeld(z.held);
  };

  useEffect(() => {
    const el = plotRef.current;
    if (el === null) return;
    const onWheel = (e: WheelEvent) => {
      const { cam: c, size: s, fit } = now.current;
      if (c === null || s === null) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const z = zoomAtLimited(c, s, e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP, e.clientX - r.left, e.clientY - r.top, fit);
      setMem({ cam: z.cam });
      setHeld(z.held);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [setMem]);

  const hoverAt = (x: number, y: number) => {
    const { cam: c, size: s } = now.current;
    if (c === null || s === null) return;
    const [h, v] = fromPx(c, s, x, y);
    const cell = cellAt(map, h, v);
    setHover(cell === null ? null : { cell, at: [x, y] });
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || cam === null) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const r = e.currentTarget.getBoundingClientRect();
    setHover(null);
    drag.current = { mode: e.shiftKey ? "box" : "pan", x: e.clientX - r.left, y: e.clientY - r.top, cam };
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    const d = drag.current;
    if (d === null) hoverAt(x, y);
    else if (d.mode === "pan") setCam(pan2d(d.cam, x - d.x, y - d.y));
    else setBox([d.x, d.y, x, y]);
  };
  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    drag.current = null;
    setBox(null);
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    if (d?.mode === "box" && size !== null && e.type === "pointerup" && isBox(d.x, d.y, x, y)) zoomTo(boxZoomLimited(d.cam, size, d.x, d.y, x, y, false, fitted));
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
    const zoom = k === "+" || k === "=" ? ZOOM_STEP : k === "-" || k === "_" ? 1 / ZOOM_STEP : null;
    let done = true;
    if (k === "f" || k === "F") {
      setMem({ want: "fit", cam: null });
      setHeld(null);
    } else if ((k === "h" || k === "H") && map.hotExtent !== null) {
      setMem({ want: "hot", cam: null });
      setHeld(null);
    } else if (k === "p" || k === "P") setMem({ paths: !mem.paths });
    else if (k === "Escape" && hover !== null) setHover(null);
    else if (step !== undefined && cam !== null && size !== null) setCam(pan2d(cam, -step[0]! * size.w * PAN_STEP, -step[1]! * size.h * PAN_STEP));
    else if (zoom !== null && cam !== null && size !== null) zoomTo(zoomAtLimited(cam, size, zoom, size.w / 2, size.h / 2, fitted));
    else done = false;
    if (!done) return;
    e.preventDefault();
    e.stopPropagation();
  };
  // M maximizes or restores the tile, Escape restores it (after the plot's
  // own Escape has cleared a hover readout): the View's maximize keys, taken
  // anywhere in the tile, its maximize button included.
  const toggleMax = () => setMem({ max: !mem.max });
  const onTileKeyDown = (e: React.KeyboardEvent<HTMLElement>) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "m" || e.key === "M") toggleMax();
    else if (e.key === "Escape" && mem.max) setMem({ max: false });
    else return;
    e.preventDefault();
    e.stopPropagation();
  };

  const plan = cam !== null && size !== null ? gridPath(cam, size, grid, M) : { dots: "", lines: "" };
  const cut = view?.cut?.text ?? null;
  const viewLabel = view?.label ?? map.metal.view;
  const stamp = scene.scene?.draw?.stamp_labels?.[draw]?.text ?? null;
  const sub = map.metal.drawn ? (cut !== null ? `${viewLabel} · ${cut}` : viewLabel) : map.metal.reason;
  const outline = hover !== null && cam !== null && size !== null ? [toPx(cam, size, hover.cell.h[0], hover.cell.v[1]), toPx(cam, size, hover.cell.h[1], hover.cell.v[0])] : null;
  const label = `${map.hover.h.name}–${map.hover.v.name} map. ${statusOf(map, mem.want, mem.cam !== null, held, precision)}. Arrows pan, plus and minus zoom, F or a double-click fits the domain, H frames the hot spots, P shows the paths, M maximizes or restores the map, Escape restores.`;
  return (
    <div className="hotspot-stage view-stage" data-maximized={mem.max || undefined}>
      <canvas className="view-canvas" ref={canvasRef} aria-hidden="true" />
      <figure className="view-tile hotspot-tile" data-view={map.metal.view} aria-label="Hot-spot map" onKeyDown={onTileKeyDown}>
        <div className="view-caption">
          <div className="view-caption-main">
            <span className="view-label">{viewLabel}</span>
            {sub !== null && <span className="view-sub" title={sub} data-map-sub="">{sub}</span>}
          </div>
          {stamp !== null && map.metal.drawn && <span className="hotspot-stamp" data-stamp="">{stamp}</span>}
          <span className="view-scale" data-badge="">{scaleBadge(cam, map.hover.h.name, map.hover.v.name, false)}</span>
          <MaxButton on={mem.max} label={mem.max ? "Restore the map (M or Esc)" : "Maximize the map (M)"} toggle={toggleMax} />
        </div>
        <div className="view-body">
          <svg className="view-grid" aria-hidden="true" width="100%" height="100%">
            {plan.dots !== "" && <path className="grid-dot-path" d={plan.dots} />}
            {plan.lines !== "" && <path className="grid-line" d={plan.lines} />}
          </svg>
          <div
            className="view-plot"
            ref={plotRef}
            tabIndex={0}
            role="group"
            aria-roledescription="map"
            aria-label={label}
            data-map-plot=""
            style={{ left: M.l, right: M.r, top: M.t, bottom: M.b }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onPointerLeave={() => setHover(null)}
            onDoubleClick={() => {
              setMem({ want: "fit", cam: null });
              setHeld(null);
            }}
            onKeyDown={onKeyDown}
          />
          {cam !== null && size !== null && <MapAxes map={map} cam={cam} size={size} M={M} fonts={fonts} box={box} />}
          {cam !== null && size !== null && (
            <div className="view-pick-layer" style={{ left: M.l, right: M.r, top: M.t, bottom: M.b }}>
              {outline !== null && (
                <svg className="hotspot-hover" width={size.w} height={size.h} aria-hidden="true">
                  <rect x={outline[0]![0]} y={outline[0]![1]} width={outline[1]![0] - outline[0]![0]} height={outline[1]![1] - outline[0]![1]} />
                </svg>
              )}
              {hover !== null && drag.current === null && <HoverTip hover={{ at: hover.at, lines: hoverLines(map, hover.cell, precision) }} width={size.w} />}
            </div>
          )}
          {glProblem !== null && (
            <p className="view-gl-problem" role="note">
              {glProblem}
            </p>
          )}
        </div>
      </figure>
      <p className="hotspot-status" role="status" data-map-status="">
        {statusOf(map, mem.want, mem.cam !== null, held, precision)}
      </p>
    </div>
  );
}

// The legend row: the engine's scale whole (its title, the floor and the
// hottest at its ends, the floor's basis), the metal and the paths.
function MapLegend({ map, draw, metal, paths }: { map: HotspotMap; draw: string; metal: boolean; paths: boolean }) {
  const theme = useApp((s) => s.prefs.theme);
  const mode = useEffectiveMode(theme);
  const precision = useApp((s) => s.prefs.precision);
  const stops = stopsIn(map, mode);
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const gray = scene === null ? null : viewPalette(scene, mode, null).metal;
  const inks = drapeInks(mode);
  return (
    <div className="hotspot-legend" data-map-legend="">
      <span className="hotspot-legend-title" data-scale-title="">
        {map.legend.title}
      </span>
      <span className="hotspot-scale">
        <span className="hotspot-scale-bar" style={{ background: `linear-gradient(to right, ${stops.join(", ")})` }} aria-hidden="true" />
        <span className="hotspot-scale-ends num">
          <span>{formatNumber(map.floor, precision)}</span>
          <span>{map.hottest === null ? "—" : formatNumber(map.hottest, precision)}</span>
        </span>
      </span>
      <span className="hotspot-legend-item">{map.legend.floor}</span>
      {metal && map.legend.metal[draw] !== undefined && (
        <span className="hotspot-legend-item">
          <span className="hotspot-swatch" style={{ background: gray ?? undefined }} aria-hidden="true" />
          {map.legend.metal[draw]}
        </span>
      )}
      {paths && (
        <span className="hotspot-legend-item">
          <span className="hotspot-path-sample" style={{ background: inks.line, boxShadow: `0 0 0 1.5px ${inks.casing}` }} aria-hidden="true" />
          {map.legend.paths}
        </span>
      )}
    </div>
  );
}

// Export CSV: the result's tables, every row, as every result tab writes
// them.
function ExportCsv({ result }: { result: Record<string, unknown> }) {
  const transport = useApp((s) => s.transport);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = typeof result["run"] === "string" ? result["run"] : "hotspots";
  const save = async () => {
    setBusy(true);
    setProblem(null);
    try {
      const tables = await resultTablesOf(transport, "analysis.hotspots", result);
      const head = [`analysis.hotspots · run “${run}”`, ...notesOf(result).map((n) => n.text)];
      saveCsv(csvOf(tables, head), `${run.replace(/[^\w.-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60)}_hotspots.csv`);
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <CmdButton action="export-csv" label="Export CSV" disabledReason={busy ? "writing the CSV" : null} onClick={() => void save()}>
        Export CSV
      </CmdButton>
      {problem !== null && (
        <span role="alert" className="field-error small">
          The CSV could not be written: {problem}
        </span>
      )}
    </>
  );
}

// Capture: analysis.hotspots asked again with the map's own arguments and a
// capture block (the framed region, the theme, the Plot and view text, the
// Draw and the View's cuts, the paths as shown); the engine's static
// renderer draws the PNG, sent to this computer as every door sends a file
// (saveToComputer, R26): the command names the PNG, so it runs first and the
// system's Save dialog, where the browser has one, opens with that name.
function Capture({ args, frame, draw, cuts, paths }: { args: Record<string, unknown> | null; frame: number[] | null; draw: string; cuts: unknown; paths: boolean }) {
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const theme = useApp((s) => s.prefs.theme);
  const mode = useEffectiveMode(theme);
  const textScale = useApp((s) => s.prefs.plotTextScale) / PLOT_TEXT_SCALE.base;
  const door = useToComputer();
  const label = `Capture${savePickerFound() ? "…" : ""}`;
  const reason = args === null ? "the request this map answered is not known; map it again to capture it" : frame === null ? "the map is not drawn yet" : door.busy ? "drawing the capture" : null;
  const capture = () => {
    if (args === null || frame === null) return;
    const block = { frame, theme: mode, text_scale: textScale, draw, paths, ...(cuts !== undefined ? { cut_mm: cuts } : {}) };
    let name: string | null = null;
    void door.start({
      transport,
      command: HOTSPOTS_COMMAND,
      commandFirst: true,
      produce: async () => {
        const got = await produceBytes(send, HOTSPOTS_COMMAND, { ...args, capture: block });
        if (!("problem" in got)) name = got.filename;
        return got;
      },
      local: () => (name === null ? Promise.resolve({ problem: `${HOTSPOTS_COMMAND} named no file` }) : askLocal(send, { for_command: HOTSPOTS_COMMAND, name })),
    });
  };
  return (
    <>
      <CmdButton action="capture" label={label} disabledReason={reason} onClick={capture}>
        {label}
      </CmdButton>
      <ToComputerLine door={door} history={null} />
    </>
  );
}

const HOTSPOTS_COMMAND = "analysis.hotspots";

// The Hotspots tab's body for a result that carries the engine's map.
export function HotspotsResult({ result, precision }: { result: Record<string, unknown>; precision: number }) {
  const loaded = useMapData(result);
  const map = loaded.kind === "ok" ? loaded.map : null;
  const [mem, setMemState] = useState<MapMemory>(() => memoryOf(result, null));
  useEffect(() => {
    if (map !== null) setMemState({ ...memoryOf(result, map) });
  }, [result, map]);
  const setMem = useCallback(
    (patch: Partial<MapMemory>) => {
      const next = { ...memoryOf(result, map), ...patch };
      memory.set(result, next);
      setMemState(next);
    },
    [result, map],
  );
  const scene = useMapScene(map);
  const draw = useDraw();
  const args = useApp((s) => s.analysisArgs("hotspots"));
  const [frame, setFrame] = useState<number[] | null>(null);
  const onCam = useCallback((cam: Cam2 | null, size: Size | null) => {
    if (cam === null || size === null) setFrame(null);
    else {
      const r = rangeOf(cam, size);
      setFrame([r.h0, r.h1, r.v0, r.v1]);
    }
  }, []);
  const rest = useMemo(() => Object.fromEntries(Object.entries(result).filter(([k]) => k !== "map")), [result]);
  const summary = typeof result["summary"] === "string" ? result["summary"] : null;
  const tabular = hasTables("analysis.hotspots", result);
  const onMap = mem.table && tabular ? "Fit, Hot spots and Paths act on the map; disabled in the Table view" : map === null ? "the map is not read yet" : null;
  const hotWhy = onMap ?? map?.noHot ?? null;
  // maximized only while the map is drawn (the Table view keeps the choice
  // for when the map is shown again)
  const maxed = mem.max && !(mem.table && tabular) && loaded.kind === "ok";
  return (
    <>
      <div className="result-actions">
        <CmdButton action="map-fit" label="Fit" disabledReason={onMap} pressed={mem.want === "fit" && mem.cam === null} onClick={() => setMem({ want: "fit", cam: null })}>
          Fit
        </CmdButton>
        <CmdButton action="map-hot" label="Hot spots" disabledReason={hotWhy} pressed={mem.want === "hot" && mem.cam === null} onClick={() => setMem({ want: "hot", cam: null })}>
          Hot spots
        </CmdButton>
        <CmdButton action="map-paths" label="Paths" disabledReason={onMap} pressed={mem.paths} onClick={() => setMem({ paths: !mem.paths })}>
          Paths
        </CmdButton>
        <span className="muted small hotspot-keys">F fits the domain · H frames the hot spots · P the paths · {maxed ? "M or Esc restores" : "M maximizes"}</span>
        {tabular && (
          <CmdButton action="table-view" label="Table view" pressed={mem.table} onClick={() => setMem({ table: !mem.table })}>
            Table view
          </CmdButton>
        )}
        {tabular && <ExportCsv result={result} />}
        <Capture args={args} frame={mem.table && tabular ? null : frame} draw={draw} cuts={scene.args["cut_mm"]} paths={mem.paths} />
      </div>
      {summary !== null && !maxed && (
        <p className="result-subtitle">
          <span className="result-what" data-summary="">
            {summary}
          </span>
        </p>
      )}
      {scene.problem !== null && (
        <p className="problem" role="alert">
          The map's metal could not be read (view.scene): {scene.problem}
        </p>
      )}
      {mem.table && tabular ? (
        <PlotTableView command="analysis.hotspots" result={result} />
      ) : loaded.kind === "loading" ? (
        <p className="muted">Reading the map.</p>
      ) : loaded.kind === "error" ? (
        <p className="problem" role="alert">
          The map could not be read: {loaded.message}
        </p>
      ) : (
        <>
          <MapTile map={loaded.map} mem={mem} setMem={setMem} scene={scene} draw={draw} onCam={onCam} />
          <MapLegend map={loaded.map} draw={draw} metal={loaded.map.metal.drawn && scene.scene !== null} paths={mem.paths} />
        </>
      )}
      <ResultNotes result={result} hidden={maxed} />
      <details className="form-help" hidden={maxed}>
        <summary>Everything analysis.hotspots returned, besides the map</summary>
        <Readout value={rest} precision={precision} />
      </details>
    </>
  );
}
