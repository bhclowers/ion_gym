// The View tab: the toolbar (layout, the engine's views as tabs, Show,
// Stretch, Fit, the display grid), banners, the view tiles and the legend
// and status row. What is drawn comes from the engine (view.scene); every
// label, unit, axis name, color, stamp and reason is the engine's. One WebGL
// canvas lies over the tiles and draws each tile in its own viewport; the
// axes, ticks and grid are HTML over and under it. Theme, layer and stretch
// changes redraw and send nothing to the engine.

import { IconLayoutBoardSplit, IconLayoutGrid, IconSquare } from "@tabler/icons-react";
import { createContext, useCallback, useContext, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { formatNumber } from "../format";
import { useEffectiveMode } from "../state/appearance";
import { useApp, useAppStore } from "../state/context";
import { GRID_STYLES, GRID_STYLE_LABEL, PLOT_TEXT_SCALE, VIEW_LAYOUTS, VIEW_LAYOUT_LABEL, glowDrawn, glowOf, pathRuleOf, type GridPrefs, type ViewLayout } from "../state/prefs";
import { TRIAD_BOX, axisPlan, fitMarkText, guttersFor, keptLabels, markSide, sameGutters, textPlaces, triadScale, widerGutters, viewFonts, type Gutters, type ViewFonts } from "../viewport/axisText";
import { sceneKeyOf } from "../state/viewData";
import { WHOLE_ASSEMBLY, showOf } from "../state/viewShow";
import { fieldArgsOf, fieldOff, fieldSettingsOf } from "../state/fieldLayer";
import { FIELD_CONTROLS, contourInkOf, withPathPalette, type ColorChoices } from "../state/colorChoices";
import {
  assemblyMarks3d,
  authoredLayer,
  contourLayer,
  edgesAt,
  fieldCellsLayer,
  fieldRingsLayer,
  framesLayer,
  marksLayer2d,
  marksLayer3d,
  meshFillLayers,
  metalFill2d,
  outlineLayers,
  casingWanted,
  pathCasing,
  pathGlowLayer,
  pathLayers,
  pathsAsDrawn,
  scaleColorOf,
  seamsLayer2d,
  segmentRuns,
  stageLabels,
  stageLayers,
  stageMeshLayers,
  stageOverLayers,
  stagePaintOf,
  type Layers,
  type MarkLabel,
  type PathRule,
  type PathsAsDrawn,
} from "../viewport/build";
import { AS_DESIGNED, AS_SOLVED, NOTHING_UNDER, PATH_TOKENS, densityDrawn, metalLineOpacityOf, metalOpacityOf } from "../state/pathLook";
import { livePickOf, liveShownOf, type LiveShown } from "../state/livePaths";
import { DensityLegend, LiveBadge, NO_LIVE, densityStatusOf, useDensityLayers, useLiveLayers } from "./LiveDensity";
import { ColorsMenuButton, MetalMenuButton, useDraw, useMetalLook } from "./MetalMenu";
import { PathsMenuButton, pathDrawOf, usePathLook } from "./PathsMenu";
import {
  GRID_PX,
  PAN_STEP,
  ZOOM_STEP,
  autoStep,
  boxZoomLimited,
  fit2d,
  formatTick,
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
import { TURN_STEP_DEG, PRESETS, PRESET_LABEL, arrowAction3d, boxStep3d, frame3d, presetPose, screenBasis, type Preset3d } from "../viewport/camera3d";
import type { GlFrame, ViewRenderer } from "../viewport/gl";
import { ViewMotion, slowFrameNote, type MotionInput } from "../viewport/motion";
import { activeViewOf, maximizable, steppedView, tilesOf, type Tile } from "../viewport/layout";
import { FLYING_DIM, LINE, dashOf, metalLighting, pick, rgbOf, viewPalette, type OutlineStyle, type ViewPalette } from "../viewport/palette";
import type { DcLegend, DensityData, EachItem, EachLegend, EachRest, FieldData, PathsData, PickEntry, SceneData, StageKeyed, ViewCut, ViewInfo } from "../viewport/sceneTypes";
import { EntryColorMenu } from "./ColorPick";
import { VIEW_NOTES, drawnStampLabel, rendererProblem, shownBanners, stalePathsNote, viewStateOf, type Banner } from "../viewport/status";
import { CmdButton } from "./CmdButton";
import { MESH_PREVIEW_DECK, MESH_SOURCE } from "../state/meshes";
import { MeshShowChoice } from "./panels/MeshesObjects";
import { CutStepper, FieldBanner, FieldLegend, FieldMenuButton, ShowFieldToggles, fieldShownOf, fieldToggleKey, stopsOf, useColorChoices, type FieldShown } from "./FieldLayer";
import { MaxButton } from "./MaxButton";
import { ToolbarMenu } from "./ToolbarMenu";
import { ICON_SIZE, ICON_STROKE } from "./ui";
import { fromPx } from "../viewport/camera2d";
import { cut3dOf, type ViewPick } from "../state/pick";
import type { Selection } from "../state/deck";
import { HoverFrames, onePath, pathOfIon, pathOfRecord, projectorOf, recordCoords, recordGrid, screenIndexOf, snapCut, stepIon, type Px, type ScreenIndex } from "../viewport/pick";
import {
  CLICK_PX,
  CUT_SHIFT_NODES,
  CutMenuButton,
  HoverTip,
  MarksOverlay,
  SelectionCard,
  axisCutOf,
  bracketBoxes,
  bracketPath,
  capOutlineLayers,
  cutHandlePoint,
  cutPlaneLayer,
  hover2d,
  hover3d,
  hoveredLayer,
  pickedLayers,
  probeLines,
  useClearPick,
  useProbe,
  useProbeSelects,
  type Hover,
} from "./ViewPick";

const NO_FRAMES: FieldData["cutFrames"] = [];

// The smallest display grid spacing drawn at all, and the most dots drawn.
const MIN_DRAW_PX = 4;
const MAX_DOTS = 6000;
// The axis triad's arm, in CSS pixels.
const TRIAD_PX = 16;

const LAYOUT_ICON: Record<ViewLayout, typeof IconSquare> = {
  single: IconSquare,
  four: IconLayoutGrid,
  large3: IconLayoutBoardSplit,
};

export const NO_WEBGL = "WebGL 2 is not available in this browser, so the electrodes cannot be drawn here; the views' captions, axes and the status still read.";

function isAxial(v: ViewInfo): boolean {
  return v.h_axis?.axial === true || v.v_axis?.axial === true;
}

function isTextTarget(t: EventTarget | null): boolean {
  return t instanceof HTMLElement && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName));
}

// The size of an element in CSS pixels, followed as it changes.
function useSize(ref: React.RefObject<HTMLElement>): Size | null {
  const [size, setSize] = useState<Size | null>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el === null) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      setSize((s) => (s !== null && s.w === r.width && s.h === r.height ? s : { w: r.width, h: r.height }));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

// ---------------------------------------------------------------- stage

interface StageApi {
  gl: ViewRenderer | null;
  // Draws every view at the next frame (anything but a camera motion:
  // layers, data, theme, size, a preset or Fit).
  requestRender(): void;
  // A view's camera changed by an input (viewport/motion.ts): drawn as
  // moving, only that view, until it rests; then every view at full
  // quality. A change that is not motion is drawn as requestRender does.
  moved(id: string, input: MotionInput): void;
  // A drag on a view starts and ends (a 2-D pan; the 3-D orbit controls
  // report theirs through the renderer).
  grab(id: string): void;
  release(id: string): void;
  // The view is put at rest now and every view drawn (a preset, Fit).
  still(id: string): void;
  // A tile's current frame (its plot element and camera), read at draw time.
  register(id: string, frame: () => GlFrame | null): () => void;
  // Called when a 3-D tile's camera moves under the pointer.
  onCamera(id: string, fn: () => void): () => void;
  // Z is held: a drag on a view draws a zoom box (read at the press).
  boxKey(): boolean;
}

// The zoom box's key: Z, held (with or without Shift).
function isBoxKey(e: KeyboardEvent): boolean {
  return e.key === "z" || e.key === "Z";
}

// Z held anywhere but a text field arms the zoom box on every view; with
// Ctrl, Cmd or Alt it is another shortcut (Ctrl/Cmd Z undoes) and arms
// nothing. Released, or the window losing focus, it disarms. The stage marks
// itself while armed (data-zoom-box: the crosshair over the views).
function useBoxKey(): { held: boolean; ref: React.MutableRefObject<boolean> } {
  const [held, setHeld] = useState(false);
  const ref = useRef(false);
  useEffect(() => {
    const set = (on: boolean) => {
      ref.current = on;
      setHeld(on);
    };
    const down = (e: KeyboardEvent) => {
      if (isBoxKey(e) && !e.ctrlKey && !e.metaKey && !e.altKey && !isTextTarget(e.target)) set(true);
    };
    const up = (e: KeyboardEvent) => {
      if (isBoxKey(e)) set(false);
    };
    const blur = () => set(false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, []);
  return { held, ref };
}

const StageContext = createContext<StageApi | null>(null);

function useStage(): StageApi {
  const s = useContext(StageContext);
  if (s === null) throw new Error("a view tile is used outside the view stage");
  return s;
}

function Stage({ ids, children }: { ids: string[]; children: ReactNode }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [gl, setGl] = useState<ViewRenderer | null>(null);
  const [glProblem, setGlProblem] = useState<string | null>(null);
  const frames = useRef(new Map<string, () => GlFrame | null>());
  const cameraFns = useRef(new Map<string, () => void>());
  const raf = useRef<number | null>(null);
  const glRef = useRef<ViewRenderer | null>(null);
  // What the next frame draws: every view, or only the moving ones.
  const want = useRef<{ all: boolean; views: Set<string> }>({ all: false, views: new Set() });
  const motion = useRef<ViewMotion | null>(null);
  const clientNote = useApp((s) => s.clientNote);
  const lastSlow = useRef(-Infinity);
  const boxKey = useBoxKey();
  const boxKeyRef = boxKey.ref;

  const frame = useCallback(() => {
    if (glRef.current === null || raf.current !== null) return;
    raf.current = requestAnimationFrame(() => {
      raf.current = null;
      const r = glRef.current;
      if (r === null) return;
      const { all, views } = want.current;
      want.current = { all: false, views: new Set() };
      const list = [...frames.current.values()].map((f) => f()).filter((f): f is GlFrame => f !== null);
      const moving = motion.current?.moving() ?? new Set<string>();
      const t0 = performance.now();
      if (all) r.render(list, moving.size > 0 ? { moving } : {});
      else r.render(list, { moving, only: views });
      // A slow frame is measured where the viewer feels it: the time until
      // the browser's next frame (the GPU's work included), not only the
      // time to submit. One line in Activity (and so in Copy diagnostics)
      // at most every few seconds.
      const s = r.stats;
      requestAnimationFrame(() => {
        if (s === null) return;
        const note = slowFrameNote(performance.now() - t0, s, window.devicePixelRatio || 1, t0, lastSlow.current);
        if (note === null) return;
        lastSlow.current = t0;
        clientNote("warning", note);
      });
    });
  }, [clientNote]);
  const requestRender = useCallback(() => {
    want.current.all = true;
    frame();
  }, [frame]);
  // A view at rest is drawn with every other at full quality.
  motion.current ??= new ViewMotion(
    {
      frame: (cb) => requestAnimationFrame(cb),
      cancelFrame: (id) => cancelAnimationFrame(id),
      after: (ms, cb) => window.setTimeout(cb, ms),
      cancelAfter: (id) => window.clearTimeout(id),
    },
    () => requestRender(),
  );
  const moved = useCallback(
    (id: string, input: MotionInput) => {
      if (motion.current?.moved(id, input) !== true) {
        requestRender();
        return;
      }
      want.current.views.add(id);
      frame();
    },
    [frame, requestRender],
  );
  const still = useCallback(
    (id: string) => {
      motion.current?.stop(id);
      requestRender();
    },
    [requestRender],
  );
  useEffect(() => () => motion.current?.dispose(), []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) return;
    if (typeof WebGL2RenderingContext === "undefined") {
      setGlProblem(NO_WEBGL);
      return;
    }
    let disposed = false;
    let made: ViewRenderer | null = null;
    import("../viewport/gl").then(
      (m) => {
        if (disposed) return;
        try {
          // the orbit controls' drag (or wheel notch) holds the view as
          // moving; a camera change outside one (a preset, Fit) is not
          made = m.createRenderer(canvas, (id, phase) => {
            if (phase === "start") motion.current?.grab(id);
            else if (phase === "end") motion.current?.release(id);
            else {
              cameraFns.current.get(id)?.();
              moved(id, "orbit");
            }
          });
          glRef.current = made;
          setGl(made);
        } catch (e) {
          setGlProblem(`The views cannot be drawn: WebGL could not start (${e instanceof Error ? e.message : String(e)}).`);
        }
      },
      (e: unknown) => setGlProblem(rendererProblem("The views", e)),
    );
    return () => {
      disposed = true;
      if (raf.current !== null) cancelAnimationFrame(raf.current);
      raf.current = null;
      glRef.current = null;
      made?.dispose();
    };
  }, [moved]);

  useEffect(() => {
    gl?.keepOnly(ids);
    requestRender();
  }, [gl, ids, requestRender]);

  // While Z is held a drag on the 3-D view draws the box, not an orbit.
  useEffect(() => {
    gl?.boxKey3d(boxKey.held);
  }, [gl, boxKey.held]);

  useEffect(() => {
    const el = stageRef.current;
    if (el === null || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => requestRender());
    ro.observe(el);
    return () => ro.disconnect();
  }, [requestRender]);

  const api = useMemo<StageApi>(
    () => ({
      gl,
      requestRender,
      moved,
      grab: (id) => motion.current?.grab(id),
      release: (id) => motion.current?.release(id),
      still,
      register: (id, f) => {
        frames.current.set(id, f);
        return () => {
          frames.current.delete(id);
        };
      },
      onCamera: (id, fn) => {
        cameraFns.current.set(id, fn);
        return () => cameraFns.current.delete(id);
      },
      boxKey: () => boxKeyRef.current,
    }),
    [gl, requestRender, moved, still, boxKeyRef],
  );

  return (
    <StageContext.Provider value={api}>
      <div className="view-stage" ref={stageRef} data-zoom-box={boxKey.held || undefined}>
        <canvas className="view-canvas" ref={canvasRef} aria-hidden="true" />
        {children}
      </div>
      {glProblem !== null && (
        <p className="view-gl-problem" role="note">
          {glProblem}
        </p>
      )}
    </StageContext.Provider>
  );
}

// ---------------------------------------------------------------- tiles

interface TileProps {
  tile: Tile;
  scene: SceneData;
  palette: ViewPalette;
  selected: number | null;
  deck: string;
  paths: PathsData | null;
  pathsOpacity: number;
  maximized: boolean;
  toggleMax: () => void;
  field: FieldShown;
  // A view's cut as last stated (by view.field, else view.scene).
  cutOf: (view: ViewInfo) => ViewCut | null;
  // A running flight's live paths over the run's, and the caption's badge
  // (board R8_Live_paths); the run's density, drawn in the 2-D views in
  // place of its paths (board R8_Density).
  live: LiveShown;
  density: DensityData | null;
  // The picking and cut keys (Esc, [ and ], comma and period); true when
  // the key was one of them.
  pickKey: (e: React.KeyboardEvent) => boolean;
  // The pinned point's readout (view.probe), or null.
  pinned: { view: string; h: number; v: number; lines: string[] } | null;
  // The Metal menu's Draw in force: the declared shapes (as_designed) or the
  // solver's grid (as_solved).
  draw: string;
}

// A press and release this close together is a click (a pick), not a drag.
function isClick(a: Px | null, x: number, y: number): boolean {
  return a !== null && Math.hypot(x - a[0], y - a[1]) <= CLICK_PX;
}

// A zoom box's corners, [x0, y0, x1, y1] in CSS px from the plot's top left.
type Box = [number, number, number, number];

// Listens, while a zoom box is dragged, for what cancels it: Escape (held
// from the view's own Escape, which would clear the pick or restore the
// layout), Z released for a box Z started, the window losing focus. Returns
// the listeners' removal.
function cancelBoxOn(byZ: boolean, cancel: () => void): () => void {
  const down = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    cancel();
  };
  const up = (e: KeyboardEvent) => {
    if (byZ && isBoxKey(e)) cancel();
  };
  window.addEventListener("keydown", down, true);
  window.addEventListener("keyup", up, true);
  window.addEventListener("blur", cancel);
  return () => {
    window.removeEventListener("keydown", down, true);
    window.removeEventListener("keyup", up, true);
    window.removeEventListener("blur", cancel);
  };
}

// A zoom box dragged on a view: drawn while dragged (`box`), the camera
// moved by the caller once, on release (`end` gives the box from the press
// to the release). A cancel drops the box and calls `onCancel`.
function useBoxDrag(onCancel: () => void) {
  const [box, setBox] = useState<Box | null>(null);
  const from = useRef<Px | null>(null);
  const unlisten = useRef<(() => void) | null>(null);
  const cancelled = useRef(onCancel);
  cancelled.current = onCancel;
  const stop = useCallback(() => {
    unlisten.current?.();
    unlisten.current = null;
    from.current = null;
    setBox(null);
  }, []);
  useEffect(() => () => unlisten.current?.(), []);
  const start = useCallback(
    (at: Px, byZ: boolean) => {
      stop();
      from.current = at;
      unlisten.current = cancelBoxOn(byZ, () => {
        stop();
        cancelled.current();
      });
    },
    [stop],
  );
  const move = useCallback((at: Px) => {
    const a = from.current;
    if (a !== null) setBox([a[0], a[1], at[0], at[1]]);
  }, []);
  const end = useCallback(
    (at: Px): Box | null => {
      const a = from.current;
      stop();
      return a === null ? null : [a[0], a[1], at[0], at[1]];
    },
    [stop],
  );
  const active = useCallback(() => from.current !== null, []);
  return { box, start, move, end, active };
}

// The 3-D cut's line in a section whose axis it crosses (CSS px from the
// plot's top left), at the cut or where it is being dragged.
function cutLineOf(cut: ViewCut | null, dragAt: number | null, onH: boolean, onV: boolean, cam: Cam2, size: Size): { a: Px; b: Px; handle: Px; dragging: boolean; text: string } | null {
  if (cut === null || (!onH && !onV)) return null;
  const at = dragAt ?? cut.at_mm;
  const node = snapCut(cut, at)?.node ?? cut.node;
  const dragging = dragAt !== null;
  const text = `${cut.name ?? cut.axis} ${formatNumber(at, 6)} mm (node ${node ?? ""})${dragging ? " · release to cut" : ""}`;
  if (onH) {
    const x = toPx(cam, size, at, 0)[0];
    return { a: [x, 0], b: [x, size.h], handle: [x, 8], dragging, text };
  }
  const y = toPx(cam, size, 0, at)[1];
  return { a: [0, y], b: [size.w, y], handle: [size.w - 8, y], dragging, text };
}

// The readout follows the pointer once per frame; while the camera moves it
// is hidden, and it is worked out again the frame after the camera rests
// (HoverFrames).
function useHoverFrame(compute: (at: Px) => Hover | null): { hover: Hover | null; move: (at: Px) => void; leave: () => void; cameraMoved: () => void } {
  const [hover, setHover] = useState<Hover | null>(null);
  const fn = useRef(compute);
  fn.current = compute;
  const [frames] = useState(
    () =>
      new HoverFrames(
        (cb) => requestAnimationFrame(cb),
        (id) => cancelAnimationFrame(id),
        (at) => setHover(fn.current(at)),
        () => setHover(null),
      ),
  );
  useEffect(() => () => frames.dispose(), [frames]);
  const move = useCallback((p: Px) => frames.move(p), [frames]);
  const leave = useCallback(() => frames.leave(), [frames]);
  const cameraMoved = useCallback(() => frames.cameraMoved(), [frames]);
  return { hover, move, leave, cameraMoved };
}

// The field layer as one 2-D view draws it: the field's colors on the
// viewer's scale of the kind view.field names, and its layers (shaded cells
// or rings, contour lines), Shading and Contours each as switched; none when
// the layer draws nothing on this view. Contours over shading take the
// engine's per-level ink (opaque), alone the scale color.
function useFieldLayers(field: FieldShown, viewId: string, palette: ViewPalette, choices: ColorChoices) {
  const data = field.drawn ? field.data : null;
  const fv = data?.views[viewId] ?? null;
  const drawn = fv !== null && fv.kind !== "none" ? fv : null;
  const shaded = field.settings?.shading === true;
  const lined = field.settings?.contours === true;
  const opacity = field.settings?.opacity ?? 1;
  const color = useMemo(() => (data === null ? null : scaleColorOf(stopsOf(data, palette.mode, choices), data.scale.lo, data.scale.hi)), [data, palette.mode, choices]);
  const fill = useMemo(() => {
    if (drawn === null || color === null || !shaded || drawn.values === null) return null;
    if (drawn.kind === "cells" && drawn.extent !== null) return fieldCellsLayer(drawn.values, drawn.extent, color, opacity);
    if (drawn.kind === "rings" && drawn.positions !== null && drawn.index !== null && drawn.vertexNode !== null) return fieldRingsLayer(drawn.positions, drawn.index, drawn.vertexNode, drawn.values, color, opacity);
    return null;
  }, [drawn, color, shaded, opacity]);
  const contours = useMemo(() => {
    if (!lined || drawn === null || color === null || data === null || drawn.segments === null || drawn.segmentLevel === null) return null;
    const levels = data.lines.levels;
    const span = data.scale.hi - data.scale.lo;
    const ink = shaded ? contourInkOf(data.scale.kind, palette.mode, opacity, choices) : null;
    const colorOf = (i: number) => {
      const lv = levels[i];
      if (lv === undefined) return null;
      if (!shaded) return color(lv);
      return ink === null ? null : rgbOf(ink(span > 0 ? (lv - data.scale.lo) / span : 0.5));
    };
    return contourLayer(drawn.segments, drawn.segmentLevel, colorOf, shaded ? LINE.field_contour_width : LINE.field_line_width, shaded ? LINE.field_contour_alpha : 1);
  }, [lined, drawn, color, data, shaded, opacity, palette.mode, choices]);
  return { view: drawn, shaded: drawn !== null && shaded, fill, contours };
}

// The hatch over a field drawn for the voltages before a drive edit.
function hatchStyle(color: string | null): React.CSSProperties | undefined {
  if (color === null) return undefined;
  const px = LINE.stale_hatch_px;
  return { backgroundImage: `repeating-linear-gradient(45deg, ${color} 0 ${px * 0.3}px, transparent ${px * 0.3}px ${px}px)`, opacity: LINE.stale_hatch_alpha };
}

// How the views draw paths at rest (Preferences › General), one object for
// as long as the two settings hold.
function usePathRule(): PathRule {
  const wide = useApp((s) => pathRuleOf(s.prefs).wide);
  const limit = useApp((s) => pathRuleOf(s.prefs).limit);
  return useMemo(() => ({ wide, limit }), [wide, limit]);
}

const thousands = (n: number) => n.toLocaleString("en-US");

// A view header's note while its paths stay plain though the viewer asked
// for the Paths width (more points than the limit); a click opens
// Preferences › General there.
function plainNote(lines: PathsAsDrawn, limit: number, open: () => void): DrawNote {
  return {
    text: `thin paths: more than ${thousands(limit)} ${limit === 1 ? "point" : "points"}`,
    title: `This view draws ${thousands(lines.points)} ${lines.points === 1 ? "point" : "points"} in ${thousands(lines.count)} ion ${lines.count === 1 ? "path" : "paths"}. Above ${thousands(limit)} points, every view draws each path as a 1-pixel line with no halo, at rest as well as while it moves, so it redraws fast. A picked ion keeps the Paths width. Click to change ${thousands(limit)} in Preferences › General.`,
    open,
  };
}

// The note of a view whose paths would be cased (filled metal or shading
// behind them) but draw more points than the limit: uncased, so it redraws
// fast.
function uncasedNote(lines: PathsAsDrawn, limit: number, open: () => void): DrawNote {
  return {
    text: `no halo: more than ${thousands(limit)} ${limit === 1 ? "point" : "points"}`,
    title: `This view draws ${thousands(lines.points)} ${lines.points === 1 ? "point" : "points"} in ${thousands(lines.count)} ion ${lines.count === 1 ? "path" : "paths"}. Above ${thousands(limit)} points, the paths are drawn without the halo (Paths › Halo) that keeps them apart from the filled metal or the shading under them, so the view redraws fast. Click to change ${thousands(limit)} in Preferences › General.`,
    open,
  };
}

// The edge of a whole assembly's stage metal: the axis ink over its fill,
// as every filled electrode's (board R20 Q2), or with no fill the fill's
// color, the metal gray.
function stageEdgeOf(palette: ViewPalette, opacity: number): OutlineStyle | null {
  const c = opacity > 0 ? palette.axis : palette.metal;
  return c === null ? null : { colors: [c], dash: null };
}

// A view's note on how it draws its paths: thin past the limit when wide
// paths were asked for, else uncased past it when a casing is wanted.
function pathsNote(lines: PathsAsDrawn, limit: number, wanted: boolean, open: () => void): DrawNote | null {
  if (lines.over) return plainNote(lines, limit, open);
  if (wanted && !lines.cased && lines.points > 0) return uncasedNote(lines, limit, open);
  return null;
}

// How the client draws a view, said in its header, and where it is set.
interface DrawNote {
  text: string;
  title: string;
  open: () => void;
}

// The keys every drawn view takes: M maximizes or restores it, Escape
// restores. True when the key was one of them.
function maxKey(e: React.KeyboardEvent, maximized: boolean, toggleMax: () => void): boolean {
  if (e.key === "m" || e.key === "M") toggleMax();
  else if (e.key === "Escape" && maximized) toggleMax();
  else return false;
  e.preventDefault();
  e.stopPropagation();
  return true;
}

// A double-click is two clicks first, and each picks at once, as a single
// click does; the double-click then puts the pick and the selection back as
// they were before its first click, and the view fits (board
// R16_View_small_things, Q4 A). The state before each of the last two
// clicks is kept for that; a drag (a pan, a box, an orbit) between them
// forgets it, since that click was not one of a double-click's. A probe
// asked by the undone click is dropped when it answers (its pick is gone).
function useClickUndo() {
  const store = useAppStore();
  const before = useRef<{ pick: ViewPick | null; selection: Selection | null }[]>([]);
  const clicked = useCallback(() => {
    const s = store.getState();
    before.current = [...before.current.slice(-1), { pick: s.viewPick, selection: s.selection }];
  }, [store]);
  const dragged = useCallback(() => {
    before.current = [];
  }, []);
  const undo = useCallback(() => {
    const first = before.current[0];
    before.current = [];
    if (first === undefined) return;
    const s = store.getState();
    s.setViewPick(first.pick);
    s.select(first.selection);
  }, [store]);
  return { clicked, dragged, undo };
}

// A view's header holds only its own (board R14): its name, caption, cut
// stepper or presets, notes and scale badge; the stamp is said once in the
// Show row. The maximize button is pinned at the right edge, outside the
// part that gives way: the caption text shrinks first (ellipsis), then the
// 3-D presets fold (usePresetFold), then the stepper and the badges take a
// second row (board R16_View_small_things, Q3 A), so nothing is clipped and
// a stretch's ratio stays visible; the name, the caption text and maximize
// keep the first.
function Caption({
  view,
  extra,
  sub,
  fieldChip,
  drawNote,
  badge,
  maximized,
  toggleMax,
  mainRef,
  canWrap = true,
}: {
  view: ViewInfo;
  extra?: ReactNode;
  // The caption while the field is drawn on the view (view.field's).
  sub?: string | null;
  fieldChip?: { text: string; tone: string; title: string } | null;
  // How the client draws this view, when it says so (the 3-D view's plain
  // paths); a drawing note, like the scale badge, not an engine quantity.
  drawNote?: DrawNote | null;
  badge: { text: string; stretched: boolean };
  maximized: boolean;
  toggleMax: () => void;
  // The part that gives way, measured by the 3-D tile to fold its presets.
  mainRef?: React.RefObject<HTMLDivElement>;
  // Whether the header may take a second row yet (the 3-D tile: once its
  // presets are folded).
  canWrap?: boolean;
}) {
  const text = sub ?? view.note;
  const ownRef = useRef<HTMLDivElement>(null);
  const ref = mainRef ?? ownRef;
  const twoRows = useNeedsRoom(ref, canWrap);
  return (
    <figcaption className="view-caption" data-rows={twoRows ? 2 : 1}>
      <div className="view-caption-main" ref={ref}>
        <span className="view-label">{view.label}</span>
        <span className="view-sub" title={text}>
          {text}
        </span>
        {twoRows && <span className="view-row-break" aria-hidden="true" />}
        {extra}
        {fieldChip != null && (
          <span className="view-chip field-chip" data-tone={fieldChip.tone} title={fieldChip.title}>
            {fieldChip.text}
          </span>
        )}
        {drawNote != null && (
          <button type="button" className="view-scale" data-draw-note="" title={drawNote.title} onClick={drawNote.open}>
            {drawNote.text}
          </button>
        )}
        <span className="view-scale" data-stretched={badge.stretched || undefined}>
          {badge.text}
        </span>
      </div>
      <MaxButton on={maximized} toggle={toggleMax} />
    </figcaption>
  );
}

// Whether a header's part that gives way lacks room for its items beside
// the name: measured after every render and on a resize of the header.
// What it needs is its items' widths with the gaps, the caption text
// counted as nothing (it gives way first) and the second row's break left
// out. A need wider than the room is kept until the room is that wide
// again. Inactive, it never lacks room (and forgets the need).
function useNeedsRoom(mainRef: React.RefObject<HTMLDivElement>, active = true): boolean {
  const [need, setNeed] = useState<number | null>(null);
  const check = useCallback(() => {
    const el = mainRef.current;
    if (el === null) return;
    if (!active) {
      setNeed(null);
      return;
    }
    const room = el.clientWidth;
    const kids = Array.from(el.children).filter((k) => !k.classList.contains("view-row-break"));
    const gap = Number.parseFloat(getComputedStyle(el).columnGap);
    const gaps = Number.isFinite(gap) ? gap * Math.max(0, kids.length - 1) : 0;
    const wide = kids.reduce((w, k) => w + (k.classList.contains("view-sub") ? 0 : k.getBoundingClientRect().width), gaps);
    setNeed((n) => (n === null ? (wide > room + 0.5 ? wide : null) : room >= n ? null : n));
  }, [mainRef, active]);
  useLayoutEffect(check);
  useLayoutEffect(() => {
    const el = mainRef.current;
    if (el === null || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(check);
    ro.observe(el);
    return () => ro.disconnect();
  }, [mainRef, check]);
  return need !== null;
}

// The 3-D presets fold into one menu when the header has no room for them
// beside the name (board R14 Q5, decided c); a header still too narrow
// folded then takes a second row (Caption).
function usePresetFold(mainRef: React.RefObject<HTMLDivElement>): boolean {
  return useNeedsRoom(mainRef);
}

// The 3-D presets folded: one menu that names the current preset ("Iso ▾")
// and chooses any of them.
function PresetMenu({ preset, choose }: { preset: Preset3d; choose: (p: Preset3d) => void }) {
  return (
    <ToolbarMenu
      label={`${PRESET_LABEL[preset]} ▾`}
      name="3-D camera"
      title={`The 3-D camera: ${PRESETS.map((p) => PRESET_LABEL[p]).join(", ")}. Folded into one menu: the header is too narrow to show them side by side.`}
      disabledReason={null}
      on={false}
      buttonClass="view-cam"
      popClass="field-pop view-cam-pop"
    >
      {(close) => (
        <div role="radiogroup" aria-label="3-D camera" className="view-cam-list">
          {PRESETS.map((p) => (
            <button
              key={p}
              type="button"
              role="radio"
              aria-checked={p === preset}
              className="btn view-chip-btn"
              onClick={() => {
                choose(p);
                close();
              }}
            >
              {PRESET_LABEL[p]}
            </button>
          ))}
        </div>
      )}
    </ToolbarMenu>
  );
}

function axisTitle(a: { name: string; unit: string } | null): string {
  return a === null ? "" : `${a.name} (${a.unit})`;
}

function extentText(view: ViewInfo): string {
  const e = view.extent_mm;
  if (e === null || view.h_axis === null || view.v_axis === null || e.length < 4) return "";
  const f = (v: number | undefined) => formatNumber(v ?? Number.NaN, 6).replace("-", "−");
  return `${view.h_axis.name} ${f(e[0])} to ${f(e[1])} ${view.h_axis.unit}, ${view.v_axis.name} ${f(e[2])} to ${f(e[3])} ${view.v_axis.unit}`;
}

interface GridPlan {
  note: string;
  dots: string;
  lines: string;
}

function planGrid(view: ViewInfo, cam: Cam2 | null, size: Size | null, grid: GridPrefs, precision: number, M: Gutters): GridPlan {
  const ext = extentText(view);
  const none = (why: string): GridPlan => ({ note: [why, ext].filter((x) => x !== "").join(" · "), dots: "", lines: "" });
  if (grid.style === "off") return none("grid off");
  if (cam === null || size === null || view.extent_mm === null) return none("");
  const gh = grid.spacing === "auto" ? autoStep(cam.sx, GRID_PX) : grid.spacing;
  const gv = grid.spacing === "auto" ? autoStep(cam.sy, GRID_PX) : grid.spacing;
  const stepText = `${formatNumber(gh, precision)}${gv === gh ? "" : ` × ${formatNumber(gv, precision)}`} mm${grid.spacing === "auto" ? " (auto)" : ""}`;
  if (!(gh * cam.sx >= MIN_DRAW_PX && gv * cam.sy >= MIN_DRAW_PX)) return none(`grid ${stepText} is too fine to draw at this size`);
  const r = rangeOf(cam, size);
  const [e0, e1, e2, e3] = view.extent_mm as [number, number, number, number];
  const hs = ticksIn(Math.max(r.h0, e0), Math.min(r.h1, e1), gh);
  const vs = ticksIn(Math.max(r.v0, e2), Math.min(r.v1, e3), gv);
  const note = [`grid ${stepText}`, ext].join(" · ");
  if (grid.style === "lines") {
    const [x0, y0] = toPx(cam, size, Math.max(r.h0, e0), Math.max(r.v0, e2));
    const [x1, y1] = toPx(cam, size, Math.min(r.h1, e1), Math.min(r.v1, e3));
    const d = [...hs.map((h) => `M${toPx(cam, size, h, 0)[0] + M.l} ${y1 + M.t}V${y0 + M.t}`), ...vs.map((v) => `M${x0 + M.l} ${toPx(cam, size, 0, v)[1] + M.t}H${x1 + M.l}`)].join("");
    return { note, dots: "", lines: d };
  }
  if (hs.length * vs.length > MAX_DOTS) return none(`grid ${stepText} has too many dots to draw at this zoom`);
  let d = "";
  for (const h of hs) {
    for (const v of vs) {
      const [x, y] = toPx(cam, size, h, v);
      d += `M${(x + M.l).toFixed(1)} ${(y + M.t).toFixed(1)}h0.01`;
    }
  }
  return { note, dots: d, lines: "" };
}

// The mark labels inside the plot, placed in the axes' pixels (each ending
// left of its mark, or starting right of it at the plot's left edge, or
// ending at the plot's right edge where neither side holds it; one wider
// than the plot shortened), with any that would touch a kept one left out
// (a station's kept first; hover still names every mark).
function placedMarkLabels(labels: MarkLabel[], cam: Cam2, size: Size, M: Gutters, f: ViewFonts) {
  const dy = textPlaces(f).markDy;
  const inside = labels.flatMap((l) => {
    const [x, y] = toPx(cam, size, l.h, l.v);
    if (x < 0 || x > size.w || y < 0 || y > size.h) return [];
    const text = fitMarkText(l.text, f.tick, size.w);
    return text === "" ? [] : [{ label: l, ...markSide(x + M.l, text, f.tick, M.l, M.l + size.w), y: y + M.t + dy, text, first: l.station === true }];
  });
  return keptLabels(inside, f.tick).map((i) => inside[i]!);
}

function Axes2d({ view, cam, size, labels, box, M, fonts }: { view: ViewInfo; cam: Cam2; size: Size; labels: MarkLabel[]; box: Box | null; M: Gutters; fonts: ViewFonts }) {
  const r = rangeOf(cam, size);
  const { th, tv } = axisPlan(cam, size, fonts);
  const at = textPlaces(fonts);
  const W = size.w + M.l + M.r;
  const H = size.h + M.t + M.b;
  return (
    <svg className="view-axes" width={W} height={H} aria-hidden="true">
      <path className="view-axis-line" d={`M${M.l} ${M.t}V${M.t + size.h}H${M.l + size.w}`} />
      {ticksIn(r.h0, r.h1, th).map((h) => {
        const x = toPx(cam, size, h, 0)[0] + M.l;
        return (
          <g key={`h${h}`}>
            <path className="view-axis-line" d={`M${x} ${M.t + size.h}v${at.tickLen}`} />
            <text className="view-tick" x={x} y={M.t + size.h + at.tickBase} textAnchor="middle">
              {formatTick(h, th)}
            </text>
          </g>
        );
      })}
      {ticksIn(r.v0, r.v1, tv).map((v) => {
        const y = toPx(cam, size, 0, v)[1] + M.t;
        return (
          <g key={`v${v}`}>
            <path className="view-axis-line" d={`M${M.l - at.tickLen} ${y}h${at.tickLen}`} />
            <text className="view-tick" x={M.l - at.labelGap} y={y + at.vTickDy} textAnchor="end">
              {formatTick(v, tv)}
            </text>
          </g>
        );
      })}
      <text className="view-axis-name" x={M.l + size.w / 2} y={M.t + size.h + at.nameBase} textAnchor="middle">
        {axisTitle(view.h_axis)}
      </text>
      <text className="view-axis-name" transform={`translate(${at.nameX} ${M.t + size.h / 2}) rotate(-90)`} textAnchor="middle">
        {axisTitle(view.v_axis)}
      </text>
      {placedMarkLabels(labels, cam, size, M, fonts).map((p, i) => (
        <text key={i} className="view-mark-label" x={p.x} y={p.y} textAnchor={p.side} data-side={p.side} style={p.label.color !== null ? { fill: p.label.color } : undefined}>
          {p.text}
        </text>
      ))}
      {box !== null && <BoxBand box={box} dx={M.l} dy={M.t} />}
    </svg>
  );
}

// The zoom box being dragged (the accent outline over a soft fill), its
// corners offset by (dx, dy) into the svg it is drawn in.
function BoxBand({ box, dx, dy }: { box: Box; dx: number; dy: number }) {
  return <rect className="view-box" data-box="" x={Math.min(box[0], box[2]) + dx} y={Math.min(box[1], box[3]) + dy} width={Math.abs(box[2] - box[0])} height={Math.abs(box[3] - box[1])} />;
}

// Show's toggle under a Draw: the other drawing's outline over the metal
// drawn (As solved: the Design, the declared shapes dashed; As designed:
// the solved or preview grid), its label and help the engine's (view.scene
// draw.overlay), else the tokens' (an engine without Draw draws As solved).
export function overlayOf(scene: SceneData | null, draw: string): { label: string; help: string; reason: string | null } {
  const o = scene?.draw?.overlay[draw];
  if (o !== undefined) return o;
  const t = PATH_TOKENS.metal.overlay;
  return draw === AS_DESIGNED ? { ...t.solved, reason: null } : { ...t.design, reason: null };
}

function overlayLabel(scene: SceneData | null, draw: string): string {
  return overlayOf(scene, draw).label;
}

// A Draw choice's label, the engine's (else the tokens').
function drawLabel(scene: SceneData | null, draw: string): string {
  return (scene?.draw?.choices ?? PATH_TOKENS.metal.draw.choices).find((c) => c.id === draw)?.label ?? draw;
}

// The engine's reason a view draws no Design overlay, or null.
function authoredNote(scene: SceneData, viewId: string): string | null {
  return scene.authored.views[viewId]?.reason ?? null;
}

// The keys a view takes, in the words its accessible label and (3-D) its
// note under the plot both use.
function viewKeys(view: ViewInfo): string {
  const arrows = view.kind === "3d" ? `arrows rotate ${TURN_STEP_DEG}° a step about the screen's axes, Shift and arrows pan` : "arrows pan";
  return `${arrows}, plus and minus zoom, hold Z and drag to zoom to a box, double-click or F fits, 0 resets, M maximizes or restores, Escape restores, V and Shift+V step to the next and previous view`;
}

function keysHelp(view: ViewInfo): string {
  const keys = viewKeys(view);
  return `${view.label} view. ${keys.charAt(0).toUpperCase()}${keys.slice(1)}.`;
}

// The caption's chip for the field layer: reading, or drawn for the
// voltages before a drive edit (the engine's reason on hover).
function fieldChipOf(field: FieldShown): { text: string; tone: string; title: string } | null {
  if (field.loading) return { text: "field loading…", tone: "info", title: "view.field is reading the cuts; the metal and paths stay drawn" };
  if (field.drawn && field.stale) return { text: "field stale", tone: "warn", title: field.data?.staleness.reason ?? "" };
  return null;
}

// A 2-D tile's gutters around its plot (CSS px): what its text needs at
// Plot and view text, and never narrower than they have been for this view
// at this scale, so a gutter that moves the labels cannot narrow itself
// back and forth. The tile keeps its size; the plot gives the room.
function useGutters(key: string, cam: Cam2 | null, size: Size | null, fonts: ViewFonts): Gutters {
  const [held, setHeld] = useState<{ key: string; m: Gutters }>(() => ({ key, m: guttersFor(fonts, null) }));
  const base = held.key === key ? held.m : guttersFor(fonts, null);
  const m = widerGutters(base, guttersFor(fonts, cam !== null && size !== null ? axisPlan(cam, size, fonts) : null));
  useEffect(() => {
    if (held.key !== key || !sameGutters(held.m, m)) setHeld({ key, m });
  }, [held, key, m]);
  return m;
}

function Tile2d({ tile, scene, palette, selected, deck, paths, pathsOpacity, maximized, toggleMax, field, cutOf, live, density, pickKey, pinned, draw: drawn3 }: TileProps) {
  const view = tile.view;
  const stage = useStage();
  const store = useAppStore();
  const plotRef = useRef<HTMLDivElement>(null);
  const size = useSize(plotRef);
  const key = `${deck}|${view.id}`;
  const stored = useApp((s) => s.viewCams[key] ?? null);
  const stretchOn = useApp((s) => s.viewStretch);
  const layers = useApp((s) => s.viewLayers);
  const grid = useApp((s) => s.prefs.grid);
  const precision = useApp((s) => s.prefs.precision);
  const axial = isAxial(view);
  const stretched = stretchOn && axial;
  const fitted = useMemo(() => fit2d(view.extent_mm ?? [], size, stretched), [view.extent_mm, size, stretched]);
  const cam = stored ?? fitted;
  const plotScale = useApp((s) => s.prefs.plotTextScale) / PLOT_TEXT_SCALE.base;
  const fonts = useMemo(() => viewFonts(plotScale), [plotScale]);
  const M = useGutters(`${key}|${plotScale}`, cam, size, fonts);
  const drag = useRef<{ mode: "pan" | "box" | "cut"; x: number; y: number; cam: Cam2 } | null>(null);
  // The zoom box (Z held, or Shift): a cancel ends the drag with no zoom.
  const boxDrag = useBoxDrag(() => {
    drag.current = null;
  });
  const now = useRef({ cam, size, fit: fitted });
  now.current = { cam, size, fit: fitted };

  const look = usePathLook();
  const choices = useColorChoices();
  const draw = useMemo(() => pathDrawOf(look, paths, choices, palette.mode), [look, paths, choices, palette.mode]);
  const runPaths = useMemo(() => (paths === null ? null : pathLayers(paths, view.id, 2, palette.mode, pathsOpacity, draw)), [paths, view.id, palette.mode, pathsOpacity, draw]);
  const fl = useFieldLayers(field, view.id, palette, choices);
  // An r-z end-on view with the field drawn shows the metal of the field's
  // axial node (view.field sends it), not every node projected.
  const section = fl.view?.metal ?? scene.arrays.sections[view.id] ?? null;
  // The Metal menu (board R19): Draw › As designed draws the shapes the deck
  // declares, filled (view.scene declared), As solved the solver's cells;
  // each electrode filled as Colors says, at the Fill's opacity (none:
  // outline only), its edge as the palette says. Hover and pick read the
  // solver's grid either way. A view the engine sent no declared metal for
  // draws the solver's, and its note says why. The edges are drawn at the
  // menu's Lines opacity.
  const metalLook = useMetalLook();
  const metalOpacity = metalOpacityOf(metalLook);
  const lineOpacity = metalLineOpacityOf(metalLook);
  const declared = drawn3 === AS_DESIGNED ? (scene.arrays.declared?.[view.id] ?? null) : null;
  const designed = declared !== null;
  const metal = designed ? declared : section;
  const fillOf = palette.fill;
  const { cells, fill } = useMemo(() => metalFill2d(metal, fillOf, metalOpacity), [metal, fillOf, metalOpacity]);
  // A picked electrode is marked by corner brackets (board R11 View
  // leftovers), not the heavier outline, which is hover's.
  const outlines = useMemo(() => {
    if (metal === null) return { layers: {}, selected: null };
    const o = outlineLayers(metal.runs, palette.outline, palette.split, null);
    return { layers: edgesAt(o.layers, lineOpacity), selected: o.selected };
  }, [metal, palette, lineOpacity]);
  const brackets = useMemo(() => bracketBoxes(metal, selected), [metal, selected]);
  const authored = useMemo(
    () => authoredLayer(scene.arrays.authored[view.id], palette.authored, scene.authored.width, scene.authored.dash_px),
    [scene.arrays.authored, scene.authored, view.id, palette.authored],
  );
  // Show's toggle under As designed: the solver's grid outlined over the
  // declared shapes, in the Design overlay's ink and dash; and the cutouts
  // the engine could not assign, as outlines.
  const solvedOver = useMemo(
    () => (designed && section !== null ? authoredLayer(section.runs, palette.authored, scene.authored.width, scene.authored.dash_px) : null),
    [designed, section, palette.authored, scene.authored],
  );
  const ghosts = useMemo(
    () => (declared?.ghosts == null ? null : authoredLayer(declared.ghosts, palette.authored, scene.authored.width, scene.authored.dash_px)),
    [declared, palette.authored, scene.authored],
  );
  const declaredView = scene.declared?.views[view.id];
  const designedWhy = drawn3 !== AS_DESIGNED || designed ? null : (declaredView?.reason ?? scene.declared?.reason ?? "the engine sent no declared metal for this view: the solver's grid is drawn");
  const designedReported = designed ? (declaredView?.reported ?? []) : [];
  // The meshes' preview (I/O › Meshes): no lattice yet, so the faces each
  // view cuts are the drawing, one color per mesh as the 3-D outlines and
  // the legend (board R15_STL_meshes); the Design toggle shows or hides them.
  const meshFaces = useMemo(() => {
    const runs = scene.source === MESH_SOURCE ? scene.arrays.authored[view.id] : undefined;
    if (runs === undefined) return null;
    const { layers: l } = outlineLayers(runs, palette.outline, palette.split, null);
    return Object.fromEntries(Object.entries(l).map(([k, v]) => [k.replace(/^outline/, "authored"), v]));
  }, [scene.source, scene.arrays.authored, view.id, palette]);
  // The whole assembly (View › Show): each stage's own section, placed in
  // the world by the engine, with its own stamp; the seams dashed.
  const parts = useMemo(() => {
    const secs = scene.arrays.stageSections?.[view.id];
    const stages = scene.assembly?.stages ?? [];
    return secs === undefined ? null : secs.flatMap((section, k) => (stages[k] === undefined ? [] : [{ section, stage: stages[k]! }]));
  }, [scene.arrays.stageSections, scene.assembly, view.id]);
  const marks = useMemo(() => {
    const m = marksLayer2d(view, scene.marks, palette);
    if (parts === null) return { ...m, seams: null };
    const s = seamsLayer2d(view, scene.marks.seams ?? [], palette.seam);
    return { ...m, seams: s.seams, labels: [...m.labels, ...s.labels, ...stageLabels(parts.map((p) => p.stage))] };
  }, [view, scene.marks, palette, parts]);
  const liveLayers = useLiveLayers(live, view.id, 2, palette.mode, look.opacity, draw);
  const dens = useDensityLayers(density, view.id, palette, choices, look.opacity, draw);
  // Hover and picking (board R8): the readout under the pointer, the
  // hovered electrode heavier, the picked ion on top. While the run is
  // drawn as a density its paths are not drawn, so none is hovered or
  // drawn picked.
  const store2 = useAppStore();
  // A flight's live paths, drawn over the last run, are the ones hovered
  // and picked while they are drawn (livePickOf).
  const storedRun = useApp((s) => s.pathsRun());
  const pick = livePickOf(live, layers.paths, paths, storedRun);
  const run = pick.run;
  const pickIon = useApp((s) => (s.viewPick?.kind === "path" && s.viewPick.run === run ? s.viewPick.ion : null));
  // drawn as a density, the run's paths are not drawn (a flight's live
  // paths still are)
  const unpickable = dens !== null && !pick.live;
  const pickPaths = pick.paths;
  const coords = useMemo(() => (pickPaths === null || !layers.paths || unpickable ? null : recordCoords(pickPaths, view.id, 2)), [pickPaths, view.id, layers.paths, unpickable]);
  // The records' grid in mm, built once per run as drawn: a pick visits
  // only the records near the pointer, at any camera.
  const coordsGrid = useMemo(() => (coords === null || pickPaths?.arrays == null ? null : recordGrid(coords, 2, pickPaths.arrays.offsets.data)), [coords, pickPaths]);
  const fieldData = field.drawn ? field.data : null;
  // The readout at a point of the plot at the camera `c`.
  const hoverAt = (at: Px, c: Cam2, s: Size): Hover => {
    const [h, v] = fromPx(c, s, at[0], at[1]);
    const grid = coordsGrid === null ? null : { grid: coordsGrid, pxPerMm: [c.sx, c.sy] as const };
    return hover2d({ view, scene, section, field: fieldData, paths: pickPaths, coords, grid, shown: () => true, toScreen: (a, b) => toPx(c, s, a, b), at, h, v, precision, ...(parts !== null ? { parts } : {}) });
  };
  const hov = useHoverFrame((at) => {
    const { cam: c, size: s } = now.current;
    return c === null || s === null ? null : hoverAt(at, c, s);
  });
  // The pointer is over this tile: the pinned point's readout shows only
  // then, beside the hover readout; leaving the tile or the window takes
  // both away and keeps the pick (PI board: pinned readout).
  const [over, setOver] = useState(false);
  useEffect(() => {
    const gone = () => {
      setOver(false);
      hov.leave();
    };
    window.addEventListener("blur", gone);
    return () => window.removeEventListener("blur", gone);
  }, [hov.leave]);
  const hoverLabel = hov.hover?.label ?? null;
  const hoverPart = hov.hover?.part ?? null;
  const hovered = useMemo(() => (parts === null ? hoveredLayer(metal, palette, hoverLabel) : null), [parts, metal, palette, hoverLabel]);
  // The whole assembly's metal: each stage's section under the Draw (its
  // declared fill under As designed, else its cells), each electrode in the
  // Colors over every stage (the palette, at the stage's place in the
  // assembly's numbering), edged as every filled electrode is, the hovered
  // one heavier; Show's toggle draws the solved grids' outline over the
  // declared fill.
  const stageEdge = useMemo(() => stageEdgeOf(palette, metalOpacity), [palette, metalOpacity]);
  const stageDesigned = parts !== null && drawn3 === AS_DESIGNED ? (scene.arrays.stageDeclaredSections?.[view.id] ?? null) : null;
  const staged = useMemo(
    () =>
      parts === null
        ? {}
        : stageLayers(
            parts.map((p, k) => stageDesigned?.[k] ?? p.section),
            (k) => stagePaintOf(palette, parts[k]?.stage.label_offset, stageEdge),
            metalOpacity,
            palette.split,
            hoverPart !== null && hoverLabel !== null ? { part: hoverPart, label: hoverLabel } : null,
            lineOpacity,
          ),
    [parts, stageDesigned, palette, metalOpacity, stageEdge, hoverPart, hoverLabel, lineOpacity],
  );
  const stagedOver = useMemo(
    () => (parts === null || stageDesigned === null || !layers.solved ? {} : stageOverLayers(null, parts.map((p) => p.section), [], palette.authored, scene.authored.width, scene.authored.dash_px)),
    [parts, stageDesigned, layers.solved, palette.authored, scene.authored],
  );
  // The run's paths cased while the field is shaded or the metal (the
  // section's, or a whole assembly's stages) is drawn filled behind them;
  // drawn as a density, the paths are not drawn and neither is their casing.
  const stagedFill = useMemo(() => Object.entries(staged).flatMap(([k, l]) => (k.endsWith(":cells") || k.endsWith(":fill") ? [l] : [])), [staged]);
  // The run's and a flight's live paths are plain one-pixel lines here as in
  // the 3-D view, at rest as well as while the view moves, unless the viewer
  // asks for the Paths width and the view draws no more points than the
  // limit (Preferences › General; pathsAsDrawn). At rest the run's paths,
  // wide or plain, are cased while the field is shaded or the metal is
  // filled behind them, up to the same limit (board R20 Q3).
  const rule = usePathRule();
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const lines = useMemo(
    () => pathsAsDrawn(layers.paths && dens === null ? (runPaths?.paths ?? null) : null, layers.paths ? (liveLayers["paths:live"] ?? null) : null, rule),
    [layers.paths, dens, runPaths, liveLayers, rule],
  );
  const under = useMemo(() => (look.halo ? { shaded: fl.shaded, metal: [cells, fill, ...stagedFill] } : NOTHING_UNDER), [look.halo, fl.shaded, cells, fill, stagedFill]);
  const casing = useMemo(
    () => (!layers.paths || dens !== null || !lines.cased ? null : pathCasing(runPaths?.paths ?? null, palette.pathCasing, under)),
    [layers.paths, dens, lines.cased, runPaths, palette.pathCasing, under],
  );
  const casedRun = layers.paths && dens === null && runPaths?.paths != null && casingWanted(under);
  const picked = useMemo(() => (layers.paths && !unpickable ? pickedLayers(pickPaths, pickIon, view.id, 2, palette, draw) : {}), [layers.paths, unpickable, pickPaths, pickIon, view.id, palette, draw]);
  // The glow under the run's and a flight's live paths (Electric Bugaloo
  // with the glow wanted; board R13 Q3); none while the density draws.
  const glowOn = useApp((s) => glowDrawn(s.prefs.theme, glowOf(s.prefs)));
  const glow = useMemo(
    () => (!glowOn || !layers.paths || dens !== null ? { run: null, live: null } : { run: pathGlowLayer(lines.run), live: pathGlowLayer(lines.live) }),
    [glowOn, layers.paths, dens, lines],
  );
  // The 3-D cut's plane seen edge-on, where its axis is one of this view's,
  // draggable (board R8 Capped cuts); while dragged only the line moves.
  const cut3 = useApp((s) => cut3dOf(s.viewScene?.scene ?? null, s.viewCut3d[deck]));
  const [cutDrag, setCutDrag] = useState<number | null>(null);
  const planeAxis = cut3.axis !== null && scene.cut3d?.axis === cut3.axis ? cut3.axis : null;
  const planeCut = axisCutOf(scene, planeAxis, cutOf);
  const planeOnH = planeAxis !== null && view.h_axis?.deck_axis === planeAxis;
  const planeOnV = planeAxis !== null && view.v_axis?.deck_axis === planeAxis;
  const drawn = useMemo<Layers>(
    () => ({
      // drawn as a density, the cells take the field's place (the field is
      // off) and the end of every ion the paths' (board R8_Density)
      field: dens !== null ? dens.cells : fl.fill,
      contours: fl.contours,
      cells,
      fill,
      ...outlines.layers,
      ...staged,
      ...stagedOver,
      ghosts: designed ? ghosts : null,
      authored: !designed && layers.authored && meshFaces === null ? authored : null,
      ...(layers.authored && meshFaces !== null ? meshFaces : {}),
      "solved:over": designed && layers.solved ? solvedOver : null,
      selected: outlines.selected,
      hovered,
      bounds: layers.marks ? marks.bounds : null,
      stations: layers.marks ? marks.stations : null,
      seams: layers.marks ? marks.seams : null,
      casing,
      glow: glow.run,
      "glow:live": glow.live,
      paths: lines.run,
      markers: layers.paths && dens === null ? (runPaths?.markers ?? null) : null,
      ends: layers.paths ? (dens !== null ? dens.ends : (runPaths?.dots ?? null)) : null,
      crosses: layers.paths ? (dens !== null ? dens.crosses : (runPaths?.crosses ?? null)) : null,
      ...(layers.paths ? liveLayers : NO_LIVE),
      "paths:live": lines.live,
      pickcasing: null,
      pick: null,
      pickends: null,
      ...picked,
    }),
    [fl.fill, fl.contours, casing, glow, cells, fill, outlines, staged, stagedOver, authored, meshFaces, marks, layers.marks, layers.authored, layers.solved, layers.paths, runPaths, liveLayers, lines, dens, hovered, picked, designed, ghosts, solvedOver],
  );

  useEffect(() => {
    if (stage.gl === null) return;
    stage.gl.setLayers(view.id, "2d", drawn);
    stage.requestRender();
  }, [stage, view.id, drawn]);

  useEffect(
    () =>
      stage.register(view.id, () => {
        const { cam: c, size: s } = now.current;
        const el = plotRef.current;
        return c === null || s === null || el === null ? null : { id: view.id, el, kind: "2d", range: rangeOf(c, s) };
      }),
    [stage, view.id],
  );

  // A camera move redraws, and hides the readout until the camera rests. A
  // pan drag, a wheel notch or a key step is drawn as motion (only this
  // view, until it rests); any other change (Fit, a reset, a box zoom, a
  // new size) draws every view.
  const cameraMoved = hov.cameraMoved;
  // The motion that made the camera last set here, with that camera: read
  // only while that camera is the one drawn.
  const camInput = useRef<{ input: MotionInput; cam: Cam2 } | null>(null);
  const lastSize = useRef(size);
  useEffect(() => {
    const made = camInput.current;
    camInput.current = null;
    const resized = lastSize.current !== size;
    lastSize.current = size;
    if (made !== null && made.cam === cam && !resized) stage.moved(view.id, made.input);
    else if (resized) stage.requestRender();
    // a camera put in place (Fit, a reset, a box zoom) also ends a motion
    else stage.still(view.id);
    cameraMoved();
  }, [stage, view.id, cam, size, cameraMoved]);

  // A camera change: each view zooms, pans and fits on its own. `input`
  // names the motion that made it, if any.
  const setCam = useCallback(
    (next: Cam2 | null, input: MotionInput | null = null) => {
      camInput.current = input === null || next === null ? null : { input, cam: next };
      store.getState().setViewCams({ [key]: next });
      // a fit leaves the zoom range's end
      if (next === null) store.getState().setViewZoomHeld(null);
    },
    [key, store],
  );
  // A zoom inside the range about the view's fit: the camera, and the end
  // it was held at for the status line.
  const zoomTo = useCallback(
    (z: { cam: Cam2; held: ZoomEnd }, input: MotionInput | null) => {
      if (z.cam !== now.current.cam) setCam(z.cam, input);
      store.getState().setViewZoomHeld(z.held);
    },
    [setCam, store],
  );

  useEffect(() => {
    const el = plotRef.current;
    if (el === null) return;
    const onWheel = (e: WheelEvent) => {
      const { cam: c, size: s, fit } = now.current;
      if (c === null || s === null) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomTo(zoomAtLimited(c, s, e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP, e.clientX - r.left, e.clientY - r.top, fit), "wheel");
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomTo]);

  const press = useRef<Px | null>(null);
  const clicks = useClickUndo();
  const cutMm = (x: number, y: number): number | null => {
    const { cam: c, size: s } = now.current;
    if (c === null || s === null || planeCut === null) return null;
    const [h, v] = fromPx(c, s, x, y);
    return snapCut(planeCut, planeOnH ? h : v)?.at ?? null;
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || cam === null) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const r = e.currentTarget.getBoundingClientRect();
    press.current = [e.clientX - r.left, e.clientY - r.top];
    hov.leave();
    setOver(true);
    const byZ = stage.boxKey();
    const boxing = byZ || e.shiftKey;
    drag.current = { mode: boxing ? "box" : "pan", x: e.clientX - r.left, y: e.clientY - r.top, cam };
    // a pan moves the view until released; a box zoom draws only its box
    // while dragged and moves the camera once, on release
    if (boxing) boxDrag.start(press.current, byZ);
    else stage.grab(view.id);
  };
  // The cut line's handle starts a drag of the 3-D cut along its axis.
  const onCutDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || cam === null || plotRef.current === null) return;
    e.stopPropagation();
    plotRef.current.setPointerCapture?.(e.pointerId);
    press.current = null;
    drag.current = { mode: "cut", x: 0, y: 0, cam };
    setCutDrag(planeCut?.at_mm ?? null);
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    if (!over) setOver(true);
    if (d === null) {
      hov.move([x, y]);
      return;
    }
    if (d.mode === "cut") setCutDrag(cutMm(x, y));
    else if (d.mode === "pan") setCam(pan2d(d.cam, x - d.x, y - d.y), "pan");
    else boxDrag.move([x, y]);
  };
  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    drag.current = null;
    if (d?.mode === "pan") stage.release(view.id);
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    if (d?.mode === "cut") {
      const at = cutMm(x, y);
      setCutDrag(null);
      if (at !== null && planeAxis !== null && at !== planeCut?.at_mm) store2.getState().setViewCut(planeAxis, at);
      return;
    }
    // a box zooms on release (fitted at true scale, filled when stretched);
    // a slip under BOX_MIN_PX a side, or a cancelled pointer, leaves the
    // camera, fitted or not, as it was
    const b = d?.mode === "box" ? boxDrag.end([x, y]) : null;
    if (d !== null && b !== null && size !== null && e.type === "pointerup" && isBox(...b)) zoomTo(boxZoomLimited(d.cam, size, ...b, stretched, fitted), null);
    const click = d?.mode === "pan" && isClick(press.current, x, y);
    if (click) clicks.clicked();
    else if (d !== null) clicks.dragged();
    if (click && cam !== null && size !== null) pickAt(x, y);
    press.current = null;
    // after a pan or a box zoom the readout comes back where the pointer
    // rests (after a click the pick's own readout shows)
    if (d !== null && !click && e.type === "pointerup" && x >= 0 && y >= 0 && x <= r.width && y <= r.height) hov.move([x, y]);
  };
  // A click picks the record under the pointer while Pick ion is on, else
  // pins the point (the engine says what lies there: view.probe).
  const pickAt = (x: number, y: number) => {
    // the meshes' preview is not loaded: there is no deck to probe
    if (cam === null || size === null || deck === MESH_PREVIEW_DECK) return;
    const [h, v] = fromPx(cam, size, x, y);
    const st = store2.getState();
    const hv = st.viewPickMode ? hoverAt([x, y], cam, size) : null;
    const ion = hv?.record == null || pickPaths?.arrays == null ? null : (pickPaths.arrays.ion?.data[pathOfRecord(pickPaths.arrays.offsets.data, hv.record)] ?? null);
    if (ion !== null && run !== null) {
      st.setViewPick({ kind: "path", run, ion, only: st.viewPick?.kind === "path" ? st.viewPick.only : false });
      if (st.selection?.kind === "electrode") st.select(null);
      return;
    }
    // Outside the view's domain there is nothing to read: the click clears
    // the pick and the selection (PI board). The bounds are the ones
    // view.probe refuses outside of (the view's extent_mm, view.scene).
    const e = view.extent_mm;
    if (e !== null && e.length >= 4 && !(e[0]! <= h && h <= e[1]! && e[2]! <= v && v <= e[3]!)) {
      st.setViewPick(null);
      if (st.selection?.kind === "electrode") st.select(null);
      return;
    }
    st.setViewPick({ kind: "point", view: view.id, h, v });
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (pickKey(e)) return;
    if (e.ctrlKey || e.metaKey || e.altKey || maxKey(e, maximized, toggleMax)) return;
    if (cam === null || size === null) return;
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    const zoom = e.key === "+" || e.key === "=" ? ZOOM_STEP : e.key === "-" || e.key === "_" ? 1 / ZOOM_STEP : null;
    const fit = e.key === "f" || e.key === "F" || e.key === "0";
    if (step === undefined && zoom === null && !fit) return;
    e.preventDefault();
    e.stopPropagation();
    // a step is motion; Fit and reset are drawn at full quality at once
    if (step !== undefined) setCam(pan2d(cam, -step[0]! * size.w * PAN_STEP, -step[1]! * size.h * PAN_STEP), "key");
    else if (zoom !== null) zoomTo(zoomAtLimited(cam, size, zoom, size.w / 2, size.h / 2, fitted), "key");
    else setCam(null);
  };

  // While the field is shaded the display grid hides under it, and the
  // note says what the cells are; a zero field says why nothing is shaded.
  const planned = planGrid(view, cam, size, grid, precision, M);
  const zeroWhy = field.data?.zero === true ? field.data.zero_reason : null;
  const plan = fl.shaded ? { note: [field.data?.cells_note ?? "", extentText(view)].filter((x) => x !== "").join(" · "), dots: "", lines: "" } : zeroWhy !== null ? { ...planned, note: zeroWhy } : planned;
  const badge = { text: scaleBadge(cam, view.h_axis?.name ?? "", view.v_axis?.name ?? "", stretched), stretched };
  const cut = cutOf(view);
  const hatch = fl.view !== null && field.stale ? hatchStyle(palette.staleHatch) : undefined;
  return (
    <figure className={`view-tile${tile.large ? " large" : ""}`} data-view={view.id} aria-label={`${view.label} view`}>
      <Caption
        view={view}
        sub={density?.views[view.id]?.normalization ?? fl.view?.note ?? (designed ? (declaredView?.note ?? null) : null)}
        extra={
          <>
            {cut !== null && <CutStepper cut={cut} />}
            <LiveBadge live={live} />
          </>
        }
        fieldChip={fieldChipOf(field)}
        drawNote={pathsNote(lines, rule.limit, casedRun, () => openPrefsAt("thin-paths"))}
        badge={badge}
        maximized={maximized}
        toggleMax={toggleMax}
      />
      <div className="view-body">
        <svg className="view-grid" aria-hidden="true" width="100%" height="100%">
          {plan.dots !== "" && <path className="grid-dot-path" d={plan.dots} />}
          {plan.lines !== "" && <path className="grid-line" d={plan.lines} />}
        </svg>
        {hatch !== undefined && <div className="view-hatch" data-hatch="" aria-hidden="true" style={{ left: M.l, right: M.r, top: M.t, bottom: M.b, ...hatch }} />}
        <div
          className="view-plot"
          ref={plotRef}
          tabIndex={0}
          role="group"
          aria-roledescription="view"
          aria-label={keysHelp(view)}
          style={{ left: M.l, right: M.r, top: M.t, bottom: M.b }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onPointerEnter={() => setOver(true)}
          onPointerLeave={() => {
            setOver(false);
            hov.leave();
          }}
          onDoubleClick={() => {
            clicks.undo();
            setCam(null);
          }}
          onKeyDown={onKeyDown}
        />
        {cam !== null && size !== null && <Axes2d view={view} cam={cam} size={size} labels={layers.marks ? marks.labels : []} box={boxDrag.box} M={M} fonts={fonts} />}
        {cam !== null && size !== null && (
          <div className="view-pick-layer" style={{ left: M.l, right: M.r, top: M.t, bottom: M.b }}>
            <MarksOverlay
              hover={hov.hover}
              ink={palette.axis}
              cutLine={cutLineOf(planeCut, cutDrag, planeOnH, planeOnV, cam, size)}
              onCutDown={onCutDown}
              brackets={brackets.map((b) => bracketPath(toPx(cam, size, b[0], b[2]), toPx(cam, size, b[1], b[3])))}
            />
            {hov.hover !== null && drag.current === null && <HoverTip hover={hov.hover} width={size.w} />}
            {over && pinned !== null && pinned.view === view.id && <HoverTip hover={{ at: toPx(cam, size, pinned.h, pinned.v), lines: pinned.lines }} width={size.w} pinned />}
          </div>
        )}
      </div>
      <div className="view-grid-note num" title={authoredNote(scene, view.id) ?? undefined}>
        {plan.note}
        {!designed && layers.authored && authoredNote(scene, view.id) !== null ? ` · ${overlayLabel(scene, drawn3)}: ${authoredNote(scene, view.id)}` : ""}
        {designedWhy !== null ? ` · ${drawLabel(scene, AS_DESIGNED)}: ${designedWhy}` : ""}
        {designedReported.length > 0 ? ` · ${drawLabel(scene, AS_DESIGNED)}: ${designedReported.join("; ")}` : ""}
        {layers.paths && runPaths?.why != null ? ` · paths not drawn: ${runPaths.why}` : ""}
        {stalePathsNote(layers.paths, paths) !== null ? ` · ${stalePathsNote(layers.paths, paths)}` : ""}
      </div>
    </figure>
  );
}

// The axis triad in the 3-D tile's corner: arms TRIAD_PX long; its box and
// origin grow by the names' size over the views' base size (Plot and view
// text; board R11_Plot_text_clipping, Q2), so every name stays inside.
function Triad({ basis, names }: { basis: [number, number][]; names: string[] }) {
  const k = triadScale(useApp((s) => s.prefs.plotTextScale));
  const x0 = TRIAD_BOX.x0 * k;
  const y0 = TRIAD_BOX.y0 * k;
  return (
    <svg className="view-triad" width={TRIAD_BOX.w * k} height={TRIAD_BOX.h * k} aria-hidden="true">
      {basis.map(([r, u], i) => {
        const dx = r * TRIAD_PX;
        const dy = -u * TRIAD_PX;
        if (Math.hypot(dx, dy) < 3) {
          return (
            <g key={i}>
              <circle className="view-axis-line" cx={x0} cy={y0} r={2.5} fill="none" />
              <text className="view-tick" x={x0 + 5} y={y0 - 4}>
                {names[i]}
              </text>
            </g>
          );
        }
        return (
          <g key={i}>
            <path className="view-axis-line" d={`M${x0} ${y0}l${dx.toFixed(1)} ${dy.toFixed(1)}`} />
            <text className="view-tick" x={x0 + dx * 1.4} y={y0 + dy * 1.4 + 3.5} textAnchor="middle">
              {names[i]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function Tile3d({ tile, scene, palette, selected, deck, paths, pathsOpacity, maximized, toggleMax, field, cutOf, live, density, pickKey, draw: drawn3 }: TileProps) {
  const view = tile.view;
  const stage = useStage();
  const store = useAppStore();
  const plotRef = useRef<HTMLDivElement>(null);
  const size = useSize(plotRef);
  const headRef = useRef<HTMLDivElement>(null);
  const folded = usePresetFold(headRef);
  const key = `${deck}|${view.id}`;
  const preset = useApp((s) => s.viewPresets[key] ?? "iso");
  const fitSerial = useApp((s) => s.viewFitSerial);
  const layers = useApp((s) => s.viewLayers);
  const frame = useMemo(() => frame3d(scene.views, view.extent_mm), [scene.views, view.extent_mm]);
  const [basis, setBasis] = useState<[number, number][] | null>(null);
  const solvedMesh = scene.arrays.mesh3d;
  // Draw › As designed (board R19 Q5): the deck's declared bodies only; As
  // solved: the solver's surface. With no declared bodies sent, the solved
  // surface is drawn and the note says why.
  const declaredMesh = drawn3 === AS_DESIGNED ? (scene.arrays.declaredMesh ?? null) : null;
  const designed = declaredMesh !== null;
  const mesh = designed ? declaredMesh : solvedMesh;
  const designedWhy = drawn3 !== AS_DESIGNED || designed ? null : (scene.declared?.reason_3d ?? "the engine sent no declared bodies for this view: the solved surface is drawn");

  // The Metal menu's fill, each body in its Colors fill; outline only keeps
  // each body's feature edges (the outlines and the cut faces' edges below),
  // every edge at the menu's Lines opacity.
  const metalLook = useMetalLook();
  const metalOpacity = metalOpacityOf(metalLook);
  const lineOpacity = metalLineOpacityOf(metalLook);
  const fillOf = palette.fill;
  const surface = useMemo(() => meshFillLayers(mesh, fillOf, metalOpacity, "surface:"), [mesh, fillOf, metalOpacity]);
  // The cut faces are the section itself: the metal, each electrode's
  // staircase in its drive color (board R8 Capped cuts).
  const caps = useMemo(() => meshFillLayers(mesh?.caps ?? null, fillOf, metalOpacity, "caps:"), [mesh, fillOf, metalOpacity]);
  const capEdges = useMemo(() => edgesAt(capOutlineLayers(mesh, palette, selected), lineOpacity), [mesh, palette, selected, lineOpacity]);
  const outlines = useMemo(() => {
    if (mesh === null) return { layers: {}, selected: null };
    const o = outlineLayers(segmentRuns(mesh.edges, mesh.edgeLabel), palette.outline, palette.split, selected);
    return { layers: edgesAt(o.layers, lineOpacity), selected: o.selected };
  }, [mesh, palette, selected, lineOpacity]);
  // Show's toggle under As designed: the solved surface's edges (and its
  // cut faces' staircase), dashed in the Design overlay's ink.
  const solvedOver = useMemo(() => {
    if (!designed || solvedMesh === null) return null;
    const runs = segmentRuns(solvedMesh.edges, solvedMesh.edgeLabel);
    return authoredLayer(runs, palette.authored, scene.authored.width, scene.authored.dash_px);
  }, [designed, solvedMesh, palette.authored, scene.authored]);
  const solvedCapsOver = useMemo(() => {
    const c = designed ? (solvedMesh?.caps ?? null) : null;
    return c === null ? null : authoredLayer(segmentRuns(c.edges, c.edgeLabel), palette.authored, scene.authored.width, scene.authored.dash_px);
  }, [designed, solvedMesh, palette.authored, scene.authored]);
  const marks = useMemo(() => marksLayer3d(view.extent_mm, scene.marks, palette), [view.extent_mm, scene.marks, palette]);
  // The whole assembly (board R12_Whole_assembly): each stage's own surface
  // placed by its matrix, under the Draw (its declared bodies under As
  // designed; a stage with none draws its solved surface, and the stamp
  // says MIXED), each electrode in the Colors over every stage; Show's
  // toggle draws the solved surfaces' edges over the declared bodies; the
  // seams and stations as the world outlines the engine sent.
  const stageMeshes = scene.assembly !== undefined ? (scene.arrays.stageMeshes ?? null) : null;
  const stageDesigned = stageMeshes !== null && drawn3 === AS_DESIGNED ? (scene.arrays.stageDeclared ?? null) : null;
  const stageDrawn = useMemo(() => (stageMeshes === null ? null : stageMeshes.map((m, k) => stageDesigned?.[k] ?? m)), [stageMeshes, stageDesigned]);
  const stageEdge = useMemo(() => stageEdgeOf(palette, metalOpacity), [palette, metalOpacity]);
  const stagedMetal = useMemo(() => {
    const stages = scene.assembly?.stages ?? [];
    return stageDrawn === null ? {} : stageMeshLayers(stageDrawn, stages, (k) => stagePaintOf(palette, stages[k]?.label_offset, stageEdge), metalOpacity, palette.split, lineOpacity);
  }, [stageDrawn, scene.assembly, palette, metalOpacity, stageEdge, lineOpacity]);
  const stagedOver = useMemo(() => {
    if (stageMeshes === null || stageDesigned === null || !layers.solved) return {};
    // only over the stages drawn as designed
    const over = stageMeshes.map((m, k) => (stageDesigned[k] != null ? m : null));
    return stageOverLayers(over, null, scene.assembly?.stages ?? [], palette.authored, scene.authored.width, scene.authored.dash_px);
  }, [stageMeshes, stageDesigned, layers.solved, scene.assembly, palette.authored, scene.authored]);
  const wholeMarks = useMemo(() => (stageMeshes === null ? null : assemblyMarks3d(scene.marks.seams ?? [], scene.assembly?.stations3d ?? [], palette)), [stageMeshes, scene.marks.seams, scene.assembly, palette]);
  const look = usePathLook();
  const choices = useColorChoices();
  const draw = useMemo(() => pathDrawOf(look, paths, choices, palette.mode), [look, paths, choices, palette.mode]);
  const runPaths = useMemo(() => (paths === null ? null : pathLayers(paths, view.id, 3, palette.mode, pathsOpacity, draw)), [paths, view.id, palette.mode, pathsOpacity, draw]);
  const liveLayers = useLiveLayers(live, view.id, 3, palette.mode, look.opacity, draw);
  const authored = useMemo(
    () => authoredLayer(scene.arrays.authored[view.id], palette.authored, scene.authored.width, scene.authored.dash_px),
    [scene.arrays.authored, scene.authored, view.id, palette.authored],
  );
  // The 3-D view shades no field: with the layer drawn it marks the cuts
  // the sections show (view.field's frames), dashed.
  const frameData = useMemo(() => (field.drawn ? (field.data?.cutFrames ?? NO_FRAMES) : NO_FRAMES), [field.drawn, field.data]);
  const frames = useMemo(() => {
    const d = dashOf(LINE.cut_frame_dash);
    return framesLayer(frameData, palette.cutFrame, LINE.cut_frame_width, d === null ? null : { on: d[0], off: d[1], offset: 0 });
  }, [frameData, palette.cutFrame]);
  // Hover and picking in 3-D: the nearest drawn record on the screen, of a
  // flight's live paths while they are drawn (livePickOf).
  const activeRun = useApp((s) => s.state?.active ?? null);
  const pick = livePickOf(live, layers.paths, paths, activeRun);
  const run = pick.run;
  const pickPaths = pick.paths;
  const pickIon = useApp((s) => (s.viewPick?.kind === "path" && s.viewPick.run === run ? s.viewPick.ion : null));
  const coords = useMemo(() => (pickPaths === null || !layers.paths ? null : recordCoords(pickPaths, view.id, 3)), [pickPaths, view.id, layers.paths]);
  const precision = useApp((s) => s.prefs.precision);
  // The records' screen positions at the camera as drawn, with a grid over
  // them: built on the first pick after the camera rests, kept until the
  // camera or the run moves on.
  const screenIndex = useRef<ScreenIndex | null>(null);
  const hoverAt = (at: Px): Hover | null => {
    const proj = stage.gl?.projection3d(view.id) ?? null;
    const offsets = pickPaths?.arrays?.offsets.data;
    if (proj === null || pickPaths === null || coords === null || offsets === undefined) return null;
    screenIndex.current = screenIndexOf(screenIndex.current, coords, offsets, proj);
    return hover3d({ scene, paths: pickPaths, coords, shown: () => true, project: projectorOf(proj), at, precision, index: screenIndex.current });
  };
  const hov = useHoverFrame(hoverAt);
  const picked = useMemo(() => (layers.paths ? pickedLayers(pickPaths, pickIon, view.id, 3, palette, draw) : {}), [layers.paths, pickPaths, pickIon, view.id, palette, draw]);
  // The 3-D cut's plane in axis ink with its handle (board R8 Capped cuts):
  // while dragged only the outline moves; the engine cuts on release.
  const planeAxis = scene.cut3d?.axis ?? null;
  const planeCut = axisCutOf(scene, planeAxis, cutOf);
  const [planeDrag, setPlaneDrag] = useState<number | null>(null);
  const planeAt = planeDrag ?? scene.cut3d?.at_mm ?? null;
  const plane = useMemo(() => cutPlaneLayer(view.extent_mm, planeAxis, planeAt, palette.axis, planeDrag !== null), [view.extent_mm, planeAxis, planeAt, palette.axis, planeDrag]);
  const cutting = useApp((s) => s.viewScene?.status === "loading" && cut3dOf(s.viewScene?.scene ?? null, s.viewCut3d[deck]).axis !== null);
  // The paths drawn here (the run's and a flight's live ones) are plain
  // one-pixel lines, at rest too, unless the viewer asks for the Paths width
  // and they number no more points than the limit (Preferences › General;
  // pathsAsDrawn); a change redraws and sends nothing.
  const runLine = layers.paths ? (runPaths?.paths ?? null) : null;
  const liveLine = layers.paths ? (liveLayers["paths:live"] ?? null) : null;
  const rule = usePathRule();
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  const lines = useMemo(() => pathsAsDrawn(runLine, liveLine, rule), [runLine, liveLine, rule]);
  // The run's paths cased at rest while the metal is drawn filled (board R20
  // Q3: the 3-D view as the sections), up to the same limit.
  const under = useMemo(
    () => (look.halo ? { shaded: false, metal: [...Object.values(surface), ...Object.values(caps), ...Object.values(stagedMetal).filter((l) => l?.type === "mesh")] } : NOTHING_UNDER),
    [look.halo, surface, caps, stagedMetal],
  );
  const casing = useMemo(() => (runLine === null || runLine.type !== "paths" || !lines.cased ? null : pathCasing(runLine, palette.pathCasing, under)), [runLine, lines.cased, palette.pathCasing, under]);
  const casedRun = runLine !== null && casingWanted(under);
  // The glow under the paths drawn wide (Electric Bugaloo with the glow
  // wanted); thin paths take none.
  const glowOn = useApp((s) => glowDrawn(s.prefs.theme, glowOf(s.prefs)));
  const glow = useMemo(() => (glowOn ? { run: pathGlowLayer(lines.run), live: pathGlowLayer(lines.live) } : { run: null, live: null }), [glowOn, lines]);
  const drawn = useMemo<Layers>(
    () => ({
      ...surface,
      ...caps,
      ...capEdges,
      ...outlines.layers,
      ...stagedMetal,
      ...stagedOver,
      authored: !designed && layers.authored ? authored : null,
      "solved:over": designed && layers.solved ? solvedOver : null,
      "solved:capsover": designed && layers.solved ? solvedCapsOver : null,
      selected: outlines.selected,
      bounds: layers.marks && wholeMarks === null ? marks.bounds : null,
      stations: layers.marks ? (wholeMarks === null ? marks.stations : wholeMarks.stations) : null,
      seams: layers.marks && wholeMarks !== null ? wholeMarks.seams : null,
      frames,
      casing,
      glow: glow.run,
      "glow:live": glow.live,
      paths: lines.run,
      markers: layers.paths ? (runPaths?.markers ?? null) : null,
      ends: layers.paths ? (runPaths?.dots ?? null) : null,
      crosses: layers.paths ? (runPaths?.crosses ?? null) : null,
      ...(layers.paths ? liveLayers : NO_LIVE),
      "paths:live": lines.live,
      pickcasing: null,
      pick: null,
      pickends: null,
      ...picked,
      cutplane: plane,
    }),
    [surface, caps, capEdges, outlines, stagedMetal, stagedOver, authored, marks, wholeMarks, layers.marks, layers.authored, layers.solved, layers.paths, runPaths, frames, casing, glow, liveLayers, lines, picked, plane, designed, solvedOver, solvedCapsOver],
  );

  // The lit metal's lights for the theme in effect (the engine's
  // lighting_3d: Dark lifts its ambient, board R20 Q7).
  useEffect(() => {
    if (stage.gl === null) return;
    stage.gl.setLighting(view.id, metalLighting(palette.mode));
    stage.requestRender();
  }, [stage, view.id, palette.mode]);

  useEffect(() => {
    if (stage.gl === null) return;
    stage.gl.setLayers(view.id, "3d", drawn);
    stage.requestRender();
  }, [stage, view.id, drawn]);

  useEffect(() => {
    const el = plotRef.current;
    if (stage.gl === null || el === null || frame === null) return;
    stage.gl.attach3d(view.id, el, frame, presetPose(frame, store.getState().viewPresets[key] ?? "iso"));
    setBasis(stage.gl.basis3d(view.id));
    stage.still(view.id);
  }, [stage, view.id, frame, key, store]);

  // A new size draws every view (a new place with no new size is found by
  // the renderer, which then draws every view).
  useEffect(() => stage.requestRender(), [stage, size]);

  // A wheel notch is one zoom step: the orbit controls report it as a drag
  // that starts and ends at once, so the view stays moving until the wheel
  // settles (viewport/motion.ts).
  useEffect(() => {
    const el = plotRef.current;
    if (el === null) return;
    const onWheel = () => stage.moved(view.id, "wheel");
    el.addEventListener("wheel", onWheel, { passive: true });
    return () => el.removeEventListener("wheel", onWheel);
  }, [stage, view.id]);

  // An orbit, pan or zoom (pointer, wheel or keys) turns the triad and
  // hides the readout until the camera rests.
  const cameraMoved = hov.cameraMoved;
  useEffect(
    () =>
      stage.onCamera(view.id, () => {
        setBasis(stage.gl?.basis3d(view.id) ?? null);
        cameraMoved();
      }),
    [stage, view.id, cameraMoved],
  );

  useEffect(
    () =>
      stage.register(view.id, () => {
        const el = plotRef.current;
        return el === null ? null : { id: view.id, el, kind: "3d" };
      }),
    [stage, view.id],
  );

  const choose = useCallback(
    (p: Preset3d) => {
      store.getState().setViewPreset(key, p);
      if (frame !== null && stage.gl !== null) {
        stage.gl.pose3d(view.id, presetPose(frame, p), true);
        setBasis(stage.gl.basis3d(view.id));
        stage.still(view.id);
      }
    },
    [store, key, frame, stage, view.id],
  );

  const firstFit = useRef(fitSerial);
  useEffect(() => {
    if (fitSerial === firstFit.current) return;
    firstFit.current = fitSerial;
    choose(store.getState().viewPresets[key] ?? "iso");
  }, [fitSerial, choose, store, key]);

  const press3 = useRef<Px | null>(null);
  const clicks = useClickUndo();
  const at3 = (e: React.PointerEvent<HTMLDivElement>): Px => {
    const r = e.currentTarget.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  // Z held: a drag draws the zoom box (the orbit controls' drag is off
  // meanwhile, gl.boxKey3d); it never picks.
  const boxDrag = useBoxDrag(() => undefined);
  // The box's center becomes the camera's target, in the view plane, and
  // the zoom grows until the box's tighter side fills the view; drawn at
  // rest at once, as a preset or Fit is.
  const zoomToBox = (b: Box, el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    const step = boxStep3d(r.width, r.height, ...b);
    if (step === null || stage.gl === null) return;
    stage.gl.pan3d(view.id, step.dx, step.dy);
    store.getState().setViewZoomHeld(stage.gl.zoom3d(view.id, step.factor) ?? null);
    setBasis(stage.gl.basis3d(view.id));
    stage.still(view.id);
    cameraMoved();
  };
  const onPointerDown3 = (e: React.PointerEvent<HTMLDivElement>) => {
    press3.current = e.button === 0 ? at3(e) : null;
    hov.leave();
    if (e.button !== 0 || !stage.boxKey()) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    press3.current = null;
    boxDrag.start(at3(e), true);
  };
  const onPointerMove3 = (e: React.PointerEvent<HTMLDivElement>) => {
    if (boxDrag.active()) boxDrag.move(at3(e));
    else if (e.buttons === 0) hov.move(at3(e));
  };
  // A pointer the browser takes back (a touch turned into a scroll) ends a
  // box with no zoom, and picks nothing.
  const onPointerCancel3 = () => {
    press3.current = null;
    boxDrag.end([0, 0]);
  };
  // A click (not an orbit) picks the record under the pointer while Pick
  // ion is on (off, it does what a click on empty space does: nothing);
  // after an orbit or a box zoom the readout comes back where the pointer
  // rests.
  const onPointerUp3 = (e: React.PointerEvent<HTMLDivElement>) => {
    const [x, y] = at3(e);
    if (boxDrag.active()) {
      const b = boxDrag.end([x, y]);
      if (b !== null) zoomToBox(b, e.currentTarget);
    }
    if (!isClick(press3.current, x, y)) {
      press3.current = null;
      clicks.dragged();
      const el = e.currentTarget;
      if (x >= 0 && y >= 0 && x <= el.clientWidth && y <= el.clientHeight) hov.move([x, y]);
      return;
    }
    press3.current = null;
    clicks.clicked();
    if (run === null || !store.getState().viewPickMode) return;
    const hv = hoverAt([x, y]);
    const a = pickPaths?.arrays ?? null;
    const ion = hv?.record == null || a === null ? null : (a.ion?.data[pathOfRecord(a.offsets.data, hv.record)] ?? null);
    if (ion === null) return;
    const st = store.getState();
    st.setViewPick({ kind: "path", run, ion, only: st.viewPick?.kind === "path" ? st.viewPick.only : false });
    if (st.selection?.kind === "electrode") st.select(null);
  };
  // The plane's handle: dragged along the cut axis as the camera shows it
  // (the screen motion of one mm along the axis), snapped to nodes.
  const handleDrag = useRef<{ x: number; y: number; at: number; per: Px } | null>(null);
  const project = basis !== null ? (stage.gl?.projector3d(view.id) ?? null) : null;
  const handleAt = project !== null && planeAxis !== null && planeAt !== null && view.extent_mm !== null ? project(cutHandlePoint(view.extent_mm, planeAxis, planeAt)) : null;
  const onHandleDown = (e: React.PointerEvent<SVGCircleElement>) => {
    if (e.button !== 0 || project === null || planeAxis === null || planeAt === null || view.extent_mm === null) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const a = project(cutHandlePoint(view.extent_mm, planeAxis, planeAt));
    const b = project(cutHandlePoint(view.extent_mm, planeAxis, planeAt + 1));
    if (a === null || b === null) return;
    handleDrag.current = { x: e.clientX, y: e.clientY, at: planeAt, per: [b[0] - a[0], b[1] - a[1]] };
    setPlaneDrag(planeAt);
  };
  const handleMm = (e: React.PointerEvent): number | null => {
    const d = handleDrag.current;
    if (d === null || planeCut === null) return null;
    const n2 = d.per[0] ** 2 + d.per[1] ** 2;
    if (n2 < 1e-6) return d.at;
    const mm = d.at + ((e.clientX - d.x) * d.per[0] + (e.clientY - d.y) * d.per[1]) / n2;
    return snapCut(planeCut, mm)?.at ?? null;
  };
  const onHandleMove = (e: React.PointerEvent<SVGCircleElement>) => {
    if (handleDrag.current !== null) setPlaneDrag(handleMm(e));
  };
  const onHandleUp = (e: React.PointerEvent<SVGCircleElement>) => {
    const at = handleMm(e);
    handleDrag.current = null;
    setPlaneDrag(null);
    if (at !== null && planeAxis !== null && at !== scene.cut3d?.at_mm) store.getState().setViewCut(planeAxis, at);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (pickKey(e)) return;
    if (e.ctrlKey || e.metaKey || e.altKey || maxKey(e, maximized, toggleMax)) return;
    const gl = stage.gl;
    // the arrows turn by a fixed step about the screen's axes; with Shift
    // they pan
    const arrow = arrowAction3d(e.key, e.shiftKey);
    const h = plotRef.current?.clientHeight ?? 0;
    const zoom = e.key === "+" || e.key === "=" ? ZOOM_STEP : e.key === "-" || e.key === "_" ? 1 / ZOOM_STEP : null;
    if (arrow !== null || zoom !== null) {
      // a step is motion: marked before the camera turns, so the change
      // it reports is drawn as this view moving
      stage.moved(view.id, "key");
      if (arrow?.kind === "turn") gl?.turn3d(view.id, arrow.yaw, arrow.pitch);
      else if (arrow?.kind === "pan") gl?.pan3d(view.id, arrow.dx * h * PAN_STEP, arrow.dy * h * PAN_STEP);
      else if (zoom !== null && gl != null) store.getState().setViewZoomHeld(gl.zoom3d(view.id, zoom) ?? null);
    } else if (e.key === "f" || e.key === "F" || e.key === "0") {
      // a fit (F: the preset's pose; 0: Iso) leaves the zoom range's end
      choose(e.key === "0" ? "iso" : preset);
      store.getState().setViewZoomHeld(null);
    } else return;
    e.preventDefault();
    e.stopPropagation();
  };

  // The presets side by side, or folded into one menu when the header has
  // no room for them (usePresetFold).
  const cams = folded
    ? [<PresetMenu key="presets" preset={preset} choose={choose} />]
    : PRESETS.map((p) => (
        <button key={p} type="button" className="view-cam" aria-pressed={preset === p} onClick={() => choose(p)}>
          {PRESET_LABEL[p]}
        </button>
      ));
  // Show › Design draws here too under As solved; the engine's reason where
  // this view has none.
  const designWhy = !designed && layers.authored ? authoredNote(scene, view.id) : null;
  const triad = basis ?? (frame !== null ? screenBasis(presetPose(frame, preset)) : null);
  const names = ["x", "y", "z"].map((a) => scene.axes3d.find((x) => x.deck_axis === a)?.name ?? a);
  const base = mesh === null && stageMeshes === null ? "the engine sent no 3-D surface for this view" : `orthographic · drag to rotate, right-drag to pan, wheel to zoom · keys: ${viewKeys(view)}`;
  const why3d = field.drawn ? (field.data?.views[view.id]?.reason ?? null) : null;
  const cutsText = frameData.length > 0 ? `dashed frames: ${frameData.map((f) => f.text).join(", ")}` : null;
  const outlineText = metalOpacity === 0 ? (mesh?.featureEdges?.note ?? null) : null;
  const pathsNot = layers.paths && runPaths?.why != null ? `paths not drawn: ${runPaths.why}` : null;
  // Drawn as a density, the 3-D view keeps the paths (board R8_Density).
  const densityNote = density !== null ? "paths: the density draws in the 2-D views" : null;
  const designedNote = designedWhy !== null ? `${drawLabel(scene, AS_DESIGNED)}: ${designedWhy}` : null;
  // the pooled surface's note, once hidden from the banners, stays here
  // (board R23 Q12)
  const pooledNote = useApp((s) => (scene.pooled?.note != null && s.viewNotesHidden[s.workspace]?.["pooled"] === scene.pooled.note ? scene.pooled.note : null));
  const note = [base, why3d, cutsText, designedNote, outlineText, designWhy === null ? null : `${overlayLabel(scene, AS_SOLVED)}: ${designWhy}`, pathsNot, densityNote, pooledNote, stalePathsNote(layers.paths, paths)].filter((x): x is string => x !== null).join(" · ");
  return (
    <figure className={`view-tile${tile.large ? " large" : ""}`} data-view={view.id} aria-label={`${view.label} view`}>
      <Caption
        view={view}
        sub={designed && mesh !== null && mesh.note !== "" ? mesh.note : null}
        mainRef={headRef}
        canWrap={folded}
        extra={[...cams, <LiveBadge key="live" live={live} />]}
        fieldChip={cutting ? { text: "CUTTING…", tone: "info", title: "view.scene is cutting the surface (no solve); the last cut stays drawn" } : null}
        drawNote={pathsNote(lines, rule.limit, casedRun, () => openPrefsAt("thin-paths"))}
        badge={{ text: "ortho", stretched: false }}
        maximized={maximized}
        toggleMax={toggleMax}
      />
      <div className="view-body">
        <div
          className="view-plot view-plot-3d"
          ref={plotRef}
          tabIndex={0}
          role="group"
          aria-roledescription="view"
          aria-label={keysHelp(view)}
          onKeyDown={onKeyDown}
          onPointerDown={onPointerDown3}
          onPointerMove={onPointerMove3}
          onPointerUp={onPointerUp3}
          onPointerCancel={onPointerCancel3}
          onPointerLeave={hov.leave}
          onDoubleClick={() => {
            clicks.undo();
            choose(preset);
            store.getState().setViewZoomHeld(null);
          }}
        />
        {triad !== null && <Triad basis={triad} names={names} />}
        <div className="view-pick-layer" style={{ inset: 0 }}>
          <svg className="view-marks" aria-hidden="true" width="100%" height="100%">
            {hov.hover?.ring != null && <circle cx={hov.hover.ring[0]} cy={hov.hover.ring[1]} r={5} fill="none" stroke={palette.axis ?? "currentColor"} strokeWidth={1.6} />}
            {boxDrag.box !== null && <BoxBand box={boxDrag.box} dx={0} dy={0} />}
            {handleAt !== null && (
              <g>
                <circle className="view-cut-handle" cx={handleAt[0]} cy={handleAt[1]} r={8} stroke={palette.axis ?? "currentColor"} strokeWidth={1.6} onPointerDown={onHandleDown} onPointerMove={onHandleMove} onPointerUp={onHandleUp}>
                  <title>{scene.cut3d?.text ?? ""}</title>
                </circle>
                {planeDrag !== null && planeAxis !== null && (
                  <text className="view-cut-readout" x={handleAt[0] + 12} y={handleAt[1] + 4}>
                    {`${planeAxis} ${formatNumber(planeDrag, 6)} mm (node ${snapCut(planeCut ?? {}, planeDrag)?.node ?? ""}) · release to cut`}
                  </text>
                )}
              </g>
            )}
          </svg>
          {hov.hover !== null && plotRef.current !== null && <HoverTip hover={hov.hover} width={plotRef.current.clientWidth} />}
        </div>
      </div>
      <div className="view-grid-note num">{note}</div>
    </figure>
  );
}

function TileOff({ tile }: { tile: Tile }) {
  const view = tile.view;
  return (
    <figure className={`view-tile disabled${tile.large ? " large" : ""}`} data-view={view.id} aria-label={`${view.label} view`}>
      <figcaption className="view-caption">
        <span className="view-label">{view.label}</span>
      </figcaption>
      <div className="view-body">
        <p className="view-empty">{view.reason}</p>
      </div>
    </figure>
  );
}

function TileOf(props: TileProps) {
  const v = props.tile.view;
  if (!v.enabled) return <TileOff tile={props.tile} />;
  if (v.kind === "3d") return <Tile3d {...props} />;
  return <Tile2d {...props} />;
}

// ---------------------------------------------------------------- toolbar

function GridControls() {
  const grid = useApp((s) => s.prefs.grid);
  const setPrefs = useApp((s) => s.setPrefs);
  const [fixed, setFixed] = useState(grid.spacing === "auto" ? "" : String(grid.spacing));
  const fixedValue = Number(fixed);
  const fixedOk = fixed.trim() !== "" && Number.isFinite(fixedValue) && fixedValue > 0;
  return (
    <div className="grid-controls">
      <label>
        Grid{" "}
        <select aria-label="Grid style" value={grid.style} onChange={(e) => setPrefs({ grid: { ...grid, style: e.target.value as GridPrefs["style"] } })}>
          {GRID_STYLES.map((g) => (
            <option key={g} value={g}>
              {GRID_STYLE_LABEL[g]}
            </option>
          ))}
        </select>
      </label>
      <select
        aria-label="Grid spacing"
        value={grid.spacing === "auto" ? "auto" : "fixed"}
        onChange={(e) => {
          if (e.target.value === "auto") setPrefs({ grid: { ...grid, spacing: "auto" } });
          else if (fixedOk) setPrefs({ grid: { ...grid, spacing: fixedValue } });
          else setFixed("");
        }}
      >
        <option value="auto">auto (1-2-5)</option>
        <option value="fixed">fixed</option>
      </select>
      <input
        aria-label="Fixed grid spacing in mm"
        className="num grid-fixed"
        inputMode="decimal"
        placeholder="mm"
        value={fixed}
        aria-invalid={fixed !== "" && !fixedOk}
        onChange={(e) => {
          setFixed(e.target.value);
          const v = Number(e.target.value);
          if (e.target.value.trim() !== "" && Number.isFinite(v) && v > 0) setPrefs({ grid: { ...grid, spacing: v } });
        }}
      />
      <span className="unit">mm</span>
    </div>
  );
}

// The V key's words, in the view tabs' tooltips, the views' keys and Help.
export const VIEW_STEP_KEYS = "V steps to the next view, Shift+V to the previous (a maximized view: the next is maximized)";

// Choosing a view: it becomes the active one; while a view is maximized, the
// one chosen is maximized instead (a tab click, the folded menu, V).
function useChooseView(maximized: boolean): (v: ViewInfo) => void {
  const setActiveView = useApp((s) => s.setActiveView);
  const setMaximized = useApp((s) => s.setMaximized);
  return (v: ViewInfo) => {
    if (!v.enabled) return;
    setActiveView(v.id);
    if (maximized) setMaximized(v.id);
  };
}

// While a view is maximized, a tab maximizes the view it names instead.
function ViewTabs({ views, active, maximized }: { views: ViewInfo[]; active: ViewInfo | null; maximized: boolean }) {
  const choose = useChooseView(maximized);
  const base = useId();
  return (
    <div role="tablist" aria-label="Views" className="view-tabs">
      {views.map((v) => (
        <button
          key={v.id}
          type="button"
          role="tab"
          className="view-tab"
          data-view={v.id}
          aria-selected={v.id === active?.id}
          aria-disabled={!v.enabled || undefined}
          aria-describedby={v.reason !== null ? `${base}-${v.id}` : undefined}
          aria-keyshortcuts="V Shift+V"
          title={v.reason ?? `${v.note}${v.note !== "" ? " · " : ""}${VIEW_STEP_KEYS}`}
          onClick={() => choose(v)}
        >
          {v.label}
          {v.reason !== null && (
            <span id={`${base}-${v.id}`} className="sr-only">
              not drawn: {v.reason}
            </span>
          )}
        </button>
      ))}
    </div>
  );
}

// The view tabs folded to fit the toolbar's one row (board R19 Q12): one
// menu named for the open view ("z–x section ▾") that chooses any of them.
function ViewTabsMenu({ views, active, maximized }: { views: ViewInfo[]; active: ViewInfo | null; maximized: boolean }) {
  const choose = useChooseView(maximized);
  return (
    <ToolbarMenu
      label={`${active?.label ?? "Views"} ▾`}
      name="Views"
      title={`The views: ${views.map((v) => v.label).join(", ")}. Folded into one menu: the toolbar is too narrow to show them side by side. ${VIEW_STEP_KEYS}.`}
      disabledReason={views.length === 0 ? "nothing is drawn" : null}
      on={false}
      popClass="field-pop view-cam-pop"
    >
      {(close) => (
        <div role="radiogroup" aria-label="Views" className="view-cam-list">
          {views.map((v) => (
            <button
              key={v.id}
              type="button"
              role="radio"
              aria-checked={v.id === active?.id}
              aria-disabled={!v.enabled || undefined}
              className="btn view-chip-btn"
              data-view={v.id}
              title={v.reason ?? v.note}
              onClick={() => {
                if (!v.enabled) return;
                choose(v);
                close();
              }}
            >
              {v.label}
            </button>
          ))}
        </div>
      )}
    </ToolbarMenu>
  );
}

// The Design layer's reason when no view (the 3-D view included) draws a
// Design overlay: the engine's.
function authoredWhy(scene: SceneData | null): string | null {
  if (scene === null) return "nothing is drawn";
  if (scene.authored.reason !== null) return scene.authored.reason;
  const drawn = scene.views.filter((v) => v.enabled);
  if (drawn.some((v) => scene.arrays.authored[v.id] !== undefined)) return null;
  return drawn.map((v) => scene.authored.views[v.id]?.reason).find((r) => r !== undefined) ?? "the engine sent no Design overlay for any view";
}

// The stamp of the metal every view draws, said once in the engine's words
// (board R14 Q3, Q4), in the results pane's tab row above Pick ion while the
// View tab is open (board R19 part 2): under the Draw in force (As designed:
// the declared shapes, not the solved grid); its tooltip says what the stamp
// means. Captures and reports keep the stamps themselves.
export function ViewStamp() {
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const draw = useDraw();
  if (scene === null) return null;
  const label = drawnStampLabel(scene, draw);
  if (label === undefined) {
    return (
      <span className="view-chip view-stamp" title="view.scene sent no stamp_label">
        —
      </span>
    );
  }
  // the preview's banner, which the viewer may hide, stays in the stamp's
  // tooltip (board R23 Q12; charter 4: the stamp keeps PREVIEW)
  const banner = scene.banner !== null && scene.banner !== "" ? ` ${scene.banner}` : "";
  return (
    <span className="view-chip view-stamp" data-stamp={label.stamp} title={`${label.title}${banner}`}>
      {label.text}
    </span>
  );
}

// Capture: the views on screen as a PNG the engine draws (view.capture) and
// the browser downloads; what it drew and did not is the engine's note, in
// the status bar and Activity.
function CaptureButton({ onScreen, disabledReason }: { onScreen: string[]; disabledReason: string | null }) {
  const capturing = useApp((s) => s.capturing);
  const captureViews = useApp((s) => s.captureViews);
  const why = disabledReason ?? (onScreen.length === 0 ? "nothing is drawn" : capturing ? "capturing the views" : null);
  return (
    <CmdButton
      command="view.capture"
      label="Capture"
      className="view-chip-btn"
      title="Capture the views on screen as a PNG, drawn by the engine's static renderer, and download it"
      disabledReason={why}
      onClick={() => void captureViews(onScreen)}
    >
      Capture
    </CmdButton>
  );
}

// Pick ion: a mode, off by default (session memory, not saved). On, a click
// on a path picks that ion; off, it acts as a click on empty space, and
// turning it off clears the picked ion.
function PickIonButton({ disabledReason }: { disabledReason: string | null }) {
  const on = useApp((s) => s.viewPickMode);
  const setViewPickMode = useApp((s) => s.setViewPickMode);
  return (
    <CmdButton
      action="view-pick-ion"
      label="Pick ion"
      className="view-chip-btn"
      title="On: a click on a path picks that ion (its card; [ and ] step through the ions). Off: a click on a path acts as a click on empty space. Turning it off clears the picked ion; Esc clears it and leaves this as it is."
      pressed={on}
      disabledReason={disabledReason}
      onClick={() => setViewPickMode(!on)}
    >
      Pick ion
    </CmdButton>
  );
}

function Toolbar({
  scene,
  views,
  active,
  layout,
  pathsWhy,
  pendingWhy,
  maxView,
  field,
  fieldHeldOff,
  onScreen,
}: {
  scene: SceneData | null;
  views: ViewInfo[];
  active: ViewInfo | null;
  layout: ViewLayout;
  pathsWhy: string | null;
  // The meshes' preview is drawn (I/O › Meshes): why the loaded deck's
  // tools are off (the engine's banner); null for a deck.
  pendingWhy: string | null;
  maxView: ViewInfo | null;
  field: FieldShown;
  // The field is off while the paths' density draws (board R8_Density).
  fieldHeldOff: { text: string; help: string } | null;
  // The ids of the views on screen, which Capture draws.
  onScreen: string[];
}) {
  const setViewLayout = useApp((s) => s.setViewLayout);
  const rowRef = useRef<HTMLDivElement>(null);
  const fold = useRowFold(rowRef);
  const show = <ShowMenuButton scene={scene} views={views} pathsWhy={pathsWhy} pendingWhy={pendingWhy} field={field} fieldHeldOff={fieldHeldOff} />;
  return (
    <div className="viewport-toolbar" role="toolbar" aria-label="View controls" ref={rowRef} data-fold={fold || undefined}>
      <div className="layout-switch" role="group" aria-label="View layout">
        {VIEW_LAYOUTS.map((l) => {
          const Icon = LAYOUT_ICON[l];
          return (
            <CmdButton
              key={l}
              action={`view-layout-${l}`}
              label={VIEW_LAYOUT_LABEL[l]}
              title={maxView !== null ? `${VIEW_LAYOUT_LABEL[l]} (restores the views)` : VIEW_LAYOUT_LABEL[l]}
              className="icon-btn"
              pressed={maxView === null && layout === l}
              onClick={() => setViewLayout(l)}
            >
              <Icon size={ICON_SIZE} stroke={ICON_STROKE} />
            </CmdButton>
          );
        })}
      </div>
      {fold >= FOLD_TABS ? <ViewTabsMenu views={views} active={maxView ?? active} maximized={maxView !== null} /> : <ViewTabs views={views} active={maxView ?? active} maximized={maxView !== null} />}
      <span className="spacer" />
      {maxView !== null && (
        <span className="view-max-note" role="status">
          {maxView.label} maximized · M or Esc restores
        </span>
      )}
      {/* one row (board R19 part 2, decided c): Metal, Colors, Field, Show,
          Paths, Cut, Capture, Pick ion; the stamp is in the tab row above */}
      <MetalMenuButton short={fold >= FOLD_METAL} />
      <ColorsMenuButton short={fold >= FOLD_COLORS} />
      <FieldMenuButton shown={field} heldOff={fieldHeldOff} short={fold >= FOLD_FIELD} />
      {show}
      <PathsMenuButton short={fold >= FOLD_PATHS} />
      <CutMenuButton scene={scene} refused={pendingWhy ?? scene?.assembly?.unavailable["cut"] ?? null} short={fold >= FOLD_CUT} />
      <CaptureButton onScreen={scene === null ? [] : onScreen} disabledReason={pendingWhy} />
      <PickIonButton disabledReason={scene === null ? "nothing is drawn" : pendingWhy} />
    </div>
  );
}

// The toolbar row's measured fold (board R19 Q12, decided o): when the row
// does not fit its width, first the view tabs fold into one menu, then the
// menu faces drop their values right to left (Cut, Paths, Colors, Metal,
// Field); measured on the row itself (the divider, the Text size), never on
// the window. Under the last fold the row wraps, as before.
const FOLD_TABS = 1;
const FOLD_CUT = 2;
const FOLD_PATHS = 3;
const FOLD_COLORS = 4;
const FOLD_METAL = 5;
const FOLD_FIELD = 6;

// The fold level the row needs: after every render, the row's items'
// widths with the gaps (the spacer counted as nothing) are measured against
// its room at the level drawn; a row that does not fit folds one level
// more, and one that fits unfolds a level once the room is as wide as that
// level needed when it was last drawn.
function useRowFold(rowRef: React.RefObject<HTMLDivElement>): number {
  const [level, setLevel] = useState(0);
  const needs = useRef<number[]>([]);
  const check = useCallback(() => {
    const el = rowRef.current;
    if (el === null) return;
    const cs = getComputedStyle(el);
    const pad = (Number.parseFloat(cs.paddingLeft) || 0) + (Number.parseFloat(cs.paddingRight) || 0);
    const room = el.clientWidth - pad;
    const kids = Array.from(el.children);
    const gap = Number.parseFloat(cs.columnGap);
    const gaps = Number.isFinite(gap) ? gap * Math.max(0, kids.length - 1) : 0;
    const need = kids.reduce((w, k) => w + (k.classList.contains("spacer") ? 0 : k.getBoundingClientRect().width), gaps);
    needs.current[level] = need;
    if (need > room + 0.5 && level < FOLD_FIELD) setLevel(level + 1);
    else if (level > 0 && (needs.current[level - 1] ?? Infinity) <= room) setLevel(level - 1);
  }, [rowRef, level]);
  useLayoutEffect(check);
  useLayoutEffect(() => {
    const el = rowRef.current;
    if (el === null || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(check);
    ro.observe(el);
    return () => ro.disconnect();
  }, [rowRef, check]);
  return level;
}

// The Show menu (board R19 part 2): the layers the views draw (Shading and
// Contours with their keys, Show's outline of the other drawing, Paths,
// Bounds, Stretch), Fit, and the display grid. Its button reads "Show" (Q10);
// its tooltip names what is shown.
function ShowMenuButton({
  scene,
  views,
  pathsWhy,
  pendingWhy,
  field,
  fieldHeldOff,
}: {
  scene: SceneData | null;
  views: ViewInfo[];
  pathsWhy: string | null;
  pendingWhy: string | null;
  field: FieldShown;
  fieldHeldOff: { text: string; help: string } | null;
}) {
  const layers = useApp((s) => s.viewLayers);
  const stretch = useApp((s) => s.viewStretch);
  const draw = useDraw();
  const nothing = scene === null ? "nothing is drawn" : null;
  const noMarks = scene !== null && scene.marks.bounds.length + scene.marks.stations.length + (scene.marks.seams?.length ?? 0) === 0 ? "the deck declares no bounds or stations" : null;
  const designed = draw === AS_DESIGNED;
  const over = overlayOf(scene, draw);
  const rows = showRows(scene, designed, over, nothing ?? pendingWhy ?? pathsWhy, nothing ?? pendingWhy ?? noMarks);
  const shown = [
    ...(field.settings?.shading === true ? [FIELD_CONTROLS.shading.label] : []),
    ...(field.settings?.contours === true ? [FIELD_CONTROLS.contours.label] : []),
    ...rows.filter(([id, , , why]) => why === null && layers[id]).map(([, label]) => label),
    ...(stretch ? ["Stretch"] : []),
  ];
  return (
    <ToolbarMenu
      label="Show"
      name="Show"
      title={`What the views draw. Shown: ${shown.length > 0 ? shown.join(", ") : "nothing but the metal"}`}
      disabledReason={nothing}
      on={false}
      popClass="field-pop show-pop"
      focusFirst="button.show-row:not([aria-disabled])"
    >
      {(close) => <ShowBody close={close} scene={scene} views={views} rows={rows} pendingWhy={pendingWhy} field={field} fieldHeldOff={fieldHeldOff} />}
    </ToolbarMenu>
  );
}

// A Show row: the layer it switches, its label, its help, and why it does
// not apply (null: it does).
type ShowRow = ["authored" | "solved" | "paths" | "marks", string, string, string | null];

// Show's layer rows under the Draw in force: the other drawing's outline
// (As solved: Design, its engine reason where no view has one; As designed:
// the solved or preview grid), Paths and Bounds with their reasons.
function showRows(scene: SceneData | null, designed: boolean, over: { label: string; help: string; reason: string | null }, pathsWhy: string | null, marksWhy: string | null): ShowRow[] {
  const nothing = scene === null ? "nothing is drawn" : null;
  return [
    designed ? ["solved", over.label, over.help, nothing ?? over.reason] : ["authored", over.label, over.help, authoredWhy(scene)],
    ["paths", "Paths", "The selected run's ion paths", pathsWhy],
    ["marks", "Bounds", "Bounds and stations", marksWhy],
  ];
}

function ShowBody({
  close,
  scene,
  views,
  rows,
  pendingWhy,
  field,
  fieldHeldOff,
}: {
  close: () => void;
  scene: SceneData | null;
  views: ViewInfo[];
  rows: ShowRow[];
  pendingWhy: string | null;
  field: FieldShown;
  fieldHeldOff: { text: string; help: string } | null;
}) {
  const layers = useApp((s) => s.viewLayers);
  const setViewLayer = useApp((s) => s.setViewLayer);
  const stretch = useApp((s) => s.viewStretch);
  const setViewStretch = useApp((s) => s.setViewStretch);
  const fitViews = useApp((s) => s.fitViews);
  const nothing = scene === null ? "nothing is drawn" : null;
  const noAxial = scene !== null && !views.some((v) => v.enabled && v.kind !== "3d" && isAxial(v)) ? "no view of this deck has an axial axis to stretch" : null;
  const toggle = (id: string, label: string, title: string, on: boolean, why: string | null, act: () => void) => (
    <CmdButton key={id} action={`view-show-${id}`} label={label} title={title} className="view-chip-btn show-row" pressed={why === null && on} disabledReason={why} onClick={act}>
      <span className="show-check" aria-hidden="true">
        {why === null && on ? "✓" : ""}
      </span>
      <span className="show-name">{label}</span>
    </CmdButton>
  );
  return (
    <div className="field-pop-body">
      <div className="field-pop-head">
        <strong>Show</strong>
        <span className="muted">every view · not saved in the deck</span>
        <span className="spacer" />
        <button type="button" className="icon-btn field-pop-close" aria-label="Close the Show settings (Esc)" title="Close (Esc)" onClick={close}>
          ×
        </button>
      </div>
      <div role="group" aria-label="Layers" className="show-rows">
        {pendingWhy !== null && <MeshShowChoice />}
        <ShowFieldToggles shown={field} disabledReason={nothing ?? fieldHeldOff?.help ?? null} />
        {rows.map(([id, label, title, why]) => toggle(id, label, title, layers[id], why, () => setViewLayer(id, !layers[id])))}
        {toggle("stretch", "Stretch", "Off: true scale. On: the transverse axis of the axial views is stretched, and a badge shows the ratio.", stretch, nothing ?? noAxial, () => setViewStretch(!stretch))}
      </div>
      <div className="show-fit">
        <CmdButton action="view-fit" label="Fit" className="view-chip-btn" title="Fit every view to the instrument (F)" disabledReason={nothing} onClick={fitViews}>
          Fit
        </CmdButton>
        <span className="muted">every view to the instrument (F, or a double-click)</span>
      </div>
      <div className="show-grid">
        <GridControls />
      </div>
      <p className="muted metal-note">S and C switch Shading and Contours while a view has the focus; F fits; {VIEW_STEP_KEYS}. The grid is drawn by the client and asks the engine for nothing.</p>
    </div>
  );
}

// View › Show on an open assembly (board R6_Assemblies): the whole assembly
// in the world frame, then each stage by number and name, in the engine's
// words; applied at once (no Set button). Show is only what the views draw:
// the stage being edited does not change. Nothing on a single deck.
function ShowRow() {
  const show = useApp((s) => s.state?.assembly?.show ?? null);
  const asm = useApp((s) => s.state?.assembly ?? null);
  const chosen = useApp((s) => s.viewShow);
  const setViewShow = useApp((s) => s.setViewShow);
  const labelId = useId();
  if (show === null) return null;
  const current = showOf(asm, chosen);
  return (
    <div className="view-show-row">
      <span id={labelId} className="muted" title={show.help}>
        {show.label}
      </span>
      <div role="radiogroup" aria-labelledby={labelId} className="view-show-subjects">
        {show.choices.map((c) => (
          <button key={c.id} type="button" role="radio" aria-checked={c.id === current} className="btn view-chip-btn" data-subject={c.id} title={show.help} onClick={() => setViewShow(c.id)}>
            {c.label}
          </button>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- legend

// The paths' legend: each series in its color with the engine's label, and,
// while the end marks are drawn (Paths › End marks), the marks with the
// fate names the engine gives each.
function PathsLegend({ paths, palette, ends }: { paths: PathsData; palette: ViewPalette; ends: boolean }) {
  const marks = ends ? (paths.end_marks ?? {}) : {};
  const names = paths.fate_names ?? {};
  const byShape = (shape: string) =>
    Object.entries(marks)
      .filter(([, s]) => s === shape)
      .map(([fate]) => names[fate] ?? `fate ${fate}`);
  const dots = byShape("dot");
  const crosses = byShape("cross");
  return (
    <span className="view-legend-group">
      {paths.legend_title ?? `Paths by ${paths.color_by ?? "series"}`}
      {paths.color_scale !== undefined && <span className="view-legend-note">the range is on the status line</span>}
      {(paths.series_info ?? []).map((s) => (
        <span key={s.key} className="view-legend-item">
          <span className="view-swatch-line" aria-hidden="true" style={{ borderTopColor: pick(s.color, palette.mode) ?? undefined }} />
          {s.label}
        </span>
      ))}
      {dots.length > 0 && <span>● {dots.join(", ")}</span>}
      {crosses.length > 0 && <span>× {crosses.join(", ")}</span>}
    </span>
  );
}

// A legend's line sample of an outline: its color and dash, or its colors
// taking turns in segments of `split` px (as the views draw it).
function LineSample({ style, split }: { style: OutlineStyle; split: number }) {
  const w = style.colors.length > 1 ? 36 : 24;
  const d = `M2 5H${w - 2}`;
  const k = style.colors.length;
  return (
    <svg className="view-line-sample" width={w} height={10} aria-hidden="true">
      {style.colors.map((c, j) => (
        <path
          key={j}
          d={d}
          stroke={c}
          strokeWidth={2}
          fill="none"
          strokeDasharray={k > 1 ? `${split} ${split * (k - 1)}` : (style.dash?.join(" ") ?? undefined)}
          strokeDashoffset={k > 1 ? -split * j : undefined}
        />
      ))}
    </svg>
  );
}

// A legend's swatch of a filled electrode (board R20: legends as swatches):
// its fill, and its edge as the views draw it (the axis ink with the slot's
// dash, or two or more colors taking turns in segments of `split` px).
function FillSample({ fill, edge, split }: { fill: string | null; edge: OutlineStyle | null; split: number }) {
  const w = 14;
  const h = 11;
  const inset = LINE.electrode_outline_width / 2;
  const k = edge?.colors.length ?? 0;
  return (
    <svg className="view-fill-swatch" width={w} height={h} aria-hidden="true" data-fill={fill ?? undefined}>
      <rect x={inset} y={inset} width={w - 2 * inset} height={h - 2 * inset} fill={fill ?? "none"} />
      {(edge?.colors ?? []).map((c, j) => (
        <rect
          key={j}
          x={inset}
          y={inset}
          width={w - 2 * inset}
          height={h - 2 * inset}
          fill="none"
          stroke={c}
          strokeWidth={LINE.electrode_outline_width}
          strokeDasharray={k > 1 ? `${split} ${split * (k - 1)}` : (edge?.dash?.join(" ") ?? undefined)}
          strokeDashoffset={k > 1 ? -split * j : undefined}
        />
      ))}
    </svg>
  );
}

// A sample of one drive group, of an electrode in two or more groups, or of
// the neutral: a filled swatch under a fill choice (its edge as palette
// draws it), a line sample of the edge from an engine without Colors.
function DriveSample({ palette, color, dash, multi }: { palette: ViewPalette; color: string; dash: number[] | null; multi?: OutlineStyle }) {
  if (palette.colors?.target !== "fill") return <LineSample style={multi ?? { colors: [color], dash }} split={palette.split} />;
  const edge: OutlineStyle | null = multi ?? (palette.axis === null ? null : { colors: [palette.axis], dash });
  return <FillSample fill={color} edge={edge} split={palette.split} />;
}

// A legend entry's sample, as a button that opens its color popover when
// the engine offers picks and words for the entry (board R22 part B); the
// bare sample otherwise.
// On the whole assembly an entry names its stage and its own key there
// (stage, pick_key; R23 Q5), and the pick is held in that stage's memory.
function PickableSample({ scene, choice, entryKey, entry, baseSlot, current, children }: { scene: SceneData; choice: string; entryKey: string; entry: Partial<PickEntry> & StageKeyed; baseSlot: number | null; current: string | null; children: ReactNode }) {
  const meta = scene.electrode_colors?.pick;
  if (meta === undefined || entry.pick_title === undefined || entry.pick_note === undefined) return <>{children}</>;
  const full: PickEntry = { own: entry.own ?? false, text: entry.text ?? entryKey, pick_title: entry.pick_title, pick_note: entry.pick_note, pick_warn: entry.pick_warn ?? false };
  return <EntryColorMenu choice={choice} entryKey={entry.pick_key ?? entryKey} stage={entry.stage ?? null} entry={full} meta={meta} baseSlot={baseSlot} current={current} swatch={children} />;
}

// The end of a legend group whose entries the viewer colored: the engine's
// Reset colors (n) for the Colors choice shown, and the picks it left out
// (an electrode or group the deck no longer has), in its words.
function PickFoot({ scene, choice }: { scene: SceneData; choice: string }) {
  const resetPicks = useApp((s) => s.resetPicks);
  const picks = scene.electrode_colors?.picks;
  const reset = picks?.reset[choice];
  const dropped = (picks?.dropped ?? []).filter((d) => d.choice === choice);
  return (
    <>
      {reset !== undefined && (
        <button type="button" className="link-btn legend-reset" data-action="reset-picks" onClick={() => resetPicks(choice)}>
          {reset}
        </button>
      )}
      {dropped.map((d) => (
        <span key={d.key} className="view-legend-note" data-pick-dropped={d.key}>
          {d.text}
        </span>
      ))}
    </>
  );
}

// The electrodes' legend for the chosen drive dimension: each group with a
// sample of its color and the engine's label in text ink; an electrode in
// two or more groups, and the neutral, when an electrode is drawn so.
function DriveLegend({ scene, palette }: { scene: SceneData; palette: ViewPalette }) {
  const legends = scene.electrode_colors?.legends ?? null;
  if (palette.colors?.id === "dc_voltage" && legends !== null) return <DcLegendView legend={legends.dc_voltage} mode={palette.mode} axis={palette.axis} />;
  if (palette.colors?.id === "each" && legends !== null) return <EachLegendView legend={legends.each} palette={palette} scene={scene} />;
  const dim = palette.dimension;
  const none = palette.none;
  if (dim === null) {
    return (
      <span className="view-legend-group" title={scene.drives.reason ?? undefined}>
        Electrodes
        {none !== null && <LineSample style={{ colors: [none], dash: null }} split={palette.split} />}
        <span className="view-legend-note">{scene.drives.reason}</span>
      </span>
    );
  }
  const multiOf = (e: SceneData["electrodes"][number]) => (e.drives[dim.id] ?? []).length > 1;
  const multiEl = scene.electrodes.find(multiOf);
  const multiEdge = multiEl === undefined ? null : palette.outline(multiEl.label);
  const multiFill = multiEl === undefined ? null : palette.fill(multiEl.label);
  return (
    <span className="view-legend-group" data-dimension={dim.id} title={dim.note ?? undefined}>
      {dim.legend_title}
      {dim.groups.map((g) => {
        const c = palette.group(g);
        return (
          <span key={g.key} className="view-legend-item" data-group={g.key} data-own={g.own || undefined} title={g.note ?? undefined}>
            {c !== null && (
              <PickableSample scene={scene} choice={dim.id} entryKey={g.key} entry={g} baseSlot={g.slot} current={c}>
                <DriveSample palette={palette} color={c} dash={g.dash_px} />
              </PickableSample>
            )}
            {g.text ?? g.label}
          </span>
        );
      })}
      {dim.n_multi > 0 && multiEdge !== null && multiEdge.colors.length > 1 && (
        <span className="view-legend-item">
          <DriveSample palette={palette} color={multiFill ?? multiEdge.colors[0]!} dash={null} multi={multiEdge} />
          {dim.multi_label}
        </span>
      )}
      {dim.n_none > 0 && none !== null && (
        <span className="view-legend-item">
          <DriveSample palette={palette} color={none} dash={null} />
          {dim.none_label}
        </span>
      )}
      <PickFoot scene={scene} choice={dim.id} />
    </span>
  );
}

// Colors › DC voltage's legend (board R19, decided k): the engine's title,
// its scale as a bar from its low end to its high end (symmetric about
// 0 V), its ticks, a mark at each voltage the electrodes take (their names
// in the mark's tooltip), and the engine's line on the electrodes.
function DcLegendView({ legend, mode, axis }: { legend: DcLegend; mode: ViewPalette["mode"]; axis: string | null }) {
  const stops = legend.stops[mode] ?? [];
  const gradient = stops.length > 1 ? `linear-gradient(to right, ${stops.map((s, i) => `${s} ${((100 * i) / (stops.length - 1)).toFixed(1)}%`).join(", ")})` : (stops[0] ?? undefined);
  return (
    <span className="view-legend-group" data-colors="dc_voltage" title={legend.rule}>
      {legend.title}
      {legend.ticks.length > 0 && <span className="dc-bar-tick">{legend.ticks[0]!.text}</span>}
      <span className="dc-bar" style={{ background: gradient, borderColor: axis ?? undefined }} role="img" aria-label={`${legend.title}: ${legend.ticks.map((t) => t.text).join(", ")}`}>
        {legend.marks.map((m) => (
          <span key={m.value} className="dc-bar-mark" style={{ left: `${(100 * m.at).toFixed(2)}%` }} title={m.text} />
        ))}
      </span>
      {legend.ticks.length > 1 && <span className="dc-bar-tick">{legend.ticks.at(-1)!.text}</span>}
      <span className="view-legend-note">{legend.text}</span>
      {legend.kept != null && (
        <span className="view-legend-note" data-picks-kept="">
          · {legend.kept}
        </span>
      )}
    </span>
  );
}

// Colors › Each electrode's legend: each electrode with a color of its own,
// named (the viewer's pick marked in the engine's words, its swatch a
// button that colors it), and the rest in the gray, counted (their names in
// the tooltip).
function EachLegendView({ legend, palette, scene }: { legend: EachLegend; palette: ViewPalette; scene: SceneData }) {
  const swatch = (c: string | null, dash: number[] | null) => <FillSample fill={c} edge={palette.axis === null ? null : { colors: [palette.axis], dash }} split={palette.split} />;
  const items = (list: EachItem[], rest: EachRest) => (
    <>
      {list.map((it) => {
        const c = pick(it.color, palette.mode);
        return (
          <span key={it.label} className="view-legend-item" data-own={it.own || undefined}>
            <PickableSample scene={scene} choice="each" entryKey={it.name} entry={it} baseSlot={it.color.slot} current={c}>
              {swatch(c, it.color.dash_px)}
            </PickableSample>
            {it.text ?? it.name}
          </span>
        );
      })}
      {rest !== null && (
        <span className="view-legend-item" title={rest.names.join(", ")}>
          {swatch(pick(rest.color, palette.mode), null)}
          {rest.text}
        </span>
      )}
    </>
  );
  // the whole assembly: each stage its own eight, under its label (R23
  // decided d)
  return (
    <span className="view-legend-group" data-colors="each">
      {legend.title}
      {legend.stages === undefined
        ? items(legend.items, legend.rest)
        : legend.stages.map((st) => (
            <span key={st.stage} className="view-legend-stage" data-stage={st.stage}>
              <span className="view-legend-stage-label">{st.label}</span>
              {items(st.items, st.rest)}
            </span>
          ))}
      <PickFoot scene={scene} choice="each" />
    </span>
  );
}

function Legend({ scene, palette, paths, ends, field, density }: { scene: SceneData; palette: ViewPalette; paths: PathsData | null; ends: boolean; field: FieldShown; density: DensityData | null }) {
  return (
    <span className="view-legend">
      <FieldLegend shown={field} mode={palette.mode} hatch={palette.staleHatch} />
      <DriveLegend scene={scene} palette={palette} />
      {density !== null && <DensityLegend density={density} />}
      {paths !== null && paths.arrays !== null && <PathsLegend paths={paths} palette={palette} ends={ends} />}
    </span>
  );
}

// The notes over the views: each informational note with its × (hides it
// for the session in this workspace until its text changes; board R23
// Q12-Q13); a refusal, an error and the meshes' "nothing is loaded" with
// none. The caller passes the notes still shown (shownBanners).
function BannerRow({ banners }: { banners: Banner[] }) {
  const hideNote = useApp((s) => s.hideNote);
  return (
    <>
      {banners.map((b) => (
        <div key={b.key} className="view-banner" data-tone={b.tone} data-banner={b.key} data-dismissible={b.dismissible || undefined} role="status">
          {b.dismissible ? (
            <>
              <span className="view-banner-text">{b.text}</span>
              <button type="button" className="view-banner-hide" aria-label={VIEW_NOTES.hide.label} title={`${VIEW_NOTES.hide.title}${b.key === "preview" ? ` ${VIEW_NOTES.preview_kept}` : ""}`} onClick={() => hideNote(b.key, b.text)}>
                ×
              </button>
            </>
          ) : (
            b.text
          )}
        </div>
      ))}
    </>
  );
}

// ---------------------------------------------------------------- the tab

export function Viewport() {
  const ensureView = useApp((s) => s.ensureView);
  const sceneKey = useApp((s) => sceneKeyOf(s.state));
  // the run whose paths are drawn: the active run, or under View › Show ›
  // Whole assembly the last assembly flight
  const run = useApp((s) => s.pathsRun());
  const showKey = useApp((s) => JSON.stringify(s.subjectArgs()));
  // I/O › Meshes holds staged meshes: the View draws their preview in
  // place of the loaded deck (board R15_STL_meshes, Q3)
  const previewKey = useApp((s) => JSON.stringify(s.meshPreviewArgs()));
  const previewing = previewKey !== "null";
  const deck = useApp((s) => (previewing ? MESH_PREVIEW_DECK : (s.state?.deck ?? null)));
  const job = useApp((s) => s.job);
  const sceneEntry = useApp((s) => s.viewScene);
  const pathsEntry = useApp((s) => s.viewPaths);
  const paletteId = useApp((s) => s.prefs.palette);
  const theme = useApp((s) => s.prefs.theme);
  const singleView = useApp((s) => s.prefs.singleView);
  const lastView = useApp((s) => s.prefs["lastView"]);
  const chosen = useApp((s) => s.activeView);
  const layout = useApp((s) => s.viewLayout());
  const selection = useApp((s) => s.selection);
  const fitViews = useApp((s) => s.fitViews);
  const maximizedId = useApp((s) => s.maximizedView());
  const setMaximized = useApp((s) => s.setMaximized);
  const setActiveView = useApp((s) => s.setActiveView);
  const layers = useApp((s) => s.viewLayers);
  const setViewField = useApp((s) => s.setViewField);
  const choices = useColorChoices();
  const mode = useEffectiveMode(theme);
  const fieldKey = sceneEntry?.status === "ok" ? (sceneEntry.scene?.field_key ?? null) : null;
  const fieldChosen = useApp((s) => s.viewField[s.workspace]);
  const cuts = useApp((s) => s.viewCuts[s.cutKey()]);
  const fieldEntry = useApp((s) => s.viewFieldEntry);
  const weights = useApp((s) => {
    const sig = (s.state?.["signatures"] as Record<string, unknown> | undefined)?.["weights"];
    return `${s.state?.pipeline["weights"]?.status ?? ""}|${typeof sig === "string" ? sig : ""}`;
  });
  // the meshes' preview has no field (nothing is loaded or solved)
  const menu = previewing ? null : (sceneEntry?.scene?.field_layer ?? null);
  const fieldSettings = useMemo(() => fieldSettingsOf(fieldChosen, menu ?? undefined), [fieldChosen, menu]);
  // What view.field is asked for: a change asks again; shading, opacity and
  // the theme are not in it, so they ask for nothing.
  const fieldAsk = JSON.stringify(fieldArgsOf(fieldSettings, cuts ?? {}));

  // The 3-D cut and an r-z opening (the Cut menu) are asked of view.scene,
  // and so is a cut moved (a stepper, the plane's handle, comma and period)
  // with the field layer off.
  const cut3Ask = useApp((s) => JSON.stringify([s.viewCut3d[s.cutKey()] ?? null, s.viewCuts[s.cutKey()] ?? null]));
  // The electrodes' neutral (Preferences) and picked colors (the legend)
  // change the engine's colors, so view.scene is asked again (board R22).
  const colorAsk = useApp((s) => JSON.stringify(s.electrodeColorArgs()));

  useEffect(() => {
    void ensureView();
  }, [ensureView, sceneKey, run, paletteId, fieldKey, fieldAsk, weights, cut3Ask, showKey, previewKey, colorAsk]);

  // In the preview, every tool of the loaded deck (its paths, picks,
  // capture) is off, for the engine's reason: nothing is loaded.
  const pendingWhy = previewing ? (sceneEntry?.scene?.pending?.banner ?? null) : null;
  const activeWhy = useApp((s) => s.state?.active_why ?? null);
  // the Draw in force: the views draw it, and the status line names it
  const draw = useDraw();
  const vs = viewStateOf(deck, sceneEntry, previewing ? null : pathsEntry, job, draw, pendingWhy ?? activeWhy);
  const scene = vs.scene;
  // View › Show › Whole assembly: its own cameras, and the engine's reason
  // for each tool it does not draw.
  const whole = scene?.assembly !== undefined;
  const wholeLabel = useApp((s) => s.state?.assembly?.show?.choices.find((c) => c.id === WHOLE_ASSEMBLY)?.label ?? WHOLE_ASSEMBLY);
  // the cuts and cameras of what Show draws (the whole assembly, a stage
  // not being edited, or the loaded deck): never another subject's
  const tileDeck = useApp((s) => s.cutKey());
  // Paths by mass take the path palette (Preferences): no request.
  const allPaths = useMemo(() => withPathPalette(vs.paths, choices), [vs.paths, choices]);
  // Show only this ion (the Selection card): the other paths hidden until
  // the pick is cleared; drawn by the client, no request.
  const viewPick = useApp((s) => s.viewPick);
  const onlyIon = viewPick?.kind === "path" && viewPick.only && viewPick.run === run ? viewPick.ion : null;
  const runPaths = useMemo(() => {
    if (allPaths === null || onlyIon === null) return allPaths;
    const p = pathOfIon(allPaths, onlyIon);
    return p === null ? allPaths : (onePath(allPaths, p) ?? allPaths);
  }, [allPaths, onlyIon]);
  // A click in a 2-D view pins the point; the engine says what lies there.
  const probe = useProbe();
  useProbeSelects(probe.env);
  const pinLines = probeLines(probe.env);
  const pinned = probe.view !== null && probe.at !== null && pinLines !== null ? { view: probe.view, h: probe.at[0], v: probe.at[1], lines: pinLines } : null;
  const field = useMemo(() => fieldShownOf(fieldSettings, menu, fieldEntry), [fieldSettings, menu, fieldEntry]);
  // The cuts as last stated, so a section's stepper stays while the next
  // node is read (an r-z end-on view's cut is the field layer's alone).
  const lastField = useRef<FieldData | null>(null);
  if (field.data !== null) lastField.current = field.data;
  const fieldOn = !fieldOff(field.settings);
  const cutOf = (v: ViewInfo): ViewCut | null => {
    // the preview's sections are cut where the engine chose (view.mesh_preview takes no cut)
    if (previewing) return null;
    const fromField = fieldOn ? (field.data ?? lastField.current)?.views[v.id]?.cut : undefined;
    return fromField ?? (v.cut?.node !== undefined ? v.cut : null);
  };
  // The Colors choice and the Fill (board R19) change only how the metal is
  // drawn: they are in the palette, not in what ensureView asks for; the
  // meshes' preview keeps its one color per mesh (the drive dimension).
  const metalLook = useMetalLook();
  const colorsChosen = previewing ? null : metalLook.colors;
  const filled = metalOpacityOf(metalLook) > 0;
  const palette = useMemo(() => (scene === null ? null : viewPalette(previewing ? { ...scene, electrode_colors: undefined } : scene, mode, colorsChosen, filled)), [scene, mode, colorsChosen, filled, previewing]);
  const views = useMemo(() => scene?.views ?? [], [scene]);
  const active = activeViewOf(views, chosen, singleView, lastView);
  const maxView = maximizable(views, maximizedId);
  const tiles = tilesOf(layout, views, active, maxView);
  // The same list while the same views are shown: a new one redraws every
  // view (a 2-D camera move re-renders this, and must draw only its view).
  const idsKey = JSON.stringify(tiles.map((t) => t.view.id));
  const ids = useMemo(() => JSON.parse(idsKey) as string[], [idsKey]);
  // The notes shown: those not hidden (board R23 Q12-Q13).
  const hiddenNotes = useApp((s) => s.viewNotesHidden[s.workspace]);
  const banners = useMemo(() => shownBanners(vs.banners, hiddenNotes), [vs.banners, hiddenNotes]);
  const selected = selection?.kind === "electrode" && scene !== null && !previewing ? (scene.electrodes.find((e) => e.name === selection.name)?.label ?? null) : null;
  const look = usePathLook();
  const pathsOpacity = look.opacity * (vs.pathsDimmed ? FLYING_DIM : 1);
  // A flight's live paths over the last run (dimmed or hidden), and the
  // run's density in place of its paths (boards R8_Live_paths, R8_Density).
  const liveEntry = useApp((s) => s.viewLive);
  const lastRunLabel = PATH_TOKENS.last_run.choices.find((c) => c.id === look.lastRun)?.label ?? look.lastRun;
  const live = useMemo(() => liveShownOf(previewing ? null : liveEntry, job, look.lastRun, lastRunLabel), [previewing, liveEntry, job, look.lastRun, lastRunLabel]);
  const densityEntry = useApp((s) => s.viewDensity);
  const density = densityEntry?.density?.drawable === true ? densityEntry.density : null;
  // the assembly flight (whole, or a stage's part) is drawn as paths
  const drawsFlight = useApp((s) => s.drawsAssemblyFlight());
  const densityOn = !whole && !drawsFlight && densityDrawn(look, run);
  const tilePaths = live.hideLast ? null : runPaths;
  // The status line: the flight's while one flies, else the density's or
  // the scene's and paths'; then the field layer's own (view.field's words)
  // when it answered.
  const baseStatus = live.status ?? (densityOn ? densityStatusOf(densityEntry) : vs.status);
  const withField = field.data !== null ? `${baseStatus} · ${field.data.status}` : baseStatus;
  // a zoom held at an end of its range says so first (board
  // R16_View_small_things, Q1), until a zoom that is not held or a fit
  const zoomHeld = useApp((s) => s.viewZoomHeld);
  const statusText = zoomHeld !== null ? `${zoomLimitText(zoomHeld)} · ${withField}` : withField;

  // M maximizes the view (or restores it); a view not drawn cannot be.
  const toggleMax = (v: ViewInfo) => {
    if (!v.enabled) return;
    if (maxView?.id === v.id) setMaximized(null);
    else {
      setActiveView(v.id);
      setMaximized(v.id);
    }
  };

  // The picking and cut keys (boards R8): Escape clears a selection first
  // (a second Escape restores a maximized view) and leaves Pick ion as it
  // is; [ and ] step through the ions while one is picked and Pick ion is
  // on; comma and period move the 3-D cut one node
  // (Shift: CUT_SHIFT_NODES).
  const store = useAppStore();
  const clearPick = useClearPick();
  // A pick belongs to the deck it was made on.
  useEffect(() => store.getState().setViewPick(null), [deck, store]);
  const pickKey = (e: React.KeyboardEvent): boolean => {
    if (e.ctrlKey || e.metaKey || e.altKey || isTextTarget(e.target)) return false;
    const s = store.getState();
    const cut3 = cut3dOf(scene, s.viewCut3d[s.cutKey()]);
    if (e.key === "Escape") {
      if (!clearPick()) return false;
    } else if ((e.key === "[" || e.key === "]") && s.viewPickMode && s.viewPick?.kind === "path" && s.viewPick.run === allPaths?.run) {
      const next = stepIon(allPaths, s.viewPick.ion, e.key === "[" ? -1 : 1);
      if (next === null) return false;
      s.setViewPick({ ...s.viewPick, ion: next });
    } else if ([",", ".", "<", ">"].includes(e.key) && cut3.axis !== null && scene?.cut3d?.axis === cut3.axis) {
      const c = axisCutOf(scene, cut3.axis, cutOf);
      if (c?.node === undefined || c.step_mm === undefined || c.first_mm === undefined) return false;
      const dir = e.key === "," || e.key === "<" ? -1 : 1;
      const node = snapCut(c, c.first_mm + (c.node + dir * (e.shiftKey ? CUT_SHIFT_NODES : 1)) * c.step_mm);
      if (node === null || node.node === c.node) return false;
      s.setViewCut(cut3.axis, node.at);
    } else return false;
    e.preventDefault();
    e.stopPropagation();
    return true;
  };

  // After V, the focus moves to the new view's plot once its tile is on
  // screen: in the Single layout and in a maximized view the tile is a new
  // one on each step, so the focused plot is gone and the next V would reach
  // no listener.
  const rootRef = useRef<HTMLDivElement>(null);
  const [focusAsk, setFocusAsk] = useState<string | null>(null);
  useEffect(() => {
    if (focusAsk === null) return;
    // The step and this ask render together, so the new tile is mounted
    // when this runs; the ask is spent either way, so a later change of the
    // tiles never takes the focus. A view whose tile shows no plot (the
    // views' message in place of the tiles) leaves the focus where it is.
    setFocusAsk(null);
    const tile = Array.from(rootRef.current?.querySelectorAll<HTMLElement>("figure.view-tile") ?? []).find((f) => f.dataset["view"] === focusAsk);
    tile?.querySelector<HTMLElement>(".view-plot")?.focus();
  }, [focusAsk]);

  // Keys outside a view's plot (the toolbar, a caption) and the ones a
  // view's plot leaves to it: F fits every view, M maximizes the active
  // view or restores, Escape restores, S and C switch Shading and Contours.
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (isTextTarget(e.target) || e.ctrlKey || e.metaKey || e.altKey || scene === null) return;
    if (pickKey(e)) return;
    if (fieldToggleKey(e.key, fieldSettings, setViewField)) e.preventDefault();
    else if (e.key === "v" || e.key === "V") {
      // V steps the active (or maximized) view to the next drawn one, Shift+V
      // to the previous, wrapping (board R19, the hotkey); the focus follows
      // to its plot, so the next V is heard
      const next = steppedView(views, (maxView ?? active)?.id, e.shiftKey ? -1 : 1);
      if (next === null) return;
      setActiveView(next.id);
      if (maxView !== null) setMaximized(next.id);
      setFocusAsk(next.id);
    } else if (e.key === "f" || e.key === "F") fitViews();
    else if ((e.key === "m" || e.key === "M") && (maxView ?? active) !== null) toggleMax((maxView ?? active)!);
    else if (e.key === "Escape" && maxView !== null) setMaximized(null);
    else return;
    e.preventDefault();
  };

  return (
    <div className="viewport" ref={rootRef} onKeyDown={onKeyDown} data-preview={previewing || undefined}>
      {!previewing && <ShowRow />}
      <Toolbar
        scene={scene}
        views={views}
        active={active}
        layout={layout}
        pathsWhy={vs.pathsWhy}
        pendingWhy={previewing ? (pendingWhy ?? vs.message?.text ?? "") : null}
        maxView={maxView}
        field={field}
        fieldHeldOff={
          scene?.assembly !== undefined
            ? { text: wholeLabel, help: scene.assembly.unavailable["field"] ?? "" }
            : densityOn
              ? { text: PATH_TOKENS.draw_as.field_off, help: PATH_TOKENS.draw_as.field_off_help }
              : null
        }
        onScreen={vs.message !== null || palette === null ? [] : ids}
      />
      <BannerRow banners={banners} />
      <FieldBanner shown={field} />
      {vs.message !== null || scene === null || palette === null ? (
        <div className="view-message" role="status" data-tone={vs.message?.tone}>
          <p>{vs.message?.text}</p>
        </div>
      ) : (
        <div className="view-row">
          <Stage ids={ids}>
            <div className={`view-tiles layout-${tiles.length === 1 ? "single" : layout}`}>
              {tiles.map((t) => (
                <TileOf
                  key={t.view.id}
                  tile={t}
                  scene={scene}
                  palette={palette}
                  selected={selected}
                  deck={tileDeck}
                  paths={tilePaths}
                  pathsOpacity={pathsOpacity}
                  maximized={maxView?.id === t.view.id}
                  toggleMax={() => toggleMax(t.view)}
                  field={field}
                  cutOf={cutOf}
                  live={live}
                  density={density}
                  pickKey={pickKey}
                  pinned={pinned}
                  draw={draw}
                />
              ))}
            </div>
          </Stage>
          {!previewing && <SelectionCard scene={scene} palette={palette} paths={allPaths} probe={probe.env} />}
        </div>
      )}
      <div className="view-legend-row">
        {scene !== null && palette !== null && <Legend scene={scene} palette={palette} paths={layers.paths ? (density?.ends ?? live.paths ?? runPaths) : null} ends={look.ends} field={field} density={density} />}
        <span className="spacer" />
        <span className="view-status" title={statusText}>
          {statusText}
        </span>
      </div>
      {scene?.pending?.note !== undefined && (
        <p className="view-pending-note muted small" data-pending-note>
          {scene.pending.note}
        </p>
      )}
    </div>
  );
}
