// View modes (PI rulings): every view draws its paths as plain one-pixel
// lines, at rest too, unless the viewer asks for the Paths width when the
// view is still (Preferences › General, off by default), and even then not
// above a number of points (100,000 by default, set in the same place; the
// view's header says so); ion picking as an opt-in mode (Pick ion in the
// view toolbar, off by default). The rule on plain layers; the renderer on a
// stand-in for three's WebGLRenderer (jsdom has no WebGL); the 3-D orbit
// controls' wheel (three's own, on a stand-in core) with the motion state;
// the View tab on a recording renderer with the recorded toy-deck fixtures.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import * as THREE from "three";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mergeLive } from "../state/livePaths";
import { PREFS_KEY, WIDE_PATHS_LIMIT, defaultPrefs, pathRuleOf, validatePrefs } from "../state/prefs";
import { WIDE_PATHS_POINTS, pathsAsDrawn, type Layer, type Layers, type PathRule } from "../viewport/build";
import { fit2d, toPx } from "../viewport/camera2d";
import { presetPose, type Frame3d } from "../viewport/camera3d";
import { ORDER_2D, ViewRenderer, type CameraPhase, type DrawOptions, type GlCore, type GlFrame } from "../viewport/gl";
import { MOTION_SETTLE_MS, ViewMotion, type MotionClock } from "../viewport/motion";
import { LINE } from "../viewport/palette";
import { onePath, recordCoords } from "../viewport/pick";
import type { PathsData, SceneData } from "../viewport/sceneTypes";
import appCss from "../styles/app.css?raw";
import type { AppStore } from "../state/store";
import { chooseAppMenu, lastSave, notSaves, setup, type Mock } from "./helpers";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ------------------------------------------------------------ the rule

// One path of `n` points (n - 1 steps), drawn at a width.
function wide(n = 3): Layer {
  const index = new Uint32Array(2 * (n - 1));
  for (let i = 0; i < n - 1; i++) index.set([i, i + 1], 2 * i);
  return { type: "paths", positions: new Float32Array(3 * n), index, colors: new Float32Array(3 * n).fill(0.5), opacity: 0.7, width: 1.5, count: 1 };
}
const THIN: PathRule = { wide: false, limit: WIDE_PATHS_POINTS };
const WIDE = (limit: number): PathRule => ({ wide: true, limit });

describe("how a view draws its paths at rest", () => {
  it("by default every path is plain over the same arrays, however few, with no note, and may be cased up to the limit; asked wide, up to the limit in points they are as built, above it both plain with the note; a flight's live points count with the run's", () => {
    expect(WIDE_PATHS_POINTS).toBe(100_000);
    const one = wide();
    const d = pathsAsDrawn(one, null, THIN);
    expect(d).toMatchObject({ count: 1, points: 3, plain: true, over: false, cased: true });
    expect(pathsAsDrawn(one, null, { wide: false, limit: 2 })).toMatchObject({ points: 3, plain: true, over: false, cased: false });
    expect(d.run).not.toHaveProperty("width");
    expect((d.run as { positions: Float32Array }).positions).toBe((one as { positions: Float32Array }).positions);
    const at = pathsAsDrawn(one, null, WIDE(3));
    expect(at).toMatchObject({ points: 3, plain: false, over: false });
    expect(at.run).toBe(one);
    expect(pathsAsDrawn(one, null, WIDE(2))).toMatchObject({ points: 3, plain: true, over: true });
    const run = wide();
    const live = wide();
    const both = pathsAsDrawn(run, live, WIDE(5));
    expect(both).toMatchObject({ count: 2, points: 6, plain: true, over: true });
    expect(both.run).not.toHaveProperty("width");
    expect(both.live).not.toHaveProperty("width");
    const fit = pathsAsDrawn(run, live, WIDE(6));
    expect(fit).toMatchObject({ points: 6, plain: false, over: false });
    expect(fit.live).toBe(live);
    expect(pathsAsDrawn(null, null, WIDE(0))).toEqual({ run: null, live: null, count: 0, points: 0, plain: false, over: false, cased: true });
  });

  it("the limit counts points, not ions: one ion of 1,000 points is over a limit of 999, a hundred ions of 3 points are not over 300", () => {
    expect(pathsAsDrawn(wide(1000), null, WIDE(999))).toMatchObject({ count: 1, points: 1000, plain: true, over: true });
    const many: Layer = { ...(wide() as Extract<Layer, { type: "paths" }>), count: 100, index: new Uint32Array(400) };
    expect(pathsAsDrawn(many, null, WIDE(300))).toMatchObject({ count: 100, points: 300, plain: false, over: false });
  });
});

// ------------------------------------------------------------ the renderer

interface Drawn {
  target: { w: number; h: number } | null;
  objects: { kind: "wide" | "thin" | "other"; order: number }[];
}

function stubCore() {
  const drawn: Drawn[] = [];
  let ratio = 1;
  const size = new THREE.Vector2();
  let target: THREE.WebGLRenderTarget | null = null;
  const core = {
    outputColorSpace: THREE.SRGBColorSpace,
    autoClear: true,
    info: { autoReset: true, reset: () => undefined, render: { calls: 0, lines: 0, triangles: 0, points: 0, frame: 0 } },
    setPixelRatio: (r: number) => void (ratio = r),
    getPixelRatio: () => ratio,
    setSize: (w: number, h: number) => void size.set(w, h),
    getSize: (v: THREE.Vector2) => v.copy(size),
    setScissorTest: () => undefined,
    clear: () => undefined,
    setViewport: () => undefined,
    setScissor: () => undefined,
    setRenderTarget: (t: THREE.WebGLRenderTarget | null) => void (target = t),
    setClearColor: () => undefined,
    dispose: () => undefined,
    render: (scene: THREE.Object3D) => {
      if (scene.name === "motion-blit") return;
      const objects: Drawn["objects"] = [];
      scene.traverseVisible((o) => {
        if (o instanceof LineSegments2) objects.push({ kind: "wide", order: o.renderOrder });
        else if (o instanceof THREE.LineSegments) objects.push({ kind: "thin", order: o.renderOrder });
        else if (o instanceof THREE.Mesh || o instanceof THREE.Points) objects.push({ kind: "other", order: o.renderOrder });
      });
      drawn.push({ target: target === null ? null : { w: target.width, h: target.height }, objects });
    },
  };
  return { core: core as unknown as GlCore, drawn, ratio: () => ratio };
}

function placedAt(left: number, top: number, w: number, h: number): HTMLElement {
  const el = document.createElement("div");
  el.getBoundingClientRect = () => ({ x: left, y: top, left, top, right: left + w, bottom: top + h, width: w, height: h, toJSON: () => ({}) }) as DOMRect;
  return el;
}

const FRAME: Frame3d = { right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], center: [0, 0, 0], radius: 10 };

function view3d(dpr: number, onCamera: (id: string, phase: CameraPhase) => void = () => undefined) {
  vi.stubGlobal("devicePixelRatio", dpr);
  const canvas = document.createElement("canvas");
  canvas.getBoundingClientRect = placedAt(0, 0, 800, 400).getBoundingClientRect;
  const stub = stubCore();
  const r = new ViewRenderer(canvas, onCamera, () => stub.core);
  const el = placedAt(0, 0, 300, 200);
  r.attach3d("c", el, FRAME, presetPose(FRAME, "iso"));
  const frames: GlFrame[] = [{ id: "c", el, kind: "3d" }];
  const draw = (opts?: DrawOptions) => {
    stub.drawn.length = 0;
    r.render(frames, opts);
    return stub.drawn.at(0)!;
  };
  return { r, el, draw, ratio: stub.ratio };
}

const order = (name: string) => ORDER_2D.indexOf(name);
const kindsAt = (d: Drawn, name: string) => d.objects.filter((o) => o.order === order(name)).map((o) => o.kind);

describe("the renderer's 3-D view", () => {
  it("plain paths (the default, or over the limit) are one-pixel lines at rest, on the canvas at the full device pixel ratio, and while moving, at 1x; the picked path stays wide", () => {
    const { r, draw, ratio } = view3d(2);
    const plain = pathsAsDrawn(wide(), null, THIN).run;
    r.setLayers("c", "3d", { paths: plain, pick: wide() } satisfies Layers);
    const rest = draw();
    expect(ratio()).toBe(2);
    expect(rest.target).toBeNull();
    expect(kindsAt(rest, "paths")).toEqual(["thin"]);
    expect(kindsAt(rest, "pick")).toEqual(["wide"]);
    const moving = draw({ moving: new Set(["c"]), only: new Set(["c"]) });
    expect(moving.target).toEqual({ w: 300, h: 200 });
    expect(kindsAt(moving, "paths")).toEqual(["thin"]);
    expect(kindsAt(moving, "pick")).toEqual(["wide"]);
  });

  it("asked wide and within the limit, the paths are wide at rest and plain only while moving", () => {
    const { r, draw } = view3d(2);
    r.setLayers("c", "3d", { paths: pathsAsDrawn(wide(), null, WIDE(WIDE_PATHS_POINTS)).run });
    const rest = draw();
    expect(rest.target).toBeNull();
    expect(kindsAt(rest, "paths")).toEqual(["wide"]);
    const moving = draw({ moving: new Set(["c"]), only: new Set(["c"]) });
    expect(moving.target).toEqual({ w: 300, h: 200 });
    expect(kindsAt(moving, "paths")).toEqual(["thin"]);
  });
});

// ------------------------------------------------------------ the 3-D turn

// A volume deck's frame (axial z, "up" the deck's x) and an r-z deck's
// (axial x, "up" y), as frame3d makes them from the engine's views; the
// same center and size, so only "up" tells the two decks apart.
const VOLUME: Frame3d = { right: [0, 0, 1], up: [1, 0, 0], toward: [0, 1, 0], center: [0, 0, 0], radius: 10 };
const RZ: Frame3d = { right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], center: [0, 0, 0], radius: 10 };

const KEY_STEP = Math.PI / 12;

// Where a deck axis points on screen ([right, up]).
function onScreen(r: ViewRenderer, axis: number): [number, number] {
  const b = r.basis3d("c");
  if (b === null) throw new Error("the 3-D tile has no camera");
  return b[axis]!;
}

describe("the 3-D view turns about the screen's axes", () => {
  it("on a volume deck (up x) and an r-z deck loaded after it on the same camera: from Top six steps up come down to the side view upright, six more carry on under it (no pole); six steps left from Top turn the axial axis into the line of sight", () => {
    vi.stubGlobal("devicePixelRatio", 1);
    const r = new ViewRenderer(document.createElement("canvas"), () => undefined, () => stubCore().core);
    const el = placedAt(0, 0, 300, 200);
    const decks = [
      [VOLUME, 2, 0],
      [RZ, 0, 1],
    ] as const;
    for (const [frame, axial, upAxis] of decks) {
      r.attach3d("c", el, frame, presetPose(frame, "iso"));
      r.pose3d("c", presetPose(frame, "top"), true);
      // Top: the axial axis runs left to right, "up" points at the viewer
      expect(onScreen(r, axial)[0]).toBeCloseTo(1, 6);
      expect(Math.hypot(...onScreen(r, upAxis))).toBeLessThan(1e-3);
      for (let i = 0; i < 6; i++) r.turn3d("c", 0, -KEY_STEP);
      expect(onScreen(r, axial)[0]).toBeCloseTo(1, 6);
      expect(onScreen(r, upAxis)[0]).toBeCloseTo(0, 6);
      expect(onScreen(r, upAxis)[1]).toBeCloseTo(1, 6);
      // on past the side: from below, "up" points away from the viewer
      for (let i = 0; i < 6; i++) r.turn3d("c", 0, -KEY_STEP);
      expect(onScreen(r, axial)[0]).toBeCloseTo(1, 6);
      expect(Math.hypot(...onScreen(r, upAxis))).toBeLessThan(1e-3);
      // about the screen's vertical, not the deck's up: from Top a quarter
      // turn left takes the axial axis out of the screen's plane
      r.pose3d("c", presetPose(frame, "top"), true);
      for (let i = 0; i < 6; i++) r.turn3d("c", -KEY_STEP, 0);
      expect(Math.hypot(...onScreen(r, axial))).toBeLessThan(1e-3);
      expect(Math.abs(onScreen(r, upAxis)[0])).toBeCloseTo(1, 6);
    }
    r.dispose();
  });
});

// ------------------------------------------------------------ the 3-D wheel

function fakeClock() {
  let next = 1;
  let now = 0;
  const frames = new Map<number, () => void>();
  const timers = new Map<number, { at: number; cb: () => void }>();
  const clock: MotionClock = {
    frame: (cb) => (frames.set(next, cb), next++),
    cancelFrame: (id) => void frames.delete(id),
    after: (ms, cb) => (timers.set(next, { at: now + ms, cb }), next++),
    cancelAfter: (id) => void timers.delete(id),
  };
  return {
    clock,
    frame() {
      const due = [...frames.values()];
      frames.clear();
      for (const cb of due) cb();
    },
    advance(ms: number) {
      now += ms;
      for (const [id, t] of [...timers]) {
        if (t.at <= now) {
          timers.delete(id);
          t.cb();
        }
      }
    },
  };
}

describe("a 3-D wheel zoom", () => {
  it("three's orbit controls report a notch as start, change, end at once; with the view's own wheel listener (before or after the controls') the view stays moving between notches and rests the settle time after the last", () => {
    for (const listenerFirst of [false, true]) {
      const c = fakeClock();
      const rested: string[] = [];
      const motion = new ViewMotion(c.clock, (id) => rested.push(id));
      const phases: CameraPhase[] = [];
      // as the view stage wires the controls
      const onCamera = (id: string, phase: CameraPhase) => {
        phases.push(phase);
        if (phase === "start") motion.grab(id);
        else if (phase === "end") motion.release(id);
        else motion.moved(id, "orbit");
      };
      vi.stubGlobal("devicePixelRatio", 1);
      const canvas = document.createElement("canvas");
      const r = new ViewRenderer(canvas, onCamera, () => stubCore().core);
      const el = placedAt(0, 0, 300, 200);
      const tileWheel = () => void motion.moved("c", "wheel");
      if (listenerFirst) el.addEventListener("wheel", tileWheel, { passive: true });
      r.attach3d("c", el, FRAME, presetPose(FRAME, "iso"));
      if (!listenerFirst) el.addEventListener("wheel", tileWheel, { passive: true });
      phases.length = 0;
      const notch = () => el.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, cancelable: true }));
      for (let i = 0; i < 3; i++) {
        notch();
        c.frame();
        c.advance(MOTION_SETTLE_MS - 20);
        expect([...motion.moving()]).toEqual(["c"]);
      }
      expect(phases).toEqual(["start", "change", "end", "start", "change", "end", "start", "change", "end"]);
      expect(rested).toEqual([]);
      c.advance(20);
      expect(rested).toEqual(["c"]);
      expect(motion.moving().size).toBe(0);
      r.dispose();
    }
  });
});

// ------------------------------------------------------------ the View tab

type Recorder = Record<string, ReturnType<typeof vi.fn>>;
const made: { calls: Recorder }[] = [];

vi.mock("../viewport/gl", async (importOriginal) => {
  const real = await importOriginal<typeof import("../viewport/gl")>();
  return {
    ...real,
    createRenderer: () => {
      const calls: Recorder = {};
      made.push({ calls });
      // stats as the real renderer holds it before a frame: null (every
      // other property a recorded method), so a slow jsdom frame is no note
      return new Proxy(calls, { get: (t, k: string) => (k === "stats" ? null : (t[k] ??= vi.fn(() => null))) });
    },
  };
});

afterEach(() => {
  made.length = 0;
});

// Each view's plot is 400 by 400 CSS pixels (jsdom lays nothing out).
const SIZE = { w: 400, h: 400 };
function plotsOf400() {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const w = this.classList.contains("view-plot") ? SIZE.w : 0;
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
  });
}

async function viewTab() {
  vi.stubGlobal("WebGL2RenderingContext", class {});
  plotsOf400();
  const ctx = await setup();
  await waitFor(() => expect(made.length).toBe(1));
  const gl = made[0]!;
  await waitFor(() => expect(ctx.store.getState().viewPaths?.status).toBe("ok"));
  const plot3d = await screen.findByRole("group", { name: /^3-D view\./ });
  const fig3d = plot3d.closest("figure")!;
  const id3d = fig3d.getAttribute("data-view")!;
  const paths = ctx.store.getState().viewPaths!.paths as PathsData;
  const scene = ctx.store.getState().viewScene!.scene as SceneData;
  // the layers a view was last handed
  const layersOf = (id: string) => (gl.calls["setLayers"]?.mock.calls ?? []).filter((c) => c[0] === id).at(-1)?.[2] as Layers | undefined;
  return { ...ctx, gl, plot3d, fig3d, id3d, paths, scene, layersOf };
}

// The toy run's first path, n times over (one run).
function copies(paths: PathsData, n: number, run = paths.run): PathsData {
  const one = { ...onePath(paths, 0)!, run };
  let all = one;
  for (let i = 1; i < n; i++) all = mergeLive(all, one);
  return all;
}

const noteOf = (fig: Element) => fig.querySelector("[data-draw-note]");

// The points a paths layer draws (each lined path's steps and its first).
function pointsOf(layer: Layer | null | undefined): number {
  if (layer?.type !== "paths") throw new Error("not a paths layer");
  return layer.index.length / 2 + (layer.count ?? 0);
}

const en = (n: number) => n.toLocaleString("en-US");

describe("the View tab: paths thin unless asked wide, and then up to a number of points", () => {
  it("by default every view draws the toy run's paths plain, with no halo (Paths › Halo off to start), no glow and no note; with Halo on, haloed over the filled metal (board R20 Q3); asked wide, every view draws them at the Paths width at once, still with no note", async () => {
    const s = await viewTab();
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toMatchObject({ type: "paths" }));
    expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width");
    expect(s.layersOf(s.id3d)?.["casing"] ?? null).toBeNull();
    expect(noteOf(s.fig3d)).toBeNull();
    const drawn2d = s.scene.views.filter((x) => x.enabled && x.kind !== "3d" && s.layersOf(x.id) !== undefined);
    expect(drawn2d.length).toBeGreaterThan(0);
    const fig2d = (id: string) => document.querySelector(`figure[data-view="${id}"]`)!;
    for (const v of drawn2d) {
      expect(s.layersOf(v.id)?.["paths"]).not.toHaveProperty("width");
      expect(s.layersOf(v.id)?.["casing"] ?? null).toBeNull();
      expect(s.layersOf(v.id)?.["glow"] ?? null).toBeNull();
      expect(noteOf(fig2d(v.id))).toBeNull();
    }
    act(() => s.store.getState().setPathLook({ halo: true }));
    const cased = { type: "lines", width: LINE.path_casing_width, opacity: LINE.path_casing_alpha };
    await waitFor(() => expect(s.layersOf(s.id3d)?.["casing"]).toMatchObject(cased));
    for (const v of drawn2d) await waitFor(() => expect(s.layersOf(v.id)?.["casing"]).toMatchObject(cased));
    expect(noteOf(s.fig3d)).toBeNull();
    act(() => s.store.getState().setPrefs({ widePaths: true }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toHaveProperty("width"));
    expect(noteOf(s.fig3d)).toBeNull();
    for (const v of drawn2d) {
      await waitFor(() => expect(s.layersOf(v.id)?.["paths"]).toHaveProperty("width"));
      expect(noteOf(fig2d(v.id))).toBeNull();
    }
  });

  it("asked wide, a view drawing more points than the limit draws them plain and says why, with the counts; the 2-D views drop the casing; a flight's live points count with the run's", async () => {
    const s = await viewTab();
    const entry = s.store.getState().viewPaths!;
    act(() => s.store.setState({ viewPaths: { ...entry, paths: copies(s.paths, 2) } }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toMatchObject({ count: 2 }));
    const two = pointsOf(s.layersOf(s.id3d)?.["paths"]);
    act(() => s.store.getState().setPrefs({ widePaths: true, widePathsPoints: two }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toHaveProperty("width"));
    expect(noteOf(s.fig3d)).toBeNull();
    act(() => s.store.getState().setPrefs({ widePathsPoints: two - 1 }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width"));
    const text = `thin paths: more than ${en(two - 1)} points`;
    const note = await waitFor(() => {
      const n = noteOf(s.fig3d);
      expect(n).not.toBeNull();
      return n!;
    });
    expect(note.textContent).toBe(text);
    expect(note.getAttribute("title")).toBe(
      `This view draws ${en(two)} points in 2 ion paths. Above ${en(two - 1)} points, every view draws each path as a 1-pixel line with no halo, at rest as well as while it moves, so it redraws fast. A picked ion keeps the Paths width. Click to change ${en(two - 1)} in Preferences › General.`,
    );
    expect(within(s.fig3d).getByText(text).closest("figcaption")).not.toBeNull();
    const drawn2d = s.scene.views.filter((x) => x.enabled && x.kind !== "3d" && s.layersOf(x.id) !== undefined);
    for (const v of drawn2d) {
      await waitFor(() => expect(s.layersOf(v.id)?.["paths"]).toMatchObject({ count: 2 }));
      expect(s.layersOf(v.id)?.["paths"]).not.toHaveProperty("width");
      expect(s.layersOf(v.id)?.["casing"] ?? null).toBeNull();
      expect(s.layersOf(v.id)?.["glow"] ?? null).toBeNull();
      expect(noteOf(document.querySelector(`figure[data-view="${v.id}"]`)!)?.textContent).toBe(text);
    }
    // one run path and one live path: the same points, over the same limit
    act(() => s.store.setState({ viewPaths: { ...entry, paths: copies(s.paths, 1) } }));
    const live = { run: "toy live", key: "", held: 1, status: "ok" as const, paths: copies(s.paths, 1, "toy live"), problem: null, refused: false, askedAt: 0 };
    act(() => s.store.setState({ viewLive: live }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths:live"]).toMatchObject({ count: 1 }));
    expect(s.layersOf(s.id3d)?.["paths:live"]).not.toHaveProperty("width");
    expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width");
    await waitFor(() => expect(noteOf(s.fig3d)?.getAttribute("title")).toMatch(new RegExp(`^This view draws ${en(two)} points in 2 ion paths\\.`)));
    act(() => s.store.getState().setPrefs({ widePathsPoints: two }));
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths:live"]).toHaveProperty("width"));
    expect(s.layersOf(s.id3d)?.["paths"]).toHaveProperty("width");
    expect(noteOf(s.fig3d)).toBeNull();
  });
});

describe("the View tab: Pick ion", () => {
  const button = () => screen.getByRole("button", { name: "Pick ion" });

  // A click (press and release in place) at a plot's pixel.
  const click = (plot: Element, [x, y]: [number, number]) =>
    act(() => {
      for (const type of ["pointerdown", "pointerup"]) plot.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y, button: 0, buttons: type === "pointerup" ? 0 : 1, bubbles: true }));
    });

  async function pathAt2d() {
    const s = await viewTab();
    const fig = document.querySelector('figure[data-view="zr"]')!;
    const plot = fig.querySelector(".view-plot")!;
    const view = s.scene.views.find((v) => v.id === "zr")!;
    const cam = fit2d(view.extent_mm ?? [], SIZE, false)!;
    const coords = recordCoords(s.paths, "zr", 2)!;
    const i = 7;
    const at = toPx(cam, SIZE, coords[2 * i]!, coords[2 * i + 1]!);
    const ion = s.paths.arrays!.ion!.data[0]!;
    return { ...s, plot, at, ion };
  }

  it("sits next to Capture, off by default, with a tooltip; a click on a path with it off acts as a click on empty space (the point is pinned), never an ion", async () => {
    const s = await pathAt2d();
    const b = button();
    expect(b.getAttribute("aria-pressed")).toBe("false");
    expect(b.previousElementSibling?.getAttribute("aria-label")).toBe("Capture");
    expect(b.getAttribute("title")).toMatch(/^On: a click on a path picks that ion/);
    expect(s.store.getState().viewPickMode).toBe(false);
    click(s.plot, s.at);
    expect(s.store.getState().viewPick).toMatchObject({ kind: "point", view: "zr" });
  });

  it("on, a click on a path picks that ion; Escape clears the pick and leaves the mode on; turning it off clears the pick", async () => {
    const s = await pathAt2d();
    await act(async () => fireEvent.click(button()));
    expect(button().getAttribute("aria-pressed")).toBe("true");
    click(s.plot, s.at);
    expect(s.store.getState().viewPick).toMatchObject({ kind: "path", ion: s.ion });
    act(() => void fireEvent.keyDown(document.querySelector(".viewport")!, { key: "Escape" }));
    expect(s.store.getState().viewPick).toBeNull();
    expect(s.store.getState().viewPickMode).toBe(true);
    click(s.plot, s.at);
    expect(s.store.getState().viewPick).toMatchObject({ kind: "path" });
    await act(async () => fireEvent.click(button()));
    expect(s.store.getState().viewPickMode).toBe(false);
    expect(s.store.getState().viewPick).toBeNull();
    // a pinned point is not an ion pick: turning the mode off keeps it
    click(s.plot, s.at);
    await act(async () => fireEvent.click(button()));
    await act(async () => fireEvent.click(button()));
    expect(s.store.getState().viewPick).toMatchObject({ kind: "point" });
  });

  it("[ and ] step the picked ion only while the mode is on", async () => {
    const s = await viewTab();
    const run = s.store.getState().state!.active!;
    const ions = Array.from(s.paths.arrays!.ion!.data);
    const viewport = document.querySelector(".viewport")!;
    act(() => s.store.getState().setViewPick({ kind: "path", run, ion: ions[0]!, only: false }));
    act(() => void fireEvent.keyDown(viewport, { key: "]" }));
    expect(s.store.getState().viewPick).toMatchObject({ ion: ions[0] });
    act(() => s.store.setState({ viewPickMode: true }));
    act(() => void fireEvent.keyDown(viewport, { key: "]" }));
    expect(s.store.getState().viewPick).toMatchObject({ ion: ions[1] });
  });

  it("3-D: a click on a path picks nothing with the mode off and that ion with it on", async () => {
    const s = await viewTab();
    const coords = recordCoords(s.paths, s.id3d, 3)!;
    const span = Math.max(...Array.from(coords, Math.abs));
    const k = 0.9 / span;
    // an orthographic projection that scales the deck into the plot
    s.gl.calls["projection3d"] = vi.fn(() => ({ m: [k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0, 0, 0, 0, 1], w: SIZE.w, h: SIZE.h }));
    const i = 7;
    const at: [number, number] = [((k * coords[3 * i]! + 1) / 2) * SIZE.w, ((1 - k * coords[3 * i + 1]!) / 2) * SIZE.h];
    click(s.plot3d, at);
    expect(s.store.getState().viewPick).toBeNull();
    act(() => s.store.getState().setViewPickMode(true));
    click(s.plot3d, at);
    expect(s.store.getState().viewPick).toMatchObject({ kind: "path" });
  });
});

describe("Preferences › General: paths at the Paths width when the view is still, up to a number of points", () => {
  // what the client last saved to the engine's active profile
  const stored = async (s: { store: AppStore; mock: Mock }) => (await lastSave(s.store, s.mock)).prefs;
  const BOX = "Draw paths at the Paths width when the view is still";
  const FIELD = "Most points drawn wide or haloed";

  async function openGeneral(user: Awaited<ReturnType<typeof setup>>["user"]) {
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    await user.click(within(dialog).getByRole("button", { name: "General" }));
    return {
      dialog,
      box: within(dialog).getByRole("checkbox", { name: BOX }) as HTMLInputElement,
      field: within(dialog).getByRole("textbox", { name: FIELD }) as HTMLInputElement,
    };
  }
  // what the engine was asked since (the profile's save left out)
  const commandsSince = (s: { mock: { requests: { path: string; body?: unknown }[] } }, n: number) =>
    notSaves(s.mock.requests.slice(n)).filter((r) => r.path === "/api/command" || r.path === "/api/job");
  const tipOf = (group: HTMLElement, name: string) => document.getElementById(within(group).getByRole("button", { name: `Help: ${name}` }).getAttribute("aria-describedby")!)!.textContent;

  it("General is the fourth and last section; its Drawing group holds the box, off by default, and the limit, 100,000 points a view, editable with the box off too (it bounds the casing as well); each with a help tip", async () => {
    const { user } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const nav = within(dialog).getByRole("navigation", { name: "Preference sections" });
    // the sections; About ion_gym sits apart at the nav's foot (board R25)
    expect(Array.from(nav.querySelectorAll(".section-item")).map((b) => b.textContent)).toEqual(["Appearance", "Views", "Numbers", "General"]);
    await user.click(within(nav).getByRole("button", { name: "General" }));
    expect(within(nav).getByRole("button", { name: "General" }).getAttribute("aria-current")).toBe("page");
    const group = within(dialog).getByRole("group", { name: "Drawing" });
    const box = within(group).getByRole("checkbox", { name: BOX }) as HTMLInputElement;
    expect(box.checked).toBe(false);
    const field = within(group).getByRole("textbox", { name: FIELD }) as HTMLInputElement;
    expect(field.value).toBe("100000");
    expect(field.disabled).toBe(false);
    expect(field.getAttribute("aria-invalid")).toBe("false");
    expect(field.closest("label")?.textContent?.startsWith("Up to ")).toBe(true);
    expect(field.nextElementSibling?.className).toBe("unit");
    expect(field.nextElementSibling?.textContent).toBe("points a view");
    expect(tipOf(group, BOX)).toBe(
      "Off (the default), every view draws each ion path as a 1-pixel line, at rest as well as while it moves, so it redraws fast. On, a still view draws the paths at the Paths width unless it draws more points than the number below: then they stay at 1 pixel and the view's header says so. Either way, with Paths › Halo on, a still view draws a halo under the paths while the metal is filled (or, in the 2-D views, the field is shaded) behind them, up to the same number of points. A picked ion keeps the Paths width either way. Kept in the active profile, like the other preferences.",
    );
    expect(tipOf(group, FIELD)).toBe(
      "The most points (the run's and a running flight's paths together) a still view draws at the Paths width, or with the halo (Paths › Halo) that keeps the paths apart from filled metal. A still frame of wide or haloed paths costs about the same for each point drawn, however many ions they belong to, so the limit counts points. 0 keeps every run at 1 pixel with no halo. Kept in the active profile, like the other preferences.",
    );
    expect(WIDE_PATHS_LIMIT).toEqual({ min: 0, max: 10_000_000, base: WIDE_PATHS_POINTS });
    await user.click(box);
    expect(field.disabled).toBe(false);
  });

  it("the limit's field is as wide as its largest allowed value, in its own figure widths (so at every Text size)", async () => {
    const { user } = await setup();
    const { field } = await openGeneral(user);
    // the digits of 10,000,000, the field's maximum, set on the field
    expect(field.style.getPropertyValue("--digits")).toBe(String(String(WIDE_PATHS_LIMIT.max).length));
    expect(field.classList.contains("fit-digits")).toBe(true);
    // the rule sizes it in ch from those digits, never below a short field
    const rule = /input\.fit-digits \{([^}]*)\}/.exec(appCss)?.[1] ?? "";
    expect(rule).toMatch(/width: max\(calc\(var\(--sc-control-lg\) \* 2\), calc\(\(var\(--digits\) \+ 1\) \* 1ch/);
  });

  it("the box draws every view's paths wide at once, with no request, and is stored; a limit under the run's points draws them thin with the note, stored too; 0 keeps any run thin", async () => {
    const s = await viewTab();
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toMatchObject({ type: "paths" }));
    expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width");
    const points = pointsOf(s.layersOf(s.id3d)?.["paths"]);
    const { box, field } = await openGeneral(s.user);
    const before = s.mock.requests.length;
    await s.user.click(box);
    expect((await stored(s))["widePaths"]).toBe(true);
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toHaveProperty("width"));
    const drawn2d = s.scene.views.filter((x) => x.enabled && x.kind !== "3d" && s.layersOf(x.id) !== undefined);
    expect(drawn2d.length).toBeGreaterThan(0);
    for (const v of drawn2d) await waitFor(() => expect(s.layersOf(v.id)?.["paths"]).toHaveProperty("width"));
    fireEvent.change(field, { target: { value: String(points - 1) } });
    expect((await stored(s))["widePathsPoints"]).toBe(points - 1);
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width"));
    expect(noteOf(s.fig3d)?.textContent).toBe(`thin paths: more than ${en(points - 1)} points`);
    for (const v of drawn2d) await waitFor(() => expect(s.layersOf(v.id)?.["paths"]).not.toHaveProperty("width"));
    fireEvent.change(field, { target: { value: String(points) } });
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toHaveProperty("width"));
    expect(noteOf(s.fig3d)).toBeNull();
    fireEvent.change(field, { target: { value: "0" } });
    expect(field.getAttribute("aria-invalid")).toBe("false");
    await waitFor(() => expect(noteOf(s.fig3d)?.textContent).toBe("thin paths: more than 0 points"));
    fireEvent.change(field, { target: { value: "1" } });
    await waitFor(() => expect(noteOf(s.fig3d)?.textContent).toBe("thin paths: more than 1 point"));
    expect(commandsSince(s, before)).toEqual([]);
    // off again: thin, and with Halo off (the default) no halo and no
    // note; with Halo on, over the limit (1 point) the halo over the
    // filled metal is left out and the note says so; at the run's points
    // it is drawn and no note shows (thin is how paths are drawn)
    await s.user.click(box);
    expect((await stored(s))["widePaths"]).toBe(false);
    await waitFor(() => expect(noteOf(s.fig3d)).toBeNull());
    expect(s.layersOf(s.id3d)?.["casing"] ?? null).toBeNull();
    act(() => s.store.getState().setPathLook({ halo: true }));
    await waitFor(() => expect(noteOf(s.fig3d)?.textContent).toBe("no halo: more than 1 point"));
    expect(s.layersOf(s.id3d)?.["casing"] ?? null).toBeNull();
    expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width");
    fireEvent.change(field, { target: { value: String(points) } });
    await waitFor(() => expect(noteOf(s.fig3d)).toBeNull());
    expect(s.layersOf(s.id3d)?.["casing"]).toMatchObject({ type: "lines" });
  });

  it("text that is not a whole number from 0 to 10,000,000 is marked and named as Significant digits' is, and the setting keeps its value", async () => {
    const s = await setup();
    const { user, store } = s;
    const { dialog, box, field } = await openGeneral(user);
    await user.click(box);
    fireEvent.change(field, { target: { value: "120" } });
    expect(pathRuleOf(store.getState().prefs)).toEqual({ wide: true, limit: 120 });
    // "1e3" and "0x10" are numbers to Number(), not typed whole numbers
    for (const bad of ["", "-1", "2.5", "abc", "10000001", "1e3", "0x10"]) {
      fireEvent.change(field, { target: { value: bad } });
      expect(field.value).toBe(bad);
      expect(field.getAttribute("aria-invalid")).toBe("true");
      expect(within(dialog).getByRole("alert").textContent).toBe(" a whole number from 0 to 10,000,000");
      expect(pathRuleOf(store.getState().prefs).limit).toBe(120);
      expect((await stored(s))["widePathsPoints"]).toBe(120);
    }
    fireEvent.change(field, { target: { value: "10000000" } });
    expect(field.getAttribute("aria-invalid")).toBe("false");
    expect(within(dialog).queryByRole("alert")).toBeNull();
    expect((await stored(s))["widePathsPoints"]).toBe(10_000_000);
  });

  it("a version-3 record holding Thin paths above (an ion count, valid or not) loads as version 4 without it, every other value kept, the paths thin; the new values are checked like any other", async () => {
    const v3 = { ...defaultPrefs(), version: 3, theme: "light", precision: 6, thinPathsAbove: 5000 };
    localStorage.setItem(PREFS_KEY, JSON.stringify(v3));
    const s = await viewTab();
    const prefs = s.store.getState().prefs;
    expect(prefs).toMatchObject({ version: 4, theme: "light", precision: 6 });
    expect(prefs).not.toHaveProperty("thinPathsAbove");
    expect(pathRuleOf(prefs)).toEqual({ wide: false, limit: WIDE_PATHS_POINTS });
    await waitFor(() => expect(s.layersOf(s.id3d)?.["paths"]).toMatchObject({ type: "paths" }));
    expect(s.layersOf(s.id3d)?.["paths"]).not.toHaveProperty("width");
    for (const old of [0, 50, 100_000, -1, "50", null]) {
      const read = validatePrefs({ ...defaultPrefs(), version: 3, thinPathsAbove: old });
      expect(read).toEqual({ ok: true, value: { migratedFrom: 3, value: defaultPrefs() } });
    }
    for (const good of [0, 100_000, 10_000_000]) expect(validatePrefs({ ...defaultPrefs(), widePaths: true, widePathsPoints: good })).toMatchObject({ ok: true });
    for (const bad of [-1, 2.5, "50", 10_000_001, null]) {
      expect(validatePrefs({ ...defaultPrefs(), widePathsPoints: bad })).toEqual({ ok: false, problem: `most points drawn wide ${JSON.stringify(bad)} is not a valid value` });
    }
    expect(validatePrefs({ ...defaultPrefs(), widePaths: "yes" })).toEqual({ ok: false, problem: 'wide paths "yes" is not a valid value' });
  });

  it("a click on a view's thin-paths note opens Preferences at General with the limit focused", async () => {
    const s = await viewTab();
    act(() => s.store.getState().setPrefs({ widePaths: true, widePathsPoints: 1 }));
    const badge = await waitFor(() => within(s.fig3d).getByRole("button", { name: "thin paths: more than 1 point" }));
    await s.user.click(badge);
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    expect(within(dialog).getByRole("button", { name: "General" }).getAttribute("aria-current")).toBe("page");
    await waitFor(() => expect(document.activeElement).toBe(within(dialog).getByRole("textbox", { name: FIELD })));
    expect(s.store.getState().prefsFocus).toBeNull();
  });
});
