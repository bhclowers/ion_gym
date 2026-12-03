// View motion quality (PI ruling): while a view moves, only it is drawn, at
// 1x, its paths as plain lines with no casing; the frame after it rests,
// every view at full quality. Three parts: the motion state (fake clock),
// the renderer on a stand-in for three's WebGLRenderer (jsdom has no WebGL;
// the scenes, objects and materials are three's own), and the view stage on
// a recording renderer (which views a frame asks for, and how).

import { act, screen, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Layers } from "../viewport/build";
import { BLIT_SCENE, ORDER_2D, ViewRenderer, type CameraPhase, type DrawOptions, type GlCore, type GlFrame } from "../viewport/gl";
import { MOTION_SETTLE_MS, SLOW_FRAME_MS, SLOW_NOTE_EVERY_MS, ViewMotion, slowFrameNote, type MotionClock } from "../viewport/motion";
import { setup } from "./helpers";

// ------------------------------------------------------------ slow frames

describe("a slow view frame", () => {
  const rest = { drawn: ["zr", "3d"], moving: [], all: true, calls: 12, lines: 900000, triangles: 4000, points: 0, ms: 3.2 };
  it("is noted when it holds the page SLOW_FRAME_MS or more, with what was drawn, and not again within SLOW_NOTE_EVERY_MS", () => {
    expect(slowFrameNote(SLOW_FRAME_MS - 1, rest, 2, 10000, -Infinity)).toBeNull();
    expect(slowFrameNote(1400, rest, 2, 10000, -Infinity)).toBe(
      "views: a frame held the page 1400 ms (every view at full quality, 2 drawn; 3.2 ms to submit; 12 draw calls, 900000 line segments, 4000 triangles, 0 points; pixel ratio 2)",
    );
    expect(slowFrameNote(1400, rest, 2, 10000 + SLOW_NOTE_EVERY_MS - 1, 10000)).toBeNull();
    expect(slowFrameNote(1400, { ...rest, all: false, moving: ["zr"], drawn: ["zr"] }, 1, 10000 + SLOW_NOTE_EVERY_MS, 10000)).toContain("the moving view at motion quality, 1 drawn");
  });
});

// ------------------------------------------------------------ the state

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
    // runs the frames due now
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

function machine() {
  const c = fakeClock();
  const rested: string[] = [];
  const m = new ViewMotion(c.clock, (id) => rested.push(id));
  return { c, m, rested };
}

describe("which views are moving", () => {
  it("a drag (orbit or pan) holds the view moving however long the pointer pauses, and it rests the frame after release", () => {
    for (const input of ["orbit", "pan"] as const) {
      const { c, m, rested } = machine();
      m.grab("a");
      expect(m.moving().size).toBe(0);
      expect(m.moved("a", input)).toBe(true);
      expect([...m.moving()]).toEqual(["a"]);
      c.frame();
      c.advance(10 * MOTION_SETTLE_MS);
      expect([...m.moving()]).toEqual(["a"]);
      m.release("a");
      expect([...m.moving()]).toEqual(["a"]);
      c.frame();
      expect([...m.moving()]).toEqual([]);
      expect(rested).toEqual(["a"]);
    }
  });

  it("a wheel notch or a key step moves the view, which rests the settle time after the last one", () => {
    for (const input of ["wheel", "key"] as const) {
      const { c, m, rested } = machine();
      expect(m.moved("a", input)).toBe(true);
      c.frame();
      c.advance(MOTION_SETTLE_MS - 20);
      expect(m.moved("a", input)).toBe(true);
      c.advance(MOTION_SETTLE_MS - 20);
      c.frame();
      expect([...m.moving()]).toEqual(["a"]);
      c.advance(20);
      expect([...m.moving()]).toEqual([]);
      expect(rested).toEqual(["a"]);
    }
  });

  it("a camera change with no drag held and no step is not motion (a preset, Fit); a click (press, release, no change) never moves", () => {
    const { c, m, rested } = machine();
    expect(m.moved("a", "orbit")).toBe(false);
    expect(m.moved("a", "pan")).toBe(false);
    m.grab("a");
    m.release("a");
    c.frame();
    c.advance(MOTION_SETTLE_MS);
    expect(m.moving().size).toBe(0);
    expect(rested).toEqual([]);
  });

  it("the orbit controls' wheel notch (start, change, end) and the wheel event, in either order, settle after the wheel's time, not the next frame", () => {
    const notch = (m: ViewMotion) => {
      m.grab("a");
      m.moved("a", "orbit");
      m.release("a");
    };
    for (const wheelFirst of [false, true]) {
      const { c, m, rested } = machine();
      if (wheelFirst) m.moved("a", "wheel");
      notch(m);
      if (!wheelFirst) m.moved("a", "wheel");
      c.frame();
      c.advance(MOTION_SETTLE_MS - 1);
      expect([...m.moving()]).toEqual(["a"]);
      c.advance(1);
      expect(rested).toEqual(["a"]);
    }
  });

  it("stop puts a moving view at rest at once, with no rest call of its own; each view moves on its own", () => {
    const { c, m, rested } = machine();
    m.moved("a", "wheel");
    m.moved("b", "key");
    m.stop("a");
    expect([...m.moving()]).toEqual(["b"]);
    c.advance(MOTION_SETTLE_MS);
    expect(rested).toEqual(["b"]);
  });
});

// ------------------------------------------------------------ the renderer

interface Drawn {
  scene: string;
  // drawn into the 1x target (else onto the canvas)
  target: { w: number; h: number } | null;
  // the visible objects: kind and layer order
  objects: { kind: "wide" | "thin" | "points" | "other"; order: number }[];
  pointSizes: number[];
}

function stubCore() {
  const drawn: Drawn[] = [];
  const ops: string[] = [];
  let ratio = 1;
  const size = new THREE.Vector2();
  let target: THREE.WebGLRenderTarget | null = null;
  let scissor = false;
  const core = {
    outputColorSpace: THREE.SRGBColorSpace,
    autoClear: true,
    info: { autoReset: true, reset: () => undefined, render: { calls: 0, lines: 0, triangles: 0, points: 0, frame: 0 } },
    setPixelRatio: (r: number) => void (ratio = r),
    getPixelRatio: () => ratio,
    setSize: (w: number, h: number) => void size.set(w, h),
    getSize: (v: THREE.Vector2) => v.copy(size),
    setScissorTest: (b: boolean) => void (scissor = b),
    clear: () => void ops.push(target !== null ? "clear target" : scissor ? "clear place" : "clear canvas"),
    setViewport: () => undefined,
    setScissor: () => undefined,
    setRenderTarget: (t: THREE.WebGLRenderTarget | null) => void (target = t),
    setClearColor: () => undefined,
    dispose: () => undefined,
    render: (scene: THREE.Object3D) => {
      const objects: Drawn["objects"] = [];
      const pointSizes: number[] = [];
      scene.traverseVisible((o) => {
        if (o instanceof LineSegments2) objects.push({ kind: "wide", order: o.renderOrder });
        else if (o instanceof THREE.LineSegments) objects.push({ kind: "thin", order: o.renderOrder });
        else if (o instanceof THREE.Points) {
          objects.push({ kind: "points", order: o.renderOrder });
          pointSizes.push((o.material as THREE.PointsMaterial).size);
        } else if (o instanceof THREE.Mesh) objects.push({ kind: "other", order: o.renderOrder });
      });
      drawn.push({ scene: scene.name, target: target === null ? null : { w: target.width, h: target.height }, objects, pointSizes });
      ops.push(`render ${scene.name}`);
    },
  };
  return { core: core as unknown as GlCore, drawn, ops };
}

function placedAt(left: number, top: number, w: number, h: number): HTMLElement {
  const el = document.createElement("div");
  el.getBoundingClientRect = () => ({ x: left, y: top, left, top, right: left + w, bottom: top + h, width: w, height: h, toJSON: () => ({}) }) as DOMRect;
  return el;
}

const seg = (n: number) => new Float32Array(n * 6).map((_, i) => i % 7);
function layersOf(): Layers {
  const positions = new Float32Array([0, 0, 0, 1, 1, 0, 2, 0, 0]);
  return {
    outline: { type: "lines", positions: seg(2), colors: seg(2), width: 1.5, dash: null },
    casing: { type: "lines", positions: seg(2), colors: seg(2), width: 3, dash: null, opacity: 0.6 },
    paths: { type: "paths", positions, index: new Uint32Array([0, 1, 1, 2]), colors: new Float32Array(9).fill(0.5), opacity: 0.7, width: 1.5 },
    ends: { type: "points", positions, colors: new Float32Array(9), shape: "dot", opacity: 1 },
    pick: { type: "paths", positions, index: new Uint32Array([0, 1]), colors: new Float32Array(9), opacity: 1, width: 3 },
  };
}

const ord = (name: string) => ORDER_2D.indexOf(name);

function twoViews(dpr: number) {
  vi.stubGlobal("devicePixelRatio", dpr);
  const canvas = document.createElement("canvas");
  canvas.getBoundingClientRect = placedAt(0, 0, 800, 400).getBoundingClientRect;
  const { core, drawn, ops } = stubCore();
  const r = new ViewRenderer(canvas, () => undefined, () => core);
  const range = { h0: 0, h1: 10, v0: 0, v1: 5 };
  const a = placedAt(0, 0, 300, 200);
  const b = placedAt(400, 0, 300, 200);
  const frames: GlFrame[] = [
    { id: "a", el: a, kind: "2d", range },
    { id: "b", el: b, kind: "2d", range },
  ];
  r.setLayers("a", "2d", layersOf());
  r.setLayers("b", "2d", layersOf());
  const draw = (opts?: DrawOptions) => {
    drawn.length = 0;
    ops.length = 0;
    r.render(frames, opts);
    return { drawn: [...drawn], ops: [...ops] };
  };
  return { r, canvas, draw, b };
}

// What a view draws for its paths: the kinds at the paths' order, whether
// the casing is drawn, and the picked path's kind.
function pathsLook(d: Drawn) {
  const at = (o: number) => d.objects.filter((x) => x.order === o).map((x) => x.kind);
  return { paths: at(ord("paths")), casing: at(ord("casing")), pick: at(ord("pick")), outline: at(ord("outline")) };
}

const REST = { paths: ["wide"], casing: ["wide"], pick: ["wide"], outline: ["wide"] };
const MOVING = { paths: ["thin"], casing: [], pick: ["wide"], outline: ["wide"] };

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the renderer while a view moves", () => {
  it("at rest every view is drawn on the canvas, paths wide and cased; moving, only the moving view, at 1x in a target its CSS size scaled into place, paths plain with no casing; the frame after, every view as at first", () => {
    const { draw, canvas } = twoViews(2);
    const rest = draw();
    expect(rest.ops[0]).toBe("clear canvas");
    expect(rest.drawn.map((d) => d.scene)).toEqual(["a", "b"]);
    for (const d of rest.drawn) {
      expect(d.target).toBeNull();
      expect(pathsLook(d)).toEqual(REST);
      expect(d.pointSizes).toEqual([7]);
    }
    const moving = draw({ moving: new Set(["a"]), only: new Set(["a"]) });
    // the canvas is not cleared: b keeps its image; a's place is
    expect(moving.ops).toEqual(["clear target", "render a", "clear place", `render ${BLIT_SCENE}`]);
    const a = moving.drawn[0]!;
    expect(a.target).toEqual({ w: 300, h: 200 });
    expect(pathsLook(a)).toEqual(MOVING);
    // the end marks keep their CSS size: 7 px at 1x
    expect(a.pointSizes).toEqual([3.5]);
    expect(moving.drawn[1]).toMatchObject({ scene: BLIT_SCENE, target: null });
    expect(canvas.dataset["frame"]).toMatch(/^moving view only: 1 of 2 drawn, 1 moving;/);
    const again = draw();
    expect(again.drawn.map((d) => d.scene)).toEqual(["a", "b"]);
    for (const d of again.drawn) {
      expect(d.target).toBeNull();
      expect(pathsLook(d)).toEqual(REST);
      expect(d.pointSizes).toEqual([7]);
    }
    expect(canvas.dataset["frame"]).toMatch(/^all views: 2 of 2 drawn, 0 moving;/);
  });

  it("a frame for every view while one moves (a layer changed) draws them all, the moving one as moving; a moving-only frame after a view's place or the canvas changed draws every view", () => {
    const { draw, b, canvas } = twoViews(2);
    draw();
    const all = draw({ moving: new Set(["a"]) });
    expect(all.ops[0]).toBe("clear canvas");
    expect(all.drawn.filter((d) => d.scene !== BLIT_SCENE).map((d) => [d.scene, pathsLook(d)])).toEqual([
      ["a", MOVING],
      ["b", REST],
    ]);
    b.getBoundingClientRect = placedAt(410, 0, 300, 200).getBoundingClientRect;
    const moved = draw({ moving: new Set(["a"]), only: new Set(["a"]) });
    expect(moved.ops[0]).toBe("clear canvas");
    expect(moved.drawn.filter((d) => d.target === null && d.scene !== BLIT_SCENE).map((d) => d.scene)).toEqual(["b"]);
    expect(draw({ moving: new Set(["a"]), only: new Set(["a"]) }).ops[0]).toBe("clear target");
    canvas.getBoundingClientRect = placedAt(0, 0, 900, 400).getBoundingClientRect;
    expect(draw({ moving: new Set(["a"]), only: new Set(["a"]) }).ops[0]).toBe("clear canvas");
  });

  it("on a 1x screen the moving view is drawn straight onto the canvas, still plain and uncased", () => {
    const { draw } = twoViews(1);
    draw();
    const moving = draw({ moving: new Set(["a"]), only: new Set(["a"]) });
    expect(moving.ops).toEqual(["clear place", "render a"]);
    expect(moving.drawn[0]!.target).toBeNull();
    expect(pathsLook(moving.drawn[0]!)).toEqual(MOVING);
    expect(moving.drawn[0]!.pointSizes).toEqual([7]);
  });

  it("the plain lines are built once with the layer, over its own arrays, and a motion switches between the two with no new object; a replaced layer drops both", () => {
    const { r, draw } = twoViews(2);
    const scene = () => {
      let s: THREE.Scene | null = null;
      (r as unknown as { tiles: Map<string, { scene: THREE.Scene }> }).tiles.forEach((t, id) => {
        if (id === "a") s = t.scene;
      });
      return s! as THREE.Scene;
    };
    const children = [...scene().children];
    const thin = children.find((o) => o instanceof THREE.LineSegments && !(o instanceof LineSegments2)) as THREE.LineSegments;
    const layer = layersOf();
    expect(thin.geometry.getAttribute("position").array.length).toBe(9);
    draw({ moving: new Set(["a"]), only: new Set(["a"]) });
    draw();
    expect(scene().children).toEqual(children);
    // the thin twin reads the layer's arrays as they are, no copy
    const paths = layer["paths"]!;
    r.setLayers("a", "2d", { ...layer });
    const twin = scene().children.find((o) => o instanceof THREE.LineSegments && !(o instanceof LineSegments2)) as THREE.LineSegments;
    expect(twin.geometry.getAttribute("position").array).toBe((paths as { positions: Float32Array }).positions);
    expect(scene().children).not.toContain(thin);
    r.setLayers("a", "2d", { ...layer, paths: null });
    expect(scene().children.some((o) => o instanceof THREE.LineSegments && !(o instanceof LineSegments2) && o.renderOrder === ord("paths"))).toBe(false);
  });
});

// ------------------------------------------------------------ the stage

type Recorder = Record<string, ReturnType<typeof vi.fn>>;
const made: { calls: Recorder; onCamera: (id: string, phase: CameraPhase) => void }[] = [];

vi.mock("../viewport/gl", async (importOriginal) => {
  const real = await importOriginal<typeof import("../viewport/gl")>();
  return {
    ...real,
    createRenderer: (_canvas: HTMLCanvasElement, onCamera: (id: string, phase: CameraPhase) => void) => {
      const calls: Recorder = {};
      made.push({ calls, onCamera });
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
function plotsOf400() {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const w = this.classList.contains("view-plot") ? 400 : 0;
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
  });
}

async function stage() {
  vi.stubGlobal("WebGL2RenderingContext", class {});
  plotsOf400();
  const ctx = await setup();
  await waitFor(() => expect(made.length).toBe(1));
  const gl = made[0]!;
  const plot3d = await screen.findByRole("group", { name: /^3-D view\./ });
  const plot2d = screen.getAllByRole("group", { name: /view\. Arrows pan,/ })[0]!;
  const id2d = plot2d.closest("figure")!.getAttribute("data-view")!;
  // the frames asked for since `from`: what each frame draws
  const frames = (from = 0) =>
    (gl.calls["render"]?.mock.calls ?? []).slice(from).map((c) => {
      const o = (c[1] ?? {}) as DrawOptions;
      return { moving: [...(o.moving ?? [])], only: o.only == null ? null : [...o.only] };
    });
  const count = () => gl.calls["render"]?.mock.calls.length ?? 0;
  // settled: the views drawn, nothing moving
  await waitFor(() => expect(count()).toBeGreaterThan(0));
  await new Promise((r) => setTimeout(r, MOTION_SETTLE_MS + 40));
  return { ...ctx, gl, plot2d, plot3d, id2d, frames, count };
}

const AT_REST = { moving: [], only: null };
const settle = () => new Promise((r) => setTimeout(r, MOTION_SETTLE_MS + 60));

describe("the view stage while a view moves", () => {
  it("a 2-D wheel notch draws only that view as moving; the settle time after the last notch, every view at rest", async () => {
    const s = await stage();
    const from = s.count();
    act(() => {
      s.plot2d.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, clientX: 200, clientY: 200, bubbles: true, cancelable: true }));
    });
    await waitFor(() => expect(s.frames(from)).toContainEqual({ moving: [s.id2d], only: [s.id2d] }));
    await settle();
    expect(s.frames(from).at(-1)).toEqual(AT_REST);
  });

  it("a 2-D pan drag is moving from the first move until the frame after release; a box zoom (Shift-drag) and Fit are drawn at rest at once", async () => {
    const s = await stage();
    const from = s.count();
    const ev = (type: string, x: number, shift = false) =>
      act(() => {
        s.plot2d.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: x, button: 0, buttons: type === "pointerup" ? 0 : 1, shiftKey: shift, bubbles: true }));
      });
    ev("pointerdown", 200);
    ev("pointermove", 220);
    await waitFor(() => expect(s.frames(from)).toContainEqual({ moving: [s.id2d], only: [s.id2d] }));
    // held: a pause longer than the settle time stays moving
    await settle();
    expect(s.frames(from).at(-1)).toEqual({ moving: [s.id2d], only: [s.id2d] });
    ev("pointermove", 240);
    ev("pointerup", 240);
    await waitFor(() => expect(s.frames(from).at(-1)).toEqual(AT_REST));
    const box = s.count();
    ev("pointerdown", 100, true);
    ev("pointermove", 300, true);
    ev("pointerup", 300, true);
    await waitFor(() => expect(s.count()).toBeGreaterThan(box));
    expect(s.frames(box)).toEqual([AT_REST]);
    const fit = s.count();
    s.plot2d.focus();
    act(() => void s.plot2d.dispatchEvent(new KeyboardEvent("keydown", { key: "f", bubbles: true })));
    await waitFor(() => expect(s.count()).toBeGreaterThan(fit));
    expect(s.frames(fit)).toEqual([AT_REST]);
  });

  it("2-D and 3-D key steps draw only that view as moving, then every view at rest", async () => {
    const s = await stage();
    for (const [plot, key] of [
      [s.plot2d, "ArrowLeft"],
      [s.plot3d, "ArrowLeft"],
      [s.plot3d, "+"],
    ] as const) {
      const id = plot.closest("figure")!.getAttribute("data-view")!;
      const from = s.count();
      plot.focus();
      act(() => void plot.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));
      await waitFor(() => expect(s.frames(from)).toContainEqual({ moving: [id], only: [id] }));
      await settle();
      expect(s.frames(from).at(-1)).toEqual(AT_REST);
    }
  });

  it("3-D: the orbit controls' drag is moving from start to the frame after end; a change outside a drag (a preset) is drawn at rest at once; a wheel notch settles after the wheel's time", async () => {
    const s = await stage();
    const id = s.plot3d.closest("figure")!.getAttribute("data-view")!;
    const from = s.count();
    act(() => {
      s.gl.onCamera(id, "start");
      s.gl.onCamera(id, "change");
    });
    await waitFor(() => expect(s.frames(from)).toEqual([{ moving: [id], only: [id] }]));
    await settle();
    act(() => s.gl.onCamera(id, "change"));
    await waitFor(() => expect(s.frames(from).length).toBe(2));
    act(() => s.gl.onCamera(id, "end"));
    await waitFor(() => expect(s.frames(from).at(-1)).toEqual(AT_REST));
    expect(s.frames(from).length).toBe(3);
    const preset = s.count();
    act(() => s.gl.onCamera(id, "change"));
    await waitFor(() => expect(s.count()).toBeGreaterThan(preset));
    expect(s.frames(preset)).toEqual([AT_REST]);
    const wheel = s.count();
    act(() => {
      s.gl.onCamera(id, "start");
      s.gl.onCamera(id, "change");
      s.gl.onCamera(id, "end");
      s.plot3d.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, bubbles: true }));
    });
    await waitFor(() => expect(s.frames(wheel)).toEqual([{ moving: [id], only: [id] }]));
    // two frames later still moving: the wheel's settle time, not a frame
    await new Promise((r) => setTimeout(r, 40));
    expect(s.frames(wheel)).toEqual([{ moving: [id], only: [id] }]);
    await settle();
    expect(s.frames(wheel).at(-1)).toEqual(AT_REST);
  });
});
