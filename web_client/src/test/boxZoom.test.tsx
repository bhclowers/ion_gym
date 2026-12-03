// The zoom box (PI: a zoom on each view while Z is held; a double-click
// un-zooms): while Z is held a drag on a view draws a box, and on release
// the view zooms so the box fills it; a double-click fits the view again.
// Each view zooms on its own. jsdom has no WebGL, so the views draw on a
// stand-in renderer that records what it is asked; the 3-D step itself is
// checked on three's own camera and orbit controls through the renderer.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fit2d, fromPx, rangeOf, type Cam2 } from "../viewport/camera2d";
import { boxStep3d, presetPose, type Frame3d } from "../viewport/camera3d";
import { ViewRenderer, type GlCore } from "../viewport/gl";
import { openShow, setup } from "./helpers";

type Recorder = Record<string, ReturnType<typeof vi.fn>>;
const made: Recorder[] = [];

vi.mock("../viewport/gl", async (importOriginal) => {
  const real = await importOriginal<typeof import("../viewport/gl")>();
  return {
    ...real,
    createRenderer: () => {
      const calls: Recorder = {};
      made.push(calls);
      // stats as the real renderer holds it before a frame: null (every
      // other property a recorded method), so a slow jsdom frame is no note
      return new Proxy(calls, { get: (t, k: string) => (k === "stats" ? null : (t[k] ??= vi.fn(() => null))) });
    },
  };
});

afterEach(() => {
  made.length = 0;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const SIZE = { w: 400, h: 400 };

// Each view's plot is 400 by 400 CSS pixels (jsdom lays nothing out).
async function views() {
  vi.stubGlobal("WebGL2RenderingContext", class {});
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const w = this.classList.contains("view-plot") ? SIZE.w : 0;
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
  });
  const ctx = await setup();
  await waitFor(() => expect(made.length).toBe(1));
  const gl = made[0]!;
  const plot3d = await screen.findByRole("group", { name: /^3-D view\./ });
  const plots2d = screen.getAllByRole("group", { name: /view\. Arrows pan,/ });
  const plot2d = plots2d[0]!;
  const id = (p: HTMLElement) => p.closest("figure")!.getAttribute("data-view")!;
  const st = () => ctx.store.getState();
  const camOf = (p: HTMLElement): Cam2 | undefined => st().viewCams[`${st().state?.deck ?? ""}|${id(p)}`];
  const view = st().viewScene?.scene?.views.find((v) => v.id === id(plot2d));
  const fitted = fit2d(view?.extent_mm ?? [], SIZE, false)!;
  const ptr = (p: HTMLElement, type: string, x: number, y: number) =>
    act(() => {
      p.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y, button: 0, buttons: type === "pointerdown" || type === "pointermove" ? 1 : 0, bubbles: true }));
    });
  const drag = (p: HTMLElement, a: [number, number], b: [number, number]) => {
    ptr(p, "pointerdown", ...a);
    ptr(p, "pointermove", ...b);
    ptr(p, "pointerup", ...b);
  };
  const key = (type: "keyDown" | "keyUp", k: string, target: Element = document.body, mods: { ctrlKey?: boolean; metaKey?: boolean } = {}) => act(() => void fireEvent[type](target, { key: k, ...mods }));
  return { ...ctx, gl, plot2d, plots2d, plot3d, camOf, fitted, ptr, drag, key };
}

const band = (p: HTMLElement) => p.closest("figure")!.querySelector("[data-box]");
const armed = () => document.querySelector(".view-stage")?.hasAttribute("data-zoom-box") === true;

describe("the zoom box in a 2-D view", () => {
  it("Z held and a drag zoom the view so the box fills it, kept at true scale (the box fitted, not stretched); the band shows while dragging; the other views keep their cameras; a double-click fits the view again", async () => {
    const s = await views();
    expect(s.camOf(s.plot2d)).toBeUndefined();
    s.key("keyDown", "z");
    expect(armed()).toBe(true);
    s.ptr(s.plot2d, "pointerdown", 100, 120);
    s.ptr(s.plot2d, "pointermove", 260, 180);
    expect(band(s.plot2d)?.getAttribute("width")).toBe("160");
    s.ptr(s.plot2d, "pointerup", 260, 180);
    expect(band(s.plot2d)).toBeNull();
    const cam = s.camOf(s.plot2d)!;
    expect(cam).toBeDefined();
    expect(cam.sx).toBe(cam.sy);
    // the box in mm, at the camera it was drawn on (the fit)
    const [h0, v1] = fromPx(s.fitted, SIZE, 100, 120);
    const [h1, v0] = fromPx(s.fitted, SIZE, 260, 180);
    const r = rangeOf(cam, SIZE);
    const eps = 1e-9 * Math.max(1, Math.abs(h1 - h0));
    expect(r.h0).toBeLessThanOrEqual(h0 + eps);
    expect(r.h1).toBeGreaterThanOrEqual(h1 - eps);
    expect(r.v0).toBeLessThanOrEqual(v0 + eps);
    expect(r.v1).toBeGreaterThanOrEqual(v1 - eps);
    // fitted: the box's wider side (160 px of 400) fills the view
    expect(r.h1 - r.h0).toBeCloseTo(h1 - h0, 9);
    expect(cam.sx / s.fitted.sx).toBeCloseTo(400 / 160, 9);
    for (const other of s.plots2d.slice(1)) expect(s.camOf(other)).toBeUndefined();
    // a double-click, Z held or not, fits the view again
    act(() => void fireEvent.doubleClick(s.plot2d));
    expect(s.camOf(s.plot2d)).toBeUndefined();
    s.key("keyUp", "z");
    expect(armed()).toBe(false);
    // the window losing focus (Z let go elsewhere) disarms it too
    s.key("keyDown", "Z");
    expect(armed()).toBe(true);
    act(() => void window.dispatchEvent(new Event("blur")));
    expect(armed()).toBe(false);
  });

  it("a drag under a few pixels zooms nothing and pins nothing; Escape or Z released mid-drag cancels the box; a released Z drag pans again", async () => {
    const s = await views();
    s.key("keyDown", "z");
    // within a click's reach (a click would pin the point) and a thin one
    s.drag(s.plot2d, [100, 100], [102, 102]);
    s.drag(s.plot2d, [100, 100], [103, 140]);
    expect(s.camOf(s.plot2d)).toBeUndefined();
    expect(s.store.getState().viewPick).toBeNull();
    // Escape cancels, and is not also the view's Escape (which would
    // restore the maximized view)
    s.key("keyDown", "m", s.plot2d);
    expect(s.store.getState().maximizedView()).not.toBeNull();
    s.ptr(s.plot2d, "pointerdown", 100, 100);
    s.ptr(s.plot2d, "pointermove", 250, 250);
    expect(band(s.plot2d)).not.toBeNull();
    s.key("keyDown", "Escape", s.plot2d);
    expect(band(s.plot2d)).toBeNull();
    expect(s.store.getState().maximizedView()).not.toBeNull();
    s.ptr(s.plot2d, "pointerup", 250, 250);
    expect(s.camOf(s.plot2d)).toBeUndefined();
    // Z released mid-drag cancels
    s.ptr(s.plot2d, "pointerdown", 100, 100);
    s.ptr(s.plot2d, "pointermove", 250, 250);
    s.key("keyUp", "z");
    expect(band(s.plot2d)).toBeNull();
    s.ptr(s.plot2d, "pointerup", 250, 250);
    expect(s.camOf(s.plot2d)).toBeUndefined();
    // Z up: a drag pans (same scale, moved center)
    s.drag(s.plot2d, [100, 100], [150, 100]);
    const pan = s.camOf(s.plot2d)!;
    expect(pan.sx).toBe(s.fitted.sx);
    expect(pan.cx).toBeCloseTo(s.fitted.cx - 50 / s.fitted.sx, 9);
  });

  it("Z typed in a text field, or with Ctrl or Cmd (undo), arms nothing: a drag pans", async () => {
    const s = await views();
    const input = within(await openShow(s.user)).getByRole("textbox", { name: "Fixed grid spacing in mm" });
    s.key("keyDown", "z", input);
    s.key("keyDown", "z", document.body, { ctrlKey: true });
    s.key("keyDown", "z", document.body, { metaKey: true });
    expect(armed()).toBe(false);
    s.drag(s.plot2d, [100, 100], [200, 200]);
    expect(band(s.plot2d)).toBeNull();
    expect(s.camOf(s.plot2d)?.sx).toBe(s.fitted.sx);
  });

  it("the keys help names the zoom box and the double-click, in the same words in the view's label and the 3-D note", async () => {
    const s = await views();
    for (const p of [s.plot2d, s.plot3d]) expect(p.getAttribute("aria-label")).toContain("hold Z and drag to zoom to a box, double-click or F fits");
    const note = s.plot3d.closest("figure")?.querySelector(".view-grid-note")?.textContent ?? "";
    expect(note).toContain("keys: arrows rotate 15° a step about the screen's axes, Shift and arrows pan, plus and minus zoom, hold Z and drag to zoom to a box, double-click or F fits");
  });
});

describe("the zoom box in the 3-D view", () => {
  it("Z held turns the orbit drag off; a drag pans the box's center to the view's center and zooms by the box's tighter side; a double-click fits (the preset's pose, zoom 1)", async () => {
    const s = await views();
    s.key("keyDown", "z");
    expect(s.gl["boxKey3d"]?.mock.calls.at(-1)).toEqual([true]);
    s.ptr(s.plot3d, "pointerdown", 100, 100);
    s.ptr(s.plot3d, "pointermove", 200, 150);
    expect(band(s.plot3d)?.getAttribute("height")).toBe("50");
    s.ptr(s.plot3d, "pointerup", 200, 150);
    expect(band(s.plot3d)).toBeNull();
    // center (150, 125) to (200, 200); 100 by 50 px of 400: the width decides
    expect(s.gl["pan3d"]?.mock.calls).toEqual([["3d", 50, 75]]);
    expect(s.gl["zoom3d"]?.mock.calls).toEqual([["3d", 4]]);
    // a slip zooms nothing
    s.drag(s.plot3d, [100, 100], [102, 160]);
    expect(s.gl["zoom3d"]?.mock.calls.length).toBe(1);
    s.key("keyUp", "z");
    expect(s.gl["boxKey3d"]?.mock.calls.at(-1)).toEqual([false]);
    const posed = s.gl["pose3d"]?.mock.calls.length ?? 0;
    act(() => void fireEvent.doubleClick(s.plot3d));
    expect(s.gl["pose3d"]?.mock.calls.length).toBe(posed + 1);
    expect(s.gl["pose3d"]?.mock.calls.at(-1)?.[2]).toBe(true);
  });

  it("on three's camera: the point under the box's center comes to the view's center and becomes the target, and the box's tighter side spans the view", () => {
    const info = { autoReset: true, reset: () => undefined, render: { calls: 0, lines: 0, triangles: 0, points: 0, frame: 0 } };
    const base: Record<string, unknown> = { info, getPixelRatio: () => 1, getSize: (v: THREE.Vector2) => v.set(600, 400) };
    const core = new Proxy(base, { get: (t, k: string) => (k in t ? t[k] : () => undefined) }) as unknown as GlCore;
    const rect = { x: 0, y: 0, left: 0, top: 0, right: 600, bottom: 400, width: 600, height: 400, toJSON: () => ({}) } as DOMRect;
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => rect;
    const el = document.createElement("div");
    el.getBoundingClientRect = () => rect;
    Object.defineProperty(el, "clientWidth", { value: 600 });
    Object.defineProperty(el, "clientHeight", { value: 400 });
    const r = new ViewRenderer(canvas, () => undefined, () => core);
    const frame: Frame3d = { right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], center: [5, 0, 0], radius: 10 };
    r.attach3d("3d", el, frame, presetPose(frame, "iso"));
    // a frame drawn: the camera takes the plot's aspect
    r.render([{ id: "3d", el, kind: "3d" }]);
    const t = (r as unknown as { tiles: Map<string, { cam3: THREE.OrthographicCamera; controls: { target: THREE.Vector3 } }> }).tiles.get("3d")!;
    const under = (x: number, y: number) => {
      const depth = t.controls.target.clone().project(t.cam3).z;
      return new THREE.Vector3((x / 600) * 2 - 1, 1 - (y / 400) * 2, depth).unproject(t.cam3);
    };
    const mid = under(360, 165);
    const corner = under(330, 150);
    const zoom = t.cam3.zoom;
    const step = boxStep3d(600, 400, 330, 150, 390, 180)!;
    r.pan3d("3d", step.dx, step.dy);
    r.zoom3d("3d", step.factor);
    const at = r.projector3d("3d")!;
    const m = at([mid.x, mid.y, mid.z])!;
    expect(m[0]).toBeCloseTo(300, 6);
    expect(m[1]).toBeCloseTo(200, 6);
    expect(t.controls.target.distanceTo(mid)).toBeLessThan(1e-9 * frame.radius + 1e-9);
    // 60 by 30 px: the width decides (x10), the corner at the left edge
    expect(t.cam3.zoom / zoom).toBeCloseTo(10, 9);
    const c = at([corner.x, corner.y, corner.z])!;
    expect(c[0]).toBeCloseTo(0, 6);
    expect(c[1]).toBeCloseTo(50, 6);
    // Z held: the controls' drag neither orbits nor pans (the wheel still
    // zooms), on a view attached before or while it is held
    const drags = (id: string) => {
      const k = (r as unknown as { tiles: Map<string, { controls: { enableRotate: boolean; enablePan: boolean; enableZoom: boolean } }> }).tiles.get(id)!.controls;
      return [k.enableRotate, k.enablePan, k.enableZoom];
    };
    expect(drags("3d")).toEqual([true, true, true]);
    r.boxKey3d(true);
    const el2 = document.createElement("div");
    r.attach3d("other", el2, frame, presetPose(frame, "side"));
    expect([drags("3d"), drags("other")]).toEqual([
      [false, false, true],
      [false, false, true],
    ]);
    r.boxKey3d(false);
    expect([drags("3d"), drags("other")]).toEqual([
      [true, true, true],
      [true, true, true],
    ]);
    r.dispose();
  });
});
