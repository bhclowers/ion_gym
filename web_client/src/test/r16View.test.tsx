// Revision 16 in the View, on the mock transport with the recorded toy-deck
// fixtures: a cut the engine drew at the domain's nearest edge states its
// advisory (board R16_Cut_reclamp A; an advisory, not a note over the
// views, since the PI's ruling of 2026-11-29), and a new deck starts at the engine's cuts
// (Q4, ruled); the zoom range about each view's fit, a narrow tile's second
// header row and a double-click that puts the pick back (board
// R16_View_small_things, Q1, Q3, Q4); a mark's name that would cross the
// plot's left edge starts at its mark (R16_Capture_station_label, Q2).
// jsdom has no WebGL, so the views draw on a stand-in renderer that records
// what it is asked; the 3-D zoom range is checked on three's own camera
// through the renderer.

import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { EngineState } from "../protocol/types";
import { createAppStore } from "../state/store";
import { labelWidth } from "../theme/plotText";
import { markSide } from "../viewport/axisText";
import { ZOOM_IN_MAX, ZOOM_OUT_MIN, boxZoomLimited, fit2d, toPx, zoomLimitText, type Cam2 } from "../viewport/camera2d";
import { presetPose, type Frame3d } from "../viewport/camera3d";
import { ViewRenderer, type GlCore } from "../viewport/gl";
import type { SceneData } from "../viewport/sceneTypes";
import { viewAdvisoriesOf, viewStateOf } from "../viewport/status";
import { edited, einzelState, setup } from "./helpers";

type Recorder = Record<string, ReturnType<typeof vi.fn>>;
const made: Recorder[] = [];

vi.mock("../viewport/gl", async (importOriginal) => {
  const real = await importOriginal<typeof import("../viewport/gl")>();
  return {
    ...real,
    createRenderer: () => {
      const calls: Recorder = {};
      made.push(calls);
      // no frame statistics: a slow jsdom frame is not a slow view
      return new Proxy(calls, { get: (t, k: string) => (k === "stats" ? null : (t[k] ??= vi.fn(() => null))) });
    },
  };
});

afterEach(() => {
  made.length = 0;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

type Result = Record<string, unknown>;
const result = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const sceneOf = (name: string) => ({ ...result(name), arrays: { sections: {}, mesh3d: null, authored: {} } }) as unknown as SceneData;
const status = () => document.querySelector(".view-status")?.textContent ?? "";
const SIZE = { w: 400, h: 400 };

// The views drawn at 400 by 400 CSS pixels a plot (jsdom lays nothing out),
// and `wide` px for every header item named in `items`.
async function views(items: Record<string, number> = {}) {
  vi.stubGlobal("WebGL2RenderingContext", class {});
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const named = Object.entries(items).find(([c]) => this.classList.contains(c));
    const w = this.classList.contains("view-plot") ? SIZE.w : (named?.[1] ?? 0);
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
  });
  const ctx = await setup();
  await waitFor(() => expect(made.length).toBe(1));
  const plot2d = screen.getAllByRole("group", { name: /view\. Arrows pan,/ })[0]!;
  const id = plot2d.closest("figure")!.getAttribute("data-view")!;
  const st = () => ctx.store.getState();
  const cam = (): Cam2 | undefined => st().viewCams[`${st().state?.deck ?? ""}|${id}`];
  const view = st().viewScene?.scene?.views.find((v) => v.id === id);
  const fitted = fit2d(view?.extent_mm ?? [], SIZE, false)!;
  // a pixel inside the view's domain, `f` of the way along it, at mid
  // height (a click outside the domain clears the pick)
  const [e0, e1, e2, e3] = (view?.extent_mm ?? []) as [number, number, number, number];
  const inside = (f: number) => toPx(fitted, SIZE, e0 + f * (e1 - e0), (e2 + e3) / 2);
  const key = (k: string, times = 1) => {
    for (let i = 0; i < times; i++) act(() => void fireEvent.keyDown(plot2d, { key: k }));
  };
  const click = (x: number, y: number) => {
    for (const type of ["pointerdown", "pointerup"]) act(() => void plot2d.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y, button: 0, buttons: type === "pointerdown" ? 1 : 0, bubbles: true })));
  };
  return { ...ctx, plot2d, cam, fitted, key, click, inside };
}

describe("a cut the engine drew at the nearest edge (R16_Cut_reclamp A)", () => {
  it("states the engine's words as one view advisory per moved cut, never a banner; a cut drawn as asked states none", () => {
    const edge = sceneOf("view_scene_quad_edge");
    const said = edge.views.find((v) => v.cut?.axis === "z")?.cut?.advisory;
    // led by its view, then the slice and where it is drawn (board R23 Q14);
    // an advisory since the PI's ruling of 2026-11-29 on slices
    expect(said).toBe("x–y end-on · z = 6 mm: the slice asked (9 mm) is outside the domain (-0.25 to 6.25 mm), so it is at the domain's nearest edge");
    const entry = { key: "k", deck: "toy 3-D RF quadrupole", status: "ok" as const, scene: edge, problem: null, refused: false };
    expect(viewAdvisoriesOf(entry, true)).toEqual([{ text: said, level: "advisory", scope: "view", label: "View", view: "xy" }]);
    const vs = viewStateOf("toy 3-D RF quadrupole", entry, null, null, "as_designed");
    expect(vs.banners.filter((b) => b.text === said)).toEqual([]);
    const asked = sceneOf("view_scene_quad");
    expect(viewAdvisoriesOf({ ...entry, scene: asked }, true)).toEqual([]);
  });

  it("a new deck, even of the same name, starts at the engine's cuts; an edit keeps the cuts set", async () => {
    const mock = createMockTransport({}, []);
    const store = createAppStore(mock);
    await store.getState().start();
    const s = () => store.getState();
    act(() => s().setViewCut("z", 6));
    const key = s().cutKey();
    expect(s().viewCuts[key]).toEqual({ z: 6 });
    act(() => mock.push({ event: "state", data: edited(einzelState) }));
    expect(s().viewCuts[key]).toEqual({ z: 6 });
    const renewed: EngineState = { ...einzelState, deck_serial: einzelState.deck_serial + 1, history_length: einzelState.history_length + 2 };
    act(() => mock.push({ event: "state", data: renewed }));
    expect(s().state?.deck).toBe(einzelState.deck);
    expect(s().viewCuts).toEqual({});
  });
});

describe("the zoom range about a view's fit (R16_View_small_things, Q1 A)", () => {
  it("a 2-D view zooms from a tenth of its fit to a thousand times it; a step past an end goes to the end, at the end does nothing, and the status line says so until F fits", async () => {
    const s = await views();
    // 1.25^31 passes 1000: the 31st step stops at the end
    s.key("+", 31);
    expect(s.cam()!.sx / s.fitted.sx).toBeCloseTo(ZOOM_IN_MAX, 9);
    expect(status().startsWith(zoomLimitText("in"))).toBe(true);
    expect(zoomLimitText("in")).toBe("Zoom limit: 1000 × the fit. F fits.");
    const atEnd = s.cam();
    s.key("+");
    expect(s.cam()).toEqual(atEnd);
    // a step back in range: the note goes
    s.key("-");
    expect(status().startsWith("Zoom limit")).toBe(false);
    s.key("-", 45);
    expect(s.cam()!.sx / s.fitted.sx).toBeCloseTo(ZOOM_OUT_MIN, 9);
    expect(status().startsWith(zoomLimitText("out"))).toBe(true);
    s.key("f");
    expect(s.cam()).toBeUndefined();
    expect(status().startsWith("Zoom limit")).toBe(false);
  });

  it("a box past the in end zooms to the end, on the box's center", () => {
    const fit: Cam2 = { cx: 0, cy: 0, sx: 10, sy: 10 };
    const near: Cam2 = { ...fit, sx: 9000, sy: 9000 };
    const z = boxZoomLimited(near, SIZE, 100, 100, 140, 140, false, fit);
    expect(z.held).toBe("in");
    expect(z.cam.sx / fit.sx).toBeCloseTo(ZOOM_IN_MAX, 9);
    // the box's center, (120, 120) px on the camera it was drawn on
    expect(z.cam.cx).toBeCloseTo(near.cx + (120 - 200) / near.sx, 12);
    expect(z.cam.cy).toBeCloseTo(near.cy - (120 - 200) / near.sy, 12);
    expect(boxZoomLimited(fit, SIZE, 100, 100, 300, 300, false, fit).held).toBeNull();
  });

  it("the 3-D view: zoom 1 is the fit; a step past the end stops there and says which end, and the orbit controls' wheel takes the same range", () => {
    const info = { autoReset: true, reset: () => undefined, render: { calls: 0, lines: 0, triangles: 0, points: 0, frame: 0 } };
    const base: Record<string, unknown> = { info, getPixelRatio: () => 1, getSize: (v: THREE.Vector2) => v.set(600, 400) };
    const core = new Proxy(base, { get: (t, k: string) => (k in t ? t[k] : () => undefined) }) as unknown as GlCore;
    const canvas = document.createElement("canvas");
    const el = document.createElement("div");
    const r = new ViewRenderer(canvas, () => undefined, () => core);
    const frame: Frame3d = { right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], center: [5, 0, 0], radius: 10 };
    r.attach3d("3d", el, frame, presetPose(frame, "iso"));
    const t = (r as unknown as { tiles: Map<string, { cam3: THREE.OrthographicCamera; controls: { minZoom: number; maxZoom: number } }> }).tiles.get("3d")!;
    expect([t.controls.minZoom, t.controls.maxZoom]).toEqual([ZOOM_OUT_MIN, ZOOM_IN_MAX]);
    expect(r.zoom3d("3d", 4)).toBeNull();
    expect(r.zoom3d("3d", 1000)).toBe("in");
    expect(t.cam3.zoom).toBeCloseTo(ZOOM_IN_MAX, 9);
    expect(r.zoom3d("3d", 1e-6)).toBe("out");
    expect(t.cam3.zoom).toBeCloseTo(ZOOM_OUT_MIN, 9);
  });
});

describe("a narrow tile's header (R16_View_small_things, Q3 A)", () => {
  it("takes a second row for the stepper and the badges when they do not fit beside the name; the name, the caption text and maximize keep the first", async () => {
    await views({ "view-scale": 80 });
    const caption = document.querySelector("figure[data-view] .view-caption")!;
    await waitFor(() => expect(caption.getAttribute("data-rows")).toBe("2"));
    const main = caption.querySelector(".view-caption-main")!;
    const kids = Array.from(main.children);
    const brk = kids.findIndex((k) => k.classList.contains("view-row-break"));
    expect(brk).toBeGreaterThan(kids.findIndex((k) => k.classList.contains("view-sub")));
    expect(brk).toBeLessThan(kids.findIndex((k) => k.classList.contains("view-scale")));
    // maximize sits outside the part that wraps, at the first row's end
    expect(main.querySelector("button[aria-label^='Maximize']")).toBeNull();
    expect(caption.lastElementChild?.getAttribute("aria-label") ?? "").toMatch(/^Maximize/);
  });

  it("stays one row while its items fit", async () => {
    await views();
    const caption = document.querySelector("figure[data-view] .view-caption")!;
    expect(caption.getAttribute("data-rows")).toBe("1");
    expect(caption.querySelector(".view-row-break")).toBeNull();
  });
});

describe("a double-click's first clicks (R16_View_small_things, Q4 A)", () => {
  it("a single click pins at once; a double-click puts the pick and the selection back as they were before its first click, then fits", async () => {
    const s = await views();
    const st = () => s.store.getState();
    s.click(...s.inside(0.25));
    const first = st().viewPick;
    expect(first?.kind).toBe("point");
    act(() => st().select({ kind: "electrode", name: "centre" }));
    // the double-click's two clicks, each picking at once (the first
    // click's probe, here, clears the selection)
    s.click(200, 200);
    act(() => st().select(null));
    s.click(200, 200);
    expect(st().viewPick).not.toEqual(first);
    act(() => void fireEvent.doubleClick(s.plot2d));
    expect(st().viewPick).toEqual(first);
    expect(st().selection).toEqual({ kind: "electrode", name: "centre" });
    expect(s.cam()).toBeUndefined();
  });
});

describe("a mark's name at the plot's left edge (R16_Capture_station_label, Q2)", () => {
  it("ends 4 px left of its mark, or, where that would cross the plot's left edge, starts 4 px right of it", () => {
    const px = 11;
    const text = "detector (detect station)";
    const w = labelWidth(text, px);
    expect(markSide(300, text, px, 46)).toEqual({ x: 296, side: "end" });
    expect(markSide(46 + w + 4, text, px, 46)).toEqual({ x: 46 + w, side: "end" });
    expect(markSide(46 + w + 3, text, px, 46)).toEqual({ x: 46 + w + 7, side: "start" });
  });
});
