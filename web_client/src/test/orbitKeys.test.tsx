// The arrow keys and the drag in the 3-D view: they turn the scene about the
// screen's own axes (a trackball: left and right about the screen's
// vertical, up and down about its horizontal, with no pole to stop at) and,
// with Shift, the arrows pan; the 2-D views keep the arrows for panning.
// jsdom has no WebGL, so the View tab draws on a stand-in renderer that
// records what it is asked (every method a recorder); the turn itself is
// checked as numbers (turnAboutScreen) and on three's own camera and orbit
// controls, the ones a drag goes through, with the presets after.

import { screen, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TURN_STEP_DEG, arrowAction3d, dot, presetPose, turnAboutScreen, type Frame3d, type Vec3 } from "../viewport/camera3d";
import { ViewRenderer, screenTurn, turnBy, type GlCore } from "../viewport/gl";
import { setup } from "./helpers";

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
});

const STEP = (TURN_STEP_DEG * Math.PI) / 180;

const near = (a: readonly number[], b: readonly number[], digits = 9) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!, digits));

describe("the arrow keys in the 3-D view", () => {
  it("ArrowLeft turns by the step (yaw), Shift+ArrowLeft pans and does not turn; a 2-D view's arrows pan; the keys are named in the view's label and note", async () => {
    vi.stubGlobal("WebGL2RenderingContext", class {});
    const { user } = await setup();
    await waitFor(() => expect(made.length).toBe(1));
    const gl = made[0]!;
    const view3d = await screen.findByRole("group", { name: /^3-D view\./ });
    expect(view3d.getAttribute("aria-label")).toContain(`Arrows rotate ${TURN_STEP_DEG}° a step about the screen's axes, Shift and arrows pan`);
    // the note under the plot names the same keys as the label, after the
    // mouse actions
    const note = view3d.closest("figure")?.querySelector(".view-grid-note")?.textContent ?? "";
    expect(note).toContain("drag to rotate, right-drag to pan, wheel to zoom · keys: ");
    const keys = note.split("keys: ")[1]?.split(" · ")[0] ?? "";
    expect(keys).toContain("F fits, 0 resets, M maximizes or restores");
    const label = (view3d.getAttribute("aria-label") ?? "").replace(/^3-D view\. /, "").replace(/\.$/, "");
    expect(keys).toBe(label.charAt(0).toLowerCase() + label.slice(1));
    view3d.focus();
    await user.keyboard("{ArrowLeft}");
    expect(gl["turn3d"]?.mock.calls).toEqual([["3d", -STEP, 0]]);
    expect(gl["pan3d"]?.mock.calls ?? []).toEqual([]);
    await user.keyboard("{Shift>}{ArrowLeft}{/Shift}");
    expect(gl["turn3d"]?.mock.calls.length).toBe(1);
    expect(gl["pan3d"]?.mock.calls.length).toBe(1);
    expect((gl["pan3d"]?.mock.calls[0] as [string, number, number])[1]).toBeLessThanOrEqual(0);
    await user.keyboard("{ArrowUp}");
    expect(gl["turn3d"]?.mock.calls.at(-1)).toEqual(["3d", 0, -STEP]);
    // a 2-D view: the arrows pan, and the 3-D camera is not turned
    const section = screen.getAllByRole("group", { name: /view\. Arrows pan,/ })[0]!;
    section.focus();
    await user.keyboard("{ArrowLeft}");
    expect(gl["turn3d"]?.mock.calls.length).toBe(2);
  });
});

describe("a turn about the screen's axes (numbers)", () => {
  // The camera on +z looking at the target, the screen's up +y, its right +x.
  const BACK: Vec3 = [0, 0, 5];
  const UP: Vec3 = [0, 1, 0];

  it("a step to the right turns about the screen's vertical (the camera goes left, the up stays); a step down about its horizontal (the camera goes up, the up tilts with it)", () => {
    expect(arrowAction3d("ArrowLeft", false)).toEqual({ kind: "turn", yaw: -STEP, pitch: 0 });
    expect(arrowAction3d("ArrowDown", false)).toEqual({ kind: "turn", yaw: 0, pitch: STEP });
    expect(arrowAction3d("ArrowLeft", true)).toEqual({ kind: "pan", dx: -1, dy: 0 });
    expect(arrowAction3d("x", false)).toBeNull();
    const right = turnAboutScreen(BACK, UP, STEP, 0);
    near(right.offset, [-5 * Math.sin(STEP), 0, 5 * Math.cos(STEP)]);
    near(right.up, UP);
    const down = turnAboutScreen(BACK, UP, 0, STEP);
    near(down.offset, [0, 5 * Math.sin(STEP), 5 * Math.cos(STEP)]);
    near(down.up, [0, Math.cos(STEP), -Math.sin(STEP)]);
    // both at once: one turn of the combined angle, the distance kept
    const both = turnAboutScreen(BACK, UP, STEP, STEP);
    expect(Math.hypot(...both.offset)).toBeCloseTo(5, 9);
    expect(Math.acos(dot(both.offset, BACK) / 25)).toBeCloseTo(Math.hypot(STEP, STEP), 9);
    // an up along the line of sight has no screen axes: refused, never guessed
    expect(() => turnAboutScreen(BACK, [0, 0, 1], STEP, 0)).toThrow(/line of sight/);
  });

  it("no pole: twelve steps down carry the camera over the top to the far side, upside down; twenty-four come back to the start", () => {
    let s = { offset: BACK, up: UP };
    for (let i = 0; i < 6; i++) s = turnAboutScreen(s.offset, s.up, 0, STEP);
    // straight over the target, looking down; the screen's up is -z
    near(s.offset, [0, 5, 0]);
    near(s.up, [0, 0, -1]);
    for (let i = 0; i < 6; i++) s = turnAboutScreen(s.offset, s.up, 0, STEP);
    near(s.offset, [0, 0, -5]);
    near(s.up, [0, -1, 0]);
    for (let i = 0; i < 12; i++) s = turnAboutScreen(s.offset, s.up, 0, STEP);
    near(s.offset, BACK);
    near(s.up, UP);
  });

  it("after a tilt, left and right still turn about the screen's vertical, not the world's: the screen's up is unchanged and the camera keeps its height on it", () => {
    let s = { offset: BACK, up: UP };
    for (let i = 0; i < 3; i++) s = turnAboutScreen(s.offset, s.up, 0, STEP);
    const tilted = s;
    const turned = turnAboutScreen(tilted.offset, tilted.up, STEP, 0);
    near(turned.up, tilted.up);
    expect(dot(turned.offset, tilted.up)).toBeCloseTo(0, 9);
    expect(Math.acos(dot(turned.offset, tilted.offset) / 25)).toBeCloseTo(STEP, 9);
    // a turntable about the world's +y would have kept the camera's height
    // above the target (y); the trackball does not
    expect(turned.offset[1]).not.toBeCloseTo(tilted.offset[1], 3);
  });
});

// A renderer on a stand-in core (jsdom has no WebGL) with one 3-D tile on a
// plot of 600 by 400 CSS px, and its camera and controls.
function tile3d(frame: Frame3d) {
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
  el.setPointerCapture = () => undefined;
  el.releasePointerCapture = () => undefined;
  const r = new ViewRenderer(canvas, () => undefined, () => core);
  r.attach3d("3d", el, frame, presetPose(frame, "side"));
  const t = (r as unknown as { tiles: Map<string, { cam3: THREE.OrthographicCamera; controls: OrbitControls }> }).tiles.get("3d")!;
  // where the camera sits, from the target, as a unit vector; its up
  const dir = (): Vec3 => t.cam3.position.clone().sub(t.controls.target).normalize().toArray() as Vec3;
  const up = (): Vec3 => t.cam3.up.clone().toArray() as Vec3;
  // a left-button drag on the plot, from one point to another (CSS px)
  const drag = (from: [number, number], to: [number, number]) => {
    const ev = (type: string, [x, y]: [number, number]) => {
      const e = new MouseEvent(type, { clientX: x, clientY: y, button: 0, buttons: type === "pointerup" ? 0 : 1, bubbles: true });
      Object.defineProperty(e, "pointerId", { value: 1 });
      Object.defineProperty(e, "pointerType", { value: "mouse" });
      el.dispatchEvent(e);
    };
    ev("pointerdown", from);
    ev("pointermove", to);
    ev("pointerup", to);
  };
  return { r, t, dir, up, drag };
}

// A frame with the axial axis x, up y, toward the viewer z.
const FRAME: Frame3d = { right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], center: [0, 0, 0], radius: 10 };

describe("the 3-D view's drag and keys on three's camera and controls", () => {
  it("a drag across turns about the screen's vertical, a drag down about its horizontal, by 2 pi per plot height, over the top with no pole", () => {
    const v = tile3d(FRAME);
    near(v.dir(), [0, 0, 1]);
    // 100 px of 400 to the right: a quarter turn; the camera goes left
    v.drag([300, 200], [400, 200]);
    near(v.dir(), [-1, 0, 0], 6);
    near(v.up(), [0, 1, 0], 6);
    // two quarter turns down: over the top to the far side, upside down
    v.drag([300, 200], [300, 300]);
    near(v.dir(), [0, 1, 0], 5);
    v.drag([300, 200], [300, 300]);
    near(v.dir(), [1, 0, 0], 5);
    near(v.up(), [0, -1, 0], 5);
    v.r.dispose();
  });

  it("turnBy (the keys) goes the same way as the drag, through the same controls; screenTurn refuses controls without the drag's turn", () => {
    const v = tile3d(FRAME);
    turnBy(v.t.controls, Math.PI / 2, 0);
    near(v.dir(), [-1, 0, 0], 6);
    for (let i = 0; i < 12; i++) v.r.turn3d("3d", 0, STEP);
    near(v.dir(), [1, 0, 0], 5);
    near(v.up(), [0, -1, 0], 5);
    const bare = new OrbitControls(new THREE.OrthographicCamera(), document.createElement("div"));
    Object.assign(bare, { _rotateLeft: undefined });
    expect(() => screenTurn(bare)).toThrow(/_rotateLeft and _rotateUp/);
    bare.dispose();
    v.r.dispose();
  });

  it("after any turn, each preset (and Fit) puts the view back posed and upright: the camera where the pose says, its up the pose's", () => {
    // a volume deck's frame too (axial z, up the deck's x)
    const VOLUME: Frame3d = { right: [0, 0, 1], up: [1, 0, 0], toward: [0, 1, 0], center: [0, 0, 0], radius: 10 };
    for (const frame of [FRAME, VOLUME]) {
      const v = tile3d(frame);
      for (const p of ["iso", "axis", "side", "top"] as const) {
        v.drag([300, 200], [370, 330]);
        v.r.turn3d("3d", 0.7, -1.9);
        const pose = presetPose(frame, p);
        v.r.pose3d("3d", pose, true);
        near(v.dir(), pose.dir, 5);
        near(v.up(), pose.up, 9);
        // the pose's up is up on screen: where each deck axis points
        const basis = v.r.basis3d("3d")!;
        const upAxis = frame.up.indexOf(1);
        if (p !== "top") {
          expect(basis[upAxis]![0]).toBeCloseTo(0, 5);
          expect(basis[upAxis]![1]).toBeGreaterThan(0.8);
        } else {
          // Top: the axial axis runs left to right
          expect(basis[frame.right.indexOf(1)]![0]).toBeCloseTo(1, 5);
        }
      }
      v.r.dispose();
    }
  });
});
