// The PE landscape's sheet, its lines and its opacity (board R17_PE_light,
// option A), on a made-up 5 × 4 node sheet with a ridge: the Opacity fades
// the sheet alone (the mesh and the contours stay opaque and keep writing
// depth; the drape, a wide line over its halo, board R22 part C, is drawn
// before a faded sheet, its line opaque and writing depth, its halo at its
// opacity writing none); a faded sheet writes no depth and draws its
// triangles farthest first for the camera, so its own folds blend in
// order; the topo look's soft light and its lines on the sheet; the
// views' light otherwise. jsdom has no WebGL: three's renderer is replaced
// by one that records what it is asked to draw.

import * as THREE_REAL from "three";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { describe, expect, it, vi } from "vitest";
import type { PeGrid, PeScale } from "../viewport/peData";

const drawn: { scene: THREE_REAL.Scene; camera: THREE_REAL.Camera }[] = [];
vi.mock("three", async (importOriginal) => {
  const THREE = await importOriginal<typeof import("three")>();
  class RecordingRenderer {
    outputColorSpace = "";
    setClearColor() {}
    getPixelRatio() {
      return 1;
    }
    setPixelRatio() {}
    getSize(v: THREE_REAL.Vector2) {
      return v.set(1, 1);
    }
    setSize() {}
    render(scene: THREE_REAL.Scene, camera: THREE_REAL.Camera) {
      drawn.push({ scene, camera });
    }
    dispose() {}
  }
  return { ...THREE, WebGLRenderer: RecordingRenderer };
});

const { Landscape, backToFront } = await import("../viewport/landscape");

// h 0..4, v 0..3 (pitch 1); PE a ridge along h = 2, every node vacuum.
function toySheet(): { grid: PeGrid; scale: PeScale } {
  const nh = 5;
  const nv = 4;
  const pe = new Float32Array(nh * nv);
  for (let i = 0; i < nh; i++) for (let j = 0; j < nv; j++) pe[i * nv + j] = 4 - Math.abs(i - 2) * 1.5 + 0.1 * j;
  const grid: PeGrid = {
    nh,
    nv,
    h: [0, 1, 2, 3, 4],
    v: [0, 1, 2, 3],
    hAxis: { name: "z", unit: "mm", axial: true },
    vAxis: { name: "r", unit: "mm", axial: false },
    pitch: 1,
    index: (ih, iv) => ih * nv + iv,
    hv: (a, b) => [a, b],
    pe,
    peAsinh: pe,
    labels: new Int16Array(nh * nv),
    metal: new Uint8Array(nh * nv),
    ring: new Uint8Array(nh * nv),
  };
  const scale: PeScale = { name: "Effective", quantity: "PE", unit: "eV", lo: 1, hi: 4.3, step: 1, levels: [2, 3], stops: [[0, "#d9f5e3"], [1, "#70bd91"]], scaleName: "Topo" };
  return { grid, scale };
}

function built(look: "topo" | "magnitude") {
  drawn.length = 0;
  const land = new Landscape(document.createElement("canvas"));
  const { grid, scale } = toySheet();
  land.set({
    grid,
    scale,
    stride: 1,
    height: "linear",
    metal: null,
    drape: { points: Float32Array.from([0.5, 1, 3.5, 2]), heights: Float32Array.from([2, 2]), offsets: [0, 2], color: "#2a78d6", width: 1.5, halo: { color: "#ffffff", width: 2.9, alpha: 0.85 } },
    lighting: look === "topo" ? { ambient: 0.85, key: 0.4 } : null,
    mesh: look === "topo" ? { color: "#2d6a4f", every: 2 } : null,
    contours: look === "topo" ? { color: "#5a3412", levels: scale.levels } : null,
  });
  const last = drawn[drawn.length - 1]!;
  const sheet = last.scene.children.find((o): o is THREE_REAL.Mesh => o instanceof THREE_REAL.Mesh && !(o instanceof LineSegments2))!;
  const lines = last.scene.children.filter((o): o is THREE_REAL.LineSegments => o instanceof THREE_REAL.LineSegments);
  const wide = last.scene.children.filter((o): o is LineSegments2 => o instanceof LineSegments2);
  return { land, sheet, lines, wide, scene: last.scene };
}

const mat = (o: THREE_REAL.Mesh | THREE_REAL.LineSegments) => o.material as THREE_REAL.Material & { color?: THREE_REAL.Color };
const wideOf = (o: LineSegments2) => o.material as LineMaterial;

describe("the sheet's opacity fades the sheet only", () => {
  it("opaque at 1; under 1 see-through and writing no depth, while the mesh and contours stay opaque and the drape is drawn before it", () => {
    const { land, sheet, lines, wide } = built("topo");
    expect(lines.map((l) => `#${mat(l).color!.getHexString()}`).sort()).toEqual(["#2d6a4f", "#5a3412"]);
    // the drape: its halo, then its line, both before a faded sheet
    expect(wide.map((l) => [`#${wideOf(l).color.getHexString()}`, wideOf(l).linewidth, wideOf(l).opacity, wideOf(l).depthWrite, l.renderOrder])).toEqual([
      ["#ffffff", 2.9, 0.85, false, -2],
      ["#2a78d6", 1.5, 1, true, -1],
    ]);
    expect([mat(sheet).opacity, mat(sheet).transparent, mat(sheet).depthWrite]).toEqual([1, false, true]);
    land.setOpacity(0.4);
    expect([mat(sheet).opacity, mat(sheet).transparent, mat(sheet).depthWrite]).toEqual([0.4, true, false]);
    expect(sheet.renderOrder).toBe(0);
    for (const l of lines) expect([mat(l).opacity, mat(l).transparent, mat(l).depthWrite]).toEqual([1, false, true]);
    land.setOpacity(1);
    expect([mat(sheet).opacity, mat(sheet).transparent, mat(sheet).depthWrite]).toEqual([1, false, true]);
  });

  it("a faded sheet draws its triangles farthest first for the camera", () => {
    const { land, sheet } = built("topo");
    land.setOpacity(0.55);
    // in that order, in one pass (not back faces first, then front faces)
    expect(mat(sheet).forceSinglePass).toBe(true);
    const camera = drawn[drawn.length - 1]!.camera;
    const f = camera.getWorldDirection(new THREE_REAL.Vector3());
    const pos = sheet.geometry.getAttribute("position");
    const idx = sheet.geometry.getIndex()!.array;
    const depth: number[] = [];
    for (let t = 0; t + 2 < idx.length; t += 3) {
      let d = 0;
      for (let c = 0; c < 3; c++) d += new THREE_REAL.Vector3().fromBufferAttribute(pos, idx[t + c] as number).dot(f) / 3;
      depth.push(d);
    }
    expect(depth.length).toBe(4 * 3 * 2);
    for (let k = 1; k < depth.length; k++) expect(depth[k]).toBeLessThanOrEqual((depth[k - 1] as number) + 1e-9);
  });

  it("orders by depth along the direction given, stable among equals", () => {
    const c = Float32Array.from([0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0, 3]);
    expect(Array.from(backToFront(c, [0, 0, 1]))).toEqual([1, 3, 2, 0]);
    expect(Array.from(backToFront(c, [0, 0, -1]))).toEqual([0, 2, 1, 3]);
  });
});

describe("the look's light and lines", () => {
  it("the topo look lights the sheet softly and draws its mesh and contours; the Magnitude scale keeps the views' light and draws neither", () => {
    const ambient = (s: THREE_REAL.Scene) => s.children.find((o): o is THREE_REAL.AmbientLight => o instanceof THREE_REAL.AmbientLight)!.intensity;
    const topo = built("topo");
    expect(ambient(topo.scene)).toBeCloseTo(0.85 * Math.PI);
    expect(topo.lines).toHaveLength(2);
    const mag = built("magnitude");
    expect(ambient(mag.scene)).toBeCloseTo(0.45 * Math.PI);
    expect(mag.lines).toHaveLength(0);
    expect(mag.wide.map((l) => `#${wideOf(l).color.getHexString()}`)).toEqual(["#ffffff", "#2a78d6"]);
  });
});
