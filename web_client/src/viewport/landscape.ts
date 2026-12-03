// The PE landscape: the sheet of physics.pe_surface as a 3-D surface (height
// = the engine's linear or asinh heights, color = the PE on the look's
// scale), with the run's paths draped on it in the drape's one color over
// its halo (board R22 part C, as the map draws them), on its own WebGL
// canvas. The viewport's renderer conventions (gl.ts): color
// management off, so a hex value reaches the screen as that value; an
// orthographic camera with orbit controls; the same ambient and key light,
// unless the look gives its own (the topo look's soft light). The topo look
// also draws the engine's mesh and contour levels on the sheet. The sheet
// alone can be faded (setOpacity): the mesh, the contours and the drape
// stay opaque, drawn first; a faded sheet is drawn after them without
// writing depth, its triangles ordered back to front for the camera, so its
// own folds blend in order. It computes no value: it places the engine's
// numbers. Loaded on first use, so the shell does not pay for Three.js
// until a landscape draws.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { VIEW_LIGHTING } from "./palette";
import { colorAt, meshSegments, nodeKind, rgbOfHex, sampledIndices, scaleT, sheetContourSegments, type PeGrid, type PeScale } from "./peData";

THREE.ColorManagement.enabled = false;

// The views' lighting (the engine's lighting_3d.views): the factors of the
// ambient and key lights.
const KEY_FROM = new THREE.Vector3(-0.35, 0.6, 0.72);
// The height of the tallest relief, as a fraction of the sheet's larger
// extent (a view property, as the landscape's caption says).
const RELIEF = 0.42;
// How far a draped path, a mesh line or a contour rides above the surface,
// as a fraction of the relief, so it is not hidden in it.
const LIFT = 0.03;
// The camera's starting turn and rise (radians): from in front, to the
// left, above.
const START_TURN = 0.55;
const START_RISE = 0.62;
// The buckets the back-to-front order sorts depths into.
const DEPTH_BUCKETS = 65536;
// The drape's place in the blended pass: its halo, then its line, both
// before a faded sheet (renderOrder 0).
const HALO_ORDER = -2;
const DRAPE_ORDER = -1;

export type HeightScale = "linear" | "asinh";

export interface LandscapeInput {
  grid: PeGrid;
  scale: PeScale;
  stride: number;
  height: HeightScale;
  // The drape in its one color at `width` CSS px, over its halo (a wider
  // line in the background color at its opacity; null: no halo), as the map
  // draws it (board R22 part C).
  drape: { points: Float32Array; heights: Float32Array; offsets: number[]; color: string; width: number; halo: { color: string; width: number; alpha: number } | null } | null;
  // The scene's metal color, for the electrode plateaus; null: their PE
  // on the scale.
  metal: string | null;
  // The look's lighting (factors of the ambient and key lights); null: the
  // views' own.
  lighting: { ambient: number; key: number } | null;
  // The look's mesh (its ink, every `every` solved nodes) and contour lines
  // (its ink, the engine's levels); null: not drawn.
  mesh: { color: string; every: number } | null;
  contours: { color: string; levels: readonly number[] } | null;
}

// The sheet's material at an opacity: opaque at 1 (writing depth); under 1
// see-through and writing no depth, so what is behind it (the far side of
// the sheet, paths, lines) shows through. Only the sheet takes it.
export function applySheetOpacity(material: THREE.Material, opacity: number): void {
  material.opacity = opacity;
  material.transparent = opacity < 1;
  material.depthWrite = opacity >= 1;
  material.needsUpdate = true;
}

// The order to draw triangles in, farthest first along `forward` (the
// direction the camera looks), given each triangle's centroid (x, y, z per
// triangle): a counting sort on the depth, stable among equals.
export function backToFront(centroids: Float32Array, forward: readonly [number, number, number]): Uint32Array {
  const n = Math.floor(centroids.length / 3);
  const depth = new Float64Array(n);
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const d = (centroids[3 * i] as number) * forward[0] + (centroids[3 * i + 1] as number) * forward[1] + (centroids[3 * i + 2] as number) * forward[2];
    depth[i] = d;
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  const span = hi > lo ? (DEPTH_BUCKETS - 1) / (hi - lo) : 0;
  const key = new Uint32Array(n);
  const start = new Uint32Array(DEPTH_BUCKETS + 1);
  for (let i = 0; i < n; i++) {
    // the farthest (largest depth) takes key 0
    const k = DEPTH_BUCKETS - 1 - Math.floor(((depth[i] as number) - lo) * span);
    key[i] = k;
    start[k + 1] = (start[k + 1] as number) + 1;
  }
  for (let k = 0; k < DEPTH_BUCKETS; k++) start[k + 1] = (start[k + 1] as number) + (start[k] as number);
  const out = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const k = key[i] as number;
    out[start[k] as number] = i;
    start[k] = (start[k] as number) + 1;
  }
  return out;
}

export class Landscape {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
  private readonly controls: OrbitControls;
  private readonly ambient: THREE.AmbientLight;
  private readonly key: THREE.DirectionalLight;
  private readonly held: THREE.Object3D[] = [];
  // The wide lines' materials, which take the canvas's size in pixels.
  private wide: LineMaterial[] = [];
  private radius = 1;
  private framed: string | null = null;
  private opacity = 1;
  // The sheet, its triangles as built and their centroids (for the
  // back-to-front order), and the view direction it was last ordered for.
  private sheet: THREE.Mesh | null = null;
  private triangles: Uint32Array = new Uint32Array(0);
  private centroids: Float32Array = new Float32Array(0);
  private orderedFor: string | null = null;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);
    this.scene.add(this.camera);
    this.ambient = new THREE.AmbientLight(0xffffff, VIEW_LIGHTING.ambient * Math.PI);
    this.scene.add(this.ambient);
    this.key = new THREE.DirectionalLight(0xffffff, VIEW_LIGHTING.key * Math.PI);
    this.key.position.copy(KEY_FROM);
    this.camera.add(this.key);
    this.camera.add(this.key.target);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener("change", () => this.render());
  }

  private clear(): void {
    for (const o of this.held) {
      this.scene.remove(o);
      const m = o as THREE.Mesh;
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    }
    this.held.length = 0;
    this.wide = [];
    this.sheet = null;
    this.orderedFor = null;
  }

  private hold(o: THREE.Object3D): void {
    o.frustumCulled = false;
    this.scene.add(o);
    this.held.push(o);
  }

  // Opaque line segments from [x0, y0, z0, x1, y1, z1] in world units.
  private lines(seg: number[], color: string): void {
    if (seg.length === 0) return;
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(seg), 3));
    this.hold(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: new THREE.Color(color) })));
  }

  // Line segments `width` CSS px wide on screen (as gl.ts draws its wide
  // paths), in the blended pass at `order`: the drape's halo first (at its
  // opacity, writing no depth, so it never hides the line, as gl.ts's
  // casing), then the line; both before a faded sheet (order 0), so the
  // sheet fades what lies behind it, as it does the mesh and contours.
  private wideLines(seg: number[], color: string, width: number, alpha: number, order: number, depthWrite: boolean): void {
    if (seg.length === 0) return;
    const g = new LineSegmentsGeometry();
    g.setPositions(new Float32Array(seg));
    const mat = new LineMaterial({ color: new THREE.Color(color), linewidth: width, worldUnits: false, transparent: true, opacity: alpha, depthWrite });
    this.wide.push(mat);
    const line = new LineSegments2(g, mat);
    line.renderOrder = order;
    this.hold(line);
  }

  // Puts the sheet (and its mesh, contours and draped paths) in place; the
  // camera is framed again only when the sheet's extent changes, so a
  // height toggle keeps it.
  set(input: LandscapeInput): void {
    this.clear();
    const { grid: g, scale } = input;
    const lighting = input.lighting ?? VIEW_LIGHTING;
    this.ambient.intensity = lighting.ambient * Math.PI;
    this.key.intensity = lighting.key * Math.PI;
    const heights = input.height === "asinh" ? g.peAsinh : g.pe;
    const ih = sampledIndices(g.nh, input.stride);
    const iv = sampledIndices(g.nv, input.stride);
    let zlo = Infinity;
    let zhi = -Infinity;
    for (const i of ih) {
      for (const j of iv) {
        const z = heights[g.index(i, j)] as number;
        if (Number.isFinite(z)) {
          zlo = Math.min(zlo, z);
          zhi = Math.max(zhi, z);
        }
      }
    }
    const h0 = g.h[0] as number;
    const h1 = g.h[g.nh - 1] as number;
    const v0 = g.v[0] as number;
    const v1 = g.v[g.nv - 1] as number;
    const extent = Math.max(h1 - h0, v1 - v0, g.pitch);
    const hc = (h0 + h1) / 2;
    const vc = (v0 + v1) / 2;
    const relief = RELIEF * extent;
    const zOf = (z: number) => (zhi > zlo ? ((z - zlo) / (zhi - zlo)) * relief : 0) - relief / 2;
    const metal = input.metal !== null ? rgbOfHex(input.metal) : null;

    const pos = new Float32Array(ih.length * iv.length * 3);
    const col = new Float32Array(ih.length * iv.length * 3);
    const ok = new Uint8Array(ih.length * iv.length);
    ih.forEach((i, a) => {
      iv.forEach((j, b) => {
        const k = g.index(i, j);
        const n = a * iv.length + b;
        const z = heights[k] as number;
        ok[n] = Number.isFinite(z) ? 1 : 0;
        pos.set([(g.h[i] as number) - hc, (g.v[j] as number) - vc, Number.isFinite(z) ? zOf(z) : 0], n * 3);
        const pe = g.pe[k] as number;
        const c: [number, number, number] = nodeKind(g, k) === "metal" && metal !== null ? metal : Number.isFinite(pe) ? colorAt(scale.stops, scaleT(scale, pe)) : [0, 0, 0];
        col.set([c[0] / 255, c[1] / 255, c[2] / 255], n * 3);
      });
    });
    const index: number[] = [];
    for (let a = 0; a < ih.length - 1; a++) {
      for (let b = 0; b < iv.length - 1; b++) {
        const p = a * iv.length + b;
        const q = (a + 1) * iv.length + b;
        if (ok[p] && ok[q] && ok[p + 1] && ok[q + 1]) index.push(p, q, q + 1, p, q + 1, p + 1);
      }
    }
    this.triangles = Uint32Array.from(index);
    this.centroids = new Float32Array(index.length);
    for (let t = 0; t + 2 < index.length; t += 3) {
      for (let c = 0; c < 3; c++) {
        this.centroids[t + c] = ((pos[3 * (index[t] as number) + c] as number) + (pos[3 * (index[t + 1] as number) + c] as number) + (pos[3 * (index[t + 2] as number) + c] as number)) / 3;
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(index), 1));
    geo.computeVertexNormals();
    // one pass in the back-to-front order (three draws a see-through
    // double-sided material's back faces, then its front faces, otherwise)
    const material = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, forceSinglePass: true });
    applySheetOpacity(material, this.opacity);
    this.sheet = new THREE.Mesh(geo, material);
    this.hold(this.sheet);

    // the look's lines on the sheet, lifted as the drape is
    const lift = LIFT * relief;
    const place = (seg: number[]): number[] => {
      const out: number[] = [];
      for (let i = 0; i + 5 < seg.length; i += 6) {
        out.push((seg[i] as number) - hc, (seg[i + 1] as number) - vc, zOf(seg[i + 2] as number) + lift);
        out.push((seg[i + 3] as number) - hc, (seg[i + 4] as number) - vc, zOf(seg[i + 5] as number) + lift);
      }
      return out;
    };
    if (input.mesh !== null) this.lines(place(meshSegments(g, ih, iv, heights, input.mesh.every)), input.mesh.color);
    if (input.contours !== null) this.lines(place(sheetContourSegments(g, ih, iv, heights, input.contours.levels)), input.contours.color);

    const d = input.drape;
    if (d !== null) {
      const seg: number[] = [];
      for (let s = 0; s + 1 < d.offsets.length; s++) {
        for (let k = (d.offsets[s] as number) + 1; k < (d.offsets[s + 1] as number); k++) {
          const za = d.heights[k - 1] as number;
          const zb = d.heights[k] as number;
          if (!Number.isFinite(za) || !Number.isFinite(zb)) continue;
          const [ha, va] = g.hv(d.points[2 * (k - 1)] as number, d.points[2 * (k - 1) + 1] as number);
          const [hb, vb] = g.hv(d.points[2 * k] as number, d.points[2 * k + 1] as number);
          seg.push(ha - hc, va - vc, zOf(za) + lift, hb - hc, vb - vc, zOf(zb) + lift);
        }
      }
      if (d.halo !== null) this.wideLines(seg, d.halo.color, d.halo.width, d.halo.alpha, HALO_ORDER, false);
      this.wideLines(seg, d.color, d.width, 1, DRAPE_ORDER, true);
    }

    const frame = [h0, h1, v0, v1].join(",");
    this.radius = Math.hypot(h1 - h0, v1 - v0, relief) / 2 || 1;
    if (this.framed !== frame) {
      this.framed = frame;
      this.reset();
    }
    this.render();
  }

  // The sheet's opacity (one of the engine's steps); the mesh, the
  // contours and the drape keep theirs. Nothing is rebuilt.
  setOpacity(opacity: number): void {
    this.opacity = opacity;
    if (this.sheet !== null) applySheetOpacity(this.sheet.material as THREE.Material, opacity);
    this.orderedFor = null;
    this.render();
  }

  // A see-through sheet's triangles in back-to-front order for the camera's
  // direction, ordered again only when the direction changes.
  private orderSheet(): void {
    if (this.sheet === null || this.opacity >= 1) return;
    const f = this.camera.getWorldDirection(new THREE.Vector3());
    const at = `${f.x.toFixed(4)},${f.y.toFixed(4)},${f.z.toFixed(4)}`;
    if (at === this.orderedFor) return;
    this.orderedFor = at;
    const order = backToFront(this.centroids, [f.x, f.y, f.z]);
    const attr = this.sheet.geometry.getIndex();
    if (attr === null) throw new Error("the PE landscape's sheet was built without its triangle index");
    const out = attr.array as Uint32Array;
    for (let t = 0; t < order.length; t++) {
      const s = 3 * (order[t] as number);
      out[3 * t] = this.triangles[s] as number;
      out[3 * t + 1] = this.triangles[s + 1] as number;
      out[3 * t + 2] = this.triangles[s + 2] as number;
    }
    attr.needsUpdate = true;
  }

  // The starting camera: from in front and to the left, above the sheet.
  reset(): void {
    const dist = this.radius * 4;
    const dir = new THREE.Vector3(-Math.sin(START_TURN) * Math.cos(START_RISE), -Math.cos(START_TURN) * Math.cos(START_RISE), Math.sin(START_RISE));
    this.camera.position.copy(dir.multiplyScalar(dist));
    this.camera.near = 0.01;
    this.camera.far = dist + this.radius * 4;
    this.camera.zoom = 1;
    this.controls.target.set(0, 0, 0);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  render(): void {
    const w = Math.max(1, Math.round(this.canvas.clientWidth));
    const h = Math.max(1, Math.round(this.canvas.clientHeight));
    const dpr = window.devicePixelRatio || 1;
    if (this.renderer.getPixelRatio() !== dpr) this.renderer.setPixelRatio(dpr);
    const size = this.renderer.getSize(new THREE.Vector2());
    if (size.x !== w || size.y !== h) this.renderer.setSize(w, h, false);
    // in CSS px, as gl.ts sets it, so a line's width is in CSS px
    for (const m of this.wide) m.resolution.set(w, h);
    const half = this.radius * 1.1;
    const aspect = w / h;
    this.camera.left = -half * aspect;
    this.camera.right = half * aspect;
    this.camera.top = half;
    this.camera.bottom = -half;
    this.camera.updateProjectionMatrix();
    this.orderSheet();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.clear();
    this.controls.dispose();
    this.renderer.dispose();
  }
}

export function createLandscape(canvas: HTMLCanvasElement): Landscape {
  return new Landscape(canvas);
}
