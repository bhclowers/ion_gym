// The renderer: one WebGL canvas over the view tiles, each tile drawn into
// its own viewport (scissored), with its own scene and camera. It only
// uploads the layers build.ts made and places the cameras; it computes no
// geometry. Colors are drawn as the engine sent them (color management
// off: a hex value reaches the screen as that value). Loaded on first use,
// so the shell does not pay for Three.js until the View tab draws.
//
// While a view moves (viewport/motion.ts) only that view is drawn: the
// canvas keeps its last image of the others (preserveDrawingBuffer), the
// moving view is drawn at one device pixel per CSS pixel into a target of
// its own and scaled onto the canvas, its paths as plain one-pixel lines
// (built beside the wide ones, once per paths layer) with no casing. The
// frame after it rests, every view is drawn at full quality.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { Dash, Layer, Layers } from "./build";
import { ZOOM_IN_MAX, ZOOM_OUT_MIN, limitFactor, type Range2, type ZoomEnd } from "./camera2d";
import { turnAboutScreen, type Frame3d, type Pose } from "./camera3d";
import { VIEW_LIGHTING, type Lighting } from "./palette";
import { projectorOf, type Projection3d } from "./pick";

THREE.ColorManagement.enabled = false;

// Drawing order of a 2-D view's layers, back to front; a layer named
// "outline:3" sorts as "outline".
// The field layer lies under the metal; the paths' casing under the paths,
// and their glow (Electric Bugaloo) between the casing and the paths.
// The picked path lies over the others, cased (board R8 Hover and picking).
export const ORDER_2D: readonly string[] = ["field", "contours", "cells", "fill", "outline", "authored", "selected", "hovered", "bounds", "stations", "casing", "glow", "paths", "markers", "ends", "crosses", "pickcasing", "pick", "pickends", "cutplane"];
// End-mark size in CSS pixels, and the sprite's texels.
const MARK_PX = 7;
const SPRITE = 16;
// Lighting of the 3-D surface: ambient and a light from over the viewer's
// shoulder, as fractions of full (the engine's lighting_3d; the Lambert
// terms are divided by pi, so a light's intensity is its fraction times
// pi). A tile takes the views' lighting until it is given the metal's for
// the theme in effect (setLighting).
const KEY_FROM = new THREE.Vector3(-0.35, 0.6, 0.72);

// The moving view's target holds this many samples a pixel (the canvas is
// antialiased too).
const MOTION_SAMPLES = 4;

export type GlFrame = { id: string; el: HTMLElement; kind: "2d"; range: Range2 } | { id: string; el: HTMLElement; kind: "3d" };

// What a 3-D camera's orbit controls report: a drag or wheel notch begins,
// the camera changes, the drag or notch ends.
export type CameraPhase = "start" | "change" | "end";

// How a frame is drawn. `moving`: the views drawn as moving (1x, plain
// lines, no casing). `only`: draw just these views and keep the canvas's
// image of the others; every view is drawn when it is null, or when the
// canvas or any view's place has changed since the last full frame.
export interface DrawOptions {
  moving?: ReadonlySet<string>;
  only?: ReadonlySet<string> | null;
}

// The last frame as drawn (three's renderer.info over the whole frame and
// the time spent submitting it), on the canvas as data-frame.
export interface FrameStats {
  drawn: string[];
  moving: string[];
  all: boolean;
  calls: number;
  lines: number;
  triangles: number;
  points: number;
  ms: number;
}

// The part of three's WebGLRenderer the views use; a test passes a stand-in
// (jsdom has no WebGL).
export type GlCore = Pick<
  THREE.WebGLRenderer,
  "setPixelRatio" | "getPixelRatio" | "setSize" | "getSize" | "setScissorTest" | "clear" | "setViewport" | "setScissor" | "render" | "setRenderTarget" | "info" | "dispose" | "setClearColor" | "outputColorSpace" | "autoClear"
>;

function webglCore(canvas: HTMLCanvasElement): GlCore {
  // preserveDrawingBuffer: a frame that draws only the moving view keeps
  // the others as last drawn
  return new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
}

interface Held {
  data: Layer;
  obj: THREE.Object3D;
  // the run's or a flight's live paths: plain one-pixel lines drawn in
  // place of the wide ones while the view moves
  thin: THREE.Object3D | null;
  // the casing under the paths: not drawn while the view moves
  casing: boolean;
}

interface TileGl {
  kind: "2d" | "3d";
  scene: THREE.Scene;
  layers: Map<string, Held>;
  cam2: THREE.OrthographicCamera;
  cam3: THREE.OrthographicCamera | null;
  controls: OrbitControls | null;
  frame: Frame3d | null;
  el: HTMLElement | null;
  // a 3-D tile's lights as fractions of full, and the lights once its
  // camera is attached
  lighting: Lighting;
  lights: { ambient: THREE.AmbientLight; key: THREE.DirectionalLight } | null;
}

// The orbit controls' own turn, the one a drag (or a touch) makes: three's
// OrbitControls call _rotateLeft and _rotateUp with the drag's angles
// (2 pi per plot height; right and down positive), then update().
interface DragTurn {
  _rotateLeft(angle: number): void;
  _rotateUp(angle: number): void;
}

// Turns the controls' camera about their target by yaw and pitch (radians)
// about the screen's own axes (turnAboutScreen): its place and its up turn
// together; update() then aims it at the target with that up.
function turnCamera(controls: OrbitControls, yaw: number, pitch: number): void {
  const cam = controls.object;
  const t = controls.target;
  const o = cam.position.clone().sub(t);
  const turned = turnAboutScreen([o.x, o.y, o.z], [cam.up.x, cam.up.y, cam.up.z], yaw, pitch);
  cam.position.set(t.x + turned.offset[0], t.y + turned.offset[1], t.z + turned.offset[2]);
  cam.up.set(...turned.up);
}

// Makes the controls' drag a trackball: their turn (left and right about
// the instrument's up, up and down held short of its poles) is replaced by a
// turn about the screen's axes, so a drag turns the scene the way the
// pointer goes, with no pole to stop at. Their pan and wheel zoom are kept.
// update() rounds the camera's place through its own spherical frame, which
// moves it at most 1e-6 rad at that frame's pole (three's makeSafe) and
// clamps nothing else (polar and azimuth limits are left open). Refuses
// controls without that turn (a three upgrade that renamed it), never
// turning some other way.
export function screenTurn(controls: OrbitControls): void {
  const c = controls as unknown as Partial<DragTurn>;
  if (typeof c._rotateLeft !== "function" || typeof c._rotateUp !== "function") {
    throw new Error("OrbitControls has no _rotateLeft and _rotateUp: the 3-D view's drag cannot turn about the screen's axes");
  }
  c._rotateLeft = (angle: number) => turnCamera(controls, angle, 0);
  c._rotateUp = (angle: number) => turnCamera(controls, 0, angle);
}

// Turns a camera about its controls' target by yaw and pitch (radians)
// about the screen's axes, as a drag does (a positive yaw as a drag to the
// right, a positive pitch as a drag down); the presets and Fit pose the
// camera after.
export function turnBy(controls: OrbitControls, yaw: number, pitch: number): void {
  turnCamera(controls, yaw, pitch);
  controls.update();
}

function sprite(shape: "dot" | "cross"): THREE.DataTexture {
  const data = new Uint8Array(SPRITE * SPRITE * 4);
  const c = (SPRITE - 1) / 2;
  for (let y = 0; y < SPRITE; y++) {
    for (let x = 0; x < SPRITE; x++) {
      const inside = shape === "dot" ? Math.hypot(x - c, y - c) <= c * 0.8 : Math.abs(Math.abs(x - c) - Math.abs(y - c)) <= 1.2 && Math.abs(x - c) <= c * 0.9;
      const o = (y * SPRITE + x) * 4;
      data.set(inside ? [255, 255, 255, 255] : [0, 0, 0, 0], o);
    }
  }
  const t = new THREE.DataTexture(data, SPRITE, SPRITE, THREE.RGBAFormat);
  t.needsUpdate = true;
  return t;
}

// Places an object by the engine's 4 x 4 matrix (row-major, as the engine
// sends it): its arrays stay as they came, the matrix moves them.
export function placeBy(obj: THREE.Object3D, m: readonly (readonly number[])[]): void {
  if (m.length !== 4 || m.some((row) => row.length !== 4)) throw new Error(`a placement matrix is 4 x 4; this one is ${m.map((r) => r.length).join(", ")}`);
  const r = m as number[][];
  obj.matrixAutoUpdate = false;
  obj.matrix.set(r[0]![0]!, r[0]![1]!, r[0]![2]!, r[0]![3]!, r[1]![0]!, r[1]![1]!, r[1]![2]!, r[1]![3]!, r[2]![0]!, r[2]![1]!, r[2]![2]!, r[2]![3]!, r[3]![0]!, r[3]![1]!, r[3]![2]!, r[3]![3]!);
  obj.matrixWorldNeedsUpdate = true;
}

function disposeObject(obj: THREE.Object3D): void {
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mats = Array.isArray(m.material) ? m.material : m.material !== undefined ? [m.material] : [];
    for (const mat of mats) {
      (mat as THREE.MeshBasicMaterial).map?.dispose();
      mat.dispose();
    }
  });
}

function disposeHeld(h: Held): void {
  disposeObject(h.obj);
  if (h.thin !== null) disposeObject(h.thin);
}

// The image of a moving view drawn at 1x, copied as it is (premultiplied,
// no blending) and scaled into the view's place on the canvas.
export const BLIT_SCENE = "motion-blit";
function blitPass(): { scene: THREE.Scene; camera: THREE.OrthographicCamera; material: THREE.ShaderMaterial } {
  const material = new THREE.ShaderMaterial({
    uniforms: { map: { value: null } },
    vertexShader: "varying vec2 vUv;\nvoid main() {\n  vUv = uv;\n  gl_Position = vec4(position.xy, 0.0, 1.0);\n}",
    fragmentShader: "uniform sampler2D map;\nvarying vec2 vUv;\nvoid main() {\n  gl_FragColor = texture2D(map, vUv);\n}",
    blending: THREE.NoBlending,
    depthTest: false,
    depthWrite: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.name = BLIT_SCENE;
  scene.add(quad);
  return { scene, camera: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), material };
}

interface Placed {
  f: GlFrame;
  t: TileGl;
  // x, y from the canvas's bottom left, width, height, in CSS px
  rect: [number, number, number, number];
}

export class ViewRenderer {
  private readonly renderer: GlCore;
  private readonly tiles = new Map<string, TileGl>();
  private readonly sprites: Record<"dot" | "cross", THREE.DataTexture>;
  // Each view's place on the canvas at the last frame that drew them all.
  private layout = new Map<string, string>();
  // The moving view's 1x target, kept across motions (resized only when
  // the moving view's size changes).
  private low: THREE.WebGLRenderTarget | null = null;
  private readonly blit = blitPass();
  // Z is held (the zoom box, Viewport's stage): a drag on a 3-D view draws
  // the box, so its orbit controls neither orbit nor pan.
  private boxHeld = false;
  stats: FrameStats | null = null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    // Called when a 3-D camera's orbit controls start, change or end.
    private readonly onCamera: (id: string, phase: CameraPhase) => void,
    makeCore: (canvas: HTMLCanvasElement) => GlCore = webglCore,
  ) {
    this.renderer = makeCore(canvas);
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.autoClear = false;
    // counted over a whole frame, not each view
    this.renderer.info.autoReset = false;
    this.sprites = { dot: sprite("dot"), cross: sprite("cross") };
  }

  private tile(id: string, kind: "2d" | "3d"): TileGl {
    let t = this.tiles.get(id);
    if (t !== undefined && t.kind !== kind) {
      this.drop(id);
      t = undefined;
    }
    if (t === undefined) {
      const scene = new THREE.Scene();
      scene.name = id;
      const cam2 = new THREE.OrthographicCamera(-1, 1, 1, -1, -10, 10);
      cam2.position.set(0, 0, 5);
      t = { kind, scene, layers: new Map(), cam2, cam3: null, controls: null, frame: null, el: null, lighting: VIEW_LIGHTING, lights: null };
      this.tiles.set(id, t);
    }
    return t;
  }

  private drop(id: string): void {
    const t = this.tiles.get(id);
    if (t === undefined) return;
    t.controls?.dispose();
    for (const h of t.layers.values()) disposeHeld(h);
    this.tiles.delete(id);
  }

  // The tiles no longer shown are dropped with their GPU objects.
  keepOnly(ids: readonly string[]): void {
    for (const id of [...this.tiles.keys()]) if (!ids.includes(id)) this.drop(id);
  }

  // Puts a tile's layers in place: a layer whose data is the same object as
  // before is kept as it is; a changed one is rebuilt; a null one removed.
  setLayers(id: string, kind: "2d" | "3d", layers: Layers): void {
    const t = this.tile(id, kind);
    for (const [name, held] of [...t.layers]) {
      if (layers[name] === held.data) continue;
      t.scene.remove(held.obj);
      if (held.thin !== null) t.scene.remove(held.thin);
      disposeHeld(held);
      t.layers.delete(name);
    }
    for (const [name, data] of Object.entries(layers)) {
      if (data === null || t.layers.has(name)) continue;
      const base = name.split(":")[0] ?? name;
      const obj = this.objectOf(data, kind);
      if ((data.type === "mesh" || data.type === "lines") && data.matrix !== undefined) placeBy(obj, data.matrix);
      // The run's paths and a flight's live paths drawn wide get their
      // plain-line twin now, so a motion switches between them with no
      // rebuild; the picked path stays as it is (one path, on top).
      const thin = base === "paths" && data.type === "paths" && data.width !== undefined ? this.thinPaths(data, kind === "2d") : null;
      const order = ORDER_2D.indexOf(base);
      for (const o of thin === null ? [obj] : [obj, thin]) {
        o.renderOrder = order < 0 ? ORDER_2D.length : order;
        // A 2-D view draws every layer in one list, so the drawing order
        // alone decides what lies over what (three.js draws its opaque
        // list before its transparent one, which would lift a translucent
        // field over the metal's outlines).
        if (kind === "2d") o.traverse((c) => ((c as THREE.Mesh).material as THREE.Material | undefined)?.setValues?.({ transparent: true }));
        t.scene.add(o);
      }
      if (thin !== null) thin.visible = false;
      // In 3-D the casing writes no depth: drawn just before the paths at
      // their own depth, it must never hide a path (its own or one behind
      // it); the metal still hides it.
      if (base === "casing" && kind === "3d") obj.traverse((c) => ((c as THREE.Mesh).material as THREE.Material | undefined)?.setValues?.({ depthWrite: false }));
      // the glow, like the casing, is a rest-frame layer
      t.layers.set(name, { data, obj, thin, casing: base === "casing" || base === "glow" });
    }
  }

  // A view's paths as drawn at rest (wide, cased) or moving (plain lines,
  // no casing).
  private look(t: TileGl, moving: boolean): void {
    for (const h of t.layers.values()) {
      if (h.thin !== null) {
        h.thin.visible = moving;
        h.obj.visible = !moving;
      } else if (h.casing) h.obj.visible = !moving;
    }
  }

  private objectOf(layer: Layer, kind: "2d" | "3d"): THREE.Object3D {
    const flat = kind === "2d";
    switch (layer.type) {
      case "cells": {
        const [h0, h1, v0, v1] = layer.extent;
        const tex = new THREE.DataTexture(layer.image, layer.width, layer.height, THREE.RGBAFormat);
        tex.magFilter = THREE.NearestFilter;
        tex.minFilter = THREE.NearestFilter;
        tex.generateMipmaps = false;
        tex.needsUpdate = true;
        // A texel is drawn (opaque) or not (clear): alpha-tested, so the
        // cells sort with the other layers by drawing order; the field's
        // cells are then drawn at the layer's opacity.
        const translucent = layer.opacity !== undefined && layer.opacity < 1;
        // The test reads the texel's alpha times the opacity, so a
        // translucent layer tests at half its opacity: a drawn texel stays
        // drawn at any opacity (at 0.5 a layer at 0.35 would vanish).
        const opacity = layer.opacity ?? 1;
        const mat = new THREE.MeshBasicMaterial({ map: tex, alphaTest: 0.5 * opacity, depthTest: false, transparent: translucent, opacity, depthWrite: !translucent });
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(h1 - h0, v1 - v0), mat);
        mesh.position.set((h0 + h1) / 2, (v0 + v1) / 2, 0);
        return mesh;
      }
      case "colormesh": {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(layer.positions, 3));
        g.setAttribute("color", new THREE.BufferAttribute(layer.colors, 3));
        g.setIndex(new THREE.BufferAttribute(layer.index, 1));
        const mat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, depthTest: !flat, transparent: layer.opacity < 1, opacity: layer.opacity, depthWrite: false });
        const mesh = new THREE.Mesh(g, mat);
        mesh.frustumCulled = false;
        return mesh;
      }
      case "mesh": {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(layer.positions, 3));
        g.setIndex(new THREE.BufferAttribute(layer.index, 1));
        const color = new THREE.Color(...layer.color);
        // See-through metal: translucent, and it writes no depth, so the
        // paths inside and behind it draw.
        const see = layer.opacity !== undefined && layer.opacity < 1 ? { transparent: true, opacity: layer.opacity, depthWrite: false } : {};
        let mat: THREE.Material;
        if (layer.lit) {
          g.computeVertexNormals();
          mat = new THREE.MeshLambertMaterial({ color, side: THREE.DoubleSide, ...see });
        } else {
          mat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, depthTest: !flat, ...see });
        }
        mat.polygonOffset = true;
        mat.polygonOffsetFactor = 1;
        mat.polygonOffsetUnits = 1;
        const mesh = new THREE.Mesh(g, mat);
        mesh.frustumCulled = false;
        return mesh;
      }
      case "lines": {
        const g = new LineSegmentsGeometry();
        g.setPositions(layer.positions);
        g.setColors(layer.colors);
        const translucent = layer.opacity !== undefined && layer.opacity < 1;
        const mat = new LineMaterial({ linewidth: layer.width, vertexColors: true, dashed: layer.dash !== null, worldUnits: false, depthTest: !flat, transparent: translucent, opacity: layer.opacity ?? 1 });
        // The dash in CSS px; render() turns it into mm for each tile.
        mat.userData["dash"] = layer.dash;
        const line = new LineSegments2(g, mat);
        if (layer.dash !== null) line.computeLineDistances();
        line.frustumCulled = false;
        return line;
      }
      case "paths":
        return layer.width !== undefined ? this.widePaths(layer, flat) : this.thinPaths(layer, flat);
      case "points": {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(layer.positions, 3));
        g.setAttribute("color", new THREE.BufferAttribute(layer.colors, 3));
        // The sprite is shared by every tile (an alpha map, which the layer's
        // disposal leaves alone).
        const mat = new THREE.PointsMaterial({
          size: layer.size ?? MARK_PX,
          sizeAttenuation: false,
          vertexColors: true,
          alphaMap: this.sprites[layer.shape],
          alphaTest: 0.01,
          transparent: true,
          opacity: layer.opacity,
          depthTest: !flat,
        });
        // the size in CSS px; render() draws it at the target's pixel ratio
        mat.userData["px"] = mat.size;
        const pts = new THREE.Points(g, mat);
        pts.frustumCulled = false;
        return pts;
      }
    }
  }

  // Paths as plain one-pixel lines over the layer's own arrays (no copy):
  // each drawn step colored by its two records.
  private thinPaths(layer: Extract<Layer, { type: "paths" }>, flat: boolean): THREE.LineSegments {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(layer.positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(layer.colors, 3));
    g.setIndex(new THREE.BufferAttribute(layer.index, 1));
    // In 3-D a path writes depth: see-through metal is drawn after the paths
    // (both translucent) and writes none, so without the path's depth every
    // translucent surface behind a path would be blended over it too, and a
    // path inside see-through metal would fade to nothing; with it only the
    // metal in front dims the path.
    const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: layer.opacity, depthWrite: !flat, depthTest: !flat });
    const lines = new THREE.LineSegments(g, mat);
    lines.frustumCulled = false;
    return lines;
  }

  // Paths at a width in CSS pixels (WebGL lines are one pixel): each drawn
  // step as a screen-space segment, colored by its two records.
  private widePaths(layer: Extract<Layer, { type: "paths" }>, flat: boolean): THREE.Object3D {
    const idx = layer.index;
    const n = idx.length / 2;
    const pos = new Float32Array(n * 6);
    const col = new Float32Array(n * 6);
    for (let s = 0; s < n; s++) {
      for (let end = 0; end < 2; end++) {
        const v = idx[2 * s + end]!;
        pos.set(layer.positions.subarray(3 * v, 3 * v + 3), 6 * s + 3 * end);
        col.set(layer.colors.subarray(3 * v, 3 * v + 3), 6 * s + 3 * end);
      }
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    g.setColors(col);
    // In 3-D a path writes depth, as the thin paths do (see thinPaths).
    const mat = new LineMaterial({ linewidth: layer.width ?? 1, vertexColors: true, worldUnits: false, depthTest: !flat, depthWrite: !flat, transparent: true, opacity: layer.opacity });
    mat.userData["dash"] = null;
    const line = new LineSegments2(g, mat);
    line.frustumCulled = false;
    return line;
  }

  // A 3-D tile's camera and orbit controls on its plot element.
  attach3d(id: string, el: HTMLElement, frame: Frame3d, pose: Pose): void {
    const t = this.tile(id, "3d");
    if (t.el === el && t.frame !== null && t.frame.radius === frame.radius && t.frame.center.join() === frame.center.join() && t.frame.up.join() === frame.up.join()) return;
    t.controls?.dispose();
    const cam = t.cam3 ?? new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
    if (t.cam3 === null) {
      t.scene.add(cam);
      const ambient = new THREE.AmbientLight(0xffffff, t.lighting.ambient * Math.PI);
      t.scene.add(ambient);
      const key = new THREE.DirectionalLight(0xffffff, t.lighting.key * Math.PI);
      key.position.copy(KEY_FROM);
      cam.add(key);
      cam.add(key.target);
      t.lights = { ambient, key };
    }
    t.cam3 = cam;
    t.frame = frame;
    t.el = el;
    // three's orbit controls fix their spherical frame on the camera's up as
    // it is when they are made: the deck's up goes on the camera first. The
    // drag turns about the screen's axes (screenTurn), which turns the
    // camera's up with it; a pose puts the pose's up back (pose3d).
    cam.up.set(...frame.up);
    const controls = new OrbitControls(cam, el);
    screenTurn(controls);
    controls.screenSpacePanning = true;
    // the wheel's zoom range about the fit (zoom 1), as zoom3d's
    controls.minZoom = ZOOM_OUT_MIN;
    controls.maxZoom = ZOOM_IN_MAX;
    controls.addEventListener("start", () => this.onCamera(id, "start"));
    controls.addEventListener("change", () => this.onCamera(id, "change"));
    controls.addEventListener("end", () => this.onCamera(id, "end"));
    t.controls = controls;
    this.dragsOf(controls);
    this.pose3d(id, pose, true);
  }

  // A 3-D tile's lights, as fractions of full (the engine's lighting_3d for
  // the theme in effect): kept for its camera's lights, or set on them.
  setLighting(id: string, lighting: Lighting): void {
    const t = this.tile(id, "3d");
    t.lighting = lighting;
    if (t.lights === null) return;
    t.lights.ambient.intensity = lighting.ambient * Math.PI;
    t.lights.key.intensity = lighting.key * Math.PI;
  }

  // While Z is held a drag on a 3-D view draws a zoom box: the orbit
  // controls' drag neither orbits nor pans (their wheel still zooms, as a
  // 2-D view's does). Released, the drag orbits and pans again.
  boxKey3d(held: boolean): void {
    this.boxHeld = held;
    for (const t of this.tiles.values()) if (t.controls !== null) this.dragsOf(t.controls);
  }

  private dragsOf(controls: OrbitControls): void {
    controls.enableRotate = !this.boxHeld;
    controls.enablePan = !this.boxHeld;
  }

  // Turns a 3-D camera to a pose about the instrument's center, upright as
  // posed (the camera's up is the pose's, whatever a turn left it at);
  // `fit` also resets the zoom.
  pose3d(id: string, pose: Pose, fit: boolean): void {
    const t = this.tiles.get(id);
    if (t?.cam3 == null || t.frame === null || t.controls === null) return;
    const { center, radius } = t.frame;
    const dist = radius * 4;
    const target = t.controls.target.clone();
    const c = fit ? new THREE.Vector3(...center) : target;
    const dir = pose.dir;
    t.cam3.position.set(c.x + dir[0] * dist, c.y + dir[1] * dist, c.z + dir[2] * dist);
    t.cam3.up.set(...pose.up);
    t.cam3.near = 0.01;
    t.cam3.far = dist + radius * 4;
    if (fit) t.cam3.zoom = 1;
    t.controls.target.copy(c);
    t.cam3.lookAt(c);
    t.cam3.updateProjectionMatrix();
    t.controls.update();
  }

  // Where each deck axis points on screen ([right, up]) for a 3-D tile.
  basis3d(id: string): [number, number][] | null {
    const cam = this.tiles.get(id)?.cam3;
    if (cam == null) return null;
    cam.updateMatrixWorld();
    const r = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    const u = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
    return [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)].map((e) => [e.dot(r), e.dot(u)]);
  }

  // A 3-D tile's projection as last drawn: its view-projection matrix and
  // its plot's size in CSS px (hover and picking in screen space); null
  // before the tile has a camera.
  projection3d(id: string): Projection3d | null {
    const t = this.tiles.get(id);
    const cam = t?.cam3;
    const el = t?.el;
    if (cam == null || el == null) return null;
    cam.updateMatrixWorld();
    const m = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).elements;
    return { m: [...m], w: el.clientWidth, h: el.clientHeight };
  }

  // A 3-D tile's projection of a deck-frame point to CSS px from its plot's
  // top left, as last drawn; null before the tile has a camera.
  projector3d(id: string): ((p: number[]) => [number, number] | null) | null {
    const p = this.projection3d(id);
    return p === null ? null : projectorOf(p);
  }

  pan3d(id: string, dx: number, dy: number): void {
    const t = this.tiles.get(id);
    const cam = t?.cam3;
    if (t === undefined || cam == null || t.controls === null || t.el === null) return;
    const h = Math.max(t.el.clientHeight, 1);
    const perPx = (cam.top - cam.bottom) / cam.zoom / h;
    const r = new THREE.Vector3().setFromMatrixColumn(cam.matrix, 0).multiplyScalar(-dx * perPx);
    const u = new THREE.Vector3().setFromMatrixColumn(cam.matrix, 1).multiplyScalar(dy * perPx);
    cam.position.add(r).add(u);
    t.controls.target.add(r).add(u);
    t.controls.update();
  }

  // Turns a 3-D camera about its target by yaw and pitch (radians) about
  // the screen's axes, as a drag does (turnBy): the presets and Fit pose
  // the same camera after.
  turn3d(id: string, yaw: number, pitch: number): void {
    const t = this.tiles.get(id);
    if (t?.cam3 == null || t.controls === null) return;
    turnBy(t.controls, yaw, pitch);
  }

  // Zooms a 3-D camera by `factor` inside the zoom range about its fit
  // (zoom 1 is the fit; ZOOM_OUT_MIN to ZOOM_IN_MAX, as the orbit
  // controls' wheel is held); the end it was held at, if any.
  zoom3d(id: string, factor: number): ZoomEnd {
    const t = this.tiles.get(id);
    if (t?.cam3 == null || t.controls === null) return null;
    const f = limitFactor(factor, [t.cam3.zoom]);
    t.cam3.zoom *= f.factor;
    t.cam3.updateProjectionMatrix();
    t.controls.update();
    return f.held;
  }

  // Draws the views. At rest (no options) every view at full quality, as
  // always. While views move: the moving ones at 1x with plain lines and
  // no casing; with `only`, just those views, the canvas keeping the
  // others, unless the canvas or a view's place changed since the last
  // full frame (then every view is drawn).
  render(frames: readonly GlFrame[], opts: DrawOptions = {}): void {
    const t0 = performance.now();
    const moving = opts.moving ?? NO_IDS;
    const box = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(box.width));
    const h = Math.max(1, Math.round(box.height));
    const dpr = window.devicePixelRatio || 1;
    // a new pixel ratio or size reallocates the canvas, which loses its image
    let fresh = false;
    if (this.renderer.getPixelRatio() !== dpr) {
      this.renderer.setPixelRatio(dpr);
      fresh = true;
    }
    const size = this.renderer.getSize(new THREE.Vector2());
    if (size.x !== w || size.y !== h) {
      this.renderer.setSize(w, h, false);
      fresh = true;
    }
    const placed: Placed[] = [];
    for (const f of frames) {
      const t = this.tiles.get(f.id);
      if (t === undefined) continue;
      const r = f.el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;
      placed.push({ f, t, rect: [r.left - box.left, box.bottom - r.bottom, r.width, r.height] });
    }
    const layout = new Map(placed.map((p) => [p.f.id, p.rect.join()]));
    const only = opts.only ?? null;
    const partial = only !== null && !fresh && sameLayout(layout, this.layout);
    const drawn = partial ? placed.filter((p) => only.has(p.f.id)) : placed;
    this.renderer.info.reset();
    if (!partial) {
      this.renderer.setScissorTest(false);
      this.renderer.clear();
      this.layout = layout;
    }
    this.renderer.setScissorTest(true);
    for (const p of drawn) this.drawView(p, moving.has(p.f.id), dpr, partial);
    const info = this.renderer.info.render;
    this.stats = {
      drawn: drawn.map((p) => p.f.id),
      moving: drawn.flatMap((p) => (moving.has(p.f.id) ? [p.f.id] : [])),
      all: !partial,
      calls: info.calls,
      lines: info.lines,
      triangles: info.triangles,
      points: info.points,
      ms: performance.now() - t0,
    };
    const s = this.stats;
    this.canvas.dataset["frame"] = `${s.all ? "all views" : "moving view only"}: ${s.drawn.length} of ${placed.length} drawn, ${s.moving.length} moving; ${s.calls} draw calls, ${s.lines} line segments, ${s.triangles} triangles, ${s.points} points; ${s.ms.toFixed(1)} ms to submit`;
  }

  // One view into its place: at rest straight onto the canvas at the
  // canvas's pixel ratio; moving, its paths plain and uncased, and (on a
  // screen denser than 1x) drawn at 1x into its own target and scaled
  // into place. `clear`: clear its place first (a frame that draws only
  // the moving view).
  private drawView(p: Placed, moving: boolean, dpr: number, clear: boolean): void {
    const { f, t } = p;
    const [x, y, w, h] = p.rect;
    let camera: THREE.Camera;
    let mmPerPx: number;
    if (f.kind === "2d") {
      const c = t.cam2;
      c.left = f.range.h0;
      c.right = f.range.h1;
      c.bottom = f.range.v0;
      c.top = f.range.v1;
      c.updateProjectionMatrix();
      camera = c;
      mmPerPx = (f.range.h1 - f.range.h0) / w;
    } else {
      const c = t.cam3;
      if (c === null || t.frame === null) return;
      const half = t.frame.radius * 1.1;
      const aspect = w / h;
      c.left = -half * aspect;
      c.right = half * aspect;
      c.top = half;
      c.bottom = -half;
      c.updateProjectionMatrix();
      camera = c;
      mmPerPx = (2 * half) / c.zoom / h;
    }
    this.look(t, moving);
    const low = moving && dpr !== 1;
    // three draws a point's size times the canvas's pixel ratio; at 1x the
    // CSS size is the target's pixels
    const pointScale = low ? 1 / dpr : 1;
    t.scene.traverse((o) => {
      const m = (o as LineSegments2 | THREE.Points).material;
      if (m instanceof LineMaterial) {
        m.resolution.set(w, h);
        const dash = m.userData["dash"] as Dash | null | undefined;
        if (dash != null) {
          m.dashSize = dash.on * mmPerPx;
          m.gapSize = dash.off * mmPerPx;
          m.dashOffset = dash.offset * mmPerPx;
        }
      } else if (m instanceof THREE.PointsMaterial) {
        m.size = (m.userData["px"] as number) * pointScale;
      }
    });
    if (low) {
      const target = this.lowTarget(Math.max(1, Math.round(w)), Math.max(1, Math.round(h)));
      // a target keeps its own viewport (its whole size) and no scissor
      this.renderer.setRenderTarget(target);
      this.renderer.clear();
      this.renderer.render(t.scene, camera);
      this.renderer.setRenderTarget(null);
      this.blit.material.uniforms["map"]!.value = target.texture;
    }
    this.renderer.setViewport(x, y, w, h);
    this.renderer.setScissor(x, y, w, h);
    if (clear) this.renderer.clear();
    if (low) this.renderer.render(this.blit.scene, this.blit.camera);
    else this.renderer.render(t.scene, camera);
  }

  private lowTarget(w: number, h: number): THREE.WebGLRenderTarget {
    if (this.low === null) this.low = new THREE.WebGLRenderTarget(w, h, { samples: MOTION_SAMPLES });
    else if (this.low.width !== w || this.low.height !== h) this.low.setSize(w, h);
    return this.low;
  }

  dispose(): void {
    for (const id of [...this.tiles.keys()]) this.drop(id);
    this.sprites.dot.dispose();
    this.sprites.cross.dispose();
    this.low?.dispose();
    this.blit.material.dispose();
    this.blit.scene.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
    this.renderer.dispose();
  }
}

const NO_IDS: ReadonlySet<string> = new Set();

function sameLayout(a: ReadonlyMap<string, string>, b: ReadonlyMap<string, string>): boolean {
  if (a.size !== b.size) return false;
  for (const [id, r] of a) if (b.get(id) !== r) return false;
  return true;
}

export function createRenderer(canvas: HTMLCanvasElement, onCamera: (id: string, phase: CameraPhase) => void): ViewRenderer {
  return new ViewRenderer(canvas, onCamera);
}
