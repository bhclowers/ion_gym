// The whole assembly drawn in 3-D (board R12_Whole_assembly, option B), on
// the recorded toy mixed assembly (the r-z lens turned onto world z by its
// pose, then the 3-D quadrupole on the same axis; opened, not solved): the
// two world sections through the shared axis are drawn (board R23 Q10) and
// the end-on view says why it is not, in the engine's words; the 3-D tile
// is drawn, each stage's own surface carries the engine's matrix and the
// renderer places it by that matrix, nothing moved on the client; the seam
// and the detector are the engine's world outlines. The whole assembly's
// one cut routine (asked for by name): the Cut menu with the engine's world
// planes and openings, the default plane drawn first, a plane and then its
// position sent, kept apart from the stage's own cut; the all-r-z toy is
// cut by a plane too. And on the recorded two-stage toy: Show › a stage
// once the assembly has flown draws that stage's part of the flight, named
// (Q3); a stale flight is drawn dimmed with the Handoff's reason in each
// tile (Q4).

import { screen, waitFor, within } from "@testing-library/react";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { axisCutOf } from "../shell/ViewPick";
import { cutKeyOf, wholeCutArgsOf } from "../state/pick";
import { drawsAssemblyFlight, pathsRunOf, pathsSubjectArgsOf } from "../state/viewShow";
import { snapCut } from "../viewport/pick";
import { assemblyMarks3d, stageMeshLayers, type Layer } from "../viewport/build";
import { placeBy, ViewRenderer, type GlCore } from "../viewport/gl";
import { presetPose, type Frame3d } from "../viewport/camera3d";
import type { SceneArrays, SceneData, SceneMeta, ViewInfo } from "../viewport/sceneTypes";
import { stalePathsNote, viewStateOf } from "../viewport/status";
import { pathsOf, resolveArrays, sceneArraysOf, sceneMetaOf } from "../viewport/wire";
import { okFixture, requestsTo, setup, stateOf } from "./helpers";

type Result = Record<string, unknown>;
const result = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const mixed = stateOf("assembly_load_mixed");
const mixedScene = result("view_scene_assembly_mixed");

async function parsed(name = "view_scene_assembly_mixed", args: Record<string, unknown> = { subject: "assembly" }): Promise<{ meta: SceneMeta; arrays: SceneArrays }> {
  const mock = createMockTransport({}, [okFixture("view.scene", args, result(name))]);
  const env = await mock.command("view.scene", args);
  if (!env.ok) throw new Error(env.message);
  const resolved = (await resolveArrays(mock, env.result)) as Record<string, unknown>;
  return { meta: sceneMetaOf(env.result), arrays: sceneArraysOf(resolved) };
}

// one paint for every stage: the metal gray and an edge
const gray = () => ({ fill: () => "#d6d5d0", outline: () => ({ colors: ["#8a8984"], dash: null }) });

describe("the whole mixed assembly in 3-D", () => {
  it("draws the 3-D tile and the two world sections, and says in the engine's words why the end-on view is not drawn", async () => {
    const extra = [
      okFixture("assembly.show", {}, result("assembly_show_loaded")),
      okFixture("assembly.seams", {}, result("assembly_seams_unsolved")),
      okFixture("view.scene", { subject: "assembly" }, mixedScene),
      okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly_none")),
    ];
    const { mock } = await setup({ mockOptions: { state: mixed }, extra, ready: () => screen.findByRole("radiogroup", { name: mixed.assembly?.show?.label ?? "Show" }) });
    await waitFor(() => expect(requestsTo(mock, "view.scene")[0]).toEqual({ subject: "assembly" }));
    const views = mixedScene["views"] as ViewInfo[];
    expect((mixedScene["assembly"] as { sections_reason: string | null }).sections_reason).toBeNull();
    const endOn = views.find((v) => v.kind === "end-on")!;
    expect(endOn.enabled).toBe(false);
    await waitFor(() => expect(document.querySelector(`figure[data-view="${endOn.id}"] .view-empty`)?.textContent).toBe(endOn.reason));
    for (const v of views.filter((x) => x.kind === "section")) {
      expect(v.enabled).toBe(true);
      expect(document.querySelector(`figure[data-view="${v.id}"] .view-empty`)).toBeNull();
    }
    expect(document.querySelector('figure[data-view="3d"]')).not.toBeNull();
    expect(document.querySelector('figure[data-view="3d"] .view-empty')).toBeNull();
  });

  it("gives each stage's own surface and outlines the stage's matrix, nothing moved, and leaves a stage with no surface out", async () => {
    const { meta, arrays } = await parsed();
    const stages = meta.assembly?.stages ?? [];
    const meshes = arrays.stageMeshes ?? [];
    expect(stages.map((s) => s.name)).toEqual(["lens", "quad"]);
    expect(meshes).toHaveLength(2);
    const layers = stageMeshLayers(meshes, stages, gray, 1, 3);
    stages.forEach((s, k) => {
      const surface = Object.entries(layers).find(([key]) => key.startsWith(`stage${k}:surface:`))![1] as Extract<Layer, { type: "mesh" }>;
      expect(surface.matrix).toEqual(s.matrix);
      // the stage's own positions, in its deck frame, as sent
      expect(surface.positions).toBe(meshes[k]!.positions.data);
      const lines = Object.entries(layers).filter(([key, l]) => key.startsWith(`stage${k}:outline`) && l !== null);
      expect(lines.length).toBeGreaterThan(0);
      for (const [, l] of lines) expect((l as Extract<Layer, { type: "lines" }>).matrix).toEqual(s.matrix);
    });
    // the quad's matrix puts its deck axis on world x = y = 0, from the seam
    expect(stages[1]!.matrix![2]![3]).toBe(18);
    expect(stages[1]!.matrix![0]![3]).toBe(0);
    // metal off (Outline only): the outlines stay, placed; a stage with no
    // surface is left out
    const off = stageMeshLayers([null, meshes[1]!], stages, gray, 0, 3);
    expect(Object.keys(off).some((k) => k.startsWith("stage0"))).toBe(false);
    expect(Object.keys(off).some((k) => k.includes(":surface:"))).toBe(false);
    expect(Object.keys(off).some((k) => k.startsWith("stage1:outline"))).toBe(true);
  });

  it("places each stage's surface by its matrix in the renderer, and refuses a matrix that is not 4 x 4", async () => {
    const { meta, arrays } = await parsed();
    const stages = meta.assembly?.stages ?? [];
    const placed: number[][] = [];
    const core = {
      outputColorSpace: THREE.SRGBColorSpace,
      autoClear: true,
      info: { autoReset: true, reset: () => undefined, render: { calls: 0, lines: 0, triangles: 0, points: 0, frame: 0 } },
      setPixelRatio: () => undefined,
      getPixelRatio: () => 1,
      setSize: () => undefined,
      getSize: (v: THREE.Vector2) => v.set(300, 200),
      setScissorTest: () => undefined,
      clear: () => undefined,
      setViewport: () => undefined,
      setScissor: () => undefined,
      setRenderTarget: () => undefined,
      setClearColor: () => undefined,
      dispose: () => undefined,
      render: (scene: THREE.Object3D) => {
        scene.updateMatrixWorld(true);
        scene.traverse((o) => {
          if (o instanceof THREE.Mesh) placed.push([...o.matrixWorld.elements]);
        });
      },
    } as unknown as GlCore;
    const r = new ViewRenderer(document.createElement("canvas"), () => undefined, () => core);
    const el = document.createElement("div");
    el.getBoundingClientRect = () => ({ x: 0, y: 0, left: 0, top: 0, right: 300, bottom: 200, width: 300, height: 200, toJSON: () => ({}) }) as DOMRect;
    const frame: Frame3d = { right: [0, 0, 1], up: [1, 0, 0], toward: [0, 1, 0], center: [0, 0, 12], radius: 20 };
    r.attach3d("3d", el, frame, presetPose(frame, "iso"));
    r.setLayers("3d", "3d", stageMeshLayers(arrays.stageMeshes ?? [], stages, gray, 1, 3));
    r.render([{ id: "3d", el, kind: "3d" }]);
    // three keeps a matrix column by column: the engine's rows, transposed
    const columnMajor = (m: number[][]) => [0, 1, 2, 3].flatMap((c) => [0, 1, 2, 3].map((row) => m[row]![c]!));
    for (const s of stages) expect(placed).toContainEqual(columnMajor(s.matrix!));
    const o = new THREE.Object3D();
    placeBy(o, stages[0]!.matrix!);
    expect(o.matrixAutoUpdate).toBe(false);
    expect(() => placeBy(new THREE.Object3D(), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])).toThrow(/4 x 4/);
  });

  it("draws the seam dashed at the declared exit and the detector at its station, as the engine's world outlines", async () => {
    const { meta } = await parsed();
    const palette = { seam: "#2672cd", station: () => "#1f1f1e" } as unknown as Parameters<typeof assemblyMarks3d>[2];
    const m = assemblyMarks3d(meta.marks.seams ?? [], meta.assembly?.stations3d ?? [], palette);
    expect(m.seams?.dash).not.toBeNull();
    const z = (l: typeof m.seams) => Array.from(l!.positions).filter((_v, i) => i % 3 === 2);
    expect(m.seams!.positions.length).toBe(4 * 6);
    expect(new Set(z(m.seams))).toEqual(new Set([18]));
    expect(m.stations?.dash).toBeNull();
    expect(new Set(z(m.stations))).toEqual(new Set([23.5]));
    // a seam the engine sent no outline for is left out
    expect(assemblyMarks3d([{ ...meta.marks.seams![0]!, outline_mm: null }], [], palette).seams).toBeNull();
  });
});

describe("the whole assembly's 3-D cut", () => {
  const cutScene = result("view_scene_assembly_mixed_cut");
  const stepScene = result("view_scene_assembly_mixed_cut_step");
  const gid = (r: Result) => r["geometry_id"] as string;
  const plane = { axis: "x", keep: "below" };
  const cutOf = (r: Result) => r["cut3d"] as { text: string; at_mm: number; step_mm: number; stages: { text: string }[] };

  it("enables the Cut menu on the whole assembly's 3-D tile with the engine's world planes, sends the plane, then its position, and keeps it apart from the stage's own cut", async () => {
    const extra = [
      okFixture("assembly.show", {}, result("assembly_show_loaded")),
      okFixture("assembly.seams", {}, result("assembly_seams_unsolved")),
      okFixture("view.scene", { subject: "assembly" }, mixedScene),
      okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly_none")),
      okFixture("view.scene", { subject: "assembly", cut3d: plane, have: gid(mixedScene) }, cutScene),
      okFixture("view.scene", { subject: "assembly", cut3d: plane, cut_mm: { x: 0.5 }, have: gid(cutScene) }, stepScene),
    ];
    const { mock, user, store } = await setup({ mockOptions: { state: mixed }, extra, ready: () => screen.findByRole("radiogroup", { name: mixed.assembly?.show?.label ?? "Show" }) });
    await waitFor(() => expect(requestsTo(mock, "view.scene")[0]).toEqual({ subject: "assembly" }));
    // the default plane through the assembly's axis is drawn before any cut
    // is chosen (board R23 Q9)
    const drawnFirst = mixedScene["cut3d"] as { text: string };
    const button = await screen.findByRole("button", { name: `Cut: ${drawnFirst.text}` });
    expect(button.getAttribute("aria-disabled")).not.toBe("true");
    await user.click(button);
    const menu = await screen.findByRole("dialog", { name: "Cut" });
    const planes = within(within(menu).getByRole("radiogroup", { name: "Plane" })).getAllByRole("radio");
    const engineMenu = mixedScene["cut_menu"] as { planes: { label: string }[]; openings: { label: string }[]; note: string };
    expect(planes.map((p) => p.textContent)).toEqual(engineMenu.planes.map((p) => p.label));
    // the plane drawn by default reads as chosen
    expect(within(menu).getByRole("radio", { name: "x" }).getAttribute("aria-checked")).toBe("true");
    const openings = within(within(menu).getByRole("radiogroup", { name: "Opening" })).getAllByRole("radio");
    expect(openings.map((o) => o.textContent)).toEqual(engineMenu.openings.map((o) => o.label));
    expect(within(menu).getByText("the whole assembly · not saved in the assembly")).toBeTruthy();
    expect(within(menu).getByText(engineMenu.note)).toBeTruthy();
    // the world plane, at the engine's default position (no cut_mm)
    await user.click(within(menu).getByRole("radio", { name: "x" }));
    await waitFor(() => expect(requestsTo(mock, "view.scene").at(-1)).toEqual({ subject: "assembly", cut3d: plane, have: gid(mixedScene) }));
    const cut = cutOf(cutScene);
    await screen.findByRole("button", { name: `Cut: ${cut.text}` });
    // each stage's place against the plane, in the engine's words
    await waitFor(() => expect(document.querySelector(".view-status")?.textContent).toContain(cut.stages[1]!.text));
    // the stepper steps the world plane by the engine's node
    await user.click(within(menu).getByRole("button", { name: `Move the x cut up one node (${cut.step_mm} mm)` }));
    await waitFor(() => expect(requestsTo(mock, "view.scene").at(-1)).toEqual({ subject: "assembly", cut3d: plane, cut_mm: { x: cut.at_mm + cut.step_mm }, have: gid(cutScene) }));
    await screen.findByRole("button", { name: `Cut: ${cutOf(stepScene).text}` });
    // kept under the whole assembly's own key, never the stage's
    const deck = store.getState().state!.deck!;
    expect(store.getState().viewCut3d[deck]).toBeUndefined();
    expect(store.getState().viewCuts[deck]).toBeUndefined();
    expect(store.getState().viewCuts[cutKeyOf(deck, "assembly")]).toEqual({ x: 0.5 });
  });

  it("states the world plane's nodes for the stepper and the handle, and sends a position only with its plane", async () => {
    const { meta, arrays } = await parsed("view_scene_assembly_mixed_cut", { subject: "assembly", cut3d: plane });
    const scene = { ...meta, arrays } as SceneData;
    const c = axisCutOf(scene, "x")!;
    const w = scene.cut3d!;
    expect(c).toMatchObject({ axis: "x", node: w.node, at_mm: w.at_mm, n_nodes: w.n_nodes, step_mm: w.step_mm, first_mm: w.first_mm, text: w.text });
    expect(snapCut(c, w.at_mm! + 0.4 * w.step_mm!)).toEqual({ node: w.node, at: w.at_mm });
    expect(axisCutOf(scene, "y")).toBeNull();
    expect(wholeCutArgsOf(scene, { axis: "x", keep: "above", opening: null }, { x: 1, y: 2 })).toEqual({ cut3d: { axis: "x", keep: "above" }, cut_mm: { x: 1 } });
    // Plane › None is sent as no plane, the engine having a default one;
    // nothing chosen sends nothing (the default plane), until it is moved
    expect(wholeCutArgsOf(scene, { axis: null, keep: "below", opening: null }, { x: 1 })).toEqual({ cut3d: { axis: "none" } });
    expect(wholeCutArgsOf(scene, undefined, {})).toEqual({});
    expect(wholeCutArgsOf(scene, undefined, { x: 1 })).toEqual({ cut3d: { axis: "x", keep: "below" }, cut_mm: { x: 1 } });
    // the all-r-z toy is cut by a plane too: its menu offers the planes
    const two = result("view_scene_assembly") as Result & { assembly: { unavailable: Record<string, string> } };
    expect((two["cut_menu"] as { plane_default: string }).plane_default).toBe("y");
    expect(two.assembly.unavailable["cut"]).toBeUndefined();
  });
});

describe("one stage's part of the assembly flight, and a stale flight", () => {
  const flown = stateOf("assembly_show_flown").assembly;
  it("draws the last assembly flight under a stage once the assembly has flown, naming the stage being edited too (Q3)", () => {
    expect(flown?.flight).toBeTruthy();
    expect(drawsAssemblyFlight(flown, "lens2")).toBe(true);
    expect(pathsRunOf(flown, "lens2", "own run")).toBe(flown?.flight);
    // the stage being edited is named, so the engine draws its part
    expect(pathsSubjectArgsOf(flown, flown?.editing ?? null)).toEqual({ subject: flown?.editing });
    // before a flight: the stage's own run, as any deck's
    const before = { ...flown!, flight: null };
    expect(drawsAssemblyFlight(before, "lens2")).toBe(false);
    expect(pathsRunOf(before, "lens2", "own run")).toBe("own run");
    expect(pathsSubjectArgsOf(before, before.editing)).toEqual({});
  });

  it("names the stage's part on the status line in the engine's words (Q3)", async () => {
    const mock = createMockTransport({}, [okFixture("view.paths", { subject: "lens2" }, result("view_paths_stage_lens2"))]);
    const env = await mock.command("view.paths", { subject: "lens2" });
    if (!env.ok) throw new Error(env.message);
    const paths = pathsOf(await resolveArrays(mock, env.result));
    expect(paths.part?.stage).toBe("lens2");
    expect(paths.views?.["zr"]).toBeDefined();
    const scene = { ...result("view_scene_stage_lens2"), arrays: { sections: {}, mesh3d: null, authored: {} }, field_key: paths.field_key } as unknown as SceneData;
    const vs = viewStateOf("lens2", { key: "k", deck: "lens2", status: "ok", scene, problem: null, refused: false }, { key: "p", run: paths.run, status: "ok", paths, problem: null, refused: false }, null, "as_designed");
    expect(vs.status).toContain(`Paths: ${paths.part!.text}`);
    expect(vs.pathsDimmed).toBe(false);
  });

  it("draws a stale flight dimmed, with the Handoff's reason in each tile (Q4)", async () => {
    const mock = createMockTransport({}, [okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly"))]);
    const env = await mock.command("view.paths", { subject: "assembly" });
    if (!env.ok) throw new Error(env.message);
    const reason = "lens2 changed since this flight (a re-solve): the result is kept and marked stale; fly again to update";
    const paths = { ...pathsOf(await resolveArrays(mock, env.result)), stale: reason };
    const scene = { ...result("view_scene_assembly"), arrays: { sections: {}, mesh3d: null, authored: {} } } as unknown as SceneData;
    const vs = viewStateOf("stack", { key: "k", deck: "stack", status: "ok", scene, problem: null, refused: false }, { key: "p", run: paths.run, status: "ok", paths, problem: null, refused: false }, null, "as_designed");
    expect(vs.paths).toBe(paths);
    expect(vs.pathsDimmed).toBe(true);
    expect(vs.banners.find((b) => b.key === "stale-paths")?.text).toBe(reason);
    expect(stalePathsNote(true, paths)).toBe(`paths dimmed, stale: ${reason}`);
    expect(stalePathsNote(false, paths)).toBeNull();
    expect(stalePathsNote(true, { ...paths, stale: null })).toBeNull();
  });
});
