// The whole assembly drawn as a deck is (board R23, parts A and B) and the
// View notes the viewer can hide (part D), on the recorded toy fixtures
// (the mixed assembly: an r-z lens, then a 3-D quadrupole on its axis;
// opened, not solved). jsdom has no WebGL: the layers are checked as built.
//   * Draw: the Metal menu offered on the whole assembly; each stage's
//     declared bodies sent and drawn under As designed, its solved surface
//     under As solved;
//   * Colors over every stage: each stage's electrodes painted at its place
//     in the assembly's numbering (a drive group keyed by stage colors the
//     quad's rods, not the lens's rings);
//   * picks held per stage, one memory shared by the whole assembly and
//     Show › that stage; the whole assembly's own Drive kind picks name no
//     stage;
//   * a × on each informational note: hidden for the session until its
//     text changes; refusals carry none;
//   * a slice's words (no metal, or drawn at the domain's edge) are a view
//     advisory in the status bar's advisories, never a note over the views
//     (PI ruling 2026-11-29, which retired the slice notes and Show › Slice
//     notes).

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { createAppStore } from "../state/store";
import { WHOLE_ASSEMBLY } from "../state/viewShow";
import { stageMeshLayers, stagePaintOf, type Layer } from "../viewport/build";
import { pick, viewPalette } from "../viewport/palette";
import type { SceneArrays, SceneData, SceneMeta, ViewInfo } from "../viewport/sceneTypes";
import { shownBanners, viewAdvisoriesOf, viewStateOf, type Banner } from "../viewport/status";
import { resolveArrays, sceneArraysOf, sceneMetaOf } from "../viewport/wire";
import { okFixture, openShow, setup, stateOf } from "./helpers";

type Result = Record<string, unknown>;
const result = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const mixed = stateOf("assembly_load_mixed");

async function parsed(name: string, args: Record<string, unknown>): Promise<SceneData> {
  const mock = createMockTransport({}, [okFixture("view.scene", args, result(name))]);
  const env = await mock.command("view.scene", args);
  if (!env.ok) throw new Error(env.message);
  const resolved = (await resolveArrays(mock, env.result)) as Record<string, unknown>;
  const meta: SceneMeta = sceneMetaOf(env.result);
  const arrays: SceneArrays = sceneArraysOf(resolved);
  return { ...meta, arrays };
}

const meshColors = (layers: Record<string, Layer | null>, prefix: string) =>
  Object.entries(layers)
    .filter(([k, l]) => k.startsWith(prefix) && l?.type === "mesh")
    .map(([, l]) => (l as Extract<Layer, { type: "mesh" }>).color.join(","));

describe("the whole assembly drawn as a deck is", () => {
  it("offers Draw on the whole assembly and draws each stage's declared bodies under As designed", async () => {
    const scene = await parsed("view_scene_assembly_mixed", { subject: "assembly" });
    expect(scene.draw?.enabled).toBe(true);
    expect(scene.draw?.default).toBe("as_designed");
    const declared = scene.arrays.stageDeclared ?? [];
    const solved = scene.arrays.stageMeshes ?? [];
    expect(declared).toHaveLength(2);
    expect(declared.every((m) => m !== null)).toBe(true);
    // the declared bodies are their own arrays, not the solved surfaces
    expect(declared[1]!.positions.data).not.toBe(solved[1]!.positions.data);
    expect(declared[1]!.stamp).toBe("SCHEMATIC");
    // each stage's declared sections in the two world sections
    expect(Object.keys(scene.arrays.stageDeclaredSections ?? {}).sort()).toEqual(["zx", "zy"]);
    expect(scene.arrays.stageDeclaredSections?.["zx"]?.every((s) => s !== null && s.kind === "mesh")).toBe(true);
    // the Metal menu is open on the whole assembly (its Draw), as on a deck
    const extra = [
      okFixture("assembly.show", {}, result("assembly_show_loaded")),
      okFixture("assembly.seams", {}, result("assembly_seams_unsolved")),
      okFixture("view.scene", { subject: "assembly" }, result("view_scene_assembly_mixed")),
      okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly_none")),
    ];
    await setup({ mockOptions: { state: mixed }, extra, ready: () => screen.findByRole("radiogroup", { name: mixed.assembly?.show?.label ?? "Show" }) });
    const metal = await screen.findByRole("button", { name: /^Metal/ });
    await waitFor(() => expect(metal.getAttribute("aria-disabled")).not.toBe("true"));
    const colors = screen.getByRole("button", { name: /^Colors/ });
    expect(colors.getAttribute("aria-disabled")).not.toBe("true");
  });

  it("paints each stage's electrodes at the stage's place in the assembly's numbering", async () => {
    const scene = await parsed("view_scene_assembly_mixed", { subject: "assembly" });
    const stages = scene.assembly?.stages ?? [];
    expect(stages.map((s) => s.label_offset)).toEqual([0, 3]);
    // RF group: the quad's groups, keyed by stage; the lens is in none
    const palette = viewPalette(scene, "light", "rf_group", true);
    const rfa = scene.drives.dimensions[0]!.groups.find((g) => g.key === "quad › RFA")!;
    const quad = stagePaintOf(palette, stages[1]!.label_offset, null);
    const lens = stagePaintOf(palette, stages[0]!.label_offset, null);
    // the quad's own label 1 is rod_px, in RFA; the lens's own label 1 is in none
    expect(quad.fill(1)).toBe(pick(rfa.color, "light"));
    expect(lens.fill(1)).toBe(palette.none);
    expect(quad.fill(1)).not.toBe(lens.fill(1));
    // the 3-D layers fill the quad's rods in the group's color
    const layers = stageMeshLayers(scene.arrays.stageMeshes ?? [], stages, (k) => stagePaintOf(palette, stages[k]?.label_offset, null), 1, 3);
    const want = pick(rfa.color, "light")!;
    const rgb = [1, 3, 5].map((i) => parseInt(want.slice(i, i + 2), 16) / 255).join(",");
    expect(meshColors(layers, "stage1:surface:")).toContain(rgb);
    expect(meshColors(layers, "stage0:surface:")).not.toContain(rgb);
    // Each electrode: each stage's own eight, so both stages' first
    // electrodes take the family's first color
    const each = viewPalette(scene, "light", "each", true);
    expect(stagePaintOf(each, 3, null).fill(1)).toBe(stagePaintOf(each, 0, null).fill(1));
    const legend = scene.electrode_colors?.legends?.each;
    expect(legend?.stages?.map((s) => s.label)).toEqual(["1 lens", "2 quad"]);
  });
});

describe("picks on an assembly are kept per stage", () => {
  it("shares one memory between the whole assembly and Show › that stage, and keeps the whole assembly's Drive kind picks its own", async () => {
    const store = createAppStore(createMockTransport({ state: mixed }, []));
    await store.getState().start();
    const s = () => store.getState();
    act(() => s().setViewShow(WHOLE_ASSEMBLY));
    act(() => s().setPick("rf_group", "RFA", { slot: 5 }, "quad"));
    act(() => s().setPick("kind", "rf", { slot: 2 }, null));
    expect(s().electrodeColorArgs()["picks"]).toEqual([
      { stage: "quad", choice: "rf_group", key: "RFA", slot: 5 },
      { choice: "kind", key: "rf", slot: 2 },
    ]);
    // Show › quad: the same pick, as that stage's own (no stage named)
    act(() => s().setViewShow("quad"));
    expect(s().electrodeColorArgs()["picks"]).toEqual([{ choice: "rf_group", key: "RFA", slot: 5 }]);
    expect(s().picksOf()?.["rf_group"]?.["RFA"]).toEqual({ slot: 5 });
    // a pick made on the stage shows on the whole assembly, under its stage
    act(() => s().setPick("each", "rod_px", { neutral: true }));
    act(() => s().setViewShow(WHOLE_ASSEMBLY));
    expect(s().electrodeColorArgs()["picks"]).toContainEqual({ stage: "quad", choice: "each", key: "rod_px", neutral: true });
    // Show › lens: none of the quad's
    act(() => s().setViewShow("lens"));
    expect(s().electrodeColorArgs()["picks"]).toBeUndefined();
    // Reset colors on the whole assembly drops the choice from every stage
    act(() => s().setViewShow(WHOLE_ASSEMBLY));
    act(() => s().resetPicks("rf_group"));
    act(() => s().setViewShow("quad"));
    expect(s().electrodeColorArgs()["picks"]).toEqual([{ choice: "each", key: "rod_px", neutral: true }]);
  });
});

describe("View notes the viewer can hide", () => {
  const note = (key: string, text: string, extra: Partial<Banner> = {}): Banner => ({ key, text, tone: "warn", dismissible: true, ...extra });

  it("hides a note for the session until its text changes and keeps refusals", () => {
    const pooled = note("pooled", "pooled in blocks of 2");
    const stale = note("stale-paths", "the flight is stale");
    const refused: Banner = { key: "refused", text: "view.scene refused: no", tone: "refused" };
    const all = [pooled, stale, refused];
    expect(shownBanners(all, {})).toEqual(all);
    // hidden: gone while its text is the same
    expect(shownBanners(all, { pooled: pooled.text })).toEqual([stale, refused]);
    // back when its text changes
    const pooled2 = { ...pooled, text: "pooled in blocks of 3" };
    expect(shownBanners([pooled2, stale, refused], { pooled: pooled.text })).toEqual([pooled2, stale, refused]);
    // a refusal is never hidden, whatever the memory says
    expect(shownBanners([refused], { refused: refused.text })).toEqual([refused]);
  });

  it("marks which notes take a ×: informational ones do, a refusal and the paths' failure do not; a slice drawn at the domain's edge is no note at all", () => {
    const scene = { ...result("view_scene_quad_edge"), arrays: { sections: {}, mesh3d: null, authored: {} } } as unknown as SceneData;
    const vs = viewStateOf("q", { key: "k", deck: "q", status: "error", scene, problem: "view.scene: no", refused: true }, { key: "p", run: "r", status: "error", paths: null, problem: "gone", refused: false }, null, "as_designed");
    const by = Object.fromEntries(vs.banners.map((b) => [b.key, b]));
    expect(by["refused"]?.dismissible).toBeUndefined();
    expect(by["paths"]?.dismissible).toBeUndefined();
    expect(vs.banners.filter((b) => b.key.startsWith("cut-"))).toEqual([]);
  });
});

// The PI's ruling (2026-11-29) on a slice that crosses no metal: "it
// should say where it looked and do it anyway ... an advisory and not a
// full UI notification". The slice stays (the engine's), and its words are
// a view advisory, counted and listed with the deck's in the status bar's
// advisories; the View carries no note for it and Show no Slice notes.
describe("a slice's advisory", () => {
  const sliceSaid = "x–y end-on · z = 1 mm (through the ion source): this slice crosses no metal";
  const deckSaid = { text: "[ADVISORY] gas: dt is coarse for the collision rate", level: "advisory", scope: "deck", label: "Deck" };

  async function withSliceAdvisory(extra: { banner?: string } = {}) {
    const scene = result("view_scene") as Result & { views: ViewInfo[] };
    const endOn = scene.views.find((v) => v.kind === "end-on")!;
    const cut = { axis: "x", name: "z", node: 2, at_mm: 1, n_nodes: 41, step_mm: 0.5, first_mm: 0, last_mm: 20, text: "z = 1 mm (node 2)", why: "through the source position", crosses_metal: false, moved: null, advisory: sliceSaid };
    const views = scene.views.map((v) => (v.id === endOn.id ? { ...v, cut } : v));
    const advisories = [{ text: sliceSaid, level: "advisory", scope: "view", label: "View", view: endOn.id }];
    return setup({ extra: [okFixture("view.scene", {}, { ...scene, views, advisories, ...extra }), okFixture("deck.advisories", {}, { advisories: [deckSaid] })] });
  }

  it("is listed with the deck's advisories under the engine's label, counted in the status bar, and never drawn over the views", async () => {
    const { user } = await withSliceAdvisory({ banner: "Preview drawn at 1 mm per grid unit; the solve uses 0.5 mm." });
    const button = await screen.findByRole("button", { name: "2 advisories" });
    // the preview's note keeps its ×; no note is about the slice
    await waitFor(() => expect(document.querySelector('[data-banner="preview"]')).not.toBeNull());
    expect(Array.from(document.querySelectorAll(".view-banner")).some((b) => b.textContent?.includes(sliceSaid))).toBe(false);
    expect(document.querySelector('[data-banner^="cut-"]')).toBeNull();
    await user.click(button);
    const panel = await screen.findByRole("complementary", { name: "Advisories" });
    expect(within(panel).getAllByRole("listitem").map((l) => l.textContent?.trim())).toEqual([`advisory Deck ${deckSaid.text}`, `advisory View ${sliceSaid}`]);
  });

  it("goes when the slice changes, even while the last views stay drawn, and Show offers no Slice notes", async () => {
    const { user, store, mock } = await withSliceAdvisory();
    await screen.findByRole("button", { name: "2 advisories" });
    const show = await openShow(user);
    expect(within(show).queryByRole("button", { name: "Slice notes" })).toBeNull();
    // the next slice is refused: the last views stay drawn (board R11 View
    // leftovers), but their advisory was about the slice before
    const answer = mock.command.bind(mock);
    mock.command = (name, args) => (name === "view.scene" ? Promise.resolve({ ok: false, kind: "refused", command: name, message: "view.scene: no" }) : answer(name, args));
    act(() => store.getState().setViewCut("x", 3));
    await waitFor(() => expect(store.getState().viewScene?.status).toBe("error"));
    expect(store.getState().viewScene?.scene?.advisories?.map((a) => a.text)).toEqual([sliceSaid]);
    await screen.findByRole("button", { name: "1 advisory" });
  });

  it("is said once per text, and only for the answer drawn now", () => {
    const scene = { ...result("view_scene"), advisories: [{ text: "a" }, { text: "a" }, { text: "b" }], arrays: { sections: {}, mesh3d: null, authored: {} } } as unknown as SceneData;
    const entry = { key: "k", deck: "d", status: "ok" as const, scene, problem: null, refused: false };
    expect(viewAdvisoriesOf(entry, true).map((a) => a.text)).toEqual(["a", "b"]);
    expect(viewAdvisoriesOf(entry, false)).toEqual([]);
    expect(viewAdvisoriesOf({ ...entry, status: "loading" }, true)).toEqual([]);
  });
});
