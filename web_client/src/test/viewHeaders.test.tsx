// View headers (board R14, option A): what applies to every view lives once
// (one Design toggle in Show for every view, the 3-D view included; the
// stamp in the engine's words at the Show row's right end), and each tile
// header keeps its own, the maximize button pinned at its right edge: the
// caption gives way first, then the 3-D presets fold into one menu. On the
// recorded toy-deck fixtures, with a recording renderer (jsdom has no
// WebGL) and the header's widths stated (jsdom lays nothing out).

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Layers } from "../viewport/build";
import type { SceneData, StampLabel, ViewInfo } from "../viewport/sceneTypes";
import { chooseDraw, okFixture, openShow, setup, stateOf } from "./helpers";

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

// A ResizeObserver whose callbacks the test calls (jsdom has none).
const observers: (() => void)[] = [];
class TestResizeObserver {
  constructor(private cb: () => void) {}
  observe() {
    observers.push(this.cb);
  }
  disconnect() {
    const i = observers.indexOf(this.cb);
    if (i >= 0) observers.splice(i, 1);
  }
  unobserve() {}
}

afterEach(() => {
  made.length = 0;
  observers.length = 0;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// Each plot is 400 by 400 CSS pixels; in a header, the part that gives way
// is `room` wide and each of its items 60 (the caption text 0: it gives
// way first).
const ITEM = 60;
function widths(room: { w: number }) {
  vi.spyOn(Element.prototype, "clientWidth", "get").mockImplementation(function (this: Element) {
    return this.classList.contains("view-caption-main") ? room.w : 0;
  });
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const plot = this.classList.contains("view-plot") ? 400 : 0;
    const head = this.parentElement?.classList.contains("view-caption-main") === true && !this.classList.contains("view-sub");
    const w = plot || (head ? ITEM : 0);
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: plot, width: w, height: plot, toJSON: () => ({}) } as DOMRect;
  });
}

async function viewTab(room = { w: 1000 }) {
  vi.stubGlobal("WebGL2RenderingContext", class {});
  vi.stubGlobal("ResizeObserver", TestResizeObserver);
  widths(room);
  const ctx = await setup();
  await waitFor(() => expect(made.length).toBe(1));
  const gl = made[0]!;
  const fig3d = (await screen.findByRole("group", { name: /^3-D view\./ })).closest("figure")!;
  const scene = await waitFor(() => ctx.store.getState().viewScene!.scene as SceneData);
  // the layers a view was last handed
  const layersOf = (id: string) => (gl.calls["setLayers"]?.mock.calls ?? []).filter((c) => c[0] === id).at(-1)?.[2] as Layers | undefined;
  return { ...ctx, gl, fig3d, scene, layersOf, room };
}

const presetButtons = (fig: Element) => Array.from(fig.querySelectorAll("figcaption button.view-cam:not(.field-btn)")).map((b) => b.textContent);
const presetMenu = (fig: Element) => within(fig as HTMLElement).queryByRole("button", { name: /▾$/ });
const resize = () => act(() => observers.slice().forEach((cb) => cb()));

describe("a view's header: the maximize button pinned, the 3-D presets folded when narrow", () => {
  it("in every drawn tile the maximize button is present and last in the header, outside the part that gives way, at any width", async () => {
    const s = await viewTab({ w: 100 });
    const tiles = Array.from(document.querySelectorAll("figure.view-tile:not(.disabled)"));
    expect(tiles.length).toBeGreaterThan(1);
    for (const fig of tiles) {
      const cap = fig.querySelector("figcaption")!;
      const last = cap.lastElementChild!;
      expect(last.classList.contains("view-max")).toBe(true);
      expect(last.getAttribute("aria-label")).toBe("Maximize this view (M)");
      expect(cap.querySelector(".view-caption-main .view-max")).toBeNull();
    }
    // narrow enough to fold the presets, the button is still there and last
    expect(presetMenu(s.fig3d)).not.toBeNull();
    expect(s.fig3d.querySelector("figcaption")!.lastElementChild!.classList.contains("view-max")).toBe(true);
  });

  it("the four presets sit side by side while they fit; below that width they fold into one menu naming the current preset, which still chooses any; wide again, they unfold", async () => {
    // unfolded the 3-D header needs the name, four presets and the scale
    // badge: 6 items; folded, 3
    const room = { w: 6 * ITEM };
    const s = await viewTab(room);
    expect(presetButtons(s.fig3d)).toEqual(["Iso", "Along axis", "Side", "Top"]);
    expect(presetMenu(s.fig3d)).toBeNull();
    room.w = 6 * ITEM - 1;
    resize();
    await waitFor(() => expect(presetMenu(s.fig3d)).not.toBeNull());
    expect(presetButtons(s.fig3d)).toEqual([]);
    const menu = presetMenu(s.fig3d)!;
    expect(menu.textContent).toBe("Iso ▾");
    expect(menu.getAttribute("title")).toMatch(/^The 3-D camera: Iso, Along axis, Side, Top\. Folded into one menu/);
    await s.user.click(menu);
    const list = await screen.findByRole("radiogroup", { name: "3-D camera" });
    expect(within(list).getAllByRole("radio").map((r) => [r.textContent, r.getAttribute("aria-checked")])).toEqual([
      ["Iso", "true"],
      ["Along axis", "false"],
      ["Side", "false"],
      ["Top", "false"],
    ]);
    const posed = s.gl.calls["pose3d"]?.mock.calls.length ?? 0;
    await s.user.click(within(list).getByRole("radio", { name: "Top" }));
    expect(screen.queryByRole("radiogroup", { name: "3-D camera" })).toBeNull();
    expect(Object.entries(s.store.getState().viewPresets).find(([k]) => k.endsWith("|3d"))?.[1]).toBe("top");
    expect(s.gl.calls["pose3d"]?.mock.calls.length ?? 0).toBe(posed + 1);
    expect(presetMenu(s.fig3d)?.textContent).toBe("Top ▾");
    // still too narrow: folded; as wide as the four need: unfolded, Top on
    resize();
    expect(presetMenu(s.fig3d)).not.toBeNull();
    room.w = 6 * ITEM;
    resize();
    await waitFor(() => expect(presetMenu(s.fig3d)).toBeNull());
    expect(presetButtons(s.fig3d)).toEqual(["Iso", "Along axis", "Side", "Top"]);
    expect(within(s.fig3d).getByRole("button", { name: "Top" }).getAttribute("aria-pressed")).toBe("true");
  });
});

describe("one Design toggle for every view", () => {
  it("on by default, it draws the deck's declared shapes in every view that has them, the 3-D view included, and off removes them from all, sending nothing; the 3-D tile has no toggle of its own", async () => {
    const s = await viewTab();
    // the views open As designed (board R19), where Show's toggle draws the
    // solver's grid; the Design overlay is Show's toggle under As solved
    await chooseDraw(s.user, "As solved");
    const drawn = s.scene.views.filter((v) => v.enabled && s.scene.arrays.authored[v.id] !== undefined);
    expect(drawn.some((v) => v.kind === "3d")).toBe(true);
    expect(drawn.some((v) => v.kind !== "3d")).toBe(true);
    for (const v of drawn) await waitFor(() => expect(s.layersOf(v.id)?.["authored"] ?? null).not.toBeNull());
    expect(within(s.fig3d).queryByRole("button", { name: /Authored|Design/ })).toBeNull();
    expect(document.querySelector('[data-action="view-show-authored3d"]')).toBeNull();
    // Show is a toolbar menu (board R19 part 2); As solved, its toggle is
    // Design
    const design = within(await openShow(s.user)).getByRole("button", { name: "Design" });
    expect(design.getAttribute("title")).toMatch(/in every view, the 3-D view included/);
    const sent = s.mock.requests.length;
    fireEvent.click(design);
    expect(design.getAttribute("aria-pressed")).toBe("false");
    for (const v of drawn) await waitFor(() => expect(s.layersOf(v.id)?.["authored"] ?? null).toBeNull());
    fireEvent.click(design);
    for (const v of drawn) await waitFor(() => expect(s.layersOf(v.id)?.["authored"] ?? null).not.toBeNull());
    expect(s.mock.requests.slice(sent).filter((r) => r.path === "/api/command" || r.path === "/api/job")).toEqual([]);
  });

  it("a layer set that still carries the old 3-D toggle (authored3d off) loads: its extra key is ignored and the 3-D view follows Design", async () => {
    const s = await viewTab();
    // the Design overlay draws under As solved (board R19)
    await chooseDraw(s.user, "As solved");
    const id3d = s.fig3d.getAttribute("data-view")!;
    act(() => s.store.setState({ viewLayers: { authored: true, authored3d: false, paths: true, marks: true } as never }));
    await waitFor(() => expect(s.layersOf(id3d)?.["authored"] ?? null).not.toBeNull());
    act(() => s.store.setState({ viewLayers: { authored: false, authored3d: true, paths: true, marks: true } as never }));
    await waitFor(() => expect(s.layersOf(id3d)?.["authored"] ?? null).toBeNull());
    expect(within(await openShow(s.user)).getByRole("button", { name: "Design" }).getAttribute("aria-pressed")).toBe("false");
  });
});

describe("the stamp, once, in the results pane's tab row (board R19 part 2: above Pick ion)", () => {
  const chipIn = (text: string) => screen.getAllByText(text);

  it("a deck: the engine's label and tooltip at the tab row's right end, in no tile header", async () => {
    const s = await viewTab();
    const scene = (recordedFixtures["view_scene"]?.response as { result: { stamp_label: StampLabel; views: ViewInfo[]; draw: { default: string; stamp_labels: Record<string, StampLabel> } } }).result;
    // the stamp of the Draw in force (board R19): the views open As
    // designed, the declared shapes (SCHEMATIC); As solved, the solved grid
    // (the scene's own stamp label)
    expect(scene.draw.default).toBe("as_designed");
    const label = scene.draw.stamp_labels["as_designed"]!;
    expect([label.stamp, label.text]).toEqual(["SCHEMATIC", "Metal: declared shapes · not the solved grid"]);
    expect(scene.draw.stamp_labels["as_solved"]).toEqual(scene.stamp_label);
    expect(scene.stamp_label.text).toMatch(/^Metal: solved grid · h /);
    const chips = chipIn(label.text);
    expect(chips).toHaveLength(1);
    const chip = chips[0]!;
    expect([chip.getAttribute("title"), chip.getAttribute("data-stamp")]).toEqual([label.title, label.stamp]);
    const row = chip.closest(".pane-tab-row")!;
    expect(row.lastElementChild).toBe(chip);
    expect(row.querySelector('[role="tablist"][aria-label="Views and results"]')).not.toBeNull();
    for (const cap of Array.from(document.querySelectorAll("figure.view-tile figcaption"))) {
      expect(cap.querySelector("[data-stamp]")).toBeNull();
      expect(cap.textContent).not.toMatch(/SOLVER-DERIVED|PREVIEW|Metal:/);
    }
    // the status line names the same metal as the chip, in the same words
    // (the declared shapes, never the solved grid), and never the raw stamp
    const status = () => document.querySelector(".view-status")?.textContent ?? "";
    await waitFor(() => expect(status()).toContain(label.text));
    expect(status()).not.toContain(scene.stamp_label.text);
    expect(status()).not.toContain(label.stamp);
    // As solved: the solved grid's label and tooltip in the same place, once,
    // and the status line says it in the same words, never the raw stamp
    await chooseDraw(s.user, "As solved");
    const solved = await waitFor(() => chipIn(scene.stamp_label.text));
    expect(solved).toHaveLength(1);
    expect([solved[0]!.getAttribute("title"), solved[0]!.getAttribute("data-stamp")]).toEqual([scene.stamp_label.title, scene.stamp_label.stamp]);
    expect(solved[0]!.closest(".pane-tab-row")?.lastElementChild).toBe(solved[0]);
    expect(screen.queryByText(label.text)).toBeNull();
    expect(status()).toContain(scene.stamp_label.text);
    expect(status()).not.toContain(label.text);
    expect(status()).not.toContain(scene.stamp_label.stamp);
  });

  it("a whole assembly: its stages' stamps in the engine's words, once", async () => {
    const mixed = stateOf("assembly_load_mixed");
    const result = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
    const scene = result("view_scene_assembly_mixed");
    expect((scene["stamp_label"] as StampLabel).text).toBe("Metal: before solving, 2 stages");
    // the whole assembly draws As designed by default (board R23 Q1): the
    // engine's words for the declared shapes of every stage
    const label = (scene["draw"] as { stamp_labels: Record<string, StampLabel> }).stamp_labels["as_designed"]!;
    expect(label.text).toBe("Metal: declared shapes · not the solved grid");
    const extra = [
      okFixture("assembly.show", {}, result("assembly_show_loaded")),
      okFixture("assembly.seams", {}, result("assembly_seams_unsolved")),
      okFixture("view.scene", { subject: "assembly" }, scene),
      okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly_none")),
    ];
    await setup({ mockOptions: { state: mixed }, extra, ready: () => screen.findByText(label.text) });
    const chips = chipIn(label.text);
    expect(chips).toHaveLength(1);
    // the stamp keeps the not-solved banner in its tooltip
    expect(chips[0]!.getAttribute("title")).toBe(`${label.title} ${String(scene["banner"])}`);
    expect(chips[0]!.closest("figcaption")).toBeNull();
    expect(document.querySelector("figure.view-tile figcaption [data-stamp]")).toBeNull();
  });
});
