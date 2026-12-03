// T9 (the View tab): every state renders the engine's text; theme, layer
// and stretch changes send no request; the drive colors are the engine's in
// each theme, with no set to choose in Preferences; the stretch badge reads
// the ratio.
// On the mock transport with the recorded toy-deck fixtures; jsdom has no
// WebGL, so these read what the tab says, not what the canvas draws.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { Envelope } from "../protocol/types";
import { viewPalette } from "../viewport/palette";
import type { DriveDimension, DriveGroup, SceneMeta } from "../viewport/sceneTypes";
import { NO_DECK, READING } from "../viewport/status";
import { metalLookOf, metalOpacityOf } from "../state/pathLook";
import appCss from "../styles/app.css?raw";
import { chooseAppMenu, chooseDraw, einzelState, okFixture, openShow, setup, switchLightToDark } from "./helpers";

interface EngineView {
  id: string;
  label: string;
  kind: string;
  enabled: boolean;
  reason: string | null;
  note: string;
  stamp: string;
}
type SceneResult = Record<string, unknown> & { views: EngineView[]; notes: string[]; field_key: string; pitch_mm: number; stamp: string };

const scene = (recordedFixtures["view_scene"]?.response as { result: SceneResult }).result;
const primary = scene.views.find((v) => v.enabled && v.kind !== "3d") as EngineView;
// The field layer the View draws after a solve (the menu's defaults): a
// drawn 2-D view's caption is view.field's note for it.
const fieldNotes = (recordedFixtures["view_field"]?.response as { result: { views: Record<string, { note?: string }> } }).result.views;

// The Metal menu's Draw the engine sends (board R19) and the declared metal
// the views draw As designed.
type StampWords = { stamp: string; text: string; title: string };
const sceneDraw = scene["draw"] as { default: string; stamp_labels: Record<string, StampWords>; overlay: Record<string, { label: string }> };
const sceneDeclared = scene["declared"] as { mesh3d: { note: string }; views: Record<string, { note?: string }> };

const figure = (v: EngineView) => screen.findByRole("figure", { name: `${v.label} view` });

// The views drawn on the recorded scene.
async function drawn(extra: Fixture[] = []) {
  const ctx = await setup({ extra });
  await figure(primary);
  return ctx;
}

// Each 2-D view's plot is 400 by 400 CSS pixels (jsdom lays nothing out).
function plotsOf400() {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const w = this.classList.contains("view-plot") ? 400 : 0;
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
  });
}

describe("the View tab renders the engine's text in every state", () => {
  it("drawn: each view's label and note; the disabled view's reason; the status; the stamp once in the Show row; the Design overlay's one toggle and reason", async () => {
    const { user } = await drawn();
    // the views open on the engine's default Draw, As designed (board R19):
    // its stamp label, and each view's note the declared metal's where the
    // field layer gives none (the 3-D view: the declared bodies')
    expect(sceneDraw.default).toBe("as_designed");
    const label = sceneDraw.stamp_labels["as_designed"]!;
    const noteOf = (v: EngineView) => (v.kind === "3d" ? sceneDeclared.mesh3d.note : (fieldNotes[v.id]?.note ?? sceneDeclared.views[v.id]?.note ?? v.note));
    for (const v of scene.views) {
      const fig = await figure(v);
      if (!v.enabled) {
        expect(within(fig).getByText(v.reason ?? "")).toBeTruthy();
        continue;
      }
      expect(await within(fig).findByText(noteOf(v))).toBeTruthy();
      expect(fig.querySelector("figcaption")?.textContent).not.toContain(label.text);
    }
    const status = document.querySelector(".view-status")?.textContent ?? "";
    expect(status).toContain(`field key ${scene.field_key}`);
    expect(status).toContain(scene.notes[0]);
    // the engine's stamp label, once, with its tooltip
    const stamps = screen.getAllByText(label.text);
    expect(stamps.length).toBe(1);
    expect(stamps[0]!.getAttribute("title")).toBe(label.title);
    // As designed, Show's toggle is the other drawing's outline, in the
    // engine's words (the solver's grid), off by default
    const solvedGrid = within(await openShow(user)).getByRole("button", { name: sceneDraw.overlay["as_designed"]!.label });
    expect(solvedGrid.getAttribute("aria-pressed")).toBe("false");
    expect(within(await openShow(user)).queryByRole("button", { name: "Design" })).toBeNull();
    // As solved, the engine sends the lens's outlines: one Design toggle,
    // on, for every view; the end-on view says, in the engine's words, why
    // it draws none (Show is a toolbar menu: board R19 part 2)
    await chooseDraw(user, "As solved");
    // the solved metal's notes, where the field layer gives none, and its
    // stamp label once
    for (const v of scene.views.filter((x) => x.enabled)) expect(await within(await figure(v)).findByText(fieldNotes[v.id]?.note ?? v.note)).toBeTruthy();
    const solvedLabel = sceneDraw.stamp_labels["as_solved"]!;
    expect(screen.getAllByText(solvedLabel.text).map((el) => el.getAttribute("title"))).toEqual([solvedLabel.title]);
    const design = within(await openShow(user)).getByRole("button", { name: sceneDraw.overlay["as_solved"]!.label });
    expect(sceneDraw.overlay["as_solved"]!.label).toBe("Design");
    expect(design.getAttribute("aria-disabled")).toBeNull();
    expect(design.getAttribute("aria-pressed")).toBe("true");
    expect(screen.queryByRole("button", { name: /Authored/ })).toBeNull();
    const views = (scene["authored"] as { views: Record<string, { reason?: string }> }).views;
    const endOn = scene.views.find((v) => v.kind === "end-on") as EngineView;
    const why = views[endOn.id]?.reason ?? "";
    expect(why).not.toBe("");
    expect((await figure(endOn)).textContent).toContain(`Design: ${why}`);
  });

  it("no deck: says so, and asks the engine for nothing", async () => {
    const state = { ...einzelState, deck: null, capabilities: null, runs: [], active: null };
    const mock = createMockTransport({ state });
    await setup({ mock, ready: () => screen.findByText(NO_DECK) });
    expect(mock.requests.some((r) => (r.body as { name?: string } | undefined)?.name === "view.scene")).toBe(false);
  });

  it("loading: says the scene is being read until the engine answers", async () => {
    const mock = createMockTransport();
    const answer = mock.command.bind(mock);
    let release: () => void = () => undefined;
    mock.command = (name, args) =>
      name === "view.scene" ? new Promise<Envelope>((resolve) => (release = () => resolve(answer(name, args)))) : answer(name, args);
    await setup({ mock, ready: () => screen.findByText(READING) });
    act(() => release());
    await figure(primary);
    expect(screen.queryByText(READING)).toBeNull();
  });

  it("preview: the engine's banner and its PREVIEW stamp label in the Show row", async () => {
    const banner = "Preview drawn at 1 mm per grid unit; the solve uses 0.5 mm.";
    const views = scene.views.map((v) => ({ ...v, stamp: "PREVIEW" }));
    const label = { stamp: "PREVIEW", text: "Metal: before solving · h 1 mm", title: "the engine's words on the preview" };
    // the engine's Draw on a preview (board R19): As designed its SCHEMATIC
    // label naming the pre-solve raster, As solved the PREVIEW label
    const designed = { ...sceneDraw.stamp_labels["as_designed"]!, title: "the engine's words on the declared shapes before a solve" };
    const draw = { ...sceneDraw, stamp_labels: { as_designed: designed, as_solved: label } };
    const { user } = await drawn([okFixture("view.scene", {}, { ...scene, source: "preview", stamp: "PREVIEW", stamp_label: label, pitch_mm: 1, banner, views, draw })]);
    // the banner's own text, beside its × (an informational note)
    const bannerText = () => document.querySelector('[data-banner="preview"] .view-banner-text')?.textContent;
    expect(bannerText()).toBe(banner);
    // the stamp keeps the preview's banner in its tooltip (board R23 Q12)
    const schematic = screen.getByText(designed.text);
    expect([schematic.getAttribute("data-stamp"), schematic.getAttribute("title")]).toEqual(["SCHEMATIC", `${designed.title} ${banner}`]);
    await chooseDraw(user, "As solved");
    const chip = await screen.findByText(label.text);
    expect([chip.getAttribute("data-stamp"), chip.getAttribute("title")]).toEqual(["PREVIEW", `${label.title} ${banner}`]);
    expect(bannerText()).toBe(banner);
    expect((await figure(primary)).textContent).not.toContain("PREVIEW");
  });

  it("refused: the engine's reason, word for word", async () => {
    const message = "view.scene: route 'unwired' (coords 'xyz'): no builder makes this deck, so there is no label array to draw";
    const refusal: Fixture = {
      request: { method: "POST", path: "/api/command", body: { name: "view.scene", args: {} } },
      response: { ok: false, kind: "refused", command: "view.scene", message },
    };
    await setup({ extra: [refusal], ready: () => screen.findByText(message) });
    expect(document.querySelector(".view-message")?.getAttribute("data-tone")).toBe("refused");
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });
});

describe("Capture", () => {
  // The ids of the views on screen, in order.
  const onScreen = () => Array.from(document.querySelectorAll<HTMLElement>("figure.view-tile")).map((f) => f.dataset["view"] ?? "");
  const capture = () => screen.getByRole("button", { name: "Capture" });

  it("sends the views on screen with the field layer and palettes they draw, puts the engine's note on the status line and downloads the file it wrote", async () => {
    const path = "<outputs>/figures/view_capture.png";
    const note = "The same data drawn by the core's static renderer. Drawn: views: z–r section. Not drawn: 3-D: the static renderer draws sections and projections, not the 3-D view.";
    const menu = scene["field_layer"] as { defaults: Record<string, unknown> };
    const d = menu.defaults;
    const views = scene.views.map((v) => v.id);
    // the metal as the views draw it (board R19): the Draw, the fill's
    // opacity and the Colors choice in force, each the default here; the
    // neutral and picks are left out at their defaults (board R22)
    const colorsDefault = (scene["electrode_colors"] as { default: string }).default;
    const args = {
      draw: sceneDraw.default,
      opacity: metalOpacityOf(metalLookOf(undefined)),
      colors: colorsDefault,
      views,
      paths: true,
      scheme: "ion_gym",
      path_palette: "same",
      text_scale: 1,
      theme: "light",
      field_layer: { quantity: d["quantity"], drive: d["drive"], range: d["range"], lines: d["lines"], contours: d["contours"], shading: d["shading"] },
    };
    const { mock, user } = await drawn([okFixture("view.capture", args, { path, note, replaced: false })]);
    expect(onScreen()).toEqual(views);
    expect(capture().getAttribute("aria-disabled")).toBeNull();
    await user.click(capture());
    await waitFor(() => expect(mock.requests.some((r) => r.method === "GET" && r.path.startsWith("/api/download/mock-"))).toBe(true));
    expect(mock.requests.filter((r) => (r.body as { name?: string } | undefined)?.name === "view.capture").map((r) => (r.body as { args: unknown }).args)).toEqual([args]);
    expect(mock.requests.find((r) => r.method === "POST" && r.path === "/api/download")?.body).toEqual({ path });
    expect(document.querySelector(".status-outcome .outcome-text")?.textContent).toBe(note);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("is disabled with the reason when nothing is drawn", async () => {
    const state = { ...einzelState, deck: null, capabilities: null, runs: [], active: null };
    await setup({ mock: createMockTransport({ state }), ready: () => screen.findByText(NO_DECK) });
    expect(capture().getAttribute("aria-disabled")).toBe("true");
    expect(capture().getAttribute("title")).toBe("nothing is drawn");
  });
});

describe("the paths' states render the engine's text", () => {
  const paths = (recordedFixtures["view_paths"]?.response as { result: Record<string, unknown> }).result;

  it("paths hidden: a run flown on another geometry is not drawn, and the banner gives the engine's reason", async () => {
    const reason = `run '${String(paths["run"])}' flew in another geometry: its deck's solved-field key 77b0e4c9 differs from the loaded deck's ${String(paths["field_key"])}`;
    const hidden = { run: paths["run"], geometry_key: "77b0e4c9", field_key: paths["field_key"], drawable: false, reason, n_paths: 3, units: paths["units"] };
    const { user } = await drawn([okFixture("view.paths", {}, hidden)]);
    await waitFor(() => expect(document.querySelector('[data-banner="paths"] .view-banner-text')?.textContent).toBe(`Paths not drawn: ${reason}`));
    expect(document.querySelector(".view-status")?.textContent).toContain("Paths hidden");
    expect(within(await openShow(user)).getByRole("button", { name: "Paths" }).getAttribute("title")).toBe(reason);
  });

  it("flying: the status line says the live paths draw as the ions finish, over the last run dimmed, until the run lands (no banner)", async () => {
    const { mock, user } = await drawn();
    await waitFor(() => expect(document.querySelector(".view-status")?.textContent).toContain("Run"));
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    await waitFor(() => expect(document.querySelector(".view-status")?.textContent).toContain("fly.run is running; its live paths draw as the ions finish"));
    expect(document.querySelector(".view-status")?.textContent).toContain("the last run dimmed");
    expect(document.querySelector('[data-banner="flying"]')).toBeNull();
    act(() => mock.finishJob());
    await waitFor(() => expect(document.querySelector(".view-status")?.textContent).not.toContain("fly.run is running"));
  });

  it("no run: Paths is disabled with the engine's reason (the state's active_why), and no paths are asked for", async () => {
    const why = "no run is stored";
    const mock = createMockTransport({ state: { ...einzelState, runs: [], active: null, active_why: why } });
    const { user } = await setup({ mock });
    await figure(primary);
    const button = within(await openShow(user)).getByRole("button", { name: "Paths" });
    expect(button.getAttribute("aria-disabled")).toBe("true");
    expect(button.getAttribute("title")).toBe(why);
    expect(mock.requests.some((r) => (r.body as { name?: string } | undefined)?.name === "view.paths")).toBe(false);
  });
});

describe("maximize", () => {
  it("M maximizes the focused view, Escape restores; a text field takes the key instead", async () => {
    const { user } = await drawn();
    const tiles = () => document.querySelectorAll(".view-tile").length;
    expect(tiles()).toBe(scene.views.length);
    await user.click(within(await openShow(user)).getByLabelText("Fixed grid spacing in mm"));
    await user.keyboard("m");
    expect(tiles()).toBe(scene.views.length);
    within(await figure(primary)).getByRole("group").focus();
    await user.keyboard("m");
    expect(tiles()).toBe(1);
    expect(document.querySelector(".side-col")).toBeNull();
    expect(document.querySelector(".view-max-note")?.textContent).toBe(`${primary.label} maximized · M or Esc restores`);
    expect(screen.getByRole("button", { name: "Restore the views (M or Esc)" }).getAttribute("aria-pressed")).toBe("true");
    await user.keyboard("{Escape}");
    expect(tiles()).toBe(scene.views.length);
    expect(document.querySelector(".side-col")).not.toBeNull();
    expect(document.querySelector(".view-max-note")).toBeNull();
  });
});

describe("the cursor over the View's plots", () => {
  // The declarations of the rules whose selector list names `selector`
  // exactly (comments removed). jsdom computes no cursor, so the style
  // sheet's rules are read, and the plots' place under .viewport checked.
  const ruleOf = (selector: string) => {
    const css = appCss.replace(/\/\*[\s\S]*?\*\//g, "");
    const bodies = Array.from(css.matchAll(/([^{}]+)\{([^}]*)\}/g))
      .filter((m) => m[1]!.split(",").some((s) => s.trim() === selector))
      .map((m) => m[2]!.trim());
    if (bodies.length === 0) throw new Error(`app.css has no rule "${selector}"`);
    return bodies.join("\n");
  };
  const at = (selector: string) => appCss.indexOf(`${selector} {`);

  it("is a crosshair over every 2-D and 3-D plot of the View, grabbing while the button is held; the zoom box's crosshair still wins while Z is held", async () => {
    await drawn();
    const plots = Array.from(document.querySelectorAll<HTMLElement>(".view-plot"));
    expect(plots.map((p) => p.closest("figure.view-tile")?.getAttribute("data-view")).sort()).toEqual(scene.views.filter((v) => v.enabled).map((v) => v.id).sort());
    expect(plots.some((p) => p.classList.contains("view-plot-3d"))).toBe(true);
    for (const p of plots) expect(p.closest(".viewport")).not.toBeNull();
    expect(ruleOf(".viewport .view-plot")).toBe("cursor: crosshair;");
    expect(ruleOf(".viewport .view-plot:active")).toBe("cursor: grabbing;");
    // the result maps' plots (.view-plot outside .viewport) keep the hand
    expect(ruleOf(".view-plot")).toContain("cursor: grab;");
    // equal specificity: the drag's rule comes after the crosshair, and Z's
    // box after both
    expect(at(".viewport .view-plot:active")).toBeGreaterThan(at(".viewport .view-plot"));
    expect(at(".view-stage[data-zoom-box] .view-plot")).toBeGreaterThan(at(".viewport .view-plot:active"));
  });
});

describe("V in one view", () => {
  // The view whose plot has the focus, by its figure's view id.
  const focusedView = () => (document.activeElement as HTMLElement | null)?.closest("figure.view-tile")?.getAttribute("data-view") ?? null;
  const drawnViews = scene.views.filter((v) => v.enabled);
  // The ids V reaches from `from`, n steps forward, as steppedView orders them.
  const ahead = (from: string, n: number) => {
    const out: string[] = [];
    let at = from;
    for (let k = 0; k < n; k++) {
      const i = scene.views.findIndex((v) => v.id === at);
      let j = i;
      do j = (j + 1) % scene.views.length;
      while (!scene.views[j]!.enabled);
      at = scene.views[j]!.id;
      out.push(at);
    }
    return out;
  };

  it("in the Single layout, each V steps the view and the focus follows to the new view's plot, so V keeps cycling and wraps", async () => {
    expect(drawnViews.length).toBeGreaterThanOrEqual(2);
    const { store, user } = await drawn();
    act(() => store.getState().setViewLayout("single"));
    await waitFor(() => expect(document.querySelectorAll(".view-tile")).toHaveLength(1));
    const plot = (id: string) => document.querySelector<HTMLElement>(`figure.view-tile[data-view="${id}"] .view-plot`);
    plot(primary.id)!.focus();
    const want = ahead(primary.id, drawnViews.length + 1);
    for (const id of want) {
      await user.keyboard("v");
      await waitFor(() => expect(document.querySelector("figure.view-tile")?.getAttribute("data-view")).toBe(id));
      expect(focusedView()).toBe(id);
    }
    // the last step wrapped back past the first drawn view
    expect(want.at(-1)).toBe(ahead(primary.id, 1)[0]);
    // Shift+V steps back, the focus following
    await user.keyboard("{Shift>}V{/Shift}");
    await waitFor(() => expect(document.querySelector("figure.view-tile")?.getAttribute("data-view")).toBe(primary.id));
    expect(focusedView()).toBe(primary.id);
  });

  it("a maximized view: V maximizes the next and the focus follows to it", async () => {
    const { user } = await drawn();
    within(await figure(primary)).getByRole("group").focus();
    await user.keyboard("m");
    expect(document.querySelectorAll(".view-tile")).toHaveLength(1);
    const [next, after] = ahead(primary.id, 2) as [string, string];
    await user.keyboard("v");
    await waitFor(() => expect(document.querySelector("figure.view-tile")?.getAttribute("data-view")).toBe(next));
    expect(focusedView()).toBe(next);
    await user.keyboard("v");
    await waitFor(() => expect(document.querySelector("figure.view-tile")?.getAttribute("data-view")).toBe(after));
    expect(focusedView()).toBe(after);
    expect(document.querySelectorAll(".view-tile")).toHaveLength(1);
  });
});

describe("display changes", () => {
  it("theme, layer and stretch changes send no request", async () => {
    const { mock, user } = await drawn();
    await waitFor(() => expect(document.querySelector(".view-status")?.textContent).toContain("Run"));
    const sent = mock.requests.length;
    await switchLightToDark(user);
    const show = await openShow(user);
    await user.click(within(show).getByRole("button", { name: "Bounds" }));
    await user.click(within(show).getByRole("button", { name: "Paths" }));
    await user.click(within(show).getByRole("button", { name: "Stretch" }));
    await user.click(within(show).getByRole("button", { name: "Fit" }));
    await user.click(within(show).getByRole("button", { name: "Bounds" }));
    await user.click(within(show).getByRole("button", { name: "Stretch" }));
    expect(mock.requests.slice(sent)).toEqual([]);
    expect(screen.getByRole("figure", { name: `${primary.label} view` })).toBeTruthy();
  });

  it("the drive colors are the engine's in each theme, a theme switch sends no request, and Preferences offers no drive color set", async () => {
    // the recorded toy RF ring stack's scene: RF groups, a four-phase wave
    // and a DC ladder, every group's color in each mode; every Colors choice
    // fills (board R20): the group's color fills its swatch in the legend
    // and its electrodes in the views, the edge in the axis ink (an
    // electrode in two or more groups: their colors alternating on it)
    const rf = (recordedFixtures["view_scene_rf"]?.response as { result: SceneMeta }).result;
    const dim = rf.drives.dimensions.find((d) => d.id === rf.drives.default) as DriveDimension;
    const { mock, user } = await setup({ extra: [okFixture("view.scene", {}, rf)] });
    const fill = (key: string) => document.querySelector(`.view-legend-item[data-group="${key}"] .view-fill-swatch`)?.getAttribute("data-fill");
    await waitFor(() => expect(fill(dim.groups[0]!.key)).toBe(dim.groups[0]!.color.light));
    const sent = mock.requests.length;
    await switchLightToDark(user);
    for (const g of dim.groups) expect(fill(g.key)).toBe(g.color.dark);
    // the canvas fills and edges take the same colors (the palette the views
    // draw with)
    const palette = viewPalette(rf, "dark", dim.id);
    const axis = (rf.colors["axis"] as { dark: string }).dark;
    const driven = rf.electrodes.filter((el) => (el.drives[dim.id] ?? []).length > 0);
    expect(driven.length).toBeGreaterThan(0);
    for (const e of driven) {
      const want = e.drives[dim.id]!.map((k) => (dim.groups.find((x) => x.key === k) as DriveGroup).color.dark);
      expect(palette.fill(e.label)).toBe(want[0]);
      expect(palette.outline(e.label)?.colors).toEqual(want.length > 1 ? want : [axis]);
    }
    expect(mock.requests.slice(sent)).toEqual([]);
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    expect(within(dialog).queryByRole("group", { name: "Drive colors (dark)" })).toBeNull();
  });

  it("each 2-D view zooms on its own: a wheel zoom in one axial view leaves the other axial view's camera as it was", async () => {
    plotsOf400();
    const { store } = await drawn();
    // both sections drawn (the recorded r-z scene draws zr; zy is enabled
    // here so two axial views are on screen)
    const vs = store.getState().viewScene!;
    act(() => store.setState({ viewScene: { ...vs, scene: { ...vs.scene!, views: vs.scene!.views.map((v) => (v.id === "zy" ? { ...v, enabled: true, reason: null } : v)) } } }));
    const zy = await screen.findByRole("figure", { name: `${scene.views.find((v) => v.id === "zy")!.label} view` });
    expect(zy.querySelector(".view-plot")).not.toBeNull();
    const plot = (await figure(primary)).querySelector(".view-plot") as HTMLElement;
    const deck = store.getState().state!.deck!;
    act(() => {
      plot.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, clientX: 200, clientY: 200, bubbles: true, cancelable: true }));
    });
    const cams = store.getState().viewCams;
    expect(Object.keys(cams)).toEqual([`${deck}|${primary.id}`]);
    expect(cams[`${deck}|zy`]).toBeUndefined();
  });

  it("the readout under the pointer goes while the camera moves and comes back where the pointer rests", async () => {
    plotsOf400();
    await drawn();
    const plot = (await figure(primary)).querySelector(".view-plot") as HTMLElement;
    const tip = () => (screen.getByRole("figure", { name: `${primary.label} view` }).querySelector(".view-tip") as HTMLElement | null)?.textContent ?? null;
    // jsdom has no PointerEvent: a mouse event of the pointer's type
    // carries the position
    act(() => {
      plot.dispatchEvent(new MouseEvent("pointermove", { clientX: 200, clientY: 200, buttons: 0, bubbles: true }));
    });
    await waitFor(() => expect(tip()).toMatch(/z −?\d+(\.\d+)?, x −?\d/));
    act(() => {
      plot.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, clientX: 200, clientY: 200, bubbles: true, cancelable: true }));
    });
    expect(tip()).toBeNull();
    // the frame after the camera's last move, at the pointer's place
    await waitFor(() => expect(tip()).not.toBeNull());
  });

  it("the stretch badge reads the ratio of the axial view's scales", async () => {
    plotsOf400();
    const { user } = await drawn();
    const badge = () => screen.getByRole("figure", { name: `${primary.label} view` }).querySelector(".view-scale")?.textContent;
    expect(badge()).toBe("1:1");
    await user.click(within(await openShow(user)).getByRole("button", { name: "Stretch" }));
    // extent 20.5 by 10.5 mm in 400 by 400 px: the vertical axis (the
    // signed x, the default radial choice) drawn 2.0 times larger
    await waitFor(() => expect(badge()).toBe("z:x = 1:2"));
    await user.click(within(await openShow(user)).getByRole("button", { name: "Stretch" }));
    await waitFor(() => expect(badge()).toBe("1:1"));
  });
});
