// The view toolbar's Paths and Metal menus (board R7 Viewport extras), in
// every state the board lists: drawn, no run, other geometry, recoloring,
// channel refused, flying; and how the client draws what they set. On the
// mock transport with the recorded toy-deck fixtures (the r-z lens and its
// run); jsdom has no WebGL, so the drawing is checked on the layers the
// renderer is handed (build.ts), and the menus on what they say and send.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Envelope } from "../protocol/types";
import type { Raw } from "../state/deck";
import { METAL_DEFAULTS, PATH_TOKENS, lineArgsOf, linesFollowChoice, metalLineOpacityOf, metalOpacityOf, pathColorArgsOf, pathLookDefaults, radialArgsOf } from "../state/pathLook";
import { edgesAt, metalFill2d, outlineLayers, pathCasing, pathLayers, stageLayers, stageMeshLayers, type PathDraw } from "../viewport/build";
import { LINE, rgbOf, viewPalette } from "../viewport/palette";
import type { PathsData, RadialMenu } from "../viewport/sceneTypes";
import { RECOLORING } from "../viewport/status";
import { END_MARKS_OFF, WIDTH_NOTE } from "../shell/PathsMenu";
import { resolveArrays, sceneArraysOf, sceneMetaOf, sceneOf } from "../viewport/wire";
import { einzelState, okFixture, requestsTo, setup } from "./helpers";

type Result = Record<string, unknown>;
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const byMass = resultOf("view_paths");
const channel = resultOf("view_paths_channel") as Result & { color_scale: { text: string }; legend_title: string };
const one = resultOf("view_paths_one") as Result & { one_color: { note: string; warning: string } };
const slot = resultOf("view_paths_slot") as Result & { one_color: { note: string } };
const refusal = (recordedFixtures["refusal_view_paths_channel"]?.response as { message: string }).message;
// The Metal button's face names the Draw the views open on (board R19: the
// engine's default, As designed, in its words)
const sceneDraw = resultOf("view_scene")["draw"] as { default: string; choices: { id: string; label: string }[] };
const metalFace = `Metal: ${sceneDraw.choices.find((c) => c.id === sceneDraw.default)!.label}`;
// the 3-D view As designed draws the declared bodies, whose outline note it
// shows under Outline only
const scene3d = ((resultOf("view_scene")["declared"] as { mesh3d: { feature_edges: { note: string } } }).mesh3d).feature_edges;

const status = () => document.querySelector(".view-status")?.textContent ?? "";
const pathsButton = (name: string) => screen.findByRole("button", { name: `Paths: ${name}` });

async function drawn() {
  const ctx = await setup();
  await pathsButton("by mass");
  return ctx;
}

async function openPaths(user: Awaited<ReturnType<typeof setup>>["user"], name = "by mass") {
  await user.click(await pathsButton(name));
  return screen.findByRole("dialog", { name: "Paths" });
}

describe("the Paths menu", () => {
  it("drawn: names the coloring in the engine's words, lists the engine's choices and decimation; style, width, opacity and end marks send no request", async () => {
    const { mock, user } = await drawn();
    const menu = await openPaths(user);
    const choices = within(within(menu).getByRole("radiogroup", { name: "Color by" })).getAllByRole("radio");
    expect(choices.map((c) => c.textContent)).toEqual(["Mass", "Fate", "Recorded channel", "One color"]);
    expect(within(menu).getByRole("radio", { name: "Mass" }).getAttribute("aria-checked")).toBe("true");
    const dec = byMass["decimation"] as { note: string; rule: string };
    expect(menu.querySelector("[data-points]")?.textContent).toBe(dec.note);
    expect(within(menu).getByRole("button", { name: "Help: points" })).toBeTruthy();
    // where Width applies: the views draw 1-pixel paths unless asked wide
    expect(menu.querySelector(".field-pop-foot")?.textContent).toContain(WIDTH_NOTE);
    const sent = mock.requests.length;
    await user.click(within(menu).getByRole("radio", { name: "Both" }));
    await user.click(within(menu).getByRole("button", { name: "Thicker" }));
    expect(within(within(menu).getByRole("group", { name: "Path width" })).getByText("2.0 px")).toBeTruthy();
    await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
    expect(within(within(menu).getByRole("group", { name: "Path opacity" })).getByText("0.4")).toBeTruthy();
    await user.click(within(menu).getByRole("button", { name: "On" }));
    expect(within(menu).getByRole("button", { name: "Off" }).getAttribute("aria-pressed")).toBe("false");
    // Off: the size is kept and shown, its stepper disabled with the reason
    // (board R16_View_small_things, Q2 A); On again, it steps
    const size = within(menu).getByRole("group", { name: "End mark size" });
    await user.click(within(menu).getByRole("button", { name: "Larger end marks" }));
    expect(within(size).getByText("6 px")).toBeTruthy();
    expect(size.getAttribute("aria-disabled")).toBe("true");
    expect(size.getAttribute("title")).toBe(END_MARKS_OFF);
    await user.click(within(menu).getByRole("button", { name: "Off" }));
    expect(size.getAttribute("aria-disabled")).toBeNull();
    await user.click(within(menu).getByRole("button", { name: "Larger end marks" }));
    expect(within(size).getByText("8 px")).toBeTruthy();
    expect(mock.requests.slice(sent)).toEqual([]);
    // Escape closes and gives the focus back to the button
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
    expect(document.activeElement).toBe(await pathsButton("by mass"));
  });

  it("Recorded channel asks view.paths for the first channel the run recorded; the legend takes the engine's title and the status line its range", async () => {
    const { mock, user } = await drawn();
    const menu = await openPaths(user);
    await user.click(within(menu).getByRole("radio", { name: "Recorded channel" }));
    await pathsButton("by speed");
    expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ color_by: "channel", channel: "speed" });
    const ch = within(menu).getByRole("radiogroup", { name: "Channel" });
    expect(within(ch).getAllByRole("radio").map((r) => r.textContent)).toEqual(["Speed (mm/us)", "Kinetic energy (eV)", "|E| total (V/mm)", "Time (us)"]);
    expect(status()).toContain(channel.color_scale.text);
    expect(document.querySelector(".view-legend")?.textContent).toContain(channel.legend_title);
  });

  it("channel refused: the paths stay in their last colors; the refusal shows beside the choice and on the status line", async () => {
    const { store, user } = await drawn();
    act(() => store.getState().setPathLook({ colorBy: "channel", channel: "e_axial" }));
    await pathsButton("by mass (channel refused)");
    expect(status()).toContain(`${refusal} The paths stay by mass.`);
    expect(document.querySelector('[data-banner="paths"]')).toBeNull();
    const menu = await openPaths(user, "by mass (channel refused)");
    const kept = within(menu).getByRole("radio", { name: "e_axial" });
    expect(kept.getAttribute("data-refused")).toBe("");
    expect(menu.querySelector('.paths-note[data-tone="refused"]')?.textContent).toBe(refusal);
  });

  it("One color: picking it asks for the palette's first slot; a custom color asks for that color and shows the engine's contrast and warning", async () => {
    const { mock, user } = await drawn();
    const menu = await openPaths(user);
    await user.click(within(menu).getByRole("radio", { name: "One color" }));
    await pathsButton("one color");
    expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ color_by: "one", slot: 1 });
    expect(within(menu).getByRole("radio", { name: /^Palette slot 1, / }).getAttribute("aria-checked")).toBe("true");
    await waitFor(() => expect(menu.querySelector("[data-one-note]")?.textContent).toBe(slot.one_color.note));
    fireEvent.change(within(menu).getByLabelText("Custom color"), { target: { value: "#7a3fd1" } });
    await waitFor(() => expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ color_by: "one", color: "#7a3fd1" }));
    expect(within(menu).getByRole("radio", { name: /Custom #7a3fd1/ }).getAttribute("aria-checked")).toBe("true");
    await waitFor(() => expect(menu.querySelector("[data-one-note]")?.textContent).toBe(one.one_color.note));
    expect(menu.querySelector("[data-one-note]")?.getAttribute("data-tone")).toBe("warn");
    expect(one.one_color.warning).toContain("under 3:1");
  });

  it("recoloring: the old colors stay drawn and the button and the status say so until view.paths answers", async () => {
    const mock = createMockTransport();
    const answer = mock.command.bind(mock);
    let release: () => void = () => undefined;
    mock.command = (name, args) =>
      name === "view.paths" && (args as { color_by?: string }).color_by === "one" ? new Promise<Envelope>((resolve) => (release = () => resolve(answer(name, args)))) : answer(name, args);
    const { user } = await setup({ mock });
    const menu = await openPaths(user);
    await user.click(within(menu).getByRole("radio", { name: "One color" }));
    await pathsButton("by mass …");
    expect(status()).toContain(RECOLORING);
    expect(document.querySelector(".view-legend")?.textContent).toContain("Paths by mass");
    act(() => release());
    await pathsButton("one color");
    expect(status()).not.toContain(RECOLORING);
  });

  it("no run, and a run flown in another geometry: disabled with the engine's reason, and it does not open", async () => {
    // the state's active_why, in the engine's words (runs.no_active_why)
    const why = "no run is on display (none of the stored runs flew in the loaded deck's geometry)";
    const mock = createMockTransport({ state: { ...einzelState, runs: [], active: null, active_why: why } });
    const { user } = await setup({ mock });
    const none = await pathsButton("—");
    expect(none.getAttribute("aria-disabled")).toBe("true");
    expect(none.getAttribute("title")).toBe(why);
    await user.click(none);
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
    const reason = `run '${String(byMass["run"])}' flew in another geometry: its deck's solved-field key 77b0e4c9 differs from the loaded deck's ${String(byMass["field_key"])}`;
    const hidden = { run: byMass["run"], geometry_key: "77b0e4c9", field_key: byMass["field_key"], drawable: false, reason, n_paths: 3, units: byMass["units"] };
    await setup({ extra: [okFixture("view.paths", {}, hidden)] });
    await waitFor(() => expect(screen.getAllByRole("button", { name: "Paths: —" }).some((b) => b.getAttribute("title") === reason)).toBe(true));
  });

  it("flying: the last run stays drawn and the menu still applies", async () => {
    const { mock, user } = await drawn();
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    await waitFor(() => expect(status()).toContain("fly.run is running"));
    const menu = await openPaths(user);
    await user.click(within(menu).getByRole("radio", { name: "Markers" }));
    expect(within(menu).getByRole("radio", { name: "Markers" }).getAttribute("aria-checked")).toBe("true");
    act(() => mock.finishJob());
  });

  it("the legend lists the end marks' fates only while the end marks are drawn", async () => {
    const { store } = await drawn();
    const marks = byMass["end_marks"] as Record<string, string>;
    const names = byMass["fate_names"] as Record<string, string>;
    const [fate, shape] = Object.entries(marks)[0]!;
    const mark = `${shape === "cross" ? "×" : "●"} ${names[fate]}`;
    const legend = () => document.querySelector(".view-legend")?.textContent ?? "";
    await waitFor(() => expect(legend()).toContain(mark));
    act(() => store.getState().setPathLook({ ends: false }));
    await waitFor(() => expect(legend()).not.toContain(mark));
    expect(legend()).toContain("Paths by mass");
    act(() => store.getState().setPathLook({ ends: true }));
    await waitFor(() => expect(legend()).toContain(mark));
  });

  it("Reset goes back to the theme's defaults and draws the paths by mass again (the answer held, no request)", async () => {
    const { mock, store, user } = await drawn();
    act(() => store.getState().setPathLook({ colorBy: "one", slot: 1, width: 3, style: "both", ends: false }));
    const menu = await openPaths(user, "one color");
    const sent = requestsTo(mock, "view.paths").length;
    await user.click(within(menu).getByRole("button", { name: "Reset" }));
    await pathsButton("by mass");
    expect(requestsTo(mock, "view.paths").length).toBe(sent);
    expect(document.querySelector(".view-legend")?.textContent).toContain("Paths by mass");
    const look = store.getState().pathLook();
    expect([look.colorBy, look.width, look.style, look.ends, look.opacity]).toEqual(["mass", LINE.path_width, PATH_TOKENS.style_default, true, LINE.trajectory_alpha]);
  });
});

describe("the Paths menu's Radial row (r-z decks)", () => {
  const scene = resultOf("view_scene") as Result & { geometry_id: string; path_radial: RadialMenu };
  const words = scene.path_radial;
  const label = (id: string) => words.choices.find((c) => c.id === id)?.label ?? id;
  // the section's title follows the choice (its section_label: "z–x section"
  // under Signed, "z–r section" under r)
  const axisNames = (title = String(primaryLabel())) => Array.from(screen.getByRole("figure", { name: `${title} view` }).querySelectorAll(".view-axis-name")).map((t) => t.textContent);
  const primaryLabel = () => (scene["views"] as { id: string; label: string }[]).find((v) => v.id === words.view)?.label;

  it("offers the scene's choices, the default checked and nothing sent for it; Distance r asks the scene, the paths and the field again with it, and the section's vertical axis takes the engine's name", async () => {
    // the plots drawn 400 px square, so their axes are drawn
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      const w = this.classList.contains("view-plot") ? 400 : 0;
      return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
    });
    const { mock, user } = await drawn();
    expect(requestsTo(mock, "view.paths").some((a) => "radial" in (a as Raw))).toBe(false);
    const menu = await openPaths(user);
    const row = within(menu).getByRole("radiogroup", { name: words.label });
    expect(within(row).getAllByRole("radio").map((r) => r.textContent)).toEqual(words.choices.map((c) => c.label));
    expect(within(row).getByRole("radio", { name: label(words.default) }).getAttribute("aria-checked")).toBe("true");
    expect(menu.querySelector("[data-radial-note]")?.textContent).toBe(words.help);
    const signedAxis = words.choices.find((c) => c.id === words.default)?.v_axis.name ?? "";
    expect(primaryLabel()).toBe(words.choices.find((c) => c.id === words.default)?.section_label);
    expect(axisNames().some((t) => t?.startsWith(`${signedAxis} `))).toBe(true);
    await user.click(within(row).getByRole("radio", { name: label("r") }));
    await waitFor(() => expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ radial: "r" }));
    expect(requestsTo(mock, "view.scene").at(-1)).toEqual({ radial: "r", have: scene.geometry_id });
    expect(requestsTo(mock, "view.field").at(-1)).toEqual({ radial: "r" });
    expect(within(row).getByRole("radio", { name: label("r") }).getAttribute("aria-checked")).toBe("true");
    const r = words.choices.find((c) => c.id === "r");
    const rAxis = r?.v_axis.name ?? "";
    await waitFor(() => expect(axisNames(r?.section_label).some((t) => t?.startsWith(`${rAxis} `))).toBe(true));
  });

  it("only an r-z scene's menu adds radial to a request, and never at its default", () => {
    const d = pathLookDefaults("#2a78d6");
    expect(radialArgsOf(d, words)).toEqual({});
    expect(radialArgsOf({ ...d, radial: words.default }, words)).toEqual({});
    expect(radialArgsOf({ ...d, radial: "r" }, words)).toEqual({ radial: "r" });
    expect(radialArgsOf({ ...d, radial: "r" }, null)).toEqual({});
  });
});

describe("the toolbar menus close as a menu does (ToolbarMenu: Field, Paths, Metal, Cut)", () => {
  it("a pointer-down outside the Paths menu and its button closes it, one inside does not; Esc closes it and gives the focus to its button; the button toggles it; opening another menu closes it", async () => {
    const { user } = await drawn();
    const button = await pathsButton("by mass");
    let menu = await openPaths(user);
    fireEvent.pointerDown(within(menu).getAllByRole("radio")[0]!);
    expect(screen.queryByRole("dialog", { name: "Paths" })).not.toBeNull();
    fireEvent.pointerDown(document.querySelector(".view-status")!);
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
    expect(button.getAttribute("aria-expanded")).toBe("false");
    // Escape: closed, the focus back on the button
    menu = await openPaths(user);
    within(menu).getAllByRole("radio")[0]!.focus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
    expect(document.activeElement).toBe(button);
    // the button opens it and closes it again
    await user.click(button);
    expect(screen.getByRole("dialog", { name: "Paths" })).toBeTruthy();
    await user.click(button);
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
    // opening the Metal menu from the keyboard (no pointer) closes Paths
    await openPaths(user);
    screen.getByRole("button", { name: metalFace }).focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("dialog", { name: "Metal" })).toBeTruthy();
    expect(screen.queryByRole("dialog", { name: "Paths" })).toBeNull();
  });
});

describe("the Metal menu", () => {
  it("offers the tokens' fills; the Opacity stepper steps Solid into See-through; outline only names the 3-D feature edges; nothing is asked of the engine", async () => {
    const { mock, user } = await drawn();
    const sent = mock.requests.length;
    // the views open on the engine's default Draw, and the face says so
    expect(metalFace).toBe("Metal: As designed");
    await user.click(screen.getByRole("button", { name: metalFace }));
    const menu = await screen.findByRole("dialog", { name: "Metal" });
    expect(Array.from(menu.querySelectorAll(".metal-fill")).map((r) => r.querySelector("strong")?.textContent)).toEqual(PATH_TOKENS.metal.fills.map((f) => f.label));
    const checked = () => menu.querySelector('.metal-fill[aria-checked="true"]')?.getAttribute("data-choice");
    expect(checked()).toBe("solid");
    expect(menu.querySelector(".metal-see-steps")?.getAttribute("aria-disabled")).toBeNull();
    await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
    expect(checked()).toBe("see_through");
    expect(within(within(menu).getByRole("group", { name: "Opacity" })).getByText("0.9")).toBeTruthy();
    const note3d = () => screen.getByRole("figure", { name: "3-D view" }).querySelector(".view-grid-note")?.textContent ?? "";
    expect(note3d()).not.toContain(scene3d.note);
    await user.click(within(menu).getByRole("radio", { name: /^Outline only/ }));
    expect(checked()).toBe("outline");
    expect(screen.getByRole("button", { name: metalFace })).toBeTruthy();
    expect(note3d()).toContain(scene3d.note);
    expect(mock.requests.slice(sent)).toEqual([]);
  });

  it("the Opacity stepper: 1.0 is Solid, a step under it See-through (from the token's default when chosen); off with its reason under Outline only, the value kept; each end disabled and saying so", async () => {
    const { user } = await drawn();
    await user.click(screen.getByRole("button", { name: metalFace }));
    const menu = await screen.findByRole("dialog", { name: "Metal" });
    const name = PATH_TOKENS.metal.opacity.label;
    const group = () => within(menu).getByRole("group", { name });
    const button = (label: string) => within(menu).getByRole("button", { name: label });
    const steps = PATH_TOKENS.metal.opacity.steps;
    const checked = () => menu.querySelector('.metal-fill[aria-checked="true"]')?.getAttribute("data-choice");
    const range = `from ${steps[0]!.toFixed(1)} to ${steps.at(-1)!.toFixed(1)}`;
    // Solid: 1.0, at the top end
    expect(within(group()).getByText("1.0")).toBeTruthy();
    expect(button("More opaque").getAttribute("aria-disabled")).toBe("true");
    expect(button("More opaque").getAttribute("title")).toBe(`${name} is at its largest step; the steps run ${range}`);
    // See-through chosen from Solid starts at the token's default
    await user.click(within(menu).getByRole("radio", { name: /^See-through/ }));
    expect(within(group()).getByText(PATH_TOKENS.metal.opacity.see_through_default.toFixed(1))).toBeTruthy();
    for (let k = 0; k < steps.length; k += 1) await user.click(button("Less opaque"));
    expect(within(group()).getByText(steps[0]!.toFixed(1))).toBeTruthy();
    expect(button("Less opaque").getAttribute("title")).toBe(`${name} is at its smallest step; the steps run ${range}`);
    // stepping up to 1.0 is Solid again
    for (let k = 0; k < steps.length; k += 1) await user.click(button("More opaque"));
    expect(checked()).toBe("solid");
    // Outline only: the stepper off with the token's reason, the value kept
    // (See-through again keeps its last step: 0.9 left by the climb, one
    // step less)
    await user.click(within(menu).getByRole("radio", { name: /^See-through/ }));
    await user.click(button("Less opaque"));
    const kept = steps.at(-3)!.toFixed(1);
    await user.click(within(menu).getByRole("radio", { name: /^Outline only/ }));
    expect(group().getAttribute("aria-disabled")).toBe("true");
    expect(group().getAttribute("title")).toBe(PATH_TOKENS.metal.opacity.outline_why);
    expect(within(group()).getByText(kept)).toBeTruthy();
    await user.click(within(menu).getByRole("radio", { name: /^See-through/ }));
    expect(within(group()).getByText(kept)).toBeTruthy();
  });

  it("Lines: Follow the fill on to start, the stepper greyed at the fill's opacity with the tokens' reason; cleared, the stepper starts where the lines were and applies under every fill; nothing is asked of the engine", async () => {
    const { mock, user } = await drawn();
    const sent = mock.requests.length;
    await user.click(screen.getByRole("button", { name: metalFace }));
    const menu = await screen.findByRole("dialog", { name: "Metal" });
    const L = PATH_TOKENS.metal.lines;
    const follow = () => within(menu).getByRole("checkbox", { name: L.follow.label });
    const group = () => within(menu).getByRole("group", { name: L.label });
    const shown = () => group().querySelector(".num")?.textContent;
    const button = (label: string) => within(menu).getByRole("button", { name: label });
    expect(L.follow.default).toBe(true);
    expect((follow() as HTMLInputElement).checked).toBe(true);
    // following: Solid draws the lines at 1.0, the stepper off with the reason
    expect(shown()).toBe("1.0");
    expect(group().getAttribute("aria-disabled")).toBe("true");
    expect(group().getAttribute("title")).toBe(L.following_why);
    expect(button(L.less).getAttribute("aria-disabled")).toBe("true");
    // See-through: the lines follow its step
    await user.click(within(menu).getByRole("radio", { name: /^See-through/ }));
    expect(shown()).toBe(PATH_TOKENS.metal.opacity.see_through_default.toFixed(1));
    // Outline only: the lines are the whole drawing, at 1.0
    await user.click(within(menu).getByRole("radio", { name: /^Outline only/ }));
    expect(shown()).toBe("1.0");
    // back to See-through, then clear Follow the fill: the stepper is on and
    // starts at the opacity drawn
    await user.click(within(menu).getByRole("radio", { name: /^See-through/ }));
    await user.click(follow());
    expect((follow() as HTMLInputElement).checked).toBe(false);
    expect(group().getAttribute("aria-disabled")).toBeNull();
    expect(shown()).toBe(PATH_TOKENS.metal.opacity.see_through_default.toFixed(1));
    await user.click(button(L.less));
    const fainter = (PATH_TOKENS.metal.opacity.see_through_default - 0.1).toFixed(1);
    expect(shown()).toBe(fainter);
    // its step holds under every fill
    for (const fill of [/^Solid/, /^Outline only/]) {
      await user.click(within(menu).getByRole("radio", { name: fill }));
      expect(shown()).toBe(fainter);
    }
    // following again: the fill's opacity (Outline only: 1.0), the step kept
    await user.click(follow());
    expect(shown()).toBe("1.0");
    await user.click(follow());
    expect(shown()).toBe("1.0");
    expect(mock.requests.slice(sent)).toEqual([]);
  });

  it("the lines' opacity: following, 1 solid, the step see-through, 1 outline only; not following, the Lines step under every fill; Capture is asked for it only off the engine's default", () => {
    const look = (fill: string, linesFollow: boolean) => ({ ...METAL_DEFAULTS, fill, seeThrough: 0.3, linesFollow, lines: 0.6 });
    expect(["solid", "see_through", "outline"].map((f) => metalLineOpacityOf(look(f, true)))).toEqual([1, 0.3, 1]);
    expect(["solid", "see_through", "outline"].map((f) => metalLineOpacityOf(look(f, false)))).toEqual([0.6, 0.6, 0.6]);
    expect(PATH_TOKENS.metal.lines.default).toBe(1);
    expect(lineArgsOf(METAL_DEFAULTS)).toEqual({});
    expect(lineArgsOf(look("see_through", true))).toEqual({ lines: 0.3 });
    expect(lineArgsOf(look("outline", false))).toEqual({ lines: 0.6 });
    expect(lineArgsOf({ ...look("see_through", false), lines: 1 })).toEqual({});
    // clearing Follow the fill keeps the opacity drawn; setting it keeps the step
    expect(linesFollowChoice(look("see_through", true), false)).toEqual({ linesFollow: false, lines: 0.3 });
    expect(linesFollowChoice(look("solid", false), true)).toEqual({ linesFollow: true });
  });

  it("the electrodes' edges are handed to the renderer at the lines' opacity, a deck's and a whole assembly's stages, in 2-D and 3-D; the hovered edge stays opaque", async () => {
    const mock = createMockTransport();
    const env = await mock.command("view.scene", {});
    if (!env.ok) throw new Error(env.message);
    const result = (await resolveArrays(mock, env.result)) as Record<string, unknown>;
    const scene = sceneOf(sceneMetaOf(result), sceneArraysOf(result));
    const section = Object.values(scene.arrays.sections).find((s) => s?.kind === "cells") ?? null;
    const mesh = scene.arrays.mesh3d;
    expect(section).not.toBeNull();
    expect(mesh).not.toBeNull();
    const palette = viewPalette(scene, "light", null);
    const o = outlineLayers(section!.runs, palette.outline, palette.split, null);
    expect(Object.keys(o.layers).length).toBeGreaterThan(0);
    // 1.0 hands the layers as they are (opaque); a step under it sets each one's opacity
    expect(Object.values(edgesAt(o.layers, 1)).map((l) => l.opacity)).toEqual(Object.values(o.layers).map(() => undefined));
    expect(Object.values(edgesAt(o.layers, 0.4)).map((l) => l.opacity)).toEqual(Object.values(o.layers).map(() => 0.4));
    expect(Object.keys(edgesAt(o.layers, 0.4))).toEqual(Object.keys(o.layers));
    // a whole assembly's stages: the edges at the step, the hovered one opaque
    const paint = () => ({ fill: palette.fill, outline: palette.outline });
    const label = section!.runs.labels.data[0]!;
    const staged = stageLayers([section], paint, 1, palette.split, { part: 0, label }, 0.4);
    const edges = Object.entries(staged).filter(([k]) => k.startsWith("stage0:outline:"));
    expect(edges.length).toBeGreaterThan(0);
    for (const [, l] of edges) expect(l?.opacity).toBe(0.4);
    expect(staged["stage0:hovered"]).not.toBeNull();
    expect(staged["stage0:hovered"]?.opacity).toBeUndefined();
    const stages = [{ matrix: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] }] as unknown as Parameters<typeof stageMeshLayers>[1];
    const staged3 = stageMeshLayers([mesh], stages, paint, 1, palette.split, 0.4);
    const edges3 = Object.entries(staged3).filter(([k]) => k.includes(":outline:"));
    expect(edges3.length).toBeGreaterThan(0);
    for (const [, l] of edges3) expect(l?.opacity).toBe(0.4);
    // the fills keep the fill's opacity (Solid: opaque)
    for (const [k, l] of Object.entries(staged3)) if (k.includes(":surface:")) expect(l?.opacity).toBeUndefined();
  });

  it("the fill's opacity: 1 solid, the step see-through, 0 outline only", () => {
    expect(metalOpacityOf({ fill: "solid", seeThrough: 0.2 })).toBe(1);
    expect(metalOpacityOf({ fill: "see_through", seeThrough: 0.2 })).toBe(0.2);
    expect(metalOpacityOf({ fill: "outline", seeThrough: 0.2 })).toBe(0);
  });

  it("paths over filled metal are cased: solid or see-through, a casing in the theme's path_casing ink under every step, in both themes; outline only, none (unless the field is shaded)", async () => {
    const mock = createMockTransport();
    const env = await mock.command("view.scene", {});
    if (!env.ok) throw new Error(env.message);
    const result = (await resolveArrays(mock, env.result)) as Record<string, unknown>;
    const scene = sceneOf(sceneMetaOf(result), sceneArraysOf(result));
    const section = Object.values(scene.arrays.sections).find((s) => s?.kind === "cells") ?? null;
    expect(section).not.toBeNull();
    const paths = pathLayers(toyPaths(null), "xy", 2, "dark", 0.6, plain).paths!;
    for (const mode of ["light", "dark"] as const) {
      const palette = viewPalette(scene, mode, null);
      const under = (fill: "solid" | "see_through" | "outline", shaded = false) => {
        const m = metalFill2d(section, palette.metal, metalOpacityOf({ fill, seeThrough: 0.35 }));
        return { m, casing: pathCasing(paths, palette.pathCasing, { shaded, metal: [m.cells, m.fill] }) };
      };
      const solid = under("solid");
      expect(solid.m.cells).not.toBeNull();
      expect(solid.casing).toMatchObject({ type: "lines", width: LINE.path_casing_width, opacity: LINE.path_casing_alpha, dash: null });
      expect(solid.casing!.positions.length).toBe((paths.index.length / 2) * 6);
      expect(Array.from(solid.casing!.colors.subarray(0, 3))).toEqual(rgbOf(scene.colors["path_casing"]![mode]!)!.map(Math.fround));
      const seeThrough = under("see_through");
      expect(seeThrough.m.cells?.opacity).toBe(0.35);
      expect(seeThrough.casing).not.toBeNull();
      const outline = under("outline");
      expect({ cells: outline.m.cells === null, fill: outline.m.fill === null }).toEqual({ cells: true, fill: true });
      expect(outline.casing).toBeNull();
      expect(under("outline", true).casing).not.toBeNull();
    }
  });
});

// Two paths of three and two records in the x-y plane; path 0 hit metal
// (a cross), path 1 left through a bound (a dot).
function toyPaths(values: number[] | null): PathsData {
  const nd = <T,>(data: T, shape: number[]) => ({ data, shape });
  return {
    run: "toy",
    geometry_key: "k",
    field_key: "k",
    drawable: true,
    reason: null,
    n_paths: 2,
    channels: { x: 0, y: 1, z: 2 },
    views: { xy: { h: "x", v: "y" } },
    series_info: [{ key: "100", label: "100 Da", color: { light: "#ff0000", dark: "#00ff00" } }],
    end_marks: { "0": "cross", "3": "dot" },
    arrays: {
      positions: nd(new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 1, 0]), [5, 3]),
      derived: {},
      offsets: nd(new Int32Array([0, 3, 5]), [3]),
      series: nd(new Int16Array([0, 0]), [2]),
      fate: nd(new Int16Array([0, 3]), [2]),
      values: values === null ? null : nd(new Float32Array(values), [values.length]),
    },
  };
}

const plain: PathDraw = { width: 2, style: "lines", ends: true, endSize: 8, vertexColor: null, missing: null };

describe("how the paths are drawn", () => {
  it("width, style and end marks shape the layers the renderer is handed", () => {
    const lines = pathLayers(toyPaths(null), "xy", 2, "light", 0.6, plain);
    expect(lines.paths?.width).toBe(2);
    expect(lines.paths?.index.length).toBe(2 * 3);
    expect(lines.markers).toBeNull();
    expect(lines.crosses?.size).toBe(8);
    expect(lines.dots?.positions.length).toBe(3);
    const markers = pathLayers(toyPaths(null), "xy", 2, "light", 0.6, { ...plain, style: "markers" });
    expect(markers.paths).toBeNull();
    expect(markers.markers?.positions.length).toBe(5 * 3);
    expect(markers.markers?.size).toBe(2 * 0.9 * 2);
    const both = pathLayers(toyPaths(null), "xy", 2, "light", 0.6, { ...plain, style: "both", ends: false });
    expect(both.paths).not.toBeNull();
    expect(both.markers).not.toBeNull();
    expect([both.dots, both.crosses]).toEqual([null, null]);
  });

  it("by a channel, each record takes its value's color on the scale; a record with no value the missing color", () => {
    const draw: PathDraw = { ...plain, vertexColor: (v) => [v, 0, 0], missing: [0, 0, 1] };
    const L = pathLayers(toyPaths([0.1, 0.2, 0.3, Number.NaN, 0.5]), "xy", 2, "light", 1, draw);
    const c = Array.from(L.paths?.colors ?? []).map((x) => Math.round(x * 10) / 10);
    expect(c).toEqual([0.1, 0, 0, 0.2, 0, 0, 0.3, 0, 0, 0, 0, 1, 0.5, 0, 0]);
    // the end mark takes its last record's color
    expect(Array.from(L.crosses?.colors ?? []).map((x) => Math.round(x * 10) / 10)).toEqual([0.3, 0, 0]);
    const noMissing = pathLayers(toyPaths([0.1, 0.2, 0.3, Number.NaN, 0.5]), "xy", 2, "light", 1, { ...draw, missing: null });
    expect(noMissing.paths).toBeNull();
    expect(noMissing.why).toContain("no color for the records with no value");
  });

  it("only the color settings are sent", () => {
    const d = pathLookDefaults("#2a78d6");
    expect(pathColorArgsOf(d, "speed")).toEqual({});
    expect(pathColorArgsOf({ ...d, colorBy: "fate" }, "speed")).toEqual({ color_by: "fate" });
    expect(pathColorArgsOf({ ...d, colorBy: "channel" }, "speed")).toEqual({ color_by: "channel", channel: "speed" });
    expect(pathColorArgsOf({ ...d, colorBy: "channel", channel: "t" }, "speed")).toEqual({ color_by: "channel", channel: "t" });
    expect(pathColorArgsOf({ ...d, colorBy: "one", slot: 3 }, null)).toEqual({ color_by: "one", slot: 3 });
    expect(pathColorArgsOf({ ...d, colorBy: "one", slot: null }, null)).toEqual({ color_by: "one", color: "#2a78d6" });
    expect(pathColorArgsOf({ ...d, width: 3, style: "both", opacity: 1, ends: false }, null)).toEqual({});
  });
});
