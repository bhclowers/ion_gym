// Analyze: the sections' forms, the plot defaults round trip, the figure
// tab's lifecycle against a fake Plotly module, the frame skin, the
// statistics after a flight, and the mass pickers.
//
// jsdom cannot render Plotly, so nothing here claims a render: the fake
// module records what the client hands Plotly (the data, the skinned layout,
// the relayout updates, the purge), which is the client's whole part.

import { act, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { decodeValue } from "../protocol/decode";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { ChoiceSources, JobEndEnvelope } from "../protocol/types";
import { frameSkin, withPatch } from "../plot/skin";
import { paletteOf, tokenValues } from "../theme/palettes";
import tokensCss from "../theme/tokens.css?raw";
import { choicesFixture, okFixture, recordedChoices, requestsTo, sectionButton, setup, switchLightToDark } from "./helpers";

const fake = vi.hoisted(() => {
  const calls = {
    newPlot: [] as { el: HTMLElement; data: unknown[]; layout: Record<string, unknown> }[],
    relayout: [] as { el: HTMLElement; update: Record<string, unknown> }[],
    react: [] as { el: HTMLElement; data: unknown[]; layout: Record<string, unknown> }[],
    purge: [] as HTMLElement[],
  };
  const module = {
    newPlot: async (el: HTMLElement, data: unknown[], layout: Record<string, unknown>) => {
      calls.newPlot.push({ el, data, layout });
    },
    relayout: async (el: HTMLElement, update: Record<string, unknown>) => {
      calls.relayout.push({ el, update });
    },
    react: async (el: HTMLElement, data: unknown[], layout: Record<string, unknown>) => {
      calls.react.push({ el, data, layout });
    },
    purge: (el: HTMLElement) => {
      calls.purge.push(el);
    },
  };
  return { calls, module };
});
vi.mock("../plot/plotly", () => ({ loadPlotly: async () => fake.module }));

beforeEach(() => {
  fake.calls.newPlot.length = 0;
  fake.calls.relayout.length = 0;
  fake.calls.react.length = 0;
  fake.calls.purge.length = 0;
});

type Figure = { data: unknown[]; layout: Record<string, unknown> };
const resultOf = (name: string) => (decodeValue(recordedFixtures[name]?.response) as { result: Record<string, unknown> }).result;
// A recorded result as the wire carries it, its array references kept for
// the mock to send (the hot-spot map's arrays travel as frames).
const wireResultOf = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
const plotDefaults = resultOf("analysis_plot_defaults");
const defaultsFigure = plotDefaults["figure"] as Figure;
const light = tokenValues(tokensCss, paletteOf("ion_gym"), "light");
const dark = tokenValues(tokensCss, paletteOf("ion_gym"), "dark");
const byName = (root: ParentNode, n: string) => root.querySelector(`[name="${n}"]`) as HTMLInputElement & HTMLSelectElement;
const selectedText = (s: HTMLSelectElement) => s.selectedOptions[0]?.textContent ?? "";
// A tab of the views-and-results pane (a section tab may share its name).
const paneTab = (name: string) => within(screen.getByRole("tablist", { name: "Views and results" })).getByRole("tab", { name });

async function analyze(section: string, extra: Fixture[] = []) {
  const ctx = await setup({ extra });
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton(section));
  return ctx;
}

describe("the frame skin", () => {
  const FRAME = /^(paper_bgcolor|plot_bgcolor|font\.color|title\.font\.color|legend\.(bgcolor|bordercolor|font\.color)|hoverlabel\.(bgcolor|bordercolor|font\.color)|[xy]axis\d*\.(color|gridcolor|linecolor|zerolinecolor|tickfont\.color|title\.font\.color))$/;

  it("colors only the frame, from the light and the dark tokens", () => {
    for (const [t, name] of [
      [light, "light"],
      [dark, "dark"],
    ] as const) {
      const patch = frameSkin(defaultsFigure.layout, t);
      expect(Object.keys(patch).filter((k) => !FRAME.test(k)), name).toEqual([]);
      expect(patch["paper_bgcolor"], name).toBe(t["--ig-ui-raised"]);
      expect(patch["font.color"], name).toBe(t["--ig-ui-text"]);
      expect(patch["xaxis.gridcolor"], name).toBe(t["--ig-ui-border"]);
      expect(patch["yaxis.tickfont.color"], name).toBe(t["--ig-ui-muted"]);
    }
    expect(frameSkin(defaultsFigure.layout, light)["paper_bgcolor"]).not.toBe(frameSkin(defaultsFigure.layout, dark)["paper_bgcolor"]);
  });

  it("skins every axis a multi-panel figure declares", () => {
    const thermal = resultOf("analysis_thermal")["figure"] as Figure;
    const patch = frameSkin(thermal.layout, dark);
    for (const ax of ["xaxis", "xaxis6", "yaxis3", "yaxis6"]) expect(patch[`${ax}.gridcolor`], ax).toBe(dark["--ig-ui-border"]);
  });

  it("leaves the data colors and the engine's layout untouched", () => {
    const before = structuredClone(defaultsFigure);
    const skinned = withPatch(defaultsFigure.layout, frameSkin(defaultsFigure.layout, dark));
    expect(defaultsFigure).toEqual(before);
    expect(skinned["colorway"]).toEqual(defaultsFigure.layout["colorway"]);
    expect(skinned["template"]).toEqual(defaultsFigure.layout["template"]);
    expect((skinned["xaxis"] as Record<string, unknown>)["title"]).toEqual({
      ...((defaultsFigure.layout["xaxis"] as Record<string, unknown>)["title"] as object),
      font: { color: dark["--ig-ui-text"] },
    });
    expect(withPatch({ title: "plain" }, { "title.font.color": "#000000" })).toEqual({ title: { text: "plain", font: { color: "#000000" } } });
  });

  it("refuses, by name, a theme missing a token it needs", () => {
    expect(() => frameSkin({}, { ...light, "--ig-ui-raised": "" })).toThrow(/no token --ig-ui-raised/);
  });
});

describe("Plot", () => {
  it("sends x, y and group empty first, then shows and sends what the engine resolved", async () => {
    // x keeps its schema default (t), which the client leaves out; y and
    // the group the engine resolved (on the toy r-z lens, y is x, its axial
    // coordinate) are sent the second time.
    const again = { y: "x", group: "ion" };
    const { user, mock } = await analyze("Plot", [okFixture("analysis.plot", again, plotDefaults)]);
    const builder = screen.getByRole("region", { name: "Plot builder" });
    await waitFor(() => expect(Array.from(byName(builder, "x").options).map((o) => o.value)).toContain("ke_ev"));
    expect(selectedText(byName(builder, "x"))).toBe("t");
    expect(selectedText(byName(builder, "y"))).toBe("default: the axial coordinate");
    expect(selectedText(byName(builder, "group"))).toBe("default: mass, or ion for one mass");
    expect(selectedText(byName(builder, "mode"))).toBe("traj");
    await user.click(within(builder).getByRole("button", { name: "Plot" }));
    expect(requestsTo(mock, "analysis.plot")).toEqual([{}]);
    expect(paneTab("Plot").getAttribute("aria-selected")).toBe("true");
    await waitFor(() => expect(selectedText(byName(builder, "group"))).toBe("ion"));
    expect(byName(builder, "x").value).toBe("t");
    expect(byName(builder, "y").value).toBe("x");
    const note = builder.querySelector("[data-defaults]");
    expect(note?.getAttribute("data-defaults")).toBe("group y");
    expect(note?.textContent).toContain("the run holds 1 recorded mass");
    expect(note?.textContent).toContain(String((plotDefaults["defaults"] as Record<string, string>)["y"]));
    await user.click(within(builder).getByRole("button", { name: "Plot" }));
    expect(requestsTo(mock, "analysis.plot")).toEqual([{}, again]);
    expect(document.querySelector(".ws-column .result")).toBeNull();
  });

  it("shows the masses as tags, all of them when none is chosen", async () => {
    await analyze("Plot");
    const masses = screen.getByRole("group", { name: "Mass" });
    expect(masses.textContent).toContain("All masses (1)");
    expect(within(masses).getByRole("combobox", { name: "Add to mass" })).toBeTruthy();
  });

  it("adds a mass as a tag and sends it; Remove takes it off", async () => {
    const { user, mock } = await analyze("Plot");
    const masses = screen.getByRole("group", { name: "Mass" });
    await user.type(within(masses).getByRole("combobox", { name: "Add to mass" }), "100 Da");
    // the engine's name of the species (deck.choices masses' mode_labels)
    expect(within(masses).getByRole("button", { name: "Remove 100 Da, 1+" })).toBeTruthy();
    await user.click(within(screen.getByRole("region", { name: "Plot builder" })).getByRole("button", { name: "Plot" }));
    expect(requestsTo(mock, "analysis.plot")).toEqual([{ masses: ["100"] }]);
    await user.click(within(masses).getByRole("button", { name: "Remove 100 Da, 1+" }));
    expect(masses.textContent).toContain("All masses (1)");
  });
});

describe("the figure tab", () => {
  it("draws the engine's figure with the frame skinned, re-skins on a theme change, redraws on a new run and purges when it closes", async () => {
    const { user } = await analyze("Plot", [okFixture("analysis.plot", { y: "x", group: "ion" }, plotDefaults)]);
    await user.click(within(screen.getByRole("region", { name: "Plot builder" })).getByRole("button", { name: "Plot" }));
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(1));
    const first = fake.calls.newPlot[0]!;
    // The data goes to Plotly exactly as the engine sent it.
    expect(first.data).toEqual(defaultsFigure.data);
    expect(first.layout["paper_bgcolor"]).toBe(light["--ig-ui-raised"]);
    expect(first.layout["colorway"]).toEqual(defaultsFigure.layout["colorway"]);
    await waitFor(() => expect(document.querySelector("[data-figure-state]")?.getAttribute("data-figure-state")).toBe("drawn"));
    expect(screen.getByRole("img", { name: "x (mm) against t (us)" })).toBe(first.el);

    await switchLightToDark(user);
    await waitFor(() => expect(fake.calls.relayout.length).toBeGreaterThan(0));
    const skin = fake.calls.relayout.at(-1)!;
    expect(skin.el).toBe(first.el);
    expect(skin.update["paper_bgcolor"]).toBe(dark["--ig-ui-raised"]);
    // The data is not touched; the theme's light series show as their dark
    // values through the colorway (R3: dark data colors from the engine's tokens).
    expect(Object.keys(skin.update).some((k) => k.startsWith("data") || k.includes("marker"))).toBe(false);
    expect(skin.update["colorway"]).toEqual(paletteOf("ion_gym").dark);
    expect(fake.calls.react).toHaveLength(0);
    expect(fake.calls.newPlot).toHaveLength(1);

    await user.click(within(screen.getByRole("region", { name: "Plot builder" })).getByRole("button", { name: "Plot" }));
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(2));
    expect(fake.calls.purge).toContain(first.el);
    expect(fake.calls.newPlot[1]!.layout["paper_bgcolor"]).toBe(dark["--ig-ui-raised"]);

    const purged = fake.calls.purge.length;
    await user.click(screen.getByRole("tab", { name: "View" }));
    expect(fake.calls.purge.length).toBe(purged + 1);
  });

  it("draws its text at Plot and view text, never at Text size, and no font under the engine's smallest size", async () => {
    const { user, store } = await analyze("Plot", [okFixture("analysis.plot", { group: "ion" }, plotDefaults)]);
    await user.click(within(screen.getByRole("region", { name: "Plot builder" })).getByRole("button", { name: "Plot" }));
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(1));
    // the engine's own sizes, from its pinned template
    const template = (defaultsFigure.layout["template"] as { layout: Record<string, { font?: { size: number }; tickfont?: { size: number } }> }).layout;
    const tick = template["xaxis"]!.tickfont!.size;
    const legend = template["legend"]!.font!.size;
    expect([tick, legend]).toEqual([10, 9]);
    const drawnTick = (l: Record<string, unknown>) => (l["xaxis"] as { tickfont: { size: number } }).tickfont.size;
    expect(drawnTick(fake.calls.newPlot[0]!.layout)).toBe(tick);
    await waitFor(() => expect(document.querySelector("[data-figure-state]")?.getAttribute("data-figure-state")).toBe("drawn"));
    // Text size scales the interface only: the figure is not re-skinned
    const before = fake.calls.relayout.length;
    act(() => store.getState().setPrefs({ textScale: 150 }));
    expect(fake.calls.relayout.slice(before).filter((r) => "xaxis.tickfont.size" in r.update)).toEqual([]);
    // Plot and view text alone sizes it
    act(() => store.getState().setPrefs({ plotTextScale: 160 }));
    await waitFor(() => expect(fake.calls.relayout.at(-1)?.update["xaxis.tickfont.size"]).toBe(16));
    expect(fake.calls.relayout.at(-1)!.update["legend.font.size"]).toBe(14.4);
    // at 80 % the tick labels (8) and the legend (7.2) are held at 9
    act(() => store.getState().setPrefs({ plotTextScale: 80 }));
    await waitFor(() => expect(fake.calls.relayout.at(-1)?.update["xaxis.tickfont.size"]).toBe(9));
    expect(fake.calls.relayout.at(-1)!.update["legend.font.size"]).toBe(9);
    expect(fake.calls.relayout.at(-1)!.update["xaxis.title.font.size"]).toBe(9.6);
  });

  it("a plot-colors change asks for the drawn plot again in the new scheme and redraws the engine's colors, never switching tabs", async () => {
    const { user, mock, store } = await analyze("Plot");
    const builder = screen.getByRole("region", { name: "Plot builder" });
    await waitFor(() => expect(Array.from(byName(builder, "x").options).map((o) => o.value)).toContain("y"));
    await user.selectOptions(byName(builder, "x"), "x");
    await user.selectOptions(byName(builder, "y"), "y");
    await user.click(within(builder).getByRole("button", { name: "Plot" }));
    expect(requestsTo(mock, "analysis.plot")).toEqual([{ x: "x", y: "y" }]);
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(1));
    // The plot's series take the figure's colorway, the engine's scheme.
    const colorway = (name: string) => (resultOf(name)["figure"] as Figure).layout["colorway"];
    const ionGym = colorway("analysis_plot");
    const deep = colorway("analysis_plot_deep");
    expect(fake.calls.newPlot[0]!.layout["colorway"]).toEqual(ionGym);
    expect(deep).toEqual(paletteOf("deep").light);
    expect(deep).not.toEqual(ionGym);

    // On the Plot tab: the plot is asked for in Deep and redrawn in place.
    act(() => store.getState().setPrefs({ palette: "deep" }));
    await waitFor(() => expect(requestsTo(mock, "analysis.plot")).toEqual([{ x: "x", y: "y" }, { x: "x", y: "y", scheme: "deep" }]));
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(2));
    expect(fake.calls.newPlot[1]!.layout["colorway"]).toEqual(deep);
    expect(paneTab("Plot").getAttribute("aria-selected")).toBe("true");

    // On another tab: the plot is asked for again, and the tab stays.
    await user.click(paneTab("View"));
    act(() => store.getState().setPrefs({ palette: "ion_gym" }));
    await waitFor(() => expect(requestsTo(mock, "analysis.plot")).toHaveLength(3));
    expect(requestsTo(mock, "analysis.plot")[2]).toEqual({ x: "x", y: "y" });
    await waitFor(() => expect(store.getState().pending["plot"]).toBeUndefined());
    expect(paneTab("View").getAttribute("aria-selected")).toBe("true");
    await user.click(paneTab("Plot"));
    await waitFor(() => expect(fake.calls.newPlot.at(-1)!.layout["colorway"]).toEqual(ionGym));
  });

  it("a refused analysis shows the engine's reason in its tab, never a blank plot, and no dialog", async () => {
    const message = "analysis.plot: no stored run; fly the ions first";
    const refused = {
      request: { method: "POST", path: "/api/command", body: { name: "analysis.plot", args: {} } },
      response: { ok: false, kind: "refused", command: "analysis.plot", message },
    };
    const { user } = await analyze("Plot", [refused]);
    await user.click(within(screen.getByRole("region", { name: "Plot builder" })).getByRole("button", { name: "Plot" }));
    const result = await screen.findByRole("region", { name: "Result of analysis.plot" });
    expect(within(result).getByRole("alert").textContent).toContain(message);
    expect(result.querySelector("[data-figure-state]")).toBeNull();
    expect(fake.calls.newPlot).toHaveLength(0);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("a thermal figure and a hot-spot map open in their own tabs, each replacing only its own", async () => {
    const { user, mock } = await analyze("Thermal", [okFixture("analysis.hotspots", { threshold_ev: 1 }, wireResultOf("analysis_hotspots"))]);
    await user.click(screen.getByRole("button", { name: "Assess temperature" }));
    expect(requestsTo(mock, "analysis.thermal")).toEqual([{}]);
    await waitFor(() => expect(fake.calls.newPlot).toHaveLength(1));
    expect(paneTab("Thermal").getAttribute("aria-selected")).toBe("true");
    expect(screen.getByText(/Last assessed: 100 Da, 1\+ \(the run's only mass\)/)).toBeTruthy();
    await user.click(sectionButton("Hotspots"));
    const hot = screen.getByRole("region", { name: "Hot spots" });
    await user.type(byName(hot, "threshold_ev"), "1");
    await user.click(within(hot).getByRole("button", { name: "Map hot spots" }));
    expect(requestsTo(mock, "analysis.hotspots")).toEqual([{ threshold_ev: 1 }]);
    // the map is drawn by the View's renderer, not Plotly
    expect(await screen.findByRole("figure", { name: "Hot-spot map" })).toBeTruthy();
    expect(fake.calls.newPlot).toHaveLength(1);
    await user.click(paneTab("Thermal"));
    expect(screen.getByRole("region", { name: "Result of analysis.thermal" })).toBeTruthy();
  });
});

describe("statistics after a flight", () => {
  const flown = recordedFixtures["fly_run"]?.final as JobEndEnvelope;

  it("a done flight runs analysis.stats and fills the Stats tab without switching to it", async () => {
    const { user, mock } = await setup();
    act(() => mock.push({ event: "job_end", data: flown }));
    await waitFor(() => expect(requestsTo(mock, "analysis.stats")).toEqual([{}]));
    expect(screen.getByRole("tab", { name: "View" }).getAttribute("aria-selected")).toBe("true");
    await user.click(paneTab("Stats"));
    const byMass = await screen.findByRole("table", { name: "By mass" });
    expect(byMass.textContent).toContain("100");
    expect(document.querySelector('[data-tile="Transmission"]')?.textContent).toContain("3 of 3 ions");
  });

  it("a flight that did not end done does not", async () => {
    const { mock } = await setup();
    act(() => mock.push({ event: "job_end", data: { ...flown, job: { ...flown.job, status: "stopped", stop_reason: "stop requested" } } }));
    await new Promise((r) => setTimeout(r, 20));
    expect(requestsTo(mock, "analysis.stats")).toEqual([]);
  });

  it("the Stats section computes them on demand", async () => {
    const { user } = await analyze("Stats");
    await user.click(screen.getByRole("button", { name: "Compute statistics" }));
    expect(paneTab("Stats").getAttribute("aria-selected")).toBe("true");
    // The board's tiles and tables, every value the engine's with its unit.
    const transmission = (await screen.findByText("Transmission")).closest("[data-tile]") as HTMLElement;
    // The engine declares transmission's display form: a percent.
    expect(transmission.querySelector(".stat-value")?.textContent).toBe("100 %");
    expect(transmission.textContent).toContain("3 of 3 ions");
    expect(screen.getByRole("table", { name: "By mass" }).textContent).toContain("TOF mean (us)");
    expect(screen.getByRole("table", { name: "Where the ions ended" }).textContent).toContain("bounding plane");
  });
});

// Two masses at charge 2+, named as deck.choices names them in each mode.
const TWO_MASSES: ChoiceSources[string] = {
  values: ["120", "240"],
  why: null,
  counts: [60, 40],
  mode_labels: { mass: ["120 Da, 2+", "240 Da, 2+"], "m/z": ["m/z 60 (2+)", "m/z 120 (2+)"] },
};

describe("the mass pickers", () => {
  const withMasses = (masses: ChoiceSources[string]) => choicesFixture({ ...recordedChoices, masses });

  it("with one mass, say so in plain text", async () => {
    await analyze("Thermal");
    const thermal = screen.getByRole("region", { name: "Thermal assessment" });
    expect(thermal.querySelector('[data-mass-state="one"]')?.textContent).toBe("100 Da, 1+ the only mass in this run");
    expect(within(thermal).queryByRole("combobox")).toBeNull();
  });

  it("with no stored run, give the reason", async () => {
    await analyze("Hotspots", [withMasses({ values: [], why: "no stored run", counts: [] })]);
    expect(screen.getByRole("region", { name: "Hot spots" }).querySelector('[data-mass-state="none"]')?.textContent).toBe("no stored run");
  });

  it("with two masses, Thermal offers them with their ion counts; empty leaves the choice to the engine; a mass the run lacks is refused here", async () => {
    const { user, mock } = await analyze("Thermal", [withMasses(TWO_MASSES)]);
    const thermal = screen.getByRole("region", { name: "Thermal assessment" });
    const input = within(thermal).getByRole("combobox", { name: "Mass" }) as HTMLInputElement;
    expect(input.placeholder).toBe("the mass with the most ions");
    const options = Array.from(document.getElementById(input.getAttribute("list") ?? "")?.querySelectorAll("option") ?? []);
    expect(options.map((o) => [o.value, o.textContent])).toEqual([
      ["120", "120 Da, 2+, 60 ions"],
      ["240", "240 Da, 2+, 40 ions"],
    ]);
    await user.click(screen.getByRole("button", { name: "Assess temperature" }));
    expect(requestsTo(mock, "analysis.thermal")).toEqual([{}]);
    await user.type(input, "240");
    await user.click(screen.getByRole("button", { name: "Assess temperature" }));
    expect(requestsTo(mock, "analysis.thermal")).toEqual([{}, { masses: ["240"] }]);
    await user.clear(input);
    await user.type(input, "999");
    expect(within(thermal).getByRole("alert").textContent).toBe("the run holds 120 Da, 2+; 240 Da, 2+; 999 is not one of them");
    expect(screen.getByRole("button", { name: "Assess temperature" }).getAttribute("aria-disabled")).toBe("true");
  });

  it("with two masses, Hotspots starts on all masses and sends a chosen one", async () => {
    const { user, mock } = await analyze("Hotspots", [withMasses(TWO_MASSES)]);
    const hot = screen.getByRole("region", { name: "Hot spots" });
    const input = within(hot).getByRole("combobox", { name: "Mass" }) as HTMLInputElement;
    // The engine's short form of an empty mass (x-empty).
    expect(input.placeholder).toBe("all masses");
    expect(input.value).toBe("");
    await user.type(input, "120");
    await user.click(within(hot).getByRole("button", { name: "Map hot spots" }));
    expect(requestsTo(mock, "analysis.hotspots")).toEqual([{ masses: ["120"] }]);
  });
});

describe("the hot-spot plane", () => {
  it("offers the views in the viewport's words, leaves an empty plane to the engine and sends a chosen one", async () => {
    const { user, mock } = await analyze("Hotspots");
    const hot = screen.getByRole("region", { name: "Hot spots" });
    const plane = byName(hot, "plane");
    expect(Array.from(plane.options).map((o) => o.textContent)).toEqual(["default: the deck's first view", "z–r section", "z–x", "z–y", "x–y"]);
    await user.type(byName(hot, "threshold_ev"), "1");
    await user.click(within(hot).getByRole("button", { name: "Map hot spots" }));
    await user.selectOptions(plane, "z–x");
    await user.click(within(hot).getByRole("button", { name: "Map hot spots" }));
    expect(requestsTo(mock, "analysis.hotspots")).toEqual([{ threshold_ev: 1 }, { threshold_ev: 1, plane: "zx" }]);
  });

  it("on an r-z deck sends the views' Radial choice, and maps again when Analyze's Radial changes", async () => {
    const hotspots = wireResultOf("analysis_hotspots");
    const { user, mock, store } = await analyze("Hotspots", [okFixture("analysis.hotspots", { radial: "r" }, hotspots), okFixture("analysis.hotspots", {}, hotspots)]);
    await waitFor(() => expect(store.getState().viewScene?.scene?.path_radial).toBeTruthy());
    act(() => store.getState().setPathLook({ radial: "r" }));
    const hot = screen.getByRole("region", { name: "Hot spots" });
    await user.click(within(hot).getByRole("button", { name: "Map hot spots" }));
    expect(requestsTo(mock, "analysis.hotspots")).toEqual([{ radial: "r" }]);
    await waitFor(() => expect(store.getState().results.hotspots?.result).toBeDefined());
    // back to the engine's default (signed x): the map is asked for again
    act(() => store.getState().setPathLook({ radial: "signed" }));
    await waitFor(() => expect(requestsTo(mock, "analysis.hotspots")).toEqual([{ radial: "r" }, {}]));
  });
});
