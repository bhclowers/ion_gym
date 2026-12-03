// The PE surface's light look and its opacity (board R17_PE_light, option
// A): the look per theme mode from the engine's pe_sheet (the topo sheet in
// Light: its greens on the map and the landscape, brown contours, the mesh
// and the soft light on the landscape; the Magnitude scale in Dark and
// Electric Bugaloo), the Map following in Light, the Preferences row that
// keeps the Magnitude scale available in Light, and the Landscape's Opacity
// stepper (its steps, default, session memory, disabled state; it fades the
// sheet only and asks nothing). On the recorded toy r-z lens; jsdom draws no
// WebGL, so the landscape's renderer is recorded, not drawn.

import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import { NO_WEBGL_LANDSCAPE } from "../shell/PeSurfaceView";
import { PE_SHEET, SCALES, peSheetLook } from "../state/colorChoices";
import { defaultPrefs, validatePrefs } from "../state/prefs";
import { IMPORTED_MODES, THEMES_BY_ID } from "../theme/palettes";
import { chooseAppMenu, lastSave, notSaves, requestsTo, sectionButton, setup } from "./helpers";

// The landscape's renderer, recorded: each instance's calls by method.
const lands: Record<string, ReturnType<typeof vi.fn>>[] = [];
vi.mock("../viewport/landscape", () => ({
  createLandscape: () => {
    const calls: Record<string, ReturnType<typeof vi.fn>> = {};
    lands.push(calls);
    return new Proxy(calls, { get: (t, k: string) => (t[k] ??= vi.fn(() => undefined)) });
  },
}));

afterEach(() => {
  lands.length = 0;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const PE = "physics.pe_surface";
const recorded = (recordedFixtures["physics_pe_surface"]?.response as { result: { landscape: { mesh: { every: number; note: string } } } }).result;
const plasma = SCALES.magnitude.choices.find((c) => c.id === "plasma")!;
const contour = () => document.querySelector(".pe-contour") as SVGPathElement;
const bar = () => (document.querySelector(".pe-bar") as HTMLElement).style.background;
const landNote = () => document.querySelector(".pe-land-note")?.textContent ?? "";
const lastSet = () => {
  const calls = lands[0]?.["set"]?.mock.calls ?? [];
  return calls[calls.length - 1]?.[0] as { lighting: unknown; mesh: unknown; contours: { color: string; levels: number[] } | null; scale: { stops: [number, string][] } };
};
const caption = () => document.querySelector('[data-pe-figure="landscape"] figcaption') as HTMLElement;
const stepper = () => within(caption()).getByRole("group", { name: PE_SHEET.opacity.label });

async function computed(webgl = true) {
  const ctx = await setup();
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton("PE surface"));
  // WebGL 2 once the PE tab has replaced the views (the views' renderer stays off)
  if (webgl) vi.stubGlobal("WebGL2RenderingContext", class {});
  await ctx.user.click(screen.getByRole("button", { name: "Compute PE surface" }));
  await screen.findByRole("img", { name: /^Effective PE map/ });
  if (webgl) await waitFor(() => expect(lastSet()).toBeDefined());
  return ctx;
}

describe("the look per theme mode (Q1, Q2, Q4)", () => {
  it("is the engine's: topo in Light, the Magnitude scale in Dark and Electric Bugaloo, and in Light when the viewer picks it", () => {
    // the core themes' looks; an imported theme takes its base's
    expect(PE_SHEET.modes).toMatchObject({ light: "topo", dark: "magnitude", bugaloo: "magnitude", slate: "magnitude", blueprint: "magnitude", paper: "topo" });
    for (const m of IMPORTED_MODES) expect(PE_SHEET.modes[m]).toBe(PE_SHEET.modes[THEMES_BY_ID[m].base!]);
    const light = peSheetLook("light", "topo");
    expect(light).toMatchObject({ kind: "topo", stops: ["#d9f5e3", "#b6e2c7", "#92d0ab", "#70bd91"], mesh: "#2d6a4f", contour: "#5a3412", lighting: { ambient: 0.85, key: 0.4 } });
    expect(peSheetLook("light", "magnitude")).toEqual({ kind: "magnitude", label: plasma.label, stops: plasma.light });
    expect(peSheetLook("dark", "topo")).toEqual({ kind: "magnitude", label: plasma.label, stops: plasma.dark });
    expect(peSheetLook("bugaloo", "topo")).toEqual({ kind: "magnitude", label: plasma.label, stops: plasma.bugaloo });
  });

  it("in Light both figures take the topo sheet: greens, brown contours opaque on the map, the mesh, contours and soft light on the landscape; Dark and Electric Bugaloo redraw in the Magnitude scale with no request", async () => {
    const ctx = await computed();
    const topo = PE_SHEET.topo;
    // the map: the ramp in the legend, the contours in topo brown, opaque, at the token width
    for (const s of topo.stops) expect(bar()).toContain(s);
    expect(contour().style.stroke).toBe(topo.contour);
    expect(contour().style.strokeOpacity).toBe("1");
    expect(Number(contour().style.strokeWidth)).toBe(topo.contour_width);
    // the landscape: the same stops, the soft light, the mesh at the engine's spacing, the contour levels
    const s = lastSet();
    expect(s.scale.stops.map((x) => x[1])).toEqual(topo.stops);
    expect(s.lighting).toEqual(topo.lighting);
    expect(s.mesh).toEqual({ color: topo.mesh, every: recorded.landscape.mesh.every });
    expect(s.contours?.color).toBe(topo.contour);
    expect(s.contours?.levels.length).toBeGreaterThan(0);
    expect(landNote()).toContain(`, ${recorded.landscape.mesh.note}`);

    for (const mode of ["dark", "bugaloo"] as const) {
      act(() => ctx.store.getState().setPrefs({ theme: mode }));
      await waitFor(() => expect(contour().style.stroke).toBe(""));
      expect(bar()).toContain(plasma[mode][0]!);
      expect(bar()).not.toContain(topo.stops[0]);
      const m = lastSet();
      expect(m.scale.stops.map((x) => x[1])).toEqual(plasma[mode]);
      expect([m.lighting, m.mesh, m.contours]).toEqual([null, null, null]);
      expect(landNote()).not.toContain(recorded.landscape.mesh.note);
    }
    expect(requestsTo(ctx.mock, PE)).toHaveLength(1);
  });
});

describe("Preferences › Appearance: PE surface (Q5)", () => {
  it("offers Topo (the default) and the Magnitude scale with the engine's help; the Magnitude scale recolors the sheet in Light, is kept, and asks only for the drape color's contrast on the new sheet (R22 C)", async () => {
    const ctx = await computed();
    await chooseAppMenu(ctx.user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const row = within(dialog).getByRole("group", { name: PE_SHEET.choice.label });
    expect(row.title).toBe(PE_SHEET.choice.help);
    expect(within(row).getAllByRole("radio").map((r) => r.getAttribute("value"))).toEqual(["topo", "magnitude"]);
    expect((within(row).getByRole("radio", { name: "Topo" }) as HTMLInputElement).checked).toBe(true);
    const sent = ctx.mock.requests.length;
    await ctx.user.click(within(row).getByRole("radio", { name: "Magnitude scale" }));
    // the sheet is not computed again; only the drape color's statement is
    // asked for the new sheet (its contrast depends on the sheet's stops)
    expect(notSaves(ctx.mock.requests.slice(sent)).map((r) => (r.body as { name?: string } | undefined)?.name)).toEqual(["view.pe_drape_color"]);
    expect(ctx.store.getState().prefs.peSurface).toBe("magnitude");
    expect((await lastSave(ctx.store, ctx.mock)).prefs).toMatchObject({ peSurface: "magnitude" });
    // the sheet in Light now takes the Magnitude scale on both figures
    await waitFor(() => expect(contour().style.stroke).toBe(""));
    expect(bar()).toContain(plasma.light[0]!);
    expect(lastSet().mesh).toBeNull();
  });

  it("a stored value the engine does not offer is refused by name", () => {
    const v = validatePrefs({ ...defaultPrefs(), peSurface: "plasma" });
    expect(v.ok).toBe(false);
    if (!v.ok) expect(v.problem).toContain('"plasma"');
    expect(validatePrefs({ ...defaultPrefs(), peSurface: "magnitude" }).ok).toBe(true);
  });
});

describe("the Landscape's Opacity (Q3)", () => {
  it("sits after the height buttons at the engine's default, steps through its steps, fades the sheet only, asks nothing and is kept for the session", async () => {
    const ctx = await computed();
    const op = PE_SHEET.opacity;
    expect(op.steps).toEqual([0.25, 0.4, 0.55, 0.7, 0.85, 1.0]);
    expect(op.default).toBe(1.0);
    // after Height, before the figure's size controls
    const heights = within(caption()).getByRole("group", { name: "Height" });
    expect(heights.compareDocumentPosition(stepper()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(caption()).getByText(op.label).title).toBe(op.help);
    expect(within(stepper()).getByText("1.00")).toBeTruthy();
    expect(within(stepper()).getByRole("button", { name: "More opaque" }).getAttribute("aria-disabled")).toBe("true");
    expect(lands[0]?.["setOpacity"]?.mock.calls.at(-1)).toEqual([1]);
    const sets = lands[0]?.["set"]?.mock.calls.length;
    const sent = requestsTo(ctx.mock, PE).length;
    for (const want of [0.85, 0.7, 0.55, 0.4, 0.25]) {
      await ctx.user.click(within(stepper()).getByRole("button", { name: "Less opaque" }));
      expect(lands[0]?.["setOpacity"]?.mock.calls.at(-1)).toEqual([want]);
    }
    expect(within(stepper()).getByText("0.25")).toBeTruthy();
    expect(within(stepper()).getByRole("button", { name: "Less opaque" }).getAttribute("aria-disabled")).toBe("true");
    // the sheet's opacity is not the look: nothing rebuilt, nothing asked
    expect(lands[0]?.["set"]?.mock.calls.length).toBe(sets);
    expect(requestsTo(ctx.mock, PE)).toHaveLength(sent);
    expect(ctx.store.getState().peOpacity).toBe(0.25);
    // the map ignores it
    expect(contour().style.strokeOpacity).toBe("1");
    // minimized, the caption keeps only its restore; the value is kept
    await ctx.user.click(screen.getByRole("button", { name: "Minimize the landscape" }));
    expect(within(caption()).queryByRole("group", { name: op.label })).toBeNull();
    await ctx.user.click(within(caption()).getByRole("button", { name: "Restore the figures (Esc)" }));
    expect(within(stepper()).getByText("0.25")).toBeTruthy();
  });

  it("is disabled with the landscape's reason when WebGL 2 is not available", async () => {
    await computed(false);
    await waitFor(() => expect(stepper().getAttribute("aria-disabled")).toBe("true"));
    expect(stepper().title).toBe(NO_WEBGL_LANDSCAPE);
    expect(within(caption()).getByText(PE_SHEET.opacity.label).title).toBe(NO_WEBGL_LANDSCAPE);
    expect(within(stepper()).getByRole("button", { name: "Less opaque" }).title).toBe(NO_WEBGL_LANDSCAPE);
  });
});
