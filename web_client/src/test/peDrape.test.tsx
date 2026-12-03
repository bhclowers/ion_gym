// The drape on the PE Map (board R11_PE_map_drape, option A): the run's
// draped paths drawn on the map in the theme's text ink over the path
// casing (Q1), a Paths toggle in the map's caption that hides them (pressed
// while drawn; disabled with the engine's reason when none is draped), the
// hover naming a path's ion and fate before the node's value (Q3), and the
// drape asked for in the viewer's path palette (Q2). On the recorded toy
// r-z lens (flown, 3 ions, each point once at its signed radius).

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { LINE, drapeInks } from "../viewport/palette";
import { requestsTo, sectionButton, setup } from "./helpers";

vi.mock("../viewport/landscape", () => ({
  createLandscape: () => new Proxy({}, { get: () => vi.fn(() => undefined) }),
}));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const PE = "physics.pe_surface";
const recorded = recordedFixtures["physics_pe_surface"]?.response as { result: { drape: Record<string, unknown> } };
const drape = recorded.result.drape as { run: string; offsets: number[]; ion: number[]; fate: number[]; fate_names: Record<string, string>; paths: number };
const computeButton = () => screen.getByRole("button", { name: "Compute PE surface" });
const mapCaption = () => document.querySelector('[data-pe-figure="map"] figcaption') as HTMLElement;
const pathsButton = () => within(mapCaption()).getByRole("button", { name: "Paths" });
const drapeLine = () => document.querySelector('[data-pe-drape] path[data-drape="line"]') as SVGPathElement | null;
const drapeCasing = () => document.querySelector('[data-pe-drape] path[data-drape="casing"]') as SVGPathElement | null;
const hover = () => document.querySelector(".pe-hover")?.textContent ?? "";

// The recorded answer with its drape replaced (its arrays stay the recorded ones).
function withDrape(d: Record<string, unknown> | null): unknown {
  const r = structuredClone(recorded) as { result: Record<string, unknown> };
  r.result["drape"] = d;
  return r;
}

function answer(args: Record<string, unknown>, response: unknown): Fixture {
  return { request: { method: "POST", path: "/api/command", body: { name: PE, args } }, response };
}

async function computed(extra: Fixture[] = []) {
  // the map's figure 500 px wide; every other box 0 (the drawing is shown at its laid-out size)
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const w = this.getAttribute("data-pe-figure") === "map" ? 500 : 0;
    return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: 0, width: w, height: 0, toJSON: () => ({}) } as DOMRect;
  });
  const ctx = await setup({ extra });
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton("PE surface"));
  await ctx.user.click(computeButton());
  await screen.findByRole("img", { name: /^Effective PE map/ });
  return ctx;
}

// The first point of the drawn line, in the drawing's layout px.
function firstPoint(): [number, number] {
  const m = /^M([\d.-]+) ([\d.-]+)/.exec(drapeLine()?.getAttribute("d") ?? "");
  if (m === null) throw new Error("no draped line drawn");
  return [Number(m[1]), Number(m[2])];
}

describe("the drape on the PE Map", () => {
  it("draws every draped segment in the theme's text ink over the path casing, at the token widths, in each theme", async () => {
    const ctx = await computed();
    const line = drapeLine();
    const casing = drapeCasing();
    expect(line).not.toBeNull();
    expect(casing).not.toBeNull();
    // one polyline per segment, the casing under the line
    expect(line?.getAttribute("d")?.match(/M/g)).toHaveLength(drape.offsets.length - 1);
    expect(casing?.getAttribute("d")).toBe(line?.getAttribute("d"));
    expect(casing!.compareDocumentPosition(line!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const light = drapeInks("light");
    expect(line?.style.stroke).toBe(light.line);
    expect(Number(line?.style.strokeWidth)).toBe(LINE.path_width);
    expect(casing?.style.stroke).toBe(light.casing);
    expect(Number(casing?.style.strokeWidth)).toBe(LINE.path_casing_width);
    expect(Number(casing?.style.strokeOpacity)).toBe(LINE.path_casing_alpha);
    // the engine's text and casing tokens, light then dark
    expect(light).toEqual({ line: "#1f1f1e", casing: "#ffffff" });
    act(() => ctx.store.getState().setPrefs({ theme: "dark" }));
    await waitFor(() => expect(drapeLine()?.style.stroke).toBe(drapeInks("dark").line));
    expect(drapeCasing()?.style.stroke).toBe(drapeInks("dark").casing);
    expect(drapeInks("dark")).toEqual({ line: "#f0efec", casing: "#1a1a19" });
  });

  it("the Paths toggle hides the map's drape only, names the run and the paths in its tooltip, and is kept for the session", async () => {
    const ctx = await computed();
    // the engine's count of the paths draped, each drawn once
    const n = drape.paths;
    expect(n).toBe(3);
    expect(pathsButton().getAttribute("aria-pressed")).toBe("true");
    expect(pathsButton().title).toBe(`The run’s paths on the map: run “${drape.run}”, ${n} paths. Click to hide.`);
    await ctx.user.click(pathsButton());
    expect(pathsButton().getAttribute("aria-pressed")).toBe("false");
    expect(pathsButton().title).toBe(`The run’s paths on the map: run “${drape.run}”, ${n} paths. Click to show.`);
    expect(document.querySelector("[data-pe-drape]")).toBeNull();
    // the landscape keeps its drape
    expect(document.querySelector("[data-drape='drawn']")?.textContent).toMatch(/^draped: run/);
    expect(ctx.store.getState().peMapPaths).toBe(false);
    await ctx.user.click(pathsButton());
    expect(drapeLine()).not.toBeNull();
  });

  it("disables the toggle with the engine's reason when no path is draped", async () => {
    const reason = "no run is stored: nothing to drape";
    await computed([answer({}, withDrape({ drawn: false, run: null, reason }))]);
    expect(pathsButton().getAttribute("aria-disabled")).toBe("true");
    expect(pathsButton().getAttribute("aria-pressed")).toBe("false");
    expect(pathsButton().title).toBe(reason);
    expect(document.querySelector("[data-pe-drape]")).toBeNull();
  });

  it("the drape off: the toggle says no paths are draped", async () => {
    await computed([answer({}, withDrape(null))]);
    expect(pathsButton().getAttribute("aria-disabled")).toBe("true");
    expect(pathsButton().title).toBe("no paths draped");
  });

  it("the hover names a draped path's ion and fate before the node's value, within 6 px, and not once the paths are hidden", async () => {
    const ctx = await computed();
    const svg = document.querySelector(".pe-map-svg") as SVGSVGElement;
    const [x, y] = firstPoint();
    const fate = drape.fate_names[String(drape.fate[0])];
    fireEvent.mouseMove(svg, { clientX: x + 4, clientY: y });
    expect(hover()).toMatch(new RegExp(`^ion ${drape.ion[0]} · ${fate} · `));
    // the node's value follows, as without the drape
    expect(hover()).toMatch(/ · z = .* mm, (r|x) = .* mm: /);
    // far from every path: the node alone
    fireEvent.mouseMove(svg, { clientX: x + 4, clientY: y - 40 });
    expect(hover()).not.toMatch(/^ion /);
    await ctx.user.click(pathsButton());
    fireEvent.mouseMove(svg, { clientX: x + 4, clientY: y });
    expect(hover()).not.toMatch(/^ion /);
  });
});

describe("the drape's color follows the viewer's path palette (Q2)", () => {
  it("asks in the path palette's scheme, again when it changes, and in the plot palette's when it follows it", async () => {
    const extra = ["okabe_ito", "deep"].map((s) => answer({ scheme: s }, recorded));
    const ctx = await computed(extra);
    // the default: the same as the plot palette (ion_gym, the engine's default: left out)
    expect(requestsTo(ctx.mock, PE)).toEqual([{}]);
    act(() => ctx.store.getState().setPrefs({ pathPalette: "okabe_ito" }));
    await waitFor(() => expect(requestsTo(ctx.mock, PE)).toEqual([{}, { scheme: "okabe_ito" }]));
    // Compute with the same settings shows the kept answer
    await ctx.user.click(computeButton());
    expect(requestsTo(ctx.mock, PE)).toHaveLength(2);
    // a plot palette change leaves a path palette of its own alone
    act(() => ctx.store.getState().setPrefs({ palette: "deep" }));
    act(() => ctx.store.getState().setPrefs({ pathPalette: "same" }));
    await waitFor(() => expect(requestsTo(ctx.mock, PE)).toEqual([{}, { scheme: "okabe_ito" }, { scheme: "deep" }]));
  });
});
