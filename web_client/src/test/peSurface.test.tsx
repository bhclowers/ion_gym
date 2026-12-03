// Analyze › PE surface (board R5_Readouts): the section and its result tab.
// The tab's states (not computed yet, computing, computed and kept until a
// setting or the deck changes, kept but stale after a drive change, not
// solved, refused in the engine's words), the choice names read from the
// registry, and the drape scope dimmed on an r-z deck with the engine's
// note. On the recorded toy r-z lens; jsdom draws no WebGL, so nothing here
// claims a render of the landscape.

import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { EngineState, Envelope, Registry } from "../protocol/types";
import appCss from "../styles/app.css?raw";
import { einzelState, registry, requestsTo, sectionButton, setup } from "./helpers";

// The landscape's renderer, recorded (jsdom has no WebGL): the figure tests
// count its renders; the other tests never reach it (no WebGL 2 stubbed).
const lands: Record<string, ReturnType<typeof vi.fn>>[] = [];
vi.mock("../viewport/landscape", () => ({
  createLandscape: () => {
    const calls: Record<string, ReturnType<typeof vi.fn>> = {};
    lands.push(calls);
    return new Proxy(calls, { get: (t, k: string) => (t[k] ??= vi.fn(() => undefined)) });
  },
}));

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
  lands.length = 0;
  observers.length = 0;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const PE = "physics.pe_surface";
const peSchema = registry.commands.find((c) => c.name === PE)?.schema;
const peTab = () => within(screen.getByRole("tablist", { name: "Views and results" })).getByRole("tab", { name: /^PE surface/ });
const computeButton = () => screen.getByRole("button", { name: "Compute PE surface" });
const tabState = () => document.querySelector("[data-pe-state]")?.getAttribute("data-pe-state") ?? null;
const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;

async function openPe(opts: Parameters<typeof setup>[0] = {}) {
  const ctx = await setup(opts);
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton("PE surface"));
  return ctx;
}

describe("the PE surface tab's states", () => {
  it("opens empty, computes, keeps the answer until the deck changes, and marks it stale after a drive change", async () => {
    const ctx = await openPe();
    // choosing the section opens its result tab, not computed yet
    expect(peTab().getAttribute("aria-selected")).toBe("true");
    expect(tabState()).toBe("empty");
    expect(screen.getByText(/No PE surface yet/)).toBeTruthy();

    // computing: the tab says so while the engine answers
    let release: () => void = () => undefined;
    const gate = new Promise<void>((r) => (release = r));
    const send = ctx.mock.command.bind(ctx.mock);
    ctx.mock.command = async (name: string, args: Record<string, unknown>): Promise<Envelope> => {
      if (name === PE) await gate;
      return send(name, args);
    };
    await ctx.user.click(computeButton());
    await waitFor(() => expect(tabState()).toBe("computing"));
    release();
    // computed: the engine's title, readouts and conventions
    await waitFor(() => expect(tabState()).toBe("computed"));
    expect(requestsTo(ctx.mock, PE)).toEqual([{}]);
    expect(screen.getByRole("heading", { name: "Effective PE · m/z 100 (100 Da, 1+)" })).toBeTruthy();
    const readouts = screen.getByRole("region", { name: "Readouts" });
    expect(within(readouts).getByText("Lowest")).toBeTruthy();
    expect(within(screen.getByRole("region", { name: "Conventions" })).getByText(/Trust radius 2 cells/)).toBeTruthy();
    expect(screen.queryByText(/STALE/)).toBeNull();
    // the map is drawn from the arrays; the landscape says why it is not
    await screen.findByRole("img", { name: /^Effective PE map, z–r plane/ });
    expect(document.querySelector("[data-drape='drawn']")?.textContent).toMatch(/^draped: run/);

    // the same request in the same engine state: the kept answer, no request
    await ctx.user.click(computeButton());
    expect(requestsTo(ctx.mock, PE)).toHaveLength(1);

    // a drive change: the answer is kept, marked stale, and Compute waits on
    // the re-weight with the engine's reason
    const now = ctx.store.getState().state as EngineState;
    const sig = now["signatures"] as Record<string, string>;
    const reason = "the drive changed since the field was weighted";
    act(() =>
      ctx.mock.push({
        event: "state",
        data: {
          ...now,
          history_length: now.history_length + 1,
          signatures: { ...sig, weights: "another drive" },
          pipeline: { ...now.pipeline, weights: { status: "stale", reason } },
        },
      }),
    );
    await waitFor(() => expect(tabState()).toBe("stale"));
    expect(screen.getByRole("heading", { name: "Effective PE · m/z 100 (100 Da, 1+)" })).toBeTruthy();
    expect(screen.getByText("STALE · drive changed")).toBeTruthy();
    expect(screen.getByText(/kept but stale/).textContent).toContain(reason);
    expect(computeButton().getAttribute("aria-disabled")).toBe("true");
    expect(computeButton().title).toContain(reason);

    // the field re-weighted for the new drive (history moved): Compute asks again
    act(() => ctx.mock.push({ event: "state", data: { ...now, history_length: now.history_length + 1 } }));
    await waitFor(() => expect(computeButton().getAttribute("aria-disabled")).toBeNull());
    await ctx.user.click(computeButton());
    await waitFor(() => expect(requestsTo(ctx.mock, PE)).toHaveLength(2));
  });

  it("says a solved field is needed, with the engine's reason, and Compute waits", async () => {
    const reason = "the geometry changed since the field was solved";
    const state: EngineState = { ...einzelState, pipeline: { ...einzelState.pipeline, solve: { status: "stale", reason } } };
    await openPe({ mockOptions: { state } });
    expect(tabState()).toBe("unsolved");
    expect(screen.getByText(/Needs a solved field/)).toBeTruthy();
    expect(document.querySelector("[data-pe-state='unsolved']")?.textContent).toContain(reason);
    expect(computeButton().getAttribute("aria-disabled")).toBe("true");
    expect(computeButton().title).toContain(reason);
  });

  it("shows a refusal in the engine's words", async () => {
    const refused = recordedFixtures["refusal_pe_surface_drive_changed"]?.response as { message: string };
    const extra: Fixture[] = [{ request: { method: "POST", path: "/api/command", body: { name: PE, args: {} } }, response: refused }];
    const ctx = await openPe({ extra });
    await ctx.user.click(computeButton());
    await waitFor(() => expect(tabState()).toBe("refused"));
    expect(screen.getByRole("alert").textContent).toContain(refused.message);
  });
});

describe("the PE surface section", () => {
  it("names each choice as the registry does", async () => {
    // the registry's labels as recorded
    await openPe();
    for (const name of ["Effective", "DC part", "Pseudopotential", "Barrier", "DC bias", "Hole", "Auto", "Slab near the cut", "Whole path, projected"]) {
      expect(radio(name)).toBeTruthy();
    }
    expect(radio("Effective").checked).toBe(true);
    expect(radio("Barrier").checked).toBe(true);
  });

  it("follows the registry when it names a choice otherwise", async () => {
    const reg = structuredClone(recordedFixtures["registry"]?.response) as Registry;
    const props = reg.commands.find((c) => c.name === PE)?.schema.properties;
    if (props === undefined) throw new Error("no physics.pe_surface in the recorded registry");
    props["component"] = { ...props["component"], "x-choice-labels": { effective: "Eff (engine)", dc: "DC (engine)", pseudopotential: "Pseudo (engine)" } };
    props["electrodes"] = { ...props["electrodes"], "x-choice-labels": { barrier: "Wall (engine)", dc: "Bias (engine)", hole: "Gap (engine)" } };
    const extra: Fixture[] = [{ request: { method: "GET", path: "/api/registry" }, response: reg }];
    await openPe({ extra });
    for (const name of ["Eff (engine)", "DC (engine)", "Pseudo (engine)", "Wall (engine)", "Bias (engine)", "Gap (engine)"]) expect(radio(name)).toBeTruthy();
    expect(screen.queryByRole("radio", { name: "Effective" })).toBeNull();
    expect(screen.queryByRole("radio", { name: "Barrier" })).toBeNull();
  });

  it("dims the drape scope on an r-z deck with the engine's note, and not on a 3-D deck", async () => {
    const note = (peSchema?.properties["drape_scope"]?.["x-applies"] as { note: string }).note;
    const ctx = await openPe();
    const group = radio("Slab near the cut").closest("fieldset") as HTMLFieldSetElement;
    expect(group.disabled).toBe(true);
    expect(group.title).toBe(note);
    expect(within(group.parentElement as HTMLElement).getByText(note)).toBeTruthy();
    // a 3-D deck reads it
    const now = ctx.store.getState().state as EngineState;
    act(() => ctx.mock.push({ event: "state", data: { ...now, capabilities: { ...(now.capabilities as NonNullable<EngineState["capabilities"]>), has_volume: true } } }));
    await waitFor(() => expect((radio("Slab near the cut").closest("fieldset") as HTMLFieldSetElement).disabled).toBe(false));
  });
});

// The map and the landscape, each maximized (the other hidden) or minimized
// to its caption bar (the other takes the width), restored by its control or
// Escape. The figure area is 900 px wide; side by side the map gets 500.
describe("the PE figures' Maximize and Minimize (PI)", () => {
  const fig = (id: "map" | "landscape") => document.querySelector(`[data-pe-figure="${id}"]`) as HTMLElement;
  const alone = (id: "map" | "landscape") => {
    const other = fig(id === "map" ? "landscape" : "map");
    return other === null || other.hidden || other.getAttribute("data-size") === "min";
  };
  const mapWidth = () => Number(document.querySelector(".pe-map-svg")?.getAttribute("width"));
  const resize = () => act(() => observers.slice().forEach((cb) => cb()));

  async function computed() {
    vi.stubGlobal("ResizeObserver", TestResizeObserver);
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      const w = this.getAttribute("data-pe-figure") === "map" ? (alone("map") ? 900 : 500) : 0;
      return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: 0, width: w, height: 0, toJSON: () => ({}) } as DOMRect;
    });
    const ctx = await openPe();
    // WebGL 2 once the PE tab has replaced the views (the views' renderer stays off)
    vi.stubGlobal("WebGL2RenderingContext", class {});
    await ctx.user.click(computeButton());
    await screen.findByRole("img", { name: /^Effective PE map/ });
    await waitFor(() => expect(lands).toHaveLength(1));
    return ctx;
  }

  it("maximizes a figure: the other is hidden, the control restores, Escape restores, and the drawings re-measure", async () => {
    const ctx = await computed();
    const side = mapWidth();
    const renders = () => lands[0]?.["render"]?.mock.calls.length ?? 0;

    await ctx.user.click(screen.getByRole("button", { name: "Maximize the map (M)" }));
    expect(fig("landscape").hidden).toBe(true);
    expect(fig("map").getAttribute("data-size")).toBe("max");
    const restore = screen.getByRole("button", { name: "Restore the figures (M or Esc)" });
    expect(restore.getAttribute("aria-pressed")).toBe("true");
    resize();
    expect(mapWidth()).toBeGreaterThan(side);
    // Escape, with the focus on the control, restores side by side
    expect(document.activeElement).toBe(restore);
    await ctx.user.keyboard("{Escape}");
    expect(fig("landscape").hidden).toBe(false);
    expect(fig("map").getAttribute("data-size")).toBeNull();
    resize();
    expect(mapWidth()).toBe(side);

    // M on the focused landscape maximizes it; its canvas is drawn again for the new size
    act(() => fig("landscape").focus());
    const before = renders();
    await ctx.user.keyboard("m");
    expect(fig("map").hidden).toBe(true);
    expect(fig("landscape").getAttribute("data-size")).toBe("max");
    resize();
    expect(renders()).toBeGreaterThan(before);
    // M again restores; so does the control
    await ctx.user.keyboard("m");
    expect(fig("map").hidden).toBe(false);
    await ctx.user.click(screen.getByRole("button", { name: "Maximize the landscape (M)" }));
    await ctx.user.click(screen.getByRole("button", { name: "Restore the figures (M or Esc)" }));
    expect(ctx.store.getState().peFigures).toBeNull();
  });

  it("the landscape's Reset and 0 put its camera back at the starting view; a narrow caption wraps, its size controls at its end", async () => {
    const ctx = await computed();
    const calls = (k: string) => lands[0]?.[k]?.mock.calls.length ?? 0;
    const caption = fig("landscape").querySelector("figcaption") as HTMLElement;
    // Reset sits in the caption, before the size controls
    const names = within(caption).getAllByRole("button").map((b) => b.getAttribute("aria-label"));
    expect(names.slice(-3)).toEqual(["Reset the landscape's view (0)", "Minimize the landscape", "Maximize the landscape (M)"]);
    const rendered = calls("render");
    await ctx.user.click(within(caption).getByRole("button", { name: "Reset the landscape's view (0)" }));
    expect(calls("reset")).toBe(1);
    expect(calls("render")).toBeGreaterThan(rendered);
    // 0 on the focused landscape does the same; on the map it does nothing
    act(() => fig("landscape").focus());
    await ctx.user.keyboard("0");
    expect(calls("reset")).toBe(2);
    act(() => fig("map").focus());
    await ctx.user.keyboard("0");
    expect(calls("reset")).toBe(2);
    // the caption wraps rather than pushing its controls past the figure
    const rule = (sel: string) => new RegExp(`\\n${sel.replace(".", "\\.")} \\{([^}]*)\\}`).exec(appCss)?.[1] ?? "";
    expect(rule(".pe-caption")).toMatch(/flex-wrap: wrap;/);
    expect(rule(".pe-figure-ctl")).toMatch(/margin-inline-start: auto;/);
  });

  it("minimizes a figure to its caption bar: name and restore only, the other takes the width", async () => {
    const ctx = await computed();
    const side = mapWidth();
    await ctx.user.click(screen.getByRole("button", { name: "Minimize the landscape" }));
    const land = fig("landscape");
    expect(land.getAttribute("data-size")).toBe("min");
    expect(land.hidden).toBe(false);
    expect((land.querySelector(".pe-figure-body") as HTMLElement).hidden).toBe(true);
    // the caption bar keeps the name and one control, pressed, that restores
    const caption = land.querySelector("figcaption") as HTMLElement;
    expect(caption.querySelector(".pe-caption-name")?.textContent).toBe("Landscape");
    expect(within(caption).getAllByRole("button").map((b) => [b.getAttribute("aria-label"), b.getAttribute("aria-pressed")])).toEqual([["Restore the figures (Esc)", "true"]]);
    // the map is shown and takes the width
    expect(fig("map").hidden).toBe(false);
    resize();
    expect(mapWidth()).toBeGreaterThan(side);
    await ctx.user.click(within(caption).getByRole("button", { name: "Restore the figures (Esc)" }));
    expect(land.getAttribute("data-size")).toBeNull();
    expect((land.querySelector(".pe-figure-body") as HTMLElement).hidden).toBe(false);
    resize();
    expect(mapWidth()).toBe(side);
    // Escape restores a minimized figure too
    await ctx.user.click(screen.getByRole("button", { name: "Minimize the map" }));
    expect(fig("map").getAttribute("data-size")).toBe("min");
    await ctx.user.keyboard("{Escape}");
    expect(fig("map").getAttribute("data-size")).toBeNull();
  });
});
