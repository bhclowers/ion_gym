// The Plotly loader: one classic script, shared by every figure; a failed
// load says where it tried and lets the next figure try again.

import { afterEach, describe, expect, it } from "vitest";
import { loadPlotly, type PlotlyModule } from "../plot/plotly";

const fakePlotly: PlotlyModule = { newPlot: async () => undefined, relayout: async () => undefined, react: async () => undefined, purge: () => undefined };

const scripts = () => Array.from(document.head.querySelectorAll("script"));

afterEach(() => {
  delete window.Plotly;
  for (const s of scripts()) s.remove();
});

describe("loadPlotly", () => {
  it("fails loudly with the file it tried, then tries again on the next call", async () => {
    const first = loadPlotly();
    const tag = scripts().at(-1) as HTMLScriptElement;
    expect(tag.src).toMatch(/plotly\.min\.js$/);
    tag.dispatchEvent(new Event("error"));
    await expect(first).rejects.toThrow(/the plotting library could not be loaded from .*plotly\.min\.js/);
    const second = loadPlotly();
    const retry = scripts().at(-1) as HTMLScriptElement;
    expect(retry).not.toBe(tag);
    window.Plotly = fakePlotly;
    retry.dispatchEvent(new Event("load"));
    await expect(second).resolves.toBe(fakePlotly);
    // Loaded once: every later figure shares it without another script.
    const count = scripts().length;
    await expect(loadPlotly()).resolves.toBe(fakePlotly);
    expect(scripts().length).toBe(count);
  });
});
