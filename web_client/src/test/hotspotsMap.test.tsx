// The Hotspots tab drawn as the View draws: the map opens on
// the hot cells' box (at Fit with no hot cell), F, H and P act on it, the
// hover readout is the engine's words over the cell, the legend carries the
// scale's title whole, and Table view still shows the engine's table, the
// map's buttons disabled while it does. On the recorded toy r-z lens.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { cellAt, hotFrame, hotspotMapOf, hoverLines } from "../viewport/hotspotMap";
import { okFixture, setup } from "./helpers";

const recorded = recordedFixtures["analysis_hotspots"] as Fixture;
const result = (recorded.response as { result: Record<string, unknown> }).result;
const args = (recorded.request.body?.args ?? {}) as Record<string, unknown>;
const map = result["map"] as Record<string, unknown>;

async function shown(r: Record<string, unknown> = result) {
  const ctx = await setup({ extra: [okFixture("analysis.hotspots", args, r)] });
  await act(() => ctx.store.getState().run("analysis.hotspots", args));
  await screen.findByRole("figure", { name: "Hot-spot map" });
  return ctx;
}

const status = () => document.querySelector("[data-map-status]")?.textContent ?? "";
const pressed = (name: string) => screen.getByRole("button", { name }).getAttribute("aria-pressed");

describe("the hot-spot map", () => {
  it("opens on the hot spots' box, and at Fit, saying why, when no cell is hot", async () => {
    const { view } = await shown();
    const box = map["hot_extent"] as number[];
    expect(status()).toMatch(new RegExp(`^Opened on the hot spots: their box, z ${box[0]} to ${Math.round(box[1]!)}`));
    expect(pressed("Hot spots")).toBe("true");
    expect(document.querySelector("[data-summary]")?.textContent).toBe(result["summary"]);
    view.unmount();
    const none = { ...result, map: { ...map, n_hot: 0, hot_extent: null, no_hot: "no cell reached the floor (99 eV); the hottest is 10 eV" } };
    await shown(none);
    expect(status()).toBe("Opened at Fit: no cell reached the floor (99 eV); the hottest is 10 eV");
    expect(screen.getByRole("button", { name: "Hot spots" }).getAttribute("title")).toBe("no cell reached the floor (99 eV); the hottest is 10 eV");
  });

  it("F fits the domain, H frames the hot spots again, P shows and hides the paths", async () => {
    const { user } = await shown();
    const plot = document.querySelector<HTMLElement>("[data-map-plot]")!;
    plot.focus();
    await user.keyboard("f");
    expect(status()).toMatch(/^At Fit: the domain/);
    expect(pressed("Fit")).toBe("true");
    await user.keyboard("h");
    expect(status()).toMatch(/^Opened on the hot spots/);
    expect(pressed("Paths")).toBe("false");
    await user.keyboard("p");
    expect(pressed("Paths")).toBe("true");
    const legend = document.querySelector<HTMLElement>("[data-map-legend]")!;
    expect(within(legend).getByText((map["legend"] as Record<string, string>)["paths"]!)).toBeTruthy();
    await user.keyboard("p");
    expect(pressed("Paths")).toBe("false");
  });

  it("carries the scale's title whole in the legend row, with the floor's words", async () => {
    await shown();
    const legend = document.querySelector<HTMLElement>("[data-map-legend]")!;
    expect(legend.querySelector("[data-scale-title]")?.textContent).toBe("Max KE (eV)");
    expect(within(legend).getByText((map["legend"] as Record<string, string>)["floor"]!)).toBeTruthy();
  });

  it("Table view shows the engine's table and disables the map's buttons with the reason", async () => {
    const { user } = await shown();
    await user.click(screen.getByRole("button", { name: "Table view" }));
    const table = await screen.findByRole("table", { name: "Map cells" });
    expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["z (mm)", "x (mm)", "Max KE (eV)", "Hot"]);
    for (const name of ["Fit", "Hot spots", "Paths"]) {
      expect(screen.getByRole("button", { name }).getAttribute("title")).toBe("Fit, Hot spots and Paths act on the map; disabled in the Table view");
    }
    await user.click(screen.getByRole("button", { name: "Table view" }));
    await waitFor(() => expect(screen.getByRole("figure", { name: "Hot-spot map" })).toBeTruthy());
  });
});

describe("the hover readout", () => {
  // two columns and one row: a hot cell and one with no recorded point,
  // then the same map with a floor above the first cell
  const block = (floor: number) => ({
    map: {
      ...map,
      h_edges: [0, 1, 2],
      v_edges: [-0.5, 0.5],
      values: [[1.5, Number.NaN]],
      floor_ev: floor,
      hottest_ev: 1.5,
      paths: { points: [], offsets: [0], note: "" },
    },
  });

  it("names the cell's center, its maximum and whether it is hot, and its edges, in the engine's words", () => {
    const m = hotspotMapOf(block(1));
    const hot = cellAt(m, 0.4, 0.1)!;
    expect(hoverLines(m, hot, 4)).toEqual(["z 0.5 mm · x 0 mm", `Max KE 1.5 eV · ${m.hover.hot}`, "cell z 0 to 1 mm, x −0.5 to 0.5 mm"]);
    expect(hoverLines(m, cellAt(m, 1.5, 0)!, 4)[1]).toBe(m.hover.empty);
    const high = hotspotMapOf(block(2));
    expect(hoverLines(high, cellAt(high, 0.4, 0.1)!, 4)[1]).toBe(`Max KE 1.5 eV · ${high.hover.under}`);
    expect(cellAt(m, 2.5, 0)).toBeNull();
  });

  it("opens on the engine's frame, and on none with no hot cell", () => {
    const m = hotspotMapOf({ map: { ...block(1).map, hot_extent: [0, 1, -0.5, 0.5], open_frame: [-0.5, 1.5, -1, 1] } });
    expect(hotFrame(m)).toEqual([-0.5, 1.5, -1, 1]);
    expect(hotFrame(hotspotMapOf({ map: { ...block(1).map, hot_extent: null } }))).toBeNull();
  });
});
