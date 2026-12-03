// The Stats result's "Statistics for" and the station table (board R10
// Stats stations), on the recorded toy-lens flights: two masses and three
// stations, one windowed off the beam; no trajectories kept; no station;
// and the refusal before any flight.

import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { decodeValue } from "../protocol/decode";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { kindWords, stationCsv, stationPart } from "../shell/StatsStations";
import { registry, requestsTo, sectionButton, setup } from "./helpers";

// a station's kind as the engine labels it (station.set's choice labels)
const kind = kindWords(registry.commands.find((c) => c.name === "station.set"));

type Row = Record<string, unknown>;
const fixture = (name: string) => recordedFixtures[name] as Fixture;
const resultOf = (name: string) => (decodeValue(recordedFixtures[name]?.response) as { result: Row }).result;
const two = resultOf("analysis_stats_stations");
const paneTab = (name: string) => within(screen.getByRole("tablist", { name: "Views and results" })).getByRole("tab", { name });
const choice = (name: string) => within(screen.getByRole("radiogroup", { name: "Statistics for" })).getByRole("radio", { name });

// The engine's words for a station row with one hit (viz_core
// STATION_FEW_HITS): its time is given, its width and R are not.
const ONE_HIT = "one hit — a width needs at least 2, so no FWHM or R";

// The recorded two-species answer with its first 100 Da row as the engine
// gives a row one ion reached: the time, no fwhm_ns or R, and the reason.
function oneHitAnswer(): Fixture {
  const f = JSON.parse(JSON.stringify(fixture("analysis_stats_stations"))) as Fixture;
  const rows = (f.response as { result: Row }).result["stations"] as Row[];
  const { fwhm_ns: _w, R: _r, ...kept } = rows[1] as Row;
  rows[1] = { ...kept, n_hit: 1, reason: ONE_HIT };
  return f;
}

async function computed(scenario: string | Fixture) {
  const ctx = await setup({ extra: [typeof scenario === "string" ? fixture(scenario) : scenario] });
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton("Stats"));
  await ctx.user.click(screen.getByRole("button", { name: "Compute statistics" }));
  expect(paneTab("Stats").getAttribute("aria-selected")).toBe("true");
  await screen.findByRole("radiogroup", { name: "Statistics for" });
  return ctx;
}

describe("Statistics for", () => {
  it("opens on Planes; Stations swaps in the station table without a request, and the choice holds for the session", async () => {
    const { user, mock, store } = await computed("analysis_stats_stations");
    expect(choice("Planes").getAttribute("aria-checked")).toBe("true");
    expect(screen.getByRole("table", { name: "Where the ions ended" })).toBeTruthy();
    expect(screen.queryByRole("table", { name: "Stations (declared detection planes)" })).toBeNull();
    expect(requestsTo(mock, "analysis.stats")).toHaveLength(1);
    await user.click(choice("Stations"));
    expect(choice("Stations").getAttribute("aria-checked")).toBe("true");
    expect(screen.getByRole("table", { name: "Stations (declared detection planes)" })).toBeTruthy();
    expect(screen.queryByRole("table", { name: "Where the ions ended" })).toBeNull();
    // the tiles and By mass stay
    expect(screen.getByRole("table", { name: "By mass" })).toBeTruthy();
    expect(requestsTo(mock, "analysis.stats")).toHaveLength(1);
    expect(store.getState().statsFor).toBe("stations");
    // computed again: still the stations
    await user.click(screen.getByRole("button", { name: "Compute statistics" }));
    await screen.findByRole("table", { name: "Stations (declared detection planes)" });
    expect(requestsTo(mock, "analysis.stats")).toHaveLength(2);
    expect(choice("Stations").getAttribute("aria-checked")).toBe("true");
  });

  it("two species: each station's all-ions row keeps its hits and the engine's reason, then a row per mass; a station nothing reached keeps its row", async () => {
    const { user } = await computed("analysis_stats_stations");
    await user.click(choice("Stations"));
    const table = screen.getByRole("table", { name: "Stations (declared detection planes)" });
    const heads = within(table).getAllByRole("columnheader").map((h) => h.textContent);
    expect(heads).toEqual(["Station", "Kind", "Plane", "Window (mm)", "Hits (ions)", "t (us)", "FWHM, 11.7–88.3 % width (ns)", "R (dimensionless)", "Families"]);
    const mid = table.querySelectorAll('tr[data-station="mid"]');
    expect(mid).toHaveLength(3);
    expect(mid[0]?.getAttribute("data-mass")).toBeNull();
    expect(mid[0]?.textContent).toContain("6 of 6");
    expect(mid[0]?.textContent).toContain("x=9.5 mm");
    expect(mid[0]?.textContent).toContain("y=[-2, 2], z=[-2, 2]");
    expect(mid[0]?.textContent).toContain("mixed masses — see the per-mass rows");
    expect(mid[1]?.textContent).toContain("100 Da, 1+");
    expect(mid[1]?.textContent).toContain("3 of 3");
    expect(mid[2]?.textContent).toContain("200 Da, 1+");
    const halo = table.querySelector('tr[data-station="halo"]:not([data-mass])');
    expect(halo?.textContent).toContain("0 of 6");
    expect(halo?.textContent).toContain("no ion reached this station's window within t_max");
    expect(document.querySelector(".stats-footnote")?.textContent).toBe(String(two["station_footnote"]));
    expect(screen.getByRole("button", { name: "Export CSV" })).toBeTruthy();
  });

  it("a station one ion reached shows its time, and the engine's reason in place of the width, R and families", async () => {
    const { user } = await computed(oneHitAnswer());
    await user.click(choice("Stations"));
    const table = screen.getByRole("table", { name: "Stations (declared detection planes)" });
    const row = table.querySelector('tr[data-station="mid"][data-mass="100"]') as HTMLElement;
    const rows = (oneHitAnswer().response as { result: Row }).result["stations"] as Row[];
    const tUs = rows[1]?.["t_us"] as number;
    expect(row.textContent).toContain("1 of 3");
    // the t column (the sixth) holds the time at the display precision
    const shown = Number(row.children[5]?.textContent);
    expect(Math.abs(shown - tUs)).toBeLessThan(tUs * 0.01);
    const reason = row.querySelector(".stats-station-reason") as HTMLElement;
    expect(reason.textContent).toBe(ONE_HIT);
    expect(reason.getAttribute("colspan")).toBe("3");
    // a row nothing reached, or of mixed masses, still spans from the time
    expect(table.querySelector('tr[data-station="mid"]:not([data-mass]) .stats-station-reason')?.getAttribute("colspan")).toBe("4");
  });

  it("By mass names each width's estimator and shows σ and FWHM in ns, by the engine's display form", async () => {
    await computed("analysis_stats_stations");
    const table = screen.getByRole("table", { name: "By mass" });
    const heads = within(table).getAllByRole("columnheader").map((h) => h.textContent);
    expect(heads).toContain("TOF σ (ns)");
    expect(heads).toContain("FWHM, 2.355 σ (ns)");
    const all = two["all"] as Row;
    const first = (all["per_mz"] as Row[])[0] as Row;
    const fwhmUs = first["tof_fwhm"] as number;
    const col = heads.indexOf("FWHM, 2.355 σ (ns)");
    const cell = within(table).getAllByRole("row")[1]?.children[col];
    const shown = Number(cell?.textContent);
    expect(Math.abs(shown - fwhmUs * 1000)).toBeLessThan(fwhmUs * 1000 * 0.01);
  });

  it("the delivered-spread line: the engine's line and its advisory, with the statistics", async () => {
    await computed("analysis_stats_stations");
    const ds = two["delivered_spread"] as Row;
    const line = document.querySelector("[data-spread]");
    expect(line?.textContent).toContain(String(ds["text"]));
    expect(within(line as HTMLElement).getByRole("note").textContent).toContain(String(ds["advisory"]));
  });

  it.each([
    ["analysis_stats_no_stations", "the deck declares no station"],
    ["analysis_stats_no_paths", "the run kept no trajectories"],
  ])("%s: Stations is off with the engine's reason, and Planes is shown", async (scenario, reason) => {
    const { user, store } = await computed(scenario);
    const note = String(resultOf(scenario)["station_note"]);
    expect(note).toContain(reason);
    expect(choice("Stations").getAttribute("aria-disabled")).toBe("true");
    expect(choice("Stations").getAttribute("title")).toBe(note);
    expect(document.querySelector("[data-station-note]")?.textContent).toBe(note);
    await user.click(choice("Stations"));
    expect(store.getState().statsFor).toBe("planes");
    expect(choice("Planes").getAttribute("aria-checked")).toBe("true");
    expect(screen.getByRole("table", { name: "Where the ions ended" })).toBeTruthy();
  });

  it("before a flight: the engine's refusal, no switch", async () => {
    const ctx = await setup({ extra: [fixture("refusal_analysis_stats")] });
    await ctx.user.keyboard("7");
    await ctx.user.click(sectionButton("Stats"));
    await ctx.user.click(screen.getByRole("button", { name: "Compute statistics" }));
    expect((await screen.findByRole("alert")).textContent).toContain("nothing has been flown; run fly.run first");
    expect(screen.queryByRole("radiogroup", { name: "Statistics for" })).toBeNull();
    expect(document.querySelector("[data-spread]")).toBeNull();
  });
});

describe("the station CSV", () => {
  it("is the table as shown at full precision, with the engine's labels and whole units in the header", () => {
    const part = stationPart(two);
    if (part === null) throw new Error("the recorded result carries no station part");
    const csv = stationCsv(part, two["units"] as Row, "run 1", kind).split("\n");
    expect(csv[0]).toBe("# run: run 1");
    expect(csv[1]).toBe(`# ${String(two["station_footnote"])}`);
    expect(csv[2]).toBe('Station,Kind,Plane,Window (mm),Hits (ions),t (us),"FWHM, 11.7–88.3 % width (ns)",R (dimensionless (t / (2 FWHM))),Families');
    const rows = two["stations"] as Row[];
    const lightest = rows[1] as Row;
    expect(csv[4]).toBe(['"100 Da, 1+"', "", "", "", "3 of 3", String(lightest["t_us"]), String(lightest["fwhm_ns"]), String(lightest["R"]), "0"].join(","));
    expect(csv[3]).toBe(`mid,detect,x=9.5 mm,"y=[-2, 2], z=[-2, 2]",6 of 6,mixed masses — see the per-mass rows,,,`);
    expect(csv).toHaveLength(3 + rows.length + 1);
  });

  it("writes a one-hit row's time, and its reason where the width would be", () => {
    const one = (oneHitAnswer().response as { result: Row }).result;
    const part = stationPart(one);
    if (part === null) throw new Error("the result carries no station part");
    const row = (one["stations"] as Row[])[1] as Row;
    const csv = stationCsv(part, one["units"] as Row, "run 1", kind).split("\n");
    expect(csv[4]).toBe(['"100 Da, 1+"', "", "", "", "1 of 3", String(row["t_us"]), `"${ONE_HIT}"`, "", ""].join(","));
  });
});
