// Live paths (board R8_Live_paths) and the path density (board R8_Density):
// the batches a flight's progress brings, joined by the engine's series
// keys and asked at most once a second; the status line's fate counts in
// the engine's words and the caption's badge; Last run Hidden; Draw as
// Density with its species, the field off while it draws, and a refusal in
// the engine's words. On the mock transport with the recorded toy-deck
// fixtures (the r-z lens and its run); a live batch is the recorded
// view.paths answer with the live statement the engine adds.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { JobInfo } from "../protocol/types";
import { scaleChoice } from "../state/colorChoices";
import { LIVE_MIN_GAP_MS, liveDue, mergeLive, type LiveEntry } from "../state/livePaths";
import { PATH_TOKENS } from "../state/pathLook";
import { densityStops } from "../state/pathColors";
import type { PathsData } from "../viewport/sceneTypes";
import { okFixture, requestsTo, setup } from "./helpers";

type Result = Record<string, unknown>;
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const byMass = resultOf("view_paths");
const density = resultOf("view_density") as Result & { status: string; species: { choices: { id: string; label: string }[] } };
const densityOne = resultOf("view_density_species") as Result & { status: string };
const densityRefusal = (recordedFixtures["refusal_view_density_species"]?.response as { message: string }).message;

const LIVE_RUN = "toy r-z lens [00:00:01]";
const status = () => document.querySelector(".view-status")?.textContent ?? "";
const badges = () => Array.from(document.querySelectorAll("[data-live]")).map((b) => b.textContent);

// A fly.run progress event as dispatch.progress sends it.
function flying(done: number, total: number, fates: Record<string, number>): JobInfo {
  return { name: "fly.run", status: "running", progress: { done, total, elapsed_s: 0.4, fates, live: { run: LIVE_RUN, done, total, keep_traj: true, note: null } } };
}

// The recorded paths as the live batch of `done` finished ions.
function liveBatch(since: number, done: number): Result {
  return { ...byMass, run: LIVE_RUN, live: { run: LIVE_RUN, done, total: 3, since, batch: done - since, stored: false, j: 1, k: 1, fates: {}, note: "" } };
}

describe("live paths", () => {
  it("each progress report with more finished ions asks for the batch since the one held, at most once a second; the status line counts the fates in the engine's words and each caption says not stored", async () => {
    const { mock, user } = await setup({ extra: [okFixture("view.paths", { live: true }, liveBatch(0, 2)), okFixture("view.paths", { live: true, since: 2 }, liveBatch(2, 3))] });
    await waitFor(() => expect(status()).toContain("Run"));
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    act(() => mock.push({ event: "job", data: flying(2, 3, { "bounding plane": 2 }) }));
    await waitFor(() => expect(badges()[0]).toBe("LIVE, NOT STORED · 2 OF 3"));
    expect(requestsTo(mock, "view.paths").filter((a) => (a as { live?: boolean }).live === true)).toEqual([{ live: true }]);
    expect(status()).toContain(`Flying run “${LIVE_RUN}”: 2 of 3 ions (2 bounding plane)`);
    expect(status()).toContain("view.paths live, not stored");
    expect(status()).toContain("the last run dimmed");
    // a report inside the second asks for nothing
    act(() => mock.push({ event: "job", data: flying(3, 3, { "bounding plane": 3 }) }));
    expect(requestsTo(mock, "view.paths").filter((a) => (a as { live?: boolean }).live === true)).toHaveLength(1);
    await waitFor(() => expect(status()).toContain("3 of 3 ions (3 bounding plane)"));
    act(() => mock.finishJob());
    await waitFor(() => expect(badges()).toEqual([]));
    expect(status()).not.toContain("Flying");
  });

  it("Last run is the theme's choices, Dimmed to start; Hidden says so on the status line", async () => {
    const { mock, store, user } = await setup({ extra: [okFixture("view.paths", { live: true }, liveBatch(0, 2))] });
    await waitFor(() => expect(status()).toContain("Run"));
    await user.click(await screen.findByRole("button", { name: "Paths: by mass" }));
    const menu = await screen.findByRole("dialog", { name: "Paths" });
    const last = within(menu).getByRole("radiogroup", { name: PATH_TOKENS.last_run.label });
    expect(within(last).getAllByRole("radio").map((r) => r.textContent)).toEqual(PATH_TOKENS.last_run.choices.map((c) => c.label));
    expect(within(last).getByRole("radio", { name: "Dimmed" }).getAttribute("aria-checked")).toBe("true");
    await user.click(within(last).getByRole("radio", { name: "Hidden" }));
    expect(store.getState().pathLook().lastRun).toBe("hidden");
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    act(() => mock.push({ event: "job", data: flying(2, 3, { "bounding plane": 2 }) }));
    await waitFor(() => expect(status()).toContain("the last run hidden"));
    act(() => mock.finishJob());
  });

  it("batches are joined: positions appended, offsets continued, each series matched by the engine's key", () => {
    const nd = <T,>(data: T, shape: number[]) => ({ data, shape });
    const batch = (keys: string[], series: number[], xs: number[]): PathsData => ({
      run: "r",
      geometry_key: "k",
      field_key: "k",
      drawable: true,
      reason: null,
      n_paths: series.length,
      series_info: keys.map((key) => ({ key, label: key, color: { light: "#000000", dark: "#ffffff" } })),
      fate_names: { "1": "boundary exit" },
      end_marks: { "1": "dot" },
      arrays: {
        positions: nd(new Float32Array(xs.flatMap((x) => [x, 0, 0])), [xs.length, 3]),
        derived: { r: nd(new Float32Array(xs), [xs.length]) },
        offsets: nd(new Int32Array(series.map((_s, i) => i).concat(series.length)), [series.length + 1]),
        series: nd(new Int16Array(series), [series.length]),
        fate: nd(new Int16Array(series.map(() => 1)), [series.length]),
        values: null,
      },
    });
    const a = batch(["100"], [0], [1]);
    const b = batch(["200", "100"], [0, 1], [2, 3]);
    const m = mergeLive(a, b);
    expect(m.series_info?.map((s) => s.key)).toEqual(["100", "200"]);
    expect(Array.from(m.arrays?.series.data ?? [])).toEqual([0, 1, 0]);
    expect(Array.from(m.arrays?.offsets.data ?? [])).toEqual([0, 1, 2, 3]);
    expect(Array.from(m.arrays?.derived["r"]?.data ?? [])).toEqual([1, 2, 3]);
    expect(m.n_paths).toBe(3);
    // another run's batch starts afresh
    expect(mergeLive(a, { ...b, run: "s" })).toEqual({ ...b, run: "s" });
  });

  it("a request is due only for more finished ions, none in flight, none refused, a second after the last", () => {
    const p = { run: "r", done: 4, total: 10, keep_traj: true, note: null };
    const e: LiveEntry = { run: "r", key: "{}", held: 2, status: "ok", paths: null, problem: null, refused: false, askedAt: 0 };
    expect(liveDue(null, p, 0)).toBe(true);
    expect(liveDue(e, p, LIVE_MIN_GAP_MS)).toBe(true);
    expect(liveDue(e, p, LIVE_MIN_GAP_MS - 1)).toBe(false);
    expect(liveDue({ ...e, held: 4 }, p, LIVE_MIN_GAP_MS)).toBe(false);
    expect(liveDue({ ...e, status: "asking" }, p, LIVE_MIN_GAP_MS)).toBe(false);
    expect(liveDue({ ...e, refused: true }, p, LIVE_MIN_GAP_MS)).toBe(false);
    expect(liveDue(null, { ...p, keep_traj: false }, 0)).toBe(false);
  });
});

describe("the path density", () => {
  it("Draw as Density asks view.density; the status line is the engine's; the field is off while it draws; the species are the engine's and asked by key", async () => {
    const { mock, user } = await setup();
    await waitFor(() => expect(status()).toContain("Run"));
    await user.click(await screen.findByRole("button", { name: "Paths: by mass" }));
    const menu = await screen.findByRole("dialog", { name: "Paths" });
    const draw = within(menu).getByRole("radiogroup", { name: PATH_TOKENS.draw_as.label });
    expect(within(draw).getAllByRole("radio").map((r) => r.textContent)).toEqual(PATH_TOKENS.draw_as.choices.map((c) => c.label));
    await user.click(within(draw).getByRole("radio", { name: "Density" }));
    await waitFor(() => expect(status()).toContain(density.status));
    expect(requestsTo(mock, "view.density")).toEqual([{}]);
    const field = screen.getByRole("button", { name: `Field: Off (${PATH_TOKENS.draw_as.field_off})` });
    expect(field.getAttribute("aria-disabled")).toBe("true");
    expect(requestsTo(mock, "view.field").length).toBeGreaterThan(0);
    const fieldAsked = requestsTo(mock, "view.field").length;
    const species = within(menu).getByRole("radiogroup", { name: PATH_TOKENS.species.label });
    expect(within(species).getAllByRole("radio").map((r) => r.textContent)).toEqual(density.species.choices.map((c) => c.label));
    await user.click(within(species).getByRole("radio", { name: density.species.choices[1]!.label }));
    await waitFor(() => expect(status()).toContain(densityOne.status));
    expect(requestsTo(mock, "view.density").at(-1)).toEqual({ species: density.species.choices[1]!.id });
    expect(requestsTo(mock, "view.field").length).toBe(fieldAsked);
    // back to Paths: the field returns
    await user.click(within(draw).getByRole("radio", { name: "Paths" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: `Field: Off (${PATH_TOKENS.draw_as.field_off})` })).toBeNull());
  });

  it("a species the run does not hold: the engine's refusal on the status line and beside the choice", async () => {
    const { store } = await setup();
    await waitFor(() => expect(status()).toContain("Run"));
    act(() => store.getState().setPathLook({ drawAs: "density", species: "300" }));
    await waitFor(() => expect(status()).toBe(densityRefusal));
    expect(screen.getByRole("button", { name: "Paths: density (refused)" })).toBeTruthy();
  });

  it("the density's stops are the viewer's Magnitude choice's density version", () => {
    for (const mode of ["light", "dark"] as const) {
      expect(densityStops("density", mode, { plotPalette: "ion_gym", pathPalette: "same", magnitude: "viridis", signed: "blue_red" })).toEqual(scaleChoice("magnitude", { plotPalette: "ion_gym", pathPalette: "same", magnitude: "viridis", signed: "blue_red" }).density?.[mode]);
    }
    expect(densityStops("magnitude", "light", { plotPalette: "ion_gym", pathPalette: "same", magnitude: "plasma", signed: "blue_red" })).toBeNull();
  });
});
