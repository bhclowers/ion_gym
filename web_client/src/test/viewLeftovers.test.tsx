// The View's leftovers (board R11 View leftovers), in the states the board
// lists: corner brackets on a picked electrode (both halves on r-z; hover
// keeps the heavier outline); hover on an r-z end-on view naming every ring
// under the pointer in the engine's axial order, with its note; a refused
// view.scene for the same deck keeping the last views under a banner; and
// the Paths menu on a first flight's live paths. On the mock transport with
// the recorded toy-deck fixtures (the r-z lens and its run); jsdom has no
// WebGL, so marks are read from the overlay and the layers handed over.

import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { JobInfo } from "../protocol/types";
import { BRACKET_ARM_PX, BRACKET_GAP_PX, END_ON_NAMES, bracketBoxes, bracketPath, hover2d } from "../shell/ViewPick";
import { labelsAtMesh } from "../viewport/pick";
import type { PathsData, SceneData, Section2d } from "../viewport/sceneTypes";
import { REFUSED_KEPT } from "../viewport/status";
import { einzelState, okFixture, requestsTo, setup } from "./helpers";

type Result = Record<string, unknown>;
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const byMass = resultOf("view_paths");
const status = () => document.querySelector(".view-status")?.textContent ?? "";

async function drawn(opts: Parameters<typeof setup>[0] = {}) {
  const ctx = await setup(opts);
  await waitFor(() => expect(ctx.store.getState().viewScene?.status).toBe("ok"));
  const scene = ctx.store.getState().viewScene?.scene as SceneData;
  return { ...ctx, scene };
}

afterEach(() => vi.restoreAllMocks());

describe("a picked electrode's corner brackets", () => {
  it("one box per piece of its solved outline (an r-z section's two halves), a loop inside another not again; four corners outside the box", async () => {
    const { scene } = await drawn();
    const section = scene.arrays.sections["zr"]!;
    const centre = scene.electrodes.find((e) => e.name === "centre")!;
    const boxes = bracketBoxes(section, centre.label);
    expect(boxes).toHaveLength(2);
    const [a, b] = [boxes[0]!, boxes[1]!];
    // the two halves mirror each other about the axis
    expect([a[0], a[1]]).toEqual([b[0], b[1]]);
    expect(a[2]).toBeCloseTo(-b[3]!, 5);
    expect(bracketBoxes(section, null)).toEqual([]);
    // a hole's loop inside the outer one, and a repeat, add no box
    const runs = (pts: number[], offs: number[], labs: number[]): Section2d => ({
      ...section,
      runs: { points: { data: new Float32Array(pts), shape: [pts.length / 2, 2] }, offsets: { data: new Int32Array(offs), shape: [offs.length] }, labels: { data: new Int16Array(labs), shape: [labs.length] } },
    });
    const outer = [0, 0, 4, 0, 4, 4, 0, 4, 0, 0];
    const hole = [1, 1, 2, 1, 2, 2, 1, 2, 1, 1];
    expect(bracketBoxes(runs([...outer, ...hole, ...outer], [0, 5, 10, 15], [7, 7, 7]), 7)).toEqual([[0, 4, 0, 4]]);
    // the corners: BRACKET_GAP_PX outside, arms BRACKET_ARM_PX
    const d = bracketPath([10, 40], [50, 20]);
    const g = BRACKET_GAP_PX;
    const k = BRACKET_ARM_PX;
    expect(d.startsWith(`M${10 - g} ${20 - g + k}V${20 - g}H${10 - g + k}`)).toBe(true);
    expect(d).toContain(`M${50 + g} ${40 + g - k}V${40 + g}`);
  });

  it("drawn in the views while the electrode is selected, gone when it is cleared", async () => {
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      const w = this.classList.contains("view-plot") ? 400 : 0;
      return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: w, width: w, height: w, toJSON: () => ({}) } as DOMRect;
    });
    const { store, scene } = await drawn();
    const zr = scene.views.find((v) => v.id === "zr")!;
    const fig = () => screen.getByRole("figure", { name: `${zr.label} view` });
    const marks = () => fig().querySelectorAll("[data-bracket]").length;
    expect(marks()).toBe(0);
    act(() => store.getState().select({ kind: "electrode", name: "centre" }));
    await waitFor(() => expect(marks()).toBe(2));
    act(() => store.getState().select(null));
    await waitFor(() => expect(marks()).toBe(0));
  });
});

describe("hover on an r-z end-on view", () => {
  it("names every ring under the pointer in the engine's axial order, at the radius shown, with the engine's note; past eight names, and n more", async () => {
    const { scene, mock } = await drawn();
    const sent = mock.requests.length;
    const view = scene.views.find((v) => v.id === "xy")!;
    const section = scene.arrays.sections["xy"]!;
    const hov = section.hover!;
    expect(hov.note).not.toBeNull();
    const base = { view, scene, field: null, paths: null, coords: null, shown: () => true, toScreen: (h: number, v: number): [number, number] => [h, v], precision: 4 };
    // r 3.2 mm: every tube's ring of the toy lens (r 3 to 4, 2.5 to 3.5, 3 to 4)
    const under = labelsAtMesh(section, 3.2, 0);
    expect(under.length).toBe(3);
    const name = (l: number) => scene.electrodes.find((e) => e.label === l)!.name;
    const at = hover2d({ ...base, section, at: [0, 0], h: 3.2, v: 0 });
    expect(at.lines).toEqual([`x 3.2, y 0 mm · ${hov.radius} 3.2 mm: ${hov.axial_order.filter((l) => under.includes(l)).map(name).join(", ")} (${hov.note})`]);
    // the engine's order, not the labels'
    const reversed = { ...section, hover: { ...hov, axial_order: [...hov.axial_order].reverse() } };
    expect(hover2d({ ...base, section: reversed, at: [0, 0], h: 3.2, v: 0 }).lines[0]).toContain(`: ${[...under].sort((a, b) => b - a).map(name).join(", ")} (`);
    // at one axial node: no note
    const one = hover2d({ ...base, section: { ...section, hover: { ...hov, note: null } }, at: [0, 0], h: 3.2, v: 0 });
    expect(one.lines[0]!.endsWith(")")).toBe(false);
    // in the bore: no ring, the position only
    expect(labelsAtMesh(section, 0.5, 0)).toEqual([]);
    // past END_ON_NAMES names: "and n more"
    const many = Array.from({ length: END_ON_NAMES + 3 }, (_, i) => i + 1);
    // one triangle per label, all over the same place
    const pos = many.flatMap(() => [0, 0, 10, 0, 0, 10]);
    const big: Section2d = {
      ...section,
      positions: { data: new Float32Array(pos), shape: [pos.length / 2, 2] },
      index: { data: new Uint32Array(many.flatMap((_, t) => [3 * t, 3 * t + 1, 3 * t + 2])), shape: [many.length, 3] },
      triLabel: { data: new Int16Array(many), shape: [many.length] },
      hover: { radius: "r", axial_order: many, note: null },
    };
    const sc = { ...scene, electrodes: many.map((l) => ({ ...scene.electrodes[0]!, label: l, name: `ring_${l}` })) };
    expect(hover2d({ ...base, scene: sc, section: big, at: [0, 0], h: 1, v: 1 }).lines[0]).toContain(`ring_${END_ON_NAMES} and 3 more`);
    expect(mock.requests.length).toBe(sent);
  });
});

describe("a refused view.scene for the same deck", () => {
  it("keeps the last views drawn, the engine's refusal in a banner over them and the status line saying so", async () => {
    const { mock, store, scene } = await drawn();
    const why = "the z cut at 30 mm is outside the domain (0 to 20 mm on z)";
    const answer = mock.command.bind(mock);
    mock.command = (name, args) => (name === "view.scene" ? Promise.resolve({ ok: false, kind: "refused", command: name, message: `view.scene: ${why}` }) : answer(name, args));
    act(() => store.getState().setViewCut3d({ opening: "half" }));
    await waitFor(() => expect(store.getState().viewScene?.status).toBe("error"));
    expect(store.getState().viewScene?.scene).toBe(scene);
    await waitFor(() => expect(document.querySelector('[data-banner="refused"]')?.textContent).toBe(`view.scene refused: ${why} The last views stay drawn.`));
    expect(document.querySelectorAll(".view-tile").length).toBe(scene.views.length);
    expect(status().startsWith(REFUSED_KEPT)).toBe(true);
    expect(requestsTo(mock, "view.scene").length).toBeGreaterThan(0);
    // a new deck (its deck_serial moved), even of the same name: cleared,
    // the refusal where the tiles were
    const st = store.getState().state!;
    act(() => mock.push({ event: "state", data: { ...st, deck_serial: st.deck_serial + 1, history_length: st.history_length + 1 } }));
    await waitFor(() => expect(document.querySelectorAll(".view-tile").length).toBe(0));
    expect(store.getState().viewScene?.scene).toBeNull();
    expect(document.querySelector('[data-banner="refused"]')).toBeNull();
  });
});

describe("the Paths menu during a first flight", () => {
  const LIVE_RUN = "toy r-z lens [00:00:01]";
  const channelWhy = "live paths are colored by mass, fate or one color: a recorded channel's range is known only when the run lands";
  const flying = (done: number): JobInfo => ({ name: "fly.run", status: "running", progress: { done, total: 3, elapsed_s: 0.4, fates: {}, live: { run: LIVE_RUN, done, total: 3, keep_traj: true, note: null } } });
  const batch = (done: number, colorBy = "mass"): Result => ({
    ...byMass,
    run: LIVE_RUN,
    color_by: colorBy,
    live: { run: LIVE_RUN, done, total: 3, since: 0, batch: done, stored: false, j: 1, k: 1, fates: {}, note: "", disabled: { channel: channelWhy, density: "no run is stored" } },
  });

  it("disabled while the first batch is read, then open on the live paths: the density and a recorded channel off with the engine's reasons; Color by asks view.paths live again for every finished ion", async () => {
    const state = { ...einzelState, runs: [], active: null, active_why: "no run is stored" };
    const { mock, store, user } = await setup({
      mockOptions: { state },
      extra: [okFixture("view.paths", { live: true }, batch(2)), okFixture("view.paths", { live: true, color_by: "fate" }, batch(2, "fate"))],
    });
    await waitFor(() => expect(store.getState().viewScene?.status).toBe("ok"));
    const button = () => screen.getByRole("button", { name: /^Paths: / });
    expect(button().getAttribute("title")).toBe("no run is stored");
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    act(() => mock.push({ event: "job", data: flying(0) }));
    await waitFor(() => expect(button().getAttribute("title")).toBe("the live paths are being read (view.paths live)"));
    act(() => mock.push({ event: "job", data: flying(2) }));
    await waitFor(() => expect(button().getAttribute("aria-disabled")).toBeNull());
    expect(button().textContent).toMatch(/, live$/);
    await user.click(button());
    const menu = await screen.findByRole("dialog", { name: "Paths" });
    const density = within(menu).getByRole("radio", { name: "Density" });
    expect(density.getAttribute("aria-disabled")).toBe("true");
    expect(density.getAttribute("title")).toBe("no run is stored");
    const channel = within(menu).getByRole("radio", { name: "Recorded channel" });
    expect(channel.getAttribute("aria-disabled")).toBe("true");
    expect(channel.getAttribute("title")).toBe(channelWhy);
    expect(menu.querySelector('[data-live-note="last-run"]')?.textContent).toBe("no stored run yet: applies from the next flight");
    expect(menu.querySelector("[data-live-foot]")?.textContent).toContain("re-read the 2 finished ions, then follow the flight");
    // a disabled choice does nothing
    await user.click(channel);
    expect(store.getState().pathLook().colorBy).toBe("mass");
    // Fate: asked of view.paths live again (from the first ion), at most one
    // a second: the batch held was asked long enough ago
    act(() => store.setState({ viewLive: { ...store.getState().viewLive!, askedAt: 0 } }));
    await user.click(within(menu).getByRole("radio", { name: "Fate" }));
    await waitFor(() => expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ color_by: "fate", live: true }));
    await waitFor(() => expect((store.getState().viewLive?.paths as PathsData | null)?.color_by).toBe("fate"));
    act(() => mock.finishJob());
  });
});
