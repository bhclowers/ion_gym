// View › Show on a staged assembly (board R6_Assemblies), on the mock
// transport with the recorded two-stage toy (stage 1 'stack' at the origin, a
// seam at x = 18 mm, stage 2 'lens2' posed at +18 mm): Show offers the whole
// assembly and each stage in the engine's words, draws the whole assembly by
// default and says each stage's stamp and state, disables the tools the whole
// assembly does not draw with the engine's reason, sends the subject chosen
// (none for the stage being edited) and never changes the stage being edited;
// a hover on a world path names the ion and the stage it is in. jsdom has no
// WebGL: the views are checked on what they say and send, the hover on the
// pure readout (hover2d).

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { hover2d } from "../shell/ViewPick";
import { cutKeyOf } from "../state/pick";
import { createAppStore } from "../state/store";
import { recordCoords } from "../viewport/pick";
import type { SceneData, ViewInfo } from "../viewport/sceneTypes";
import { pathsOf, resolveArrays } from "../viewport/wire";
import { okFixture, requestsTo, setup, stateOf } from "./helpers";

type Result = Record<string, unknown>;
const result = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const solved = stateOf("assembly_show_solved");
const wholeScene = result("view_scene_assembly") as Result & {
  assembly: { status: string; unavailable: Record<string, string>; stages: { label: string; stamp: string; text: string }[] };
};
const show = solved.assembly?.show;
// The assembly's own queries, the solved whole assembly and the flight's
// paths answered as recorded.
const extra = [
  okFixture("assembly.show", {}, result("assembly_show_solved")),
  okFixture("assembly.seams", {}, result("assembly_seams")),
  okFixture("view.scene", { subject: "assembly" }, wholeScene),
];
const status = () => document.querySelector(".view-status")?.textContent ?? "";
const ready = () => screen.findByRole("radiogroup", { name: show?.label ?? "Show" });

describe("View › Show with an assembly", () => {
  it("offers the whole assembly then each stage, draws the whole assembly by default with each stage's stamp, and disables what it does not draw with the engine's reason", async () => {
    const { mock } = await setup({ mockOptions: { state: solved }, extra, ready });
    const group = await ready();
    const radios = within(group).getAllByRole("radio");
    expect(radios.map((r) => r.textContent)).toEqual(show?.choices.map((c) => c.label));
    expect(radios.map((r) => r.textContent)).toEqual(["Whole assembly", "1 stack", "2 lens2"]);
    expect(within(group).getByRole("radio", { name: "Whole assembly" }).getAttribute("aria-checked")).toBe("true");
    // the whole assembly is asked for, with no cut
    await waitFor(() => expect(requestsTo(mock, "view.scene")[0]).toEqual({ subject: "assembly" }));
    // each stage keeps its own stamp and state, in the engine's words
    await waitFor(() => expect(status()).toContain(wholeScene.assembly.status));
    for (const s of wholeScene.assembly.stages) expect(status()).toContain(`${s.label} at`);
    expect(wholeScene.assembly.stages.map((s) => s.stamp)).toEqual(["SOLVER-DERIVED", "SOLVER-DERIVED"]);
    // the whole assembly draws no field: the engine's words; it is cut by
    // one routine, every stage alike, r-z stages too (board R23 Q6), so
    // its Cut menu is open to the viewer
    const field = document.querySelector("[data-held-off]") as HTMLElement;
    expect(field.getAttribute("title")).toBe(wholeScene.assembly.unavailable["field"]);
    expect(field.textContent).toContain("Whole assembly");
    const cut = screen.getByRole("button", { name: /^Cut/ });
    expect(cut.getAttribute("aria-disabled")).not.toBe("true");
    expect(wholeScene.assembly.unavailable["cut"]).toBeUndefined();
    expect(requestsTo(mock, "view.field")).toEqual([]);
    // the end-on view is not drawn, with the engine's reason (the 3-D view
    // is: R12_Whole_assembly)
    const views = wholeScene["views"] as ViewInfo[];
    const endOn = views.find((v) => v.id === "xy");
    expect(screen.getByRole("tab", { name: new RegExp(`^${endOn?.label}`) }).getAttribute("aria-disabled")).toBe("true");
    // the paths of the flight, asked for with the same subject
    await waitFor(() => expect(requestsTo(mock, "view.paths")[0]).toEqual({ subject: "assembly" }));
  });

  it("shows one stage when chosen, the stage being edited as the loaded deck itself, and never changes the stage being edited", async () => {
    const { mock, user, store } = await setup({ mockOptions: { state: solved }, extra, ready });
    const group = await ready();
    await waitFor(() => expect(requestsTo(mock, "view.scene").length).toBeGreaterThan(0));
    await user.click(within(group).getByRole("radio", { name: "2 lens2" }));
    await waitFor(() => expect(requestsTo(mock, "view.scene").at(-1)).toMatchObject({ subject: "lens2" }));
    expect(within(group).getByRole("radio", { name: "2 lens2" }).getAttribute("aria-checked")).toBe("true");
    await user.click(within(group).getByRole("radio", { name: "1 stack" }));
    // stack is the stage being edited: the loaded deck, no subject
    await waitFor(() => expect("subject" in (requestsTo(mock, "view.scene").at(-1) as Record<string, unknown>)).toBe(false));
    expect(requestsTo(mock, "assembly.select")).toEqual([]);
    expect(store.getState().state?.assembly?.editing).toBe("stack");
  });

  it("keeps a cut set while a stage not being edited is shown under that stage, never the loaded deck's or another subject's", async () => {
    const store = createAppStore(createMockTransport({ state: solved }, extra));
    const s = () => store.getState();
    await s().start();
    const deck = s().state!.deck!;
    expect(s().state?.assembly?.editing).toBe("stack");
    // lens2 is shown, stack is being edited: the cut is lens2's own
    s().setViewShow("lens2");
    expect(s().cutKey()).toBe(cutKeyOf(deck, "lens2"));
    s().setViewCut("x", 21.5);
    s().setViewCut3d({ axis: "x" });
    expect(s().viewCuts[cutKeyOf(deck, "lens2")]).toEqual({ x: 21.5 });
    expect(s().viewCut3d[cutKeyOf(deck, "lens2")]?.axis).toBe("x");
    // the stage being edited (the loaded deck) and the whole assembly keep
    // their own, untouched
    s().setViewShow("stack");
    expect(s().cutKey()).toBe(deck);
    expect(s().viewCuts[deck]).toBeUndefined();
    expect(s().viewCut3d[deck]).toBeUndefined();
    s().setViewShow("assembly");
    expect(s().cutKey()).toBe(cutKeyOf(deck, "assembly"));
    expect(s().viewCuts[s().cutKey()]).toBeUndefined();
    // and lens2 shown again finds its cut
    s().setViewShow("lens2");
    expect(s().viewCuts[s().cutKey()]).toEqual({ x: 21.5 });
  });

  it("names the ion and the stage it is in when the pointer is on a world path", async () => {
    const mock = createMockTransport({}, [okFixture("view.paths", { subject: "assembly" }, result("view_paths_assembly"))]);
    const env = await mock.command("view.paths", { subject: "assembly" });
    if (!env.ok) throw new Error(env.message);
    const paths = pathsOf(await resolveArrays(mock, env.result));
    const stage = paths.arrays?.stage?.data;
    const ion = paths.arrays?.ion?.data;
    expect(paths.stages?.map((s) => s.label)).toEqual(["1 stack", "2 lens2"]);
    const coords = recordCoords(paths, "zr", 2);
    if (stage == null || ion == null || coords === null) throw new Error("view.paths sent no stage, ion or coordinates");
    const view = (wholeScene["views"] as ViewInfo[]).find((v) => v.id === "zr") as ViewInfo;
    const toScreen = (h: number, v: number): [number, number] => [h * 20, -v * 20];
    // a record past the seam, in lens2, at its world position
    const rec = stage.findIndex((k) => k === 1);
    expect(coords[2 * rec]!).toBeGreaterThanOrEqual(18 - 0.05);
    const at = toScreen(coords[2 * rec]!, coords[2 * rec + 1]!);
    const hv = hover2d({ view, scene: wholeScene as unknown as SceneData, section: null, field: null, paths, coords, shown: () => true, toScreen, at, h: coords[2 * rec]!, v: coords[2 * rec + 1]!, precision: 4 });
    expect(hv.record).not.toBeNull();
    expect(hv.lines[0]).toMatch(/^Ion \d+/);
    expect(hv.lines).toContain("Stage: 2 lens2");
    // and one in stack, before the seam
    const first = toScreen(coords[0]!, coords[1]!);
    const h1 = hover2d({ view, scene: wholeScene as unknown as SceneData, section: null, field: null, paths, coords, shown: () => true, toScreen, at: first, h: coords[0]!, v: coords[1]!, precision: 4 });
    expect(h1.lines).toContain("Stage: 1 stack");
  });
});
