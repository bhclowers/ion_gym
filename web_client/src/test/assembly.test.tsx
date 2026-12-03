// The staged-assembly surfaces of board R6_Assemblies on the mock transport
// (the recorded two-stage toy: the gas stack's stage handing on at a seam to
// the r-z lens): I/O › Assembly (empty, refused, loaded with its stage
// table, beam line, seam and Solve all stages), the top bar's stage
// switcher, Fly › Flight's What flies with the cost stated first, Ions ›
// Source's note on the stage it edits, and the Handoff tab (empty, flown,
// stale). Every chip, reason and count asserted here is the engine's
// recorded text.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { okFixture, requestsTo, sectionButton, setup, stateOf, workspaceTab } from "./helpers";

const result = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
const requestArgs = (name: string) => (recordedFixtures[name]?.request as { body: { args: Record<string, unknown> } }).body.args;
const loaded = stateOf("assembly_load");
const lens2 = stateOf("assembly_select");
const SLOW = { timeout: 3000 };

// The assembly's own queries answered as recorded in one state.
function asm(show: string, seams = "assembly_seams_unsolved"): Fixture[] {
  return [okFixture("assembly.show", {}, result(show)), okFixture("assembly.seams", {}, result(seams))];
}

async function openAssembly(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await user.click(workspaceTab("I/O"));
  await user.click(sectionButton("Assembly"));
}

describe("I/O › Assembly", () => {
  it("explains the empty state, and shows a refused load in the engine's words with the deck kept", async () => {
    const { user, store, mock } = await setup();
    await openAssembly(user);
    const pane = screen.getByRole("region", { name: "I/O workspace" });
    expect(within(pane).getByText("No assembly loaded")).toBeTruthy();
    expect(within(pane).getByRole("button", { name: "Open from Files…" })).toBeTruthy();
    // a document whose birth stage declares no source: refused, shown here
    await act(() => store.getState().run("assembly.load", requestArgs("refusal_assembly_load")));
    const alert = await within(pane).findByRole("alert");
    expect(alert.textContent).toContain("assembly.load refused");
    expect(alert.textContent).toContain("stage 'stack' is the assembly's birth stage (beam.from_stage) but declares no source");
    expect(alert.textContent).toContain("Nothing changed: the deck loaded before stays (toy r-z lens).");
    expect(store.getState().errors).toEqual([]);
    expect(requestsTo(mock, "assembly.load")).toHaveLength(1);
  });

  it("shows the stages, the beam in one line, the seam and Solve all stages with its cost", async () => {
    const { user, mock } = await setup({ mockOptions: { state: loaded }, extra: asm("assembly_show_loaded") });
    await openAssembly(user);
    const table = await screen.findByRole("table", { name: "Stages" });
    const stack = table.querySelector('[data-stage="stack"]') as HTMLElement;
    expect(stack.textContent).toContain("1 stack");
    expect(stack.textContent).toContain("r-z · vacuum");
    expect(stack.textContent).toContain("born here");
    expect(stack.textContent).toContain("x +0.0 mm, no rotation");
    expect(stack.textContent).toContain("exit: x = 18 mm, +x");
    expect(stack.querySelector("[data-field-state]")?.textContent).toBe("not solved");
    expect((within(stack).getByRole("radio", { name: "Edit stack" }) as HTMLInputElement).checked).toBe(true);
    expect(table.querySelector('[data-stage="lens2"]')?.textContent).toContain("final stage: no exit");
    const pane = screen.getByRole("region", { name: "I/O workspace" });
    expect(pane.querySelector("[data-beam-line]")?.textContent).toContain("Born from stack's source (beam.from_stage), 4 ions per mass (beam.n)");
    expect(within(pane).getByRole("button", { name: "Edit in Ions › Beam" })).toBeTruthy();
    await waitFor(() => expect(pane.querySelector('[data-seam="1"] [data-seam-state]')?.getAttribute("data-seam-state")).toBe("unmeasured"));
    expect(pane.querySelector('[data-seam="1"]')?.textContent).toContain("Not measured: needs both stages solved (stack and lens2 are not).");
    expect(pane.querySelector("[data-solve-cost]")?.textContent).toBe(
      "stack: 41 × 11 nodes, est. < 1 s (in the cache); lens2: 41 × 11 nodes, est. < 1 s (in the cache)",
    );
    expect(within(pane).getByText("saved").getAttribute("class")).toContain("tone-plain");
    const solve = within(pane).getByRole("button", { name: "Solve all stages" });
    await user.click(solve);
    await waitFor(() => expect(requestsTo(mock, "assembly.solve")).toEqual([{}]));
    // no stage is switched while the job runs; once it ends, choosing a row
    // makes that stage the one every workspace edits
    expect(within(table).getByRole("radio", { name: "Edit lens2" }).getAttribute("aria-disabled")).toBe("true");
    act(() => mock.finishJob());
    await waitFor(() => expect(within(table).getByRole("radio", { name: "Edit lens2" }).getAttribute("aria-disabled")).toBeNull());
    await user.click(within(table).getByRole("radio", { name: "Edit lens2" }));
    await waitFor(() => expect(requestsTo(mock, "assembly.select")).toEqual([{ stage: "lens2" }]));
  });

  it("states a measured seam, and Solve all stages is off once every stage is solved", async () => {
    const { user } = await setup({ mockOptions: { state: stateOf("assembly_show_solved") }, extra: asm("assembly_show_solved", "assembly_seams") });
    await openAssembly(user);
    const pane = screen.getByRole("region", { name: "I/O workspace" });
    await waitFor(() => expect(pane.querySelector('[data-seam="1"] [data-seam-state]')?.getAttribute("data-seam-state")).toBe("dead"));
    expect(pane.querySelector('[data-seam="1"]')?.textContent).toContain("Dead: worst-case |E| 0.0222 V/mm on the plane (DC 0.0222), limit 1 V/mm.");
    const solve = within(pane).getByRole("button", { name: "Solve all stages" });
    expect(solve.getAttribute("aria-disabled")).toBe("true");
    expect(solve.getAttribute("title")).toBe("every stage is solved for its geometry and drive as they stand");
    expect((await screen.findByRole("table", { name: "Stages" })).querySelector('[data-stage="stack"] [data-field-state]')?.textContent).toBe("solved, 0.5 mm");
  });
});

describe("the top bar with an assembly", () => {
  it("names the assembly and switches the stage being edited from its list", async () => {
    const { user, mock } = await setup({ mockOptions: { state: loaded }, extra: asm("assembly_show_loaded") });
    const bar = screen.getByRole("banner");
    expect(within(bar).getByText("toy gas stack (2-stage variant)")).toBeTruthy();
    expect(within(bar).getByText("assembly · 2 stages · r-z")).toBeTruthy();
    const sw = within(bar).getByRole("button", { name: /Editing/ });
    expect(sw.textContent).toContain("1 stack");
    await user.click(sw);
    const list = within(bar).getByRole("listbox", { name: "Stage to edit" });
    const opts = within(list).getAllByRole("option");
    expect(opts.map((o) => o.getAttribute("data-stage"))).toEqual(["stack", "lens2"]);
    expect(opts[0]?.getAttribute("aria-selected")).toBe("true");
    expect(opts[0]?.textContent).toContain("born here");
    await waitFor(() => expect(opts[1]?.textContent).toContain("r-z · vacuum · x +18.0 mm, no rotation"));
    await user.click(opts[1] as HTMLElement);
    await waitFor(() => expect(requestsTo(mock, "assembly.select")).toEqual([{ stage: "lens2" }]));
    await waitFor(() => expect(within(bar).getByRole("button", { name: /Editing/ }).textContent).toContain("2 lens2"));
  });

  it("the stage list takes the focus on the stage being edited; Down and Up move between the stages, wrapping; Enter picks; Escape gives the focus back", async () => {
    const { user, mock } = await setup({ mockOptions: { state: loaded }, extra: asm("assembly_show_loaded") });
    const bar = screen.getByRole("banner");
    const sw = within(bar).getByRole("button", { name: /Editing/ });
    await user.click(sw);
    const opts = within(within(bar).getByRole("listbox", { name: "Stage to edit" })).getAllByRole("option");
    await waitFor(() => expect(document.activeElement).toBe(opts[0]));
    expect(opts.map((o) => o.getAttribute("tabindex"))).toEqual(["0", "-1"]);
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(opts[1]);
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(opts[0]);
    await user.keyboard("{ArrowUp}");
    expect(document.activeElement).toBe(opts[1]);
    expect(requestsTo(mock, "assembly.select")).toEqual([]);
    await user.keyboard("{Escape}");
    expect(within(bar).queryByRole("listbox")).toBeNull();
    expect(document.activeElement).toBe(sw);
    await user.click(sw);
    await user.keyboard("{ArrowDown}{Enter}");
    await waitFor(() => expect(requestsTo(mock, "assembly.select")).toEqual([{ stage: "lens2" }]));
  });
});

describe("Fly › Flight with an assembly", () => {
  it("chooses what flies, states the cost before flying, and the top bar's Fly flies it", async () => {
    const { user, mock } = await setup({ mockOptions: { state: loaded }, extra: asm("assembly_show_loaded") });
    await user.click(workspaceTab("Fly"));
    const pane = screen.getByRole("region", { name: "Fly workspace" });
    const group = await within(pane).findByRole("radiogroup", { name: "What flies" });
    const whole = within(group).getByRole("radio", { name: /Whole assembly/ });
    expect(whole.getAttribute("aria-checked")).toBe("true");
    expect(whole.textContent).toContain("stack → seam at x = 18 mm → lens2 (assembly.fly)");
    expect(pane.querySelector("[data-fly-before]")?.textContent).toMatch(/^Solves stack and lens2 first: stack: 41 × 11 nodes, est. < 1 s/);
    expect(pane.querySelector("[data-fly-births]")?.textContent).toBe("4 ions per mass (beam.n) from stack's source, posed into the world through stack's pose.");
    // the top bar's Fly flies the whole assembly
    await user.click(within(screen.getByRole("banner")).getByRole("button", { name: "Fly the assembly" }));
    await waitFor(() => expect(requestsTo(mock, "assembly.fly")).toEqual([{}]));
    // this stage alone: fly.run on the stage being edited
    await user.click(within(group).getByRole("radio", { name: /This stage alone: stack/ }));
    expect(pane.querySelector("[data-fly-births]")?.textContent).toContain("stack's own source: disc, 2 ions per mass");
    expect(within(pane).getByRole("button", { name: "Fly stack alone" })).toBeTruthy();
    expect(within(screen.getByRole("banner")).getByRole("button", { name: "Fly the ions" }).getAttribute("data-command")).toBe("fly.run");
  });
});

describe("Fly with an assembly whose birth stage's source is not set", () => {
  it("is off with the engine's reason (assembly fly_why) in the top bar and Fly › Flight", async () => {
    // the recorded assembly with the summary's reason as the engine words it
    // (engine.assembly.fly_refusal; pinned in test_engine_assembly.py)
    const why = "the beam is born from stack's source (beam.from_stage), and stack's ion source is not set (source.is_set is false)";
    const state = { ...loaded, assembly: { ...loaded.assembly!, fly_why: why } };
    const { user } = await setup({ mockOptions: { state }, extra: asm("assembly_show_loaded") });
    const top = within(screen.getByRole("banner")).getByRole("button", { name: "Fly the assembly" });
    expect(top.getAttribute("aria-disabled")).toBe("true");
    expect(top.getAttribute("title")).toBe(why);
    await user.click(workspaceTab("Fly"));
    const pane = screen.getByRole("region", { name: "Fly workspace" });
    const own = await within(pane).findByRole("button", { name: "Fly assembly" });
    expect(own.getAttribute("title")).toBe(why);
    // This stage alone flies fly.run, which the deck's own reason governs
    await user.click(within(pane).getByRole("radio", { name: /This stage alone: stack/ }));
    expect(within(pane).getByRole("button", { name: "Fly stack alone" }).getAttribute("aria-disabled")).toBeNull();
  });
});

describe("Ions › Source with an assembly", () => {
  it("names the stage it edits and says when that stage's source does not fly", async () => {
    const { user } = await setup({ mockOptions: { state: lens2 }, extra: asm("assembly_show_lens2") });
    await user.click(workspaceTab("Ions"));
    const note = await within(screen.getByRole("region", { name: "Ions workspace" })).findByRole("note");
    expect(note.textContent).toContain("The source of stage lens2, the stage being edited.");
    await waitFor(() => expect(note.textContent).toContain("lens2's own source does not fly in the assembly: the beam is born from stack's source."));
  });
});

describe("the Handoff tab", () => {
  it("says what fills it before an assembly flight", async () => {
    const { user } = await setup({ mockOptions: { state: loaded }, extra: asm("assembly_show_loaded") });
    await user.click(screen.getByRole("tab", { name: /^Handoff/ }));
    expect((await screen.findByText(/^No assembly flight yet/)).getAttribute("data-handoff")).toBe("empty");
  });

  it("counts every stage over the whole packet, states the seam, and marks a stale flight", async () => {
    const flown = result("assembly_show_flown") as { handoff: Record<string, unknown> };
    const { user } = await setup({ mockOptions: { state: stateOf("assembly_show_flown") }, extra: asm("assembly_show_flown", "assembly_seams") });
    await user.click(screen.getByRole("tab", { name: /^Handoff/ }));
    const tab = await screen.findByRole("region", { name: "Handoff" });
    const stages = within(tab).getByRole("table", { name: "Stages" });
    const cells = (stage: string) => Array.from(stages.querySelectorAll(`[data-stage="${stage}"] [data-col]`)).map((c) => c.textContent);
    expect(cells("stack")).toEqual(["4", "4", "0", "0", "0"]);
    expect(cells("lens2")).toEqual(["4", "—", "4", "0", "0"]);
    expect(within(tab).getByText("Transmitted (detected): 4 of 4 (100 %).")).toBeTruthy();
    expect(within(tab).getByRole("table", { name: "Seams" }).textContent).toContain("0.0222 V/mm");
    expect(tab.getAttribute("data-handoff")).toBe("current");
    expect(within(tab).getByText("assembly.fly")).toBeTruthy();
    // a stage changed since: the result is kept and marked stale
    const stale = { ...flown, handoff: { ...flown.handoff, stale: true, reason: "lens2 changed since this flight (a re-weight): the result is kept and marked stale; fly again to update" } };
    const s2 = await setup({ mockOptions: { state: stateOf("assembly_show_flown") }, extra: [okFixture("assembly.show", {}, stale), okFixture("assembly.seams", {}, result("assembly_seams"))] });
    const tabs = screen.getAllByRole("tab", { name: /^Handoff/ });
    await s2.user.click(tabs[tabs.length - 1] as HTMLElement);
    await waitFor(() => expect(screen.getAllByRole("region", { name: "Handoff" }).some((r) => r.getAttribute("data-handoff") === "stale")).toBe(true), SLOW);
    expect(screen.getByText(/^lens2 changed since this flight \(a re-weight\)/)).toBeTruthy();
    expect(screen.getByText("STALE")).toBeTruthy();
  });
});
