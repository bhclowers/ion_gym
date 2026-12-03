// Ions › Beam (board R7_Beam) on the mock transport, every state the board
// lists: no assembly; born from a stage (explained, read-only); a literal
// packet with no stamp; declared; edited; fitted to a curved packet, with
// the curvature warning; a field refused (next to it, in the engine's
// words); applying; Apply refused; and the Beam tab (phase space per plane
// with the declared ellipse) opened by Fit to packet and by Apply. Every
// label, unit, chip and reason asserted here is the engine's recorded text.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { Envelope } from "../protocol/types";
import { okFixture, requestsTo, sectionButton, setup, stateOf, workspaceTab } from "./helpers";

const result = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
const requestArgs = (name: string) => (recordedFixtures[name]?.request as { body: { args: Record<string, unknown> } }).body.args;
const declared = stateOf("assembly_set_seed");
const literal = stateOf("assembly_set_seed_literal");
const SLOW = { timeout: 3000 };

function beamOf(name: string): Fixture {
  return okFixture("assembly.beam", {}, result(name));
}

async function openBeam(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await user.click(workspaceTab("Ions"));
  await user.click(sectionButton("Beam"));
  return screen.getByRole("region", { name: "Ions workspace" });
}

function input(pane: HTMLElement, label: string): HTMLInputElement {
  return within(pane).getByRole("textbox", { name: label }) as HTMLInputElement;
}

describe("Ions › Beam", () => {
  it("is off with no assembly and says why in the engine's words: a click or the arrow keys do not open it", async () => {
    // the engine's refusal of assembly.beam with no assembly, as recorded
    const refusal = recordedFixtures["assembly_beam_no_assembly"] as Fixture;
    const why = (refusal.response as { message: string }).message;
    const { user, store } = await setup({ extra: [refusal] });
    expect(why).toContain("no assembly is loaded");
    const pane = await openBeam(user);
    const tab = sectionButton("Beam");
    expect(tab.getAttribute("aria-disabled")).toBe("true");
    await waitFor(() => expect(tab.getAttribute("title")).toBe(why));
    // the click said why (the status bar's latest line and Activity)
    await user.click(tab);
    expect(store.getState().log?.text).toBe(`Ions › Beam is off: ${why}`);
    // the click opened nothing: Source is still the open section
    expect(tab.getAttribute("aria-selected")).toBe("false");
    expect(sectionButton("Source").getAttribute("aria-selected")).toBe("true");
    expect(pane.querySelector("[data-beam-state]")).toBeNull();
    // Right from Source passes over Beam to Run seed
    sectionButton("Source").focus();
    await user.keyboard("{ArrowRight}");
    expect(sectionButton("Run seed").getAttribute("aria-selected")).toBe("true");
    await user.keyboard("{ArrowLeft}");
    expect(sectionButton("Source").getAttribute("aria-selected")).toBe("true");
  });

  it("open when the assembly closes: the tab goes off and the open pane shows the empty state", async () => {
    const loaded = stateOf("assembly_load");
    const closed = { ...loaded, assembly: null, history_length: loaded.history_length + 1 };
    const { user, store } = await setup({
      mockOptions: { state: loaded },
      extra: [beamOf("assembly_beam_born"), okFixture("assembly.close", {}, { closed: "toy gas stack (2-stage variant)", deck: "toy r-z lens", unsaved: false }, closed)],
    });
    const pane = await openBeam(user);
    expect(sectionButton("Beam").getAttribute("aria-disabled")).toBeNull();
    await waitFor(() => expect(pane.querySelector('[data-beam-state="stage"]')).not.toBeNull());
    await act(async () => store.getState().run("assembly.close", {}));
    const tab = sectionButton("Beam");
    expect(tab.getAttribute("aria-disabled")).toBe("true");
    expect(tab.getAttribute("aria-selected")).toBe("true");
    await waitFor(() => expect(pane.querySelector('[data-beam-state="none"]')?.textContent).toContain("No assembly is loaded"));
  });

  it("explains a beam born from a stage, read-only", async () => {
    const { user } = await setup({ mockOptions: { state: stateOf("assembly_load") }, extra: [beamOf("assembly_beam_born")] });
    const pane = await openBeam(user);
    const note = await waitFor(() => {
      const n = pane.querySelector('[data-beam-state="stage"]');
      if (n === null) throw new Error("not yet");
      return n as HTMLElement;
    });
    expect(note.textContent).toContain("This beam is born from stage 'stack' (beam.from_stage)");
    expect(note.textContent).toContain("The packet is made by flying stack's own source, 4 ions per mass (beam.n)");
    expect(within(note).getByRole("button", { name: "Edit stack's source" })).toBeTruthy();
    expect(within(pane).queryByRole("button", { name: "Apply" })).toBeNull();
  });

  it("shows a declared packet with the engine's labels and emittance, and edits it to a passing declaration", async () => {
    const { user, mock } = await setup({
      mockOptions: { state: declared },
      extra: [
        beamOf("assembly_beam_declared"),
        okFixture("assembly.beam_check", requestArgs("assembly_beam_check"), result("assembly_beam_check")),
        okFixture("assembly.beam_check", requestArgs("assembly_beam_check_edited"), result("assembly_beam_check_edited")),
      ],
    });
    const pane = await openBeam(user);
    await waitFor(() => expect(pane.querySelector("[data-beam-state]")?.getAttribute("data-beam-state")).toBe("declared"), SLOW);
    expect(within(pane).getByText("packet · 200 ions · stamped").getAttribute("class")).toContain("tone-ok");
    const position = within(pane).getByRole("radiogroup", { name: "Position format" });
    expect(within(position).getByRole("radio", { name: "Beam envelope" }).getAttribute("aria-checked")).toBe("true");
    expect(position.textContent).toBe("x, y, zr, θ, zBeam envelope");
    await waitFor(() => expect(pane.querySelector('[data-eps="y"]')?.textContent).toBe("5"));
    expect(pane.querySelector('[data-eps="z"]')?.textContent).toBe("3.987");
    expect(within(pane).getByRole("table", { name: "Envelope planes" }).textContent).toContain("ε (mm·mrad)");
    expect(pane.querySelector("[data-beam-bar]")?.textContent).toContain("No changes");
    expect(within(pane).getByRole("button", { name: "Apply" }).getAttribute("aria-disabled")).toBe("true");
    // Advanced shows every plane field and beta in mm (B5, B7)
    await user.click(within(pane).getByRole("radio", { name: "Advanced" }));
    expect(within(pane).getByRole("table", { name: "Envelope planes" }).textContent).toContain("Mean angle (mrad)");
    expect(pane.textContent).toContain("ε 5 mm·mrad · β 50 mm · α 0");
    expect(within(pane).getByRole("radiogroup", { name: "Direction of travel" })).toBeTruthy();
    await user.click(within(pane).getByRole("radio", { name: "Simple" }));
    // the board's edit: 2000 ions, y divergence 10 → 12 mrad
    fireEvent.change(input(pane, "Ions"), { target: { value: "2000" } });
    fireEvent.change(input(pane, "y divergence, mrad"), { target: { value: "12" } });
    await waitFor(() => expect(pane.querySelector("[data-beam-state]")?.getAttribute("data-beam-state")).toBe("edited"));
    expect(within(pane).getByText("edited, not applied")).toBeTruthy();
    await waitFor(() => expect(pane.querySelector('[data-eps="y"]')?.textContent).toBe("6"));
    expect(pane.querySelector("[data-beam-bar]")?.textContent).toContain(
      "2 changes: Ions 200 → 2000; y divergence 10 → 12 mrad. Apply regenerates 2000 ions and stamps them.",
    );
    expect(within(pane).getByRole("button", { name: "Apply" }).getAttribute("aria-disabled")).toBeNull();
    expect(requestsTo(mock, "assembly.beam_check").at(-1)).toEqual(requestArgs("assembly_beam_check_edited"));
  });

  it("refuses a field next to it in the engine's words, with Apply off", async () => {
    const refused = requestArgs("assembly_beam_check_refused");
    const { user } = await setup({
      mockOptions: { state: declared },
      extra: [beamOf("assembly_beam_declared"), okFixture("assembly.beam_check", requestArgs("assembly_beam_check"), result("assembly_beam_check")), okFixture("assembly.beam_check", refused, result("assembly_beam_check_refused"))],
    });
    const pane = await openBeam(user);
    await waitFor(() => expect(pane.querySelector('[data-eps="y"]')?.textContent).toBe("5"));
    fireEvent.change(input(pane, "y divergence, mrad"), { target: { value: "12" } });
    fireEvent.change(input(pane, "y focus at, mm"), { target: { value: "60" } });
    const err = await waitFor(() => {
      const e = pane.querySelector('[data-refused="planes.y.focus_mm"]');
      if (e === null) throw new Error("not yet");
      return e as HTMLElement;
    });
    expect(err.textContent).toContain("|focus| must be < 41.667 mm for these values.");
    expect(input(pane, "y focus at, mm").getAttribute("aria-invalid")).toBe("true");
    expect(pane.querySelector('[data-eps="y"]')?.textContent).toBe("—");
    expect(pane.querySelector("[data-beam-bar]")?.textContent).toContain("2 changes; y focus at is refused (see the field). Apply is off until it passes.");
    const apply = within(pane).getByRole("button", { name: "Apply" });
    expect(apply.getAttribute("aria-disabled")).toBe("true");
    expect(apply.getAttribute("title")).toBe("y focus at is refused");
  });

  it("applies an edit (applying, then the Beam tab), and shows an Apply refusal in the section", async () => {
    const edited = requestArgs("assembly_set_beam");
    const { user, mock, store } = await setup({
      mockOptions: { state: declared },
      extra: [
        beamOf("assembly_beam_declared"),
        okFixture("assembly.beam_check", requestArgs("assembly_beam_check"), result("assembly_beam_check")),
        okFixture("assembly.beam_check", requestArgs("assembly_beam_check_edited"), result("assembly_beam_check_edited")),
        okFixture("assembly.beam_phase", { scheme: "ion_gym" }, result("assembly_beam_phase")),
        // answers the second Apply (the first is held back below)
        { request: { method: "POST", path: "/api/command", body: { name: "assembly.set_beam", args: edited } }, response: recordedFixtures["refusal_assembly_set_beam"]?.response },
      ],
    });
    const pane = await openBeam(user);
    await waitFor(() => expect(pane.querySelector('[data-eps="y"]')?.textContent).toBe("5"));
    fireEvent.change(input(pane, "Ions"), { target: { value: "2000" } });
    fireEvent.change(input(pane, "y divergence, mrad"), { target: { value: "12" } });
    await waitFor(() => expect(within(pane).getByRole("button", { name: "Apply" }).getAttribute("aria-disabled")).toBeNull());
    // applying: the answer is held back until the test lets it through
    let release: (v: Envelope) => void = () => undefined;
    const real = mock.command.bind(mock);
    mock.command = (name, args) => {
      if (name !== "assembly.set_beam") return real(name, args);
      mock.requests.push({ method: "POST", path: "/api/command", body: { name, args } });
      return new Promise<Envelope>((res) => (release = res));
    };
    await user.click(within(pane).getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(within(pane).getByRole("button", { name: "Applying…" })).toBeTruthy());
    expect(pane.querySelector("[data-beam-state]")?.getAttribute("data-beam-state")).toBe("applying");
    expect(requestsTo(mock, "assembly.set_beam")).toEqual([edited]);
    await act(async () => release(recordedFixtures["assembly_set_beam"]?.response as Envelope));
    const results = screen.getByRole("tablist", { name: "Views and results" });
    await waitFor(() => expect(within(results).getByRole("tab", { name: /^Beam/ }).getAttribute("aria-selected")).toBe("true"));
    expect(store.getState().beamDraft).toBeNull();
    // Apply refused (the assembly declares no ion mass): in the section
    mock.command = real;
    await act(() => store.getState().run("assembly.set_beam", edited));
    const box = await waitFor(() => {
      const b = screen.getByRole("region", { name: "Ions workspace" }).querySelector("[data-apply-refused]");
      if (b === null) throw new Error("not yet");
      return b as HTMLElement;
    });
    expect(box.textContent).toBe(
      "assembly.set_beam refused: mz: the assembly declares no ion mass (beam.mz), and a beam cannot be generated without one: energy, speed and temperature all convert through mass. Set beam.mz in the JSON.",
    );
    expect(store.getState().errors).toEqual([]);
  });

  it("fits a curved literal packet: the form fills, the curvature warns, and the Beam tab draws the rows against the fit", async () => {
    const fittedPhase = requestArgs("assembly_beam_phase_fitted");
    const { user, mock } = await setup({
      mockOptions: { state: literal },
      extra: [
        beamOf("assembly_beam_literal"),
        okFixture("assembly.beam_fit", {}, result("assembly_beam_fit")),
        okFixture("assembly.beam_check", requestArgs("assembly_beam_check_fitted"), result("assembly_beam_check_fitted")),
        okFixture("assembly.beam_phase", fittedPhase, result("assembly_beam_phase_fitted")),
      ],
    });
    const pane = await openBeam(user);
    await waitFor(() => expect(pane.querySelector("[data-beam-state]")?.getAttribute("data-beam-state")).toBe("literal"), SLOW);
    expect(within(pane).getByText("packet · 200 literal rows · no stamp").getAttribute("class")).toContain("tone-warn");
    expect(pane.querySelector("[data-beam-bar]")?.textContent).toContain("This packet is 200 literal rows with no stamp: Fit to packet fills the form from them.");
    await user.click(within(pane).getByRole("button", { name: "Fit to packet" }));
    await waitFor(() => expect(pane.querySelector("[data-beam-state]")?.getAttribute("data-beam-state")).toBe("fitted"));
    const curvature = pane.querySelector("[data-curvature]") as HTMLElement;
    expect(curvature.getAttribute("data-curvature")).toBe("warn");
    expect(curvature.textContent).toContain("Fitted to 200 ions, axis x; curvature y 0.76, z 0.03.");
    expect(curvature.textContent).toContain("The fit describes this packet only approximately (worst curvature 0.76; 0 is an ellipse).");
    expect(pane.querySelector("[data-beam-bar]")?.textContent).toContain("Fitted to the packet: 9 fields filled. Apply regenerates 200 ions from the fit and replaces the packet.");
    expect(within(pane).getByText("fitted, not applied")).toBeTruthy();
    // the Beam tab opened, drawing the rows against the fitted ellipse
    const tab = await screen.findByRole("region", { name: "Beam" });
    await waitFor(() => expect(tab.textContent).toContain("the packet's rows against the fitted ellipse"));
    expect(Array.from(tab.querySelectorAll("figcaption")).map((c) => c.textContent)).toEqual(["y plane · curvature 0.76 (above 0.1)", "z plane · curvature 0.03"]);
    expect(Array.from(tab.querySelectorAll("[data-key]")).map((k) => k.textContent)).toEqual(["200 ions of beam.ions", "the declared ellipse (2σ)"]);
    expect(requestsTo(mock, "assembly.beam_phase")).toContainEqual(fittedPhase);
    await waitFor(() => expect(within(pane).getByRole("button", { name: "Apply" }).getAttribute("aria-disabled")).toBeNull());
    // the table view lists q and q' per ion
    await user.click(within(tab).getByRole("button", { name: "Table" }));
    expect(within(tab).getAllByRole("table")[0]?.querySelectorAll("tbody tr")).toHaveLength(200);
  });
});
