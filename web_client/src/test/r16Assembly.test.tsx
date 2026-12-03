// Revision 16 on the mock transport, the assembly's tabs (the recorded
// two-stage toy assembly): a refused assembly.fly while a flight is held
// shows in the Handoff tab, above the held flight (the defect queued with
// the R16 boards); closing the assembly drops what the client held for it,
// its Handoff and Beam entries and the Beam draft, while the stage deck's
// own results stay (board R16_Assembly_close, Q1 ruled B).

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { EngineState } from "../protocol/types";
import { createAppStore } from "../state/store";
import { okFixture, setup, stateOf } from "./helpers";

const result = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
const flown = stateOf("assembly_show_flown");

function asmFixtures(): Fixture[] {
  return [okFixture("assembly.show", {}, result("assembly_show_flown")), okFixture("assembly.seams", {}, result("assembly_seams"))];
}

// assembly.fly refused when it is submitted, in the engine's words (the
// session's one-job rule: another front end's job is running).
const REFUSAL = "assembly.fly: field.solve is already running";
const refusedFly: Fixture = { request: { method: "POST", path: "/api/job", body: { name: "assembly.fly", args: {} } }, response: { ok: false, kind: "refused", command: "assembly.fly", message: REFUSAL } };

describe("the Handoff tab with a flight held", () => {
  it("shows a refused assembly.fly at its top, in the engine's words, above the held flight drawn as the engine states it", async () => {
    const { user, store } = await setup({ mockOptions: { state: flown }, extra: [...asmFixtures(), refusedFly] });
    await user.click(screen.getByRole("tab", { name: /^Handoff/ }));
    const tab = await screen.findByRole("region", { name: "Handoff" });
    await waitFor(() => expect(tab.getAttribute("data-handoff")).toBe("current"));
    await act(async () => {
      await store.getState().run("assembly.fly", {});
    });
    const shown = await screen.findByRole("region", { name: "Handoff" });
    const alert = within(shown).getByRole("alert");
    expect(alert.textContent).toBe(REFUSAL);
    // above the held flight, which the refusal does not change: still the
    // engine's current flight (it gives no reason to dim it)
    const table = within(shown).getByRole("table", { name: "Stages" });
    expect(alert.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(shown.getAttribute("data-handoff")).toBe("current");
    expect(within(shown).getByText("assembly.fly")).toBeTruthy();
  });
});

describe("closing an assembly (R16_Assembly_close, Q1 ruled B)", () => {
  function closedState(s: EngineState): EngineState {
    return { ...s, assembly: null, history_length: s.history_length + 1, can_undo: true };
  }

  it("drops the client's Handoff and Beam entries and the Beam draft when the state says no assembly is open; the stage deck's own results stay", async () => {
    const mock = createMockTransport({ state: flown }, asmFixtures());
    const store = createAppStore(mock);
    await store.getState().start();
    const s = () => store.getState();
    const held = { command: "analysis.stats", result: { kept: true } };
    const draft = { edited: true } as unknown as Parameters<ReturnType<typeof store.getState>["setBeamDraft"]>[0];
    const fill = () => {
      store.setState({ results: { ...s().results, handoff: { command: "assembly.fly", result: { run: "x" } }, beam: { command: "assembly.beam_phase", result: {} }, stats: held } });
      s().setBeamDraft(draft);
    };
    fill();
    // an edit with the assembly still open keeps them
    mock.push({ event: "state", data: { ...flown, history_length: flown.history_length + 1, can_undo: true } });
    expect(s().results.handoff).toBeDefined();
    expect(s().results.beam).toBeDefined();
    expect(s().beamDraft).toBe(draft);
    // the close: an edit (deck_serial unchanged), no assembly open
    mock.push({ event: "state", data: closedState(flown) });
    expect(s().state?.deck_serial).toBe(flown.deck_serial);
    expect(s().results.handoff).toBeUndefined();
    expect(s().results.beam).toBeUndefined();
    expect(s().beamDraft).toBeNull();
    // the stage deck is still loaded: its own results stay
    expect(s().results.stats).toEqual(held);
    // an Undo that reopens it brings back the assembly, not what the client
    // held for it
    mock.push({ event: "state", data: { ...flown, history_length: flown.history_length + 2, can_undo: true } });
    expect(s().state?.assembly).not.toBeNull();
    expect(s().results.handoff).toBeUndefined();
    expect(s().beamDraft).toBeNull();
  });
});
