// A new deck clears every result computed from the deck it replaces: Plot,
// Stats, Thermal, Hotspots and Impact, the PE surface, and an assembly's
// Handoff and Beam. A new deck is the engine's to say: the state's
// deck_serial moves when a command replaces the deck (Load, an example or a
// file through deck.load, the JSON text through deck.load_json,
// assembly.load, a saved field with its own deck through field.open,
// session.revert_launch), whichever client of the session ran it. A deck
// edit, its Undo and Redo, selecting another stage of the assembly, and
// loading a field or a run into the loaded deck (field.load, run.load) do
// not move it; nor is the Result tab (the last command's answer) cleared. An
// analysis answer that arrives after a new deck is not shown.

import { describe, expect, it } from "vitest";
import { createMockTransport } from "../protocol/fixtures";
import type { EngineState } from "../protocol/types";
import type { ResultTabId } from "../state/results";
import { createAppStore } from "../state/store";
import { edited, einzelState, okFixture } from "./helpers";

// Each tab holds whatever the engine answered; this test reads only whether
// it holds one. The assembly's flight is a job, so its Handoff is put in the
// store as its job's end would.
const RUN: readonly [ResultTabId, string][] = [
  ["plot", "analysis.plot"],
  ["stats", "analysis.stats"],
  ["thermal", "analysis.thermal"],
  ["hotspots", "analysis.hotspots"],
  ["impact", "analysis.impact"],
  ["pe", "physics.pe_surface"],
  ["beam", "assembly.beam_phase"],
];
const ANSWER = (tab: string) => ({ title: `the ${tab} answer` });
const TABS: readonly ResultTabId[] = [...RUN.map(([t]) => t), "handoff"];
const OTHER_PATH = "<repo>/examples/other_deck.json";
const OTHER_ASSEMBLY = "<repo>/examples/other_assembly.json";
const OTHER_TEXT = '{"name": "other"}';
const OTHER_FIELD = "<repo>/outputs/fields/other_deck__0123abcd.field.npz";
const RUN_FILE = "<repo>/outputs/trajectories/lens.traj.npz";
const DC = { electrode: "centre", volts: 120 };
const STAGE = { stage: "second" };

// The state after the n-th new deck since the recorded one: the engine's
// deck_serial moved n times.
const newDeck = (n: number): EngineState => ({
  ...einzelState,
  deck: "other deck",
  deck_serial: einzelState.deck_serial + n,
  history_length: einzelState.history_length + n,
  can_undo: true,
});

function setupStore() {
  const loaded = newDeck(1);
  const edit = edited(loaded);
  const mock = createMockTransport({}, [
    ...RUN.map(([tab, name]) => okFixture(name, {}, ANSWER(tab))),
    okFixture("deck.load", { path: OTHER_PATH }, { name: "other deck" }, loaded),
    okFixture("deck.load_json", { text: OTHER_TEXT }, { name: "other deck" }, edited(newDeck(2))),
    okFixture("assembly.load", { path: OTHER_ASSEMBLY }, { name: "other assembly" }, newDeck(3)),
    okFixture("session.revert_launch", {}, { name: "launch deck" }, newDeck(4)),
    okFixture("drive.set_dc", DC, { electrode: "centre", volts: 120 }, edit),
    okFixture("session.undo", {}, { undone: "drive.set_dc" }, loaded),
    okFixture("session.redo", {}, { redone: "drive.set_dc" }, edit),
    okFixture("assembly.select", STAGE, { stage: "second" }, loaded),
    okFixture("field.open", { path: OTHER_FIELD }, { name: "other deck", key: "0123abcd", path: OTHER_FIELD }, newDeck(5)),
    okFixture("field.load", { path: OTHER_FIELD }, { key: "0123abcd", path: OTHER_FIELD }, loaded),
    okFixture("run.load", { path: RUN_FILE }, { name: "loaded: lens", n_ions: 10, n_without_summary: 0, warning: null }, loaded),
  ]);
  return { mock, store: createAppStore(mock) };
}

describe("the result tabs and a new deck", () => {
  it("a new deck (Load, JSON Apply, an assembly, the launch deck, a field's own deck) clears every result tab but Result; an edit, Undo, Redo, a stage selection and a field or run loaded into the deck keep them", async () => {
    const { store } = setupStore();
    await store.getState().start();
    const s = () => store.getState();
    const held = () => TABS.filter((t) => s().results[t] !== undefined);
    const fillAll = async () => {
      for (const [tab, name] of RUN) {
        if (tab === "pe") await s().computePe({});
        else await s().run(name, {});
        expect(s().results[tab]?.result).toEqual(ANSWER(tab));
      }
      store.setState({ results: { ...s().results, handoff: { command: "assembly.fly", result: ANSWER("handoff") } } });
      expect(held()).toEqual(TABS);
      expect(s().peKey).not.toBeNull();
    };

    await fillAll();
    await s().run("deck.load", { path: OTHER_PATH });
    expect(held()).toEqual([]);
    expect(s().peKey).toBeNull();

    await fillAll();
    await s().run("drive.set_dc", DC);
    await s().run("session.undo", {});
    await s().run("session.redo", {});
    await s().run("assembly.select", STAGE);
    // a field or a run loaded into the loaded deck is not a new deck
    await s().run("field.load", { path: OTHER_FIELD });
    await s().run("run.load", { path: RUN_FILE });
    expect(held()).toEqual(TABS);

    // I/O › JSON's Apply sends the text directly; the Result tab keeps the
    // last command's answer
    const last = s().results.result;
    expect(last?.command).toBe("run.load");
    const env = await s().send("deck.load_json", { text: OTHER_TEXT });
    expect(env.ok).toBe(true);
    expect(held()).toEqual([]);
    expect(s().results.result).toEqual(last);

    await fillAll();
    await s().run("assembly.load", { path: OTHER_ASSEMBLY });
    expect(held()).toEqual([]);

    await fillAll();
    // destructive: run as its confirmation runs it
    await s().run("session.revert_launch", {}, { confirmed: true });
    expect(held()).toEqual([]);

    // a saved field opened with its own deck replaces the deck
    await fillAll();
    await s().run("field.open", { path: OTHER_FIELD });
    expect(held()).toEqual([]);
    expect(s().peKey).toBeNull();
  });

  it("a deck another client of the session loads clears the tabs (the state event's deck_serial); another client's edit keeps them", async () => {
    const { mock, store } = setupStore();
    await store.getState().start();
    const s = () => store.getState();
    for (const [, name] of RUN.filter(([t]) => t !== "pe")) await s().run(name, {});
    expect(s().results.stats).toBeDefined();
    // Ions › Beam's draft belongs to the deck too (the form's own shape is
    // not read here)
    const draft = { edited: true } as unknown as Parameters<ReturnType<typeof store.getState>["setBeamDraft"]>[0];
    s().setBeamDraft(draft);
    mock.push({ event: "state", data: edited(einzelState) });
    expect(s().results.stats).toBeDefined();
    expect(s().beamDraft).toBe(draft);
    mock.push({ event: "state", data: newDeck(1) });
    expect(RUN.filter(([t]) => s().results[t] !== undefined)).toEqual([]);
    expect(s().beamDraft).toBeNull();
  });

  it("an analysis answer that arrives after a new deck is not shown, and the Activity says why", async () => {
    const { mock, store } = setupStore();
    // the stats answer waits until the test lets it through
    let release = () => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const answer = mock.command.bind(mock);
    mock.command = async (name, args) => {
      if (name === "analysis.stats") await gate;
      return answer(name, args);
    };
    await store.getState().start();
    const s = () => store.getState();
    const asked = s().run("analysis.stats", {});
    expect(s().pending.stats).toBe("analysis.stats");
    // another client loads a deck meanwhile
    mock.push({ event: "state", data: newDeck(1) });
    release();
    await asked;
    expect(s().results.stats).toBeUndefined();
    expect(s().pending.stats).toBeUndefined();
    expect(s().activity.at(-1)?.text).toBe("analysis.stats answered for the deck since replaced; not shown");
    expect(s().lastOutcome).toEqual({ command: "analysis.stats", status: "dropped", text: "answered for the deck since replaced; not shown" });
    // asked again of the deck now loaded, it is shown
    await s().run("analysis.stats", {});
    expect(s().results.stats?.result).toEqual(ANSWER("stats"));
  });
});
