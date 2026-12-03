// Shared test helpers: the app on the mock transport, and request/response
// pairs a test adds to the recorded fixtures for its own scenario.

import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture, MockOptions } from "../protocol/mockTransport";
import type { ChoiceSources, EngineState, Registry } from "../protocol/types";
import type { Raw } from "../state/deck";
import { createAppStore, type AppStore } from "../state/store";
import { MODE_LABEL } from "../theme/palettes";

export type Mock = ReturnType<typeof createMockTransport>;

export const registry = recordedFixtures["registry"]?.response as Registry;
export const einzelState = recordedFixtures["state"]?.response as EngineState;
export const recordedChoices = (recordedFixtures["deck_choices"]?.response as { result: { sources: ChoiceSources } }).result.sources;

export function stateOf(fixtureName: string): EngineState {
  const f = recordedFixtures[fixtureName];
  const env = f?.response as { state?: EngineState } | undefined;
  if (env?.state === undefined) throw new Error(`fixture ${fixtureName} carries no state`);
  return env.state;
}

// An ok answer to POST /api/command {name, args}.
export function okFixture(name: string, args: Raw, result: unknown, state?: EngineState): Fixture {
  return {
    request: { method: "POST", path: "/api/command", body: { name, args } },
    response: { ok: true, command: name, result, ...(state !== undefined ? { state, history_length: state.history_length } : {}) },
  };
}

export function valuesFixture(command: string, name: string | null, values: Raw): Fixture {
  const args = name === null ? { command } : { command, name };
  return okFixture("deck.values", args, { command, name, values });
}

export function choicesFixture(sources: ChoiceSources): Fixture {
  return okFixture("deck.choices", {}, { sources });
}

// The state after a deck edit: the same deck, one more history entry.
export function edited(state: EngineState): EngineState {
  return { ...state, history_length: state.history_length + 1, can_undo: true };
}

export async function setup(opts: { mock?: Mock; extra?: Fixture[]; mockOptions?: MockOptions; ready?: () => Promise<unknown> } = {}) {
  const mock = opts.mock ?? createMockTransport(opts.mockOptions ?? {}, opts.extra ?? []);
  const store = createAppStore(mock);
  const view = render(<App store={store} />);
  await (opts.ready ?? electrodeReady)();
  return { mock, store, view, user: userEvent.setup() };
}

// Ready: Drives' Electrodes table lists the recorded deck's electrodes.
export async function electrodeReady() {
  const table = await screen.findByRole("table", { name: "Electrodes" });
  await within(table).findByRole("button", { name: /centre/ });
}

export function workspaceTab(name: string) {
  return within(screen.getByRole("navigation", { name: "Workspaces" })).getByRole("button", { name });
}

// A section tab of the current workspace, by its label (its count may follow).
export function sectionButton(label: string) {
  return within(screen.getByRole("tablist", { name: / sections$/ })).getByRole("tab", { name: new RegExp(`^${label}( \\d+)?$`) });
}

// A command in the shown section's command row.
export function commandButton(name: string) {
  return within(screen.getByRole("toolbar", { name: / commands$/ })).getByRole("button", { name });
}

// Opens the ion_gym menu on the 'ig' badge and chooses an item by its label
// (its note or shortcut may follow).
export async function chooseAppMenu(user: { click: (el: Element) => Promise<void> }, label: string) {
  await user.click(screen.getByRole("button", { name: "ion_gym menu" }));
  const menu = screen.getByRole("menu", { name: "ion_gym" });
  await user.click(within(menu).getByRole("menuitem", { name: new RegExp(`^${label}`) }));
}

// From Light (a test page has no system preference), the top bar's switch
// reaches Dark in two steps: it cycles Dark, Light, Electric Bugaloo
// (prefs.THEME_CYCLE), so Light goes to Electric Bugaloo, then to Dark.
export async function switchLightToDark(user: { click: (el: Element) => Promise<void> }) {
  await user.click(screen.getByRole("button", { name: `Switch to the ${MODE_LABEL.bugaloo} theme` }));
  await user.click(screen.getByRole("button", { name: "Switch to the Dark theme" }));
}

// The View's Show menu (board R19 part 2: the layers, Stretch, Fit and the
// display grid), opened when it is not open yet.
export async function openShow(user: { click: (el: Element) => Promise<void> }): Promise<HTMLElement> {
  const open = screen.queryByRole("dialog", { name: "Show" });
  if (open !== null) return open;
  await user.click(await screen.findByRole("button", { name: "Show" }));
  return screen.findByRole("dialog", { name: "Show" });
}

// Chooses the Metal menu's Draw by its label (board R19: As designed, As
// solved), then closes the menu.
export async function chooseDraw(user: { click: (el: Element) => Promise<void>; keyboard: (keys: string) => Promise<void> }, label: string) {
  await user.click(await screen.findByRole("button", { name: /^Metal: / }));
  const menu = await screen.findByRole("dialog", { name: "Metal" });
  await user.click(within(menu).getByRole("radio", { name: label }));
  await user.keyboard("{Escape}");
}

export function requestsTo(mock: Mock, name: string): unknown[] {
  return mock.requests
    .filter((r) => (r.path === "/api/command" || r.path === "/api/job") && (r.body as { name?: string } | undefined)?.name === name)
    .map((r) => (r.body as { args: unknown }).args);
}

// What the client last saved to the engine's active preference profile
// (prefs.save: the preferences and the layout, whole), after sending the
// save still waiting for its delay.
export async function lastSave(store: AppStore, mock: Mock): Promise<{ prefs: Record<string, unknown>; layout: { workspaces: Record<string, Record<string, unknown>> } }> {
  await act(async () => {
    await store.getState().flushProfile();
  });
  const saves = requestsTo(mock, "prefs.save") as { prefs: Record<string, unknown>; layout: { workspaces: Record<string, Record<string, unknown>> } }[];
  const last = saves[saves.length - 1];
  if (last === undefined) throw new Error("the client sent no prefs.save");
  return last;
}

// Requests other than the preference profile's save, which follows every
// change of a preference or the layout (the "sends no request" checks are
// about what the engine is asked to compute).
export function notSaves<T extends { path: string; body?: unknown }>(requests: T[]): T[] {
  return requests.filter((r) => (r.body as { name?: string } | undefined)?.name !== "prefs.save");
}
