// The electrodes' neutral per theme (board R22 part A): Preferences ›
// Appearance › Electrode neutral offers the theme's own choices (Light and
// Dark each their own, the default marked and chosen to start, the chosen
// one's note under the row); a choice asks view.scene again with the
// neutral, and the views draw the engine's answer; in Electric Bugaloo the
// row is disabled with the engine's reason. Every choice, word and color is
// the engine's (the generated fieldColors.json; view.scene). On the mock
// transport with the recorded toy-deck fixtures (the r-z lens, and its
// scene asked again with a neutral, as the recorder asks it).

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import { NEUTRALS } from "../state/colorChoices";
import { MODE_LABEL, type Mode } from "../theme/palettes";
import { viewPalette } from "../viewport/palette";
import type { SceneMeta } from "../viewport/sceneTypes";
import { chooseAppMenu, requestsTo, setup, switchLightToDark } from "./helpers";

const scene = (recordedFixtures["view_scene"]?.response as { result: SceneMeta & { geometry_id: string; views: { label: string; kind: string; enabled: boolean }[] } }).result;
const primary = scene.views.find((v) => v.enabled && v.kind !== "3d")!;
const askedOf = (name: string) => (recordedFixtures[name]?.request.body?.args ?? {}) as Record<string, unknown>;
// the lens's electrode at 0 V (Colors › DC voltage, the deck's default,
// fills it in the neutral)
const zeroV = scene.electrodes.find((e) => e.dc_v === 0)!;

const row = () => document.querySelector<HTMLElement>('[data-pref="electrode-neutral"]');

async function drawn() {
  const ctx = await setup();
  await screen.findByRole("figure", { name: `${primary.label} view` });
  return ctx;
}

async function openPrefs(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await chooseAppMenu(user, "Preferences");
  await screen.findByRole("dialog", { name: "Preferences" });
  await waitFor(() => expect(row()).not.toBeNull());
  return row()!;
}

// The row in `mode`: its legend, its choices in the engine's order with
// "(default)" on the default, the default chosen and its note under it.
function expectRow(el: HTMLElement, mode: Mode) {
  const m = NEUTRALS.modes[mode];
  expect(el.querySelector("legend")?.textContent).toContain(`${NEUTRALS.label} (${MODE_LABEL[mode]})`);
  const radios = within(el).getAllByRole("radio") as HTMLInputElement[];
  expect(radios.map((r) => r.value)).toEqual(m.choices.map((c) => c.id));
  expect(Array.from(el.querySelectorAll("[data-neutral]")).map((l) => l.textContent)).toEqual(m.choices.map((c) => `${c.label}${c.id === m.default ? " (default)" : ""}`));
  expect(radios.filter((r) => r.checked).map((r) => r.value)).toEqual([m.default]);
  expect(el.querySelector("[data-neutral-note]")?.textContent).toBe(m.choices.find((c) => c.id === m.default)?.note);
}

describe("Preferences › Appearance › Electrode neutral (board R22 part A)", () => {
  it("Light: the theme's choices, Graphite the default; a choice asks view.scene with the neutral and the 0 V electrode takes the engine's color", async () => {
    const { mock, store, user } = await drawn();
    expect(NEUTRALS.modes.light.default).toBe("graphite");
    expect(viewPalette(store.getState().viewScene!.scene!, "light", "dc_voltage").fill(zeroV.label)).toBe("#484844");
    const el = await openPrefs(user);
    expectRow(el, "light");
    const sent = requestsTo(mock, "view.scene").length;
    await user.click(within(el).getByRole("radio", { name: /^Pale gray/ }));
    const asked = askedOf("view_scene_neutral_light");
    expect(asked).toEqual({ have: scene.geometry_id, neutral: { light: "pale" } });
    await waitFor(() => expect(requestsTo(mock, "view.scene").slice(sent)).toEqual([asked]));
    const pale = NEUTRALS.modes.light.choices.find((c) => c.id === "pale")!;
    expect(row()!.querySelector("[data-neutral-note]")?.textContent).toBe(pale.note);
    expect((within(row()!).getByRole("radio", { name: /^Pale gray/ }) as HTMLInputElement).checked).toBe(true);
    // the views draw the engine's answer: the 0 V electrode in the pale gray
    await waitFor(() => expect(viewPalette(store.getState().viewScene!.scene!, "light", "dc_voltage").fill(zeroV.label)).toBe(pale.hex));
    expect(store.getState().prefs.electrodeNeutral).toEqual({ light: "pale" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("Dark: the dark theme's own choices, Pale gray the default; a choice asks view.scene with the dark neutral only", async () => {
    const { mock, user } = await drawn();
    await switchLightToDark(user);
    const el = await openPrefs(user);
    expect(NEUTRALS.modes.dark.default).toBe("pale");
    expectRow(el, "dark");
    expect(NEUTRALS.modes.dark.choices.map((c) => c.id)).not.toEqual(NEUTRALS.modes.light.choices.map((c) => c.id));
    const sent = requestsTo(mock, "view.scene").length;
    await user.click(within(el).getByRole("radio", { name: /^Bone/ }));
    const asked = askedOf("view_scene_neutral_dark");
    expect(asked).toEqual({ have: scene.geometry_id, neutral: { dark: "bone" } });
    await waitFor(() => expect(requestsTo(mock, "view.scene").slice(sent)).toEqual([asked]));
    expect(row()!.querySelector("[data-neutral-note]")?.textContent).toBe(NEUTRALS.modes.dark.choices.find((c) => c.id === "bone")?.note);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("Electric Bugaloo: the row is disabled with the engine's reason and offers nothing; switching to it asks nothing", async () => {
    const { mock, user } = await drawn();
    const sent = mock.requests.length;
    await user.click(screen.getByRole("button", { name: `Switch to the ${MODE_LABEL.bugaloo} theme` }));
    expect(mock.requests.slice(sent)).toEqual([]);
    const el = await openPrefs(user);
    const b = NEUTRALS.modes.bugaloo;
    expect(b.enabled).toBe(false);
    expect(b.reason).toMatch(/^Electric Bugaloo keeps its own electrode neutral/);
    expect(el.getAttribute("aria-disabled")).toBe("true");
    expect(el.querySelector("legend")?.textContent).toBe(`${NEUTRALS.label} (${MODE_LABEL.bugaloo})`);
    expect(el.querySelector("[data-neutral-reason]")?.textContent).toBe(b.reason);
    expect(within(el).queryAllByRole("radio")).toEqual([]);
  });
});
