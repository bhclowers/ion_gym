// Name species by (board R10_Ion_labels): the preference in Preferences ›
// Numbers with the engine's choices, names and samples; every request that
// names a species takes it (left out at the engine's default); a change
// asks again for what is drawn (a stats result, the paths), as a palette
// change does; Plot and Impact keep no row of their own and name the
// preference; a typed mass stays the mass key. On the mock transport with
// the recorded toy-deck fixtures (the r-z lens, one mass at 1+).

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { ChoiceSources, CommandInfo } from "../protocol/types";
import { withLabels } from "../state/commands";
import { PREFS_KEY, defaultPrefs } from "../state/prefs";
import { chooseAppMenu, choicesFixture, lastSave, okFixture,recordedChoices, registry, requestsTo, sectionButton, setup } from "./helpers";

type Result = Record<string, unknown>;
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;
const MZ = "m/z";
const MZ_100 = "m/z 100 (1+)";

// analysis.stats and view.paths as the engine answers them in m/z
const stats = resultOf("analysis_stats");
const statsMz = {
  ...stats,
  species_heading: MZ,
  all: { ...(stats["all"] as Result), per_mz: ((stats["all"] as Result)["per_mz"] as Result[]).map((r) => ({ ...r, label: MZ_100 })) },
};
const paths = resultOf("view_paths");
const pathsMz = { ...paths, series_info: (paths["series_info"] as Result[]).map((s) => ({ ...s, label: MZ_100 })) };

function choose(mode: string) {
  localStorage.setItem(PREFS_KEY, JSON.stringify({ ...defaultPrefs(), ionLabels: mode }));
}

async function analyze(section: string, extra: Parameters<typeof setup>[0] = {}) {
  const ctx = await setup(extra);
  await ctx.user.keyboard("7");
  await ctx.user.click(sectionButton(section));
  return ctx;
}

describe("withLabels", () => {
  const cmd = (name: string) => registry.commands.find((c) => c.name === name) as CommandInfo;

  it("sends label_mode only when chosen and not the engine's default, and only to a command that takes it", () => {
    expect(withLabels(cmd("analysis.stats"), { a: 1 }, undefined)).toEqual({ a: 1 });
    expect(withLabels(cmd("analysis.stats"), { a: 1, label_mode: MZ }, "mass")).toEqual({ a: 1 });
    expect(withLabels(cmd("analysis.stats"), { a: 1 }, MZ)).toEqual({ a: 1, label_mode: MZ });
    expect(withLabels(cmd("deck.choices"), { a: 1 }, MZ)).toEqual({ a: 1 });
  });
});

describe("the preference", () => {
  it("Preferences › Numbers: the engine's choices with the run's masses as samples, the default checked; m/z asks the drawn statistics and paths again in m/z, and mass leaves label_mode out", async () => {
    const { user, mock, store } = await analyze("Stats", {
      extra: [okFixture("analysis.stats", { label_mode: MZ }, statsMz), okFixture("view.paths", { label_mode: MZ }, pathsMz)],
    });
    await screen.findByRole("button", { name: "Paths: by mass" });
    await user.click(screen.getByRole("button", { name: "Compute statistics" }));
    const table = await screen.findByRole("table", { name: "By mass" });
    expect(within(table).getAllByRole("columnheader")[0]?.textContent).toBe("mass (Da)");
    expect(within(table).getAllByRole("rowheader")[0]?.textContent).toBe("100 Da, 1+");
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    await user.click(within(dialog).getByRole("button", { name: "Numbers" }));
    const group = dialog.querySelector('[data-pref="ion-labels"]') as HTMLElement;
    expect(group.querySelector("legend")?.textContent).toContain("Name species by");
    const radios = within(group).getAllByRole("radio") as HTMLInputElement[];
    expect(radios.map((r) => r.closest("label")?.textContent?.trim())).toEqual(["mass (Da) 100 Da, 1+", `${MZ} ${MZ_100}`]);
    expect(radios.map((r) => r.checked)).toEqual([true, false]);
    expect(requestsTo(mock, "analysis.stats")).toEqual([{}]);
    await user.click(radios[1] as HTMLInputElement);
    await waitFor(() => expect(requestsTo(mock, "analysis.stats")).toEqual([{}, { label_mode: MZ }]));
    await waitFor(() => expect(requestsTo(mock, "view.paths").at(-1)).toEqual({ label_mode: MZ }));
    await waitFor(() => expect(within(table).getAllByRole("rowheader")[0]?.textContent).toBe(MZ_100));
    expect(within(table).getAllByRole("columnheader")[0]?.textContent).toBe(MZ);
    await user.click(within(dialog).getByRole("button", { name: "Done" }));
    await user.click(within(screen.getByRole("tablist", { name: "Views and results" })).getByRole("tab", { name: "View" }));
    await waitFor(() => expect(document.querySelector(".view-legend")?.textContent).toContain(MZ_100));
    expect((await lastSave(store, mock)).prefs).toMatchObject({ ionLabels: MZ });
    // back to the engine's default: asked again without label_mode
    await chooseAppMenu(user, "Preferences");
    const again = await screen.findByRole("dialog", { name: "Preferences" });
    await user.click(within(again).getByRole("button", { name: "Numbers" }));
    await user.click(within(again).getByRole("radio", { name: /^mass \(Da\)/ }));
    await waitFor(() => expect(requestsTo(mock, "analysis.stats").at(-1)).toEqual({}));
    await user.click(within(again).getByRole("button", { name: "Done" }));
    await user.click(within(screen.getByRole("tablist", { name: "Views and results" })).getByRole("tab", { name: "Stats" }));
    const back = await screen.findByRole("table", { name: "By mass" });
    await waitFor(() => expect(within(back).getAllByRole("rowheader")[0]?.textContent).toBe("100 Da, 1+"));
  });
});

describe("Plot and Impact", () => {
  it("Plot keeps no row of its own: the fold names the preference and links to it; the request and the mass tags follow it", async () => {
    choose(MZ);
    const { user, mock } = await analyze("Plot");
    const builder = screen.getByRole("region", { name: "Plot builder" });
    expect(builder.querySelector('[name="label_mode"]')).toBeNull();
    const note = builder.querySelector("[data-species-named-by]") as HTMLElement;
    expect(note.textContent).toBe(`Species are named by ${MZ}: Preferences › Numbers`);
    await user.click(within(builder).getByRole("button", { name: "Plot" }));
    expect(requestsTo(mock, "analysis.plot")).toEqual([{ label_mode: MZ }]);
    const masses = screen.getByRole("group", { name: "Mass" });
    await user.type(within(masses).getByRole("combobox", { name: "Add to mass" }), MZ_100);
    expect(within(masses).getByRole("button", { name: `Remove ${MZ_100}` })).toBeTruthy();
    await user.click(within(note).getByRole("button", { name: "Preferences › Numbers" }));
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    expect(within(dialog).getByRole("button", { name: "Numbers" }).getAttribute("aria-current")).toBe("page");
    await waitFor(() => expect((document.activeElement as HTMLInputElement | null)?.value).toBe(MZ));
  });

  it("Impact keeps no row of its own and names the preference (the engine's default until one is chosen)", async () => {
    const { user, mock } = await analyze("Impact");
    const impact = screen.getByRole("region", { name: "Impact" });
    expect(impact.querySelector('[name="label_mode"]')).toBeNull();
    expect(impact.querySelector("[data-species-named-by]")?.textContent).toBe("Species are named by mass (Da): Preferences › Numbers");
    await user.click(within(impact).getByRole("button", { name: "Show impacts" }));
    expect(requestsTo(mock, "analysis.impact")).toEqual([{}]);
  });
});

describe("a typed mass", () => {
  const TWO: ChoiceSources[string] = {
    values: ["120", "240"],
    why: null,
    counts: [60, 40],
    mode_labels: { mass: ["120 Da, 2+", "240 Da, 2+"], [MZ]: ["m/z 60 (2+)", "m/z 120 (2+)"] },
  };

  it("in m/z the list shows the engine's m/z names, and a typed value stays the mass key, in Da", async () => {
    choose(MZ);
    const { user, mock } = await analyze("Thermal", { extra: [choicesFixture({ ...recordedChoices, masses: TWO })] });
    const thermal = screen.getByRole("region", { name: "Thermal assessment" });
    const input = within(thermal).getByRole("combobox", { name: "Mass" }) as HTMLInputElement;
    const options = Array.from(document.getElementById(input.getAttribute("list") ?? "")?.querySelectorAll("option") ?? []);
    expect(options.map((o) => [o.value, o.textContent])).toEqual([
      ["120", "m/z 60 (2+), 60 ions"],
      ["240", "m/z 120 (2+), 40 ions"],
    ]);
    expect(input.parentElement?.querySelector(".unit")?.textContent).toBe("Da");
    await user.type(input, "240");
    await user.click(screen.getByRole("button", { name: "Assess temperature" }));
    expect(requestsTo(mock, "analysis.thermal")).toEqual([{ masses: ["240"], label_mode: MZ }]);
    await user.clear(input);
    await user.type(input, "120.5");
    expect(within(thermal).getByRole("alert").textContent).toBe("the run holds 120 Da, 2+; 240 Da, 2+; 120.5 is not one of them");
  });
});
