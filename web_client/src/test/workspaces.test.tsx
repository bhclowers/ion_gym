import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { App } from "../App";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Registry } from "../protocol/types";
import { LAYOUT_KEY } from "../state/layout";
import { TAB_SECTION, paneTabs } from "../state/results";
import { createAppStore } from "../state/store";
import {
  ACTIVITY_COMMANDS,
  APP_BAR_COMMANDS,
  COMMAND_WORKSPACE,
  PALETTE_ONLY_COMMANDS,
  PREFERENCES_COMMANDS,
  WORKSPACES,
  WORKSPACE_LABEL,
  WORKSPACE_NAMESPACES,
  WORKSPACE_DIALOG_ACTIONS,
  WORKSPACE_SECTIONS,
  WORKSPACE_SETTINGS,
  commandGroups,
  isViewPaneCommand,
  sectionActions,
  sectionOf,
  setterCommands,
  unplacedCommands,
  workspaceOf,
} from "../state/workspaces";
import { chooseAppMenu, electrodeReady, lastSave, openShow, workspaceTab } from "./helpers";

const registry = recordedFixtures["registry"]?.response as Registry;
const names = registry.commands.map((c) => c.name);

async function setup() {
  const mock = createMockTransport();
  const store = createAppStore(mock);
  render(<App store={store} />);
  await electrodeReady();
  return { store, mock, user: userEvent.setup() };
}

const railNav = () => screen.getByRole("navigation", { name: "Workspaces" });
const current = () => railNav().querySelector('[aria-current="page"]')?.getAttribute("data-workspace");

describe("the workspace table", () => {
  it("places every registry command in exactly one workspace, in the top bar, or in the views pane", () => {
    const places = (n: string) => [
      ...WORKSPACES.filter((w) => commandGroups(w, names).some((g) => g.commands.includes(n))),
      ...((APP_BAR_COMMANDS as readonly string[]).includes(n) ? ["top bar"] : []),
      ...(isViewPaneCommand(n) ? ["views pane"] : []),
      ...((ACTIVITY_COMMANDS as readonly string[]).includes(n) ? ["activity panel"] : []),
      ...((PREFERENCES_COMMANDS as readonly string[]).includes(n) ? ["preferences"] : []),
    ];
    const misplaced = names.filter((n) => places(n).length !== 1).map((n) => `${n}: ${places(n).join(", ") || "nowhere"}`);
    expect(misplaced).toEqual([]);
  });

  it("names the top bar's commands one by one, so a new session command is reported unplaced", () => {
    expect(unplacedCommands(["session.undo", "session.redo", "view.scene"])).toEqual([]);
    expect(unplacedCommands(["session.checkpoint"])).toEqual(["session.checkpoint"]);
  });

  it("takes the setters from deck.values and shows each panel setter in its own workspace", () => {
    const setters = setterCommands(registry.commands);
    expect(setters.has("gas.set")).toBe(true);
    expect(setters.has("drive.set_group_members")).toBe(true);
    expect(setters.has("fly.run")).toBe(false);
    for (const w of WORKSPACES) for (const c of WORKSPACE_SETTINGS[w]) expect([c, workspaceOf(c), setters.has(c)]).toEqual([c, w, true]);
  });

  it("lists each namespace in one workspace only, and overrides only commands that exist", () => {
    const all = WORKSPACES.flatMap((w) => WORKSPACE_NAMESPACES[w]);
    expect(all.length).toBe(new Set(all).size);
    expect(Object.keys(COMMAND_WORKSPACE).filter((n) => !names.includes(n))).toEqual([]);
  });

  it("follows the ruled placement", () => {
    expect(workspaceOf("deck.load")).toBe("load");
    expect(workspaceOf("geometry.set_symmetry")).toBe("solve");
    expect(workspaceOf("geometry.set_field_method")).toBe("solve");
    expect(workspaceOf("field.solve")).toBe("solve");
    expect(workspaceOf("cache.clear")).toBe("solve");
    expect(workspaceOf("electrode.assign")).toBe("drives");
    expect(workspaceOf("source.set")).toBe("ions");
    expect(workspaceOf("gas.set")).toBe("physics");
    expect(workspaceOf("integration.set")).toBe("physics");
    expect(workspaceOf("bounds.set")).toBe("physics");
    expect(workspaceOf("station.set")).toBe("fly");
    expect(workspaceOf("run.select")).toBe("fly");
    expect(workspaceOf("analysis.plot")).toBe("analyze");
    expect(commandGroups("solve", names).map((g) => g.ns)).toEqual(["field", "cache", "geometry"]);
  });
});

describe("the sections", () => {
  it("list every action of a workspace in exactly one of its sections, in its Commands row or among what its controls cover (the palette-only ones in none), and the setters in none of the command rows", () => {
    const setters = setterCommands(registry.commands);
    const all = names.filter(
      (n) =>
        !setters.has(n) &&
        !(APP_BAR_COMMANDS as readonly string[]).includes(n) &&
        !isViewPaneCommand(n) &&
        !(ACTIVITY_COMMANDS as readonly string[]).includes(n) &&
        !(PREFERENCES_COMMANDS as readonly string[]).includes(n),
    );
    const paletteOnly = PALETTE_ONLY_COMMANDS as readonly string[];
    const actions = all.filter((n) => !paletteOnly.includes(n));
    const listed = (n: string) =>
      WORKSPACES.flatMap((w) => [
        ...WORKSPACE_SECTIONS[w].filter((s) => sectionActions(w, s, actions).includes(n)).map((s) => `${w}.${s.id}`),
        ...WORKSPACE_SECTIONS[w].filter((s) => (s.covers ?? []).includes(n)).map((s) => `${w}.${s.id}.covers`),
        ...WORKSPACE_SECTIONS[w].filter((s) => (s.readouts ?? []).includes(n)).map((s) => `${w}.${s.id}.readout`),
        ...((WORKSPACE_DIALOG_ACTIONS[w] ?? []).includes(n) ? [`${w}.dialog`] : []),
      ]);
    const wrong = actions.filter((n) => listed(n).length !== 1 || !listed(n)[0]?.startsWith(`${workspaceOf(n)}.`)).map((n) => `${n}: ${listed(n).join(", ") || "nowhere"}`);
    expect(wrong).toEqual([]);
    expect(paletteOnly.filter((n) => !names.includes(n) || listed(n).length > 0)).toEqual([]);
    // a covered command is in no Commands row, the rest section's included
    const rows = WORKSPACES.flatMap((w) => WORKSPACE_SECTIONS[w].flatMap((s) => sectionActions(w, s, all)));
    const covered = WORKSPACES.flatMap((w) => WORKSPACE_SECTIONS[w].flatMap((s) => s.covers ?? []));
    expect(covered.filter((n) => rows.includes(n))).toEqual([]);
    // every command a section covers is registered, in that section's workspace
    expect(WORKSPACES.flatMap((w) => WORKSPACE_SECTIONS[w].flatMap((s) => (s.covers ?? []).filter((n) => !names.includes(n) || workspaceOf(n) !== w)))).toEqual([]);
    for (const w of WORKSPACES) expect(WORKSPACE_SECTIONS[w].filter((s) => s.rest === true), w).toHaveLength(1);
  });

  it("follow the Revision 3 lists, with Revision 6's Files, JSON, Grid and Assembly, Revision 7's Beam and Revision 15's Meshes", () => {
    const labels = (w: (typeof WORKSPACES)[number]) => WORKSPACE_SECTIONS[w].map((s) => s.label);
    // R15_STL_meshes (A): Meshes, its own section after Files
    expect(labels("load")).toEqual(["Examples", "Files", "Meshes", "Assembly", "JSON", "Deck"]);
    expect(labels("drives")).toEqual(["Electrodes", "RF groups", "DC ladders", "Traveling waves"]);
    expect(labels("ions")).toEqual(["Source", "Beam", "Run seed"]);
    expect(labels("physics")).toEqual(["Gas", "Integration", "Bounds"]);
    expect(labels("fly")).toEqual(["Flight", "Stations", "Stored runs"]);
    // the PE surface moved from Physics to Analyze, after Impact (PI)
    expect(labels("analyze")).toEqual(["Plot", "Stats", "Thermal", "Hotspots", "Impact", "PE surface"]);
    expect(labels("solve")).toEqual(["Field method", "Symmetry", "Grid", "Saved fields"]);
    expect(sectionOf("solve", "geometry.set_symmetry")).toBe("symmetry");
    expect(sectionOf("solve", "cache.clear")).toBeNull();
    expect(WORKSPACE_DIALOG_ACTIONS.solve).toEqual(["cache.list", "cache.export", "cache.remove", "cache.clear"]);
    expect(sectionOf("physics", "integration.set")).toBe("integration");
  });

  it("place the PE surface in Analyze after Impact, not in Physics, with its tab listed in Analyze (PI)", async () => {
    const PE = "physics.pe_surface";
    expect(workspaceOf(PE)).toBe("analyze");
    expect(sectionOf("analyze", PE)).toBe("pe");
    expect(sectionOf("physics", PE)).toBeNull();
    expect(WORKSPACE_SECTIONS.analyze.map((s) => s.id).slice(-2)).toEqual(["impact", "pe"]);
    // Physics' rest section does not pick it up as an unnamed action
    const bounds = WORKSPACE_SECTIONS.physics.find((s) => s.rest === true);
    expect(bounds !== undefined && sectionActions("physics", bounds, names).includes(PE)).toBe(false);
    // the result tab: listed in Analyze, not in Physics while it is empty
    expect(paneTabs("analyze", {})).toContain("pe");
    expect(paneTabs("physics", {})).not.toContain("pe");
    expect(TAB_SECTION.pe).toEqual({ ws: "analyze", section: "pe" });
    // on screen: the command's form opens in Analyze › PE surface; Physics has no such tab
    const { store } = await setup();
    act(() => store.getState().openCommand(PE));
    expect(current()).toBe("analyze");
    expect(screen.getByRole("tablist", { name: "Analyze sections" }).querySelector('[aria-selected="true"]')?.getAttribute("data-section")).toBe("pe");
    expect(document.querySelector('[data-section-pane="analyze.pe"] .pe-section')).not.toBeNull();
    // Analyze's Run line is not shown over it (the surface drapes the active run)
    expect(document.querySelector(".section-bar .nav-extra")).toBeNull();
    act(() => store.getState().setSection("analyze", "impact"));
    expect(document.querySelector(".section-bar .nav-extra")).not.toBeNull();
    act(() => store.getState().setWorkspace("physics"));
    expect(within(screen.getByRole("tablist", { name: "Physics sections" })).queryByRole("tab", { name: "PE surface" })).toBeNull();
  });

  it("open a command's form in the section that lists it", async () => {
    const { store } = await setup();
    act(() => store.getState().openCommand("station.set"));
    expect(current()).toBe("fly");
    expect(screen.getByRole("tablist", { name: "Fly sections" }).querySelector('[aria-selected="true"]')?.getAttribute("data-section")).toBe("stations");
    expect(screen.getByRole("form", { name: "station.set form" })).toBeTruthy();
  });
});

describe("the workspace tabs", () => {
  it("show the seven workspaces in order with their icons, names and keys", async () => {
    await setup();
    const buttons = within(railNav()).getAllByRole("button");
    expect(buttons.map((b) => b.getAttribute("aria-label"))).toEqual(["I/O", "Drives", "Solve", "Ions", "Physics", "Fly", "Analyze"]);
    expect(buttons.map((b) => b.querySelector(".ws-tab-name")?.textContent)).toEqual(["I/O", "Drives", "Solve", "Ions", "Physics", "Fly", "Analyze"]);
    expect(buttons.map((b) => b.getAttribute("aria-keyshortcuts"))).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
    expect(buttons.map((b) => b.querySelector(".ws-tab-key")?.textContent)).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
    expect(buttons[2]?.getAttribute("title")).toBe("Solve (3)");
    const icons = buttons.map((b) => {
      const svg = b.querySelector("svg");
      expect(svg?.getAttribute("aria-hidden")).toBe("true");
      return Array.from(svg?.classList ?? []).find((c) => c !== "tabler-icon");
    });
    expect(icons).toEqual([
      "tabler-icon-folder",
      "tabler-icon-wave-sine",
      "tabler-icon-magnetic",
      "tabler-icon-atom",
      "tabler-icon-pendulum",
      "tabler-icon-route",
      "tabler-icon-chart-line",
    ]);
  });

  it("the mark keeps an accessible name and the wordmark is gone", async () => {
    await setup();
    expect(screen.getByRole("button", { name: "ion_gym menu" }).textContent).toBe("ig");
    expect(document.querySelector(".topbar")?.textContent).not.toMatch(/ion_gym/);
  });

  it("Left and Right move between the tabs", async () => {
    const { user } = await setup();
    workspaceTab("Drives").focus();
    await user.keyboard("{ArrowRight}");
    expect(document.activeElement?.getAttribute("data-workspace")).toBe("solve");
    await user.keyboard("{ArrowLeft}{ArrowLeft}{ArrowLeft}");
    expect(document.activeElement?.getAttribute("data-workspace")).toBe("analyze");
  });

  it("the palette and Help list the workspaces with their keys", async () => {
    const { user } = await setup();
    await user.keyboard("{Control>}k{/Control}");
    const palette = await screen.findByRole("dialog", { name: "Commands" });
    await user.type(within(palette).getByRole("combobox"), "go to");
    const options = within(palette).getAllByRole("option");
    expect(options.map((o) => o.textContent)).toEqual(WORKSPACES.map((w, i) => `Go to ${WORKSPACE_LABEL[w]}${i + 1}`));
    await user.click(options[4] as HTMLElement);
    expect(current()).toBe("physics");
    await chooseAppMenu(user, "Help");
    const help = await screen.findByRole("dialog", { name: "Help" });
    expect(help.querySelector('[data-workspace="solve"] kbd')?.textContent).toBe("3");
  });
});

describe("workspace keys", () => {
  it("plain 1-7 switch workspaces outside editable fields", async () => {
    const { user } = await setup();
    await user.keyboard("3");
    expect(current()).toBe("solve");
    await user.keyboard("5");
    expect(current()).toBe("physics");
    await user.keyboard("1");
    expect(current()).toBe("load");
  });

  it("do nothing in an editable field, with a modifier, or with a dialog open", async () => {
    const { user } = await setup();
    await user.keyboard("2");
    expect(current()).toBe("drives");
    await user.click(within(await openShow(user)).getByLabelText("Fixed grid spacing in mm"));
    await user.keyboard("4");
    expect(current()).toBe("drives");
    expect((screen.getByLabelText("Fixed grid spacing in mm") as HTMLInputElement).value).toBe("4");
    (document.activeElement as HTMLElement).blur();
    await user.keyboard("{Alt>}5{/Alt}");
    await user.keyboard("{Control>}5{/Control}");
    await user.keyboard("{Shift>}5{/Shift}");
    expect(current()).toBe("drives");
    await chooseAppMenu(user, "Help");
    await screen.findByRole("dialog", { name: "Help" });
    await user.keyboard("6");
    expect(current()).toBe("drives");
    await user.keyboard("{Escape}");
    await user.keyboard("6");
    expect(current()).toBe("fly");
  });
});

describe("a workspace key opens the controls", () => {
  // The parameters as shown: hidden (a view maximized), folded, or open.
  const column = () => (document.querySelector(".side-col") === null ? "hidden" : document.querySelector(".ws-column-collapsed") !== null ? "folded" : "open");
  // A drawn view maximized in the workspace shown, with the views' tab open.
  async function maximizeIn(store: ReturnType<typeof createAppStore>) {
    await waitFor(() => expect(store.getState().viewScene?.scene?.views.some((v) => v.enabled)).toBe(true));
    const view = store.getState().viewScene!.scene!.views.find((v) => v.enabled)!.id;
    act(() => {
      store.getState().setPaneTab("view");
      store.getState().setMaximized(view);
    });
    await waitFor(() => expect(column()).toBe("hidden"));
  }
  const fold = (store: ReturnType<typeof createAppStore>) =>
    act(() => {
      const lay = store.getState().layout();
      store.getState().updateLayout({ collapsed: { ...lay.collapsed, panel: true } });
    });

  it("a click on the tab of the workspace shown restores its maximized view and unfolds its column", async () => {
    const { store, user } = await setup();
    expect(current()).toBe("drives");
    await maximizeIn(store);
    await user.click(workspaceTab("Drives"));
    expect(column()).toBe("open");
    expect(store.getState().maximizedView()).toBeNull();
    fold(store);
    expect(column()).toBe("folded");
    await user.click(workspaceTab("Drives"));
    expect(column()).toBe("open");
  });

  it("a click on another workspace's tab restores the maximized view kept there and unfolds a folded column", async () => {
    const { store, user } = await setup();
    await user.click(workspaceTab("Solve"));
    await maximizeIn(store);
    await user.click(workspaceTab("Drives"));
    expect(column()).toBe("open");
    fold(store);
    // the layout is shared across workspaces by default: Solve opens with
    // its maximized view restored and the column unfolded
    await user.click(workspaceTab("Solve"));
    expect(current()).toBe("solve");
    expect(column()).toBe("open");
  });

  it("Enter and Space on a focused tab, its key 1 to 7, and the palette's Go to do the same", async () => {
    const { store, user } = await setup();
    await maximizeIn(store);
    workspaceTab("Drives").focus();
    await user.keyboard("{Enter}");
    expect(column()).toBe("open");
    await maximizeIn(store);
    workspaceTab("Drives").focus();
    await user.keyboard(" ");
    expect(column()).toBe("open");
    await maximizeIn(store);
    (document.activeElement as HTMLElement).blur();
    await user.keyboard("2");
    expect(column()).toBe("open");
    fold(store);
    await user.keyboard("2");
    expect(column()).toBe("open");
    await maximizeIn(store);
    await user.keyboard("{Control>}k{/Control}");
    const palette = await screen.findByRole("dialog", { name: "Commands" });
    await user.type(within(palette).getByRole("combobox"), "go to drives");
    await user.click(within(palette).getAllByRole("option")[0] as HTMLElement);
    expect(current()).toBe("drives");
    expect(column()).toBe("open");
  });
});

describe("loading a deck", () => {
  it("a deck that loads opens in Drives", async () => {
    const { user } = await setup();
    await user.keyboard("1");
    // The loaded deck is a toy, not an example, so no example starts selected.
    const list = await screen.findByRole("listbox", { name: "Example decks" });
    await user.click(within(list).getByRole("option", { name: /^Einzel Lens/ }));
    const load = await screen.findByRole("button", { name: /^Load Einzel Lens/ });
    await user.click(load);
    await waitFor(() => expect(current()).toBe("drives"));
  });

  it("a failed load stays in I/O", async () => {
    const { user, store } = await setup();
    await user.keyboard("1");
    // Examples covers deck.load with its Load button, so it has no Commands
    // row; the form opens there all the same
    expect(screen.queryByRole("toolbar", { name: "Examples commands" })).toBeNull();
    act(() => store.getState().openCommand("deck.load"));
    const form = screen.getByRole("form", { name: "deck.load form" });
    await user.type(within(form).getByLabelText(/Deck file/), "no_such_deck.json");
    await user.click(within(form).getByRole("button", { name: "Run deck.load" }));
    await screen.findByRole("alertdialog", { name: "Failed: deck.load" });
    expect(current()).toBe("load");
  });
});

describe("an older saved layout", () => {
  it("with a fields record loads without error; Solve and Physics start from the defaults", async () => {
    const fields = {
      version: 1,
      inspector: "bottom",
      sizes: { leftWidth: null, rightWidth: null, bottomHeight: 200, browserFraction: null },
      collapsed: { browser: false, inspector: false, pipeline: false },
      viewLayout: "four",
    };
    localStorage.setItem(LAYOUT_KEY, JSON.stringify({ version: 1, workspaces: { fields } }));
    const { user, store, mock } = await setup();
    expect(screen.queryByRole("status", { name: "Notices" })).toBeNull();
    // A workspace with no layout chosen takes the engine's default for the
    // deck kind: one large and three small for the recorded r-z deck.
    for (const key of ["3", "5"]) {
      await user.keyboard(key);
      expect(document.querySelector(".body.panel-left")).not.toBeNull();
      await waitFor(() => expect(document.querySelectorAll(".view-tile")).toHaveLength(4));
      expect(screen.getByRole("button", { name: "One large and three small" }).getAttribute("aria-pressed")).toBe("true");
    }
    await user.click(screen.getByRole("button", { name: "Four views" }));
    // carried into the engine's profile, the unknown record kept
    const stored = (await lastSave(store, mock)).layout;
    expect(stored.workspaces["fields"]).toEqual(fields);
    expect(stored.workspaces["physics"]).toMatchObject({ version: 2, viewLayout: "four", panel: "left" });
  });
});
