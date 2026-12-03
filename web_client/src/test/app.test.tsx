import { act, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Transport } from "../protocol/transport";
import type { JobEndEnvelope, ServerEvent } from "../protocol/types";
import { LAYOUT_KEY } from "../state/layout";
import { PREFS_KEY } from "../state/prefs";
import { createAppStore } from "../state/store";
import { ACTIVITY_COMMANDS, APP_BAR_COMMANDS, PALETTE_ONLY_COMMANDS, PREFERENCES_COMMANDS, WORKSPACES, WORKSPACE_LABEL, WORKSPACE_SECTIONS, isViewPaneCommand, setterCommands, workspaceOf } from "../state/workspaces";
import { chooseAppMenu, commandButton, einzelState,workspaceTab, sectionButton, lastSave, okFixture, openShow, registry, requestsTo, setup, switchLightToDark, valuesFixture } from "./helpers";

const jobStatus = () => document.querySelector("[data-job-status]")?.getAttribute("data-job-status");

describe("the shell on the mock transport", () => {
  it("lists the deck's electrodes with their DC and unit in Drives", async () => {
    await setup();
    const table = screen.getByRole("table", { name: "Electrodes" });
    const centre = table.querySelector('[data-electrode="centre"]') as HTMLElement;
    const volts = centre.querySelector('[name="volts"]') as HTMLInputElement;
    expect(volts.value).toBe("5");
    expect(volts.getAttribute("data-unit")).toBe("V");
    expect(within(table).getAllByRole("row")).toHaveLength(4);
  });

  it("the I/O workspace's outline is the whole-deck tree", async () => {
    const { user } = await setup();
    await user.click(workspaceTab("I/O"));
    await user.click(sectionButton("Deck"));
    const tree = await screen.findByRole("tree", { name: "Instrument browser" });
    expect(within(tree).getByText("Electrodes (3)")).toBeTruthy();
    expect(within(tree).getByRole("treeitem", { name: /centre/ }).textContent).toContain("5 V");
    expect(within(tree).getByText("Runs (1)")).toBeTruthy();
    expect(within(tree).getByText("Stations (1)")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Outline" }));
    expect(screen.queryByRole("tree", { name: "Instrument browser" })).toBeNull();
  });

  it("an electrode's row shows its DC and memberships from the deck; Apply sends the change", async () => {
    const { user, mock } = await setup();
    const row = screen.getByRole("table", { name: "Electrodes" }).querySelector('[data-electrode="centre"]') as HTMLElement;
    const volts = row.querySelector('[name="volts"]') as HTMLInputElement;
    expect(within(row).getByRole("group", { name: "centre RF groups" }).textContent).toContain("none");
    expect((row.querySelector('[name="dc_index"]') as HTMLInputElement).disabled).toBe(true);
    await user.clear(volts);
    await user.type(volts, "60");
    expect(document.querySelector(".change-summary")?.textContent).toBe("1 change: centre DC voltages 5 → 60 V");
    await user.click(screen.getByRole("button", { name: "Apply the electrode changes" }));
    expect(requestsTo(mock, "drive.set_dc")).toEqual([{ volts: 60, electrode: "centre" }]);
    await waitFor(() => expect(document.querySelector('[data-outcome="ok"]')?.textContent).toContain("drive.set_dc"));
    const raster = document.querySelector('[data-stage="raster"]');
    // never solved for this deck: pending (quiet), not stale
    expect(raster?.getAttribute("data-status")).toBe("pending");
    expect(raster?.textContent).toContain("not yet computed");
    expect(screen.getByRole("button", { name: "Undo" }).getAttribute("aria-disabled")).toBeNull();
  });

  it("the palette lists every command but the View's own and goes to the control that sends one", async () => {
    const { user } = await setup();
    await user.keyboard("{Control>}k{/Control}");
    const dialog = await screen.findByRole("dialog", { name: "Commands" });
    const view = registry.commands.filter((c) => isViewPaneCommand(c.name)).length;
    expect(within(dialog).getAllByRole("option")).toHaveLength(WORKSPACES.length + registry.commands.length - view);
    expect(within(dialog).getByText(`${registry.commands.length - view} of ${registry.commands.length} commands`)).toBeTruthy();
    expect(within(dialog).getByText(`Not listed: the ${view} commands the View sends (view.*).`)).toBeTruthy();
    await user.type(within(dialog).getByRole("combobox"), "set_dc");
    const options = within(dialog).getAllByRole("option");
    expect(options.map((o) => o.getAttribute("data-command"))).toEqual(["drive.set_dc", "drive.set_dc_group", "drive.set_dc_members"]);
    expect(options.map((o) => o.querySelector("[data-dest]")?.textContent)).toEqual(["Drives › Electrodes", "Drives › DC ladders", "Drives › DC ladders"]);
    expect(within(dialog).getAllByText("undoable").length).toBe(3);
    await user.keyboard("{Enter}");
    expect(screen.queryByRole("dialog", { name: "Commands" })).toBeNull();
    // no form: the Electrodes table's own control takes the focus
    expect(screen.queryByRole("form", { name: "drive.set_dc form" })).toBeNull();
    expect(workspaceTab("Drives").getAttribute("aria-current")).toBe("page");
    await waitFor(() => expect(document.activeElement?.getAttribute("data-command")).toBe("drive.set_dc"));
    expect(document.activeElement?.closest("[data-section-pane]")?.getAttribute("data-section-pane")).toBe("drives.electrodes");
    // a command no section has a control of opens its form, in its section
    await user.keyboard("{Control>}k{/Control}");
    await user.type(within(await screen.findByRole("dialog", { name: "Commands" })).getByRole("combobox"), "run.clear");
    expect(document.querySelector('[data-command="run.clear"] [data-dest]')).toBeNull();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("form", { name: "run.clear form" })).toBeTruthy();
    expect(workspaceTab("Fly").getAttribute("aria-current")).toBe("page");
    // a setter goes to its settings form's first field
    await user.keyboard("{Control>}k{/Control}");
    await user.type(within(await screen.findByRole("dialog", { name: "Commands" })).getByRole("combobox"), "gas.set");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(document.activeElement?.closest("[data-settings]")?.getAttribute("data-settings")).toBe("gas.set"));
  });

  it("a refusal opens the error dialog with the engine's message verbatim", async () => {
    const { user, store } = await setup();
    await act(async () => store.getState().run("drive.set_dc", { electrode: "middle", volts: 1.0 }));
    const dialog = await screen.findByRole("alertdialog", { name: "Refused: drive.set_dc" });
    expect(dialog.querySelector(".error-message")?.textContent).toBe("drive.set_dc: no electrode 'middle'; the deck has ['entrance', 'centre', 'exit']");
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  // A settings form's Apply refused by the engine: under the field it names
  // (role alert, wired to the control), the typed values kept, no error
  // dialog; the next edit of that field clears it. A refusal naming no
  // field shows at the form's foot.
  const symmetryRefusal = (args: Record<string, unknown>, extra: { arg?: string; reason?: string }, message: string) => ({
    request: { method: "POST", path: "/api/command", body: { name: "geometry.set_symmetry", args } },
    response: { ok: false, kind: "refused", command: "geometry.set_symmetry", message, ...extra },
  });

  async function symmetryForm(user: { click: (el: Element) => Promise<void> }) {
    await user.click(workspaceTab("Solve"));
    await user.click(sectionButton("Symmetry"));
    return (await screen.findByRole("form", { name: "geometry.set_symmetry settings" })) as HTMLElement;
  }

  it("a refusal that names a field shows under it, keeps the values and opens no dialog", async () => {
    const reason = "x_plane_mm (Mirror plane at x): 3 mm is not on a grid node";
    const { user, mock } = await setup({
      extra: [symmetryRefusal({ x: "mirror", x_plane_mm: 3 }, { arg: "x_plane_mm", reason }, `geometry.set_symmetry: ${reason}`)],
    });
    const form = await symmetryForm(user);
    await user.selectOptions(form.querySelector('[name="x"]') as HTMLSelectElement, "Mirror");
    const plane = form.querySelector('[name="x_plane_mm"]') as HTMLInputElement;
    await user.type(plane, "3");
    await user.click(within(form).getByRole("button", { name: "Apply geometry.set_symmetry" }));
    expect(requestsTo(mock, "geometry.set_symmetry")).toEqual([{ x: "mirror", x_plane_mm: 3 }]);
    const alert = await within(form.querySelector('[data-field="x_plane_mm"]') as HTMLElement).findByRole("alert");
    expect(alert.textContent).toBe(reason);
    expect(plane.getAttribute("aria-describedby")).toBe(alert.id);
    expect(plane.value).toBe("3");
    expect(form.querySelector("[data-refusal]")).toBeNull();
    expect(screen.queryByRole("alertdialog")).toBeNull();
    // the next edit of that field takes the refusal away
    await user.type(plane, "5");
    expect(within(form.querySelector('[data-field="x_plane_mm"]') as HTMLElement).queryByRole("alert")).toBeNull();
    expect(plane.getAttribute("aria-describedby")).toBeNull();
  });

  it("a refusal that names no field shows at the form's foot, with no dialog", async () => {
    const message = "geometry.set_symmetry: this deck is built from a scene, whose mirror planes are set by scene.grid.mirror; edit that in the deck JSON";
    const { user } = await setup({ extra: [symmetryRefusal({ x: "mirror" }, {}, message)] });
    const form = await symmetryForm(user);
    await user.selectOptions(form.querySelector('[name="x"]') as HTMLSelectElement, "Mirror");
    await user.click(within(form).getByRole("button", { name: "Apply geometry.set_symmetry" }));
    const foot = await waitFor(() => {
      const el = form.querySelector("[data-refusal]");
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(foot.getAttribute("role")).toBe("alert");
    expect(foot.textContent).toBe(message);
    expect((form.querySelector('[name="x"]') as HTMLSelectElement).selectedOptions[0]?.textContent).toBe("Mirror");
    expect(form.querySelectorAll('[data-field] [role="alert"]')).toHaveLength(0);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("a failure opens the error dialog with its type and message", async () => {
    const { user, store } = await setup();
    await user.click(workspaceTab("Solve"));
    await user.click(sectionButton("Saved fields"));
    // the field table's Load covers field.load; its form opens all the same
    act(() => store.getState().openCommand("field.load"));
    const form = screen.getByRole("form", { name: "field.load form" });
    await user.type(within(form).getByLabelText(/Field file/), "<repo>/fields/no_such_field.npz");
    await user.click(within(form).getByRole("button", { name: "Run field.load" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Failed: field.load" });
    expect(dialog.querySelector(".error-type")?.textContent).toBe("FileNotFoundError");
    expect(dialog.querySelector(".error-message")?.textContent).toBe("[Errno 2] No such file or directory: '<repo>/fields/no_such_field.npz'");
  });

  it("a destructive command asks before running, and Cancel runs nothing", async () => {
    const { user, mock } = await setup();
    await user.click(workspaceTab("Fly"));
    await user.click(sectionButton("Stored runs"));
    await user.click(commandButton("run.clear"));
    await user.click(screen.getByRole("button", { name: "Run run.clear" }));
    const confirm = await screen.findByRole("alertdialog", { name: "Run run.clear?" });
    await user.click(within(confirm).getByRole("button", { name: "Cancel" }));
    expect(requestsTo(mock, "run.clear")).toHaveLength(0);
    expect(document.querySelector('[data-outcome="canceled"]')).not.toBeNull();
  });

  it("the I/O workspace lists the shipped examples and loads one; the pipeline shows the engine's reasons", async () => {
    const { user } = await setup();
    await user.click(workspaceTab("I/O"));
    const list = await screen.findByRole("listbox", { name: "Example decks" });
    // one row per deck the engine offers (the ones it holds back are not rows)
    const recorded = (recordedFixtures["deck_examples"]?.response as { result: { decks: { name: string; summary: string }[] } }).result.decks;
    expect(within(list).getAllByRole("option")).toHaveLength(recorded.length);
    expect(recorded).toHaveLength(17);
    // Each row shows the engine's summary verbatim (cut to one line by CSS only).
    const einzel = recorded.find((d) => d.name.startsWith("Einzel Lens"));
    const summaries = Array.from(list.querySelectorAll(".example-summary")).map((s) => s.textContent);
    expect(summaries).toContain(einzel?.summary);
    await user.click(within(list).getByRole("option", { name: /^Einzel Lens/ }));
    const load = screen.getByRole("button", { name: /^Load Einzel Lens/ });
    expect(load.getAttribute("data-command")).toBe("deck.load");
    await user.click(load);
    await waitFor(() => expect(document.querySelector('[data-stage="raster"]')?.getAttribute("data-status")).toBe("pending"));
    const stages = Object.fromEntries(Array.from(document.querySelectorAll("[data-stage]")).map((el) => [el.getAttribute("data-stage"), el.textContent]));
    expect(stages["geometry"]).toContain("the deck is loaded");
    expect(stages["raster"]).toContain("not yet computed");
    expect(stages["fly"]).toContain("waits on raster");
  });

  it("solve runs field.solve for a raster not yet computed as a job with progress in the top bar", async () => {
    const { user, mock } = await setup();
    await user.click(workspaceTab("I/O"));
    // The loaded deck is a toy, not an example, so no example starts selected.
    const list = await screen.findByRole("listbox", { name: "Example decks" });
    await user.click(within(list).getByRole("option", { name: /^Einzel Lens/ }));
    await user.click(await screen.findByRole("button", { name: /^Load Einzel Lens/ }));
    await user.click(await screen.findByRole("button", { name: "Solve: field.solve" }));
    await waitFor(() => expect(jobStatus()).toBe("running"));
    expect(screen.getByRole("button", { name: "Stop" }).getAttribute("aria-disabled")).toBeNull();
    act(() => mock.finishJob());
    await waitFor(() => expect(jobStatus()).toBe("done"));
    expect(document.querySelector('[data-stage="raster"]')?.getAttribute("data-status")).toBe("fresh");
  });

  it("a job event shows progress; the recorded sequence ends the job and its log lines reach the status bar", async () => {
    const { mock, user } = await setup();
    const events = recordedFixtures["events"]?.response as ServerEvent[];
    act(() => mock.push(events.find((e) => e.event === "job") as ServerEvent));
    expect(jobStatus()).toBe("running");
    expect(document.querySelector("[data-job-status]")?.textContent).toContain("2 / 3");
    act(() => mock.replayRecordedEvents());
    expect(jobStatus()).toBe("done");
    expect(document.querySelector("[data-job-status]")?.textContent).toContain("3 / 3");
    const latest = document.querySelector("[data-latest-level]");
    expect(latest?.getAttribute("data-latest-level")).toBe("info");
    expect(latest?.textContent).toContain("fly.run: done");
    expect(screen.queryByRole("alertdialog")).toBeNull();
    // A job's result fills the Result tab without taking the pane from the views.
    expect(screen.getByRole("tab", { name: "View" }).getAttribute("aria-selected")).toBe("true");
    await user.click(screen.getByRole("tab", { name: "Result" }));
    const result = screen.getByRole("region", { name: "Result of fly.run" });
    expect(result.textContent).toContain("bounding plane");
  });

  it("a done job_end sets the job, the state, the outcome and the result", async () => {
    const { mock, user } = await setup();
    act(() => mock.push({ event: "job_end", data: recordedFixtures["fly_run"]?.final as JobEndEnvelope }));
    expect(jobStatus()).toBe("done");
    expect(document.querySelector('[data-outcome="done"]')?.textContent).toContain("fly.run");
    // flown, never analyzed for this deck: analyze is pending, not stale
    expect(document.querySelector('[data-stage="analyze"]')?.getAttribute("data-status")).toBe("pending");
    expect(document.querySelector('[data-stage="analyze"]')?.textContent).toContain("analyze pending: not yet computed");
    await user.click(screen.getByRole("tab", { name: "Result" }));
    expect(screen.getByRole("region", { name: "Result of fly.run" }).textContent).toContain("fate_counts");
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("a refused job_end opens exactly one error dialog with the engine's message", async () => {
    const { mock } = await setup();
    const refusal = recordedFixtures["refusal_unknown_electrode"]?.response as { message: string };
    const data: JobEndEnvelope = {
      ok: false,
      kind: "refused",
      command: "fly.run",
      message: refusal.message,
      job: { name: "fly.run", status: "failed", stop_reason: null, error: `CommandRefused: ${refusal.message}`, progress: {} },
      state: einzelState,
    };
    act(() => mock.push({ event: "job_end", data }));
    const dialogs = screen.getAllByRole("alertdialog");
    expect(dialogs).toHaveLength(1);
    expect(within(dialogs[0] as HTMLElement).getByRole("heading").textContent).toBe("Refused: fly.run");
    expect(dialogs[0]?.querySelector(".error-message")?.textContent).toBe(refusal.message);
    expect(dialogs[0]?.textContent).not.toMatch(/more after this one/);
    expect(jobStatus()).toBe("failed");
  });

  it("Fly runs fly.run {} as a job and ends with the recorded job_end", async () => {
    const { user, mock } = await setup();
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    await waitFor(() => expect(jobStatus()).toBe("running"));
    expect(mock.requests.find((r) => r.path === "/api/job")?.body).toEqual({ name: "fly.run", args: {} });
    act(() => mock.finishJob());
    expect(jobStatus()).toBe("done");
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("Stop ends a running job with status stopped", async () => {
    const { user } = await setup();
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    await waitFor(() => expect(jobStatus()).toBe("running"));
    await user.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(jobStatus()).toBe("stopped"));
  });

  it("the views are the engine's: its labels, and a view it does not draw states its reason", async () => {
    await setup();
    const engineViews = (recordedFixtures["view_scene"]?.response as { result: { views: { id: string; label: string; enabled: boolean; reason: string | null }[] } }).result.views;
    await screen.findByRole("figure", { name: `${engineViews[0]?.label ?? ""} view` });
    const tabs = within(screen.getByRole("tablist", { name: "Views" })).getAllByRole("tab");
    expect(tabs.map((t) => t.getAttribute("data-view"))).toEqual(engineViews.map((v) => v.id));
    for (const v of engineViews) {
      const tab = tabs.find((t) => t.getAttribute("data-view") === v.id);
      expect(tab?.textContent?.startsWith(v.label)).toBe(true);
      expect(tab?.getAttribute("aria-disabled")).toBe(v.enabled ? null : "true");
      if (!v.enabled) expect(tab?.getAttribute("title")).toBe(v.reason);
    }
    const off = engineViews.find((v) => !v.enabled);
    expect(off).toBeDefined();
    expect(within(screen.getByRole("figure", { name: `${off?.label ?? ""} view` })).getByText(off?.reason ?? "")).toBeTruthy();
  });

  it("the history panel shows the session script", async () => {
    const { user } = await setup();
    await user.click(screen.getByRole("button", { name: "History" }));
    const panel = await screen.findByRole("complementary", { name: "History" });
    const items = await within(panel).findAllByRole("listitem");
    expect(items).toHaveLength(7);
    expect(items[0]?.textContent).toContain("deck.load");
  });

  it("every action has a button in a section of its workspace, or a control its section covers it with; setters are in the settings, not the command rows", async () => {
    const { user, store } = await setup();
    const setters = setterCommands(registry.commands);
    const seen = new Map<string, string>();
    for (const w of WORKSPACES) {
      await user.click(workspaceTab(WORKSPACE_LABEL[w]));
      const tabs = screen.getByRole("tablist", { name: `${WORKSPACE_LABEL[w]} sections` });
      for (const b of within(tabs).getAllByRole("tab")) {
        await user.click(b);
        // a tab that is off (Ions › Beam with no assembly) states why and
        // does not open; its section is read as it shows when the assembly
        // closes under it
        if (b.getAttribute("aria-disabled") === "true") {
          expect(b.getAttribute("title")).toBeTruthy();
          expect(b.getAttribute("aria-selected")).toBe("false");
          act(() => store.getState().setSection(w, b.getAttribute("data-section") ?? ""));
        }
        document.querySelectorAll(".command-row [data-command]").forEach((el) => seen.set(el.getAttribute("data-command") ?? "", w));
        const def = WORKSPACE_SECTIONS[w].find((s) => s.id === b.getAttribute("data-section"));
        // what a section's own controls cover is in no Commands row; the
        // controls themselves are each section's own tests' (an assembly's,
        // a run's and a group's need what this deck lacks)
        for (const n of def?.covers ?? []) {
          expect(document.querySelector(`.command-row [data-command="${n}"]`), n).toBeNull();
          if (!setters.has(n)) seen.set(n, w);
        }
        // a section's readout queries are drawn under its forms, not as
        // buttons (R10_Physics_readouts)
        for (const n of def?.readouts ?? []) {
          await waitFor(() => expect(document.querySelector(`[data-readout="${n}"]`), n).not.toBeNull());
          seen.set(n, w);
        }
      }
      // A workspace's dialog (the field cache) holds its housekeeping commands.
      const opener = screen.queryByRole("button", { name: "Field cache…" });
      if (opener !== null) {
        await user.click(opener);
        const dialog = await screen.findByRole("dialog", { name: "Field cache" });
        await within(dialog).findByRole("table", { name: "Cache entries" });
        seen.set(opener.getAttribute("data-command") ?? "", w);
        dialog.querySelectorAll("[data-command]").forEach((el) => seen.set(el.getAttribute("data-command") ?? "", w));
        await user.keyboard("{Escape}");
      }
    }
    // the top bar's own commands: Undo and Redo, and the File menu's Revert
    // (and the ion_gym menu's About ion_gym, opened next)
    await user.click(screen.getByRole("button", { name: /^File/ }));
    const inAppMenu = ["session.about"];
    for (const n of APP_BAR_COMMANDS.filter((c) => !inAppMenu.includes(c))) expect(document.querySelector(`.topbar [data-command="${n}"]`), n).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "ion_gym menu" }));
    for (const n of inAppMenu) expect(document.querySelector(`.topbar [data-command="${n}"]`), n).not.toBeNull();
    const actions = registry.commands
      .map((c) => c.name)
      .filter(
        (n) =>
          !setters.has(n) &&
          !(APP_BAR_COMMANDS as readonly string[]).includes(n) &&
          !isViewPaneCommand(n) &&
          !(ACTIVITY_COMMANDS as readonly string[]).includes(n) &&
          !(PREFERENCES_COMMANDS as readonly string[]).includes(n),
      );
    // the palette-only commands have no button in any section; the rest one in their workspace
    const paletteOnly = PALETTE_ONLY_COMMANDS as readonly string[];
    expect(actions.filter((n) => (paletteOnly.includes(n) ? seen.has(n) : seen.get(n) !== workspaceOf(n)))).toEqual([]);
    // the views pane's queries have no button in any section
    expect(registry.commands.map((c) => c.name).filter((n) => isViewPaneCommand(n) && seen.has(n))).toEqual([]);
    expect([...setters].filter((n) => seen.has(n))).toEqual([]);
  });

  it("refuses a server that speaks another protocol version, by name", async () => {
    const mock = createMockTransport();
    const wrong: Transport = Object.assign(Object.create(Object.getPrototypeOf(mock) as object) as Transport, mock, {
      hello: async () => ({ protocol: 2, ion_gym: "999" }),
    });
    render(<App store={createAppStore(wrong)} />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/protocol mismatch: this client speaks ion_gym web protocol 1/);
  });
});

describe("preferences and layout", () => {
  it("persist across a reload, saved to the engine's active profile", async () => {
    const { user, view, store, mock } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    await user.click(within(dialog).getByRole("button", { name: "Views" }));
    await user.click(within(dialog).getByRole("radio", { name: "Right" }));
    await user.click(within(dialog).getByRole("radio", { name: "Four views" }));
    await user.click(within(dialog).getByRole("radio", { name: "Faint lines" }));
    expect(document.querySelector(".body.panel-right")).not.toBeNull();
    const saved = await lastSave(store, mock);
    expect(saved.prefs).toMatchObject({ version: 4, inspector: "right", viewLayout: "four", grid: { style: "lines", spacing: "auto" } });
    // nothing is written to this browser's storage any more
    expect(localStorage.getItem(PREFS_KEY)).toBeNull();
    view.unmount();
    // a new page reads the profile the engine now holds (prefs.profiles
    // answering with the records saved above)
    const answer = (recordedFixtures["prefs_profiles"]?.response as { result: Record<string, unknown> }).result;
    const again = await setup({ extra: [okFixture("prefs.profiles", {}, { ...answer, found: true, prefs: saved.prefs, layout: saved.layout })] });
    expect(document.querySelector(".body.panel-right")).not.toBeNull();
    expect(document.querySelectorAll(".view-tile")).toHaveLength(4);
    // the display grid's controls are in the View's Show menu
    const show = await openShow(again.user);
    expect((within(show).getByLabelText("Grid style") as HTMLSelectElement).value).toBe("lines");
  });

  it("keep working when browser storage throws, say so, and save to the engine's profile", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("storage blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("storage blocked");
    });
    const { user, store, mock } = await setup();
    const notices = screen.getByRole("status", { name: "Notices" });
    expect(notices.textContent).toMatch(/Preferences: cannot read ion_gym.preferences from browser storage \(Error: storage blocked\)/);
    // No system preference in the test page: light is in effect; the switch reaches dark.
    await switchLightToDark(user);
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect((await lastSave(store, mock)).prefs["theme"]).toBe("dark");
  });

  it("reject a bad or older layout record, report it, use the defaults, and keep unknown entries", async () => {
    localStorage.setItem(
      LAYOUT_KEY,
      JSON.stringify({
        version: 1,
        workspaces: {
          ions: { version: 1, inspector: "right", sizes: {}, collapsed: {}, viewLayout: "four" },
          drives: { version: 2, panel: "top", sizes: { panelWidth: null, bottomHeight: null }, collapsed: { panel: false, pipeline: false }, viewLayout: "single" },
          solve: {
            version: 2,
            panel: "bottom",
            sizes: { panelWidth: null, bottomHeight: 200, retiredPanel: 50 },
            collapsed: { panel: false, pipeline: false, retiredPanel: true },
            viewLayout: "large3",
            futureKey: "kept",
          },
          futureWorkspace: { anything: true },
        },
      }),
    );
    const { user, store, mock } = await setup();
    const notices = screen.getByRole("status", { name: "Notices" });
    expect(notices.textContent).toMatch(/The saved layout for workspace "ions" was not used: record version 1, this client reads version 2/);
    expect(notices.textContent).toMatch(/workspace "drives" was not used: panel position "top"/);
    expect(notices.textContent).not.toMatch(/futureWorkspace/);
    expect(document.querySelector(".body.panel-left")).not.toBeNull();
    await user.click(workspaceTab("Solve"));
    expect(document.querySelector(".body.panel-bottom")).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "Single view" }));
    const stored = (await lastSave(store, mock)).layout;
    expect(stored.workspaces["solve"]).toMatchObject({ viewLayout: "single", futureKey: "kept", sizes: { retiredPanel: 50 }, collapsed: { retiredPanel: true } });
    expect(stored.workspaces["ions"]).toMatchObject({ version: 2, panel: "left" });
    expect(stored.workspaces["futureWorkspace"]).toEqual({ anything: true });
  });
});
