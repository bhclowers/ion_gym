import { act, cleanup, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { ChoiceSources, EngineState } from "../protocol/types";
import appCss from "../styles/app.css?raw";
import {
  chooseAppMenu,
  choicesFixture,
  edited,
  einzelState,
  okFixture,
  registry,
  requestsTo,
  sectionButton,
  setup,
  stateOf,
  valuesFixture,
} from "./helpers";

const byName = (root: ParentNode, n: string) => root.querySelector(`[name="${n}"]`) as HTMLInputElement & HTMLSelectElement;
const settingsForm = (label: string) => screen.findByRole("form", { name: label });

// ---------------------------------------------------------------- Physics

const physicsExtra = [
  valuesFixture("integration.set", null, { dt_ns: 2.0, max_records: 100000, rec_every: 4, record_channels: ["ke_ev"], t_max_us: 60.0 }),
  valuesFixture("bounds.set", null, {
    x_min_on: false,
    x_min: 0.0,
    x_max_on: true,
    x_max: 220.0,
    y_min_on: false,
    y_min: -50.0,
    y_max_on: false,
    y_max: 50.0,
    z_min_on: false,
    z_min: -50.0,
    z_max_on: false,
    z_max: 50.0,
  }),
  okFixture("gas.set", { P_torr: 2, enabled: true }, { changed: ["P_torr", "enabled"] }, edited(einzelState)),
];

describe("workspace settings", () => {
  it("are filled from deck.values; Apply sends only the changed fields as one command; values are read again after", async () => {
    const { user, mock } = await setup({ extra: physicsExtra });
    await user.keyboard("5");
    const gas = await settingsForm("gas.set settings");
    await waitFor(() => expect(byName(gas, "P_torr").value).toBe("0"));
    expect(byName(gas, "P_torr").getAttribute("data-unit")).toBe("Torr");
    expect(byName(gas, "gas").selectedOptions[0]?.textContent).toBe("N2");
    expect(byName(gas, "model").selectedOptions[0]?.textContent).toBe("hs");
    const enabled = within(gas).getByRole("switch", { name: /Gas on/ }) as HTMLInputElement;
    expect(enabled.checked).toBe(false);
    expect(within(gas).getByRole("button", { name: "Apply gas.set" }).getAttribute("aria-disabled")).toBe("true");

    await user.clear(byName(gas, "P_torr"));
    await user.type(byName(gas, "P_torr"), "2");
    await user.click(enabled);
    expect(gas.querySelectorAll('[data-changed="true"]')).toHaveLength(2);
    expect(within(gas).getAllByLabelText("changed")).toHaveLength(2);
    const before = requestsTo(mock, "deck.values").length;
    await user.click(within(gas).getByRole("button", { name: "Apply gas.set" }));
    expect(requestsTo(mock, "gas.set")).toEqual([{ P_torr: 2, enabled: true }]);
    await waitFor(() => expect(requestsTo(mock, "deck.values").length).toBeGreaterThan(before));
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("Revert restores the deck's values", async () => {
    const { user } = await setup({ extra: physicsExtra });
    await user.keyboard("5");
    const gas = await settingsForm("gas.set settings");
    await waitFor(() => expect(byName(gas, "T_k").value).toBe("300"));
    await user.clear(byName(gas, "T_k"));
    await user.type(byName(gas, "T_k"), "350");
    await user.click(within(gas).getByRole("button", { name: "Revert" }));
    expect(byName(gas, "T_k").value).toBe("300");
    expect(gas.querySelectorAll('[data-changed="true"]')).toHaveLength(0);
  });

  it("show help with the cost line on hover and on keyboard focus", async () => {
    const { user } = await setup({ extra: physicsExtra });
    await user.keyboard("5");
    const gas = await settingsForm("gas.set settings");
    const help = await within(gas).findByRole("button", { name: "Help: Pressure" });
    const tip = document.getElementById(help.getAttribute("aria-describedby") ?? "") as HTMLElement;
    expect(tip.getAttribute("role")).toBe("tooltip");
    expect(tip.hidden).toBe(true);
    await user.hover(help);
    expect(tip.hidden).toBe(false);
    expect(tip.textContent).toContain("Buffer-gas pressure");
    expect(tip.textContent).toContain("Affects the next flight only");
    // The tip closes a moment after the pointer or focus leaves.
    await user.unhover(help);
    await waitFor(() => expect(tip.hidden).toBe(true));
    act(() => help.focus());
    expect(tip.hidden).toBe(false);
    act(() => help.blur());
    await waitFor(() => expect(tip.hidden).toBe(true));
    await user.click(sectionButton("Integration"));
    const method = await screen.findByRole("form", { name: /integration.set/ });
    expect(method).toBeTruthy();
  });

  it("a channel added as a tag is marked changed and Apply sends the whole list", async () => {
    const { user, mock } = await setup({ extra: physicsExtra });
    await user.keyboard("5");
    await user.click(sectionButton("Integration"));
    const integration = await settingsForm("integration.set settings");
    const channels = within(integration).getByRole("group", { name: "Extra channels" });
    await waitFor(() => expect(within(channels).getByRole("button", { name: "Remove ke_ev" })).toBeTruthy());
    await user.type(within(channels).getByRole("combobox", { name: "Add to extra channels" }), "speed");
    expect(integration.querySelector('[data-field="record_channels"]')?.getAttribute("data-changed")).toBe("true");
    await user.click(within(integration).getByRole("button", { name: "Apply integration.set" }));
    expect(requestsTo(mock, "integration.set")).toEqual([{ record_channels: ["ke_ev", "speed"] }]);
  });

  it("lay out bounds one axis per row, offer record_channels as tags, and never say 'engine default'", async () => {
    const { user } = await setup({ extra: physicsExtra });
    await user.keyboard("5");
    await user.click(sectionButton("Bounds"));
    const bounds = await settingsForm("bounds.set settings");
    const x = within(bounds).getByRole("group", { name: "x" });
    expect(Array.from(x.querySelectorAll("[data-field]")).map((e) => e.getAttribute("data-field"))).toEqual(["x_min_on", "x_min", "x_max_on", "x_max"]);
    await waitFor(() => expect(byName(x, "x_max").value).toBe("220"));
    expect((within(x).getByRole("switch", { name: /Plane at x max/ }) as HTMLInputElement).checked).toBe(true);
    await user.click(sectionButton("Integration"));
    const integration = await settingsForm("integration.set settings");
    const channels = within(integration).getByRole("group", { name: "Extra channels" });
    // Only what is chosen shows, as tags; the add box lists the other 16.
    expect(within(channels).queryAllByRole("checkbox")).toHaveLength(0);
    expect(within(channels).getByRole("button", { name: "Remove ke_ev" })).toBeTruthy();
    const add = within(channels).getByRole("combobox", { name: "Add to extra channels" });
    expect(document.getElementById(add.getAttribute("list") ?? "")?.querySelectorAll("option")).toHaveLength(16);
    const text = [document.body.textContent ?? "", ...Array.from(document.querySelectorAll("[placeholder]")).map((e) => e.getAttribute("placeholder"))].join(" ");
    expect(text).not.toMatch(/engine default/i);
  });

  it("say so when the deck has no value of a source", async () => {
    const { user } = await setup();
    await user.keyboard("2");
    await user.click(sectionButton("RF groups"));
    expect(await screen.findByText("No RF groups in this deck")).toBeTruthy();
    await user.click(sectionButton("DC ladders"));
    expect(screen.getByText("No DC ladders in this deck")).toBeTruthy();
    expect(screen.getByRole("button", { name: "New DC ladder" })).toBeTruthy();
  });
});

// ---------------------------------------------------------------- Drives

// The recorded RF ring stack's state; the deck the Drives tests show is
// their own (drivesExtra), with the recorded wave's ladder (drive_build_tw).
const rfStack: EngineState = stateOf("deck_load_rf");
const tw = ["ring_01", "ring_02", "ring_03", "ring_04", "ring_05", "ring_06"];
const electrodeNames = ["rail_a", "rail_b", "e1", "e2", "e3", "e4", ...tw];

function electrode(name: string, rf: string[], ladder: string | null, index: number | null, dc = 0) {
  return { name, rf_groups: rf, dc_group: ladder, dc_index: index, dc, is_grid: false };
}

const none = (why: string) => ({ values: [], why });
const rfStackChoices: ChoiceSources = {
  electrodes: { values: electrodeNames, why: null },
  drive_groups: { values: ["RFA", "PH0", "PH1", "PH2", "PH3"], why: null },
  dc_groups: { values: ["ladder", "other"], why: null },
  travelling_waves: { values: ["PH"], why: null },
  stations: none("the deck has no station"),
  impact_surfaces: none("no stored run"),
  runs: none("no stored run"),
  channels: none("no stored run"),
  masses: none("no stored run"),
  recordable_channels: none("not needed here"),
  cache_keys: none("the cache is empty"),
  deck_sections: { values: ["geometry"], why: null },
};

const ph = {
  prefix: "PH",
  groups: ["PH0", "PH1", "PH2", "PH3"],
  electrodes: tw,
  n_phases: 4,
  waveform: "square",
  electrodes_up: 2,
  frequency_hz: 40000.0,
  amplitude_v: 4.0,
  offset_v: 0.0,
  phase_step_deg: -90.0,
  not_recoverable: { offset_v: "the phase groups' offsets differ" },
};

const drivesExtra = [
  okFixture("deck.show", {}, {
    name: rfStack.deck,
    deck: {
      name: rfStack.deck,
      geometry: {
        width_mm: 40,
        height_mm: 20,
        depth_mm: 1.6,
        electrodes: [
          electrode("rail_a", ["RFA"], null, null, 5),
          electrode("rail_b", [], null, null),
          electrode("e1", [], "ladder", 1),
          electrode("e2", [], "ladder", 2),
          electrode("e3", [], null, null),
          electrode("e4", [], "other", 1),
          ...tw.map((t, i) => electrode(t, [`PH${i % 4}`], null, null)),
        ],
        rf_groups: [{ name: "RFA" }],
        dc_groups: [{ name: "ladder" }, { name: "other" }],
      },
      stations: [],
    },
  }),
  choicesFixture(rfStackChoices),
  valuesFixture("drive.set_group_members", "RFA", { electrodes: ["rail_a"] }),
  valuesFixture("drive.set_dc_group", "ladder", { v_in: 0.0, v_out: 100.0, mode: "set" }),
  valuesFixture("drive.set_dc_group", "other", { v_in: 0.0, v_out: 10.0, mode: "add" }),
  valuesFixture("drive.set_dc_members", "ladder", { electrodes: ["e1", "e2"] }),
  valuesFixture("drive.set_dc_members", "other", { electrodes: ["e4"] }),
  okFixture("drive.list_tw", {}, { travelling_waves: [ph] }),
  valuesFixture("drive.retune_tw", "PH", { amplitude_v: 4.0, electrodes_up: 2, frequency_hz: 40000.0, offset_v: 0.0, phase_step_deg: -90.0, waveform: "square" }),
];

async function drives(section?: string, more: Fixture[] = []) {
  const ctx = await setup({
    extra: [...more, ...drivesExtra],
    mockOptions: { state: rfStack },
    ready: async () => {
      const list = await screen.findByRole("table", { name: "Electrodes" });
      await within(list).findByRole("button", { name: /rail_a/ });
    },
  });
  await ctx.user.keyboard("2");
  await ctx.user.click(sectionButton("RF groups"));
  const table = await screen.findByRole("table", { name: "RF groups" });
  await waitFor(() => expect(table.querySelector('[data-group="RFA"] [name="amplitude_v"]')).not.toBeNull());
  if (section !== undefined) await ctx.user.click(sectionButton(section));
  return ctx;
}

describe("the Drives workspace", () => {
  it("RF groups: one row per group with its settings filled, members as tags; one Apply sends each group's changes", async () => {
    const extra = [
      okFixture("drive.set_group", { name: "RFA", amplitude_v: 50 }, { changed: ["amplitude_v"] }, edited(rfStack)),
      okFixture("drive.set_group_members", { name: "RFA", electrodes: ["rail_a", "rail_b"] }, { added: ["rail_b"] }, edited(edited(rfStack))),
    ];
    const { user, mock } = await drives(undefined, extra);
    const table = screen.getByRole("table", { name: "RF groups" });
    const row = table.querySelector('[data-group="RFA"]') as HTMLElement;
    await waitFor(() => expect(byName(row, "amplitude_v").value).toBe("30"));
    expect(byName(row, "waveform").selectedOptions[0]?.textContent).toBe("sin");
    expect(byName(row, "phase_deg").value).toBe("0");
    expect(row.querySelector('[data-field="duty"]')?.closest("details")?.open).toBe(false);
    const members = within(row).getByRole("group", { name: "RFA members" });
    expect(within(members).getByRole("button", { name: "Remove rail_a" })).toBeTruthy();
    await user.type(within(members).getByRole("combobox", { name: "Add to rfa members" }), "rail_b");
    await user.clear(byName(row, "amplitude_v"));
    await user.type(byName(row, "amplitude_v"), "50");
    const summary = document.querySelector(".change-summary")?.textContent ?? "";
    expect(summary).toBe("2 changes: RFA Amplitude (0-to-peak) 30 V → 50 V; RFA members");
    await user.click(screen.getByRole("button", { name: "Apply the RF group changes" }));
    await waitFor(() => expect(requestsTo(mock, "drive.set_group_members")).toEqual([{ name: "RFA", electrodes: ["rail_a", "rail_b"] }]));
    expect(requestsTo(mock, "drive.set_group")).toEqual([{ name: "RFA", amplitude_v: 50 }]);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("every column of the Electrodes, RF groups and Traveling waves tables carries the engine's help, as the DC ladders' fields do; the RF amplitude's label says zero to peak", async () => {
    const { user } = await drives();
    const schema = (cmd: string) => registry.commands.find((c) => c.name === cmd)?.schema.properties ?? {};
    // the "?" next to a head, and its tooltip: the engine's help for that field
    const tips = (root: HTMLElement) =>
      within(root)
        .getAllByRole("button", { name: /^Help: / })
        .map((b) => [b.getAttribute("aria-label")?.slice("Help: ".length), document.getElementById(b.getAttribute("aria-describedby")!)?.querySelector(".helptip-doc")?.textContent]);
    const want = (cmd: string, names: string[]) => names.map((n) => [schema(cmd)[n]?.["x-label"], schema(cmd)[n]?.description]);
    const rfHead = screen.getByRole("table", { name: "RF groups" }).querySelector(".rf-head") as HTMLElement;
    expect(tips(rfHead)).toEqual(want("drive.set_group", ["waveform", "amplitude_v", "frequency_hz", "phase_deg", "offset_v"]));
    // zero to peak in the label itself, the engine's, not only in its help
    expect(schema("drive.set_group")["amplitude_v"]?.["x-label"]).toBe("Amplitude (0-to-peak)");
    expect(rfHead.textContent).toContain("Amplitude (0-to-peak)");
    const more = screen.getByRole("table", { name: "RF groups" }).querySelector(".rf-more") as HTMLElement;
    expect(tips(more)).toEqual(want("drive.set_group", ["duty", "interp", "table_t_us", "table_v"]));
    await user.click(sectionButton("Electrodes"));
    const elHead = (await screen.findByRole("table", { name: "Electrodes" })).querySelector(".el-head") as HTMLElement;
    expect(tips(elHead)).toEqual([...want("drive.set_dc", ["electrode", "volts"]), ...want("electrode.assign", ["rf_groups", "dc_group", "dc_index"])]);
    await user.click(sectionButton("Traveling waves"));
    const card = await screen.findByRole("article", { name: "Traveling wave PH" });
    await waitFor(() => expect(card.querySelector(".tw-retune")).not.toBeNull());
    expect(tips(card)).toEqual(want("drive.retune_tw", ["amplitude_v", "frequency_hz", "offset_v", "waveform", "electrodes_up", "start_phase_deg", "phase_step_deg"]));
  });

  it("RF groups: the header names the groups a traveling wave owns, and Revert drops every change", async () => {
    const { user } = await drives();
    expect(screen.getByRole("region", { name: "RF groups" }).querySelector(".section-note")?.textContent).toBe(
      "1 group · PH0–PH3 belong to the traveling wave PH",
    );
    const row = screen.getByRole("table", { name: "RF groups" }).querySelector('[data-group="RFA"]') as HTMLElement;
    await waitFor(() => expect(byName(row, "offset_v").value).toBe("0"));
    await user.clear(byName(row, "offset_v"));
    await user.type(byName(row, "offset_v"), "3");
    expect(row.querySelector('[data-field="offset_v"]')?.getAttribute("data-changed")).toBe("true");
    await user.click(screen.getByRole("button", { name: "Revert" }));
    expect(byName(row, "offset_v").value).toBe("0");
    expect(document.querySelector(".change-summary")?.textContent).toBe("No changes");
  });

  it("the Electrodes section is a table of each electrode's DC, RF groups, DC ladder and ladder number", async () => {
    await drives("Electrodes");
    const table = await screen.findByRole("table", { name: "Electrodes" });
    const row = (n: string) => {
      const r = table.querySelector(`[data-electrode="${n}"]`) as HTMLElement;
      const tags = Array.from(r.querySelectorAll("[data-tag]")).map((t) => t.getAttribute("data-tag"));
      return [byName(r, "volts").value, tags.join(", ") || "none", byName(r, "dc_group").value || "none", byName(r, "dc_index").value, byName(r, "dc_index").disabled];
    };
    expect(row("rail_a")).toEqual(["5", "RFA", "none", "", true]);
    expect(row("e2")).toEqual(["0", "none", "ladder", "2", false]);
    // each head the engine's label (its help beside it, tested with the other tables)
    expect(within(table).getAllByRole("columnheader").map((h) => h.querySelector(".field-name")?.textContent)).toEqual(["Electrode", "DC voltages", "RF groups", "DC ladder", "Ladder number"]);
  });

  it("the Electrodes table's columns are capped and packed at the left; the spare width goes to the last, empty track", () => {
    // jsdom lays nothing out, so the rule itself is read: a column sized as
    // a share of the panel (fr) or by its content (auto) is what spread the
    // controls and left a wide gap between RF groups and DC ladder.
    const rule = /\.el-grid \{([^}]*)\}/.exec(appCss)?.[1] ?? "";
    const columns = /grid-template-columns:([^;]*);/.exec(rule)?.[1] ?? "";
    const tracks: string[] = [];
    let depth = 0;
    let cur = "";
    for (const ch of columns.trim()) {
      if (ch === "(") depth += 1;
      if (ch === ")") depth -= 1;
      if (/\s/.test(ch) && depth === 0) {
        if (cur !== "") tracks.push(cur);
        cur = "";
      } else cur += ch;
    }
    if (cur !== "") tracks.push(cur);
    const columnTracks = tracks.slice(0, -1);
    expect(columnTracks).toHaveLength(5);
    for (const t of columnTracks) expect(t, t).toMatch(/^minmax\(0, calc\(var\(--target\) \* [\d.]+\)\)$/);
    expect(tracks[tracks.length - 1]).toBe("minmax(0, 1fr)");
  });

  it("DC ladder: members in ladder order as numbered tags; another ladder's electrode is refused with the reason; reorder and Apply", async () => {
    const { user, mock } = await drives("DC ladders");
    const card = screen.getByRole("region", { name: "DC ladder ladder" });
    const order = await within(card).findByRole("list", { name: "ladder ladder order" });
    expect(within(order).getAllByRole("listitem").map((li) => li.getAttribute("data-member"))).toEqual(["e1", "e2"]);
    const add = within(card).getByRole("combobox", { name: "Add to ladder ladder" });
    await user.type(add, "e4");
    expect(within(card).getByRole("alert").textContent).toBe("e4 cannot be added: in ladder other");
    await user.clear(add);
    await user.type(add, "e3");
    await user.click(within(card).getByRole("button", { name: "Move e3 earlier" }));
    expect(within(order).getAllByRole("listitem").map((li) => li.getAttribute("data-member"))).toEqual(["e1", "e3", "e2"]);
    await user.click(within(card).getByRole("button", { name: "Apply ladder members" }));
    expect(requestsTo(mock, "drive.set_dc_members")).toEqual([{ name: "ladder", electrodes: ["e1", "e3", "e2"] }]);
  });

  it("auto-number by z is disabled, with the reason, while the raster is not fresh (pending, before any solve)", async () => {
    await drives("DC ladders");
    const card = screen.getByRole("region", { name: "DC ladder ladder" });
    const auto = within(card).getByRole("button", { name: "Auto-number ladder by z" });
    expect(auto.getAttribute("aria-disabled")).toBe("true");
    expect(auto.getAttribute("title")).toMatch(/auto-numbering needs a fresh field; the raster stage is pending: not yet computed/);
  });

  it("traveling wave card: retune sends only the changed parameters; Reverse direction; an unrecoverable value shows why", async () => {
    const { user, mock } = await drives("Traveling waves");
    const card = await screen.findByRole("article", { name: "Traveling wave PH" });
    expect(within(card).getByText("4 phases · square · groups PH0–PH3")).toBeTruthy();
    const settings = await within(card).findByRole("form", { name: "drive.retune_tw PH settings" });
    await waitFor(() => expect(byName(settings, "amplitude_v").value).toBe("4"));
    expect(within(card).getByText("of 4")).toBeTruthy();
    expect(settings.querySelector('[data-field="phase_step_deg"]')?.textContent).toContain("-90 deg");
    expect(within(card).getByRole("list", { name: "PH ladder" }).children).toHaveLength(6);
    expect(within(card).getByText("The deck cannot recover this: the phase groups' offsets differ")).toBeTruthy();
    await user.clear(byName(settings, "amplitude_v"));
    await user.type(byName(settings, "amplitude_v"), "6");
    await user.clear(byName(settings, "electrodes_up"));
    await user.type(byName(settings, "electrodes_up"), "1");
    await user.click(within(settings).getByRole("button", { name: "Apply drive.retune_tw PH" }));
    expect(requestsTo(mock, "drive.retune_tw")).toEqual([{ amplitude_v: 6, electrodes_up: 1, prefix: "PH" }]);
    await user.click(within(card).getByRole("button", { name: "Reverse PH" }));
    expect(requestsTo(mock, "drive.reverse_tw")).toEqual([{ prefix: "PH" }]);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("traveling wave card: says where the wave moves, or the engine's reason it names no electrode", async () => {
    await drives("Traveling waves", [okFixture("drive.list_tw", {}, { travelling_waves: [{ ...ph, toward: "ring_01", toward_why: null }] })]);
    let card = await screen.findByRole("article", { name: "Traveling wave PH" });
    expect(card.querySelector(".tw-head")?.textContent).toContain("4 phases · square · groups PH0–PH3 · moves toward ring_01");
    cleanup();
    await drives("Traveling waves", [okFixture("drive.list_tw", {}, { travelling_waves: [{ ...ph, toward: null, toward_why: "standing pattern" }] })]);
    card = await screen.findByRole("article", { name: "Traveling wave PH" });
    const why = card.querySelector("[data-toward-why]");
    expect(why?.textContent?.trim()).toBe("· standing pattern");
    expect(why?.className).toBe("muted");
    expect(card.textContent).not.toContain("moves toward");
  });

  it("the builder opens from New traveling wave, picks the ladder in order and sends drive.build_tw", async () => {
    const { user, mock } = await drives("Traveling waves");
    expect(screen.queryByRole("region", { name: "New traveling wave" })).toBeNull();
    await user.click(screen.getByRole("button", { name: "New traveling wave" }));
    const builder = screen.getByRole("region", { name: "New traveling wave" });
    const add = within(builder).getByRole("combobox", { name: "Add to the wave" });
    for (const t of tw) await user.type(add, t);
    expect(within(builder).getAllByRole("listitem").map((li) => li.getAttribute("data-member"))).toEqual(tw);
    await user.type(byName(builder, "n_phases"), "4");
    expect(byName(builder, "waveform").selectedOptions[0]?.textContent).toBe("square");
    await user.type(byName(builder, "electrodes_up"), "2");
    expect(within(builder).getByText(/1 to 3/)).toBeTruthy();
    // The frequency shows in the step its default picks (25 kHz): 40 kHz is sent as 40000 Hz.
    expect(byName(builder, "frequency_hz").getAttribute("data-unit")).toBe("kHz");
    await user.type(byName(builder, "frequency_hz"), "40");
    await user.type(byName(builder, "amplitude_v"), "4");
    await user.type(byName(builder, "prefix"), "PH");
    await user.click(within(builder).getByRole("button", { name: "Build the traveling wave" }));
    const expected = (recordedFixtures["drive_build_tw"]?.request.body as { args: unknown }).args;
    expect(requestsTo(mock, "drive.build_tw")).toEqual([expected]);
    await waitFor(() => expect(document.querySelector('[data-outcome="ok"]')?.textContent).toContain("drive.build_tw"));
  });

  it("hides electrodes up unless the waveform is square, and Rebuild opens the builder filled", async () => {
    const { user } = await drives("Traveling waves");
    await user.click(screen.getByRole("button", { name: "New traveling wave" }));
    let builder = screen.getByRole("region", { name: "New traveling wave" });
    await user.selectOptions(byName(builder, "waveform"), "sin");
    expect(byName(builder, "electrodes_up")).toBeNull();
    await user.click(await screen.findByRole("button", { name: "Rebuild PH" }));
    builder = screen.getByRole("region", { name: "New traveling wave" });
    expect(within(builder).getByRole("heading").textContent).toBe("Rebuild traveling wave PH");
    expect(within(builder).getAllByRole("listitem").map((li) => li.getAttribute("data-member"))).toEqual(tw);
    expect(byName(builder, "n_phases").value).toBe("4");
    expect(byName(builder, "prefix").value).toBe("PH");
  });
});

// ---------------------------------------------------------------- status

describe("status and activity", () => {
  it("the status bar shows the latest log line's level as an icon and a word", async () => {
    const { mock } = await setup();
    act(() => mock.push({ event: "log", data: { text: "[ADVISORY] dt_ns is unset", level: "advisory", source: "engine" } }));
    const latest = document.querySelector("[data-latest-level]") as HTMLElement;
    expect(latest.getAttribute("data-latest-level")).toBe("advisory");
    const badge = latest.querySelector(".level") as HTMLElement;
    expect(badge.textContent?.trim()).toBe("advisory");
    expect(badge.querySelector("svg")).not.toBeNull();
    expect(latest.textContent).toContain("[ADVISORY] dt_ns is unset");
  });

  it("the Activity panel lists every log line with time, level and source, filtered by level", async () => {
    const { user, mock } = await setup();
    act(() => mock.replayRecordedEvents());
    await chooseAppMenu(user, "Activity");
    const panel = await screen.findByRole("complementary", { name: "Activity" });
    const lines = () => within(panel).getAllByRole("listitem");
    // The recorded mid-flight event names its live run, whose paths the mock
    // has no answer for (a read that failed, noted); the recorded flight ends
    // done, so the statistics are refreshed after it.
    expect(lines().map((l) => l.getAttribute("data-level"))).toEqual(["info", "advisory", "info", "info", "info", "warning", "info"]);
    expect(lines()[0]?.textContent).toMatch(/\d\d:\d\d:\d\d.*info.*engine.*\[seed\] random mode/);
    expect(lines()[5]?.textContent).toMatch(/client.*The live paths \(view\.paths live\) could not be read/);
    expect(lines()[6]?.textContent).toMatch(/client.*stats updated after the flight/);
    await user.selectOptions(within(panel).getByLabelText("Level"), "advisory");
    expect(lines()).toHaveLength(1);
    expect(lines()[0]?.textContent).toContain("[ADVISORY] integration: dt_ns is unset");
    await user.selectOptions(within(panel).getByLabelText("Level"), "warning");
    expect(lines()).toHaveLength(1);
    expect(lines()[0]?.textContent).toContain("The live paths (view.paths live) could not be read");
  });

  it("the status bar counts the deck's advisories and opens them", async () => {
    const advisories = [
      { text: "[ADVISORY] gas: dt is coarse for the collision rate", level: "advisory" },
      { text: "[ADVISORY] integration: max_records may stop recording", level: "advisory" },
    ];
    const { user } = await setup({ extra: [okFixture("deck.advisories", {}, { advisories })] });
    const button = await screen.findByRole("button", { name: "2 advisories" });
    await user.click(button);
    const panel = await screen.findByRole("complementary", { name: "Advisories" });
    expect(within(panel).getAllByRole("listitem").map((l) => l.textContent?.trim())).toEqual(advisories.map((a) => `advisory ${a.text}`));
  });

  it("a read that fails is shown where it was needed and in the activity, not as a dialog", async () => {
    const { user } = await setup();
    await user.keyboard("3");
    const method = await screen.findByRole("region", { name: "Field method (geometry.set_field_method)" });
    await within(method).findByText(/The current values could not be read: no recorded fixture/);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    const latest = document.querySelector("[data-latest-level]");
    expect(latest?.getAttribute("data-latest-level")).toBe("warning");
    expect(latest?.textContent).toContain("deck.values could not be read");
  });
});
