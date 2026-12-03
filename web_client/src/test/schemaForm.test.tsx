import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SchemaForm } from "../forms/SchemaForm";
import { parseSetting, settingValueOf } from "../forms/SettingsForm";
import { fieldsOf } from "../forms/schema";
import type { CommandInfo } from "../protocol/types";
import { recordedChoices, registry } from "./helpers";

function info(name: string): CommandInfo {
  const c = registry.commands.find((x) => x.name === name);
  if (c === undefined) throw new Error(`${name} is not in the registry fixture`);
  return c;
}

const byName = (n: string) => document.querySelector(`[name="${n}"]`) as HTMLElement;

function form(name: string, onSubmit = vi.fn()) {
  render(<SchemaForm info={info(name)} onSubmit={onSubmit} choices={recordedChoices} />);
  return onSubmit;
}

describe("SchemaForm from the registry fixture", () => {
  it("builds drive.set_dc: the electrode from the deck's electrodes, and volts with its x-unit V", () => {
    form("drive.set_dc");
    const f = screen.getByRole("form", { name: "drive.set_dc form" });
    const electrode = within(f).getByLabelText(/Electrode/) as HTMLSelectElement;
    expect(electrode.tagName).toBe("SELECT");
    expect(Array.from(electrode.options).map((o) => o.textContent)).toEqual(["choose...", "entrance", "centre", "exit"]);
    const volts = within(f).getByLabelText(/^DC/);
    expect(volts.getAttribute("data-unit")).toBe("V");
    expect(f.querySelector(`label[for="${volts.id}"] .unit`)?.textContent).toBe("V");
    expect(within(f).getByText(/Static \(DC\) potential on the electrode/)).toBeTruthy();
    expect(within(f).getByText("undoable")).toBeTruthy();
  });

  it("refuses to send a form with its required fields empty", async () => {
    const onSubmit = form("drive.set_dc");
    await userEvent.click(screen.getByRole("button", { name: "Run drive.set_dc" }));
    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getAllByRole("alert").map((a) => a.textContent?.trim())).toEqual(["required", "required"]);
  });

  it("sends the chosen electrode and the typed volts", async () => {
    const onSubmit = form("drive.set_dc");
    await userEvent.selectOptions(screen.getByLabelText(/Electrode/), "centre");
    await userEvent.type(screen.getByLabelText(/^DC/), "60");
    await userEvent.click(screen.getByRole("button", { name: "Run drive.set_dc" }));
    expect(onSubmit).toHaveBeenCalledWith({ electrode: "centre", volts: 60 });
  });

  it("rejects text that is not a number", async () => {
    const onSubmit = form("drive.set_dc");
    await userEvent.selectOptions(screen.getByLabelText(/Electrode/), "exit");
    await userEvent.type(screen.getByLabelText(/^DC/), "sixty");
    await userEvent.click(screen.getByRole("button", { name: "Run drive.set_dc" }));
    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toMatch(/not a finite number/);
  });

  it("shows a fixed set and a deck source as selects, and sends only what changed", async () => {
    const onSubmit = form("analysis.impact");
    const hist = byName("hist_axis") as HTMLSelectElement;
    expect(Array.from(hist.options).map((o) => o.textContent)).toEqual(["default: t", "t", "y", "z", "x"]);
    const station = byName("station") as HTMLSelectElement;
    expect(Array.from(station.options).map((o) => o.textContent)).toEqual(["optional", "detector", "x=+20"]);
    const figure = byName("figure") as HTMLInputElement;
    expect(figure.type).toBe("checkbox");
    expect(figure.checked).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "Run analysis.impact" }));
    expect(onSubmit).toHaveBeenLastCalledWith({});
    await userEvent.selectOptions(hist, "y");
    await userEvent.selectOptions(station, "detector");
    await userEvent.click(figure);
    await userEvent.click(screen.getByRole("button", { name: "Run analysis.impact" }));
    expect(onSubmit).toHaveBeenLastCalledWith({ station: "detector", hist_axis: "y", figure: false });
  });

  it("shows an empty deck source as a disabled control with the engine's reason", () => {
    form("drive.set_group");
    const name = byName("name") as HTMLSelectElement;
    expect(name.disabled).toBe(true);
    expect(name.textContent).toBe("the deck declares no RF drive group");
    expect(name.getAttribute("title")).toBe("the deck declares no RF drive group");
  });

  it("offers a deck-chosen list as tags with an add box", async () => {
    const onSubmit = form("analysis.plot");
    const masses = screen.getByRole("group", { name: "Mass" });
    expect(masses.textContent).toContain("none chosen: every ion");
    await userEvent.type(within(masses).getByRole("combobox", { name: "Add to mass" }), "100");
    expect(within(masses).getByRole("button", { name: "Remove 100" })).toBeTruthy();
    await userEvent.selectOptions(byName("x"), "t");
    await userEvent.selectOptions(byName("y"), "ke_ev");
    await userEvent.click(screen.getByRole("button", { name: "Run analysis.plot" }));
    expect(onSubmit).toHaveBeenLastCalledWith({ x: "t", y: "ke_ev", masses: ["100"] });
  });

  it("shows the schema's default, or that a field is optional, never 'engine default'", async () => {
    const onSubmit = form("fly.run");
    expect((byName("seed") as HTMLInputElement).placeholder).toBe("optional");
    expect((byName("workers") as HTMLInputElement).placeholder).toBe("default: 0");
    expect(screen.getByText(/Run seed; empty: the build's/)).toBeTruthy();
    // Ions to fly is typed as ranges and sent as [first, last] pairs; its
    // empty text is the engine's
    expect((byName("ions") as HTMLInputElement).placeholder).toBe("every ion");
    await userEvent.type(byName("ions"), "0-2, 7");
    await userEvent.click(screen.getByRole("button", { name: "Run fly.run" }));
    expect(onSubmit).toHaveBeenLastCalledWith({ ions: [[0, 2], [7, 7]] });
  });

  it("never says 'engine default' in any command's form", () => {
    for (const c of registry.commands) {
      const { container, unmount } = render(<SchemaForm info={c} onSubmit={() => {}} choices={recordedChoices} />);
      const text = [container.textContent ?? "", ...Array.from(container.querySelectorAll("[placeholder]")).map((e) => e.getAttribute("placeholder") ?? "")].join(" ");
      expect(text, c.name).not.toMatch(/engine default/i);
      unmount();
    }
  });

  it("offers a nullable boolean as a three-way select", async () => {
    const onSubmit = form("bounds.set");
    const on = byName("x_max_on") as HTMLSelectElement;
    expect(Array.from(on.options).map((o) => o.value)).toEqual(["", "true", "false"]);
    await userEvent.selectOptions(on, "true");
    expect(byName("x_max").getAttribute("data-unit")).toBe("mm");
    await userEvent.type(byName("x_max"), "220");
    await userEvent.click(screen.getByRole("button", { name: "Run bounds.set" }));
    expect(onSubmit).toHaveBeenLastCalledWith({ x_max: 220, x_max_on: true });
  });

  it("reads units only from x-unit", () => {
    const units = Object.fromEntries(fieldsOf(info("gas.set").schema).map((f) => [f.name, f.unit]));
    expect(units).toEqual({ P_torr: "Torr", T_k: "K", enabled: null, gas: null, gas_diam_nm: "nm", model: null, sigma_m2: "m^2", sigma_model: null });
  });
});

// The settings forms show numbers at the viewer's decimal places; a number
// list is one field, so editing one entry must not send the others rounded.
describe("a settings form's number list, rounded for display", () => {
  const round = { decimals: 3, precision: 4 };
  const field = (cmd: string, n: string) => {
    const f = fieldsOf(info(cmd).schema).find((x) => x.name === n);
    if (f === undefined) throw new Error(`${cmd} has no ${n} in the registry fixture`);
    return f;
  };
  const LISTS: [string, string][] = [
    ["source.set", "mz_list"],
    ["source.set", "box_mm"],
    ["source.set", "direction"],
    ["source.set", "fwhm_mm"],
    ["source.set", "trunc_mm"],
    ["drive.set_group", "table_t_us"],
    ["drive.set_group", "table_v"],
  ];

  it("sends each untouched entry at every digit the deck holds, and the edited one as typed", () => {
    for (const [cmd, n] of LISTS) {
      const f = field(cmd, n);
      const deck = f.list?.parts != null ? f.list.parts.map((_p, i) => 1.23456789 + i) : [100.12345, 200.98765];
      const shown = settingValueOf(f, deck, round);
      expect(shown, `${cmd}.${n}`).not.toContain(String(deck[0]));
      const edited = String(shown).replace(/[^,]+$/, " 7.25");
      const sent = parseSetting(f, edited, deck, shown);
      expect(sent, `${cmd}.${n}`).toEqual({ value: [...deck.slice(0, -1), 7.25] });
    }
  });

  it("keeps the untouched entries when an entry is added or removed", () => {
    const f = field("source.set", "mz_list");
    const deck = [100.12345, 200.98765, 300.5556];
    const shown = settingValueOf(f, deck, round);
    expect(shown).toBe("100.123, 200.988, 300.556");
    expect(parseSetting(f, "50, 100.123, 200.988, 300.556", deck, shown)).toEqual({ value: [50, ...deck] });
    expect(parseSetting(f, "100.123, 300.556", deck, shown)).toEqual({ value: [100.12345, 300.5556] });
    expect(parseSetting(f, "100.123, 200.9, 300.556", deck, shown)).toEqual({ value: [100.12345, 200.9, 300.5556] });
  });
});
