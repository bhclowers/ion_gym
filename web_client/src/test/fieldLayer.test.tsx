// The field layer (board R5): each state renders the engine's text (drawn,
// zero field, not solved, drive changed with Re-weight, loading); shading
// and opacity send no request while quantity and cut changes ask view.field
// again, with the cache keyed by what is sent. On the mock transport with
// the recorded toy-lens fixtures (view_field*); jsdom has no WebGL, so
// these read what the tab says and asks, not what the canvas draws.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { EngineState, Envelope } from "../protocol/types";
import { fieldArgsOf } from "../state/fieldLayer";
import { fieldKeyOf } from "../state/viewData";
import { einzelState, okFixture, requestsTo, setup } from "./helpers";

type FieldResult = Record<string, unknown> & {
  legend: { name: string; lo_text: string; hi_text: string; lines_text: string };
  status: string;
  staleness: Record<string, unknown>;
  views: Record<string, Record<string, unknown> & { note?: string; kind: string }>;
};

const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: FieldResult }).result;
const field = resultOf("view_field");
const scene = (recordedFixtures["view_scene"]?.response as { result: { views: { id: string; label: string; kind: string; enabled: boolean }[] } }).result;
const section = scene.views.find((v) => v.kind === "section") as { id: string; label: string };
const endOn = scene.views.find((v) => v.kind === "end-on") as { id: string; label: string };

const figure = (v: { label: string }) => screen.findByRole("figure", { name: `${v.label} view` });
const legend = () => document.querySelector(".view-legend-row")?.textContent ?? "";

async function drawn(extra: Fixture[] = []) {
  const ctx = await setup({ extra });
  await figure(section);
  return ctx;
}

describe("the field layer renders the engine's text in every state", () => {
  it("drawn: the legend's name, range and lines, each view's caption and the status are view.field's", async () => {
    await drawn();
    const L = field.legend;
    await waitFor(() => expect(legend()).toContain(L.name));
    expect(legend()).toContain(L.lo_text);
    expect(legend()).toContain(L.hi_text);
    expect(legend()).toContain(L.lines_text);
    expect(await within(await figure(section)).findByText(field.views[section.id]?.note ?? "")).toBeTruthy();
    expect(document.querySelector(".view-status")?.textContent).toContain(field.status);
    // the end-on view's stepper shows the engine's cut
    const cut = field.views[endOn.id]?.["cut"] as { text: string };
    expect(within(await figure(endOn)).getByText(cut.text)).toBeTruthy();
  });

  it("zero field: nothing is shaded, and the engine says why in the legend and the tile", async () => {
    const why = "Every electrode is at 0 V DC and no drive group has an offset, so the DC-only field is zero on every node. Nothing to shade; choose RF peak.";
    const views = Object.fromEntries(Object.keys(field.views).map((id) => [id, { kind: "none", reason: why, cut: null }]));
    await drawn([okFixture("view.field", {}, { ...field, zero: true, zero_reason: why, views, cut_frames: [] })]);
    await waitFor(() => expect(document.querySelector('[data-field="note"]')?.textContent).toBe(why));
    expect(document.querySelector('[data-field="drawn"]')).toBeNull();
    expect((await figure(section)).querySelector(".view-grid-note")?.textContent).toBe(why);
  });

  it("not solved: the engine's refusal, word for word, and the setting kept", async () => {
    const message = "view.field: no field is solved in this session: Solve (field.solve) builds it, then the field is drawn";
    const refusal: Fixture = { request: { method: "POST", path: "/api/command", body: { name: "view.field", args: {} } }, response: { ok: false, kind: "refused", command: "view.field", message } };
    await drawn([refusal]);
    await waitFor(() => expect(document.querySelector('[data-field="note"]')?.textContent).toBe(message));
    expect(screen.getByRole("button", { name: /^Field: / }).textContent).toBe("Field: Potential · Blue–red");
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("drive changed: the engine's banner and Re-weight, which runs field.solve; the field is marked stale", async () => {
    const staleness = {
      stale: true,
      field_weights: "aaaa",
      deck_weights: "bbbb",
      reason: "the drive changed since the field was weighted (DC, drive groups or waveforms)",
      banner: "Drive changed: the field is drawn for the voltages before the edit (hatched) until it is re-weighted: seconds, no re-solve.",
      action: { command: "field.solve", label: "Re-weight", help: "field.solve re-weights the cached bases for the current voltages: seconds, no re-solve" },
    };
    const { mock, user } = await drawn([okFixture("view.field", {}, { ...field, staleness })]);
    await waitFor(() => expect(document.querySelector('[data-banner="field-stale"]')?.textContent).toContain(staleness.banner));
    expect(within(await figure(section)).getByText("field stale").getAttribute("title")).toBe(staleness.reason);
    expect((await figure(section)).querySelector("[data-hatch]")).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "Re-weight" }));
    expect(requestsTo(mock, "field.solve")).toEqual([{}]);
  });

  it("loading: the legend says the cuts are being read until the engine answers", async () => {
    const mock = createMockTransport();
    const answer = mock.command.bind(mock);
    let release: () => void = () => undefined;
    mock.command = (name, args) => (name === "view.field" ? new Promise<Envelope>((resolve) => (release = () => resolve(answer(name, args)))) : answer(name, args));
    await setup({ mock });
    await figure(section);
    await waitFor(() => expect(document.querySelector('[data-field="note"]')?.textContent).toBe("Potential: loading the cuts from view.field…"));
    expect(within(await figure(section)).getByText("field loading…")).toBeTruthy();
    act(() => release());
    await waitFor(() => expect(legend()).toContain(field.legend.name));
  });
});

describe("what the field layer asks of the engine", () => {
  const fieldAsks = (mock: Parameters<typeof requestsTo>[0]) => requestsTo(mock, "view.field");

  it("shading, contours and opacity send no request; a quantity asks again, and going back answers from the cache", async () => {
    const { mock, user } = await drawn();
    await waitFor(() => expect(legend()).toContain(field.legend.name));
    expect(fieldAsks(mock)).toEqual([{}]);
    await user.click(screen.getByRole("button", { name: /^Field: / }));
    const menu = screen.getByRole("dialog", { name: "Field layer" });
    const sent = mock.requests.length;
    await user.click(within(menu).getByRole("switch", { name: "Shading" }));
    await user.click(within(menu).getByRole("button", { name: "More opaque" }));
    await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
    await user.click(within(menu).getByRole("switch", { name: "Contours" }));
    await user.click(within(menu).getByRole("switch", { name: "Contours" }));
    expect(mock.requests.slice(sent)).toEqual([]);
    await user.click(within(menu).getByRole("radio", { name: "|E|" }));
    await waitFor(() => expect(legend()).toContain(resultOf("view_field_emag").legend.name));
    expect(fieldAsks(mock)).toEqual([{}, { quantity: "e_mag" }]);
    await user.click(within(menu).getByRole("radio", { name: "Potential" }));
    await waitFor(() => expect(legend()).toContain(field.legend.name));
    expect(fieldAsks(mock)).toEqual([{}, { quantity: "e_mag" }]);
    // both off: the layer is off, asks for nothing and draws nothing
    await user.click(within(menu).getByRole("switch", { name: "Shading" }));
    await user.click(within(menu).getByRole("switch", { name: "Contours" }));
    await waitFor(() => expect(document.querySelector('[data-field="drawn"]')).toBeNull());
    expect(fieldAsks(mock)).toEqual([{}, { quantity: "e_mag" }]);
  });

  it("a cut step asks view.field for the next node, and view.scene nothing (the r-z end-on cut is the layer's)", async () => {
    const { mock, user } = await drawn();
    const fig = await figure(endOn);
    const first = field.views[endOn.id]?.["cut"] as { text: string; at_mm: number; step_mm: number };
    await waitFor(() => expect(within(fig).getByText(first.text)).toBeTruthy());
    const scenes = requestsTo(mock, "view.scene").length;
    await user.click(within(fig).getByRole("button", { name: "Move the z cut up one node (0.5 mm)" }));
    const step = resultOf("view_field_step");
    await waitFor(() => expect(within(fig).getByText((step.views[endOn.id]?.["cut"] as { text: string }).text)).toBeTruthy());
    expect(fieldAsks(mock)).toEqual([{}, { cut_mm: { x: first.at_mm + first.step_mm } }]);
    expect(requestsTo(mock, "view.scene").length).toBe(scenes);
  });

  it("the cache key holds every argument sent and the drive's signature, and nothing the client only draws", () => {
    const state = einzelState as EngineState;
    const s = { quantity: "potential", drive: "rf_peak", range: "auto", lines: 8, shading: false, contours: true, opacity: 0.85 };
    const base = fieldArgsOf(s, {});
    expect(fieldArgsOf({ ...s, shading: true, opacity: 0.4 }, {})).toEqual(base);
    expect(fieldArgsOf({ ...s, shading: true, contours: false }, {})).toEqual(base);
    const key = (args: Record<string, unknown> | null) => fieldKeyOf(state, args ?? {});
    for (const changed of [{ quantity: "e_mag" }, { drive: "dc" }, { range: "full" }, { lines: 16 }]) {
      expect(key(fieldArgsOf({ ...s, ...changed }, {}))).not.toBe(key(base));
    }
    expect(key(fieldArgsOf(s, { y: 5.5 }))).not.toBe(key(base));
    const reweighted = { ...state, signatures: { ...((state["signatures"] as Record<string, unknown>) ?? {}), weights: "another" } };
    expect(fieldKeyOf(reweighted, base ?? {})).not.toBe(key(base));
    expect(fieldArgsOf({ ...s, contours: false }, {})).toBeNull();
  });
});

describe("Export cuts (CSV)", () => {
  const openMenu = async (user: Awaited<ReturnType<typeof drawn>>["user"]) => {
    await user.click(screen.getByRole("button", { name: /^Field: / }));
    return screen.getByRole("dialog", { name: "Field layer" });
  };
  const exportButton = (menu: HTMLElement) => within(menu).getByRole("button", { name: "Export cuts (CSV)" });

  it("drawn: asks view.field for the CSV with the layer's own arguments and follows the one-use link", async () => {
    // the CSV's name as view.field gives it, and what files.save_name says
    // of sending it (recorded)
    const named = (recordedFixtures["files_save_name_view_field"]?.response as { result: { name: string; local: { handed: string } } }).result;
    const link = { $bytes: 120, $download: "/api/download/one-use", filename: named.name, expires_s: 300 };
    const { mock, user } = await drawn([okFixture("view.field", { csv: true }, { data: link, filename: link.filename, n_bytes: 120, n_rows: 4, rows: {}, status: "" })]);
    await waitFor(() => expect(legend()).toContain(field.legend.name));
    const menu = await openMenu(user);
    const button = exportButton(menu);
    expect(button.getAttribute("aria-disabled")).toBeNull();
    expect(button.getAttribute("title")).toMatch(/^Write the node values of every drawn cut/);
    await user.click(button);
    await waitFor(() => expect(mock.requests.find((r) => r.path === link.$download)?.body).toEqual({ filename: link.filename }));
    expect(requestsTo(mock, "view.field")).toEqual([{}, { csv: true }]);
    // the command named the file, so it ran before files.save_name was asked
    expect(requestsTo(mock, "files.save_name")).toEqual([{ for_command: "view.field", name: named.name }]);
    await waitFor(() => expect(menu.querySelector('[data-to-computer="handed"] [role=status]')?.textContent).toContain(named.local.handed));
  });

  it("disabled with the engine's reason: csv_refused, or the layer's refusal when nothing is drawn", async () => {
    const why = "the drive changed since the field was weighted (DC, drive groups or waveforms), so the cuts drawn are not the deck's: Re-weight (field.solve), then export";
    const first = await drawn([okFixture("view.field", {}, { ...field, csv_refused: why })]);
    await waitFor(() => expect(legend()).toContain(field.legend.name));
    const button = exportButton(await openMenu(first.user));
    expect(button.getAttribute("aria-disabled")).toBe("true");
    expect(button.getAttribute("title")).toBe(why);
    await first.user.click(button);
    expect(requestsTo(first.mock, "view.field")).toEqual([{}]);
    first.view.unmount();
    const message = "view.field: no field is solved in this session: Solve (field.solve) builds it, then the field is drawn";
    const refusal: Fixture = { request: { method: "POST", path: "/api/command", body: { name: "view.field", args: {} } }, response: { ok: false, kind: "refused", command: "view.field", message } };
    const second = await drawn([refusal]);
    await waitFor(() => expect(document.querySelector('[data-field="note"]')?.textContent).toBe(message));
    expect(exportButton(await openMenu(second.user)).getAttribute("title")).toBe(message);
  });

  it("a refusal on export shows the engine's words under the button", async () => {
    const message = "view.field: the cuts are not exported: no cut is drawn: the 3-D view shades no field";
    const refusal: Fixture = { request: { method: "POST", path: "/api/command", body: { name: "view.field", args: { csv: true } } }, response: { ok: false, kind: "refused", command: "view.field", message } };
    const { user } = await drawn([refusal]);
    await waitFor(() => expect(legend()).toContain(field.legend.name));
    const menu = await openMenu(user);
    await user.click(exportButton(menu));
    await waitFor(() => expect(menu.querySelector('[data-to-computer="refused"] [role=status]')?.textContent).toBe(`view.field refused${message}`));
  });
});
