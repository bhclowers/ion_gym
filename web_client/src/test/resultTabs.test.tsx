// The result tabs (board R11 Result tabs): the engine's notes in one Notes
// block under the figure, folded to one line unless a note is a warning (the
// deck-provenance notes first, in the stale tone;
// never again as "key value" facts), and Table view and Export CSV on every
// tab whose result states a table, the PE surface's CSV from the engine. On
// the recorded toy r-z lens, with the notes a run without its deck carries
// added by hand where the recording has none.

import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { okFixture, requestsTo, sectionButton, setup } from "./helpers";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const recorded = (name: string) => recordedFixtures[name] as Fixture;
// the recorded result as the wire carries it (the mock sends it as given)
const resultOf = (name: string) => (recorded(name).response as { result: Record<string, unknown> }).result;
const argsOf = (name: string) => (recorded(name).request.body?.args ?? {}) as Record<string, unknown>;

const DECK_NOTE = "run 'r' does not record the deck it flew, so its gas temperature (the default threshold) and recorded channels were read from the loaded deck ('toy r-z lens'); what the run flew is not known";
const CHARGE_NOTE = "run 'r' does not record the deck it flew, so its ions are labeled with the loaded deck's charge (+1); the charge they flew is not known";

// The recorded hot-spot map as a run without its deck answers it: the
// engine's notes list, provenance first, and the old keys beside it.
function withoutItsDeck(): Record<string, unknown> {
  const r = resultOf("analysis_hotspots");
  const own = (r["notes"] as unknown[])[0];
  return {
    ...r,
    deck_note: DECK_NOTE,
    charge_note: CHARGE_NOTE,
    notes: [
      { text: DECK_NOTE, tone: "warn", about: "provenance", label: "Not the flown deck" },
      { text: CHARGE_NOTE, tone: "warn", about: "provenance", label: "Not the flown deck" },
      own,
    ],
  };
}

async function shown(command: string, args: Record<string, unknown>, result: unknown) {
  const ctx = await setup({ extra: [okFixture(command, args, result)] });
  await act(() => ctx.store.getState().run(command, args));
  return ctx;
}

const notes = () => screen.getByRole("region", { name: "Notes" });

describe("the Notes block", () => {
  it("shows every engine note with its tag, provenance first in the stale tone, and none of them as a fact", async () => {
    await shown("analysis.hotspots", argsOf("analysis_hotspots"), withoutItsDeck());
    const items = within(notes()).getAllByRole("listitem");
    expect(items.map((li) => li.querySelector(".result-note-tag")?.textContent)).toEqual(["Not the flown deck", "Not the flown deck", "Drawn"]);
    expect(items.map((li) => li.getAttribute("data-tone"))).toEqual(["warn", "warn", "info"]);
    expect(items[0]?.querySelector(".result-note-text")?.textContent).toBe(DECK_NOTE);
    // the hot-spot map's summary line in the engine's words, in place of the
    // facts line of the result's keys, and no note in it
    expect(document.querySelector("[data-summary]")?.textContent).toBe(String(withoutItsDeck()["summary"]));
    expect(document.querySelectorAll(".result-fact")).toHaveLength(0);
  });

  it("keeps the notes of a result with no figure (Thermal with no motion)", async () => {
    const { figure: _f, tables: _t, ...rest } = resultOf("analysis_thermal");
    const noMotion = { ...rest, no_motion: { axes: [], cause: "velocities recorded are ~zero" }, notes: [{ text: CHARGE_NOTE, tone: "warn", about: "provenance", label: "Not the flown deck" }] };
    await shown("analysis.thermal", argsOf("analysis_thermal"), noMotion);
    expect(within(notes()).getByText(CHARGE_NOTE)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Table view" })).toBeNull();
  });

  it("draws no block when the result carries no note", async () => {
    await shown("analysis.hotspots", argsOf("analysis_hotspots"), { ...resultOf("analysis_hotspots"), notes: [] });
    expect(screen.queryByRole("region", { name: "Notes" })).toBeNull();
  });
});

describe("Table view and Export CSV", () => {
  it("Hotspots: the map's cells under the engine's columns, and a CSV named for the run and the tab with the notes as '#' lines", async () => {
    const r = withoutItsDeck();
    const { user } = await shown("analysis.hotspots", argsOf("analysis_hotspots"), r);
    await user.click(screen.getByRole("button", { name: "Table view" }));
    const table = await screen.findByRole("table", { name: "Map cells" });
    expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["z (mm)", "x (mm)", "Max KE (eV)", "Hot"]);
    const sent = (r["tables"] as Record<string, unknown>[])[0] as Record<string, unknown>;
    expect(document.querySelector(".plot-table-head")?.textContent).toBe(`Map cells ${String(sent["caption"])}`);
    expect(within(table).getAllByRole("row")).toHaveLength(Math.min(200, Number(sent["n_rows"])) + 1);

    const blobs: Blob[] = [];
    let name = "";
    vi.stubGlobal("URL", { ...URL, createObjectURL: (b: Blob) => (blobs.push(b), "blob:csv"), revokeObjectURL: () => undefined });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      name = this.download;
    });
    await user.click(screen.getByRole("button", { name: "Export CSV" }));
    await waitFor(() => expect(click).toHaveBeenCalled());
    expect(name).toBe("toy_r-z_lens_00_00_00_hotspots.csv");
    // jsdom's Blob has no text(): read it as a browser would
    const text = await new Promise<string>((resolve) => {
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result));
      fr.readAsText(blobs[0]!);
    });
    const lines = text.split("\n");
    expect(lines.slice(0, 5)).toEqual([`# analysis.hotspots · run “${String(r["run"])}”`, `# ${DECK_NOTE}`, `# ${CHARGE_NOTE}`, `# ${String(r["note"])}`, "z (mm),x (mm),Max KE (eV),Hot"]);
    expect(lines.length - 1 - 5).toBe(sent["n_rows"]);
  });

  it("Thermal: the estimators, then the plotted values", async () => {
    const { user } = await shown("analysis.thermal", argsOf("analysis_thermal"), resultOf("analysis_thermal"));
    await user.click(screen.getByRole("button", { name: "Table view" }));
    const est = await screen.findByRole("table", { name: "Estimators" });
    expect(within(est).getAllByRole("columnheader")[1]?.textContent).toBe("T_var (K)");
    const bins = screen.getByRole("table", { name: "Plotted values" });
    expect(within(bins).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Axis", "Panel", "Bin center", "Unit", "Count"]);
    expect(est.compareDocumentPosition(bins) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("Impact: the hits, and a table that cannot be read says so in its place", async () => {
    const figure = resultOf("analysis_thermal")["figure"];
    const hits = {
      id: "hits",
      title: "Hits",
      caption: "every arrival on detector",
      columns: [
        { key: "station", label: "Surface", unit: null },
        { key: "t_us", label: "t", unit: "us" },
        { key: "mz", label: "Mass", unit: null },
      ],
      n_rows: 2,
      data: { station: ["detector", "detector"], t_us: [3.2, 3.3], mz: ["100 Da, 1+", "100 Da, 1+"] },
    };
    const impact = { run: "r", figure, station: "detector", n_hits: 2, notes: [], tables: [hits] };
    const { user, view } = await shown("analysis.impact", {}, impact);
    await user.click(screen.getByRole("button", { name: "Table view" }));
    const table = await screen.findByRole("table", { name: "Hits" });
    expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Surface", "t (us)", "Mass"]);
    expect(within(table).getAllByRole("row")[1]?.textContent).toContain("100 Da, 1+");
    view.unmount();

    const bad = { ...impact, tables: [{ ...hits, data: { ...hits.data, t_us: [3.2] } }] };
    const again = await shown("analysis.impact", {}, bad);
    await again.user.click(screen.getByRole("button", { name: "Table view" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/^The plotted values could not be read: analysis\.impact tables\[0\]: its columns differ in length/);
  });

  it("offers no Table view where the result states no table", async () => {
    const { tables: _t, ...r } = resultOf("analysis_hotspots");
    await shown("analysis.hotspots", argsOf("analysis_hotspots"), r);
    expect(screen.queryByRole("button", { name: "Table view" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Export CSV" })).toBeNull();
  });
});

describe("the PE surface", () => {
  const PE = "physics.pe_surface";
  async function computed(extra: Fixture[] = [], mockOptions = {}) {
    const ctx = await setup({ extra, mockOptions });
    await ctx.user.keyboard("7");
    await ctx.user.click(sectionButton("PE surface"));
    await ctx.user.click(screen.getByRole("button", { name: "Compute PE surface" }));
    await screen.findByRole("heading", { name: /^Effective PE/ });
    return ctx;
  }

  it("shows its notes (the sheet's and the drape's, one list from the engine) in the Notes block, not under the conventions", async () => {
    const { user } = await computed();
    const sent = resultOf("physics_pe_surface")["notes"] as { text: string; label: string }[];
    expect(sent.length).toBeGreaterThan(0);
    // the recorded notes carry no warning: the block opens on a click
    await user.click(within(notes()).getByRole("button", { expanded: false }));
    const items = within(notes()).getAllByRole("listitem");
    expect(items.map((li) => li.querySelector(".result-note-text")?.textContent)).toEqual(sent.map((n) => n.text));
    expect(within(screen.getByRole("region", { name: "Conventions" })).queryByText(sent[0]!.text)).toBeNull();
  });

  it("Export CSV asks the engine for the surface's own request with csv and follows the one-use link", async () => {
    // the CSV's name as physics.pe_surface gives it (files.save_name of it
    // recorded: what is sent to this computer)
    const named = resultOf("files_save_name_pe_surface") as { name: string };
    const link = { $bytes: 99, $download: "/api/download/pe-one-use", filename: named.name, expires_s: 300 };
    const ctx = await computed([okFixture(PE, { csv: true }, { data: link, filename: link.filename, n_bytes: 99, n_rows: 4, status: "" })]);
    const button = screen.getByRole("button", { name: "Export CSV" });
    await waitFor(() => expect(button.getAttribute("aria-disabled")).toBeNull());
    await ctx.user.click(button);
    await waitFor(() => expect(ctx.mock.requests.find((r) => r.path === link.$download)?.body).toEqual({ filename: link.filename }));
    expect(requestsTo(ctx.mock, PE)).toEqual([{}, { csv: true }]);
  });

  it("Export CSV: the engine's refusal under the button; off with the server's reason when it serves no downloads", async () => {
    const message = "physics.pe_surface: the drive changed since the field was weighted";
    const refusal: Fixture = { request: { method: "POST", path: "/api/command", body: { name: PE, args: { csv: true } } }, response: { ok: false, kind: "refused", command: PE, message } };
    const ctx = await computed([refusal]);
    const button = screen.getByRole("button", { name: "Export CSV" });
    await waitFor(() => expect(button.getAttribute("aria-disabled")).toBeNull());
    await ctx.user.click(button);
    await waitFor(() => expect(document.querySelector('[data-to-computer="refused"] [role=status]')?.textContent).toBe(`${PE} refused${message}`));
    ctx.view.unmount();

    const why = "this server serves no downloads (launched with --no-downloads)";
    const off = await setup();
    off.mock.downloadsRefused = async () => why;
    await off.user.keyboard("7");
    await off.user.click(sectionButton("PE surface"));
    await off.user.click(screen.getByRole("button", { name: "Compute PE surface" }));
    await screen.findByRole("heading", { name: /^Effective PE/ });
    await waitFor(() => expect(screen.getByRole("button", { name: "Export CSV" }).getAttribute("title")).toBe(why));
    expect(screen.getByRole("button", { name: "Export CSV" }).getAttribute("aria-disabled")).toBe("true");
  });
});
