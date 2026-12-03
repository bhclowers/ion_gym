// Physics' readouts and Ions › Source's total (board R10_Physics_readouts):
// the Δt guidance under the Integration form (each verdict, every clock in
// play with the one that sets Δt, the clocks not in play, Use as a typed
// change that Apply sends), the cross section flown under the Gas form (the
// fit, extrapolated, fixed, the fallback, gas off), a refusal in the
// engine's words, both asked in the "Name species by" preference
// (label_mode), and Total ions under Num Ions (Simple) and as its hint
// (Advanced), after Apply only. The answers are the recorded fixtures of the
// toy r-z lens and the toy RF ring stack; nothing here is solved or flown.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { PREFS_KEY, defaultPrefs } from "../state/prefs";
import { edited, einzelState, okFixture, requestsTo, sectionButton, setup, valuesFixture } from "./helpers";

const DT = "physics.dt_limits";
const XS = "physics.cross_sections";

// A recorded readout's result, answered for the loaded deck (the fixtures of
// the ring stack carry their own session's state, left out here).
function answer(name: string, fixture: string): Fixture {
  const result = (recordedFixtures[fixture]?.response as { result: unknown }).result;
  return okFixture(name, {}, result);
}
const resultOf = (fixture: string) => (recordedFixtures[fixture]?.response as { result: Record<string, unknown> }).result;

// The Integration form's current values: the ring stack's, at the step the
// readout's state flies.
const integration = (dt: number) =>
  valuesFixture("integration.set", null, {
    dt_ns: dt,
    t_max_us: 3.0,
    rec_every: 4,
    max_records: 100000,
    record_channels: ["speed", "ke_ev", "e_field"],
  });

const box = (name: string) => document.querySelector(`[data-readout="${name}"]`) as HTMLElement;

async function openPhysics(section: string, extra: Fixture[]) {
  const ctx = await setup({ extra });
  await ctx.user.keyboard("5");
  await ctx.user.click(sectionButton(section));
  return ctx;
}

describe("the Δt guidance under Physics › Integration", () => {
  it("on the lens: nothing bounds the step, the clocks not in play say why, no Use, and no command button", async () => {
    const ctx = await openPhysics("Integration", []);
    await waitFor(() => expect(box(DT)?.getAttribute("data-verdict")).toBe("unbounded"));
    const r = resultOf("physics_dt_limits");
    const g = within(box(DT));
    expect(g.getByRole("status").textContent).toBe(r["verdict_text"]);
    expect(g.getByRole("status").className).toContain("quiet");
    expect(g.getByText(r["not_in_play_text"] as string)).toBeTruthy();
    expect(g.queryByRole("table")).toBeNull();
    expect(g.queryByRole("button", { name: /^Use / })).toBeNull();
    expect(requestsTo(ctx.mock, DT)).toEqual([{}]);
    // the query is a readout, never a command button (Bounds lists the rest)
    await ctx.user.click(sectionButton("Bounds"));
    expect(screen.queryByRole("button", { name: DT })).toBeNull();
    expect(screen.queryByRole("button", { name: XS })).toBeNull();
  });

  it("over the hard-sphere limit: the warning, every clock with the one that sets Δt, Use as a typed change that Apply sends", async () => {
    const after = edited(einzelState);
    const ctx = await openPhysics("Integration", [answer(DT, "physics_dt_limits_fixed"), integration(1), okFixture("integration.set", { dt_ns: 0.47 }, { changed: ["dt_ns"] }, after)]);
    await waitFor(() => expect(box(DT)?.getAttribute("data-verdict")).toBe("over_flag"));
    const r = resultOf("physics_dt_limits_fixed");
    const g = within(box(DT));
    const verdict = g.getByRole("status");
    expect(verdict.textContent).toBe(r["verdict_text"]);
    expect(verdict.className).toContain("warn");
    expect(g.getByText(r["recommended_text"] as string)).toBeTruthy();
    // every clock in play, in the engine's words; the hard sphere sets Δt and
    // the step is over its flag
    const rows = g.getAllByRole("row").slice(1);
    expect(rows.map((x) => x.getAttribute("data-clock"))).toEqual(["rf", "hs"]);
    const [rf, hs] = rows as [HTMLElement, HTMLElement];
    expect(within(rf).queryByText("sets Δt")).toBeNull();
    expect(within(hs).getByText("sets Δt")).toBeTruthy();
    expect(hs.className).toContain("warn");
    expect(rf.className).not.toContain("warn");
    expect(within(rf).getAllByRole("cell").map((c) => c.textContent)).toEqual(["2 ns", "5 ns"]);
    expect(within(hs).getAllByRole("cell").map((c) => c.textContent)).toEqual(["0.4709 ns", "0.4709 ns"]);
    // Use: the engine's suggested step, put in Time step as a typed change
    const use = g.getByRole("button", { name: "Use 0.47 ns" });
    await ctx.user.click(use);
    const step = screen.getByLabelText(/^Time step/) as HTMLInputElement;
    expect(step.value).toBe("0.47");
    expect(step.closest("[data-field]")?.getAttribute("data-changed")).toBe("true");
    expect(within(box(DT)).getByText(/^Time step shows 0\.47 ns, not applied/)).toBeTruthy();
    expect(within(box(DT)).getByRole("button", { name: "Use 0.47 ns" }).getAttribute("aria-disabled")).toBe("true");
    // the guidance still reads the deck until Apply
    expect(within(box(DT)).getByRole("status").textContent).toBe(r["verdict_text"]);
    expect(requestsTo(ctx.mock, "integration.set")).toEqual([]);
    await ctx.user.click(screen.getByRole("button", { name: "Apply integration.set" }));
    await waitFor(() => expect(requestsTo(ctx.mock, "integration.set")).toEqual([{ dt_ns: 0.47 }]));
    // a new deck epoch: the guidance is read again
    await waitFor(() => expect(requestsTo(ctx.mock, DT).length).toBeGreaterThan(1));
  });

  it("above the recommended step and under the flag: no warning, and Use is offered", async () => {
    await openPhysics("Integration", [answer(DT, "physics_dt_limits_above"), integration(3)]);
    await waitFor(() => expect(box(DT)?.getAttribute("data-verdict")).toBe("above_recommended"));
    const g = within(box(DT));
    expect(g.getByRole("status").textContent).toBe(resultOf("physics_dt_limits_above")["verdict_text"]);
    expect(g.getByRole("status").className).not.toContain("warn");
    expect(g.getByRole("button", { name: "Use 2 ns" })).toBeTruthy();
  });

  it("within every limit: no Use", async () => {
    await openPhysics("Integration", [answer(DT, "physics_dt_limits_rf"), integration(1)]);
    await waitFor(() => expect(box(DT)?.getAttribute("data-verdict")).toBe("within"));
    expect(within(box(DT)).queryByRole("button", { name: /^Use / })).toBeNull();
  });

  it("a refusal shows the engine's words", async () => {
    const message = "physics.dt_limits: source.mz_list is empty; declare at least one species mass";
    const refused: Fixture = { request: { method: "POST", path: "/api/command", body: { name: DT, args: {} } }, response: { ok: false, kind: "refused", command: DT, message } };
    await openPhysics("Integration", [refused]);
    await waitFor(() => expect(within(box(DT)).getByText(message).className).toBe("problem"));
  });
});

describe("the cross section flown under Physics › Gas", () => {
  const species = () =>
    within(box(XS))
      .getAllByRole("row")
      .slice(1)
      .map((x) => within(x).getAllByRole("cell").map((c) => c.textContent));

  it("the CCS fit: each species' cross section, its CCS and its source", async () => {
    await openPhysics("Gas", [answer(XS, "physics_cross_sections_rf")]);
    await waitFor(() => expect(box(XS)?.getAttribute("data-kind")).toBe("fit"));
    const r = resultOf("physics_cross_sections_rf");
    expect(within(box(XS)).getByRole("status").textContent).toBe(r["head"]);
    expect(species()).toEqual([
      ["1.068e-18 m^2", "106.8 A^2", "fit"],
      ["1.448e-18 m^2", "144.8 A^2", "fit"],
    ]);
    expect(within(box(XS)).getByText(r["foot"] as string)).toBeTruthy();
    // the Cross section field stays enabled while the fit flies (Q4)
    expect((document.querySelector('form[data-command="gas.set"] input[name="sigma_m2"]') as HTMLInputElement).disabled).toBe(false);
  });

  it("an extrapolated mass is flagged", async () => {
    await openPhysics("Gas", [answer(XS, "physics_cross_sections_heavy")]);
    await waitFor(() => expect(box(XS)?.getAttribute("data-kind")).toBe("fit"));
    const rows = within(box(XS)).getAllByRole("row").slice(1);
    expect(rows.map((x) => x.className.includes("warn"))).toEqual([false, false, true]);
    expect(within(rows[2] as HTMLElement).getByText("EXTRAPOLATED")).toBeTruthy();
  });

  it("fixed and the fallback: the deck's cross section for every ion, the fallback in the warning fill", async () => {
    await openPhysics("Gas", [answer(XS, "physics_cross_sections_he")]);
    await waitFor(() => expect(box(XS)?.getAttribute("data-kind")).toBe("fallback"));
    expect(within(box(XS)).getByRole("status").className).toContain("warn");
    expect(species()).toEqual([
      ["2.27e-18 m^2", "—", "fallback"],
      ["2.27e-18 m^2", "—", "fallback"],
    ]);
  });

  it("gas off: no cross section is flown", async () => {
    await openPhysics("Gas", []);
    await waitFor(() => expect(box(XS)?.getAttribute("data-kind")).toBe("off"));
    expect(within(box(XS)).getByRole("status").textContent).toBe(resultOf("physics_cross_sections")["head"]);
    expect(within(box(XS)).queryByRole("table")).toBeNull();
  });
});

describe("species named by the preference", () => {
  const MZ = "m/z";
  type Row = Record<string, unknown>;
  // the recorded answers as the engine words them in m/z (the ring stack
  // flies at 1+, so m/z equals the mass)
  const mzName = (m: unknown) => `m/z ${String(m)} (1+)`;
  const xs = resultOf("physics_cross_sections_rf");
  const xsMz = { ...xs, species: (xs["species"] as Row[]).map((r) => ({ ...r, label: mzName(r["mass_da"]) })) };
  const dt = resultOf("physics_dt_limits_fixed");
  const dtMz = {
    ...dt,
    limits: (dt["limits"] as Row[]).map((l) => (l["species"] === undefined ? l : { ...l, species: mzName(l["mass_da"]), sentence: String(l["sentence"]).replace(String(l["species"]), mzName(l["mass_da"])) })),
  };

  it("in m/z, both readouts are asked with label_mode and show the engine's names", async () => {
    localStorage.setItem(PREFS_KEY, JSON.stringify({ ...defaultPrefs(), ionLabels: MZ }));
    const ctx = await openPhysics("Gas", [okFixture(XS, { label_mode: MZ }, xsMz), okFixture(DT, { label_mode: MZ }, dtMz), integration(1)]);
    await waitFor(() => expect(box(XS)?.getAttribute("data-kind")).toBe("fit"));
    expect(requestsTo(ctx.mock, XS)).toEqual([{ label_mode: MZ }]);
    const names = within(box(XS))
      .getAllByRole("rowheader")
      .map((x) => x.textContent);
    expect(names).toEqual((xsMz.species as Row[]).map((r) => r["label"]));
    expect(names[0]).toMatch(/^m\/z /);
    await ctx.user.click(sectionButton("Integration"));
    await waitFor(() => expect(box(DT)?.getAttribute("data-verdict")).toBe("over_flag"));
    expect(requestsTo(ctx.mock, DT)).toEqual([{ label_mode: MZ }]);
    const hs = (dtMz.limits as Row[]).find((l) => l["id"] === "hs") as Row;
    expect(within(box(DT)).getByText(hs["sentence"] as string)).toBeTruthy();
  });
});

describe("Total ions under Num Ions", () => {
  const total = resultOf("deck_values_source")["derived"] as { total_ions: { value: number; text: string } };

  async function openSource() {
    const ctx = await setup();
    await ctx.user.keyboard("4");
    await ctx.user.click(sectionButton("Source"));
    return ctx;
  }

  it("Simple: a read-only row under Num Ions, shown after Apply while Num Ions is changed", async () => {
    const ctx = await openSource();
    const row = await waitFor(() => document.querySelector('[data-derived="total_ions"]') as HTMLElement);
    const numIons = document.querySelector('[data-field="n_ions"]') as HTMLElement;
    expect(numIons.nextElementSibling).toBe(row);
    const status = within(row).getByRole("status", { name: "Total ions" });
    expect(status.textContent).toBe(`${total.total_ions.value}${total.total_ions.text}`);
    const input = within(numIons).getByRole("textbox");
    await ctx.user.clear(input);
    await ctx.user.type(input, "50");
    expect(status.textContent).toBe("—shown after Apply");
  });

  it("Advanced: the Num Ions field's hint, after Apply only", async () => {
    const ctx = await openSource();
    await ctx.user.click(await screen.findByRole("radio", { name: "Advanced" }));
    const field = await waitFor(() => document.querySelector('form[data-command="source.set"] [data-field="n_ions"]') as HTMLElement);
    const hint = () => field.querySelector(".field-hint")?.textContent;
    expect(hint()).toBe(`Total ions ${total.total_ions.value} (${total.total_ions.text})`);
    const input = within(field).getByRole("textbox");
    await ctx.user.clear(input);
    await ctx.user.type(input, "50");
    expect(hint()).toBe("Total ions shown after Apply");
  });
});
