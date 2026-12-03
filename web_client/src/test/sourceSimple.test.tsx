// Ions › Source, Simple (board R3_Source_simple): the box size is set there
// where the engine's applies rule reads it (the box distribution), labeled,
// united and explained by the engine, and sent as one source.set; on any
// other distribution it is left out. On the recorded toy r-z lens's source
// values, with the distribution changed in the fixture only.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { Registry } from "../protocol/types";
import { okFixture, registry, requestsTo, sectionButton, setup, workspaceTab } from "./helpers";

type R = Record<string, unknown>;
const recorded = (recordedFixtures["deck_values_source"]?.response as { result: R }).result;
const values = recorded["values"] as R;
const SLOW = { timeout: 3000 };
const boxField = registry.commands.find((c) => c.name === "source.set")?.schema.properties?.["box_mm"];

function sourceAs(patch: R) {
  return okFixture("deck.values", { command: "source.set" }, { ...recorded, values: { ...values, ...patch } });
}

async function openSimple(patch: R) {
  const ctx = await setup({ extra: [sourceAs(patch), okFixture("source.set", { box_mm: [2, 1.5, 0.25] }, { changed: ["box_mm"] })] });
  await ctx.user.click(workspaceTab("Ions"));
  await ctx.user.click(sectionButton("Source"));
  await screen.findByRole("button", { name: "Apply the source changes" }, SLOW);
  return ctx;
}

describe("Ions › Source, Simple: the box size", () => {
  it("is in the engine's Simple form, read only under the box distribution", () => {
    expect(boxField?.["x-simple"]).toEqual({});
    expect(boxField?.["x-applies"]).toEqual({ when: { distribution: ["box"] }, note: "box only" });
  });

  it("shows under the box distribution with the engine's label, unit and help, and Apply sends it", async () => {
    const { user, mock } = await openSimple({ distribution: "box", box_mm: [1, 1, 0] });
    const row = await waitFor(() => {
      const r = document.querySelector('.simple-form [data-field="box_mm"]');
      if (r === null) throw new Error("no box size row");
      return r as HTMLElement;
    });
    expect(row.querySelector(".setting-label")?.textContent).toBe(`${String(boxField?.["x-label"])}${String(boxField?.["x-unit"])}`);
    expect(within(row).getByRole("button", { name: `Help: ${String(boxField?.["x-label"])}` })).toBeTruthy();
    const input = within(row).getByRole("textbox") as HTMLInputElement;
    expect(input.value).toBe("1, 1, 0");
    // not listed again under "Also in effect"
    expect(document.querySelector("[data-in-effect]")?.getAttribute("data-in-effect") ?? "").not.toContain("box_mm");
    await user.clear(input);
    await user.type(input, "2, 1.5, 0.25");
    await user.click(screen.getByRole("button", { name: "Apply the source changes" }));
    await waitFor(() => expect(requestsTo(mock, "source.set")).toEqual([{ box_mm: [2, 1.5, 0.25] }]));
  });

  it("is left out of Simple on another distribution", async () => {
    await openSimple({ distribution: "disc" });
    expect(document.querySelector(".simple-form")).not.toBeNull();
    expect(document.querySelector('.simple-form [data-field="box_mm"]')).toBeNull();
  });
});

// The engine's short form of the beam's size (sections.py _SIMPLE, pinned
// by tests/test_engine_source_size_axis.py): the radius for a disc or grid,
// the width (FWHM) for a gaussian, each under its applies rule. The
// recorded registry predates them, so they are added to it here.
const SIZE_FLAGS: Record<string, R> = { r_mm: { label: "Radius" }, fwhm_mm: { label: "Width (FWHM)" } };
function registryWithSizes(): Fixture {
  const reg = JSON.parse(JSON.stringify(registry)) as Registry;
  const props = reg.commands.find((c) => c.name === "source.set")!.schema.properties as Record<string, R>;
  for (const [name, simple] of Object.entries(SIZE_FLAGS)) props[name] = { ...props[name], "x-simple": simple };
  return { request: { method: "GET", path: "/api/registry" }, response: reg };
}

describe("Ions › Source, Simple: the beam's size under each distribution", () => {
  const shownFields = () => Array.from(document.querySelectorAll<HTMLElement>(".simple-form [data-field]")).map((e) => e.dataset["field"]);
  const label = (name: string) => document.querySelector(`.simple-form [data-field="${name}"] .setting-label`)?.textContent;
  const inEffect = () => document.querySelector<HTMLElement>("[data-in-effect]");
  const distLabel = String(registry.commands.find((c) => c.name === "source.set")?.schema.properties?.["distribution"]?.["x-label"]);

  async function openWith(patch: R) {
    const ctx = await setup({ extra: [registryWithSizes(), sourceAs(patch)] });
    await ctx.user.click(workspaceTab("Ions"));
    await ctx.user.click(sectionButton("Source"));
    await screen.findByRole("button", { name: "Apply the source changes" }, SLOW);
    await waitFor(() => expect(document.querySelector(".simple-form [data-field]")).not.toBeNull());
    return ctx;
  }

  it("the recorded registry gives r_mm and fwhm_mm the applies rules the size rows are shown by", () => {
    const props = registry.commands.find((c) => c.name === "source.set")?.schema.properties ?? {};
    expect(props["r_mm"]?.["x-applies"]).toEqual({ when: { distribution: ["disc", "grid"] }, note: "disc or grid only" });
    expect(props["fwhm_mm"]?.["x-applies"]).toEqual({ when: { distribution: ["gaussian"] }, note: "gaussian only" });
  });

  it("disc and grid: Radius, in mm; no width or box size", async () => {
    for (const distribution of ["disc", "grid"]) {
      const ctx = await openWith({ distribution, r_mm: 1.5 });
      expect(label("r_mm")).toBe("Radiusmm");
      expect((document.querySelector('.simple-form [data-field="r_mm"] input') as HTMLInputElement).value).toBe("1.5");
      expect(shownFields()).not.toContain("fwhm_mm");
      expect(shownFields()).not.toContain("box_mm");
      // the shape the size belongs to is named under the form
      expect(inEffect()?.dataset["inEffect"]?.split(" ")).toContain("distribution");
      expect(inEffect()?.textContent).toContain(distLabel);
      expect(inEffect()?.textContent).toContain(distribution);
      ctx.view.unmount();
    }
  });

  it("gaussian: Width (FWHM), in mm; the truncation stays in Advanced, listed under the form", async () => {
    await openWith({ distribution: "gaussian", fwhm_mm: [0, 1, 1], trunc_mm: [0, 2, 2] });
    expect(label("fwhm_mm")).toBe("Width (FWHM)mm");
    expect((document.querySelector('.simple-form [data-field="fwhm_mm"] input') as HTMLInputElement).value).toBe("0, 1, 1");
    expect(shownFields()).not.toContain("r_mm");
    expect(shownFields()).not.toContain("trunc_mm");
    expect(inEffect()?.dataset["inEffect"]?.split(" ")).toEqual(expect.arrayContaining(["distribution", "trunc_mm"]));
    expect(inEffect()?.textContent).toContain("gaussian");
  });

  it("box: the box size; no radius or width", async () => {
    await openWith({ distribution: "box", box_mm: [1, 1, 0] });
    expect(shownFields()).toContain("box_mm");
    expect(shownFields()).not.toContain("r_mm");
    expect(shownFields()).not.toContain("fwhm_mm");
  });
});
