import { describe, expect, it } from "vitest";
import { formatNumber } from "../format";
import { recordedFixtures } from "../protocol/fixtures";
import type { EngineState, Registry } from "../protocol/types";
import { costLineOf, fieldUnit, identityArg, kindsOf } from "../state/commands";
import { defaultLayout, validateLayout } from "../state/layout";
import { defaultPrefs, isTextScale, stepTextScale, validatePrefs } from "../state/prefs";
import { autoStep } from "../viewport/camera2d";
import { firstStale, shownPipeline } from "../shell/PipelineStrip";

const registry = recordedFixtures["registry"]?.response as Registry;
const byName = (n: string) => registry.commands.find((c) => c.name === n);

describe("display grid", () => {
  it("picks the smallest 1-2-5 step at least the minimum spacing", () => {
    expect(autoStep(1, 24)).toBe(50);
    expect(autoStep(10, 24)).toBe(5);
    expect(autoStep(12, 24)).toBe(2);
    expect(autoStep(24, 24)).toBe(1);
    expect(Number.isNaN(autoStep(0, 24))).toBe(true);
  });
});

describe("pipeline", () => {
  it("finds the first stale stage in workflow order", () => {
    const loaded = (recordedFixtures["deck_load"]?.response as { state: EngineState }).state;
    expect(firstStale(loaded.pipeline)).toBe("raster");
    const flown = (recordedFixtures["fly_run"]?.final as { state: EngineState }).state;
    expect(firstStale(flown.pipeline)).toBe("analyze");
    expect(firstStale((recordedFixtures["state"]?.response as EngineState).pipeline)).toBeNull();
  });

  it("with an assembly open and the whole assembly what flies, Fly and Analyze are the assembly's; this stage alone, or no assembly, the deck's own", () => {
    const fresh = { status: "fresh", reason: "" };
    const solved = { ...Object.fromEntries(["geometry", "raster", "solve", "weights"].map((s) => [s, fresh])), fly: { status: "stale", reason: "not yet computed" }, analyze: { status: "stale", reason: "waits on fly" } };
    const asm = { fly: { status: "fresh", reason: "the assembly flown as it stands" }, analyze: { status: "fresh", reason: "the flight's Handoff counts (Analyze › Handoff)" } };
    const base = (recordedFixtures["deck_load"]?.response as { state: EngineState }).state;
    const state = { ...base, pipeline: solved, assembly: { name: "a", editing: "s1", stages: [], birth: null, edited: false, line: "", pipeline: asm } } as EngineState;
    const whole = shownPipeline(state, "all");
    expect(whole?.["fly"]).toEqual(asm.fly);
    expect(whole?.["analyze"]).toEqual(asm.analyze);
    expect(whole?.["solve"]).toEqual(fresh);
    expect(firstStale(whole)).toBeNull();
    expect(shownPipeline(state, "one")).toBe(state.pipeline);
    expect(firstStale(shownPipeline(state, "one"))).toBe("fly");
    expect(shownPipeline({ ...state, assembly: null }, "all")).toBe(state.pipeline);
    expect(shownPipeline(null, "all")).toBeNull();
  });
});

describe("commands", () => {
  it("reads kinds from the registry flags", () => {
    expect(kindsOf(byName("cache.clear")!)).toEqual(["recorded", "effect", "destructive", "job"]);
    expect(kindsOf(byName("deck.show")!)).toEqual(["query"]);
    expect(kindsOf(byName("fly.run")!)).toEqual(["recorded", "job"]);
    expect(kindsOf(byName("drive.set_dc")!)).toEqual(["recorded", "undoable"]);
  });

  it("reads a deck field's unit from the schema of the command that sets it", () => {
    expect(fieldUnit("electrode", "dc", byName)).toBe("V");
    expect(fieldUnit("source", "ke_lo", byName)).toBe("eV");
    expect(fieldUnit("source", "n_ions", byName)).toBeNull();
    expect(fieldUnit("station", "pos_mm", byName)).toBeNull();
  });

  it("states a change's cost from the stage the command makes stale", () => {
    expect(costLineOf(byName("geometry.set_field_method"))).toBe("Changing this re-solves the field");
    expect(costLineOf(byName("drive.set_group"))).toBe("Re-weights the solved field; no re-solve");
    expect(costLineOf(byName("gas.set"))).toBe("Affects the next flight only");
    expect(costLineOf(byName("analysis.stats"))).toBeNull();
  });

  it("finds the argument that names a setter's deck item", () => {
    expect(identityArg(byName("drive.set_dc")!)).toBe("electrode");
    expect(identityArg(byName("drive.set_group")!)).toBe("name");
    expect(identityArg(byName("drive.retune_tw")!)).toBe("prefix");
    expect(identityArg(byName("gas.set")!)).toBeNull();
  });
});

describe("records", () => {
  it("accepts the default preferences and refuses an older version by name", () => {
    expect(validatePrefs(defaultPrefs()).ok).toBe(true);
    const old = validatePrefs({ ...defaultPrefs(), version: 0 });
    expect(old).toEqual({ ok: false, problem: "record version 0, this client reads versions 1 to 4" });
    expect(validatePrefs({ ...defaultPrefs(), precision: 0 })).toMatchObject({ ok: false });
    expect(validatePrefs({ ...defaultPrefs(), textScale: 82 })).toEqual({ ok: false, problem: "text scale 82 is not a valid value" });
    expect(validatePrefs({ ...defaultPrefs(), plotTextScale: 210 })).toEqual({ ok: false, problem: "plot and view text 210 is not a valid value" });
    expect(validatePrefs({ ...defaultPrefs(), plotTextScale: 85 })).toEqual({ ok: false, problem: "plot and view text 85 is not a valid value" });
    expect(validatePrefs({ ...defaultPrefs(), palette: "neon" })).toEqual({ ok: false, problem: 'palette "neon" is not a valid value' });
  });

  it("migrates a version-1 record, keeping every value it holds", () => {
    const v1 = {
      version: 1,
      theme: "dark",
      inspector: "right",
      viewLayout: "four",
      singleView: "3d",
      perWorkspaceLayout: false,
      grid: { style: "lines", spacing: 2 },
      precision: 6,
      lastView: "3d",
    };
    const read = validatePrefs(v1);
    expect(read).toEqual({
      ok: true,
      value: { migratedFrom: 1, value: { ...v1, version: 4, palette: "ion_gym", textScale: 100, plotTextScale: 100 } },
    });
    // A version-1 record that is bad in itself is still refused, not patched.
    expect(validatePrefs({ ...v1, theme: "sepia" })).toEqual({ ok: false, problem: 'theme "sepia" is not a valid value' });
  });

  it("migrates a version-2 record: Plot and view text starts at its Text size, never smaller", () => {
    const v2 = { ...defaultPrefs(), version: 2 } as Record<string, unknown>;
    delete v2["plotTextScale"];
    const plotFrom = (textScale: number) => {
      const read = validatePrefs({ ...v2, textScale });
      if (!read.ok) throw new Error(read.problem);
      expect(read.value.migratedFrom).toBe(2);
      expect(read.value.value.version).toBe(4);
      expect(read.value.value.textScale).toBe(textScale);
      return read.value.value.plotTextScale;
    };
    expect([80, 85, 100, 105, 125, 150].map(plotFrom)).toEqual([80, 90, 100, 110, 130, 150]);
    // a bad Text size is reported, not carried over
    expect(validatePrefs({ ...v2, textScale: 82 })).toEqual({ ok: false, problem: "text scale 82 is not a valid value" });
  });

  it("steps the text scale by 5 % inside 80 to 150 %", () => {
    expect(stepTextScale(100, 1)).toBe(105);
    expect(stepTextScale(80, -1)).toBe(80);
    expect(stepTextScale(150, 1)).toBe(150);
    expect([80, 95, 150].every(isTextScale)).toBe(true);
    expect([75, 155, 101, 100.5].some(isTextScale)).toBe(false);
  });

  it("refuses a layout record with a size out of bounds, never part of it", () => {
    const rec = defaultLayout("left", "single");
    expect(validateLayout(rec).ok).toBe(true);
    const bad = { ...rec, sizes: { ...rec.sizes, panelWidth: 5 } };
    expect(validateLayout(bad)).toEqual({ ok: false, problem: "size panelWidth = 5 is outside 220 to 900" });
    expect(validateLayout({ ...rec, version: 1 })).toEqual({ ok: false, problem: "record version 1, this client reads version 2" });
  });

  it("formats numbers at the preferred precision without converting them", () => {
    expect(formatNumber(55.2, 4)).toBe("55.2");
    expect(formatNumber(220.0113919597494, 4)).toBe("220");
    expect(formatNumber(0.009011979242991614, 3)).toBe("0.00901");
    expect(formatNumber(100000, 2)).toBe("100000");
    expect(formatNumber(Number.NaN, 4)).toBe("NaN");
  });
});
