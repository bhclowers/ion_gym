// physics.pe_surface's arrays off the wire in either form. A small grid
// sends the node coordinates (a_mm, b_mm) and the drape's segment starts as
// JSON lists; a large one (an axis of 128 nodes or more, protocol
// ARRAY_MIN_BYTES) sends them as binary frames. The tab reads both the same.
// On the recorded toy r-z lens, its lists re-sent as frames.

import { describe, expect, it } from "vitest";
import { decodeValue } from "../protocol/decode";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { peDataOf } from "../viewport/peData";
import { Resolved, resolveArrays } from "../viewport/wire";

async function recordedResult(): Promise<Record<string, unknown>> {
  const env = recordedFixtures["physics_pe_surface"]?.response as { result: unknown };
  return (await resolveArrays(createMockTransport(), decodeValue(env.result))) as Record<string, unknown>;
}

describe("the PE surface's coordinates and drape offsets", () => {
  it("reads them the same as lists and as binary frames", async () => {
    const r = await recordedResult();
    const a = r["a_mm"] as number[];
    const b = r["b_mm"] as number[];
    const drape = r["drape"] as Record<string, unknown>;
    const offsets = drape["offsets"] as number[];
    expect(Array.isArray(a) && Array.isArray(b) && Array.isArray(offsets)).toBe(true);
    const scale = r["scale"] as Record<string, unknown>;
    const levels = scale["levels"] as number[];
    expect(Array.isArray(levels)).toBe(true);
    const asLists = peDataOf(r);
    const framed = {
      ...r,
      a_mm: new Resolved(Float64Array.from(a), [a.length]),
      b_mm: new Resolved(Float64Array.from(b), [b.length]),
      scale: { ...scale, levels: new Resolved(Float64Array.from(levels), [levels.length]) },
      drape: { ...drape, offsets: new Resolved(Int32Array.from(offsets), [offsets.length]) },
    };
    const asFrames = peDataOf(framed);
    expect(asFrames.grid.h).toEqual(asLists.grid.h);
    expect(asFrames.grid.v).toEqual(asLists.grid.v);
    expect(asFrames.grid.h.length).toBeGreaterThan(1);
    expect(asFrames.drape?.offsets).toEqual(offsets);
    expect(asFrames.drape?.offsets.length).toBeGreaterThan(1);
    expect(asFrames.scale.levels).toEqual(levels);
    expect(asLists.scale.levels).toEqual(levels);
    expect(levels.length).toBeGreaterThan(1);
  });

  it("refuses contour levels in neither form, naming the field", async () => {
    const r = await recordedResult();
    const scale = r["scale"] as Record<string, unknown>;
    expect(() => peDataOf({ ...r, scale: { ...scale, levels: "none" } })).toThrow(/scale\.levels/);
  });
});
