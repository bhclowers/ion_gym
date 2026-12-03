// Picking through an index finds exactly the record the scan of every
// record finds (2-D: a grid over the records in mm; 3-D: a grid over their
// screen positions at one camera), on random data with ties, records with
// no position and hidden paths; and the hover readout waits while the
// camera moves and comes back the frame after it rests.

import { describe, expect, it, vi } from "vitest";
import { fromPx, toPx, type Cam2, type Size } from "../viewport/camera2d";
import { HoverFrames, PICK_PX, nearestInGrid, nearestOnScreen, nearestRecord, pickBox, projectorOf, recordGrid, screenIndexOf, type Projection3d, type Px } from "../viewport/pick";

function rng(seed: number): () => number {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

// Paths as clusters of random walks, with exact duplicates across paths (a
// tie at any pointer) and a few records with no position.
function randomPaths(dims: 2 | 3, paths: number, per: number, seed: number): { coords: Float32Array; offsets: Int32Array } {
  const r = rng(seed);
  const n = paths * per;
  const coords = new Float32Array(n * dims);
  const offsets = new Int32Array(paths + 1);
  for (let p = 0; p < paths; p++) {
    offsets[p + 1] = (p + 1) * per;
    const q = [r() * 20, r() * 4 - 2, r() * 4 - 2];
    for (let i = 0; i < per; i++) {
      for (let d = 0; d < dims; d++) q[d]! += (r() - 0.5) * 0.4;
      const k = p * per + i;
      for (let d = 0; d < dims; d++) coords[k * dims + d] = q[d]!;
    }
  }
  // every 7th path repeats an earlier path's records exactly
  for (let p = 7; p < paths; p += 7) coords.copyWithin(offsets[p]! * dims, offsets[p - 7]! * dims, offsets[p - 6]! * dims);
  coords[5 * dims] = Number.NaN;
  coords[11 * dims + 1] = Number.POSITIVE_INFINITY;
  return { coords, offsets };
}

const hideEvery3rd = (p: number) => p % 3 !== 1;
const all = () => true;

describe("the 2-D grid finds the scan's record", () => {
  const { coords, offsets } = randomPaths(2, 60, 80, 11);
  const grid = recordGrid(coords, 2, offsets);
  const size: Size = { w: 640, h: 360 };
  const cams: Cam2[] = [
    { cx: 10, cy: 0, sx: 30, sy: 30 },
    { cx: 10, cy: 0, sx: 30, sy: 180 }, // stretched
    { cx: 4, cy: 1, sx: 400, sy: 400 }, // zoomed in
    { cx: 10, cy: 0, sx: 3, sy: 3 }, // zoomed out: many records within 6 px
  ];
  it.each(cams.map((c, i) => [i, c] as const))("camera %i: every pointer, all paths and with paths hidden", (_i, cam) => {
    const r = rng(5);
    const toScreen = (p: number[]): Px => toPx(cam, size, p[0]!, p[1]!);
    let found = 0;
    for (let t = 0; t < 400; t++) {
      // half the pointers on a record, half anywhere
      const k = Math.floor(r() * (offsets[offsets.length - 1]! - 1));
      const on = toScreen([coords[2 * k]!, coords[2 * k + 1]!]);
      const at: Px = t % 2 === 0 ? [on[0] + (r() - 0.5) * 8, on[1] + (r() - 0.5) * 8] : [r() * size.w, r() * size.h];
      const [h, v] = fromPx(cam, size, at[0], at[1]);
      for (const shown of [all, hideEvery3rd]) {
        const want = nearestRecord(coords, 2, toScreen, at, PICK_PX, offsets, shown);
        const got = nearestInGrid(grid, pickBox(h, v, PICK_PX, cam.sx, cam.sy), (i) => toScreen([coords[2 * i]!, coords[2 * i + 1]!]), at, PICK_PX, shown);
        expect(got).toBe(want);
        if (want !== null) found++;
      }
    }
    expect(found).toBeGreaterThan(100);
  });

  it("ties: the later record, as the scan; a record exactly at the radius is picked", () => {
    // two records 3 px either side of the pointer (exact in binary), and
    // the same pair again in a later path
    const c = Float32Array.from([-0.25, 0, 0.25, 0, 3, 3, -0.25, 0, 0.25, 0, 0.5, 0]);
    const off = Int32Array.from([0, 3, 6]);
    const g = recordGrid(c, 2, off);
    const cam: Cam2 = { cx: 0, cy: 0, sx: 12, sy: 12 };
    const s: Size = { w: 200, h: 200 };
    const ts = (p: number[]): Px => toPx(cam, s, p[0]!, p[1]!);
    const at: Px = [100, 100];
    const pick = (shown: (p: number) => boolean) => nearestInGrid(g, pickBox(0, 0, PICK_PX, 12, 12), (i) => ts([c[2 * i]!, c[2 * i + 1]!]), at, PICK_PX, shown);
    expect(nearestRecord(c, 2, ts, at, PICK_PX, off, all)).toBe(4);
    expect(pick(all)).toBe(4);
    expect(pick((p) => p === 0)).toBe(nearestRecord(c, 2, ts, at, PICK_PX, off, (p) => p === 0));
    // exactly 6 px away, nothing nearer: picked by both
    const one = Float32Array.from([0.5, 0]);
    const g1 = recordGrid(one, 2, Int32Array.from([0, 1]));
    expect(nearestRecord(one, 2, ts, at, PICK_PX, Int32Array.from([0, 1]), all)).toBe(0);
    expect(nearestInGrid(g1, pickBox(0, 0, PICK_PX, 12, 12), (i) => ts([one[2 * i]!, one[2 * i + 1]!]), at, PICK_PX, all)).toBe(0);
  });

  it("no records, and records with no position, are never picked", () => {
    const empty = recordGrid(new Float32Array(0), 2, Int32Array.from([0]));
    expect(nearestInGrid(empty, [0, 1, 0, 1], () => [0, 0], [0, 0], PICK_PX, all)).toBeNull();
    const bad = Float32Array.from([Number.NaN, 0, 1, Number.NaN]);
    const g = recordGrid(bad, 2, Int32Array.from([0, 2]));
    expect(g.items.length).toBe(0);
  });
});

describe("the 3-D screen index finds the scan's record", () => {
  const { coords, offsets } = randomPaths(3, 50, 60, 23);
  // an orthographic view-projection (affine) and one with a perspective
  // row, column-major as three.js stores them
  const projections: Projection3d[] = [
    { m: [0.08, -0.03, 0.01, 0, 0.02, 0.09, -0.02, 0, 0.03, 0.04, 0.05, 0, -0.8, 0.1, 0, 1], w: 700, h: 500 },
    { m: [0.08, -0.03, 0.01, 0.01, 0.02, 0.09, -0.02, 0.005, 0.03, 0.04, 0.05, -0.004, -0.8, 0.1, 0, 1], w: 700, h: 500 },
  ];
  it.each(projections.map((p, i) => [i, p] as const))("projection %i: every pointer, all paths and with paths hidden", (_i, proj) => {
    const project = projectorOf(proj);
    const index = screenIndexOf(null, coords, offsets, proj);
    const r = rng(9);
    let found = 0;
    for (let t = 0; t < 400; t++) {
      const k = Math.floor(r() * (offsets[offsets.length - 1]! - 1));
      const on = project([coords[3 * k]!, coords[3 * k + 1]!, coords[3 * k + 2]!]) ?? [0, 0];
      const at: Px = t % 2 === 0 ? [on[0] + (r() - 0.5) * 8, on[1] + (r() - 0.5) * 8] : [r() * proj.w, r() * proj.h];
      for (const shown of [all, hideEvery3rd]) {
        const want = nearestRecord(coords, 3, project, at, PICK_PX, offsets, shown);
        expect(nearestOnScreen(index, at, PICK_PX, shown)).toBe(want);
        if (want !== null) found++;
      }
    }
    expect(found).toBeGreaterThan(100);
  });

  it("is built once per camera: kept while the records and the camera stay, built again when either changes", () => {
    const a = screenIndexOf(null, coords, offsets, projections[0]!);
    expect(screenIndexOf(a, coords, offsets, { ...projections[0]!, m: [...projections[0]!.m] })).toBe(a);
    expect(screenIndexOf(a, coords, offsets, projections[1]!)).not.toBe(a);
    expect(screenIndexOf(a, coords, offsets, { ...projections[0]!, w: 701 })).not.toBe(a);
    expect(screenIndexOf(a, coords.slice(), offsets, projections[0]!)).not.toBe(a);
  });
});

describe("the hover readout and the camera", () => {
  function clock() {
    const queue = new Map<number, () => void>();
    let next = 1;
    const show = vi.fn<(at: Px) => void>();
    const clear = vi.fn();
    const frames = new HoverFrames(
      (cb) => {
        queue.set(next, cb);
        return next++;
      },
      (id) => queue.delete(id),
      show,
      clear,
    );
    const step = () => {
      const due = [...queue.values()];
      queue.clear();
      for (const cb of due) cb();
    };
    return { frames, show, clear, step, pending: () => queue.size };
  }

  it("follows the pointer once a frame over a still view", () => {
    const { frames, show, step } = clock();
    frames.move([1, 1]);
    frames.move([2, 2]);
    step();
    expect(show.mock.calls).toEqual([[[2, 2]]]);
  });

  it("while the camera moves the readout is hidden and not worked out; the frame after the last move it is, once, where the pointer rests", () => {
    const { frames, show, clear, step } = clock();
    frames.move([5, 5]);
    for (let f = 0; f < 4; f++) {
      frames.cameraMoved();
      expect(clear).toHaveBeenCalledTimes(f + 1);
      step();
      expect(show).not.toHaveBeenCalled();
    }
    // the camera's last move was in the frame just drawn: the next frame
    // works the readout out, at the pointer's last position
    frames.move([6, 6]);
    step();
    expect(show.mock.calls).toEqual([[[6, 6]]]);
    step();
    expect(show).toHaveBeenCalledTimes(1);
  });

  it("with the pointer away the camera's moves schedule nothing; leaving clears", () => {
    const { frames, show, clear, step, pending } = clock();
    frames.cameraMoved();
    expect(pending()).toBe(0);
    frames.move([3, 3]);
    frames.leave();
    step();
    expect(show).not.toHaveBeenCalled();
    expect(clear).toHaveBeenCalledTimes(2);
    frames.move([4, 4]);
    frames.dispose();
    expect(pending()).toBe(0);
  });
});
