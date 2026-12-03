// T9 (transport and state): array frames parse in place, both wire forms read
// into the same typed arrays, and a `have` round trip leaves the arrays out
// and reuses the held ones.

import { describe, expect, it } from "vitest";
import { parseFrame } from "../protocol/decode";
import { createMockTransport, recordedFixtures, recordedFrames } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { EngineState } from "../protocol/types";
import { createAppStore } from "../state/store";
import { Resolved, f32, i16, indexU32 } from "../viewport/wire";
import { okFixture } from "./helpers";

const sceneResult = (recordedFixtures["view_scene"]?.response as { result: Record<string, unknown> }).result;

// The engine's answer to view.scene {have: geometry_id} while it is current:
// each section keeps kind, extent and cell size; no mesh; arrays_omitted.
function metadataOnly(): Record<string, unknown> {
  const sections = sceneResult["sections"] as Record<string, Record<string, unknown>>;
  const kept = Object.fromEntries(
    Object.entries(sections).map(([id, s]) => [id, Object.fromEntries(["kind", "extent_mm", "cell_mm"].filter((k) => k in s).map((k) => [k, s[k]]))]),
  );
  return { ...sceneResult, arrays_omitted: true, mesh3d: null, sections: kept };
}

function frame(id: string): ArrayBuffer {
  const f = recordedFrames[id];
  if (f === undefined) throw new Error(`no recorded frame ${id}`);
  return f.slice(0);
}

// The recorded scene's array ids, read from the scene (a recording that adds
// arrays elsewhere renumbers them): the x-y mesh's positions (f4) and
// triangle indices (i4), and the z-r section's label cells (i2).
function sceneArray(section: string, key: string): string {
  const ref = (sceneResult["sections"] as Record<string, Record<string, { $array?: string }>>)[section]?.[key]?.$array;
  if (ref === undefined) throw new Error(`the recorded scene sends no ${section}.${key} frame`);
  return ref;
}
// Every frame a recorded result refers to ({$array: id} anywhere in it).
function frameIds(value: unknown, out = new Set<string>()): Set<string> {
  if (Array.isArray(value)) value.forEach((v) => frameIds(v, out));
  else if (value !== null && typeof value === "object") {
    const ref = (value as { $array?: unknown }).$array;
    if (typeof ref === "string") out.add(ref);
    else Object.values(value).forEach((v) => frameIds(v, out));
  }
  return out;
}
const POSITIONS = sceneArray("xy", "positions");
const INDEX = sceneArray("xy", "index");
const LABELS = sceneArray("zr", "labels");

describe("array frames", () => {
  it("of f4, i4 and i2 parse in place, and indices view as Uint32 in place", () => {
    const refs = { [POSITIONS]: ["f4", Float32Array], [INDEX]: ["i4", Int32Array], [LABELS]: ["i2", Int16Array] } as const;
    for (const [id, [dtype, ctor]] of Object.entries(refs)) {
      const buf = frame(id);
      const parsed = parseFrame(buf);
      expect(parsed.header.dtype).toBe(dtype);
      expect(parsed.data).toBeInstanceOf(ctor);
      expect(parsed.data.buffer === buf, `${id} is viewed in its frame`).toBe(true);
    }
    const buf = frame(INDEX);
    const idx = indexU32(new Resolved(parseFrame(buf).data, [432, 3]), "index");
    expect(idx.data).toBeInstanceOf(Uint32Array);
    expect(idx.data.buffer === buf, "the indices are viewed in their frame").toBe(true);
    expect(idx.shape).toEqual([432, 3]);
  });

  it("read a JSON list and a frame into the same typed array", () => {
    const labels = parseFrame(frame(LABELS));
    expect(labels.header.shape).toEqual([21, 41]);
    const fromFrame = i16(new Resolved(labels.data, labels.header.shape), "labels");
    const rows = labels.data as Int16Array;
    const fromList = i16(Array.from({ length: 21 }, (_, r) => Array.from(rows.subarray(r * 41, r * 41 + 41))), "labels");
    expect(fromList.shape).toEqual([21, 41]);
    expect(Array.from(fromList.data)).toEqual(Array.from(fromFrame.data));
    const runs = f32((sceneResult["sections"] as Record<string, Record<string, unknown>>)["zr"]?.["runs"], "runs");
    expect(runs.shape).toEqual([30, 2]);
    expect(Array.from(runs.data.subarray(0, 4))).toEqual([3.75, -4.25, 8.25, -4.25]);
  });
});

describe("view.scene and view.paths in the store", () => {
  it("a have round trip leaves the arrays out and reuses the held ones", async () => {
    const gid = sceneResult["geometry_id"] as string;
    const mock = createMockTransport({}, [okFixture("view.scene", { have: gid }, metadataOnly())]);
    const store = createAppStore(mock);
    await store.getState().start();
    // the scene's and the paths' reads alone: the field layer off
    store.getState().setViewField({ quantity: "off" });
    await store.getState().ensureView();
    const first = store.getState().viewScene;
    expect(first?.status).toBe("ok");
    expect(store.getState().viewPaths?.status).toBe("ok");
    const scenes = () => mock.requests.filter((r) => (r.body as { name?: string } | undefined)?.name === "view.scene").map((r) => (r.body as { args: unknown }).args);
    const arrayGets = () => mock.requests.filter((r) => r.path.startsWith("/api/array/")).length;
    const paths = () => mock.requests.filter((r) => (r.body as { name?: string } | undefined)?.name === "view.paths").length;
    expect(scenes()).toEqual([{}]);
    const gets = arrayGets();
    // the scene's and the paths' frames, each once (the default radial sends
    // no derived r; the scene's frames include the declared metal's, board
    // R19)
    const pathsResult = (recordedFixtures["view_paths"]?.response as { result: unknown }).result;
    const want = new Set([...frameIds(sceneResult), ...frameIds(pathsResult)]);
    expect(frameIds(sceneResult).size).toBe(17);
    expect(gets).toBe(want.size);
    expect(new Set(mock.requests.filter((r) => r.path.startsWith("/api/array/")).map((r) => r.path.slice("/api/array/".length)))).toEqual(want);
    expect(paths()).toBe(1);

    // A deck edit: the scene is read again with have, the paths are not.
    const state = store.getState().state as EngineState;
    mock.push({ event: "state", data: { ...state, history_length: state.history_length + 1 } });
    await store.getState().ensureView();
    const second = store.getState().viewScene;
    expect(scenes()).toEqual([{}, { have: gid }]);
    expect(arrayGets()).toBe(gets);
    expect(paths()).toBe(1);
    expect(second?.status).toBe("ok");
    expect(second?.scene?.arrays).toBe(first?.scene?.arrays);
    expect(second?.scene?.arrays.sections["zr"]?.labels?.shape).toEqual([21, 41]);

    // The same state again: nothing is sent.
    const sent = mock.requests.length;
    await store.getState().ensureView();
    expect(mock.requests.length).toBe(sent);
  });

  it("a cut whose view.scene read fails is reported once and not asked again until the cut or the deck changes (the plain read succeeding does not bring it back in a loop)", async () => {
    const gid = sceneResult["geometry_id"] as string;
    // the engine fails (not refuses) the lens's Cut › Half; the read with
    // no cut answers as recorded (view_scene_have)
    const message = "view.scene: the half opening could not be drawn (a failure the test makes)";
    const failure: Fixture = {
      request: { method: "POST", path: "/api/command", body: { name: "view.scene", args: { opening: "half", have: gid } } },
      response: { ok: false, kind: "failed", command: "view.scene", type: "RuntimeError", message },
    };
    const mock = createMockTransport({}, [failure]);
    const store = createAppStore(mock);
    await store.getState().start();
    store.getState().setViewField({ quantity: "off" });
    await store.getState().ensureView();
    expect(store.getState().viewScene?.scene?.cut_menu?.openings.some((o) => o.id === "half")).toBe(true);
    const scenes = () => mock.requests.filter((r) => (r.body as { name?: string } | undefined)?.name === "view.scene").map((r) => (r.body as { args: unknown }).args);
    const reported = () => store.getState().activity.filter((a) => a.text === `The views (view.scene) could not be read: ${message}`).length;
    const before = scenes().length;

    // Cut › Half; then the View asks again each time its effect runs (the
    // failure itself changes what the effect watches): a bounded number of
    // times here, so the loop shows as extra requests rather than a hang
    store.getState().setViewCut3d({ opening: "half" });
    for (let k = 0; k < 4; k++) await store.getState().ensureView();
    expect(scenes().slice(before)).toEqual([{ opening: "half", have: gid }]);
    const failed = store.getState().viewScene;
    expect([failed?.status, failed?.refused, failed?.scene, failed?.problem]).toEqual(["error", false, null, message]);
    expect(reported()).toBe(1);

    // a deck edit asks the cut once more (and reports its failure once more)
    const state = store.getState().state as EngineState;
    mock.push({ event: "state", data: { ...state, history_length: state.history_length + 1 } });
    for (let k = 0; k < 3; k++) await store.getState().ensureView();
    expect(scenes().slice(before)).toEqual([
      { opening: "half", have: gid },
      { opening: "half", have: gid },
    ]);
    expect(reported()).toBe(2);

    // a new cut (the default opening) is asked, and draws
    store.getState().setViewCut3d({ opening: store.getState().viewScene?.menus?.cut_menu?.opening_default ?? null });
    for (let k = 0; k < 3; k++) await store.getState().ensureView();
    expect(scenes().slice(before + 2)).toEqual([{ have: gid }]);
    expect(store.getState().viewScene?.status).toBe("ok");
    expect(reported()).toBe(2);
  });

  it("a plot-colors change reads the paths again in the new scheme and draws the engine's colors; going back reuses the held answer", async () => {
    const mock = createMockTransport({}, []);
    const store = createAppStore(mock);
    await store.getState().start();
    await store.getState().ensureView();
    const pathsArgs = () => mock.requests.filter((r) => (r.body as { name?: string } | undefined)?.name === "view.paths").map((r) => (r.body as { args: unknown }).args);
    const firstColor = () => store.getState().viewPaths?.paths?.series_info?.[0]?.color.light;
    const recorded = (name: string) =>
      ((recordedFixtures[name]?.response as { result: { series_info: { color: { light: string } }[] } }).result.series_info[0] as { color: { light: string } }).color.light;
    expect(pathsArgs()).toEqual([{}]);
    expect(firstColor()).toBe(recorded("view_paths"));

    store.getState().setPrefs({ palette: "deep" });
    await store.getState().ensureView();
    expect(pathsArgs()).toEqual([{}, { scheme: "deep" }]);
    expect(store.getState().viewPaths?.status).toBe("ok");
    expect(firstColor()).toBe(recorded("view_paths_deep"));
    expect(firstColor()).not.toBe(recorded("view_paths"));

    store.getState().setPrefs({ palette: "ion_gym" });
    await store.getState().ensureView();
    expect(pathsArgs()).toEqual([{}, { scheme: "deep" }]);
    expect(firstColor()).toBe(recorded("view_paths"));
  });
});
