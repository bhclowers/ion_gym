// Hover, picking and capped cuts (boards R8 Hover and picking, R8 Capped
// cuts), in the states the boards list: hover on a path, on metal, in the
// gap and on nothing; a path picked (its card from view.ion, [ and ]
// stepping, Show only this ion, Esc clearing); an electrode picked (a click
// in metal: view.probe names it, its card); a click in the gap (the pinned
// point asked of view.probe); the Cut menu (the r-z opening; a 3-D deck's
// cut drawn as the section, the plane in axis ink, dashed while dragged).
// On the mock transport with the recorded toy-deck fixtures; jsdom has no
// WebGL, so the drawing is checked on the layers the renderer is handed.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { livePickOf, mergeLive } from "../state/livePaths";
import { cut3dArgsOf } from "../state/pick";
import { LINE, rgbOf, viewPalette } from "../viewport/palette";
import { onePath, pathOfIon, recordCoords, snapCut, stepIon } from "../viewport/pick";
import type { PathsData, SceneData } from "../viewport/sceneTypes";
import { resolveArrays, sceneArraysOf, sceneMetaOf, sceneOf } from "../viewport/wire";
import { PICKED_PATH_PX, capOutlineLayers, cutPlaneLayer, hover2d, pickedLayers } from "../shell/ViewPick";
import { requestsTo, setup } from "./helpers";

type Result = Record<string, unknown>;
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: Result }).result;

async function drawn() {
  const ctx = await setup();
  await screen.findByRole("button", { name: "Paths: by mass" });
  await waitFor(() => expect(ctx.store.getState().viewPaths?.status).toBe("ok"));
  const scene = ctx.store.getState().viewScene?.scene as SceneData;
  const paths = ctx.store.getState().viewPaths?.paths as PathsData;
  return { ...ctx, scene, paths };
}

const card = () => screen.queryByRole("complementary", { name: "Selection" });

describe("hover reads what the engine already sent", () => {
  it("a path's record (ion, species, time, fate), metal (its drives in the engine's words), the gap, nothing", async () => {
    const { scene, paths, mock } = await drawn();
    const sent = mock.requests.length;
    const view = scene.views.find((v) => v.id === "zr")!;
    const section = scene.arrays.sections["zr"] ?? null;
    const coords = recordCoords(paths, "zr", 2)!;
    const px = 20;
    const toScreen = (h: number, v: number): [number, number] => [h * px, -v * px];
    const base = { view, scene, section, field: null, paths, coords, shown: () => true, toScreen, precision: 4 };
    const i = 7;
    const [h, v] = [coords[2 * i]!, coords[2 * i + 1]!];
    const onPath = hover2d({ ...base, at: toScreen(h, v), h, v });
    expect(onPath.record).toBe(i);
    const a = paths.arrays!;
    expect(onPath.lines[0]).toBe(`Ion ${a.ion!.data[0]} · ${paths.series_info![0]!.label}`);
    expect(onPath.lines[1]).toContain(`t ${String(a.times!.data[i]!.toPrecision(4)).replace(/\.?0+$/, "")}`);
    expect(onPath.lines[2]).toBe(`Fate: ${paths.fate_names![String(a.fate.data[0])]}`);
    expect(onPath.lines[3]).toBe(`record ${i + 1} of ${a.offsets.data[1]} sent`);
    // metal: the cell's electrode, its drives as view.scene words them
    const lab = section!.labels!;
    const k = Array.from(lab.data).findIndex((x) => x > 0);
    const [nb, na] = lab.shape as [number, number];
    const [h0, h1, v0, v1] = section!.extent;
    const mh = h0 + ((k % na) + 0.5) * ((h1 - h0) / na);
    const mv = v0 + (Math.floor(k / na) + 0.5) * ((v1 - v0) / nb);
    const metal = hover2d({ ...base, paths: null, coords: null, at: toScreen(mh, mv), h: mh, v: mv });
    const e = scene.electrodes.find((x) => x.label === lab.data[k])!;
    expect(metal.label).toBe(e.label);
    expect(metal.lines.slice(0, 1 + e.hover_text!.length)).toEqual([`${e.name} · label ${e.label}`, ...e.hover_text!]);
    // the position, then the metal's stamp in the engine's on-screen words
    // (board R14 Q4), never the raw stamp
    expect(metal.lines.at(-1)!.endsWith(` · ${scene.stamp_label!.text}`)).toBe(true);
    expect(metal.lines.join("\n")).not.toContain(scene.stamp);
    // nothing within 6 px: the position alone
    const none = hover2d({ ...base, paths: null, coords: null, at: [0, 0], h: 0.1, v: 0.1 });
    expect(none.lines[1]).toBe("no path or metal within 6 px");
    expect(mock.requests.length).toBe(sent);
  });

  it("the gap with the field drawn: the nearest node's value, exact at the node", async () => {
    const { scene, store } = await drawn();
    await waitFor(() => expect(store.getState().viewFieldEntry?.status).toBe("ok"));
    const field = store.getState().viewFieldEntry!.field!;
    const fv = field.views["zr"]!;
    const view = scene.views.find((v) => v.id === "zr")!;
    const [na] = [fv.values!.shape[1]!];
    const j = Array.from(fv.values!.data).findIndex((x) => Number.isFinite(x) && x !== 0);
    const [h0, h1, v0, v1] = fv.extent!;
    const nh = h0 + ((j % na) + 0.5) * ((h1 - h0) / na);
    const nv = v0 + (Math.floor(j / na) + 0.5) * ((v1 - v0) / fv.values!.shape[0]!);
    const gap = hover2d({ view, scene, section: null, field, paths: null, coords: null, shown: () => true, toScreen: (h, v) => [h, v], at: [0, 0], h: nh + 0.01, v: nv - 0.01, precision: 6 });
    expect(gap.lines[0]).toBe(`${field.quantity.label} ${String(Number(fv.values!.data[j]!.toPrecision(6)))} ${field.quantity.unit}`.replace("-", "−"));
    expect(gap.lines[3]).toBe("click: the exact value (view.probe)");
  });
});

describe("picking", () => {
  it("a picked path: drawn on top at 2.5 px opaque and cased; its card from view.ion; [ and ] step; Show only this ion; Esc clears", async () => {
    const { store, paths, scene, mock } = await drawn();
    const run = store.getState().state!.active!;
    const ions = Array.from(paths.arrays!.ion!.data);
    // [ and ] step only while Pick ion is on
    act(() => store.getState().setViewPickMode(true));
    act(() => store.getState().setViewPick({ kind: "path", run, ion: ions[0]!, only: false }));
    const c = await screen.findByRole("complementary", { name: "Selection" });
    const ion = resultOf("view_ion") as { rows: { label: string; text: string }[]; title: string };
    await within(c).findByText(ion.rows[0]!.text);
    expect(within(c).getByText(ion.title, { selector: "strong" })).toBeTruthy();
    expect(requestsTo(mock, "view.ion")).toEqual([{ ion: ions[0] }]);
    const palette = viewPalette(scene, "light", null);
    const L = pickedLayers(paths, ions[0]!, "zr", 2, palette, { width: 1.5, style: "lines", ends: true, endSize: 7, vertexColor: null, missing: null });
    expect(L["pick"]).toMatchObject({ type: "paths", opacity: 1, width: PICKED_PATH_PX });
    expect(L["pickcasing"]).toMatchObject({ type: "lines", width: 5 });
    await act(async () => fireEvent.click(within(c).getByRole("button", { name: "Show only this ion" })));
    expect(store.getState().viewPick).toMatchObject({ kind: "path", only: true });
    const only = onePath(paths, pathOfIon(paths, ions[0]!)!)!;
    expect(only.arrays!.offsets.data.length).toBe(2);
    const viewport = document.querySelector(".viewport")!;
    act(() => void fireEvent.keyDown(viewport, { key: "]" }));
    expect(store.getState().viewPick).toMatchObject({ ion: stepIon(paths, ions[0]!, 1) });
    act(() => void fireEvent.keyDown(viewport, { key: "[" }));
    expect(store.getState().viewPick).toMatchObject({ ion: ions[0] });
    act(() => void fireEvent.keyDown(viewport, { key: "Escape" }));
    expect(store.getState().viewPick).toBeNull();
    expect(card()).toBeNull();
  });

  it("a click in metal: view.probe names the electrode, which is selected, and its card docks; in the gap: the point is asked for and nothing is selected", async () => {
    const { store, mock } = await drawn();
    act(() => store.getState().setViewPick({ kind: "point", view: "zr", h: 10, v: 3 }));
    await waitFor(() => expect(store.getState().selection).toEqual({ kind: "electrode", name: "centre" }));
    const c = await screen.findByRole("complementary", { name: "Selection" });
    const probe = resultOf("view_probe_metal") as { electrode: { rows: { label: string; text: string }[]; kind: string } };
    expect(within(c).getByText(probe.electrode.kind)).toBeTruthy();
    expect(within(c).getByText("Struck by")).toBeTruthy();
    expect(within(c).getByRole("button", { name: "Edit in Drives" })).toBeTruthy();
    act(() => store.getState().setViewPick({ kind: "point", view: "zr", h: 6, v: 1 }));
    await waitFor(() => expect(store.getState().selection).toBeNull());
    expect(requestsTo(mock, "view.probe").at(-1)).toEqual({ view: "zr", h_mm: 6, v_mm: 1 });
    expect(card()).toBeNull();
  });

  it("a flight's live paths are hovered and picked like a stored run's: the joined batches keep each path's ion and each record's time, and the views read them while they are drawn", async () => {
    const { scene, paths } = await drawn();
    const batch: PathsData = { ...paths, run: "toy r-z lens [00:00:01]" };
    const joined = mergeLive(batch, batch);
    const a = joined.arrays!;
    const ions = Array.from(paths.arrays!.ion!.data);
    expect(Array.from(a.ion!.data)).toEqual([...ions, ...ions]);
    expect(Array.from(a.times!.data)).toEqual([...Array.from(paths.arrays!.times!.data), ...Array.from(paths.arrays!.times!.data)]);
    // a record of the second batch reads its ion and time
    const coords = recordCoords(joined, "zr", 2)!;
    const i = (paths.arrays!.offsets.data.at(-1) ?? 0) + 7;
    const view = scene.views.find((v) => v.id === "zr")!;
    const toScreen = (h: number, v: number): [number, number] => [h * 20, -v * 20];
    const [h, v] = [coords[2 * i]!, coords[2 * i + 1]!];
    const hv = hover2d({ view, scene, section: null, field: null, paths: joined, coords, shown: () => true, toScreen, precision: 4, at: toScreen(h, v), h, v });
    expect(hv.record).not.toBeNull();
    expect(hv.lines[0]).toMatch(new RegExp(`^Ion ${ions[0]} · `));
    expect(hv.lines[1]).toContain("t ");
    // the views hover and pick the live paths while they are drawn
    const shown = { paths: joined, hideLast: false, badge: null, status: null };
    expect(livePickOf(shown, true, paths, "stored")).toEqual({ paths: joined, run: batch.run, live: true });
    expect(livePickOf(shown, false, paths, "stored")).toEqual({ paths, run: "stored", live: false });
    expect(livePickOf({ ...shown, paths: null }, true, paths, "stored")).toEqual({ paths, run: "stored", live: false });
  });
});

async function decoded(name: string, args: Record<string, unknown>): Promise<SceneData> {
  const mock = createMockTransport();
  const env = await mock.command("view.scene", args);
  if (!env.ok) throw new Error(`${name}: ${env.message}`);
  const result = (await resolveArrays(mock, env.result)) as Record<string, unknown>;
  return sceneOf(sceneMetaOf(result), sceneArraysOf(result));
}

describe("the Cut menu and capped cuts", () => {
  it("an r-z deck: the engine's openings; Half asks view.scene for it", async () => {
    const { store, mock, user } = await drawn();
    await user.click(await screen.findByRole("button", { name: "Cut: opening 90°" }));
    const menu = await screen.findByRole("dialog", { name: "Cut" });
    const openings = within(within(menu).getByRole("radiogroup", { name: "Opening" })).getAllByRole("radio");
    expect(openings.map((o) => o.textContent)).toEqual(["Quarter", "Half", "None"]);
    expect(within(menu).getByText(store.getState().viewScene!.scene!.cut_menu!.note)).toBeTruthy();
    await user.click(within(menu).getByRole("radio", { name: "Half" }));
    await waitFor(() => expect(requestsTo(mock, "view.scene").some((a) => (a as { opening?: string }).opening === "half")).toBe(true));
  });

  it("a 3-D cut: only the planes the sections cut are asked for; the caps are the section in the metal and drive colors; the plane in axis ink, dashed while dragged", async () => {
    const cut = await decoded("view_scene_cut", { cut3d: { axis: "x", keep: "below" } });
    expect(cut3dArgsOf(cut, { axis: "x", keep: "above", opening: null })).toEqual({ cut3d: { axis: "x", keep: "above" } });
    expect(cut3dArgsOf(cut, { axis: "w", keep: "below", opening: null })).toEqual({});
    expect(cut3dArgsOf(cut, { axis: null, keep: "below", opening: "half" })).toEqual({});
    const palette = viewPalette(cut, "light", null);
    expect(palette.metal).toBe(cut.colors["metal"]!.light);
    const caps = capOutlineLayers(cut.arrays.mesh3d, palette, null);
    const keys = Object.keys(caps);
    expect(keys.length).toBeGreaterThan(0);
    expect(keys.every((k) => k.startsWith("outline:cap"))).toBe(true);
    const to255 = (c: ArrayLike<number>) => Array.from(c, (x) => Math.round(x * 255)).join(",");
    const drive = new Set(cut.electrodes.map((e) => to255(rgbOf(palette.outline(e.label)?.colors[0] ?? null) ?? [])));
    for (const layer of Object.values(caps)) {
      const l = layer as { colors: Float32Array; width: number };
      expect(drive.has(to255(l.colors.subarray(0, 3)))).toBe(true);
      expect(l.width).toBe(LINE.electrode_outline_width);
    }
    const ext = cut.views.find((v) => v.id === "3d")!.extent_mm;
    const at = cut.cut3d!.at_mm!;
    const plane = cutPlaneLayer(ext, "x", at, palette.axis, false)!;
    for (let k = 0; k < plane.positions.length; k += 3) expect(plane.positions[k]).toBe(at);
    expect(to255(plane.colors.subarray(0, 3))).toBe(to255(rgbOf(cut.colors["axis"]!.light)!));
    expect(plane.dash).toBeNull();
    expect(cutPlaneLayer(ext, "x", at, palette.axis, true)!.dash).not.toBeNull();
    const xc = cut.views.find((v) => v.cut?.axis === "x")!.cut!;
    expect(snapCut(xc, at + 0.4 * xc.step_mm!)).toEqual({ node: xc.node, at });
    expect(snapCut(xc, 1e6)!.node).toBe(xc.n_nodes! - 1);
  });
});
