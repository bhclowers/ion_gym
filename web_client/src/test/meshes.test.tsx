// I/O › Meshes and the View's preview (boards R15_STL_meshes, R15_STL_after)
// on the recorded fixtures: the toy quadrupole's four STL box rods and a
// file that is not an STL (upload_meshes), their sizing with and without a
// pitch, their preview as meshes and as the raster, the deck made from them
// and its refusal, the made deck's source not set (Fly off with the
// engine's reason, Ions › Source's note), and the save dialog's plan line.
// Every word asserted
// that a person reads about the meshes is the engine's recorded text.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { openShow, registry, requestsTo, sectionButton, setup, stateOf, workspaceTab } from "./helpers";

type R = Record<string, unknown>;
const response = (name: string) => recordedFixtures[name]?.response as R;
const result = (name: string) => response(name)["result"] as R;
const argsOf = (name: string) => (recordedFixtures[name]?.request as { body: { args: R } }).body.args;

const uploaded = result("upload_meshes") as { meshes: { file: string; staged: boolean; reason: string | null }[]; manifest: R };
const ALL = uploaded.meshes.map((m) => m.file);
const READ = uploaded.meshes.filter((m) => m.staged).map((m) => m.file);
const UNREAD = uploaded.meshes.find((m) => !m.staged)!;
const noPitch = result("deck_mesh_sizing") as { units_line: string; rows: { label: string; text: string }[] };
const atPitch = result("deck_mesh_sizing_pitch") as { rows: { label: string; text: string }[]; warnings: string[]; text: string };
const meshesPreview = result("view_mesh_preview") as { pending: { banner: string; note: string }; stamp_label: { text: string } };
const rasterPreview = result("view_mesh_preview_raster") as { stamp_label: { text: string } };
const rasterRefusal = response("refusal_view_mesh_preview_raster")["message"] as string;
const made = result("deck_from_meshes") as { summary: string };
const overlap = response("refusal_deck_from_meshes_overlap")["message"] as string;
const SLOW = { timeout: 3000 };

// The recorded upload's rows of the given files (the server answers each
// file on its own row; the manifest holds the staged ones).
function uploadOf(files: string[]): Fixture {
  const meshes = uploaded.meshes.filter((m) => files.includes(m.file));
  const manifest = Object.fromEntries(Object.entries(uploaded.manifest).filter(([f]) => files.includes(f)));
  return { request: { method: "POST", path: "/api/upload", body: { files } } as unknown as Fixture["request"], response: { ok: true, command: "upload", result: { meshes, manifest, notes: [] } } };
}

const stl = (name: string) => new File(["solid"], name, { type: "model/stl" });

async function openMeshes(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await user.click(workspaceTab("I/O"));
  await user.click(sectionButton("Meshes"));
}

async function drop(user: Awaited<ReturnType<typeof setup>>["user"], files: string[]) {
  await user.upload(screen.getByLabelText("Mesh files"), files.map(stl));
}

const bar = () => document.querySelector("[data-mesh-bar]")?.textContent ?? null;
const makeButton = () => screen.getByRole("button", { name: /^(Make the deck|Made)$/ });
const pendingBanner = () => document.querySelector('[data-banner="pending"]')?.textContent ?? null;
const stamp = () => document.querySelector(".view-stamp")?.textContent ?? null;

describe("I/O › Meshes", () => {
  it("starts empty, then reads the files: a file not read is struck through with the engine's reason, and the View previews the read ones", async () => {
    const { user, mock } = await setup();
    await openMeshes(user);
    expect(bar()).toBe("No meshes");
    expect(makeButton().getAttribute("title")).toBe("drop the meshes first");
    expect(pendingBanner()).toBeNull();
    await drop(user, ALL);
    const table = await screen.findByRole("table", { name: "Meshes" });
    await waitFor(() => expect(within(table).getAllByRole("row")).toHaveLength(ALL.length + 1), SLOW);
    const bad = table.querySelector("[data-unread]") as HTMLElement;
    expect(bad.textContent).toContain(`not read: ${UNREAD.reason}`);
    expect(bad.querySelector("s")?.textContent).toBe(UNREAD.file);
    expect(bar()).toBe(`1 of ${ALL.length} files is not an STL: remove it (×), or drop a good one under the same name`);
    expect(makeButton().getAttribute("title")).toBe("every file must read as an STL first");
    // the settings wait for every file to read
    expect(screen.queryByRole("group", { name: "Deck settings" })).toBeNull();
    // the read ones only are sized and previewed, by the manifest
    await waitFor(() => expect(document.querySelector("[data-units-line]")?.textContent).toBe(noPitch.units_line), SLOW);
    await waitFor(() => expect(pendingBanner()).toBe(meshesPreview.pending.banner), SLOW);
    expect(requestsTo(mock, "view.mesh_preview")).toContainEqual(argsOf("view_mesh_preview"));
    expect(stamp()).toBe(meshesPreview.stamp_label.text);
    expect(document.querySelector("[data-pending-note]")?.textContent).toBe(meshesPreview.pending.note);
    // the same tiles as a deck's: the 3-D view and the principal sections
    const views = (result("view_mesh_preview")["views"] as { label: string }[]).map((v) => `${v.label} view`);
    for (const v of views) expect(screen.getByRole("figure", { name: v })).toBeTruthy();
    // the legend names each mesh in its color, as the files name them
    const legend = document.querySelector('.view-legend-group[data-dimension="mesh"]') as HTMLElement;
    expect([...legend.querySelectorAll("[data-group]")].map((g) => g.getAttribute("data-group"))).toEqual(READ.map((f) => f.replace(/\.stl$/, "")));
    // Remove takes the file not read out of the table: the settings open
    await user.click(within(table).getByRole("button", { name: `Remove ${UNREAD.file}` }));
    await waitFor(() => expect(table.querySelector("[data-unread]")).toBeNull());
    expect(within(table).getAllByRole("row")).toHaveLength(READ.length + 1);
    expect(screen.getByRole("group", { name: "Deck settings" })).toBeTruthy();
  });

  it("sizes nothing until a pitch is typed; then the engine's cost, the raster at the pitch, and Make, which opens Drives with the engine's summary", async () => {
    const { user, mock, store } = await setup({ extra: [uploadOf(READ)] });
    await openMeshes(user);
    await drop(user, READ);
    const readout = await screen.findByRole("group", { name: "Deck settings" }, SLOW);
    expect(readout).toBeTruthy();
    await waitFor(() => expect(document.querySelector('[data-sizing="no-pitch"]')?.textContent).toBe(noPitch.rows.map((r) => r.label + r.text).join("")), SLOW);
    expect(makeButton().getAttribute("title")).toBe("set a pitch first");
    // Show › Raster is off until a pitch is set, for the engine's reason
    const raster = within(await openShow(user)).getByRole("radio", { name: "Raster at the pitch" });
    await waitFor(() => expect(raster.getAttribute("title")).toBe(rasterRefusal), SLOW);
    expect(raster.getAttribute("aria-disabled")).toBe("true");
    // asked for on purpose: the refusal is the reason, not a warning
    expect(store.getState().activity.filter((a) => a.text.includes(rasterRefusal))).toEqual([]);
    // no pitch is ever filled in by the client; empty, it says what the
    // engine says of an empty pitch
    const pitchIn = screen.getByLabelText("Pitch") as HTMLInputElement;
    expect(pitchIn.value).toBe("");
    expect(pitchIn.placeholder).toBe(registry.commands.find((c) => c.name === "deck.mesh_sizing")?.schema.properties["pitch_mm"]?.["x-empty"]);
    await user.type(screen.getByLabelText("Pitch"), "0.5");
    await waitFor(() => expect(document.querySelector('[data-sizing="sized"]')?.textContent).toBe(atPitch.rows.map((r) => r.label + r.text).join("")), SLOW);
    expect([...document.querySelectorAll(".mesh-warning")].map((w) => w.textContent)).toEqual(atPitch.warnings);
    await waitFor(() => expect(bar()).toBe(atPitch.text));
    expect(makeButton().getAttribute("aria-disabled")).toBeNull();
    // the raster at the pitch: PREVIEW, asked with the pitch
    await user.click(within(await openShow(user)).getByRole("radio", { name: "Raster at the pitch" }));
    await waitFor(() => expect(stamp()).toBe(rasterPreview.stamp_label.text), SLOW);
    expect(requestsTo(mock, "view.mesh_preview")).toContainEqual(argsOf("view_mesh_preview_raster"));
    // Make: one command, then Drives › Electrodes with the summary at its top
    await user.click(makeButton());
    await waitFor(() => expect(document.querySelector("[data-made-summary]")?.textContent).toContain(made.summary), SLOW);
    expect(requestsTo(mock, "deck.from_meshes")).toEqual([argsOf("deck_from_meshes")]);
    expect(store.getState().workspace).toBe("drives");
    expect(sectionButton("Electrodes").getAttribute("aria-selected")).toBe("true");
    // the View is the loaded deck's again
    expect(pendingBanner()).toBeNull();
    // the summary stays until the next edit
    const st = store.getState().state!;
    act(() => mock.push({ event: "state", data: { ...st, history_length: st.history_length + 1 } }));
    expect(document.querySelector("[data-made-summary]")).toBeNull();
  });

  it("shows a refusal at Make under the form in the engine's words, the preview kept and the loaded deck unchanged", async () => {
    const refused: Fixture = {
      request: { method: "POST", path: "/api/command", body: { name: "deck.from_meshes", args: argsOf("deck_from_meshes") } },
      response: { ok: false, kind: "refused", command: "deck.from_meshes", message: overlap },
    };
    const { user, store } = await setup({ extra: [uploadOf(READ), refused] });
    const before = store.getState().state?.deck;
    await openMeshes(user);
    await drop(user, READ);
    await user.type(await screen.findByLabelText("Pitch", {}, SLOW), "0.5");
    await waitFor(() => expect(makeButton().getAttribute("aria-disabled")).toBeNull(), SLOW);
    await user.click(makeButton());
    await waitFor(() => expect(document.querySelector("[data-mesh-refusal]")?.textContent).toBe(overlap), SLOW);
    expect(store.getState().workspace).toBe("load");
    expect(store.getState().state?.deck).toBe(before);
    expect(store.getState().errors).toEqual([]);
    expect(pendingBanner()).toBe(meshesPreview.pending.banner);
    expect(makeButton().getAttribute("title")).toBe("refused with these settings: the reason is above");
  });

  it("returns the View to the loaded deck on leaving the section and on Clear; a name dropped again replaces its row and says so", async () => {
    const { user, mock } = await setup({ extra: [uploadOf(READ), uploadOf(["rod_mx.stl"])] });
    await openMeshes(user);
    await drop(user, READ);
    await waitFor(() => expect(pendingBanner()).toBe(meshesPreview.pending.banner), SLOW);
    const scenes = requestsTo(mock, "view.scene").length;
    await user.click(sectionButton("Files"));
    await waitFor(() => expect(pendingBanner()).toBeNull());
    await waitFor(() => expect(requestsTo(mock, "view.scene").length).toBeGreaterThan(scenes));
    await user.click(sectionButton("Meshes"));
    await waitFor(() => expect(pendingBanner()).toBe(meshesPreview.pending.banner), SLOW);
    await drop(user, ["rod_mx.stl"]);
    await waitFor(() => expect(document.querySelector("[data-mesh-replaced]")?.textContent).toContain("rod_mx.stl"));
    expect(within(screen.getByRole("table", { name: "Meshes" })).getAllByRole("row")).toHaveLength(READ.length + 1);
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByRole("table", { name: "Meshes" })).toBeNull();
    await waitFor(() => expect(pendingBanner()).toBeNull());
    expect(bar()).toBe("No meshes");
  });

  it("takes .stl files alone from I/O › Files › Upload… into this section, in place of today's refusal", async () => {
    const { store, mock } = await setup({ extra: [uploadOf(READ)] });
    await act(() => store.getState().upload(READ.map(stl)));
    expect(store.getState().errors).toEqual([]);
    expect(store.getState().workspace).toBe("load");
    expect(store.getState().sections["load"]).toBe("meshes");
    expect(mock.requests.filter((r) => r.path === "/api/upload").map((r) => r.body)).toEqual([READ]);
    expect(await screen.findByRole("table", { name: "Meshes" })).toBeTruthy();
  });
});

describe("A deck made from meshes, its ion source not set", () => {
  const notSet = stateOf("deck_from_meshes");
  const ready = () => screen.findByRole("navigation", { name: "Workspaces" });
  const topFly = () => within(screen.getByRole("banner")).getByRole("button", { name: "Fly the ions" });

  it("keeps Fly off with the engine's reason, in the top bar and in Fly › Flight, and Ions › Source shows the engine's note", async () => {
    const caps = notSet.capabilities!;
    expect(caps.source_set).toBe(false);
    const { user } = await setup({ mockOptions: { state: notSet }, ready });
    expect(topFly().getAttribute("aria-disabled")).toBe("true");
    expect(topFly().getAttribute("title")).toBe(caps.fly_why);
    await user.click(workspaceTab("Fly"));
    await user.click(sectionButton("Flight"));
    const own = screen.getByRole("button", { name: "Fly (fly.run)" });
    expect(own.getAttribute("aria-disabled")).toBe("true");
    expect(own.getAttribute("title")).toBe(caps.fly_why);
    await user.click(workspaceTab("Ions"));
    await user.click(sectionButton("Source"));
    expect(document.querySelector("[data-source-unset]")?.textContent).toBe(caps.source_note);
  });

  it("Apply with nothing changed sets the source as shown, Simple and Advanced: source.set with every value shown, its title the engine's words", async () => {
    const caps = notSet.capabilities!;
    const shown = Object.fromEntries(Object.entries(result("deck_values_source")["values"] as R).filter(([, v]) => v !== null));
    const { user, mock } = await setup({ mockOptions: { state: notSet }, ready });
    await user.click(workspaceTab("Ions"));
    await user.click(sectionButton("Source"));
    const simple = await screen.findByRole("button", { name: "Apply the source changes" }, SLOW);
    expect(simple.getAttribute("aria-disabled")).toBeNull();
    expect(simple.getAttribute("title")).toBe(caps.source_apply);
    await user.click(simple);
    await waitFor(() => expect(requestsTo(mock, "source.set")).toEqual([shown]));
    await user.click(screen.getByRole("radio", { name: "Advanced" }));
    const advanced = await screen.findByRole("button", { name: "Apply source.set" }, SLOW);
    expect(advanced.getAttribute("aria-disabled")).toBeNull();
    expect(advanced.getAttribute("title")).toBe(caps.source_apply);
    await user.click(advanced);
    await waitFor(() => expect(requestsTo(mock, "source.set")).toEqual([shown, shown]));
  });

  it("a deck that states its source shows no note, Fly is on, and Apply waits for a change", async () => {
    const { user } = await setup();
    expect(topFly().getAttribute("aria-disabled")).toBeNull();
    await user.click(workspaceTab("Ions"));
    await user.click(sectionButton("Source"));
    expect(document.querySelector("[data-source-unset]")).toBeNull();
    const simple = await screen.findByRole("button", { name: "Apply the source changes" }, SLOW);
    expect(simple.getAttribute("aria-disabled")).toBe("true");
    expect(simple.getAttribute("title")).toBe("nothing changed");
  });
});

describe("Save deck on a deck made from meshes", () => {
  it("states deck.changes' plan: the meshes written beside the deck", async () => {
    const state = stateOf("deck_changes_meshes");
    const plan = (result("deck_changes_meshes")["save_default"] as { plan: string }).plan;
    // its deck.changes answers before the toy lens's, recorded with the same request
    const changes = recordedFixtures["deck_changes_meshes"] as Fixture;
    const { store } = await setup({ mock: createMockTransport({ state }, [changes]), ready: () => screen.findByRole("navigation", { name: "Workspaces" }) });
    act(() => store.getState().openSave({ what: "deck" }));
    const dialog = await screen.findByRole("dialog", { name: "Save deck" });
    await waitFor(() => expect(dialog.querySelector("[data-save-plan]")?.textContent).toBe(plan), SLOW);
  });
});
