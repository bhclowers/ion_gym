// The file surfaces of board R6_Files on the mock transport (the recorded
// toy-lens fixtures): I/O › Files, I/O › JSON with the Deck JSON tab,
// Solve › Grid, the save dialog's states, File › Revert to the launch deck
// and Fly › Flight's option. Every chip, reason and cost asserted here is the
// engine's recorded text.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { EngineState } from "../protocol/types";
import { okFixture, requestsTo, sectionButton, setup, stateOf, workspaceTab } from "./helpers";

const result = (name: string) => (recordedFixtures[name]?.response as { result: Record<string, unknown> }).result;
const requestArgs = (name: string) => (recordedFixtures[name]?.request as { body: { args: Record<string, unknown> } }).body.args;
const recordedState = recordedFixtures["state"]?.response as EngineState;
const SLOW = { timeout: 3000 };
// the saved toy field's files as recorded: their names carry the field's
// key, which moves whenever the solve code does, so they are read here
const listed = result("files_list")["files"] as { name: string; path: string }[];
const fieldFile = listed.find((f) => f.name.endsWith(".field.npz")) as { name: string; path: string };
const specFile = listed.find((f) => f.name.endsWith(".spec.json")) as { name: string; path: string };

function refusal(name: string, args: Record<string, unknown>, message: string): Fixture {
  return { request: { method: "POST", path: "/api/command", body: { name, args } }, response: { ok: false, kind: "refused", command: name, message } };
}

async function openLoad(user: Awaited<ReturnType<typeof setup>>["user"], section: string) {
  await user.click(workspaceTab("I/O"));
  await user.click(sectionButton(section));
}

describe("I/O › Files", () => {
  it("lists every file with the engine's chip, and each action with the engine's reason", async () => {
    const { user, mock } = await setup();
    await openLoad(user, "Files");
    const list = await screen.findByRole("listbox", { name: "Files in the allowed folders" });
    const names = within(list)
      .getAllByRole("option")
      .map((o) => o.getAttribute("data-file"));
    expect(names).toEqual(["rz.json", "rz_rf.json", specFile.name, fieldFile.name, "lens.traj.npz", "lens_run.csv"]);
    // the loaded deck's own file: Open deck is disabled with the engine's reason
    const first = within(screen.getByRole("group", { name: "Actions on rz.json" })).getByRole("button", { name: "Open deck" });
    expect(first.getAttribute("aria-disabled")).toBe("true");
    expect(first.getAttribute("title")).toMatch(/^this is the loaded deck's file; opening it again drops the 3 changes/);
    // the kind filter, with the engine's counts
    await user.click(screen.getByRole("radio", { name: "Fields 1" }));
    expect(within(list).getAllByRole("option").map((o) => o.getAttribute("data-file"))).toEqual([fieldFile.name]);
    expect(list.textContent).toContain("matches this deck");
    const acts = screen.getByRole("group", { name: `Actions on ${fieldFile.name}` });
    await user.click(within(acts).getByRole("button", { name: "Load field" }));
    await waitFor(() => expect(requestsTo(mock, "field.load")).toEqual([{ path: fieldFile.path }]));
    // sent to this computer (no system Save dialog here): what is sent asked
    // of files.save_name, then a one-use link for the file, which the
    // browser follows; the engine's words for the outcome, nothing in History
    await user.click(within(acts).getByRole("button", { name: "Download to this computer" }));
    await waitFor(() => expect(mock.requests.some((r) => r.method === "GET" && r.path.startsWith("/api/download/mock-"))).toBe(true));
    expect(requestsTo(mock, "files.save_name").at(-1)).toEqual({ for_command: "download", name: fieldFile.name });
    expect(mock.requests.find((r) => r.path === "/api/download")?.body).toEqual({ path: fieldFile.path });
    const local = result("files_save_name_download")["local"] as { handed: string; handed_text: string };
    await waitFor(() => expect(document.querySelector('[data-to-computer="handed"]')?.textContent).toContain(local.handed));
    expect(document.querySelector('[data-to-computer="handed"]')?.textContent).toContain(`${fieldFile.name} (0 B) ${local.handed_text}`);
    expect(document.querySelector('[data-to-computer="handed"]')?.textContent).not.toContain("Recorded in History");
  });

  it("Upload… opens the deck upload, whose button reads Load and commit, names deck.load_json, and is off until files are chosen", async () => {
    const { user } = await setup();
    await openLoad(user, "Files");
    await user.click(screen.getByRole("button", { name: "Upload…" }));
    const upload = screen.getByRole("region", { name: "Upload a deck" });
    const button = within(upload).getByRole("button", { name: "Load and commit" });
    expect(button.textContent?.trim()).toBe("Load and commit");
    expect(button.getAttribute("data-command")).toBe("deck.load_json");
    expect(button.getAttribute("aria-disabled")).toBe("true");
    expect(within(upload).queryByText(/Upload and load/)).toBeNull();
  });
});

describe("I/O › JSON and the Deck JSON tab", () => {
  it("checks the edited text by line, and Apply JSON sends it only when the check passes", async () => {
    const edited = requestArgs("deck_check")["text"] as string;
    const broken = requestArgs("deck_check_parse")["text"] as string;
    const { user, mock } = await setup({
      extra: [okFixture("deck.load_json", { text: edited, loaded_from: "<toy_decks>/rz.json" }, { name: "toy r-z lens" }, { ...recordedState, history_length: recordedState.history_length + 1 })],
    });
    await openLoad(user, "JSON");
    expect(screen.getByRole("tab", { name: "Deck JSON" }).getAttribute("aria-selected")).toBe("true");
    const area = screen.getByRole("textbox", { name: "Deck JSON, editable" }) as HTMLTextAreaElement;
    expect(area.value.startsWith("{")).toBe(true);
    const apply = screen.getByRole("button", { name: "Apply JSON" });
    expect(apply.getAttribute("aria-disabled")).toBe("true");

    fireEvent.change(area, { target: { value: edited } });
    const section = screen.getByRole("region", { name: "I/O workspace" });
    await waitFor(() => expect(within(section).getByText("2 changes not applied")).toBeTruthy(), SLOW);
    expect(within(section).getByText("Valid")).toBeTruthy();
    expect(section.querySelector("[data-json-bar]")?.textContent).toBe(
      "2 changes: geometry.mm_per_gu 0.5 → 0.25 (raster); geometry.electrodes[1].dc 5 → 6 (weights)",
    );
    expect(within(section).getByText(/^81 × 21 = 1,701 nodes at 0.25 mm, LU/)).toBeTruthy();
    // the Check table under the editor, by line
    const table = screen.getByRole("table", { name: "Check" });
    expect(table.querySelector('[data-check-row="Change"]')?.textContent).toContain("11geometry.mm_per_gu 0.5 → 0.25: Changing this re-solves the field");
    expect(apply.getAttribute("aria-disabled")).toBeNull();
    await user.click(apply);
    await waitFor(() => expect(requestsTo(mock, "deck.load_json")).toEqual([{ text: edited, loaded_from: "<toy_decks>/rz.json" }]));

    // a parse error: the chip and the gutter name its line; Apply stays off
    fireEvent.change(area, { target: { value: broken } });
    await waitFor(() => expect(within(section).getByText("Does not parse: line 63")).toBeTruthy(), SLOW);
    expect(section.querySelector("[data-json-bar]")?.textContent).toBe("The text does not parse: fix line 63");
    expect(apply.getAttribute("aria-disabled")).toBe("true");
    expect(apply.getAttribute("title")).toBe("the check must pass first");
    const gutter = document.querySelector(".deck-json-gutter") as HTMLElement;
    expect(Array.from(gutter.querySelectorAll(".mark-err")).map((d) => d.textContent)).toEqual(["63"]);
  });

  // deck.check of the text at the loaded deck's file (deck.changes' base), as
  // Apply sends it, so a deck whose meshes sit beside its file checks as it
  // loads; a deck with no file is checked without one
  it("checks the text at the loaded deck's file, the one Apply sends, and without one for a deck that has none", async () => {
    const edited = requestArgs("deck_check")["text"] as string;
    const base = (result("deck_changes")["base"] as { path: string }).path;
    const { user, mock } = await setup();
    await openLoad(user, "JSON");
    const area = screen.getByRole("textbox", { name: "Deck JSON, editable" }) as HTMLTextAreaElement;
    fireEvent.change(area, { target: { value: edited } });
    const section = screen.getByRole("region", { name: "I/O workspace" });
    await waitFor(() => expect(within(section).getByText("2 changes not applied")).toBeTruthy(), SLOW);
    const asked = requestsTo(mock, "deck.check") as Record<string, unknown>[];
    expect(asked.at(-1)).toEqual({ text: edited, loaded_from: base });
    expect(asked.every((a) => a["loaded_from"] === base)).toBe(true);
  });

  it("asks nothing until deck.changes says which file the deck is at", async () => {
    const base = (result("deck_changes")["base"] as { path: string }).path;
    const mock = createMockTransport();
    const answer = mock.command.bind(mock);
    let release: () => void = () => undefined;
    const held = new Promise<void>((r) => (release = r));
    // deck.changes is answered only once released
    mock.command = async (name, args) => {
      if (name === "deck.changes") await held;
      return answer(name, args);
    };
    const { user } = await setup({ mock });
    await openLoad(user, "JSON");
    await act(() => new Promise((r) => setTimeout(r, 700)));
    expect(requestsTo(mock, "deck.check")).toEqual([]);
    act(() => release());
    await waitFor(() => expect(requestsTo(mock, "deck.check").length).toBe(1), SLOW);
    expect((requestsTo(mock, "deck.check")[0] as Record<string, unknown>)["loaded_from"]).toBe(base);
  });

  it("a deck with no file: the check leaves loaded_from out", async () => {
    const edited = requestArgs("deck_check")["text"] as string;
    const { user, mock } = await setup({
      extra: [okFixture("deck.changes", {}, { ...result("deck_changes"), base: null }), okFixture("deck.check", { text: edited }, result("deck_check"))],
    });
    await openLoad(user, "JSON");
    const area = screen.getByRole("textbox", { name: "Deck JSON, editable" }) as HTMLTextAreaElement;
    fireEvent.change(area, { target: { value: edited } });
    const section = screen.getByRole("region", { name: "I/O workspace" });
    await waitFor(() => expect(within(section).getByText("2 changes not applied")).toBeTruthy(), SLOW);
    expect(requestsTo(mock, "deck.check").at(-1)).toEqual({ text: edited });
  });
});

// board R11 Deck files: Keep a copy in I/O › JSON (deck.save text) and the
// import picker drive.import_groups opens
describe("I/O › JSON's Keep a copy", () => {
  // deck.save's note on a deck text (engine SAVED_TEXT_NOTE)
  const note = "wrote the edited text, not the loaded deck: Apply JSON loads it";
  const changes = result("deck_changes") as { save_text_default: { folder: string; name: string } };

  it("both buttons wait for the check to pass; Save text opens the one save dialog on the text, which deck.save writes; the text is sent to this computer under its name", async () => {
    const edited = requestArgs("deck_check")["text"] as string;
    const broken = requestArgs("deck_check_parse")["text"] as string;
    const target = `${changes.save_text_default.folder}/${changes.save_text_default.name}`;
    const link = { $bytes: 10, $download: "/api/download/one-use-text", filename: changes.save_text_default.name, expires_s: 300 };
    const { user, mock } = await setup({
      extra: [
        okFixture("deck.save", { path: target, text: edited }, { path: target, n_bytes: 4321, notes: [note] }),
        okFixture("deck.save", { text: edited, filename: changes.save_text_default.name }, { data: link, filename: changes.save_text_default.name, n_bytes: 10, notes: [note] }),
      ],
    });
    await openLoad(user, "JSON");
    const area = screen.getByRole("textbox", { name: "Deck JSON, editable" }) as HTMLTextAreaElement;
    const section = screen.getByRole("region", { name: "I/O workspace" });
    const saveText = () => within(section).getByRole("button", { name: "Save text as a deck file…" });
    const download = () => within(section).getByRole("button", { name: "Download text to this computer" });
    // a text that does not parse: neither keeps a copy
    fireEvent.change(area, { target: { value: broken } });
    await waitFor(() => expect(within(section).getByText("Does not parse: line 63")).toBeTruthy(), SLOW);
    for (const b of [saveText(), download()]) {
      expect(b.getAttribute("aria-disabled")).toBe("true");
      expect(b.getAttribute("title")).toBe("the check must pass first");
    }
    // a text the check passes: Save text opens the dialog on it
    fireEvent.change(area, { target: { value: edited } });
    await waitFor(() => expect(within(section).getByText("2 changes not applied")).toBeTruthy(), SLOW);
    expect(saveText().getAttribute("aria-disabled")).toBeNull();
    await user.click(saveText());
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("heading").textContent).toBe("Save the JSON text");
    expect(dialog.querySelector("[data-save-intro]")?.textContent).toBe(
      "Writes the text of the Deck JSON tab as a deck file. The loaded deck is unchanged, and so is what I/O › Deck says it was loaded from.",
    );
    expect(dialog.textContent).toContain("deck.check passes the text: 2 changes against the loaded deck.");
    expect((within(dialog).getByRole("textbox", { name: "File name" }) as HTMLInputElement).value).toBe(changes.save_text_default.name);
    await user.click(within(dialog).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saved"));
    expect(requestsTo(mock, "deck.save")).toEqual([{ path: target, text: edited }]);
    expect(dialog.textContent).toContain(`Saved ${target} (4.32 kB). Recorded in History as deck.save. ${note}`);
    expect(dialog.textContent).not.toContain("counts as saved");
    await user.click(within(dialog).getByRole("button", { name: "Done" }));
    // the text sent to this computer: the same command with no path, under
    // deck.changes' name for the text, through the one-use link
    await user.click(download());
    await waitFor(() => expect(mock.requests.find((r) => r.path === "/api/download/one-use-text")?.body).toEqual({ filename: changes.save_text_default.name }));
    expect(requestsTo(mock, "deck.save").at(-1)).toEqual({ text: edited, filename: changes.save_text_default.name });
    expect(requestsTo(mock, "files.save_name").at(-1)).toEqual({ for_command: "deck.save", name: changes.save_text_default.name, text: edited });
  });
});

describe("the import picker (drive.import_groups)", () => {
  const listing = result("files_list")["files"] as { name: string; path: string; kind: string; loaded?: boolean; import_action?: { label: string; note: string; args: Record<string, unknown> } | null }[];
  const decks = listing.filter((f) => f.kind === "deck");
  const other = decks.find((f) => f.loaded !== true)!;
  const own = decks.find((f) => f.loaded === true)!;
  const summary = "Imported 2 RF groups (RFA, RFB) and 1 DC ladder (ladder) from 'toy r-z RF ring stack' (rz_rf.json); the loaded deck had no group to remove. 0 of 3 electrodes lost their group membership; their DC values are kept. Assign them in Drives › Electrodes (Undo brings the old groups back).";
  const ladder = "dc ladder 'ladder' has no member electrodes";

  async function openPicker(user: Awaited<ReturnType<typeof setup>>["user"]) {
    await user.click(workspaceTab("Drives"));
    await user.click(sectionButton("RF groups"));
    await user.click(within(screen.getByRole("toolbar", { name: "RF groups commands" })).getByRole("button", { name: "drive.import_groups" }));
    return screen.findByRole("dialog", { name: own.import_action!.label });
  }

  it("lists files.list's decks with the engine's action and notes; nothing is chosen until a row is; the import's summary shows under the RF groups table", async () => {
    const { user, mock, store } = await setup({
      extra: [okFixture("drive.import_groups", other.import_action!.args, { summary, refusals: [ladder] }, { ...recordedState, history_length: recordedState.history_length + 1 })],
    });
    const dialog = await openPicker(user);
    // the command's form is the picker: no Command form opened
    expect(store.getState().activeCommand).toBeNull();
    const rows = within(within(dialog).getByRole("listbox", { name: "Decks" })).getAllByRole("option");
    expect(rows.map((o) => o.getAttribute("data-file"))).toEqual(decks.map((d) => d.name));
    // the loaded deck's own row says what importing it does, before any choice
    expect(within(dialog).getByRole("option", { name: new RegExp(own.name) }).querySelector("[data-pick-note]")?.textContent).toBe(own.import_action!.note);
    const go = within(dialog).getByRole("button", { name: own.import_action!.label });
    expect(go.getAttribute("aria-disabled")).toBe("true");
    expect(go.getAttribute("title")).toBe("choose a deck first");
    expect(dialog.querySelector("[data-import-chosen]")?.textContent).toBe("Choose a deck");
    await user.click(within(dialog).getByRole("option", { name: new RegExp(other.name) }));
    expect(within(dialog).getByRole("option", { name: new RegExp(other.name) }).querySelector("[data-pick-note]")?.textContent).toBe(other.import_action!.note);
    expect(dialog.querySelector("[data-import-chosen]")?.textContent).toBe(other.name);
    await user.click(go);
    await waitFor(() => expect(requestsTo(mock, "drive.import_groups")).toEqual([other.import_action!.args]));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.querySelector("[data-import-summary]")).not.toBeNull());
    const box = document.querySelector("[data-import-summary]")!;
    expect(box.textContent).toContain(summary);
    expect(box.textContent).toContain(ladder);
  });

  it("a refusal shows under the list in the engine's words and the dialog stays open; I/O › Files keeps its own actions", async () => {
    const message = `drive.import_groups: deck 'toy r-z RF ring stack' in ${other.path} is refused: ['rf group RFA: frequency_hz must be > 0, got 0']`;
    const { user } = await setup({ extra: [refusal("drive.import_groups", other.import_action!.args, message)] });
    const dialog = await openPicker(user);
    await user.click(within(dialog).getByRole("option", { name: new RegExp(other.name) }));
    await user.click(within(dialog).getByRole("button", { name: own.import_action!.label }));
    await waitFor(() => expect(dialog.querySelector("[data-import-refused]")?.textContent).toBe(message));
    expect(screen.getByRole("dialog")).toBe(dialog);
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await openLoad(user, "Files");
    await user.click(await screen.findByRole("option", { name: new RegExp(other.name) }));
    const acts = within(screen.getByRole("group", { name: `Actions on ${other.name}` })).getAllByRole("button");
    expect(acts.map((b) => b.textContent)).toEqual(["Open deck", "Download to this computer"]);
  });
});

describe("Solve › Grid", () => {
  it("states the cost of a candidate pitch before Apply, which sends geometry.set_pitch", async () => {
    const sizing = result("geometry_sizing") as { now: unknown };
    const { user, mock } = await setup({
      extra: [
        okFixture("geometry.sizing", {}, { now: sizing.now, at: null, moved: [], changes: false }),
        okFixture("geometry.set_pitch", { pitch_mm: 0.25 }, { pitch_before_mm: 0.5, pitch_mm: 0.25, moved: [] }, { ...recordedState, history_length: recordedState.history_length + 1 }),
      ],
    });
    await user.click(workspaceTab("Solve"));
    await user.click(sectionButton("Grid"));
    const pitch = screen.getByRole("textbox", { name: "Grid pitch" }) as HTMLInputElement;
    expect(pitch.value).toBe("0.5");
    await waitFor(() => expect(document.querySelector('[data-sizing="now"]')?.textContent).toBe("Now 0.5 mm: 41 × 11 = 451 nodes (LU)."), SLOW);
    const apply = screen.getByRole("button", { name: "Apply" });
    expect(apply.getAttribute("aria-disabled")).toBe("true");
    await user.clear(pitch);
    await user.type(pitch, "0.25");
    await waitFor(
      () =>
        expect(document.querySelector("[data-grid-bar]")?.textContent).toBe(
          "0.5 → 0.25 mm: 41 × 11 → 81 × 21 = 1,701 nodes at 0.25 mm, LU, est. < 1 s, bases 0.00 GB. Apply changes the geometry: the solved field is dropped (the cache keeps the old one).",
        ),
      SLOW,
    );
    expect(requestsTo(mock, "geometry.sizing")).toContainEqual({ pitch_mm: 0.25 });
    await user.click(apply);
    await waitFor(() => expect(requestsTo(mock, "geometry.set_pitch")).toEqual([{ pitch_mm: 0.25 }]));
  });
});

async function openSaveDeck(user: Awaited<ReturnType<typeof setup>>["user"], item = "Save deck…") {
  await user.click(screen.getByRole("button", { name: /^File/ }));
  await user.click(within(screen.getByRole("menu", { name: "File" })).getByRole("menuitem", { name: new RegExp(`^${item}`) }));
  return screen.findByRole("dialog");
}

// files.folders' answer on the recorded toy folder for deck.save, in the
// engine's words (engine/commands/files.py: the folder row's check line and
// the files a save would replace, board R21)
const TOY = "<toy_decks>";
function toyFolders(files: string[]) {
  return {
    places: result("files_list")["folders"],
    for_command: "deck.save",
    kinds_text: ".json files",
    here: { path: TOY, label: TOY, place: TOY, crumbs: [{ label: TOY, path: TOY }], exists: true, writable: true, why: null, note: `${TOY}: the server can write here.`, up: null, up_why: `${TOY} is an allowed folder; nothing above it is listed` },
    folders: [],
    files,
    files_note: ".json files here (a save of the same name replaces one)",
    empty: null,
    left_out: 0,
    left_out_text: null,
    make_folder_why: null,
  };
}

describe("the save dialog", () => {
  it("ready, a file that exists, saving, saved with its path", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((r) => {
      release = r;
    });
    const ctx = await setup({
      extra: [
        okFixture("deck.save", { path: "<toy_decks>/rz.json" }, { path: "<toy_decks>/rz.json", n_bytes: 1234, notes: [] }),
        okFixture("files.folders", { directory: TOY, for_command: "deck.save" }, toyFolders(["rz.json", "rz_rf.json"])),
      ],
    });
    const send = ctx.mock.command.bind(ctx.mock);
    ctx.mock.command = async (name, args) => {
      if (name === "deck.save") await gate;
      return send(name, args);
    };
    const dialog = await openSaveDeck(ctx.user);
    expect(within(dialog).getByRole("heading").textContent).toBe("Save deck");
    expect((within(dialog).getByRole("textbox", { name: "File name" }) as HTMLInputElement).value).toBe("rz.json");
    await ctx.user.selectOptions(within(dialog).getByRole("combobox", { name: "Folder" }), "<toy_decks>");
    // the name files.save_name says deck.save writes (recorded)
    await waitFor(() => expect(dialog.querySelector("[data-writes]")?.textContent).toBe("<toy_decks>/rz.json"));
    // the engine's check line, and the file exists by files.folders' names
    await waitFor(() => expect(dialog.querySelector('[data-folder-check="ok"]')?.textContent).toBe("<toy_decks>: the server can write here."));
    expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("exists");
    expect(dialog.textContent).toContain("A file with this name exists");
    await ctx.user.click(within(dialog).getByRole("button", { name: "Save" }));
    expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saving");
    await act(async () => release());
    await waitFor(() => expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saved"));
    expect(dialog.textContent).toContain("Saved <toy_decks>/rz.json (1.23 kB). Recorded in History as deck.save; the deck now counts as saved.");
    await ctx.user.click(within(dialog).getByRole("button", { name: "Done" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("a typed folder outside the allowed folders is refused by the engine's check before Save; Download to this computer follows the one-use link", async () => {
    // board R21 Q2, Q3: Other folder holds a folder; files.folders checks it
    // once typing pauses, and Save waits with the engine's words
    const message = "files.folders: argument 'directory': <home>/Desktop is outside the allowed folders (<toy_decks>); the server's --allow-dir adds a folder";
    const link = { $bytes: 10, $download: "/api/download/one-use", filename: "rz.json", expires_s: 300 };
    const { user, mock } = await setup({
      extra: [refusal("files.folders", { directory: "<home>/Desktop", for_command: "deck.save" }, message), okFixture("deck.save", { filename: "rz.json" }, { data: link, filename: "rz.json", n_bytes: 10, notes: [] })],
    });
    const dialog = await openSaveDeck(user);
    await user.selectOptions(within(dialog).getByRole("combobox", { name: "Folder" }), "Other folder…");
    const save = within(dialog).getByRole("button", { name: "Save" });
    expect(save.getAttribute("title")).toBe("give a folder");
    await user.type(within(dialog).getByRole("textbox", { name: "Other folder" }), "<home>/Desktop");
    await waitFor(() => expect(dialog.querySelector('[data-folder-check="err"]')?.textContent).toBe(message), SLOW);
    expect(save.getAttribute("aria-disabled")).toBe("true");
    expect(save.getAttribute("title")).toBe(message);
    expect((within(dialog).getByRole("textbox", { name: "File name" }) as HTMLInputElement).disabled).toBe(false);
    await user.click(save);
    expect(requestsTo(mock, "deck.save")).toEqual([]);
    // the folder is Save's; the bytes sent to this computer take the File
    // name row's name, and the deck does not count as saved
    const send = await waitFor(() => {
      const b = within(dialog).getByRole("button", { name: "Download to this computer" });
      expect(b.getAttribute("aria-disabled")).toBeNull();
      return b;
    }, SLOW);
    await user.click(send);
    await waitFor(() => expect(mock.requests.find((r) => r.path === "/api/download/one-use")?.body).toEqual({ filename: "rz.json" }));
    expect(requestsTo(mock, "deck.save")).toEqual([{ filename: "rz.json" }]);
    await waitFor(() => expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("to-computer-handed"));
    expect(dialog.textContent).toContain("Recorded in History as deck.save, to this computer.");
    expect(dialog.textContent).not.toContain("counts as saved");
  });

  it("a read-only folder is listed, not offered, and reads the engine's label, which states why", async () => {
    // the recorded toy server has no read-only folder: the shipped examples'
    // row as deckfile.folders writes it (label and note apart)
    const listing = result("files_list");
    const why = "<repo>/examples is inside the shipped examples, which are read-only; write under another allowed folder";
    const examples = { path: "<repo>/examples", label: "examples", note: "read-only", role: "examples", read_only: true, exists: true, writable: false, why };
    const { user } = await setup({ extra: [okFixture("files.list", {}, { ...listing, folders: [...(listing["folders"] as unknown[]), examples] })] });
    const dialog = await openSaveDeck(user);
    const option = within(within(dialog).getByRole("combobox", { name: "Folder" })).getByRole("option", { name: "examples (read-only)" }) as HTMLOptionElement;
    expect(option.disabled).toBe(true);
    expect(option.value).toBe("<repo>/examples");
  });

  it("nothing to save: a field that is not solved", async () => {
    const state = { ...recordedState, pipeline: { ...recordedState.pipeline, solve: { status: "stale", reason: "the solved-field key changed" } } };
    const { user } = await setup({ mockOptions: { state } });
    const dialog = await openSaveDeck(user, "Save solved field…");
    expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("empty");
    expect(dialog.textContent).toContain("Nothing to save");
    expect(dialog.textContent).toContain("field.save needs the deck's solved field: the solve is stale (the solved-field key changed)");
    expect(within(dialog).getByRole("button", { name: "Save" }).getAttribute("aria-disabled")).toBe("true");
  });

  it("writes the engine's file name (its ending added), counts the seconds while saving, and states the size saved", async () => {
    // files.save_name as recorded: a run file name typed without its ending
    const typed = requestArgs("files_save_name_run")["name"] as string;
    const named = result("files_save_name_run")["name"] as string;
    expect(named).toBe(`${typed}.traj.npz`);
    const target = `${TOY}/${named}`;
    const active = recordedState.active as string;
    let release: () => void = () => undefined;
    const gate = new Promise<void>((r) => {
      release = r;
    });
    const ctx = await setup({ extra: [okFixture("run.save", { name: active, path: target }, { path: target, run: active, n_bytes: 52_300, written: [{ path: target, n_bytes: 52_300 }] })] });
    const send = ctx.mock.command.bind(ctx.mock);
    ctx.mock.command = async (name, args) => {
      if (name === "run.save") await gate;
      return send(name, args);
    };
    const dialog = await openSaveDeck(ctx.user, "Save run…");
    await ctx.user.selectOptions(within(dialog).getByRole("combobox", { name: "Folder" }), TOY);
    await ctx.user.type(within(dialog).getByRole("textbox", { name: "File name" }), typed);
    await waitFor(() => expect(dialog.querySelector("[data-writes]")?.textContent).toBe(target), SLOW);
    await ctx.user.click(within(dialog).getByRole("button", { name: "Save" }));
    // saving: plain seconds after "Saving…", hidden from the status region
    expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saving");
    expect(dialog.querySelector("progress")).toBeNull();
    const elapsed = dialog.querySelector("[data-save-elapsed]");
    expect(elapsed?.getAttribute("aria-hidden")).toBe("true");
    expect(elapsed?.textContent).toBe("0 s");
    await act(async () => release());
    await waitFor(() => expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saved"));
    // the engine's name is the one sent
    expect(requestsTo(ctx.mock, "run.save")).toEqual([{ name: active, path: target }]);
    expect(dialog.textContent).toContain(`Saved ${target} (52.3 kB). Recorded in History as run.save.`);
  });

  it("a save that writes more than one file names each with its size and the total; a name the engine refuses waits with its words", async () => {
    const field = `${TOY}/${fieldFile.name}`;
    const deck = `${TOY}/${specFile.name}`;
    const written = [
      { path: field, n_bytes: 3000 },
      { path: deck, n_bytes: 1200 },
    ];
    const ctx = await setup({ extra: [okFixture("field.save", { directory: TOY }, { path: field, deck, n_bytes: 4200, written, notes: [] })] });
    let dialog = await openSaveDeck(ctx.user, "Save solved field…");
    await ctx.user.selectOptions(within(dialog).getByRole("combobox", { name: "Folder" }), TOY);
    await ctx.user.click(within(dialog).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state")).toBe("saved"));
    expect(dialog.textContent).toContain(`Saved ${field} (3 kB) and 1 file beside it: ${specFile.name} (1.2 kB); 4.2 kB in all.`);
    await ctx.user.click(within(dialog).getByRole("button", { name: "Done" }));
    // a CSV export named as a trajectory file (recorded refusal)
    const typed = requestArgs("files_save_name_refused")["name"] as string;
    const problem = result("files_save_name_refused")["problem"] as string;
    dialog = await openSaveDeck(ctx.user, "Export run…");
    await ctx.user.type(within(dialog).getByRole("textbox", { name: "File name" }), typed);
    await waitFor(() => expect(dialog.querySelector("[data-name-check]")?.textContent).toBe(problem), SLOW);
    const save = within(dialog).getByRole("button", { name: "Save" });
    expect(save.getAttribute("aria-disabled")).toBe("true");
    expect(save.getAttribute("title")).toBe(problem);
    expect(dialog.querySelector("[data-writes]")?.textContent).toBe("");
  });
});

describe("File › Download instrument", () => {
  const openMenu = async (user: Awaited<ReturnType<typeof setup>>["user"]) => {
    await user.click(screen.getByRole("button", { name: /^File/ }));
    return screen.getByRole("menuitem", { name: /^Download instrument/ });
  };

  it("is disabled with its reason while no assembly is loaded, and sends nothing", async () => {
    const { user, mock } = await setup();
    const item = await openMenu(user);
    expect(item.getAttribute("aria-disabled")).toBe("true");
    expect(item.getAttribute("title")).toBe("no assembly is loaded: open one from I/O › Files");
    await user.click(item);
    expect(requestsTo(mock, "assembly.save")).toHaveLength(0);
  });

  it("with an assembly loaded, sends assembly.save's bytes to this computer under the instrument's file name, through the one-use link", async () => {
    const assembly = stateOf("assembly_load").assembly;
    expect(assembly).toBeTruthy();
    // the instrument's own file name (assembly.show), as files.save_name
    // answered for it (recorded)
    const named = result("files_save_name_instrument") as { name: string; local: { handed: string } };
    const link = { $bytes: 10, $download: "/api/download/one-use-asm", filename: named.name, expires_s: 300 };
    const { user, mock } = await setup({
      mockOptions: { state: { ...recordedState, assembly } },
      extra: [okFixture("assembly.save", { filename: named.name }, { data: link, filename: named.name, n_bytes: 10 })],
    });
    const item = await openMenu(user);
    expect(item.textContent).toContain("Download instrument to this computer");
    await waitFor(() => expect(item.getAttribute("aria-disabled")).toBeNull());
    await user.click(item);
    await waitFor(() => expect(requestsTo(mock, "assembly.save")).toEqual([{ filename: named.name }]));
    await waitFor(() => expect(mock.requests.find((r) => r.path === "/api/download/one-use-asm")?.body).toEqual({ filename: named.name }));
    // the outcome beside the File button, History's words included
    await waitFor(() => expect(document.querySelector('[data-to-computer="handed"]')?.textContent).toContain("Recorded in History as assembly.save, to this computer."));
  });
});

describe("File › Revert to the launch deck and Fly › Flight", () => {
  it("asks first, naming the runs it drops; refuses when the session started with no deck", async () => {
    const launch = { name: "toy r-z lens", loaded_from: "<toy_decks>/rz.json" };
    const runs = recordedState.runs;
    const { user, mock } = await setup({ mockOptions: { state: { ...recordedState, launch } }, extra: [okFixture("session.revert_launch", {}, { name: "toy r-z lens", runs_dropped: runs })] });
    await user.click(screen.getByRole("button", { name: /^File/ }));
    await user.click(screen.getByRole("menuitem", { name: /^Revert to the launch deck/ }));
    const confirm = await screen.findByRole("alertdialog", { name: "Revert to the launch deck?" });
    expect(confirm.querySelector("[data-revert-runs]")?.textContent).toContain(runs.join(", "));
    expect(requestsTo(mock, "session.revert_launch")).toHaveLength(0);
    await user.click(within(confirm).getByRole("button", { name: /^Revert/ }));
    await waitFor(() => expect(requestsTo(mock, "session.revert_launch")).toEqual([{}]));
  });

  it("is disabled with its reason when the session started with no deck; Clear stored runs goes with each Fly", async () => {
    const { user, mock } = await setup();
    await user.click(screen.getByRole("button", { name: /^File/ }));
    const item = screen.getByRole("menuitem", { name: /^Revert to the launch deck/ });
    expect(item.getAttribute("aria-disabled")).toBe("true");
    expect(item.getAttribute("title")).toBe("this session started with no deck, so there is none to go back to");
    await user.keyboard("{Escape}");
    await user.click(workspaceTab("Fly"));
    await user.click(sectionButton("Flight"));
    await user.click(screen.getByRole("checkbox", { name: "Clear stored runs" }));
    await user.click(screen.getByRole("button", { name: "Fly the ions" }));
    await waitFor(() => expect(requestsTo(mock, "fly.run")).toEqual([{ replace_runs: true }]));
  });
});
