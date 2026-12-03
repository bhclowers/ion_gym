// Save to this computer in the one save dialog, on the mock
// transport with the recorded toy-lens fixtures: the button and the line
// follow the feature the browser has (the system's Save dialog, found by
// showSaveFilePicker in a secure context), never its name; a cancel in the
// system's dialog sends nothing and says nothing; the bytes are counted as
// they are written into the chosen file, the count shown at most four times
// a second; a write the computer refuses is said in the engine's words
// around the browser's own, and the file is never closed half written.
// jsdom has no system Save dialog: each test that needs one gives the
// window a stand-in, and every word asserted is the engine's recorded text.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { MockTransport } from "../protocol/mockTransport";
import { okFixture, requestsTo, setup } from "./helpers";

interface Local {
  sends: string;
  description: string;
  ending: string;
  media_type: string;
  picker_id: string;
  with_picker: string;
  without_picker: string;
  saved: string;
  saved_text: string;
  refused_head: string;
  refused_lead: string;
  refused_tail: string;
}

// files.save_name for the lens's default deck name, as recorded
const named = (recordedFixtures["files_save_name_deck"]?.response as { result: { name: string; local: Local } }).result;
const local = named.local;
const SLOW = { timeout: 3000 };
const link = { $bytes: 3500, $download: "/api/download/one-use-r26", filename: named.name, expires_s: 300 };
const sent = okFixture("deck.save", { filename: named.name }, { data: link, filename: named.name, n_bytes: 3500, notes: [] });

// a stand-in for the browser's showSaveFilePicker, in a secure context
function givePicker(picker: unknown, secure = true) {
  Object.defineProperty(window, "showSaveFilePicker", { value: picker, configurable: true, writable: true });
  Object.defineProperty(window, "isSecureContext", { value: secure, configurable: true });
}

afterEach(() => {
  delete (window as unknown as { showSaveFilePicker?: unknown }).showSaveFilePicker;
  Object.defineProperty(window, "isSecureContext", { value: false, configurable: true });
});

async function openSaveDeck() {
  const ctx = await setup({ extra: [sent] });
  await ctx.user.click(screen.getByRole("button", { name: /^File/ }));
  await ctx.user.click(within(screen.getByRole("menu", { name: "File" })).getByRole("menuitem", { name: /^Save deck…/ }));
  const dialog = await screen.findByRole("dialog");
  return { ...ctx, dialog, mock: ctx.mock as MockTransport };
}

// the second action, once the engine's name for the file has answered
async function toComputerButton(dialog: HTMLElement, name: string) {
  return waitFor(() => {
    const b = within(dialog).getByRole("button", { name });
    expect(b.getAttribute("aria-disabled")).toBeNull();
    return b;
  }, SLOW);
}

const state = (dialog: HTMLElement) => dialog.querySelector("[data-save-state]")?.getAttribute("data-save-state") ?? null;

describe("Save to this computer: the feature, not the browser", () => {
  it("without the system's Save dialog: Download to this computer, no ellipsis, and the engine's line for a browser download", async () => {
    // the function alone is not enough: outside a secure context the page
    // may not open it
    givePicker(vi.fn(), false);
    const { dialog } = await openSaveDeck();
    await toComputerButton(dialog, "Download to this computer");
    expect(within(dialog).queryByRole("button", { name: "Save to this computer…" })).toBeNull();
    expect(dialog.querySelector("[data-to-computer-line]")?.textContent).toBe(`Download to this computer${local.without_picker}`);
    // Save stays the primary action, into the folder; its note says so
    expect(within(dialog).getByRole("button", { name: "Save" }).className).toContain("btn-primary");
    expect(dialog.textContent).toContain("Save writes into the folder above, where I/O › Files finds it.");
  });

  it("with it: Save to this computer…, and the engine's line naming the file the system's dialog opens with", async () => {
    givePicker(vi.fn());
    const { dialog } = await openSaveDeck();
    await toComputerButton(dialog, "Save to this computer…");
    expect(dialog.querySelector("[data-to-computer-line]")?.textContent).toBe(`Save to this computer…${local.with_picker}`);
    expect(local.with_picker).toContain(named.name);
  });
});

describe("Save to this computer: the transfer", () => {
  it("a cancel in the system's Save dialog sends nothing, says nothing, and puts the focus back on the button", async () => {
    const picker = vi.fn(async () => {
      throw new DOMException("The user aborted a request.", "AbortError");
    });
    givePicker(picker);
    const { dialog, mock, user } = await openSaveDeck();
    const button = await toComputerButton(dialog, "Save to this computer…");
    await user.click(button);
    await waitFor(() => expect(picker).toHaveBeenCalledTimes(1));
    // the system's dialog was opened with the engine's name and type filter
    expect(picker).toHaveBeenCalledWith({ suggestedName: local.sends, types: [{ description: local.description, accept: { [local.media_type]: [local.ending] } }], id: local.picker_id, startIn: "downloads" });
    await waitFor(() => expect(document.activeElement).toBe(within(dialog).getByRole("button", { name: "Save to this computer…" })));
    expect(requestsTo(mock, "deck.save")).toEqual([]);
    expect(state(dialog)).toBeNull();
    expect(screen.getByRole("dialog")).toBe(dialog);
  });

  it("counts the bytes written into the chosen file (the count at most four times a second), holds Escape, and ends saved with the name kept and History's words", async () => {
    let release: () => void = () => undefined;
    const held = new Promise<void>((r) => {
      release = r;
    });
    const writes: number[] = [];
    const file = {
      write: vi.fn(async (d: Uint8Array) => {
        writes.push(d.byteLength);
        if (writes.length === 1) await held;
      }),
      close: vi.fn(async () => undefined),
      abort: vi.fn(async () => undefined),
    };
    givePicker(vi.fn(async () => ({ name: "kept.json", createWritable: async () => file })));
    const { dialog, mock, user } = await openSaveDeck();
    mock.downloadChunks.set(link.$download, [new Uint8Array(1000), new Uint8Array(2000), new Uint8Array(500)]);
    await user.click(await toComputerButton(dialog, "Save to this computer…"));
    // the system's dialog first, then the command with the File name row's
    // name, then the link fetched by the client
    await waitFor(() => expect(state(dialog)).toBe("to-computer-saving"), SLOW);
    expect(requestsTo(mock, "deck.save")).toEqual([{ filename: named.name }]);
    expect(mock.requests.find((r) => r.path === link.$download)?.body).toEqual({ fetched: true });
    // the first chunk is being written: the count shown is the one at the
    // start (a quarter second has not passed), hidden from the status region
    const count = dialog.querySelector("[data-to-computer-count]");
    expect(count?.textContent).toBe("0 B of 3.5 kB");
    expect(count?.getAttribute("aria-hidden")).toBe("true");
    expect(dialog.querySelector("[data-to-computer-bar]")?.getAttribute("aria-hidden")).toBe("true");
    // Stop has the focus; Escape does not close the dialog while bytes go
    expect(document.activeElement?.textContent).toBe("Stop");
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.getByRole("dialog")).toBe(dialog);
    await act(async () => release());
    await waitFor(() => expect(state(dialog)).toBe("to-computer-saved"), SLOW);
    expect(writes).toEqual([1000, 2000, 500]);
    expect(file.close).toHaveBeenCalledTimes(1);
    expect(file.abort).not.toHaveBeenCalled();
    expect(dialog.textContent).toContain(`${local.saved}kept.json (3.5 kB), ${local.saved_text} Recorded in History as deck.save, to this computer.`);
    // no folder is known: no Copy path or Show in Files; Done has the focus
    expect(within(dialog).queryByRole("button", { name: "Show in Files" })).toBeNull();
    expect(document.activeElement?.textContent).toBe("Done");
  });

  it("a write the computer refuses: the engine's words around the browser's own, the write aborted, the form as it was", async () => {
    const browser = "The request is not allowed by the user agent or the platform in the current context.";
    const file = {
      write: vi.fn(async () => {
        throw new DOMException(browser, "NotAllowedError");
      }),
      close: vi.fn(async () => undefined),
      abort: vi.fn(async () => undefined),
    };
    givePicker(vi.fn(async () => ({ name: "kept.json", createWritable: async () => file })));
    const { dialog, mock, user } = await openSaveDeck();
    mock.downloadChunks.set(link.$download, [new Uint8Array(1000)]);
    await user.click(await toComputerButton(dialog, "Save to this computer…"));
    await waitFor(() => expect(state(dialog)).toBe("to-computer-refused"), SLOW);
    expect(dialog.querySelector("[data-save-state] [role=status]")?.textContent).toBe(`${local.refused_head}${local.refused_lead} “${browser}” ${local.refused_tail}`);
    expect(file.abort).toHaveBeenCalledTimes(1);
    expect(file.close).not.toHaveBeenCalled();
    // the form stays: both actions are there to try again
    await toComputerButton(dialog, "Save to this computer…");
    expect(within(dialog).getByRole("button", { name: "Save" })).toBeTruthy();
  });
});
