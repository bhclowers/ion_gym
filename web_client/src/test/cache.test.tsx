// The field-cache dialog: the rows cache.list gives, sorted, filtered and
// selected; Remove names the entries and asks, then submits one
// cache.remove job with their keys (Clear all: one cache.clear job); the
// job's progress, Stop and outcome show in the footer and the list is read
// again after; Export's count and refusals show there too; nothing takes
// the user's workspace or pane (CHARTER_ui 2a, housekeeping dialogs).

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { edited, einzelState, okFixture, requestsTo, setup, workspaceTab } from "./helpers";

// A purge job (cache.remove, cache.clear) as the server answers it:
// submitted running; its job_end done with the result given (the engine's
// words in its note).
function purgeFixture(name: string, args: Record<string, unknown>, result: Record<string, unknown>): Fixture {
  const job = { name, stop_reason: null, error: null };
  return {
    request: { method: "POST", path: "/api/job", body: { name, args } },
    response: { ok: true, command: name, job: { ...job, status: "running" } },
    final: { ok: true, command: name, job: { ...job, status: "done", progress: {}, result }, state: edited(einzelState) },
  };
}

const recorded = (recordedFixtures["cache_list"]?.response as { result: { entries: Record<string, unknown>[] } }).result;
const toy = recorded.entries[0] as Record<string, unknown>;
// the toy field's key as recorded: it moves whenever the solve code does
// (physics.solve_code), so it is read, never written here
const toyKey = toy.key as string;
const second = {
  ...toy,
  key: "ab3bfd59aa00ff11",
  deck: "Ion Funnel (r-z)",
  produced_by: ["Ion Funnel (r-z)"],
  shape: [781, 193],
  pitch_mm: 0.05,
  n_electrodes: 19,
  bytes: 23100000,
  created: "2025-11-22T22:02:00-08:00",
  modified: "2025-11-23T00:00:00-08:00",
};
// Listed oldest first, so showing the recorded (newer) entry first is the
// dialog's own sort, not the listing's order. (The recorder dates its entry
// at its fixed file time, 2025-11-23 12:13:20 UTC.)
const listing = { ...recorded, entries: [second, toy], total_bytes: 23117527 };

async function openDialog(extra: Fixture[]) {
  const ctx = await setup({ extra });
  await ctx.user.click(workspaceTab("Solve"));
  await ctx.user.click(screen.getByRole("button", { name: "Field cache…" }));
  const dialog = await screen.findByRole("dialog", { name: "Field cache" });
  return { ...ctx, dialog };
}

async function openCache(extra: Fixture[] = [okFixture("cache.list", {}, listing)]) {
  const ctx = await openDialog(extra);
  const table = await within(ctx.dialog).findByRole("table", { name: "Cache entries" });
  return { ...ctx, table };
}

const keysShown = (table: HTMLElement) => Array.from(table.querySelectorAll("tbody tr[data-cache-key]")).map((r) => r.getAttribute("data-cache-key"));

describe("the field-cache dialog", () => {
  it("lists each solved field with its deck, grid, electrodes, size, created date and key, newest first", async () => {
    const { dialog, table } = await openCache();
    expect(dialog.textContent).toContain("2 solved fields · 23.1 MB on disk");
    expect(within(table).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["", "Produced by", "Grid", "Electrodes", "Size", "Created ▾", "Key"]);
    expect(keysShown(table)).toEqual([toyKey, "ab3bfd59aa00ff11"]);
    const row = table.querySelector(`[data-cache-key="${toyKey}"]`) as HTMLElement;
    const cells = Array.from(row.querySelectorAll("th, td")).map((c) => c.textContent);
    expect(cells.slice(1, 5)).toEqual(["toy r-z lens", "41 × 11 · 0.5 mm", "3", "17.5 kB"]);
    expect(cells[6]).toBe(toyKey);
    expect(within(table).getByRole("columnheader", { name: /Created/ }).getAttribute("aria-sort")).toBe("descending");
  });

  it("sorts by size and filters by deck or grid", async () => {
    const { user, dialog, table } = await openCache();
    await user.click(within(table).getByRole("button", { name: "Size" }));
    expect(within(table).getByRole("columnheader", { name: /Size/ }).getAttribute("aria-sort")).toBe("descending");
    expect(keysShown(table)).toEqual(["ab3bfd59aa00ff11", toyKey]);
    await user.type(within(dialog).getByRole("searchbox", { name: "Find" }), "781");
    expect(keysShown(table)).toEqual(["ab3bfd59aa00ff11"]);
  });

  it("Remove names the chosen entries and asks; confirming submits one cache.remove job with their keys, shows its progress, Stop and outcome in the footer, reads the list again, and leaves the pane where it was", async () => {
    const keys = { keys: ["ab3bfd59aa00ff11"] };
    const { user, mock, store, dialog, table } = await openCache([
      okFixture("cache.list", {}, listing),
      purgeFixture("cache.remove", keys, { disk_entries: 1, bytes_freed: 23100000, note: "Removed 1 of 1 entry; 23.1 MB freed." }),
    ]);
    const remove = within(dialog).getByRole("button", { name: "Remove 0 entries…" });
    expect(remove.getAttribute("aria-disabled")).toBe("true");
    await user.click(within(table).getByRole("checkbox", { name: "Select Ion Funnel (r-z)" }));
    expect(dialog.textContent).toContain("1 selected · 23.1 MB");
    await user.click(within(dialog).getByRole("button", { name: "Remove 1 entry…" }));
    const confirm = within(dialog).getByRole("alertdialog", { name: "Confirm the removal" });
    expect(confirm.textContent).toContain("Remove 1 cache entry? This can't be undone");
    expect(confirm.textContent).toContain("Ion Funnel (r-z) ab3bfd59aa00ff11");
    const listsBefore = requestsTo(mock, "cache.list").length;
    const before = { workspace: store.getState().workspace, paneTab: store.getState().paneTab };
    await user.click(within(confirm).getByRole("button", { name: "Remove 1 entry" }));
    await waitFor(() => expect(requestsTo(mock, "cache.remove")).toEqual([keys]));
    // the engine's progress note, with the app's job readout and Stop
    act(() => mock.push({ event: "job", data: { name: "cache.remove", status: "running", progress: { done: 0, total: 1, note: "Removed 0 of 1 entry; 0 B freed" } } }));
    const status = within(dialog).getAllByRole("status")[0] as HTMLElement;
    expect(status.textContent).toBe("Removed 0 of 1 entry; 0 B freed");
    expect(within(dialog).getByRole("progressbar", { name: "cache.remove progress" })).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Stop" })).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Clear all…" }).getAttribute("title")).toBe("a job is running (cache.remove)");
    act(() => mock.finishJob());
    await waitFor(() => expect(status.textContent).toBe("Removed 1 of 1 entry; 23.1 MB freed."));
    await waitFor(() => expect(requestsTo(mock, "cache.list").length).toBe(listsBefore + 1));
    expect(within(dialog).queryByRole("button", { name: "Stop" })).toBeNull();
    expect({ workspace: store.getState().workspace, paneTab: store.getState().paneTab }).toEqual(before);
    expect(screen.queryByRole("alertdialog", { name: /Run cache.remove/ })).toBeNull();
  });

  it("Clear all asks, then submits one cache.clear job; Stop in the footer stops it and the list is read again", async () => {
    const { user, mock, dialog } = await openCache([okFixture("cache.list", {}, listing), purgeFixture("cache.clear", {}, { note: "unused" })]);
    await user.click(within(dialog).getByRole("button", { name: "Clear all…" }));
    const confirm = within(dialog).getByRole("alertdialog", { name: "Confirm clearing the cache" });
    expect(confirm.textContent).toContain("Clear the whole field cache (2 entries, 23.1 MB)");
    const listsBefore = requestsTo(mock, "cache.list").length;
    await user.click(within(confirm).getByRole("button", { name: "Clear the cache" }));
    await waitFor(() => expect(requestsTo(mock, "cache.clear")).toEqual([{}]));
    await user.click(await within(dialog).findByRole("button", { name: "Stop" }));
    await waitFor(() => expect(mock.requests.some((r) => r.path === "/api/job/stop")).toBe(true));
    await waitFor(() => expect((within(dialog).getAllByRole("status")[0] as HTMLElement).textContent).toBe("cache.clear stopped"));
    await waitFor(() => expect(requestsTo(mock, "cache.list").length).toBe(listsBefore + 1));
  });

  it("Export sends one cache.export per entry and shows the outcome in the footer, each refusal in the engine's words; the workspace, the pane and the result tabs stay as they were", async () => {
    const folder = "<toy_decks>";
    const message = "cache.export: <toy_decks>/ab3bfd59aa00ff11 exists";
    const { user, mock, store, dialog, table } = await openCache([
      okFixture("cache.list", {}, listing),
      okFixture("cache.export", { key: toyKey, out_dir: folder }, { path: `${folder}/${toyKey}.npz`, deck: "toy r-z lens" }),
      {
        request: { method: "POST", path: "/api/command", body: { name: "cache.export", args: { key: "ab3bfd59aa00ff11", out_dir: folder } } },
        response: { ok: false, kind: "refused", command: "cache.export", message },
      },
    ]);
    act(() => store.getState().setPaneTab("stats"));
    const before = { workspace: store.getState().workspace, paneTab: store.getState().paneTab };
    await user.click(within(table).getByRole("checkbox", { name: "Select all shown" }));
    await user.click(within(dialog).getByRole("button", { name: "Export selected…" }));
    await user.click(within(dialog).getByRole("button", { name: "Export 2 entries" }));
    const status = within(dialog).getAllByRole("status")[0] as HTMLElement;
    await waitFor(() => expect(status.textContent).toBe(`Exported 1 of 2 entries to ${folder}. Recorded in History as cache.export. Refused: ab3bfd59aa00ff11: ${message}`));
    expect(requestsTo(mock, "cache.export")).toHaveLength(2);
    expect({ workspace: store.getState().workspace, paneTab: store.getState().paneTab }).toEqual(before);
    expect(store.getState().results.result).toBeUndefined();
    expect(screen.queryByRole("alertdialog", { name: /cache.export/ })).toBeNull();
  });

  it("a purge refused at submission says so in the footer, in the engine's words, with no error dialog", async () => {
    const message = "cache.clear: fly.run is already running";
    const { user, store, dialog } = await openCache([
      okFixture("cache.list", {}, listing),
      { request: { method: "POST", path: "/api/job", body: { name: "cache.clear", args: {} } }, response: { ok: false, kind: "refused", command: "cache.clear", message } },
    ]);
    const before = { workspace: store.getState().workspace, paneTab: store.getState().paneTab };
    await user.click(within(dialog).getByRole("button", { name: "Clear all…" }));
    await user.click(within(dialog).getByRole("button", { name: "Clear the cache" }));
    await waitFor(() => expect((within(dialog).getAllByRole("status")[0] as HTMLElement).textContent).toBe(`cache.clear refused: ${message}`));
    expect({ workspace: store.getState().workspace, paneTab: store.getState().paneTab }).toEqual(before);
    expect(screen.queryByRole("alertdialog", { name: /cache.clear/ })).toBeNull();
  });

  it("send, every dialog's path, leaves the pane and the result tabs as they were; run, an inspector's, opens its answer in Result", async () => {
    const args = { key: "ab3bfd59aa00ff11", out_dir: "/exports" };
    const { store } = await setup({ extra: [okFixture("cache.export", args, { path: "/exports/x.npz", deck: null })] });
    expect(store.getState().paneTab).toBe("view");
    await act(() => store.getState().send("cache.export", args));
    expect(store.getState().results.result).toBeUndefined();
    expect(store.getState().paneTab).toBe("view");
    await act(() => store.getState().run("cache.export", args));
    expect(store.getState().results.result?.command).toBe("cache.export");
    expect(store.getState().paneTab).toBe("result");
  });

  it("an empty cache says so", async () => {
    const { dialog } = await openDialog([okFixture("cache.list", {}, { ...listing, entries: [], total_bytes: 0 })]);
    expect(await within(dialog).findByText("The cache is empty. Solving a deck stores its field here.")).toBeTruthy();
  });

  it("a listing the engine refuses shows its reason in the dialog", async () => {
    const message = "cache.list: the cache root <cache> cannot be read";
    const { dialog } = await openDialog([
      { request: { method: "POST", path: "/api/command", body: { name: "cache.list", args: {} } }, response: { ok: false, kind: "refused", command: "cache.list", message } },
    ]);
    expect((await within(dialog).findByRole("alert")).textContent).toBe(`The cache could not be listed: ${message}`);
  });
});
