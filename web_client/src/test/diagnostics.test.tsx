// Diagnostics (board R7 Diagnostics): the Activity panel's header (build
// log, memory log, Source filter, Copy diagnostics), its empty and
// disconnected states, the memory reading in the status bar, the report
// dialog, and the error dialog's traceback and Copy diagnostics. Recorded
// fixtures (the toy decks) plus the states each test states by hand.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import { TransportError } from "../protocol/transport";
import type { EngineState, MemoryReading } from "../protocol/types";
import { LOG_SHOWN, offlineReport, type OfflineInput } from "../state/diagnostics";
import { chooseAppMenu, einzelState, okFixture, requestsTo, setup } from "./helpers";

const REPORT = "ion_gym diagnostics · <date> (session.diagnostics)\ndeck: toy r-z lens\n\nerrors: none in this session";

const reading = (patch: Partial<MemoryReading> = {}): MemoryReading => ({
  rss_mb: 2741.2,
  label: "footprint",
  at: "14:03:30",
  fallback: false,
  text: "2,741 MB",
  note: "Server memory (footprint) at 14:03:30, from the memory log",
  ...patch,
});

function memoryOn(memory: MemoryReading): EngineState {
  return { ...einzelState, options: { build_log: "quiet", memory_log: "on", memory_log_every_s: 30 }, memory };
}

async function openActivity(user: { click: (el: Element) => Promise<void> }) {
  await chooseAppMenu(user, "Activity");
  return screen.findByRole("complementary", { name: "Activity" });
}

const settings = (panel: HTMLElement) => within(panel).getByRole("group", { name: "Diagnostics settings" });

describe("the Activity panel's diagnostics header", () => {
  it("shows the build log Quiet by default with the engine's names and help, and sends Verbose as a session setting", async () => {
    const { user, mock } = await setup();
    const panel = await openActivity(user);
    const group = within(settings(panel)).getByRole("radiogroup", { name: "Build log" });
    const radios = within(group).getAllByRole("radio");
    expect(radios.map((r) => [r.textContent, r.getAttribute("aria-checked")])).toEqual([
      ["Quiet", "true"],
      ["Verbose", "false"],
    ]);
    const help = within(settings(panel)).getByRole("button", { name: "Help: Build log" });
    expect(document.getElementById(help.getAttribute("aria-describedby") ?? "")?.textContent).toMatch(/not recorded in History/);
    await user.click(within(group).getByRole("radio", { name: "Verbose" }));
    expect(requestsTo(mock, "session.set_options")).toEqual([{ build_log: "verbose" }]);
    await waitFor(() => expect(within(group).getByRole("radio", { name: "Verbose" }).getAttribute("aria-checked")).toBe("true"));
    // the engine's feedback goes to the status bar, and nothing is recorded
    expect(document.querySelector(".status-outcome")?.textContent).toMatch(/session\.set_options.*ok.*Build log verbose/);
    expect(mock.requests.filter((r) => r.path === "/api/script")).toHaveLength(1);
  });

  it("shows the memory log off, then on with its interval and the latest reading beside the connection", async () => {
    const off = await setup();
    const offPanel = await openActivity(off.user);
    const sw = within(settings(offPanel)).getByRole("switch", { name: "Memory log" });
    expect(sw.getAttribute("aria-checked")).toBe("false");
    expect(within(settings(offPanel)).getByText("off")).toBeTruthy();
    expect(document.querySelector("[data-memory]")).toBeNull();
    off.view.unmount();

    const on = await setup({ mockOptions: { state: memoryOn(reading()) } });
    const panel = await openActivity(on.user);
    expect(within(settings(panel)).getByRole("switch", { name: "Memory log" }).getAttribute("aria-checked")).toBe("true");
    expect(within(settings(panel)).getByText("on · every 30 s")).toBeTruthy();
    const conn = document.querySelector("[data-connection]") as HTMLElement;
    expect(conn.textContent).toContain("· 2,741 MB");
    expect(conn.title).toBe("Server memory (footprint) at 14:03:30, from the memory log");
  });

  it("shows the engine's fallback words when the memory reading falls back", async () => {
    const fallback = reading({ label: "rss", fallback: true, text: "2,741 MB (rss)", note: "Server memory (rss) at 14:03:30, from the memory log; macOS phys_footprint could not be read" });
    await setup({ mockOptions: { state: memoryOn(fallback) } });
    const conn = document.querySelector("[data-connection]") as HTMLElement;
    expect(conn.querySelector("[data-memory]")?.getAttribute("data-memory")).toBe("rss");
    expect(conn.textContent).toContain("· 2,741 MB (rss)");
    expect(conn.title).toMatch(/phys_footprint could not be read/);
  });

  it("filters by source, says when nothing is there yet, and why a filter shows nothing", async () => {
    const { user, mock } = await setup();
    const panel = await openActivity(user);
    expect(within(panel).getByText(/^Nothing yet\. Lines arrive as commands run/)).toBeTruthy();
    act(() => mock.replayRecordedEvents());
    const sources = within(panel).getByRole("radiogroup", { name: "Source" });
    // the recorded mid-flight event names its live run, whose paths the mock
    // has no answer for (the client notes the read failed); the recorded
    // flight ends done, so the client's stats line follows it
    await waitFor(() =>
      expect(within(sources).getAllByRole("radio").map((r) => r.textContent)).toEqual(["all", "engine (2)", "build (1)", "memory (1)", "server (1)", "client (2)"]),
    );
    await user.click(within(sources).getByRole("radio", { name: "build (1)" }));
    const lines = within(panel).getAllByRole("listitem");
    expect(lines.map((l) => l.getAttribute("data-source"))).toEqual(["build"]);
    expect(lines[0]?.querySelector(".activity-mono")?.textContent).toBe("basis 2 (centre): solved");
    await user.selectOptions(within(panel).getByLabelText("Level"), "warning");
    expect(within(panel).getByText("No warning build lines. Choose another source.")).toBeTruthy();
  });

  it("says the memory log is off when the memory source is empty", async () => {
    const { user, mock } = await setup();
    const panel = await openActivity(user);
    act(() => mock.push({ event: "log", data: { text: "fly.run: done", level: "info", source: "server" } }));
    await user.click(within(within(panel).getByRole("radiogroup", { name: "Source" })).getByRole("radio", { name: "memory (0)" }));
    expect(within(panel).getByText("No memory lines. The memory log is off; switch it on above.")).toBeTruthy();
  });
});

describe("Copy diagnostics", () => {
  it("opens the engine's report before it is copied, copies it, and closes", async () => {
    const { user, mock } = await setup({ extra: [okFixture("session.diagnostics", {}, { text: REPORT, data: {} })] });
    const panel = await openActivity(user);
    await user.click(within(panel).getByRole("button", { name: "Copy diagnostics" }));
    expect(requestsTo(mock, "session.diagnostics")).toEqual([{}]);
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(within(dialog).getByLabelText("Diagnostics text").textContent).toBe(REPORT);
    await user.click(within(dialog).getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(within(dialog).getByRole("status").textContent).toMatch(/^Copied 4 lines \(0\.1 KB\)\.$/));
    expect(await navigator.clipboard.readText()).toBe(REPORT);
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog", { name: "Copy diagnostics" })).toBeNull();
  });

  it("gives this client's own record when the server does not answer while the connection still reads open, and the server's words when it answers with an HTTP error", async () => {
    const { store, user, mock } = await setup();
    expect(store.getState().connection).not.toBe("closed");
    vi.spyOn(mock, "command")
      .mockRejectedValueOnce(new TransportError("no answer from the server for /api/command: TypeError: Failed to fetch", null))
      .mockRejectedValueOnce(new TransportError("/api/command: HTTP 500: Internal Server Error", 500));
    const panel = await openActivity(user);
    await user.click(within(panel).getByRole("button", { name: "Copy diagnostics" }));
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect((await within(dialog).findByRole("note")).textContent).toBe("The engine cannot be asked (not connected): this is what this client holds.");
    const text = within(dialog).getByLabelText("Diagnostics text").textContent ?? "";
    expect(text).toMatch(/^ion_gym diagnostics · .* \(this client's own record: session\.diagnostics could not be asked, not connected\)/);
    expect(text).toContain("  Failed: session.diagnostics (TransportError) [transport]\n  no answer from the server for /api/command: TypeError: Failed to fetch");
    expect(within(dialog).getByRole("button", { name: "Copy" }).getAttribute("aria-disabled")).toBeNull();
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    await user.click(within(panel).getByRole("button", { name: "Copy diagnostics" }));
    const again = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(await within(again).findByText(/^The report could not be read: \/api\/command: HTTP 500/)).toBeTruthy();
    expect(within(again).queryByRole("note")).toBeNull();
  });

  it("shows the engine's refusal in the dialog when the report cannot be read", async () => {
    const { user } = await setup();
    const panel = await openActivity(user);
    await user.click(within(panel).getByRole("button", { name: "Copy diagnostics" }));
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(await within(dialog).findByText(/^The report could not be read: no recorded fixture for POST \/api\/command session\.diagnostics/)).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Copy" }).getAttribute("aria-disabled")).toBe("true");
  });
});

describe("the error dialog", () => {
  it("shows the engine's short traceback and opens Copy diagnostics in place of the error-only Copy", async () => {
    const failure = recordedFixtures["failure_missing_field_file"];
    const args = (failure?.request.body?.args ?? {}) as Record<string, unknown>;
    const { store, user, mock } = await setup({ extra: [okFixture("session.diagnostics", {}, { text: REPORT, data: {} })] });
    await act(() => store.getState().run("field.load", args));
    const alert = await screen.findByRole("alertdialog", { name: "Failed: field.load" });
    const details = alert.querySelector("details.error-traceback") as HTMLDetailsElement;
    expect(details.querySelector("summary")?.textContent).toBe("The engine's traceback (last 5 frames)");
    expect(details.querySelector("pre")?.textContent).toMatch(/File "ion_gym\/io\/field_io\.py".*\n[\s\S]*FileNotFoundError/);
    expect(within(alert).getByText("Copy diagnostics adds this error to the session's report.")).toBeTruthy();
    expect(within(alert).queryByRole("button", { name: "Copy" })).toBeNull();
    await user.click(within(alert).getByRole("button", { name: "Copy diagnostics" }));
    // the engine already holds its own failure: no client line is added
    expect(requestsTo(mock, "session.diagnostics")).toEqual([{}]);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(await screen.findByRole("dialog", { name: "Copy diagnostics" })).toBeTruthy();
  });
});

describe("disconnected", () => {
  it("turns the build log and the memory log off with the reason and drops the memory reading; Copy diagnostics opens this client's own record", async () => {
    const { store, user, mock } = await setup({ mockOptions: { state: memoryOn(reading()) } });
    const panel = await openActivity(user);
    act(() => store.setState({ connection: "closed" }));
    const group = settings(panel);
    for (const r of within(group).getAllByRole("radio")) expect(r.getAttribute("aria-disabled")).toBe("true");
    const sw = within(group).getByRole("switch", { name: "Memory log" });
    expect(sw.getAttribute("aria-disabled")).toBe("true");
    expect(sw.getAttribute("aria-checked")).toBe("false");
    expect(within(group).getByText("off: not connected")).toBeTruthy();
    expect(within(panel).getByRole("status").textContent).toMatch(/^The engine is not connected, so the build log and the memory log are off; Copy diagnostics gives this client's own record\./);
    expect(document.querySelector("[data-memory]")).toBeNull();
    await user.click(sw);
    const copy = within(group).getByRole("button", { name: "Copy diagnostics" });
    expect(copy.getAttribute("aria-disabled")).toBeNull();
    expect(copy.getAttribute("title")).toBe("this client's own record: the engine cannot be asked (not connected)");
    await user.click(copy);
    expect(requestsTo(mock, "session.diagnostics")).toEqual([]);
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(within(dialog).getByRole("note").textContent).toBe("The engine cannot be asked (not connected): this is what this client holds.");
    expect(within(dialog).getByRole("button", { name: "Copy" }).getAttribute("aria-disabled")).toBeNull();
  });
});

describe("the offline record (board R11 Offline palette note)", () => {
  const lines = (text: string) => text.split("\n");
  const at = (h: number, m: number, s: number) => new Date(2026, 10, 26, h, m, s).getTime();
  const base: OfflineInput = {
    now: at(14, 5, 12),
    why: "closed",
    endedAt: at(14, 4, 58),
    stoppedText: null,
    hello: { protocol: 1, ion_gym: "5.80" },
    state: { ...einzelState, deck: "toy r-z lens", pipeline: { solve: { status: "fresh", reason: "" }, fly: { status: "stale", reason: "waits on solve" } }, signatures: { solve: "13d6fb22" } },
    stateAt: at(14, 4, 51),
    activity: [
      { at: at(14, 4, 40), level: "info", source: "engine", text: "fly.run: 18 of 40 ions" },
      { at: at(14, 4, 12), level: "info", source: "client", text: "a frame held the page 312 ms" },
    ],
    errors: [{ kind: "failed", command: "fly.run", type: "TransportError", message: "the server did not answer", origin: "transport" }],
  };

  it("keeps the engine report's section names and line forms, headed as the client's, each section with when it was received", () => {
    const t = lines(offlineReport(base));
    expect(t[0]).toBe("ion_gym diagnostics · 2026-11-26 14:05:12 (this client's own record: session.diagnostics could not be asked, not connected)");
    expect(t).toContain("front end: web protocol 1");
    expect(t).toContain("connection: closed at 14:04:58");
    expect(t).toContain("deck: toy r-z lens (as the engine last reported it, 14:04:51)");
    expect(t.slice(t.indexOf("pipeline (as last reported):") + 1, t.indexOf("pipeline (as last reported):") + 3)).toEqual(["  solve: fresh", "  fly: stale (waits on solve)"]);
    expect(t).toContain("field: the deck's solve signature 13d6fb22 (as last reported)");
    expect(t.slice(t.indexOf("errors (1):") + 1, t.indexOf("errors (1):") + 3)).toEqual(["  Failed: fly.run (TransportError) [transport]", "  the server did not answer"]);
    expect(t).toContain("log (the last 1 of 1 lines this client received):");
    expect(t).toContain("  14:04:40 info engine fly.run: 18 of 40 ions");
    expect(t.slice(t.indexOf("client (last 1 of 1):") + 1)).toEqual(["  14:04:12 info a frame held the page 312 ms"]);
    // no memory, no versions it did not receive
    expect(t.some((l) => l.startsWith("memory:"))).toBe(false);
  });

  it("says the server stopped with its own words, keeps the last LOG_SHOWN lines, and says the engine never answered when nothing arrived", () => {
    const many = Array.from({ length: LOG_SHOWN + 5 }, (_v, i) => ({ at: at(14, 0, i % 60), level: "info", source: "engine", text: `line ${i}` }));
    const stopped = lines(offlineReport({ ...base, why: "stopped", stoppedText: "ion_gym stopped", activity: many }));
    expect(stopped[0]).toMatch(/could not be asked, the server has stopped\)$/);
    expect(stopped).toContain("connection: the server stopped at 14:04:58: ion_gym stopped");
    expect(stopped).toContain(`log (the last ${LOG_SHOWN} of ${LOG_SHOWN + 5} lines this client received):`);
    expect(stopped.filter((l) => l.startsWith("  14:00:")).at(-1)).toMatch(/line 54$/);
    const never = lines(offlineReport({ ...base, hello: null, state: null, stateAt: null, errors: [], activity: [] }));
    expect(never).toContain("engine: never answered; nothing was received from it");
    expect(never).toContain("errors: none reported to this client");
    expect(never.some((l) => l.startsWith("deck:") || l.startsWith("front end:") || l.startsWith("pipeline"))).toBe(false);
  });

  it("asks the engine again once the connection is open", async () => {
    const { store, user, mock } = await setup({ extra: [okFixture("session.diagnostics", {}, { text: REPORT, data: {} })] });
    act(() => store.setState({ connection: "closed" }));
    await act(() => store.getState().openDiagnostics());
    expect(store.getState().diagnostics?.offline).toBe("closed");
    act(() => store.getState().closeDiagnostics());
    act(() => store.setState({ connection: "open" }));
    const panel = await openActivity(user);
    await user.click(within(panel).getByRole("button", { name: "Copy diagnostics" }));
    expect(requestsTo(mock, "session.diagnostics")).toEqual([{}]);
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(within(dialog).queryByRole("note")).toBeNull();
    expect(within(dialog).getByLabelText("Diagnostics text").textContent).toBe(REPORT);
  });
});
