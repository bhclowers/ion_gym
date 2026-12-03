import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { createMockTransport } from "../protocol/fixtures";
import { HttpTransport } from "../protocol/httpTransport";
import type { ConnectionState, ServerEvent, ShutdownEnvelope } from "../protocol/types";
import { createAppStore } from "../state/store";
import { chooseAppMenu, electrodeReady } from "./helpers";

type Mock = ReturnType<typeof createMockTransport>;

async function setup(transport: Mock = createMockTransport()) {
  const store = createAppStore(transport);
  render(<App store={store} />);
  await electrodeReady();
  return { mock: transport, store, user: userEvent.setup() };
}

// Quit is the ion_gym menu's last item.
const quitButton = () => within(screen.getByRole("menu", { name: "ion_gym" })).getByRole("menuitem", { name: /^Quit ion_gym…/ });
const openQuit = (user: ReturnType<typeof userEvent.setup>) => chooseAppMenu(user, "Quit ion_gym…");
const shutdownBodies = (m: Mock) => m.requests.filter((r) => r.path === "/api/shutdown").map((r) => r.body);

async function startFly(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Fly the ions" }));
  await waitFor(() => expect(document.querySelector("[data-job-status]")?.getAttribute("data-job-status")).toBe("running"));
}

describe("Quit", () => {
  it("is the ion_gym menu's last item, after a separator, with its name and data-command", async () => {
    const { user } = await setup();
    await user.click(screen.getByRole("button", { name: "ion_gym menu" }));
    const q = quitButton();
    expect(q.getAttribute("data-command")).toBe("shutdown");
    expect(q.getAttribute("aria-disabled")).toBeNull();
    const menu = screen.getByRole("menu", { name: "ion_gym" });
    expect(menu.lastElementChild).toBe(q);
    expect(q.previousElementSibling?.getAttribute("role")).toBe("separator");
  });

  it("when idle asks first, sends force false, and shows the stopped page", async () => {
    const { user, mock } = await setup();
    await openQuit(user);
    const dialog = await screen.findByRole("alertdialog", { name: "Quit ion_gym?" });
    expect(dialog.textContent).toContain("The server stops; unsaved changes to the deck are lost.");
    expect(dialog.querySelector(".quit-job")).toBeNull();
    expect(shutdownBodies(mock)).toEqual([]);
    await user.click(within(dialog).getByRole("button", { name: "Confirm quit" }));
    expect(await screen.findByRole("heading", { name: "ion_gym has stopped" })).toBeTruthy();
    expect(shutdownBodies(mock)).toEqual([{ force: false }]);
    expect(screen.getByText(/the ion_gym server is shutting down/)).toBeTruthy();
    expect(screen.getByText("Close this tab. Run ion-gym ui again to start a new session.")).toBeTruthy();
    expect(document.querySelector(".topbar")).toBeNull();
    const sent = mock.requests.length;
    await new Promise((r) => setTimeout(r, 50));
    expect(mock.requests.length).toBe(sent);
  });

  it("Cancel sends nothing", async () => {
    const { user, mock } = await setup();
    await openQuit(user);
    await user.click(within(await screen.findByRole("alertdialog", { name: "Quit ion_gym?" })).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(shutdownBodies(mock)).toEqual([]);
  });

  it("with a job running names it, sends force true, and the job ends stopped", async () => {
    const { user, mock } = await setup();
    await startFly(user);
    await openQuit(user);
    const dialog = await screen.findByRole("alertdialog", { name: "Quit ion_gym?" });
    expect(dialog.querySelector(".quit-job")?.textContent).toBe("fly.run is running; quitting stops it.");
    await user.click(within(dialog).getByRole("button", { name: "Confirm quit" }));
    expect(await screen.findByRole("heading", { name: "ion_gym has stopped" })).toBeTruthy();
    expect(shutdownBodies(mock)).toEqual([{ force: true }]);
    expect(screen.getByText(/shutting down \(stopped fly\.run\)/)).toBeTruthy();
  });

  it("a job started after the dialog opened gets the 409 refusal in one error dialog, with no retry", async () => {
    const { user, mock, store } = await setup();
    await openQuit(user);
    await screen.findByRole("alertdialog", { name: "Quit ion_gym?" });
    await act(async () => store.getState().run("fly.run", {}));
    await user.click(screen.getByRole("button", { name: "Confirm quit" }));
    const errors = await screen.findAllByRole("alertdialog");
    expect(errors).toHaveLength(1);
    expect(within(errors[0] as HTMLElement).getByRole("heading").textContent).toBe("Refused: shutdown");
    expect(errors[0]?.querySelector(".error-message")?.textContent).toBe(
      "shutdown: fly.run is running; quitting stops it (send force: true), or wait for it to end",
    );
    expect(shutdownBodies(mock)).toEqual([{ force: false }]);
    expect(document.querySelector(".topbar")).not.toBeNull();
  });

  it("a 501 (no launcher) opens the error dialog with the server's message", async () => {
    const mock = createMockTransport();
    const message =
      "shutdown: this server was not started by `ion-gym ui`, so it has no process of its own to end; stop whatever runs it";
    mock.shutdown = async (): Promise<ShutdownEnvelope> => ({ ok: false, kind: "refused", command: "shutdown", message });
    const { user } = await setup(mock);
    await openQuit(user);
    await user.click(within(await screen.findByRole("alertdialog", { name: "Quit ion_gym?" })).getByRole("button", { name: "Confirm quit" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Refused: shutdown" });
    expect(dialog.querySelector(".error-message")?.textContent).toBe(message);
    expect(document.querySelector(".topbar")).not.toBeNull();
  });

  it("a shutdown event from another client shows the stopped page", async () => {
    const { mock } = await setup();
    act(() => mock.push({ event: "shutdown", data: { text: "the ion_gym server is shutting down" } }));
    expect(screen.getByRole("heading", { name: "ion_gym has stopped" })).toBeTruthy();
    expect(screen.getByText("The server: the ion_gym server is shutting down")).toBeTruthy();
  });
});

describe("the HTTP event stream after a shutdown event", () => {
  it("delivers the event, closes, and does not reconnect", async () => {
    const encoder = new TextEncoder();
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      body: new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(encoder.encode('event: shutdown\ndata: {"text": "the ion_gym server is shutting down"}\n\n'));
          c.close();
        },
      }),
      text: async () => "",
    }));
    vi.stubGlobal("fetch", fetchMock);
    const events: ServerEvent[] = [];
    const states: ConnectionState[] = [];
    new HttpTransport("tok").events({ onEvent: (e) => events.push(e), onConnection: (s) => states.push(s), onReconnect: () => {} });
    await waitFor(() => expect(events.map((e) => e.event)).toEqual(["shutdown"]));
    // longer than the first reconnect delay
    await new Promise((r) => setTimeout(r, 800));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(states[states.length - 1]).toBe("closed");
    vi.unstubAllGlobals();
  });
});
