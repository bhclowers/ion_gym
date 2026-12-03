// The ion_gym menu on the 'ig' badge: the application's utilities moved off
// the top bar's right end into one menu (Command palette with its shortcut,
// Help, About ion_gym, Preferences, Activity, Copy diagnostics, then Quit),
// on the top bar's
// one menu component (the File menu's): it opens on a click, Enter or Space,
// the arrows move through it, Escape closes it with the focus back on the
// badge, a pointer-down outside closes it. Each item does what its own control
// does. The row keeps a padding above the badge.

import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import appCss from "../styles/app.css?raw";
import { chooseAppMenu, okFixture, requestsTo, setup } from "./helpers";

const ITEMS = ["Command palette", "Help", "About ion_gym", "Preferences", "Activity", "Copy diagnostics", "Quit ion_gym…"];

const badge = () => screen.getByRole("button", { name: "ion_gym menu" });
const menu = () => screen.getByRole("menu", { name: "ion_gym" });
const labelOf = (item: Element) => item.querySelector(".menu-label")?.childNodes[0]?.textContent ?? "";

function ruleOf(selector: string): string {
  const at = appCss.indexOf(`\n${selector} {`);
  if (at < 0) throw new Error(`app.css has no rule "${selector}"`);
  const open = appCss.indexOf("{", at);
  return appCss.slice(open + 1, appCss.indexOf("}", open));
}

describe("the ion_gym menu", () => {
  it("opens on a click, Enter and Space, lists the items in order with the palette's shortcut, and the arrows move through it", async () => {
    const { user } = await setup();
    const b = badge();
    expect(b.textContent).toBe("ig");
    expect(b.getAttribute("aria-haspopup")).toBe("menu");
    expect(b.getAttribute("aria-expanded")).toBe("false");
    expect(b.getAttribute("title")).toMatch(/^ion_gym menu: /);
    expect(screen.queryByRole("menu", { name: "ion_gym" })).toBeNull();

    await user.click(b);
    expect(b.getAttribute("aria-expanded")).toBe("true");
    const kids = Array.from(menu().children);
    expect(kids.map((k) => k.getAttribute("role"))).toEqual(["menuitem", "menuitem", "menuitem", "menuitem", "menuitem", "menuitem", "separator", "menuitem"]);
    const items = within(menu()).getAllByRole("menuitem");
    expect(items.map(labelOf)).toEqual(ITEMS);
    expect(items.map((i) => i.querySelector(".menu-key")?.textContent ?? null)).toEqual(["Ctrl K", null, null, null, null, null, null]);
    expect(document.activeElement).toBe(items[0]);
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(items[1]);
    await user.keyboard("{ArrowUp}{ArrowUp}");
    expect(document.activeElement).toBe(items[6]);

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("menu", { name: "ion_gym" })).toBeNull();
    expect(document.activeElement).toBe(b);
    await user.keyboard("{Enter}");
    expect(within(menu()).getAllByRole("menuitem").map(labelOf)).toEqual(ITEMS);
    await user.keyboard("{Escape}");
    expect(document.activeElement).toBe(b);
    await user.keyboard(" ");
    expect(within(menu()).getAllByRole("menuitem").map(labelOf)).toEqual(ITEMS);
  });

  it("is the only place for the utilities in the top bar: the four icons are gone", async () => {
    await setup();
    const bar = screen.getByRole("banner");
    expect(bar.querySelector(".utility")).toBeNull();
    for (const name of ["Activity", "Help", "Preferences", "Quit ion_gym"]) expect(within(bar).queryByRole("button", { name })).toBeNull();
    // the badge starts the bar's first row
    expect(bar.querySelector(".topbar-main")?.firstElementChild?.contains(badge())).toBe(true);
  });

  it("each item does what its own control does, and a dialog it opens gives the focus back to the badge", async () => {
    const report = "ion_gym diagnostics (session.diagnostics)\nerrors: none in this session";
    const { user, mock, store } = await setup({ extra: [okFixture("session.diagnostics", {}, { text: report, data: {} })] });

    await chooseAppMenu(user, "Command palette");
    expect(await screen.findByRole("dialog", { name: "Commands" })).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Commands" })).toBeNull();
    expect(document.activeElement).toBe(badge());

    await chooseAppMenu(user, "Help");
    expect(await screen.findByRole("dialog", { name: "Help" })).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(document.activeElement).toBe(badge());

    await chooseAppMenu(user, "Preferences");
    expect(await screen.findByRole("dialog", { name: "Preferences" })).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Preferences" })).toBeNull();

    // Activity opens and closes the panel, as the status bar's control does
    await chooseAppMenu(user, "Activity");
    expect(await screen.findByRole("complementary", { name: "Activity" })).toBeTruthy();
    expect(store.getState().open.activity).toBe(true);
    await user.click(badge());
    expect(within(menu()).getByRole("menuitem", { name: /^Activity/ }).querySelector(".menu-note")?.textContent).toBe("the panel is open: closes it");
    await user.click(within(menu()).getByRole("menuitem", { name: /^Activity/ }));
    expect(screen.queryByRole("complementary", { name: "Activity" })).toBeNull();

    await chooseAppMenu(user, "Copy diagnostics");
    expect(requestsTo(mock, "session.diagnostics")).toEqual([{}]);
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(within(dialog).getByLabelText("Diagnostics text").textContent).toBe(report);
    await user.click(within(dialog).getByRole("button", { name: "Close" }));

    await chooseAppMenu(user, "Quit ion_gym…");
    expect(await screen.findByRole("alertdialog", { name: "Quit ion_gym?" })).toBeTruthy();
    expect(mock.requests.filter((r) => r.path === "/api/shutdown")).toEqual([]);
  });

  it("Escape and a pointer-down outside close it; a pointer-down inside does not", async () => {
    const { user } = await setup();
    await user.click(badge());
    fireEvent.pointerDown(within(menu()).getAllByRole("menuitem")[1]!);
    expect(screen.getByRole("menu", { name: "ion_gym" })).toBeTruthy();
    fireEvent.pointerDown(document.querySelector(".statusbar")!);
    expect(screen.queryByRole("menu", { name: "ion_gym" })).toBeNull();
    expect(badge().getAttribute("aria-expanded")).toBe("false");

    await user.click(badge());
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("menu", { name: "ion_gym" })).toBeNull();
    expect(document.activeElement).toBe(badge());
  });

  it("Copy diagnostics stays on while the engine is not connected and opens this client's own record, asking nothing (board R11 Offline palette note)", async () => {
    const { user, mock, store } = await setup();
    act(() => store.setState({ connection: "closed" }));
    await user.click(badge());
    const item = within(menu()).getByRole("menuitem", { name: /^Copy diagnostics/ });
    expect(item.getAttribute("aria-disabled")).toBeNull();
    await user.click(item);
    expect(requestsTo(mock, "session.diagnostics")).toEqual([]);
    const dialog = await screen.findByRole("dialog", { name: "Copy diagnostics" });
    expect(within(dialog).getByRole("note").textContent).toBe("The engine cannot be asked (not connected): this is what this client holds.");
  });

  it("the badge's row keeps a padding above and below, so the badge never touches the bar's edge, and its focus ring stands clear", () => {
    expect(ruleOf(".topbar-main")).toMatch(/\n\s*padding-block: calc\(var\(--s3\) \/ 2\);/);
    expect(ruleOf(".mark-btn:focus-visible")).toMatch(/outline-offset: var\(--ring\);/);
  });
});
