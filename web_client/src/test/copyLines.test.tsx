// Copy all and the per-line copy buttons of the Advisories and History
// panels: the lines as plain text (an advisory's level, label and text; a
// command as it was sent, its exact arguments in base units, the server's
// note in parentheses), every button named, each copy's outcome said at the
// panel's foot in Copy diagnostics' words (copied, no clipboard, refused).
// On screen, a History path in a folder the server knows reads as the
// engine names it (the entry's `shown`); its tooltip and copy keep it exact.
// On the mock transport with the recorded toy-deck fixtures; user-event's
// clipboard stands in for the browser's.

import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { advisoryLine } from "../shell/Activity";
import { historyLine } from "../shell/HistoryPanel";
import { NO_CLIPBOARD, copiedText } from "../state/diagnostics";
import appCss from "../styles/app.css?raw";
import { okFixture, setup } from "./helpers";

const advisories = [
  { text: "[ADVISORY] gas: dt is coarse for the collision rate", level: "advisory", label: "Deck" },
  { text: "z–x · y = 10 mm (through the ion source): this slice crosses no metal", level: "info", label: "View" },
  { text: "integration: max_records may stop recording", level: "warning" },
];

async function openAdvisories() {
  const ctx = await setup({ extra: [okFixture("deck.advisories", {}, { advisories })] });
  await ctx.user.click(await screen.findByRole("button", { name: /^\d+ advisor/ }));
  const panel = await screen.findByRole("complementary", { name: "Advisories" });
  return { ...ctx, panel };
}

async function openHistory() {
  const ctx = await setup();
  await ctx.user.click(screen.getByRole("button", { name: "History" }));
  const panel = await screen.findByRole("complementary", { name: "History" });
  await within(panel).findAllByRole("listitem");
  return { ...ctx, panel };
}

const status = (panel: HTMLElement) => within(panel).getByRole("status").textContent;

afterEach(() => {
  vi.restoreAllMocks();
});

describe("the lines as plain text", () => {
  it("an advisory: its level, its label where it has one, and its text", () => {
    expect(advisories.map(advisoryLine)).toEqual([
      "advisory · Deck · [ADVISORY] gas: dt is coarse for the collision rate",
      "info · View · z–x · y = 10 mm (through the ion source): this slice crosses no metal",
      "warning · integration: max_records may stop recording",
    ]);
    expect(advisoryLine({ text: "no level given" })).toBe("advisory · no level given");
  });

  it("a command as sent: the exact arguments in base units, never the display form; the server's note in parentheses", () => {
    expect(historyLine({ cmd: "drive.set_group", args: { name: "rf1", frequency_hz: 2000000, members: ["a", "b"] } })).toBe(
      'drive.set_group name="rf1", frequency_hz=2000000, members=["a","b"]',
    );
    expect(historyLine({ cmd: "files.save_local", args: { what: "deck" }, note: "to this computer: lens.json (2.1 KB)" })).toBe(
      'files.save_local what="deck" (to this computer: lens.json (2.1 KB))',
    );
    expect(historyLine({ cmd: "field.solve", args: {} })).toBe("field.solve");
  });
});

describe("the Advisories panel", () => {
  it("Copy all in the header copies every advisory, one per line, and says so at the panel's foot", async () => {
    const { panel, user } = await openAdvisories();
    const all = within(panel).getByRole("button", { name: "Copy all advisories" });
    expect(all.textContent).toBe(" Copy all");
    expect(all.closest("header")).not.toBeNull();
    await user.click(all);
    const text = advisories.map(advisoryLine).join("\n");
    await waitFor(() => expect(status(panel)).toBe(copiedText(text)));
    expect(await navigator.clipboard.readText()).toBe(text);
    // the outcome sits after the list, so "the text above" points at it
    const list = within(panel).getByRole("list", { name: "Advisory list" });
    expect(list.compareDocumentPosition(within(panel).getByRole("status")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("each line has its own named copy button, in the tab order, copying that line", async () => {
    const { panel, user } = await openAdvisories();
    const items = within(panel).getAllByRole("listitem");
    expect(items.map((li) => within(li).getByRole("button").getAttribute("aria-label"))).toEqual(["Copy advisory 1", "Copy advisory 2", "Copy advisory 3"]);
    // the line's words are unchanged by the button (it carries no text)
    expect(items[0]?.textContent?.trim()).toBe(`advisory Deck ${advisories[0]!.text}`);
    // the keyboard reaches it (focus in the line shows it: .copy-line)
    within(items[1]!).getByRole("button").focus();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(status(panel)).toBe(copiedText(advisoryLine(advisories[1]!))));
    expect(await navigator.clipboard.readText()).toBe(advisoryLine(advisories[1]!));
  });

  it("no clipboard: says so in Copy diagnostics' words; refused: the browser's words", async () => {
    const { panel, user } = await openAdvisories();
    const clip = navigator.clipboard;
    vi.spyOn(clip, "writeText").mockRejectedValueOnce(new Error("Write permission denied."));
    await user.click(within(panel).getByRole("button", { name: "Copy all advisories" }));
    await waitFor(() => expect(status(panel)).toBe("Copy failed: Error: Write permission denied.. Select the text above instead."));
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    try {
      await user.click(within(panel).getByRole("button", { name: "Copy advisory 1" }));
      expect(status(panel)).toBe(NO_CLIPBOARD);
    } finally {
      Object.defineProperty(navigator, "clipboard", { value: clip, configurable: true });
    }
  });

  it("with no advisory, Copy all is off and says why", async () => {
    const ctx = await setup({ extra: [okFixture("deck.advisories", {}, { advisories: [] })] });
    act(() => ctx.store.getState().setOpen("advisories", true));
    const panel = await screen.findByRole("complementary", { name: "Advisories" });
    await within(panel).findByText("The engine has no advisory for this deck or its views.");
    const all = within(panel).getByRole("button", { name: "Copy all advisories" });
    expect(all.getAttribute("aria-disabled")).toBe("true");
    expect(all.getAttribute("title")).toBe("there is no advisory to copy");
    await ctx.user.click(all);
    expect(within(panel).queryByRole("status")).toBeNull();
  });
});

describe("where the line's button shows", () => {
  // jsdom computes no hover or focus-within style, so the style sheet's
  // rules are read (comments removed).
  const css = appCss.replace(/\/\*[\s\S]*?\*\//g, "");
  const rule = (selectors: string) => {
    const m = Array.from(css.matchAll(/([^{}]+)\{([^}]*)\}/g)).find((r) => r[1]!.replace(/\s+/g, " ").trim() === selectors);
    if (m === undefined) throw new Error(`app.css has no rule "${selectors}"`);
    return m[2]!;
  };

  it("hidden until the pointer is over its line or the focus is in it, by opacity, so it stays in the tab order", () => {
    expect(rule(".copy-line")).toMatch(/opacity: 0;/);
    expect(rule(".copy-line")).not.toMatch(/visibility|display: none/);
    expect(rule(".copy-lines li:hover .copy-line, .copy-lines li:focus-within .copy-line")).toMatch(/opacity: 1;/);
  });
});

describe("the History panel", () => {
  it("Copy all copies the commands as sent, one per line, and each line's button copies its command", async () => {
    const { panel, store, user } = await openHistory();
    const script = store.getState().script ?? [];
    expect(script.length).toBeGreaterThan(1);
    const lines = script.map(historyLine);
    const all = within(panel).getByRole("button", { name: "Copy all commands" });
    expect(all.closest("header")).not.toBeNull();
    await user.click(all);
    await waitFor(() => expect(status(panel)).toBe(copiedText(lines.join("\n"))));
    expect(await navigator.clipboard.readText()).toBe(lines.join("\n"));
    const items = within(panel).getAllByRole("listitem");
    expect(items.map((li) => within(li).getByRole("button").getAttribute("aria-label"))).toEqual(script.map((_, i) => `Copy command ${i + 1}`));
    await user.click(within(items[1]!).getByRole("button", { name: "Copy command 2" }));
    await waitFor(() => expect(status(panel)).toBe(copiedText(lines[1]!)));
    expect(await navigator.clipboard.readText()).toBe(lines[1]);
    // the line copied is the one sent: the tooltip's exact arguments
    const sent = items[1]!.querySelector(".script-args")?.getAttribute("title") ?? "";
    expect(lines[1]).toContain(sent.replace(/^sent: /, ""));
  });

  it("a path in a folder the server knows reads as the engine names it; the tooltip and Copy keep the exact path", async () => {
    const { panel, store, user } = await openHistory();
    const script = store.getState().script ?? [];
    // the recorded deck.load: the toy decks' folder, allowed as an --allow-dir
    const i = script.findIndex((e) => e.cmd === "deck.load");
    const entry = script[i]!;
    const exact = entry.args["path"];
    expect(entry.shown).toEqual({ path: "toy_decks/rz.json" });
    expect(exact).toBe("<toy_decks>/rz.json");
    const item = within(panel).getAllByRole("listitem")[i]!;
    const args = item.querySelector(".script-args")!;
    expect(args.textContent).toBe('path="toy_decks/rz.json"');
    expect(args.getAttribute("title")).toBe('sent: path="<toy_decks>/rz.json"');
    await user.click(within(item).getByRole("button", { name: `Copy command ${i + 1}` }));
    await waitFor(() => expect(status(panel)).toBe(copiedText('deck.load path="<toy_decks>/rz.json"')));
    expect(await navigator.clipboard.readText()).toBe('deck.load path="<toy_decks>/rz.json"');
    // Copy all copies it as sent too, never the shown form
    const all = script.map(historyLine).join("\n");
    expect(all).toContain('deck.load path="<toy_decks>/rz.json"');
    expect(all).not.toContain('"toy_decks/rz.json"');
    await user.click(within(panel).getByRole("button", { name: "Copy all commands" }));
    await waitFor(() => expect(status(panel)).toBe(copiedText(all)));
    expect(await navigator.clipboard.readText()).toBe(all);
    // a path the engine gives no shown form for reads as sent
    act(() => store.setState({ script: [{ cmd: "deck.load", args: { path: "/elsewhere/rz.json" } }] }));
    expect(within(panel).getByText('path="/elsewhere/rz.json"')).toBeTruthy();
  });
});
