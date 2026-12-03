// About ion_gym (board R25): the window on the one Dialog, opened from the
// foot of Preferences' section nav (stacked over Preferences: Escape closes
// only the top one, focus back on the button) and from the ion_gym menu
// after Help (alone, focus back on the badge). Every word in it is
// session.about's, asked once for the session; a document opens in the same
// window as the file reads, under the engine's line, with Back and Escape
// returning to the summary (focus on its link); a missing file is shown in
// the engine's words. The texts here are stand-ins, not the package's.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Fixture } from "../protocol/mockTransport";
import type { AboutDocument, AboutSummary } from "../protocol/types";
import { chooseAppMenu, okFixture, requestsTo, setup } from "./helpers";

const doc = (id: string, label: string, file: string, found = true): AboutDocument =>
  found
    ? { id, label, file, path: `/pkg/${file}`, found, lines: 3, size_kb: 0.1, line: `${file} · 3 lines · 0.1 KB · /pkg/${file}` }
    : { id, label, file, path: `/pkg/${file}`, found, why: `${file} is not in this installation: no file /pkg/${file}.` };

const SUMMARY: AboutSummary = {
  title: "About the engine",
  name: "toy_gym",
  tagline: "a stand-in description",
  version_line: "toy_gym 1 · Python 3 · numpy 2 · TestOS",
  versions: { ion_gym: "1", python: "3", numpy: "2", platform: "TestOS" },
  blocks: [
    { id: "copyright", heading: "Copyright", paragraphs: ["A stand-in notice."] },
    { id: "acknowledgment", heading: "Acknowledgment", paragraphs: ["A stand-in grant."] },
    { id: "license", heading: "License", paragraphs: ["Short form.", "Long form."] },
  ],
  documents: [doc("license", "Full license text", "LICENSE"), doc("notices", "Third-party notices", "NOTICES.md"), doc("web_licenses", "Web client package licenses", "WEB.md"), doc("inter_license", "Inter font license", "FONT.txt", false)],
  links: [
    { id: "license", label: "Full license text", documents: ["license"] },
    { id: "notices", label: "Third-party notices", documents: ["notices", "web_licenses", "inter_license"] },
  ],
};

const text = (id: string) => `${id} line one\n  indented two\nthree`;
const docFixture = (id: string): Fixture => {
  const d = SUMMARY.documents.find((x) => x.id === id)!;
  return okFixture("session.about", { document: id }, { document: { ...d, text: text(id) } });
};
const MISSING = "session.about: FONT.txt is not in this installation: no file /pkg/FONT.txt.";
const missingFixture: Fixture = {
  request: { method: "POST", path: "/api/command", body: { name: "session.about", args: { document: "inter_license" } } },
  response: { ok: false, kind: "refused", command: "session.about", message: MISSING },
};
const FIXTURES = [okFixture("session.about", {}, SUMMARY), docFixture("license"), docFixture("notices"), docFixture("web_licenses"), missingFixture];

const about = () => screen.getByRole("dialog", { name: /^About the engine/ });

async function openPrefs(user: Parameters<typeof chooseAppMenu>[0]) {
  await chooseAppMenu(user, "Preferences");
  return screen.findByRole("dialog", { name: "Preferences" });
}

describe("About ion_gym", () => {
  it("opens over Preferences from the foot of its section nav, shows the engine's words, and Escape closes only the window on top, the focus back on the button", async () => {
    const { user, mock } = await setup({ extra: FIXTURES });
    const prefs = await openPrefs(user);
    const nav = within(prefs).getByRole("navigation", { name: "Preference sections" });
    const button = within(nav).getByRole("button", { name: "About ion_gym" });
    // at the foot of the nav, after the four sections
    expect(nav.lastElementChild).toBe(button);
    await user.click(button);
    const dialog = await screen.findByRole("dialog", { name: "About the engine" });
    expect(requestsTo(mock, "session.about")).toEqual([{}]);
    expect(document.activeElement).toBe(within(dialog).getByRole("button", { name: "Close" }));
    expect(within(dialog).getByText("toy_gym")).toBeTruthy();
    expect(within(dialog).getByText("a stand-in description")).toBeTruthy();
    expect(within(dialog).getByText(SUMMARY.version_line)).toBeTruthy();
    for (const b of SUMMARY.blocks) {
      const section = within(dialog).getByRole("region", { name: b.heading });
      expect(within(section).getByRole("heading").textContent).toBe(b.heading);
      expect(Array.from(section.querySelectorAll("p")).map((p) => p.textContent)).toEqual(b.paragraphs);
    }
    expect(within(dialog).getAllByRole("button", { name: /›$/ }).map((b) => b.textContent)).toEqual(["Full license text ›", "Third-party notices ›"]);

    // stacked: Escape closes About only; Preferences stays, its button focused
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "About the engine" })).toBeNull();
    expect(screen.getByRole("dialog", { name: "Preferences" })).toBeTruthy();
    expect(document.activeElement).toBe(button);
    // kept for the session: opening again asks nothing
    await user.click(button);
    await screen.findByRole("dialog", { name: "About the engine" });
    expect(requestsTo(mock, "session.about")).toEqual([{}]);
    await user.click(within(about()).getByRole("button", { name: "Close" }));
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Preferences" })).toBeNull();
  });

  it("opens alone from the ion_gym menu after Help, and gives the focus back to the badge", async () => {
    const { user } = await setup({ extra: FIXTURES });
    await user.click(screen.getByRole("button", { name: "ion_gym menu" }));
    const items = within(screen.getByRole("menu", { name: "ion_gym" })).getAllByRole("menuitem");
    const labels = items.map((i) => i.querySelector(".menu-label")?.childNodes[0]?.textContent);
    expect(labels.indexOf("About ion_gym")).toBe(labels.indexOf("Help") + 1);
    await user.click(items[labels.indexOf("About ion_gym")]!);
    await screen.findByRole("dialog", { name: "About the engine" });
    expect(screen.queryByRole("dialog", { name: "Preferences" })).toBeNull();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "About the engine" })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "ion_gym menu" }));
  });

  it("shows a document as the file reads under the engine's line; Escape and Back return to the summary with the focus on its link; the notices' tabs; a missing file in the engine's words", async () => {
    const { user, mock } = await setup({ extra: FIXTURES });
    await chooseAppMenu(user, "About ion_gym");
    await screen.findByRole("dialog", { name: "About the engine" });

    await user.click(within(about()).getByRole("button", { name: "Full license text ›" }));
    const pre = await within(about()).findByLabelText("Full license text", { selector: "pre" });
    expect(about().getAttribute("aria-labelledby")).toBeTruthy();
    expect(screen.getByRole("dialog", { name: "About the engine · Full license text" })).toBeTruthy();
    expect(pre.textContent).toBe(text("license"));
    expect(within(about()).getByText("LICENSE · 3 lines · 0.1 KB · /pkg/LICENSE")).toBeTruthy();
    await waitFor(() => expect(document.activeElement).toBe(pre));
    expect(within(about()).getByText("Escape or Back: to About the engine")).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(screen.getByRole("dialog", { name: "About the engine" })).toBeTruthy();
    await waitFor(() => expect(document.activeElement).toBe(within(about()).getByRole("button", { name: "Full license text ›" })));

    // asked once: opening it again reads nothing
    await user.click(within(about()).getByRole("button", { name: "Full license text ›" }));
    await within(about()).findByLabelText("Full license text", { selector: "pre" });
    expect(requestsTo(mock, "session.about")).toEqual([{}, { document: "license" }]);
    await user.click(within(about()).getByRole("button", { name: "Back" }));
    await waitFor(() => expect(document.activeElement).toBe(within(about()).getByRole("button", { name: "Full license text ›" })));

    await user.click(within(about()).getByRole("button", { name: "Third-party notices ›" }));
    const tabs = within(about()).getByRole("tablist", { name: "Third-party notices" });
    expect(within(tabs).getAllByRole("tab").map((t) => t.textContent)).toEqual(["Third-party notices", "Web client package licenses", "Inter font license"]);
    expect((await within(about()).findByLabelText("Third-party notices", { selector: "pre" })).textContent).toBe(text("notices"));
    within(tabs).getByRole("tab", { selected: true }).focus();
    await user.keyboard("{ArrowRight}");
    expect(within(tabs).getByRole("tab", { selected: true }).textContent).toBe("Web client package licenses");
    expect((await within(about()).findByLabelText("Web client package licenses", { selector: "pre" })).textContent).toBe(text("web_licenses"));
    await user.keyboard("{ArrowRight}");
    expect((await within(about()).findByRole("alert")).textContent).toBe(MISSING);
    expect(within(about()).queryByText(/^FONT\.txt · /)).toBeNull();
    // Back still works from the refusal; Escape then closes
    await user.keyboard("{Escape}");
    expect(screen.getByRole("dialog", { name: "About the engine" })).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: /^About the engine/ })).toBeNull();
  });

  it("copies the version line exactly as shown, and says so in Copy diagnostics' words, its plural fixed", async () => {
    const { user } = await setup({ extra: FIXTURES });
    await chooseAppMenu(user, "About ion_gym");
    const dialog = await screen.findByRole("dialog", { name: "About the engine" });
    await user.click(within(dialog).getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(within(dialog).getByRole("status").textContent).toBe("Copied 1 line (0.0 KB)."));
    expect(await navigator.clipboard.readText()).toBe(SUMMARY.version_line);
  });
});
