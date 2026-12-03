// Electric Bugaloo (board R13): the third theme's states in the client. The
// theme is picked in Preferences and stepped by the top bar's switch (Light,
// Dark, Electric Bugaloo); the system's choice never picks it; the glow
// draws only in it; its note in Preferences is the engine's; plots, views
// and Capture take its colors. Every color and word is the engine's
// (the generated themes.json, tokens.css and themeNotes.json).

import { fireEvent, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import themesJson from "../theme/themes.json";
import themeNotesJson from "../theme/themeNotes.json";
import tokensCss from "../theme/tokens.css?raw";
import { effectiveMode } from "../state/appearance";
import { captureArgsOf } from "../state/capture";
import { scaleStops, pathPalette, DEFAULT_CHOICES } from "../state/colorChoices";
import { THEMES, glowDrawn, nextTheme } from "../state/prefs";
import { MODE_LABEL, THEME_NOTES, dataColorsFor, paletteOf, tokenValues } from "../theme/palettes";
import { frameSkin } from "../plot/skin";
import { pathGlowLayer, type PathsLayer } from "../viewport/build";
import { GLOW, pick } from "../viewport/palette";
import { chooseAppMenu, lastSave, setup } from "./helpers";

interface ModeTokens {
  label: string;
  surface: string;
  text: string;
  categorical: string[];
  ui: Record<string, string>;
}
// a theme in the engine's resolved themes.json: its label, and its colors
const THEMES_JSON = (themesJson as unknown as { themes: Record<string, { label: string; colors: Omit<ModeTokens, "label"> }> }).themes;
const BUG: ModeTokens = { label: THEMES_JSON["bugaloo"]!.label, ...THEMES_JSON["bugaloo"]!.colors };
const root = () => document.documentElement;

afterEach(() => vi.unstubAllGlobals());

describe("Electric Bugaloo: the theme switch and Preferences", () => {
  it("the top bar's switch cycles Dark, Light, Electric Bugaloo and back, each named by the engine", async () => {
    const { user, store, mock } = await setup();
    expect(nextTheme("dark")).toBe("light");
    expect(nextTheme("light")).toBe("bugaloo");
    expect(nextTheme("bugaloo")).toBe("dark");
    // a test page has no system preference: light
    await user.click(screen.getByRole("button", { name: `Switch to the ${BUG.label} theme` }));
    expect(root().getAttribute("data-theme")).toBe("bugaloo");
    await user.click(screen.getByRole("button", { name: "Switch to the Dark theme" }));
    expect(root().getAttribute("data-theme")).toBe("dark");
    await user.click(screen.getByRole("button", { name: "Switch to the Light theme" }));
    expect(root().getAttribute("data-theme")).toBe("light");
    expect((await lastSave(store, mock)).prefs["theme"]).toBe("light");
  });

  it("Preferences offers Light, Dark, Electric Bugaloo, the CAD themes and Follow the system, and picks Bugaloo", async () => {
    const { user } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const theme = within(dialog).getByRole("group", { name: "Theme" });
    expect(THEMES).toEqual([
      "light",
      "dark",
      "bugaloo",
      "slate",
      "blueprint",
      "paper",
      "kicad_2020",
      "outrun_dark",
      "gruvbox_dark_hard",
      "monokai",
      "solarized_dark",
      "github_light_colorblind",
      "gruvbox_light_hard",
      "system",
    ]);
    await user.click(within(theme).getByRole("radio", { name: MODE_LABEL.bugaloo }));
    expect(root().getAttribute("data-theme")).toBe("bugaloo");
    // the Bugaloo block of the generated tokens is in force: every key the dark block has
    const bug = tokenValues(tokensCss, paletteOf("ion_gym"), "bugaloo");
    const dark = tokenValues(tokensCss, paletteOf("ion_gym"), "dark");
    expect(Object.keys(bug).sort()).toEqual(Object.keys(dark).sort());
    expect(bug["--ig-ui-bg"]).toBe(BUG.ui["bg"]);
    expect(bug["--ig-ui-accent"]).toBe(BUG.ui["accent"]);
  });

  it("the system's choice is light or dark, never Electric Bugaloo", () => {
    for (const dark of [false, true]) {
      vi.stubGlobal("matchMedia", (q: string) => ({ matches: dark && q.includes("dark"), media: q, addEventListener: () => {}, removeEventListener: () => {} }));
      expect(effectiveMode("system")).toBe(dark ? "dark" : "light");
    }
    // no media query selects the Bugaloo block
    const at = tokensCss.indexOf(':root[data-theme="bugaloo"] {');
    expect(at).toBeGreaterThan(0);
    expect(tokensCss.slice(0, at)).not.toContain("bugaloo");
  });

  it("the theme's note in Preferences is the engine's, listing each failed check in its words", async () => {
    const note = THEME_NOTES.bugaloo!;
    expect(note).toEqual((themeNotesJson as unknown as { notes: { bugaloo: unknown } }).notes.bugaloo);
    expect(note.failed.length).toBeGreaterThan(0);
    const { user } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    // only the chosen theme's note is shown (the imported palettes board, Q5)
    expect(dialog.querySelector('[data-theme-note="bugaloo"]')).toBeNull();
    await user.click(within(within(dialog).getByRole("group", { name: "Theme" })).getByRole("radio", { name: MODE_LABEL.bugaloo }));
    const shown = dialog.querySelector('[data-theme-note="bugaloo"]');
    expect(dialog.querySelectorAll("[data-theme-note]").length).toBe(1);
    expect(shown?.textContent).toBe(note.text);
    for (const f of note.failed) expect(shown?.textContent).toContain(`${f.subject}, ${f.check} (${f.detail})`);
  });
});

describe("Electric Bugaloo: the glow", () => {
  it("is drawn only in Bugaloo, on until turned off in Preferences, and kept", async () => {
    expect(glowDrawn("bugaloo", true)).toBe(true);
    for (const t of ["light", "dark", "system"] as const) expect(glowDrawn(t, true)).toBe(false);
    expect(glowDrawn("bugaloo", false)).toBe(false);
    const { user, store, mock } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const glow = within(dialog.querySelector<HTMLElement>('[data-pref="glow"]')!).getByRole("checkbox") as HTMLInputElement;
    expect(glow.checked).toBe(true);
    // light: wanted, not drawn
    await user.click(within(within(dialog).getByRole("group", { name: "Theme" })).getByRole("radio", { name: "Light" }));
    expect(root().hasAttribute("data-glow")).toBe(false);
    await user.click(within(within(dialog).getByRole("group", { name: "Theme" })).getByRole("radio", { name: MODE_LABEL.bugaloo }));
    expect(root().getAttribute("data-glow")).toBe("on");
    fireEvent.click(glow);
    expect(root().hasAttribute("data-glow")).toBe(false);
    expect((await lastSave(store, mock)).prefs["glow"]).toBe(false);
    // the token: a blur in Bugaloo, none in light and dark
    expect(tokenValues(tokensCss, paletteOf("ion_gym"), "bugaloo")["--ig-ui-glow"]).not.toBe("0px");
    expect(tokenValues(tokensCss, paletteOf("ion_gym"), "dark")["--ig-ui-glow"]).toBe("0px");
  });

  it("under the ion paths: the same steps in each path's own color, wider and faint; none for plain paths", () => {
    const paths: PathsLayer = {
      type: "paths",
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 2, 1, 0]),
      index: new Uint32Array([0, 1, 1, 2]),
      colors: new Float32Array([0, 0.94, 1, 1, 0.13, 0.47, 1, 0.9, 0]),
      opacity: 0.6,
      width: 1.5,
    };
    const g = pathGlowLayer(paths)!;
    expect(g.type).toBe("lines");
    expect(g.width).toBe(GLOW.path_width_px);
    expect(g.opacity).toBeCloseTo(GLOW.path_alpha * 0.6);
    expect(Array.from(g.positions)).toEqual([0, 0, 0, 1, 0, 0, 1, 0, 0, 2, 1, 0]);
    expect(Array.from(g.colors)).toEqual(Array.from(new Float32Array([0, 0.94, 1, 1, 0.13, 0.47, 1, 0.13, 0.47, 1, 0.9, 0])));
    // the paths themselves are not touched
    expect(paths.width).toBe(1.5);
    const plain: PathsLayer = { ...paths };
    delete plain.width;
    expect(pathGlowLayer(plain)).toBeNull();
    expect(pathGlowLayer(null)).toBeNull();
  });
});

describe("Electric Bugaloo: plots, views and Capture take its colors", () => {
  it("a plot's frame takes the Bugaloo surface and text, and the ion_gym palette goes neon while Okabe-Ito and Deep keep their dark colors", () => {
    const skin = frameSkin({}, tokenValues(tokensCss, paletteOf("ion_gym"), "bugaloo"));
    expect(skin["paper_bgcolor"]).toBe(BUG.ui["raised"]);
    expect(skin["font.color"]).toBe(BUG.ui["text"]);
    const swap = dataColorsFor("bugaloo");
    const ion = paletteOf("ion_gym");
    ion.light.forEach((c, i) => expect(swap.get(c.toLowerCase())).toBe(BUG.categorical[i]));
    for (const id of ["okabe_ito", "deep"]) {
      const p = paletteOf(id);
      expect(p.bugaloo).toEqual(p.dark);
    }
    expect(pathPalette("bugaloo", DEFAULT_CHOICES)).toEqual(BUG.categorical);
    expect(scaleStops("magnitude", "bugaloo")).toHaveLength(11);
  });

  it("a drive color takes its Bugaloo value", () => {
    const c = { light: "#111111", dark: "#222222", bugaloo: "#39ff14" };
    expect(pick(c, "bugaloo")).toBe("#39ff14");
    expect(pick(c, "dark")).toBe("#222222");
    expect(pick({ light: c.light, dark: c.dark }, "bugaloo")).toBeNull();
  });

  it("Capture asks for the theme in effect, so the PNG comes out as the views look", () => {
    const base = { views: ["zr"], scene: null, cuts: {}, paths: true, field: null, scheme: "ion_gym", pathPalette: "same", plotTextScale: 100 };
    expect(captureArgsOf({ ...base, mode: "bugaloo" })["theme"]).toBe("bugaloo");
    expect(captureArgsOf({ ...base, mode: "dark" })["theme"]).toBe("dark");
  });
});
