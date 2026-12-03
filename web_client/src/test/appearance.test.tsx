import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Registry } from "../protocol/types";
import { PREFS_KEY } from "../state/prefs";
import { labelWidth } from "../theme/plotText";
import { TRIAD_BOX, triadScale } from "../viewport/axisText";
import { PALETTES, paletteOf, tokenSelector, tokenValues, type Mode } from "../theme/palettes";
import appCss from "../styles/app.css?raw";
import tokensCss from "../theme/tokens.css?raw";
import scaleCss from "../theme/scale.css?raw";
import themeTokens from "../../../ion_gym/viz/theme_tokens.json";
import { chooseAppMenu, lastSave, openShow, registry, setup } from "./helpers";

// WCAG 2.1 relative luminance and contrast of two #rrggbb colors.
function luminance(hex: string): number {
  const m = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
  if (m === null) throw new Error(`${hex} is not a #rrggbb color`);
  const [r, g, b] = [m[1], m[2], m[3]].map((h) => {
    const c = parseInt(h ?? "", 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }) as [number, number, number];
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

const SURFACES = ["bg", "panel", "raised", "accent-soft"];
// Text pairs that must reach 4.5:1 (WCAG 2.1 AA, normal text).
const TEXT_PAIRS: [string, string][] = [
  ...["text", "muted", "accent-text"].flatMap((fg) => SURFACES.map((bg): [string, string] => [fg, bg])),
  ["on-accent", "accent"],
  ["fresh-fg", "fresh-bg"],
  ["stale-fg", "stale-bg"],
  ["error-fg", "error-bg"],
];
// Non-text pairs that must reach 3:1: the focus ring and the accent marks.
const UI_PAIRS: [string, string][] = [
  ["focus", "raised"],
  ["focus", "panel"],
  ["accent", "panel"],
  ["accent", "raised"],
];
// A field's boundary (R6_Borders) on every surface a field sits on: bg,
// panel, raised and a selected row (accent-soft); 3:1 (WCAG 1.4.11).
const FIELD_PAIRS: [string, string][] = SURFACES.map((bg): [string, string] => ["border-control", bg]);
// The checked segment's cue, an inset accent ring, on the segment's surface.
const SEGMENT_CUE: [string, string][] = [["accent", "raised"]];

// The declarations of one rule of app.css, found by its exact selector text.
function ruleOf(css: string, selector: string): string {
  const at = css.indexOf(`\n${selector} {`);
  if (at < 0) throw new Error(`app.css has no rule "${selector}"`);
  const open = css.indexOf("{", at);
  return css.slice(open + 1, css.indexOf("}", open));
}

function failures(mode: Mode, pairs: [string, string][], min: number): string[] {
  return PALETTES.flatMap((p) => {
    const t = tokenValues(tokensCss, p, mode);
    return pairs
      .map(([fg, bg]) => [fg, bg, contrast(t[`--ig-ui-${fg}`] ?? "", t[`--ig-ui-${bg}`] ?? "")] as const)
      .filter(([, , r]) => r < min)
      .map(([fg, bg, r]) => `${p.id} ${mode}: ${fg} on ${bg} is ${r.toFixed(2)}:1`);
  });
}

describe("palettes", () => {
  it("are data: each names a plot scheme the engine offers and token sets the generated file holds", () => {
    const plot = (registry as Registry).commands.find((c) => c.name === "analysis.plot");
    const schemes = (plot?.schema.properties["scheme"] as { enum?: unknown[] } | undefined)?.enum ?? [];
    for (const p of PALETTES) {
      expect(schemes, p.id).toContain(p.scheme);
      for (const mode of ["light", "dark"] as const) expect(tokensCss.includes(`${tokenSelector(p.tokenSet, mode)} {`), `${p.id} ${mode}`).toBe(true);
    }
    expect(paletteOf("ion_gym").tokenSet).toBeNull();
    expect(() => paletteOf("neon")).toThrow(/palette "neon" is not in the palette registry/);
  });

  it("the dark tokens meet WCAG AA: text 4.5:1 (faint included), focus ring and accent 3:1", () => {
    expect(failures("dark", [...TEXT_PAIRS, ...SURFACES.slice(0, 3).map((bg): [string, string] => ["faint", bg])], 4.5)).toEqual([]);
    expect(failures("dark", UI_PAIRS, 3)).toEqual([]);
  });

  it("the light tokens meet WCAG AA for text and the focus ring", () => {
    expect(failures("light", TEXT_PAIRS, 4.5)).toEqual([]);
    expect(failures("light", UI_PAIRS, 3)).toEqual([]);
  });

  it("a field's boundary is border-control, 3:1 on every surface it sits on in both themes; a disabled field keeps border-strong", () => {
    expect(failures("light", FIELD_PAIRS, 3)).toEqual([]);
    expect(failures("dark", FIELD_PAIRS, 3)).toEqual([]);
    expect(ruleOf(appCss, 'input[type="text"],\ninput:not([type]),\nselect,\ntextarea')).toContain("solid var(--ig-ui-border-control);");
    expect(ruleOf(appCss, "input:disabled,\nselect:disabled,\ntextarea:disabled")).toContain("border-color: var(--ig-ui-border-strong);");
  });

  it("a checked segment carries an inset accent ring, 3:1 on its surface in both themes", () => {
    expect(failures("light", SEGMENT_CUE, 3)).toEqual([]);
    expect(failures("dark", SEGMENT_CUE, 3)).toEqual([]);
    expect(ruleOf(appCss, ".segmented .radio:has(input:checked)")).toContain("box-shadow: inset 0 0 0 var(--hair) var(--ig-ui-accent);");
  });

  it("the dark set overrides the light one only where it gives a value", () => {
    const light = tokenValues(tokensCss, paletteOf("ion_gym"), "light");
    const dark = tokenValues(tokensCss, paletteOf("ion_gym"), "dark");
    expect(dark["--ig-ui-font"]).toBe(light["--ig-ui-font"]);
    expect(dark["--ig-ui-bg"]).not.toBe(light["--ig-ui-bg"]);
  });
});

describe("text size", () => {
  const scaleVar = () => document.documentElement.style.getPropertyValue("--ig-ui-scale");
  const value = () => within(screen.getByRole("group", { name: "Text size" })).getByText(/%$/).textContent;

  it("Ctrl/Cmd +, =, − and 0 change and reset it, holding back the browser's zoom", async () => {
    const { store, mock } = await setup();
    expect(scaleVar()).toBe("1");
    // fireEvent returns false when the handler called preventDefault.
    expect(fireEvent.keyDown(window, { key: "=", ctrlKey: true })).toBe(false);
    expect(value()).toBe("105%");
    expect(fireEvent.keyDown(window, { key: "+", metaKey: true, shiftKey: true })).toBe(false);
    expect(value()).toBe("110%");
    expect(scaleVar()).toBe("1.1");
    expect(fireEvent.keyDown(window, { key: "-", ctrlKey: true })).toBe(false);
    expect(value()).toBe("105%");
    expect(fireEvent.keyDown(window, { key: "0", ctrlKey: true })).toBe(false);
    expect(value()).toBe("100%");
    expect((await lastSave(store, mock)).prefs["textScale"]).toBe(100);
  });

  it("works from a text field too, and plain keys there type as usual", async () => {
    const { user } = await setup();
    const field = within(await openShow(user)).getByLabelText("Fixed grid spacing in mm");
    field.focus();
    expect(fireEvent.keyDown(field, { key: "=", ctrlKey: true })).toBe(false);
    expect(value()).toBe("105%");
    expect(fireEvent.keyDown(field, { key: "0" })).toBe(true);
    expect(value()).toBe("105%");
  });

  it("the top bar's A− and A+ step it and stop at 80 and 150 %, saying why", async () => {
    const { user } = await setup();
    const smaller = screen.getByRole("button", { name: "Smaller text (Ctrl minus)" });
    const larger = screen.getByRole("button", { name: "Larger text (Ctrl plus)" });
    for (let i = 0; i < 6; i += 1) await user.click(smaller);
    expect(value()).toBe("80%");
    expect(smaller.getAttribute("aria-disabled")).toBe("true");
    expect(smaller.getAttribute("title")).toBe("the text is at its smallest, 80%");
    act(() => {
      fireEvent.keyDown(window, { key: "0", ctrlKey: true });
    });
    for (let i = 0; i < 12; i += 1) await user.click(larger);
    expect(value()).toBe("150%");
    expect(larger.getAttribute("aria-disabled")).toBe("true");
  });
});

describe("preferences, appearance", () => {
  it("a version-1 record this browser kept is migrated with its values kept and carried into the engine's profile as version 4, without a notice", async () => {
    const v1 = {
      version: 1,
      theme: "dark",
      inspector: "right",
      viewLayout: "single",
      singleView: "main",
      perWorkspaceLayout: true,
      grid: { style: "off", spacing: "auto" },
      precision: 6,
    };
    localStorage.setItem(PREFS_KEY, JSON.stringify(v1));
    const { store, mock } = await setup();
    expect(store.getState().prefs).toMatchObject({ ...v1, version: 4, palette: "ion_gym", textScale: 100, plotTextScale: 100 });
    expect((await lastSave(store, mock)).prefs).toMatchObject({ ...v1, version: 4, palette: "ion_gym", textScale: 100, plotTextScale: 100 });
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(screen.queryByRole("status", { name: "Notices" })).toBeNull();
  });

  it("the Appearance section sets the theme, offers the plot colors in light and dark, and sets the text size", async () => {
    const { user } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    expect(within(dialog).getByRole("button", { name: "Appearance" }).getAttribute("aria-current")).toBe("page");
    const theme = within(dialog).getByRole("group", { name: "Theme" });
    // the core themes and Follow the system, then the imported ones under their own label
    expect(within(theme).getAllByRole("radio").map((r) => r.getAttribute("aria-label"))).toEqual([
      "Light",
      "Dark",
      "Electric Bugaloo",
      "Slate CAD",
      "Blueprint",
      "Paper",
      "Follow the system",
      "KiCad 2020",
      "Outrun Dark",
      "Gruvbox Dark Hard",
      "Monokai",
      "Solarized Dark",
      "GitHub Light Colorblind",
      "Gruvbox Light Hard",
    ]);
    expect(theme.querySelector('[data-theme-group="imported"]')).not.toBeNull();
    await user.click(within(theme).getByRole("radio", { name: "Dark" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    const plotColors = within(dialog).getByRole("group", { name: "Plot colors" });
    expect(within(plotColors).getAllByRole("radio").map((r) => r.getAttribute("value"))).toEqual(PALETTES.map((p) => p.id));
    expect(within(plotColors).getByRole("radio", { name: "ion_gym (default)" })).toBeTruthy();
    // the note under the palettes is the engine's (theme_tokens.json
    // palettes.help, board R11 Offline palette note): what the palette
    // colors, the paths through Path palette, and what keeps its own colors
    const note = plotColors.querySelector("[data-palette-help]")?.textContent;
    expect(note).toBe(themeTokens.palettes.help);
    expect(note).toMatch(/Ion paths take them too while Path palette is “Same as plot palette”/);
    expect(Array.from(dialog.querySelectorAll("[data-preview-mode]")).map((f) => f.getAttribute("data-preview-mode"))).toEqual(PALETTES.flatMap(() => ["light", "dark"]));
    expect(document.documentElement.hasAttribute("data-palette")).toBe(false);
    const slider = within(dialog).getByRole("slider", { name: "Text size" }) as HTMLInputElement;
    expect([slider.min, slider.max, slider.step, slider.value]).toEqual(["80", "150", "5", "100"]);
    fireEvent.change(slider, { target: { value: "125" } });
    expect(document.documentElement.style.getPropertyValue("--ig-ui-scale")).toBe("1.25");
    await user.click(dialog.querySelector<HTMLElement>('[data-action="reset-text-size"]')!);
    expect(slider.value).toBe("100");
  });
});

describe("plot and view text (R9_Plot_text)", () => {
  const rootVar = (name: string) => document.documentElement.style.getPropertyValue(name);
  it("has its own row under Text size, sets the views' scale alone, and resets to 100%", async () => {
    const { user, store, mock } = await setup();
    await chooseAppMenu(user, "Preferences");
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const row =dialog.querySelector<HTMLElement>('[data-pref="plot-text"]')!;
    const slider = within(row).getByRole("slider", { name: "Plot and view text" }) as HTMLInputElement;
    expect([slider.min, slider.max, slider.step, slider.value]).toEqual(["80", "200", "10", "100"]);
    expect(row.textContent).toContain("Text in plots, views and Capture (ticks, axis names, labels, captions, legends), 80 to 200%. Separate from Text size above.");
    expect(dialog.textContent).toContain("Scales the interface’s text and controls, 80 to 150%.");
    // the row comes after Text size
    const textSize = within(dialog).getByRole("slider", { name: "Text size" });
    expect(textSize.compareDocumentPosition(slider) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const reset = within(row).getByRole("button", { name: "Reset to 100%" });
    expect(reset.getAttribute("aria-disabled")).toBe("true");
    expect(rootVar("--ig-plot-scale")).toBe("1");
    fireEvent.change(slider, { target: { value: "160" } });
    expect(rootVar("--ig-plot-scale")).toBe("1.6");
    expect(rootVar("--ig-ui-scale")).toBe("1");
    expect(within(row).getByText("160%")).toBeTruthy();
    expect((await lastSave(store, mock)).prefs["plotTextScale"]).toBe(160);
    await user.click(reset);
    expect(slider.value).toBe("100");
    expect(rootVar("--ig-plot-scale")).toBe("1");
  });

  it("starts at the viewer's Text size when a version-2 record is read, rounded up to its 10% steps", async () => {
    const v2 = {
      version: 2,
      theme: "light",
      inspector: "left",
      viewLayout: "single",
      singleView: "main",
      perWorkspaceLayout: true,
      grid: { style: "dots", spacing: "auto" },
      precision: 4,
      palette: "ion_gym",
      textScale: 125,
    };
    localStorage.setItem(PREFS_KEY, JSON.stringify(v2));
    const { store, mock } = await setup();
    expect(store.getState().prefs).toMatchObject({ ...v2, version: 4, plotTextScale: 130 });
    expect((await lastSave(store, mock)).prefs).toMatchObject({ ...v2, version: 4, plotTextScale: 130 });
    expect(rootVar("--ig-ui-scale")).toBe("1.25");
    expect(rootVar("--ig-plot-scale")).toBe("1.3");
    expect(screen.queryByRole("status", { name: "Notices" })).toBeNull();
    // from then on the two are separate
    act(() => store.getState().setPrefs({ textScale: 80 }));
    expect(store.getState().prefs.plotTextScale).toBe(130);
    expect(rootVar("--ig-plot-scale")).toBe("1.3");
  });

  it("the views' text reads the plot sizes, floored at the engine's smallest size", () => {
    expect(tokensCss).toContain("--ig-plot-size-min: 9px;");
    expect(scaleCss).toContain("--sc-plot-xs: max(var(--ig-plot-size-min), calc(var(--ig-ui-size-xs) * var(--ig-plot-scale)));");
    expect(scaleCss).toContain("--sc-plot-sm: max(var(--ig-plot-size-min), calc(var(--ig-ui-size-sm) * var(--ig-plot-scale)));");
    for (const [selector, size] of [
      [".view-tick", "xs"],
      [".view-axis-name", "sm"],
      [".view-mark-label", "xs"],
      [".view-label", "sm"],
      [".view-legend-row", "sm"],
      [".pe-tick", "xs"],
      [".pe-axis-title", "sm"],
      [".pe-legend", "sm"],
    ] as const) {
      expect(ruleOf(appCss, selector), selector).toContain(`font-size: var(--sc-plot-${size});`);
    }
  });

  // board R11_Plot_text_clipping, Q2: the box grows by the names' size over
  // the base size, the arms stay 16 px, so every name stays inside it
  it("the 3-D view's axis triad grows its box and origin with its names, never below the base size", async () => {
    expect([80, 100, 150, 200].map(triadScale)).toEqual([1, 1, 1.5, 2]);
    const { store } = await setup();
    const triad = () => document.querySelector(".view-triad") as SVGSVGElement | null;
    await waitFor(() => expect(triad()).not.toBeNull());
    expect([triad()?.getAttribute("width"), triad()?.getAttribute("height")]).toEqual(["72", "56"]);
    act(() => store.getState().setPrefs({ plotTextScale: 200 }));
    expect([triad()?.getAttribute("width"), triad()?.getAttribute("height")]).toEqual(["144", "112"]);
    // every arm starts at the scaled origin; every name, at 22 px, inside the box
    const arms = [...(triad()?.querySelectorAll("path") ?? [])].map((p) => p.getAttribute("d") ?? "");
    expect(arms.length).toBeGreaterThan(0);
    for (const d of arms) expect(d.startsWith(`M${TRIAD_BOX.x0 * 2} ${TRIAD_BOX.y0 * 2}l`)).toBe(true);
    const font = 22;
    for (const t of triad()?.querySelectorAll("text") ?? []) {
      const x = Number(t.getAttribute("x"));
      const y = Number(t.getAttribute("y"));
      const half = labelWidth(t.textContent ?? "", font) / 2;
      expect(x - half, t.textContent ?? "").toBeGreaterThanOrEqual(0);
      expect(x + half, t.textContent ?? "").toBeLessThanOrEqual(144);
      expect(y - 0.75 * font, t.textContent ?? "").toBeGreaterThanOrEqual(0);
      expect(y, t.textContent ?? "").toBeLessThanOrEqual(112);
    }
  });
});
