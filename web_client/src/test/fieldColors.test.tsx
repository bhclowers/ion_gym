// Field colors and independent palettes (boards R7 Dark field, R7
// Palettes): the Preferences rows (Path palette, Magnitude and Signed
// scales; remembered, no request), the Field menu's Shading and Contours
// switches with their defaults, the opacity stepper and its engine note,
// the Show group's one-click toggles and the S and C keys, the Change… link,
// and paths by mass in the path palette. On the mock transport with the
// recorded toy-deck fixtures; jsdom has no WebGL, so these read what the
// tab says, holds and asks, not what the canvas draws.

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import { FIELD_CONTROLS, PATH_PALETTES, SCALES, contourInkOf, opacityNote, pathPalette, withPathPalette } from "../state/colorChoices";
import { defaultPrefs, validatePrefs } from "../state/prefs";
import { PALETTES } from "../theme/palettes";
import { chooseAppMenu, lastSave, notSaves, openShow, requestsTo, setup } from "./helpers";

type FieldResult = { legend: { name: string; lines_text: string } };
const field = (recordedFixtures["view_field"]?.response as { result: FieldResult }).result;
const scene = (recordedFixtures["view_scene"]?.response as { result: { views: { label: string; kind: string; enabled: boolean }[]; draw: { default: string; overlay: Record<string, { label: string }> } } }).result;
const primary = scene.views.find((v) => v.enabled && v.kind !== "3d") as { label: string };
// Show's overlay toggle under the Draw the views open on (board R19: the
// other drawing's outline, in the engine's words)
const overlay = scene.draw.overlay[scene.draw.default]!.label;

const legend = () => document.querySelector(".view-legend-row")?.textContent ?? "";
const fieldButton = () => screen.getByRole("button", { name: /^Field: / });
// the Show menu's layers (board R19 part 2: Show is a toolbar menu)
const show = () => within(screen.getByRole("dialog", { name: "Show" })).getByRole("group", { name: "Layers" });

async function drawn() {
  const ctx = await setup();
  await screen.findByRole("figure", { name: `${primary.label} view` });
  await waitFor(() => expect(legend()).toContain(field.legend.name));
  return ctx;
}

async function openMenu(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await user.click(fieldButton());
  return screen.getByRole("dialog", { name: "Field layer" });
}

async function openAppearance(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await chooseAppMenu(user, "Preferences");
  return screen.findByRole("dialog", { name: "Preferences" });
}

describe("Preferences › Appearance: the path palette and the field scales", () => {
  it("each row opens on the engine's default, offers its choices in light and dark, and is kept with no request", async () => {
    const { mock, store, user } = await drawn();
    const dialog = await openAppearance(user);
    const paths = within(dialog).getByRole("group", { name: PATH_PALETTES.label });
    expect(within(paths).getAllByRole("radio").map((r) => r.getAttribute("value"))).toEqual(PATH_PALETTES.choices.map((c) => c.id));
    expect((within(paths).getByRole("radio", { name: "Same as plot palette" }) as HTMLInputElement).checked).toBe(true);
    expect(paths.querySelectorAll('[data-cc-mode="light"]').length).toBe(PATH_PALETTES.choices.length);
    expect(paths.querySelectorAll('[data-cc-mode="dark"]').length).toBe(PATH_PALETTES.choices.length);
    const scales = within(dialog).getByRole("group", { name: "Field scales" });
    const magnitude = within(scales).getByRole("radiogroup", { name: /^Magnitude/ });
    const signed = within(scales).getByRole("radiogroup", { name: /^Signed/ });
    // the core maps, then the imported ones under their own label
    expect(within(magnitude).getAllByRole("radio").map((r) => r.getAttribute("value"))).toEqual(["plasma", "viridis", "cividis", "gnuplot2", "turbo", "imola"]);
    expect(within(signed).getAllByRole("radio").map((r) => r.getAttribute("value"))).toEqual(["blue_red", "purple_orange", "seismic", "vik"]);
    expect(magnitude.querySelector('[data-choice-group="imported"]')).not.toBeNull();
    expect((within(magnitude).getByRole("radio", { name: "plasma" }) as HTMLInputElement).checked).toBe(true);
    expect((within(signed).getByRole("radio", { name: "Blue–red" }) as HTMLInputElement).checked).toBe(true);
    // every choice in its light and its dark version, the engine's stops
    expect(within(magnitude).getByRole("img", { name: `viridis, dark: ${SCALES.magnitude.choices[1]!.dark[0]} to #fde725` })).toBeTruthy();
    const sent = mock.requests.length;
    await user.click(within(paths).getByRole("radio", { name: "Okabe–Ito" }));
    await user.click(within(magnitude).getByRole("radio", { name: "viridis" }));
    await user.click(within(signed).getByRole("radio", { name: "Purple–orange" }));
    // nothing asked of the engine but the profile's save
    expect(notSaves(mock.requests.slice(sent))).toEqual([]);
    expect(store.getState().prefs).toMatchObject({ pathPalette: "okabe_ito", magnitudeScale: "viridis", signedScale: "purple_orange" });
    expect((await lastSave(store, mock)).prefs).toMatchObject({ pathPalette: "okabe_ito", magnitudeScale: "viridis", signedScale: "purple_orange" });
    // the Field menu names the chosen signed scale for the potential
    expect(fieldButton().textContent).toBe("Field: Potential · Purple–orange");
  });

  it("a stored choice the engine does not offer is refused by name, and the defaults apply", () => {
    for (const [key, bad] of [["pathPalette", "Plotly"], ["magnitudeScale", "inferno"], ["signedScale", "teal_brown"]] as const) {
      const v = validatePrefs({ ...defaultPrefs(), [key]: bad });
      expect(v.ok).toBe(false);
      if (!v.ok) expect(v.problem).toContain(JSON.stringify(bad));
    }
    expect(validatePrefs({ ...defaultPrefs(), pathPalette: "deep", magnitudeScale: "cividis", signedScale: "blue_red" }).ok).toBe(true);
  });
});

describe("the Field menu: Shading and Contours apart", () => {
  it("opens on the defaults: shading off, contours on with 8 lines, opacity 0.85; both off reads Field: Off and asks nothing", async () => {
    const { mock, user } = await drawn();
    expect(fieldButton().textContent).toBe("Field: Potential · Blue–red");
    const menu = await openMenu(user);
    const shading = within(menu).getByRole("switch", { name: "Shading" });
    const contours = within(menu).getByRole("switch", { name: "Contours" });
    expect([shading.getAttribute("aria-checked"), contours.getAttribute("aria-checked")]).toEqual(["false", "true"]);
    expect(within(menu).getByRole("group", { name: "Contour lines" }).textContent).toContain(String(FIELD_CONTROLS.contours.lines.default));
    const opacity = within(menu).getByRole("group", { name: "Shading opacity" });
    expect(opacity.textContent).toContain("0.85");
    expect(opacity.getAttribute("aria-disabled")).toBe("true");
    expect(menu.querySelector("[data-ink-note]")?.textContent).toBe(FIELD_CONTROLS.contours.ink_note.scale);
    expect(within(menu).getByRole("radiogroup", { name: "Quantity" })).toBeTruthy();
    expect(menu.querySelector("[data-scale-name]")?.textContent).toBe("Blue–red");
    // contours off: the legend drops the lines; both off: the layer is off
    await user.click(contours);
    expect(legend()).not.toContain(field.legend.lines_text);
    expect(fieldButton().textContent).toBe("Field: Off");
    expect(document.querySelector('[data-field="drawn"]')).toBeNull();
    await user.click(shading);
    expect(fieldButton().textContent).toBe("Field: Potential · Blue–red");
    expect(menu.querySelector("[data-ink-note]")?.textContent).toBe("");
    expect(requestsTo(mock, "view.field")).toEqual([{}]);
  });

  it("the opacity stepper walks the engine's steps while shading is on, with the engine's note for each", async () => {
    const { user } = await drawn();
    const menu = await openMenu(user);
    const opacity = () => within(menu).getByRole("group", { name: "Shading opacity" });
    const note = () => menu.querySelector(".field-op-note");
    const off = opacityNote("signed", 0.85)!;
    expect(note()?.textContent).toBe(`${FIELD_CONTROLS.shading.off_note} ${off.text}`);
    // shading off: the stepper does nothing
    await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
    expect(opacity().textContent).toContain("0.85");
    await user.click(within(menu).getByRole("switch", { name: "Shading" }));
    expect(opacity().getAttribute("aria-disabled")).toBeNull();
    expect(note()?.textContent).toBe(off.text);
    expect(note()?.hasAttribute("data-warn")).toBe(true);
    const steps = FIELD_CONTROLS.shading.opacity.steps;
    for (let k = steps.indexOf(0.85) - 1; k >= 0; k -= 1) {
      await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
      expect(opacity().textContent).toContain(steps[k]!.toFixed(2));
      expect(note()?.textContent).toBe(opacityNote("signed", steps[k]!)!.text);
    }
    await user.click(within(menu).getByRole("button", { name: "Less opaque" }));
    expect(opacity().textContent).toContain("0.25");
    for (let k = 0; k < steps.length + 1; k += 1) await user.click(within(menu).getByRole("button", { name: "More opaque" }));
    expect(opacity().textContent).toContain("1.00");
    expect(note()?.textContent).toBe(opacityNote("signed", 1)!.text);
    expect(menu.querySelector("[data-ink-note]")?.textContent).toBe(FIELD_CONTROLS.contours.ink_note.ink);
  });

  it("Change… opens Preferences at the field scales", async () => {
    const { user } = await drawn();
    const menu = await openMenu(user);
    await user.click(within(menu).getByRole("button", { name: "Change…" }));
    const dialog = await screen.findByRole("dialog", { name: "Preferences" });
    const scales = within(dialog).getByRole("group", { name: "Field scales" });
    await waitFor(() => expect(scales.hasAttribute("data-flash")).toBe(true));
    expect(document.activeElement).toBe(within(scales).getByRole("radio", { name: "plasma" }));
    expect(screen.queryByRole("dialog", { name: "Field layer" })).toBeNull();
  });
});

describe("one click or one key: the Show group and S and C", () => {
  it("Shading and Contours sit in Show beside Paths; the buttons and the keys switch the menu's setting and send nothing", async () => {
    const { mock, user } = await drawn();
    await openShow(user);
    const names = within(show()).getAllByRole("button").map((b) => b.getAttribute("aria-label") ?? b.textContent);
    expect(names.slice(0, 3)).toEqual(["Shading", "Contours", overlay]);
    const shading = within(show()).getByRole("button", { name: "Shading" });
    const contours = within(show()).getByRole("button", { name: "Contours" });
    expect([shading.getAttribute("aria-pressed"), contours.getAttribute("aria-pressed")]).toEqual(["false", "true"]);
    expect([shading.getAttribute("aria-keyshortcuts"), contours.getAttribute("aria-keyshortcuts")]).toEqual(["S", "C"]);
    const sent = mock.requests.length;
    await user.click(shading);
    expect(shading.getAttribute("aria-pressed")).toBe("true");
    // the keys, while a view has the focus
    within(await screen.findByRole("figure", { name: `${primary.label} view` })).getByRole("group").focus();
    await user.keyboard("c");
    expect(contours.getAttribute("aria-pressed")).toBe("false");
    await user.keyboard("s");
    expect(shading.getAttribute("aria-pressed")).toBe("false");
    expect(fieldButton().textContent).toBe("Field: Off");
    await user.keyboard("C");
    expect(contours.getAttribute("aria-pressed")).toBe("true");
    // the menu's switch is the same setting
    const menu = await openMenu(user);
    expect(within(menu).getByRole("switch", { name: "Contours" }).getAttribute("aria-checked")).toBe("true");
    expect(mock.requests.slice(sent)).toEqual([]);
  });

  it("a text field takes S and C", async () => {
    const { user } = await drawn();
    await user.click(within(await openShow(user)).getByLabelText("Fixed grid spacing in mm"));
    await user.keyboard("sc");
    const shading = within(show()).getByRole("button", { name: "Shading" });
    expect(shading.getAttribute("aria-pressed")).toBe("false");
    expect(within(show()).getByRole("button", { name: "Contours" }).getAttribute("aria-pressed")).toBe("true");
  });
});

describe("colors the client picks, never makes", () => {
  it("paths by mass take the path palette's slot k; 'Same' follows the plot palette; the no-mass series keeps the engine's", async () => {
    const paths = (recordedFixtures["view_paths"]?.response as { result: { color_by: string; series_info: { key: string; label: string; color: { light: string; dark: string } }[] } }).result;
    const choices = { plotPalette: "deep", pathPalette: "same", magnitude: "plasma", signed: "blue_red" };
    const deep = PALETTES.find((p) => p.id === "deep")!;
    expect(pathPalette("dark", choices)).toEqual(deep.dark);
    const unknown = { key: "unknown", label: "no recorded mass", color: { light: "#8a8984", dark: "#9a9992" } };
    const got = withPathPalette({ ...paths, series_info: [...paths.series_info, unknown] }, { ...choices, pathPalette: "okabe_ito" })!;
    const oi = PALETTES.find((p) => p.id === "okabe_ito")!;
    expect(got.series_info.map((s) => s.color.light)).toEqual([...paths.series_info.map((_s, k) => oi.light[k]), unknown.color.light]);
    expect(withPathPalette({ ...paths, color_by: "fate" }, choices)).toEqual({ ...paths, color_by: "fate" });
    // drawn: the paths legend shows the path palette, not the plot palette
    const { user } = await drawn();
    const swatch = () => (document.querySelector(".view-swatch-line") as HTMLElement | null)?.style.borderTopColor;
    await waitFor(() => expect(swatch()).toBeTruthy());
    const rgb = (hex: string) => `rgb(${[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(", ")})`;
    expect(swatch()).toBe(rgb(PALETTES[0]!.light[0]!));
    const dialog = await openAppearance(user);
    await user.click(within(within(dialog).getByRole("group", { name: PATH_PALETTES.label })).getByRole("radio", { name: "Deep" }));
    expect(swatch()).toBe(rgb(deep.light[0]!));
  });

  it("contours over shading take the engine's per-level ink for the step, nearest stop", () => {
    const c = SCALES.signed.choices[0]!;
    const ink = contourInkOf("signed", "dark", 0.85)!;
    expect(ink(0)).toBe(c.inks.dark[4]![0]);
    expect(ink(0.5)).toBe(c.inks.dark[4]![5]);
    expect(ink(0.96)).toBe(c.inks.dark[4]![10]);
    expect(contourInkOf("signed", "dark", 0.5)).toBeNull();
  });
});
