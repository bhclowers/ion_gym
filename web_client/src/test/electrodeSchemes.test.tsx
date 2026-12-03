// The electrodes' DC voltage scale and fill set (Preferences › Appearance ›
// Electrode colors): two rows chosen apart, the engine's choices with
// Teal–orange the default of both, ⚠ on a blue pole with the engine's note,
// the neutral row under them; a choice asks view.scene again with
// electrode_scheme and the views draw the engine's answer; Capture sends
// it; the Colors menu's foot names the schemes with a link to Preferences;
// in Electric Bugaloo both rows are disabled with the engine's reason.
// Every word, strip and color is the engine's (the generated
// fieldColors.json; view.scene). On the mock transport with the recorded
// toy-deck fixtures (the r-z lens, and its scene asked again with coolwarm,
// then with Plotly too, as the recorder asks it).

import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import { SCHEMES, SCHEME_KINDS, schemeArgsOf } from "../state/colorChoices";
import { metalLookOf, metalOpacityOf } from "../state/pathLook";
import { MODE_LABEL } from "../theme/palettes";
import type { ColorsMeta } from "../viewport/sceneTypes";
import { chooseAppMenu, okFixture, requestsTo, setup } from "./helpers";

type SceneResult = Record<string, unknown> & { geometry_id: string; views: { id: string; label: string; kind: string; enabled: boolean }[]; electrode_colors: ColorsMeta };
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: SceneResult }).result;
const scene = resultOf("view_scene");
const primary = scene.views.find((v) => v.enabled && v.kind !== "3d")!;
const askedOf = (name: string) => (recordedFixtures[name]?.request.body?.args ?? {}) as Record<string, unknown>;

const fieldset = () => document.querySelector<HTMLElement>('[data-pref="electrode-colors"]');
const rowOf = (kind: string) => fieldset()?.querySelector<HTMLElement>(`[data-scheme-kind="${kind}"]`) ?? null;

async function drawn(extra: Fixture[] = []) {
  const ctx = await setup({ extra });
  await screen.findByRole("figure", { name: `${primary.label} view` });
  return ctx;
}

async function openPrefs(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await chooseAppMenu(user, "Preferences");
  await screen.findByRole("dialog", { name: "Preferences" });
  await waitFor(() => expect(fieldset()).not.toBeNull());
  return fieldset()!;
}

describe("Preferences › Appearance › Electrode colors", () => {
  it("two rows of the engine's choices, Teal–orange the default of both; coolwarm (⚠) then Plotly ask view.scene with electrode_scheme, and the views draw the engine's answer", async () => {
    const { mock, store, user } = await drawn();
    const el = await openPrefs(user);
    expect(el.querySelector("legend")?.textContent).toContain(SCHEMES.label);
    for (const kind of SCHEME_KINDS) {
      const row = SCHEMES.rows[kind];
      const radios = within(rowOf(kind)!).getAllByRole("radio") as HTMLInputElement[];
      expect(radios.map((r) => r.value)).toEqual(row.choices.map((c) => c.id));
      expect(radios.filter((r) => r.checked).map((r) => r.value)).toEqual([row.default]);
      expect(row.default).toBe("teal");
    }
    // the neutral row sits under the two rows
    expect(el.querySelector('[data-pref="electrode-neutral"]')).not.toBeNull();
    // ⚠ on the blue poles only, as the engine warns them (Light, Graphite)
    const light = SCHEMES.modes.light;
    if (!light.enabled) throw new Error("Light offers no electrode scheme");
    const warned = Array.from(rowOf("dc")!.querySelectorAll<HTMLElement>("[data-scheme]")).filter((c) => c.querySelector("[data-scheme-warn]") !== null).map((c) => c.dataset["scheme"]);
    expect(warned).toEqual(SCHEMES.rows.dc.choices.map((c) => c.id).filter((id) => light.dc[id]?.["graphite"]?.warn));
    expect(warned).toEqual(["coolwarm", "seismic", "vik"]);
    const sent = requestsTo(mock, "view.scene").length;
    await user.click(rowOf("dc")!.querySelector<HTMLInputElement>('[data-scheme="coolwarm"] input')!);
    const asked = askedOf("view_scene_electrode_scheme_dc");
    expect(asked).toEqual({ have: scene.geometry_id, electrode_scheme: { dc: "coolwarm" } });
    await waitFor(() => expect(requestsTo(mock, "view.scene").slice(sent)).toEqual([asked]));
    expect(rowOf("dc")!.querySelector("[data-scheme-note]")?.textContent).toBe(light.dc["coolwarm"]?.["graphite"]?.text);
    expect(rowOf("dc")!.querySelector("[data-scheme-note]")?.classList.contains("note-warn")).toBe(true);
    await user.click(rowOf("fills")!.querySelector<HTMLInputElement>('[data-scheme="plotly"] input')!);
    const both = askedOf("view_scene_electrode_scheme");
    expect(both).toEqual({ have: scene.geometry_id, electrode_scheme: { dc: "coolwarm", fills: "plotly" } });
    await waitFor(() => expect(requestsTo(mock, "view.scene").slice(sent)).toEqual([asked, both]));
    expect(store.getState().prefs.electrodeScheme).toEqual({ dc: "coolwarm", fills: "plotly" });
    // the views hold the engine's answer: its legends name the schemes
    const answer = resultOf("view_scene_electrode_scheme").electrode_colors;
    await waitFor(() => expect(store.getState().viewScene?.scene?.electrode_colors?.legends?.dc_voltage.title).toBe(answer.legends!.dc_voltage.title));
    expect(answer.legends!.dc_voltage.title).toContain("coolwarm (matplotlib)");
    expect(answer.legends!.each.title).toContain("Plotly (plotly)");
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("Electric Bugaloo: both rows are disabled with the engine's reason and offer nothing; the neutral row too", async () => {
    const { user } = await drawn();
    await user.click(screen.getByRole("button", { name: `Switch to the ${MODE_LABEL.bugaloo} theme` }));
    const el = await openPrefs(user);
    const b = SCHEMES.modes.bugaloo;
    expect(b.enabled).toBe(false);
    expect(b.reason).toMatch(/^Electric Bugaloo keeps its own electrode colors/);
    for (const kind of SCHEME_KINDS) {
      const row = rowOf(kind)!;
      expect(row.getAttribute("aria-disabled")).toBe("true");
      expect(row.querySelector("[data-scheme-reason]")?.textContent).toBe(b.reason);
      expect(within(row).queryAllByRole("radio")).toEqual([]);
    }
    expect(el.querySelector('[data-pref="electrode-neutral"]')?.getAttribute("aria-disabled")).toBe("true");
  });

  it("Capture sends the schemes chosen, and the Colors menu's foot names them with its link to Preferences", async () => {
    const menu = scene["field_layer"] as { defaults: Record<string, unknown> };
    const d = menu.defaults;
    const sceneDraw = scene["draw"] as { default: string };
    const args = {
      draw: sceneDraw.default,
      opacity: metalOpacityOf(metalLookOf(undefined)),
      colors: scene.electrode_colors.default,
      electrode_scheme: { dc: "coolwarm", fills: "plotly" },
      views: scene.views.map((v) => v.id),
      paths: true,
      scheme: "ion_gym",
      path_palette: "same",
      text_scale: 1,
      theme: "light",
      field_layer: { quantity: d["quantity"], drive: d["drive"], range: d["range"], lines: d["lines"], contours: d["contours"], shading: d["shading"] },
    };
    const path = "<outputs>/figures/view_capture.png";
    const { mock, user } = await drawn([okFixture("view.capture", args, { path, note: "drawn", replaced: false })]);
    const el = await openPrefs(user);
    await user.click(el.querySelector<HTMLInputElement>('[data-scheme-kind="dc"] [data-scheme="coolwarm"] input')!);
    await user.click(el.querySelector<HTMLInputElement>('[data-scheme-kind="fills"] [data-scheme="plotly"] input')!);
    await user.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(requestsTo(mock, "view.scene").at(-1)).toEqual(askedOf("view_scene_electrode_scheme")));
    expect(schemeArgsOf({ electrodeScheme: { dc: "coolwarm", fills: "plotly" } })).toEqual({ electrode_scheme: { dc: "coolwarm", fills: "plotly" } });
    expect(schemeArgsOf({ electrodeScheme: { dc: "teal" } })).toEqual({});
    // the Colors menu's foot: the engine's words and the link
    await user.click(await screen.findByRole("button", { name: /^Colors: / }));
    const colors = await screen.findByRole("dialog", { name: "Colors" });
    const answer = resultOf("view_scene_electrode_scheme").electrode_colors.scheme!;
    await waitFor(() => expect(colors.querySelector("[data-colors-scheme]")?.textContent).toBe(`${answer.foot.text} · ${answer.foot.link}`));
    const link = within(colors).getByRole("button", { name: answer.foot.link });
    expect(link.getAttribute("title")).toBe(answer.foot.title);
    await user.click(link);
    await screen.findByRole("dialog", { name: "Preferences" });
    await waitFor(() => expect(fieldset()).not.toBeNull());
    await user.click(screen.getByRole("button", { name: "Done" }));
    // Capture sends them
    await user.click(screen.getByRole("button", { name: "Capture" }));
    await waitFor(() => expect(mock.requests.some((r) => r.method === "GET" && r.path.startsWith("/api/download/mock-"))).toBe(true));
    expect(requestsTo(mock, "view.capture")).toEqual([args]);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });
});
