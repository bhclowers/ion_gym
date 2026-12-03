// A color per legend entry (board R22 part B): under Colors › Each
// electrode a legend swatch is a button opening its popover (the entry's
// title and scope, the family's eight and the neutral, Custom, the engine's
// note, Reset to the palette); a pick is sent with view.scene (have, the
// picks, the path palette) and drawn from the engine's answer: the "· your
// color" mark, the swatch in the picked color, a custom color's warning in
// the warn tone, and Reset colors (n) at the legend's end. On the mock
// transport with the recorded toy-deck fixtures (the r-z lens, and its
// scene asked again with the picks the recorder makes); jsdom has no WebGL,
// so these read what the legend says, holds and asks.

import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { recordedFixtures } from "../protocol/fixtures";
import type { EachLegend, PickMeta } from "../viewport/sceneTypes";
import { requestsTo, setup } from "./helpers";

type SceneResult = {
  geometry_id: string;
  views: { label: string; kind: string; enabled: boolean }[];
  electrode_colors: { pick: PickMeta; legends: { each: EachLegend }; picks: { reset: Record<string, string> } };
};
const resultOf = (name: string) => (recordedFixtures[name]?.response as { result: SceneResult }).result;
const scene = resultOf("view_scene");
const primary = scene.views.find((v) => v.enabled && v.kind !== "3d")!;
const meta = scene.electrode_colors.pick;
const items = scene.electrode_colors.legends.each.items;
const gid = scene.geometry_id;
// what the recorder asked view.scene for (internal/tools/web_fixtures.py,
// _record_colors), as the client asks it
const askedOf = (name: string) => (recordedFixtures[name]?.request.body?.args ?? {}) as Record<string, unknown>;

const legend = () => document.querySelector<HTMLElement>('.view-legend-group[data-colors="each"]');
// A legend item's own words (its text, not the popover open inside it).
const ownText = (el: Element) => Array.from(el.childNodes).filter((n) => n.nodeType === Node.TEXT_NODE).map((n) => n.textContent ?? "").join("");
const itemOf = (name: string) => {
  const el = Array.from(legend()?.querySelectorAll<HTMLElement>(".view-legend-item") ?? []).find((x) => ownText(x).startsWith(name));
  return el === undefined ? undefined : { el, textContent: ownText(el), getAttribute: (a: string) => el.getAttribute(a), querySelector: (s: string) => el.querySelector(s) };
};
const swatchButton = (name: string) => screen.getByRole("button", { name: `${name}’s color: ${meta.words.hint}` });
const popover = (name: string) => screen.getByRole("dialog", { name: `${name}’s color` });
const note = (name: string) => popover(name).querySelector<HTMLElement>("[data-pick-note]")!;
const resetAll = () => legend()?.querySelector<HTMLElement>('[data-action="reset-picks"]') ?? null;
const scenes = (mock: Parameters<typeof requestsTo>[0]) => requestsTo(mock, "view.scene");

// The View drawn on the recorded lens, Colors › Each electrode chosen.
async function eachLegend() {
  const ctx = await setup();
  await screen.findByRole("figure", { name: `${primary.label} view` });
  await ctx.user.click(await screen.findByRole("button", { name: /^Colors: / }));
  const menu = await screen.findByRole("dialog", { name: "Colors" });
  await ctx.user.click(within(menu).getByRole("radio", { name: /^Each electrode/ }));
  await ctx.user.keyboard("{Escape}");
  await waitFor(() => expect(legend()).not.toBeNull());
  return ctx;
}

describe("a legend entry's color (board R22 part B)", () => {
  it("each swatch opens its popover: the entry's title and scope, the family's eight in the theme and the neutral, Custom, the engine's note; nothing picked, Reset is off", async () => {
    const { mock, user } = await eachLegend();
    expect(items.map((it) => it.name)).toEqual(["entrance", "centre", "exit"]);
    for (const it of items) expect(itemOf(it.name)?.textContent).toBe(it.text);
    const sent = mock.requests.length;
    await user.click(swatchButton("centre"));
    const pop = popover("centre");
    expect(pop.querySelector(".field-pop-head strong")?.textContent).toBe("centre’s color");
    expect(pop.querySelector(".field-pop-head .muted")?.textContent).toBe(meta.scopes["each"]);
    const palette = within(pop).getByRole("radiogroup", { name: meta.words.palette });
    const radios = within(palette).getAllByRole("radio");
    expect(radios.map((r) => r.getAttribute("title"))).toEqual([...meta.palette.map((c) => `${meta.family} slot ${c.slot}, ${c.light}`), `${meta.words.neutral}, ${meta.neutral.light}`]);
    expect(radios.map((r) => r.getAttribute("aria-checked"))).toEqual(["false", "true", "false", "false", "false", "false", "false", "false", "false"]);
    expect(within(pop).getByRole("radio", { name: new RegExp(`^${meta.words.custom} #`) }).getAttribute("aria-checked")).toBe("false");
    expect(within(pop).getByLabelText(meta.words.choose)).toBeTruthy();
    expect(note("centre").textContent).toBe(items[1]!.pick_note);
    expect(note("centre").getAttribute("data-tone")).toBeNull();
    const reset = within(pop).getByRole("button", { name: meta.words.reset });
    expect(reset.getAttribute("aria-disabled")).toBe("true");
    expect(resetAll()).toBeNull();
    // opening it asks nothing
    expect(mock.requests.slice(sent)).toEqual([]);
  });

  it("a palette pick is sent with view.scene and drawn as the engine answers: the swatch in the slot's color, '· your color', the pick's note and Reset colors (1); Reset to the palette asks for none again", async () => {
    const { mock, user } = await eachLegend();
    await user.click(swatchButton("centre"));
    const slot5 = meta.palette[4]!;
    await user.click(within(popover("centre")).getByRole("radio", { name: `${meta.family} slot 5, ${slot5.light}` }));
    const asked = askedOf("view_scene_pick_slot");
    expect(asked).toEqual({ have: gid, picks: [{ choice: "each", key: "centre", slot: 5 }], scheme: "ion_gym" });
    await waitFor(() => expect(scenes(mock).at(-1)).toEqual(asked));
    const answer = resultOf("view_scene_pick_slot").electrode_colors;
    const centre = answer.legends.each.items.find((it) => it.name === "centre")!;
    expect(centre.text).toBe("centre · your color");
    await waitFor(() => expect(itemOf("centre")?.textContent).toBe(centre.text));
    expect(itemOf("centre")?.getAttribute("data-own")).toBe("true");
    expect(itemOf("centre")?.querySelector(".view-fill-swatch")?.getAttribute("data-fill")).toBe(slot5.light);
    expect(itemOf("entrance")?.textContent).toBe("entrance");
    expect(itemOf("entrance")?.getAttribute("data-own")).toBeNull();
    expect(answer.picks.reset["each"]).toBe("Reset colors (1)");
    expect(resetAll()?.textContent).toBe("Reset colors (1)");
    // the popover follows: the pick chosen, the engine's statement, Reset on
    const pop = popover("centre");
    expect(within(pop).getByRole("radio", { name: `${meta.family} slot 5, ${slot5.light}` }).getAttribute("aria-checked")).toBe("true");
    expect(note("centre").textContent).toBe(centre.pick_note);
    expect(note("centre").getAttribute("data-tone")).toBeNull();
    const reset = within(pop).getByRole("button", { name: meta.words.reset });
    expect(reset.getAttribute("aria-disabled")).toBeNull();
    await user.click(reset);
    expect(askedOf("view_scene_have")).toEqual({ have: gid });
    await waitFor(() => expect(scenes(mock).at(-1)).toEqual({ have: gid }));
    await waitFor(() => expect(itemOf("centre")?.textContent).toBe("centre"));
    expect(resetAll()).toBeNull();
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("a custom color is sent as typed and its warning is drawn in the warn tone, Custom chosen", async () => {
    const { mock, user } = await eachLegend();
    await user.click(swatchButton("centre"));
    fireEvent.change(within(popover("centre")).getByLabelText(meta.words.choose), { target: { value: "#3080dc" } });
    const asked = askedOf("view_scene_pick_custom");
    expect(asked).toEqual({ have: gid, picks: [{ choice: "each", key: "centre", color: "#3080dc" }], scheme: "ion_gym" });
    await waitFor(() => expect(scenes(mock).at(-1)).toEqual(asked));
    const centre = resultOf("view_scene_pick_custom").electrode_colors.legends.each.items.find((it) => it.name === "centre")!;
    expect(centre.pick_warn).toBe(true);
    await waitFor(() => expect(note("centre").textContent).toBe(centre.pick_note));
    expect(note("centre").getAttribute("data-tone")).toBe("warn");
    expect(within(popover("centre")).getByRole("radio", { name: `${meta.words.custom} #3080dc` }).getAttribute("aria-checked")).toBe("true");
    expect(itemOf("centre")?.textContent).toBe("centre · your color");
    expect(itemOf("centre")?.querySelector(".view-fill-swatch")?.getAttribute("data-fill")).toBe("#3080dc");
  });

  it("two entries picked (one at the neutral) are sent together; Reset colors (2) drops both and asks for none", async () => {
    const { mock, user } = await eachLegend();
    await user.click(swatchButton("centre"));
    await user.click(within(popover("centre")).getByRole("radio", { name: `${meta.family} slot 5, ${meta.palette[4]!.light}` }));
    await waitFor(() => expect(itemOf("centre")?.textContent).toBe("centre · your color"));
    await user.click(swatchButton("entrance"));
    await user.click(within(popover("entrance")).getByRole("radio", { name: meta.words.neutral }));
    const asked = askedOf("view_scene_picks_two");
    expect(asked).toEqual({ have: gid, picks: [{ choice: "each", key: "centre", slot: 5 }, { choice: "each", key: "entrance", neutral: true }], scheme: "ion_gym" });
    await waitFor(() => expect(scenes(mock).at(-1)).toEqual(asked));
    await waitFor(() => expect(itemOf("entrance")?.textContent).toBe("entrance · your color"));
    expect(itemOf("entrance")?.querySelector(".view-fill-swatch")?.getAttribute("data-fill")).toBe(meta.neutral.light);
    expect(itemOf("centre")?.textContent).toBe("centre · your color");
    expect(itemOf("exit")?.textContent).toBe("exit");
    expect(resultOf("view_scene_picks_two").electrode_colors.picks.reset["each"]).toBe("Reset colors (2)");
    expect(resetAll()?.textContent).toBe("Reset colors (2)");
    await user.click(resetAll()!);
    await waitFor(() => expect(scenes(mock).at(-1)).toEqual({ have: gid }));
    await waitFor(() => expect(resetAll()).toBeNull());
    for (const it of items) expect(itemOf(it.name)?.textContent).toBe(it.name);
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });
});
