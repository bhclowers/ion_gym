// Which views the tiles show: the layout preset (the user's choice for the
// workspace, else the engine's default for the deck kind), the active view,
// and the maximized one. The views and their order are the engine's.

import type { SingleView, ViewLayout } from "../state/prefs";
import type { ViewInfo } from "./sceneTypes";

// The engine's layout names (view_scene.default_layout) as the client's
// presets.
const ENGINE_LAYOUT: Readonly<Record<string, ViewLayout>> = {
  one_large: "large3",
  four: "four",
  single: "single",
};

export function presetOfEngine(name: string | null | undefined): ViewLayout | null {
  return name === null || name === undefined ? null : (ENGINE_LAYOUT[name] ?? null);
}

export interface Tile {
  view: ViewInfo;
  large: boolean;
}

// The view a click, a key or a preference names, if the deck draws it;
// otherwise the deck's primary view, else its first drawn one.
export function activeViewOf(views: readonly ViewInfo[], chosen: string | null, singleView: SingleView, lastView: unknown): ViewInfo | null {
  const drawn = views.filter((v) => v.enabled);
  const named = (id: unknown) => drawn.find((v) => v.id === id) ?? null;
  const fromChoice = named(chosen);
  if (fromChoice !== null) return fromChoice;
  if (singleView === "3d") {
    const v = drawn.find((x) => x.kind === "3d");
    if (v !== undefined) return v;
  }
  if (singleView === "last") {
    const v = named(lastView);
    if (v !== null) return v;
  }
  return drawn.find((v) => v.primary) ?? drawn[0] ?? null;
}

// The tiles a layout shows, the large one first: a maximized view alone;
// Single the active view; Four every view; One large and three small the
// active view large and the others beside it. A view the deck does not
// draw keeps its tile, which states the reason.
export function tilesOf(layout: ViewLayout, views: readonly ViewInfo[], active: ViewInfo | null, maximized: ViewInfo | null): Tile[] {
  if (maximized !== null) return [{ view: maximized, large: true }];
  if (active === null) return views.slice(0, 1).map((view) => ({ view, large: true }));
  if (layout === "single") return [{ view: active, large: true }];
  if (layout === "four") return views.map((view) => ({ view, large: false }));
  return [{ view: active, large: true }, ...views.filter((v) => v.id !== active.id).map((view) => ({ view, large: false }))];
}

// A view that is drawn and can be maximized; null for one that is not.
export function maximizable(views: readonly ViewInfo[], id: string | null | undefined): ViewInfo | null {
  return views.find((v) => v.id === id && v.enabled) ?? null;
}

// The V key's step (board R19): the next drawn view after `id` in the tabs'
// order (dir 1) or the one before it (dir -1), wrapping, views not drawn
// skipped; null when no other view is drawn.
export function steppedView(views: readonly ViewInfo[], id: string | null | undefined, dir: 1 | -1): ViewInfo | null {
  const n = views.length;
  const at = views.findIndex((v) => v.id === id);
  for (let k = 1; k <= n; k++) {
    const v = views[(((at < 0 ? (dir > 0 ? -1 : 0) : at) + dir * k) % n + n) % n];
    if (v !== undefined && v.enabled && v.id !== id) return v;
  }
  return null;
}
