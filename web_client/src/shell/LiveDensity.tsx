// What the View tab adds for a flight's live paths (board R8_Live_paths)
// and for the paths drawn as a density (board R8_Density): the layers each
// view draws, the captions' badge, the legend's density entry and the status
// line while the density draws. Kept apart from Viewport.tsx so the views'
// own code stays as it is; every word, label and range is the engine's or
// the theme's.

import { useMemo } from "react";
import type { ColorChoices } from "../state/colorChoices";
import type { LiveShown } from "../state/livePaths";
import { densityStops } from "../state/pathColors";
import { DENSITY_COMMAND, type DensityEntry } from "../state/viewData";
import type { Mode } from "../theme/palettes";
import { fieldCellsLayer, pathLayers, scaleColorOf, type Layers, type PathDraw } from "../viewport/build";
import type { ViewPalette } from "../viewport/palette";
import type { DensityData } from "../viewport/sceneTypes";

// No live paths drawn (every live layer named, so the renderer drops any
// it held).
export const NO_LIVE: Layers = { "paths:live": null, "markers:live": null, "ends:live": null, "crosses:live": null };

// The caption's badge while live paths are drawn: not stored yet.
export function LiveBadge({ live }: { live: LiveShown }) {
  return live.badge === null ? null : (
    <span className="view-chip field-chip" data-tone="info" data-live="" title="Live paths of the running flight (view.paths live); the stored run replaces them when it lands">
      {live.badge}
    </span>
  );
}

// The live paths' layers in a view, drawn as the run's paths are, at the
// paths' own opacity; named so they sort with the paths.
export function useLiveLayers(live: LiveShown, viewId: string, dims: 2 | 3, mode: Mode, opacity: number, draw: PathDraw): Layers {
  return useMemo(() => {
    const l = live.paths === null ? null : pathLayers(live.paths, viewId, dims, mode, opacity, draw);
    return { "paths:live": l?.paths ?? null, "markers:live": l?.markers ?? null, "ends:live": l?.dots ?? null, "crosses:live": l?.crosses ?? null };
  }, [live.paths, viewId, dims, mode, opacity, draw]);
}

// A 2-D view's density as drawn: its cells on the viewer's density scale
// (the Magnitude choice's density version over view.density's log range)
// and the end of every ion; null when the view has none.
export function useDensityLayers(density: DensityData | null, viewId: string, palette: ViewPalette, choices: ColorChoices, opacity: number, draw: PathDraw) {
  const dv = density?.views[viewId] ?? null;
  const kind = density?.scale?.kind ?? "";
  return useMemo(() => {
    if (density === null || dv === null) return null;
    const stops = densityStops(kind, palette.mode, choices);
    const color = stops === null || dv.lo === null || dv.hi === null ? null : scaleColorOf(stops, dv.lo, dv.hi);
    const ends = density.ends === null ? null : pathLayers(density.ends, viewId, 2, palette.mode, opacity, draw);
    return { cells: color === null ? null : fieldCellsLayer(dv.level, dv.extent, color, 1), ends: ends?.dots ?? null, crosses: ends?.crosses ?? null };
  }, [density, dv, kind, viewId, palette.mode, choices, opacity, draw]);
}

// The legend's density entry: what a cell counts and for which ions, in the
// engine's words; the range goes to the status line (no color bar).
export function DensityLegend({ density }: { density: DensityData }) {
  return (
    <span className="view-legend-group" data-density="">
      Density: {density.weight?.label ?? "—"}, {density.species?.label ?? "—"}
      <span className="view-legend-note">the range is on the status line</span>
    </span>
  );
}

// The status line while the paths are drawn as a density: view.density's
// own, or what it is doing, refused or failed.
export function densityStatusOf(entry: DensityEntry | null): string {
  if (entry === null || entry.status === "loading") return `Density: ${DENSITY_COMMAND} is binning every record of the run (no flight, no solve)…`;
  if (entry.status === "error") return entry.refused ? (entry.problem ?? "") : `The path density could not be read: ${entry.problem ?? ""}`;
  if (entry.density !== null && !entry.density.drawable) return `Density not drawn: ${entry.density.reason ?? ""}`;
  return entry.density?.status ?? "";
}
