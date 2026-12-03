// The PE surface (physics.pe_surface, board R5_Readouts) as the store holds
// it: the key that keeps a computed surface until a setting or the deck
// changes, and whether a kept surface is stale (computed for another drive
// than the deck's now). Both read only what the engine stated.

import type { EngineState } from "../protocol/types";
import type { Raw } from "./deck";

export const PE_COMMAND = "physics.pe_surface";

// The PE result's two figures and how they share its figure area: side by
// side (null), one maximized (the other hidden) or one minimized to its
// caption bar (the other takes the width). One figure at a time; session
// memory, never saved in the deck, kept across new results as a maximized
// view is.
export type PeFigureId = "map" | "landscape";
export type PeFigures = { figure: PeFigureId; state: "max" | "min" } | null;

// The Map's Paths toggle (board R11_PE_map_drape): whether the drape is
// drawn on the map; on until hidden, session memory beside the figures'
// sizes, never saved in the deck. It hides the map's drape only.
export const PE_MAP_PATHS_DEFAULT = true;

// The drape's one color on the Map and the Landscape (board R22 part C, the
// result's Paths menu), as the client holds it: the color choice (the
// engine's pe_sheet.drape choices: ink, species, slot, custom), the path
// palette's slot chosen (from 1), the custom color (kept while another is
// chosen) and the halo. view.pe_drape_color resolves and measures it (a
// drawing query the PE result issues itself, as the views pane issues the
// view.* queries).
export const PE_DRAPE_COMMAND = "view.pe_drape_color";

export interface PeDrapeLook {
  colorBy: string;
  slot: number;
  custom: string;
  halo: boolean;
}

// The look until the viewer changes it: the engine's defaults; the custom
// color starts at `firstSwatch` (a color the viewer has seen).
export function peDrapeLookOf(chosen: Partial<PeDrapeLook>, defaults: { colorBy: string; halo: boolean }, firstSwatch: string): PeDrapeLook {
  return { colorBy: defaults.colorBy, slot: 1, custom: firstSwatch, halo: defaults.halo, ...chosen };
}

// What view.pe_drape_color is asked for: the look, and for the species
// color the surface's own species, run and path palette (its arguments);
// the viewer's Magnitude scale and PE surface look, which the sheet is
// drawn in.
export function peDrapeArgsOf(look: PeDrapeLook, peArgs: Raw | null, sheet: { magnitude: string; peSurface: string }): Raw {
  const pick = (k: string) => (peArgs !== null && peArgs[k] !== undefined && peArgs[k] !== null ? { [k]: peArgs[k] } : {});
  return {
    color_by: look.colorBy,
    ...(look.colorBy === "slot" ? { slot: look.slot } : {}),
    ...(look.colorBy === "custom" ? { color: look.custom } : {}),
    halo: look.halo,
    ...pick("species"),
    ...pick("drape_run"),
    ...pick("scheme"),
    magnitude: sheet.magnitude,
    pe_surface: sheet.peSurface,
  };
}

// The field stages whose status a computed surface depends on.
const FIELD_STAGES = ["raster", "solve", "weights"] as const;

// The deck's signatures as session state states them (raster, solve,
// weights, fly); null when the state carries none.
export function signaturesOf(state: EngineState | null): Record<string, string> | null {
  const s = state?.["signatures"];
  if (typeof s !== "object" || s === null || Array.isArray(s)) return null;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(s as Record<string, unknown>)) if (typeof v === "string") out[k] = v;
  return out;
}

// The request and the engine state a surface is computed in: the arguments,
// the deck, its history (every edit), the field stages' status, the deck's
// signatures, and the stored runs (the drape reads the active run). Compute
// with the same key shows the held answer again; null when no deck is
// loaded.
export function peCacheKey(args: Raw, state: EngineState | null): string | null {
  if (state === null || state.deck === null) return null;
  const stages = FIELD_STAGES.map((s) => state.pipeline[s]?.status ?? "");
  return JSON.stringify([args, state.deck, state.history_length, stages, signaturesOf(state), state.active, state.runs]);
}

// A kept surface is stale when the drive it was computed for (its
// weights_signature) is not the deck's now (session state's
// signatures.weights). Unknown either way: not marked.
export function peStale(result: unknown, state: EngineState | null): boolean {
  const now = signaturesOf(state)?.["weights"];
  const r = typeof result === "object" && result !== null ? (result as Record<string, unknown>)["weights_signature"] : undefined;
  return typeof now === "string" && typeof r === "string" && now !== r;
}
