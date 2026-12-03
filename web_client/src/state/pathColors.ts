// The color sources the paths take that are not in view.paths's answer:
// the palette Paths › One color offers as swatches, the stops of the scale a
// path colored by a recorded channel takes (view.paths names the scale's
// kind, "magnitude" or "signed", by the values' sign), and the stops the
// path density draws in (view.density names its scale kind "density"). Every
// read of these goes through the functions here and nowhere else.
//
// They follow the viewer's color choices (Preferences › Appearance; board
// R7_Palettes): the swatches are the path palette's, a channel path takes
// the viewer's Magnitude or Signed scale by the kind view.paths names, and
// the density takes the density version of the viewer's Magnitude choice
// (board R8_Density: from the surface, the least ion-time next to it).

import { pathPalette, scaleChoice, scaleStops, type ColorChoices } from "./colorChoices";
import type { Mode } from "../theme/palettes";

// The swatches Paths › One color offers, in slot order, in the theme's mode.
export function pathPaletteColors(choices: ColorChoices, mode: Mode): string[] {
  return pathPalette(mode, choices);
}

// The stops of the viewer's scale of `kind` in the theme's mode; null for a
// kind that is not a field scale kind.
export function channelScaleStops(kind: string, mode: Mode, choices: ColorChoices): string[] | null {
  return kind === "magnitude" || kind === "signed" ? scaleStops(kind, mode, choices) : null;
}

// The stops of the path density in the theme's mode: the density version
// of the viewer's Magnitude choice, for the scale kind view.density names;
// null for another kind, or a choice the tokens give no density version.
export function densityStops(kind: string, mode: Mode, choices: ColorChoices): string[] | null {
  return kind === "density" ? (scaleChoice("magnitude", choices).density?.[mode] ?? null) : null;
}
