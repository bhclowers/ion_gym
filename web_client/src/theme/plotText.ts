// Plot and view text (board R9_Plot_text): the size everything drawn in a
// plot or a view is drawn at, a setting of its own apart from the
// interface's Text size. Its range and step, and the smallest size any of
// that text is drawn at, are the engine's tokens (theme_tokens.json
// font.text_scale and font.size_min); the sizes it multiplies are the
// engine's too (ui.font_size for the views, the Plotly template's for the
// figures). Nothing here invents a size.

import themeTokens from "../../../ion_gym/viz/theme_tokens.json";

interface FontTokens {
  text_scale: { min: number; max: number; step: number; default: number };
  size_min: number;
}

const FONT = (themeTokens as unknown as { font: FontTokens }).font;
const UI_SIZE = (themeTokens as unknown as { ui: { font_size: { xs: number; sm: number } } }).ui.font_size;

const percent = (factor: number) => Math.round(factor * 100);

// The preference's range in percent, as the Text size preference states its own.
export const PLOT_TEXT_SCALE = {
  min: percent(FONT.text_scale.min),
  max: percent(FONT.text_scale.max),
  step: percent(FONT.text_scale.step),
  base: percent(FONT.text_scale.default),
} as const;

// No text in a plot or a view is drawn under this size (px).
export const PLOT_SIZE_MIN = FONT.size_min;

// The views' text sizes before the scale (px): tick labels and mark labels
// are xs, axis names, the caption and the legend row sm.
export const VIEW_TEXT = { xs: UI_SIZE.xs, sm: UI_SIZE.sm } as const;

// A size at the plot text scale (a factor), to 0.1 px, never under the floor.
export function plotPx(size: number, scale: number): number {
  return Math.max(PLOT_SIZE_MIN, Math.round(size * scale * 10) / 10);
}

// The width a label of `text` takes at `px`, for laying out gutters and
// keeping labels apart: the views draw their numbers in tabular figures,
// which advance about 0.6 em each in the interface's font.
export const CHAR_EM = 0.6;
export function labelWidth(text: string, px: number): number {
  return text.length * CHAR_EM * px;
}
