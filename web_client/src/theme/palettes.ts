// The plot palettes (Preferences › Appearance › Plot colors), read from the
// engine's generated theme/plotPalettes.json (theme.plot_palettes_json, from
// the color-map files in ion_gym/viz/colormaps/): each palette's id, which
// is the engine plot scheme it selects, its label and blurb, and its series
// colors in every theme mode, resolved by the engine (a theme a palette
// leaves out takes its base's version; the ion_gym palette is each theme's
// categorical palette). The words under the palettes are the engine's theme
// tokens (ion_gym/viz/theme_tokens.json, "palettes"). The client holds no
// color of its own here, and the interface keeps its own colors: a palette
// sets only the plots' data colors.
//
// The themes (their list, order, names, bases and colors) are the engine's
// theme files (ion_gym/viz/themes/), resolved in the generated
// theme/themes.json (theme.themes_json).
//
// The interface's tokens are the generated theme/tokens.css (theme.ui_css):
// `tokenSet: null` is its base set, the `:root` block and its dark and
// Electric Bugaloo blocks. Every palette uses the base set.

import themeTokens from "../../../ion_gym/viz/theme_tokens.json";
import plotPalettesJson from "./plotPalettes.json";
import themeNotes from "./themeNotes.json";
import themesJson from "./themes.json";

// The theme modes, as the engine names them (theme.MODES): the ids of the
// themes in the generated themes.json, in their order.
export type Mode = keyof typeof themesJson.themes;
export const MODES: readonly Mode[] = themesJson.order as Mode[];
// The theme the engine draws in when none is named, and the one on the
// tokens' :root (the system's light preference picks it).
export const DEFAULT_MODE: Mode = themesJson.default as Mode;

// One theme as the client reads it from themes.json (the parts it uses).
export interface ThemeDef {
  label: string;
  base: Mode | null;
  // set on a theme imported from an outside scheme and shipped unreviewed:
  // its source file and project (the engine's words)
  imported: { file: string; project: string } | null;
  colors: { surface: string; text: string; categorical: string[]; field: { path_casing: string } };
  ui: { glow: { px: number } };
}

export const THEMES_BY_ID: Readonly<Record<Mode, ThemeDef>> = (themesJson as unknown as { themes: Record<Mode, ThemeDef> }).themes;
for (const m of MODES) {
  if (THEMES_BY_ID[m] === undefined) throw new Error(`themes.json: theme "${m}" is in the order but has no entry`);
}

export type PaletteDef = {
  id: string;
  label: string;
  blurb: string;
  // The engine plot scheme this palette selects for data colors.
  scheme: string;
  // The token set in tokens.css: null for the base set (every palette).
  tokenSet: string | null;
} & Record<Mode, string[]>; // The series colors in each mode, the engine's.

interface TokensJson {
  palettes: { help: string };
}

const TOKENS = themeTokens as unknown as TokensJson;

// What the plot palette colors, the engine's words (palettes.help): the
// note under Preferences › Appearance › Plot colors.
export const PALETTE_HELP: string = (() => {
  const h = TOKENS.palettes.help;
  if (typeof h !== "string" || h === "") throw new Error("theme_tokens.json: palettes has no help");
  return h;
})();

// Each mode's name as a person reads it (a theme file's label: "Electric
// Bugaloo"), the engine's.
export const MODE_LABEL: Record<Mode, string> = Object.fromEntries(MODES.map((m) => [m, THEMES_BY_ID[m].label])) as Record<Mode, string>;

// The core themes (held to the board rule) and the imported ones (shipped
// unreviewed, listed apart), each in the themes' order.
export const CORE_MODES: readonly Mode[] = MODES.filter((m) => THEMES_BY_ID[m].imported === null);
export const IMPORTED_MODES: readonly Mode[] = MODES.filter((m) => THEMES_BY_ID[m].imported !== null);

// A noted theme's note in Preferences (board R13: Electric Bugaloo states
// every check it fails): the engine's checks run on the mode's own tokens
// and its words (theme.theme_note), read from the generated
// theme/themeNotes.json. The client runs no check and writes no word of it.
export interface ThemeNote {
  mode: Mode;
  label: string;
  checks: number;
  failed: { id: string; subject: string; check: string; detail: string }[];
  text: string;
}

export const THEME_NOTES: Partial<Record<Mode, ThemeNote>> = (themeNotes as unknown as { notes: Partial<Record<Mode, ThemeNote>> }).notes;

function stringsOf(v: unknown): string[] | null {
  return Array.isArray(v) && v.every((x) => typeof x === "string") ? (v as string[]) : null;
}

// Each palette as the engine resolved it: refused, naming the palette, when
// a field or a theme's series is missing.
function readPalettes(entries: Record<string, unknown>[]): PaletteDef[] {
  return entries.map((e) => {
    const id = e["id"];
    if (typeof id !== "string" || typeof e["label"] !== "string" || typeof e["blurb"] !== "string") {
      throw new Error(`plotPalettes.json: palette ${JSON.stringify(id)} has no id, label or blurb`);
    }
    const series = Object.fromEntries(MODES.map((m) => {
      const v = stringsOf(e[m]);
      if (v === null) throw new Error(`plotPalettes.json: palette "${id}" has no series for theme "${m}"`);
      return [m, v];
    })) as Record<Mode, string[]>;
    return { id, label: e["label"], blurb: e["blurb"], scheme: id, tokenSet: null, ...series };
  });
}

export const PALETTES: readonly PaletteDef[] = readPalettes((plotPalettesJson as unknown as { palettes: Record<string, unknown>[] }).palettes);

export const DEFAULT_PALETTE = PALETTES[0]?.id ?? "ion_gym";

export function paletteOf(id: string): PaletteDef {
  const found = PALETTES.find((p) => p.id === id);
  if (found === undefined) throw new Error(`palette "${id}" is not in the palette registry (${PALETTES.map((p) => p.id).join(", ")})`);
  return found;
}

// The engine's data colors in the default theme (light, the one a figure is
// drawn in) and their values in a mode: every palette's series, slot by
// slot, and the theme's text color (reference curves and outlines). In the
// dark and Electric Bugaloo themes a figure shows each as that mode's
// value; in the default theme nothing changes. Keys are lower case.
export function dataColorsFor(mode: Mode): Map<string, string> {
  const out = new Map<string, string>();
  if (mode === DEFAULT_MODE) return out;
  const pair = (light: string, other: string) => {
    const k = light.toLowerCase();
    if (!out.has(k)) out.set(k, other);
  };
  pair(THEMES_BY_ID[DEFAULT_MODE].colors.text, THEMES_BY_ID[mode].colors.text);
  for (const p of PALETTES) p[DEFAULT_MODE].forEach((c, i) => pair(c, p[mode][i] ?? c));
  return out;
}

// The selector of a token set's block in tokens.css, for one mode (the
// default theme's is the :root block itself).
export function tokenSelector(tokenSet: string | null, mode: Mode): string {
  const scope = tokenSet === null ? ":root" : `:root[data-palette="${tokenSet}"]`;
  return mode === DEFAULT_MODE ? scope : `${scope}[data-theme="${mode}"]`;
}

function blockOf(css: string, selector: string): Record<string, string> | null {
  const at = css.indexOf(`${selector} {`);
  if (at < 0) return null;
  const open = css.indexOf("{", at);
  const close = css.indexOf("}", open);
  const out: Record<string, string> = {};
  for (const m of css.slice(open + 1, close).matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
    const [, name, value] = m;
    if (name !== undefined && value !== undefined) out[name] = value.trim();
  }
  return out;
}

// A palette's interface token values for one mode, read from the text of the
// generated tokens.css: the base light set, then the palette's own light set,
// then (for dark or Electric Bugaloo) that mode's base set and the palette's
// set, each over the last, as the cascade applies them. Refuses, naming the
// selector, when a block the palette needs is missing.
export function tokenValues(css: string, palette: PaletteDef, mode: Mode): Record<string, string> {
  const wanted = [tokenSelector(null, DEFAULT_MODE)];
  if (palette.tokenSet !== null) wanted.push(tokenSelector(palette.tokenSet, DEFAULT_MODE));
  if (mode !== DEFAULT_MODE) {
    wanted.push(tokenSelector(null, mode));
    if (palette.tokenSet !== null) wanted.push(tokenSelector(palette.tokenSet, mode));
  }
  let values: Record<string, string> = {};
  for (const sel of wanted) {
    const block = blockOf(css, sel);
    if (block === null) throw new Error(`tokens.css has no block "${sel}" for palette "${palette.id}" (${mode})`);
    values = { ...values, ...block };
  }
  return values;
}

// Puts a palette's token set in force on the document: the data-palette
// attribute names a scoped set, and its absence selects the base set.
export function applyPalette(root: HTMLElement, palette: PaletteDef): void {
  if (palette.tokenSet === null) root.removeAttribute("data-palette");
  else root.setAttribute("data-palette", palette.tokenSet);
}
