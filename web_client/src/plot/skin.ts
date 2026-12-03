// The frame skin of an engine figure: the client recolors the frame
// (paper and plot background, the font color, each axis's grid, line,
// zero line and ticks, the legend's background and border, the hover label,
// the text of every annotation) from the active theme's tokens, so a figure
// reads in light and in dark. The data colors stay the engine's, chosen by
// the plot's `scheme` argument; in the dark theme each of the engine theme's
// light data colors (a palette's series, the text color of reference curves
// and outlines) is shown as the same token's dark value (dataColorsFor), and
// no other color is touched. Colorscales are never touched.
//
// The plot text scale (Preferences › Appearance › Plot and view text, never
// multiplied by the interface's Text size) multiplies the figure's own
// sizes: every font size and margin the figure or its pinned template
// states, no font under the engine's smallest size (font.size_min). A size
// neither states is left to Plotly, which derives it from the scaled base
// font. Above 1, an axis on automatic ticks is given fewer of them, so
// larger labels keep apart (ticksPatch).
//
// All are Plotly relayout updates (dotted paths), so a theme or plot-text
// change re-skins a drawn figure without running its command again.

import { PLOT_SIZE_MIN } from "../theme/plotText";

export type Tokens = Record<string, string>;
export type LayoutPatch = Record<string, string>;
export type SizePatch = Record<string, number>;
type Obj = Record<string, unknown>;

// Every axis the figure's layout declares, plus the first x and y axes
// Plotly draws by default.
export function axesOf(layout: Record<string, unknown>): string[] {
  const named = Object.keys(layout).filter((k) => /^[xy]axis\d*$/.test(k));
  return Array.from(new Set(["xaxis", "yaxis", ...named])).sort();
}

function token(t: Tokens, name: string): string {
  const v = t[`--ig-ui-${name}`];
  if (v === undefined || v.trim() === "") throw new Error(`the theme has no token --ig-ui-${name}; the figure cannot be skinned`);
  return v.trim();
}

export function frameSkin(layout: Record<string, unknown>, t: Tokens): LayoutPatch {
  const surface = token(t, "raised");
  const text = token(t, "text");
  const muted = token(t, "muted");
  const grid = token(t, "border");
  const strong = token(t, "border-strong");
  const patch: LayoutPatch = {
    paper_bgcolor: surface,
    plot_bgcolor: surface,
    "font.color": text,
    "title.font.color": text,
    "legend.bgcolor": surface,
    "legend.bordercolor": grid,
    "legend.font.color": text,
    "hoverlabel.bgcolor": surface,
    "hoverlabel.bordercolor": strong,
    "hoverlabel.font.color": text,
  };
  for (const ax of axesOf(layout)) {
    patch[`${ax}.color`] = muted;
    patch[`${ax}.gridcolor`] = grid;
    patch[`${ax}.linecolor`] = muted;
    patch[`${ax}.zerolinecolor`] = strong;
    patch[`${ax}.tickfont.color`] = muted;
    patch[`${ax}.title.font.color`] = text;
  }
  // Annotations (panel titles, notes) are text on the frame: an engine color
  // picked for the light surface would vanish on the dark one.
  annotationsOf(layout).forEach((_a, i) => {
    patch[`annotations[${i}].font.color`] = text;
  });
  return patch;
}

function objOf(v: unknown): Obj | undefined {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Obj) : undefined;
}

function annotationsOf(layout: Obj): unknown[] {
  const a = layout["annotations"];
  return Array.isArray(a) ? a : [];
}

// The number at a path, or nothing when the path does not lead to one.
function numberAt(root: unknown, path: readonly string[]): number | undefined {
  let node: unknown = root;
  for (const k of path) {
    node = objOf(node)?.[k];
    if (node === undefined) return undefined;
  }
  return typeof node === "number" && Number.isFinite(node) ? node : undefined;
}

const MARGIN_SIDES = ["l", "r", "t", "b"] as const;

// A font size at the plot text scale, to 0.1: never under the floor, unless
// the engine drew it smaller itself (then never under its own size), so a
// scale of 1 draws the figure as the engine laid it out.
function fontAt(v: number, scale: number): number {
  return Math.max(Math.round(v * scale * 10) / 10, Math.min(v, PLOT_SIZE_MIN));
}

// The figure's sizes times the plot text scale (1 = as the engine drew
// them): the base, title, legend and hover fonts, each axis's title and
// tick labels, each annotation (fontAt), and the margins, each read from
// the figure or, when the figure leaves it, from its pinned template.
// Always computed from the engine's layout, so applying it again never
// compounds.
export function textScalePatch(layout: Obj, scale: number): SizePatch {
  const template = objOf(objOf(layout["template"])?.["layout"]) ?? {};
  const patch: SizePatch = {};
  const scaled = (key: string, own: unknown, path: readonly string[], templatePath: readonly string[] = path) => {
    const v = numberAt(own, path) ?? numberAt(template, templatePath);
    if (v !== undefined) patch[key] = key.startsWith("margin.") ? Math.round(v * scale * 10) / 10 : fontAt(v, scale);
  };
  for (const part of ["font", "title.font", "legend.font", "hoverlabel.font"]) {
    const path = [...part.split("."), "size"];
    scaled(path.join("."), layout, path);
  }
  for (const ax of axesOf(layout)) {
    // A template's xaxis and yaxis apply to every x and y axis.
    const base = ax.startsWith("x") ? "xaxis" : "yaxis";
    scaled(`${ax}.title.font.size`, layout, [ax, "title", "font", "size"], [base, "title", "font", "size"]);
    scaled(`${ax}.tickfont.size`, layout, [ax, "tickfont", "size"], [base, "tickfont", "size"]);
  }
  annotationsOf(layout).forEach((a, i) => {
    scaled(`annotations[${i}].font.size`, a, ["font", "size"], ["annotationdefaults", "font", "size"]);
  });
  for (const side of MARGIN_SIDES) scaled(`margin.${side}`, layout, ["margin", side]);
  return patch;
}

// The least height the figure is drawn at: the height the engine laid it
// out for, times the text scale, so its panels, titles and legend keep the
// room the engine gave them. Nothing when the figure states no height (it
// then fills its pane).
export function minHeightOf(layout: Obj, scale: number): number | undefined {
  const h = numberAt(layout, ["height"]);
  return h === undefined ? undefined : Math.round(h * scale);
}

// Plotly's own spacing for automatic ticks: about one tick per this many px
// of axis (plotly.js autoTicks), for labels at the figure's own size.
const AUTO_TICK_PX = { x: 80, y: 40 } as const;
const MAX_TICKS = 10;

// Whether Plotly places this axis's ticks itself: no tick values, step or
// count of its own or from the template, numbers rather than categories.
function autoTicks(ax: Obj, base: Obj): boolean {
  const said = (k: string) => ax[k] !== undefined || base[k] !== undefined;
  const mode = ax["tickmode"] ?? base["tickmode"];
  const type = ax["type"] ?? base["type"];
  return (mode === undefined || mode === "auto") && !said("tickvals") && !said("dtick") && !said("nticks") && type !== "category" && type !== "multicategory";
}

// Above a plot text scale of 1, each axis on automatic ticks is given at
// most as many ticks as its length holds at the scaled label spacing, so
// larger labels do not crowd: the pane's size less the scaled margins,
// times the axis's domain. At 1 or under, 0: Plotly's own count (which
// also undoes an earlier patch). Nothing before the pane has a size.
export function ticksPatch(layout: Obj, scale: number, pane: { width?: number; height?: number }): SizePatch {
  if (pane.width === undefined || pane.height === undefined) return {};
  const template = objOf(objOf(layout["template"])?.["layout"]) ?? {};
  const margin = (side: string) => (numberAt(layout, ["margin", side]) ?? numberAt(template, ["margin", side]) ?? 0) * scale;
  const patch: SizePatch = {};
  for (const name of axesOf(layout)) {
    const letter = name.startsWith("x") ? "x" : "y";
    const ax = objOf(layout[name]) ?? {};
    if (!autoTicks(ax, objOf(template[`${letter}axis`]) ?? {})) continue;
    if (!(scale > 1)) {
      patch[`${name}.nticks`] = 0;
      continue;
    }
    const domain = Array.isArray(ax["domain"]) && ax["domain"].length === 2 ? (ax["domain"] as number[]) : [0, 1];
    const span = letter === "x" ? pane.width - margin("l") - margin("r") : pane.height - margin("t") - margin("b");
    const length = span * Math.abs((domain[1] ?? 1) - (domain[0] ?? 0));
    patch[`${name}.nticks`] = Math.min(MAX_TICKS, Math.max(2, Math.floor(length / (AUTO_TICK_PX[letter] * scale)) + 1));
  }
  return patch;
}

// A color value with each of the map's colors swapped: a color string, or a
// list of them (per-point marker colors).
function swapColor(v: unknown, map: Map<string, string>): unknown {
  if (typeof v === "string") return map.get(v.trim().toLowerCase()) ?? v;
  if (Array.isArray(v) && v.every((x) => typeof x === "string")) return v.map((x) => swapColor(x, map));
  return v;
}

// A copy of the value with every color held under a key that names a color
// ("color", "fillcolor", "bordercolor", ...) swapped by the map; every
// other value as it was.
function swapColors(v: unknown, map: Map<string, string>): unknown {
  // A typed array (decoded coordinates) holds no color; it is copied whole.
  if (ArrayBuffer.isView(v)) return structuredClone(v);
  if (Array.isArray(v)) return v.map((x) => swapColors(x, map));
  const o = objOf(v);
  if (o === undefined) return v;
  const out: Obj = {};
  for (const [k, x] of Object.entries(o)) out[k] = /color$/i.test(k) ? swapColor(x, map) : swapColors(x, map);
  return out;
}

// The figure's traces with the theme's light data colors swapped for the
// mode's (an empty map leaves them as the engine sent them).
export function dataColored(data: unknown[], map: Map<string, string>): unknown[] {
  return map.size === 0 ? structuredClone(data) : (swapColors(data, map) as unknown[]);
}

// Whether the map swaps any color held in the traces.
export function swapsAny(v: unknown, map: Map<string, string>, colorKey = false): boolean {
  if (map.size === 0 || ArrayBuffer.isView(v)) return false;
  if (colorKey) {
    if (typeof v === "string") return map.has(v.trim().toLowerCase());
    if (Array.isArray(v) && v.every((x) => typeof x === "string")) return v.some((x) => map.has(x.trim().toLowerCase()));
  }
  if (Array.isArray(v)) return v.some((x) => swapsAny(x, map));
  const o = objOf(v);
  return o !== undefined && Object.entries(o).some(([k, x]) => swapsAny(x, map, /color$/i.test(k)));
}

// The colorway (the colors traces without their own take, in order), the
// figure's or its pinned template's, swapped by the map; nothing when the
// figure states none, or when the map is empty and `restore` is not asked
// (a re-skin after the dark theme restores the engine's own colorway).
export function colorwayPatch(layout: Obj, map: Map<string, string>, restore = false): Record<string, unknown> {
  if (map.size === 0 && !restore) return {};
  const own = layout["colorway"];
  const template = objOf(objOf(layout["template"])?.["layout"])?.["colorway"];
  const way = Array.isArray(own) ? own : Array.isArray(template) ? template : null;
  return way === null ? {} : { colorway: swapColor(way, map) };
}

// One step of a dotted path: a key, or a key and an array index
// ("annotations[3]").
function stepOf(k: string): { key: string; index?: number } {
  const m = /^(\w+)\[(\d+)\]$/.exec(k);
  return m === null ? { key: k } : { key: m[1] as string, index: Number(m[2]) };
}

// The layout with a relayout update applied, for the first draw: each
// dotted path is set in a copy, the figure's own layout is left as it came.
export function withPatch(layout: Record<string, unknown>, patch: Record<string, unknown>): Record<string, unknown> {
  const out = structuredClone(layout);
  for (const [path, value] of Object.entries(patch)) {
    const keys = path.split(".");
    let node: Record<string, unknown> = out;
    for (const k of keys.slice(0, -1)) {
      const { key, index } = stepOf(k);
      if (index !== undefined) {
        const list = node[key];
        const item = Array.isArray(list) ? objOf(list[index]) : undefined;
        if (item === undefined) throw new Error(`the figure's layout has no ${key}[${index}] to update (${path})`);
        node = item;
        continue;
      }
      const next = node[key];
      if (typeof next === "object" && next !== null && !Array.isArray(next)) node = next as Record<string, unknown>;
      else {
        // A title given as plain text keeps its text inside the object form.
        const made: Record<string, unknown> = key === "title" && typeof next === "string" ? { text: next } : {};
        node[key] = made;
        node = made;
      }
    }
    node[keys[keys.length - 1] as string] = value;
  }
  return out;
}
