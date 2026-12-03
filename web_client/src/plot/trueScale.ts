// True scale for an engine figure that states it (viz_core.apply_zoom_policy
// writes layout.meta.true_scale: the two axes drawn one-to-one and the data
// extent their ranges start at). The engine owns that claim; the client only
// sizes the figure for it: one px-per-unit scale on both axes, the largest
// that fits the plot area inside the room the pane gives (viz_core
// pane_size_for's rule), with the figure's margins (as Plotly laid them out,
// grown for tick labels, axis titles and the colorbar) added around it. The
// figure is then drawn centered in its pane. Nothing here anchors an axis:
// the box zoom stays free, and Plotly's reset returns the stated ranges and
// so the true-scale view. A figure without the statement fills its pane.

// The key of layout.meta under which the engine states true scale
// (viz_core.TRUE_SCALE_META).
export const TRUE_SCALE_META = "true_scale";

export interface TrueScale {
  xaxis: string;
  yaxis: string;
  extent: [number, number, number, number];
}

export interface Box {
  width: number;
  height: number;
}

export interface Margins {
  l: number;
  r: number;
  t: number;
  b: number;
}

type Obj = Record<string, unknown>;

function objOf(v: unknown): Obj | undefined {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Obj) : undefined;
}

// The figure's true-scale statement, or null when it makes none. A statement
// that is not the engine's form is refused by name: drawing it stretched
// would hide that the claim could not be read.
export function trueScaleOf(layout: Obj): TrueScale | null {
  const said = objOf(layout["meta"])?.[TRUE_SCALE_META];
  if (said === undefined) return null;
  const s = objOf(said);
  const extent = s?.["extent"];
  const ok =
    s !== undefined &&
    typeof s["xaxis"] === "string" &&
    typeof s["yaxis"] === "string" &&
    Array.isArray(extent) &&
    extent.length === 4 &&
    extent.every((v) => typeof v === "number" && Number.isFinite(v)) &&
    (extent[1] as number) > (extent[0] as number) &&
    (extent[3] as number) > (extent[2] as number);
  if (!ok) throw new Error(`the figure's true-scale statement (layout.meta.${TRUE_SCALE_META}) is not {xaxis, yaxis, extent: [x0, x1, y0, y1]} with x1 > x0 and y1 > y0: ${JSON.stringify(said)}`);
  return { xaxis: s["xaxis"] as string, yaxis: s["yaxis"] as string, extent: extent as [number, number, number, number] };
}

// The fraction of the plot area an axis spans (its domain; [0, 1] when the
// figure states none).
function domainFraction(layout: Obj, axis: string): number {
  const d = objOf(layout[axis])?.["domain"];
  if (d === undefined) return 1;
  if (!Array.isArray(d) || d.length !== 2 || !d.every((v) => typeof v === "number" && Number.isFinite(v)) || !((d[1] as number) > (d[0] as number))) {
    throw new Error(`the figure's ${axis}.domain is not two numbers rising within [0, 1]: ${JSON.stringify(d)}`);
  }
  return (d[1] as number) - (d[0] as number);
}

// The figure size (whole figure, margins included) whose plot area draws the
// stated extent at one scale on both axes, the largest that fits the room:
// scale = min(room width less the side margins over the x span, room height
// less the top and bottom margins over the y span), each span over its
// axis's domain fraction. Whole pixels, rounded down so the box never
// outgrows the room. Refuses a room with no plot area left after the
// margins, naming the sizes.
export function trueScaleBox(ts: TrueScale, layout: Obj, room: Box, margins: Margins): Box {
  const [x0, x1, y0, y1] = ts.extent;
  const fx = domainFraction(layout, ts.xaxis);
  const fy = domainFraction(layout, ts.yaxis);
  const plotW = room.width - margins.l - margins.r;
  const plotH = room.height - margins.t - margins.b;
  if (!(plotW > 0 && plotH > 0)) {
    throw new Error(`no room for the plot at true scale: the pane is ${room.width} × ${room.height} px and the figure's margins take ${margins.l + margins.r} × ${margins.t + margins.b} px`);
  }
  const scale = Math.min((plotW * fx) / (x1 - x0), (plotH * fy) / (y1 - y0));
  return {
    width: Math.floor(((x1 - x0) * scale) / fx + margins.l + margins.r),
    height: Math.floor(((y1 - y0) * scale) / fy + margins.t + margins.b),
  };
}
