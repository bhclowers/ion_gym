// One engine figure, drawn with Plotly in its result tab. The figure's data
// and its own layout are the engine's; the client adds the frame skin for
// the theme in effect, the dark values of the engine theme's data colors in
// the dark theme (skin.ts), the plot text scale (Plot and view text, never
// the interface's Text size) and the pane's size. A plot-text change, or a
// theme change that swaps no data color, re-skins the drawn figure
// (relayout); a theme change that swaps data colors redraws it in place
// (react, keeping the zoom). The pane's size follows the tab
// (ResizeObserver), and the plot is purged when the tab closes or the
// figure is replaced. A figure is never drawn shorter than the height the
// engine laid it out for, times the plot text scale: the tab scrolls
// instead. A figure the engine states is true scale (trueScale.ts) is not
// stretched to the pane: after every draw, re-skin and resize its plot area
// is fitted inside the pane at one scale on both axes, and the figure is
// drawn centered. States: loading the library, drawn, or the reason it
// could not be drawn.

import { useEffect, useMemo, useRef, useState } from "react";
import { useEffectiveMode } from "../state/appearance";
import { useApp } from "../state/context";
import { PLOT_TEXT_SCALE } from "../state/prefs";
import { dataColorsFor, paletteOf, tokenValues } from "../theme/palettes";
import tokensCss from "../theme/tokens.css?raw";
import { drawnLayoutOf, loadPlotly, type PlotlyModule } from "./plotly";
import { colorwayPatch, dataColored, frameSkin, minHeightOf, swapsAny, textScalePatch, ticksPatch, withPatch, type Tokens } from "./skin";
import { trueScaleBox, trueScaleOf, type TrueScale } from "./trueScale";

export interface FigureDict {
  data: unknown[];
  layout: Record<string, unknown>;
}

export function isFigure(v: unknown): v is FigureDict {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return Array.isArray(o["data"]) && typeof o["layout"] === "object" && o["layout"] !== null && !Array.isArray(o["layout"]);
}

const CONFIG = { displaylogo: false, responsive: false };

type DrawState = { kind: "loading" } | { kind: "drawn" } | { kind: "error"; message: string };

// The pane's size in CSS pixels, or nothing when it has none yet (the
// figure then keeps the size its layout asks for).
function sizePatch(el: HTMLElement): Record<string, number> {
  const w = el.clientWidth;
  const h = el.clientHeight;
  return w > 0 && h > 0 ? { width: w, height: h } : {};
}

function messageOf(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// The theme's colors, the plot text scale and the tick counts it calls for
// in the pane, as one relayout update.
function skinOf(layout: Record<string, unknown>, tokens: Tokens, scale: number, el: HTMLElement): Record<string, string | number> {
  return { ...frameSkin(layout, tokens), ...textScalePatch(layout, scale), ...ticksPatch(layout, scale, sizePatch(el)) };
}

// The layout to draw: the engine's with the skin, the mode's colorway and
// the pane's size; a fixed uirevision keeps the user's zoom across redraws.
function layoutOf(figure: FigureDict, tokens: Tokens, scale: number, colors: Map<string, string>, el: HTMLElement): Record<string, unknown> {
  return withPatch(figure.layout, { ...skinOf(figure.layout, tokens, scale, el), ...colorwayPatch(figure.layout, colors), ...sizePatch(el), uirevision: "ion_gym" });
}

// A relayout can move Plotly's margins (tick labels change with the axis
// length), so the fit is checked against the drawn layout and repeated, at
// most this many times; the margins settle in one or two.
const FIT_PASSES = 4;

// Size a drawn true-scale figure for its pane: the largest box whose plot
// area draws the stated extent at one scale on both axes, from the margins
// Plotly laid out, with the tick counts for that box. Before the pane has a
// size there is nothing to fit to, and the figure keeps its drawn size.
async function fitTrueScale(Plotly: PlotlyModule, el: HTMLElement, ts: TrueScale, layout: Record<string, unknown>, scale: number): Promise<void> {
  const room = sizePatch(el);
  const width = room["width"];
  const height = room["height"];
  if (width === undefined || height === undefined) return;
  for (let pass = 0; pass < FIT_PASSES; pass++) {
    const drawn = drawnLayoutOf(el);
    const box = trueScaleBox(ts, layout, { width, height }, drawn.margins);
    if (Math.abs(box.width - drawn.width) < 1 && Math.abs(box.height - drawn.height) < 1) return;
    await Plotly.relayout(el, { ...box, ...ticksPatch(layout, scale, box) });
  }
}

// The figure's true-scale statement, or why it could not be read.
function statementOf(layout: Record<string, unknown>): { ts: TrueScale | null; problem: string | null } {
  try {
    return { ts: trueScaleOf(layout), problem: null };
  } catch (e) {
    return { ts: null, problem: messageOf(e) };
  }
}

export function FigureView({ figure, label }: { figure: FigureDict; label: string }) {
  const theme = useApp((s) => s.prefs.theme);
  const paletteId = useApp((s) => s.prefs.palette);
  const scale = useApp((s) => s.prefs.plotTextScale) / PLOT_TEXT_SCALE.base;
  const mode = useEffectiveMode(theme);
  const tokens = useMemo(() => tokenValues(tokensCss, paletteOf(paletteId), mode), [paletteId, mode]);
  const colors = useMemo(() => dataColorsFor(mode), [mode]);
  const ref = useRef<HTMLDivElement>(null);
  const plotly = useRef<PlotlyModule | null>(null);
  const drawn = useRef(false);
  // Whether the data as last drawn had colors swapped, so a theme change
  // knows when the traces must be redrawn.
  const drawnSwapped = useRef(false);
  const statement = useMemo(() => statementOf(figure.layout), [figure]);
  const latest = useRef({ tokens, scale, colors, figure, ts: statement.ts });
  latest.current = { tokens, scale, colors, figure, ts: statement.ts };
  // Fits run one after another, so a resize during a fit waits for it.
  const fitting = useRef<Promise<void>>(Promise.resolve());
  const [state, setState] = useState<DrawState>({ kind: "loading" });
  const minHeight = minHeightOf(figure.layout, scale);

  // Fit a true-scale figure to its pane (nothing for any other figure). A
  // failed fit is reported by the caller through the promise returned; the
  // queue itself carries on to the next fit.
  const fit = (Plotly: PlotlyModule, el: HTMLElement): Promise<void> => {
    const { ts, figure: f, scale: s } = latest.current;
    if (ts === null) return Promise.resolve();
    const next = fitting.current.then(() => fitTrueScale(Plotly, el, ts, f.layout, s));
    fitting.current = next.catch(() => undefined);
    return next;
  };

  // Draw the figure, and draw it afresh when the command is run again.
  useEffect(() => {
    const el = ref.current;
    if (el === null) return;
    let alive = true;
    if (statement.problem !== null) {
      setState({ kind: "error", message: statement.problem });
      return;
    }
    setState({ kind: "loading" });
    loadPlotly()
      .then(async (Plotly) => {
        if (!alive) return;
        plotly.current = Plotly;
        const { tokens: t, scale: s, colors: c } = latest.current;
        // Plotly writes into the traces it is given; the stored result stays as the engine sent it.
        await Plotly.newPlot(el, dataColored(figure.data, c), layoutOf(figure, t, s, c, el), CONFIG);
        if (!alive) return;
        await fit(Plotly, el);
        if (!alive) return;
        drawnSwapped.current = swapsAny(figure.data, c);
        drawn.current = true;
        setState({ kind: "drawn" });
      })
      .catch((e: unknown) => {
        if (alive) setState({ kind: "error", message: messageOf(e) });
      });
    return () => {
      alive = false;
      drawn.current = false;
      plotly.current?.purge(el);
    };
  }, [figure]);

  // A theme, palette or text-size change re-skins the frame (relayout); when
  // the theme swaps data colors too, the figure is redrawn in place. Either
  // can move the margins, so a true-scale figure is fitted again after.
  useEffect(() => {
    const el = ref.current;
    const Plotly = plotly.current;
    if (el === null || !drawn.current || Plotly === null) return;
    const fail = (e: unknown) => setState({ kind: "error", message: messageOf(e) });
    const swapped = swapsAny(figure.data, colors);
    if (swapped || drawnSwapped.current) {
      drawnSwapped.current = swapped;
      Plotly.react(el, dataColored(figure.data, colors), layoutOf(figure, tokens, scale, colors, el), CONFIG)
        .then(() => fit(Plotly, el))
        .catch(fail);
      return;
    }
    Plotly.relayout(el, { ...skinOf(figure.layout, tokens, scale, el), ...colorwayPatch(figure.layout, colors, true) })
      .then(() => fit(Plotly, el))
      .catch(fail);
  }, [tokens, scale, colors, figure]);

  // The figure follows its pane's size, and so do its tick counts; a
  // true-scale figure is fitted to the pane's new size instead.
  useEffect(() => {
    const el = ref.current;
    if (el === null || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const size = sizePatch(el);
      const Plotly = plotly.current;
      if (!drawn.current || Plotly === null || Object.keys(size).length === 0) return;
      const fail = (e: unknown) => setState({ kind: "error", message: messageOf(e) });
      if (latest.current.ts !== null) {
        fit(Plotly, el).catch(fail);
        return;
      }
      Plotly.relayout(el, { ...size, ...ticksPatch(latest.current.figure.layout, latest.current.scale, size) }).catch(fail);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  return (
    <div className="figure-view" data-figure-state={state.kind}>
      <div
        className="figure-plot"
        ref={ref}
        role="img"
        aria-label={label}
        data-true-scale={statement.ts !== null || undefined}
        style={minHeight === undefined ? undefined : { minHeight: `${minHeight}px` }}
      />
      {state.kind === "loading" && <p className="figure-note muted">Loading the plotting library…</p>}
      {state.kind === "error" && (
        <p className="problem figure-note" role="alert">
          The figure could not be drawn: {state.message}
        </p>
      )}
    </div>
  );
}
