// Plotly, loaded on first use: the shell does not pay for it at startup.
// The package's own minified file ships unchanged as an asset named by
// Plotly's version (vite.config.ts) and is loaded as a classic script, which
// defines window.Plotly. Shipped as a bundled chunk it would import the
// bundler's helpers from the app's main chunk, whose name changes with every
// change to the app, so the 4.5 MB file would change with it. One load is
// shared by every figure; a failed load is not kept, so the next figure
// tries again.

import plotlyUrl from "plotly.js-dist-min/plotly.min.js?url";

// The part of Plotly the client calls. Figures are the engine's dicts,
// passed through as plain data.
export interface PlotlyModule {
  newPlot(el: HTMLElement, data: unknown[], layout: Record<string, unknown>, config?: Record<string, unknown>): Promise<unknown>;
  relayout(el: HTMLElement, update: Record<string, unknown>): Promise<unknown>;
  // Redraws with new data and layout, keeping the user's zoom while the
  // layout's uirevision stays the same.
  react(el: HTMLElement, data: unknown[], layout: Record<string, unknown>, config?: Record<string, unknown>): Promise<unknown>;
  purge(el: HTMLElement): void;
}

// A drawn figure's size and its margins as Plotly laid them out: the
// figure's own margins grown to hold tick labels, axis titles and a colorbar
// (automargin), which only the drawn figure knows.
export interface DrawnLayout {
  width: number;
  height: number;
  margins: { l: number; r: number; t: number; b: number };
}

// Read from the layout Plotly computes and keeps on the element it drew into
// (`_fullLayout`, its size and `_size` margins). Not part of Plotly's typed
// interface, so an element Plotly has not drawn into, or a Plotly that keeps
// no such layout, is refused by name rather than guessed at.
export function drawnLayoutOf(el: HTMLElement): DrawnLayout {
  const full = (el as unknown as { _fullLayout?: { width?: unknown; height?: unknown; _size?: Record<string, unknown> } })._fullLayout;
  const size = full?._size;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
  const width = num(full?.width);
  const height = num(full?.height);
  const l = num(size?.["l"]);
  const r = num(size?.["r"]);
  const t = num(size?.["t"]);
  const b = num(size?.["b"]);
  if (width === undefined || height === undefined || l === undefined || r === undefined || t === undefined || b === undefined) {
    throw new Error("Plotly did not report the drawn figure's size and margins (_fullLayout), so its plot area cannot be sized");
  }
  return { width, height, margins: { l, r, t, b } };
}

declare global {
  interface Window {
    Plotly?: PlotlyModule;
  }
}

let pending: Promise<PlotlyModule> | null = null;

function loadScript(src: string): Promise<PlotlyModule> {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.async = true;
    script.onload = () => {
      const plotly = window.Plotly;
      if (plotly === undefined) reject(new Error(`${src} loaded but did not define Plotly`));
      else resolve(plotly);
    };
    script.onerror = () => reject(new Error(`the plotting library could not be loaded from ${src}`));
    document.head.appendChild(script);
  });
}

export function loadPlotly(): Promise<PlotlyModule> {
  if (pending === null) {
    const loaded = window.Plotly;
    pending = (loaded !== undefined ? Promise.resolve(loaded) : loadScript(plotlyUrl)).catch((e: unknown) => {
      pending = null;
      throw e instanceof Error ? e : new Error(String(e));
    });
  }
  return pending;
}
