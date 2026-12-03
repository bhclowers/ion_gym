// The top bar keeps its layout as values change (board R11_Top_bar, option
// A): the pipeline strip is six squares and a named slot of fixed size
// (gone when every stage is fresh), the
// run readout the same four slots whatever the job says (and with no job
// yet), each slot of fixed width in tabular figures; the deck's block never
// shrinks or wraps and is capped at 200 px at 100 % text. jsdom lays nothing
// out, so this reads the structure and the style sheet's rules; that the
// widths hold on screen is checked by eye in a browser.

import { act, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport } from "../protocol/fixtures";
import { STAGES, type EngineState, type JobInfo, type StageName } from "../protocol/types";
import { PipelineChips } from "../shell/PipelineStrip";
import { JobProgress } from "../shell/TopBar";
import { StoreProvider } from "../state/context";
import { createAppStore } from "../state/store";
import appCss from "../styles/app.css?raw";
import scaleCss from "../theme/scale.css?raw";
import tokensCss from "../theme/tokens.css?raw";
import { einzelState } from "./helpers";

// The declarations of every rule whose selector list names `selector`
// exactly (comments removed), joined.
function ruleOf(selector: string): string {
  const css = appCss.replace(/\/\*[\s\S]*?\*\//g, "");
  const bodies = Array.from(css.matchAll(/([^{}]+)\{([^}]*)\}/g))
    .filter((m) => m[1]!.split(",").some((s) => s.trim() === selector))
    .map((m) => m[2]!);
  if (bodies.length === 0) throw new Error(`app.css has no rule "${selector}"`);
  return bodies.join("\n");
}

// --- the pipeline strip ----------------------------------------------------

type Statuses = Partial<Record<StageName, [string, string]>>;

function withPipeline(statuses: Statuses): EngineState {
  const pipeline = Object.fromEntries(Object.entries(statuses).map(([k, [status, reason]]) => [k, { status, reason }]));
  return { ...einzelState, pipeline } as EngineState;
}

const FIVE_STALE: Statuses = {
  geometry: ["fresh", "the deck is loaded"],
  raster: ["fresh", ""],
  solve: ["stale", "a voltage changed since the last solve"],
  weights: ["stale", "waits on solve"],
  fly: ["stale", "waits on solve"],
  analyze: ["stale", "waits on fly"],
};
const FLYING: Statuses = { ...FIVE_STALE, solve: ["fresh", ""], weights: ["fresh", ""], fly: ["running", "fly.run is running"] };
const ALL_FRESH: Statuses = Object.fromEntries(STAGES.map((s) => [s, ["fresh", ""]]));

function renderStrip(statuses: Statuses) {
  const store = createAppStore(createMockTransport());
  store.setState({ state: withPipeline(statuses) });
  render(
    <StoreProvider store={store}>
      <PipelineChips />
    </StoreProvider>,
  );
  const group = screen.getByRole("group", { name: "Pipeline" });
  return { store, group };
}

const squares = (group: HTMLElement) => Array.from(group.querySelectorAll<HTMLElement>("li[data-stage]"));
const named = (group: HTMLElement) => group.querySelector<HTMLElement>(".stage-next");
const iconOf = (el: Element) => Array.from(el.querySelector("svg")?.classList ?? []).find((c) => c !== "tabler-icon" && c.startsWith("tabler-icon-")) ?? null;

describe("the pipeline strip", () => {
  it("is six squares in pipeline order under the label Pipeline, each an icon whose shape is its status; the name, status and the engine's reason are its tooltip and its text for assistive technology", () => {
    const { group } = renderStrip({
      geometry: ["fresh", "the deck is loaded"],
      raster: ["pending", "not yet computed"],
      solve: ["running", "field.solve is running"],
      weights: ["failed", "the solve failed"],
      fly: ["stale", ""],
    });
    const sq = squares(group);
    expect(sq.map((s) => s.getAttribute("data-stage"))).toEqual([...STAGES]);
    expect(sq.map(iconOf)).toEqual(["tabler-icon-circle-check", "tabler-icon-circle-dashed", "tabler-icon-loader", "tabler-icon-circle-x", "tabler-icon-alert-triangle", "tabler-icon-circle-dashed"]);
    expect(sq.map((s) => s.getAttribute("data-status"))).toEqual(["fresh", "pending", "running", "failed", "stale", "not reported"]);
    expect(sq.map((s) => s.title)).toEqual([
      "geometry: fresh (the deck is loaded)",
      "raster: pending (not yet computed)",
      "solve: running (field.solve is running)",
      "weights: failed (the solve failed)",
      "fly: stale",
      "analyze: not reported",
    ]);
    // nothing is shown but the icon: the words are for assistive technology
    for (const s of sq) {
      expect(Array.from(s.children).map((c) => (c.tagName === "svg" ? "svg" : c.className))).toEqual(["svg", "sr-only"]);
      expect(s.querySelector("svg")?.getAttribute("aria-hidden")).toBe("true");
    }
    expect(sq.map((s) => s.textContent)).toEqual([
      "geometry fresh: the deck is loaded",
      "raster pending: not yet computed",
      "solve running: field.solve is running",
      "weights failed: the solve failed",
      "fly stale",
      "analyze not reported",
    ]);
    // each square wears its status's fill
    expect(sq.map((s) => s.classList.contains(`stage-${s.getAttribute("data-status")!.replace(" ", "-")}`))).toEqual([true, true, true, true, true, true]);
    expect(within(group).getByText("Pipeline").className).toBe("pipeline-label");
  });

  it("names the first stage that is not fresh with its status, in its fill, last; with every stage fresh the slot goes and the six squares end the strip", () => {
    const { store, group } = renderStrip(FIVE_STALE);
    const last = () => group.lastElementChild as HTMLElement;
    expect(last()).toBe(named(group));
    expect(named(group)?.getAttribute("data-next-stage")).toBe("solve");
    expect(named(group)?.textContent).toBe("solve stale");
    expect(named(group)?.querySelector(".stage-name")?.textContent).toBe("solve");
    expect(named(group)?.classList.contains("stage-stale")).toBe(true);
    expect(named(group)?.title).toBe("solve: stale (a voltage changed since the last solve)");

    act(() => store.setState({ state: withPipeline(FLYING) }));
    expect(named(group)?.getAttribute("data-next-stage")).toBe("fly");
    expect(named(group)?.textContent).toBe("fly running");
    expect(named(group)?.classList.contains("stage-running")).toBe(true);

    act(() => store.setState({ state: withPipeline(ALL_FRESH) }));
    expect(named(group)).toBeNull();
    expect(last().className).toBe("stages");
    expect(squares(group)).toHaveLength(6);

    // a stage going stale again brings the slot back, last
    act(() => store.setState({ state: withPipeline(FIVE_STALE) }));
    expect(last()).toBe(named(group));
    expect(named(group)?.getAttribute("data-next-stage")).toBe("solve");
  });

  it("a stage not yet run (pending) is quiet: the plain square in muted ink, never the stale amber; stale is amber, failed red; the named slot takes the same fill", () => {
    const { store, group } = renderStrip({
      geometry: ["fresh", "the deck is loaded"],
      raster: ["pending", "not yet computed"],
      solve: ["pending", "waits on raster"],
      weights: ["pending", "waits on raster"],
      fly: ["pending", "waits on raster"],
      analyze: ["pending", "waits on fly"],
    });
    const fills = (cls: string) => squares(group).filter((s) => s.classList.contains(cls)).map((s) => s.getAttribute("data-stage"));
    expect(fills("stage-pending")).toEqual(["raster", "solve", "weights", "fly", "analyze"]);
    expect(fills("stage-stale")).toEqual([]);
    expect(named(group)?.textContent).toBe("raster pending");
    expect(named(group)?.classList.contains("stage-pending")).toBe(true);
    expect(named(group)?.classList.contains("stage-stale")).toBe(false);
    // the quiet rule: muted ink on the plain square; no status fill
    const pending = ruleOf(".stage-pending");
    expect(pending).toContain("color: var(--ig-ui-muted);");
    expect(pending).not.toMatch(/stale|warn|error|background/);

    act(() =>
      store.setState({
        state: withPipeline({ geometry: ["fresh", ""], raster: ["fresh", ""], solve: ["fresh", ""], weights: ["stale", "the drive changed"], fly: ["failed", "fly.run failed"], analyze: ["pending", "waits on fly"] }),
      }),
    );
    expect(fills("stage-stale")).toEqual(["weights"]);
    expect(fills("stage-failed")).toEqual(["fly"]);
    expect(fills("stage-pending")).toEqual(["analyze"]);
    expect(named(group)?.classList.contains("stage-stale")).toBe(true);
  });

  it("with an assembly open, Fly and Analyze are the whole assembly's while it is what flies, and the stage's own for This stage alone", () => {
    const solved: Statuses = { ...ALL_FRESH, fly: ["pending", "not yet computed"], analyze: ["pending", "waits on fly"] };
    const { store, group } = renderStrip(solved);
    const assembly = {
      name: "a",
      editing: "s1",
      stages: [],
      birth: null,
      edited: false,
      line: "",
      pipeline: { fly: { status: "fresh", reason: "the assembly flown as it stands" }, analyze: { status: "fresh", reason: "the flight's Handoff counts (Analyze › Handoff)" } },
    };
    act(() => store.setState({ state: { ...withPipeline(solved), assembly } as EngineState, flyScope: "all" }));
    const at = (stage: string) => squares(group).find((s) => s.getAttribute("data-stage") === stage)!;
    expect(at("fly").getAttribute("data-status")).toBe("fresh");
    expect(at("fly").title).toBe("fly: fresh (the assembly flown as it stands)");
    expect(at("analyze").getAttribute("data-status")).toBe("fresh");
    expect(named(group)).toBeNull();
    act(() => store.setState({ flyScope: "one" }));
    expect(at("fly").getAttribute("data-status")).toBe("pending");
    expect(named(group)?.getAttribute("data-next-stage")).toBe("fly");
  });

  it("every part has a fixed size that scales with the text, never with the statuses; the named slot ends a longer value in an ellipsis; the fills are the stage tokens", () => {
    expect(ruleOf(".pipeline")).toMatch(/flex: none;/);
    const square = "calc(var(--ig-ui-control-sm) * var(--ig-ui-scale))";
    const stage = ruleOf(".stage");
    expect(stage).toContain(`width: ${square};`);
    expect(stage).toContain(`height: ${square};`);
    expect(stage).toMatch(/flex: none;/);
    const next = ruleOf(".stage-next");
    expect(next).toMatch(/\n\s*width: \d+(\.\d+)?em;/);
    expect(next).toContain(`height: ${square};`);
    expect(next).toMatch(/flex: none;/);
    expect(next).toMatch(/overflow: hidden;/);
    expect(next).toMatch(/text-overflow: ellipsis;/);
    expect(next).toMatch(/white-space: nowrap;/);
    expect(ruleOf(".stage-fresh")).toContain("var(--ig-ui-fresh-bg)");
    expect(ruleOf(".stage-stale")).toContain("var(--ig-ui-stale-bg)");
    expect(ruleOf(".stage-failed")).toContain("var(--ig-ui-error-bg)");
    expect(ruleOf(".stage-running")).toContain("var(--ig-ui-accent-soft)");
  });
});

// --- the run readout -------------------------------------------------------

function readoutOf(job: JobInfo | null) {
  const { container, unmount } = render(<JobProgress job={job} precision={4} />);
  const root = container.querySelector<HTMLElement>(".job-progress")!;
  expect(root).not.toBeNull();
  const slots = Array.from(root.children).filter((k) => k.classList.contains("job-slot"));
  const out = {
    cls: slots.map((k) => [...k.classList].filter((c) => c === "job-slot" || /^job-(icon|bar|count|elapsed)$/.test(c)).join(" ")),
    text: slots.map((k) => k.textContent ?? ""),
    icon: iconOf(slots[0]!),
    fill: [...slots[0]!.classList].find((c) => /^job-(none|running|done|failed|stopped)$/.test(c)) ?? null,
    title: root.getAttribute("title"),
    role: root.getAttribute("role"),
    live: root.getAttribute("aria-live"),
    sr: root.querySelector(".sr-only")?.textContent ?? null,
    whole: root.textContent ?? "",
  };
  unmount();
  return out;
}

const SLOTS = ["job-slot job-icon", "job-slot job-bar", "job-slot job-count", "job-slot job-elapsed"];

describe("the run readout keeps one width", () => {
  it("the same four slots with no job, a job without counts, a running count, a finished, a failed and a stopped one; the icon's shape is the job's status", () => {
    const jobs: (JobInfo | null)[] = [
      null,
      { id: "a", name: "field.solve", status: "running", progress: {} } as JobInfo,
      { id: "b", name: "fly.run", status: "running", progress: { done: 9, total: 750, elapsed_s: 0.31 } } as JobInfo,
      { id: "b", name: "fly.run", status: "done", progress: { done: 750, total: 750, elapsed_s: 6.123456 } } as JobInfo,
      { id: "c", name: "field.solve", status: "failed", progress: { elapsed_s: 1.5 } } as JobInfo,
      { id: "d", name: "fly.run", status: "stopped", progress: { done: 318, total: 750, elapsed_s: 2.6 } } as JobInfo,
    ];
    const seen = jobs.map(readoutOf);
    for (const s of seen) expect(s.cls).toEqual(SLOTS);
    expect(seen.map((s) => s.text)).toEqual([
      ["", "", "", ""],
      ["", "", "", ""],
      ["", "", "9 / 750", "0.31 s"],
      ["", "", "750 / 750", "6.123 s"],
      ["", "", "", "1.5 s"],
      ["", "", "318 / 750", "2.6 s"],
    ]);
    expect(seen.map((s) => s.icon)).toEqual([null, "tabler-icon-loader", "tabler-icon-loader", "tabler-icon-circle-check", "tabler-icon-circle-x", "tabler-icon-player-stop"]);
    expect(seen.map((s) => s.fill)).toEqual(["job-none", "job-running", "job-running", "job-done", "job-failed", "job-stopped"]);
  });

  it("the job's name and status word are not shown: they are the tooltip and the live region's accessible text", () => {
    const empty = readoutOf(null);
    expect([empty.role, empty.live, empty.title, empty.sr]).toEqual(["status", "polite", null, null]);
    const r = readoutOf({ id: "b", name: "fly.run", status: "running", progress: { done: 318, total: 750, elapsed_s: 2.6 } } as JobInfo);
    expect([r.role, r.live]).toEqual(["status", "polite"]);
    expect(r.title).toBe("fly.run running 318 / 750 2.6 s");
    expect(r.sr).toBe("fly.run running");
    expect(r.whole).toBe("fly.run running318 / 7502.6 s");
    for (const t of r.text) expect(t).not.toMatch(/fly\.run|running/);
  });

  it("every slot has a fixed width in the font's size or figure width, never shrinks, and ends a longer value in an ellipsis; the readout uses tabular figures", () => {
    const readout = ruleOf(".job-progress");
    expect(readout).toMatch(/flex: none;/);
    expect(readout).toMatch(/font-variant-numeric: tabular-nums;/);
    const slot = ruleOf(".job-slot");
    expect(slot).toMatch(/flex: none;/);
    expect(slot).toMatch(/text-overflow: ellipsis;/);
    expect(slot).toMatch(/white-space: nowrap;/);
    expect(ruleOf(".job-icon")).toMatch(/\n\s*width: \d+(\.\d+)?em;/);
    expect(ruleOf(".job-icon")).toMatch(/\n\s*height: \d+(\.\d+)?em;/);
    for (const name of ["job-count", "job-elapsed"]) expect(ruleOf(`.${name}`)).toMatch(/\n\s*width: \d+(\.\d+)?ch;/);
    expect(ruleOf(".job-bar")).toMatch(/\n\s*width: calc\(var\(--sc-control-lg\) \* \d+(\.\d+)?\);/);
  });
});

// --- the deck's block ------------------------------------------------------

describe("the deck's block", () => {
  it("never shrinks under the row's other items; its name and coordinates stay on one line each and end in an ellipsis", () => {
    const block = ruleOf(".deck-block");
    expect(block).toMatch(/flex: none;/);
    expect(block).not.toMatch(/min-width: 0/);
    const lines = ruleOf(".deck-coords");
    expect(appCss).toContain(".deck-title,\n.deck-coords {");
    expect(lines).toMatch(/white-space: nowrap;/);
    expect(lines).toMatch(/text-overflow: ellipsis;/);
    expect(lines).toMatch(/overflow: hidden;/);
  });

  it("is capped at 200 px at 100 % text, a cap that scales with the text size", () => {
    const cap = /max-width: calc\(var\(--sc-inspector-width\) \* (\d+) \/ (\d+)\);/.exec(ruleOf(".deck-block"));
    expect(cap).not.toBeNull();
    const inspector = /--ig-ui-inspector-width: (\d+)px;/.exec(tokensCss);
    expect(inspector).not.toBeNull();
    expect((Number(inspector![1]) * Number(cap![1])) / Number(cap![2])).toBe(200);
    expect(scaleCss).toContain("--sc-inspector-width: calc(var(--ig-ui-inspector-width) * var(--ig-ui-scale));");
  });
});
