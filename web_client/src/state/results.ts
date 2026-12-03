// The right-hand pane's tabs: the views, then one result tab per analysis
// and one for every other command's result. Running a command fills its own
// tab and replaces what that tab held; the left never shows a result.

import type { WorkspaceId } from "./workspaces";

export const RESULT_TABS = ["plot", "stats", "thermal", "hotspots", "impact", "pe", "handoff", "beam", "result"] as const;
export type ResultTabId = (typeof RESULT_TABS)[number];
// The Deck JSON tab (R6_Files) holds the live deck as editable text: an
// editor, not a command's result.
export type PaneTab = "view" | "json" | ResultTabId;

export const PANE_TAB_LABEL: Record<PaneTab, string> = {
  view: "View",
  json: "Deck JSON",
  plot: "Plot",
  stats: "Stats",
  thermal: "Thermal",
  hotspots: "Hotspots",
  impact: "Impact",
  pe: "PE surface",
  handoff: "Handoff",
  beam: "Beam",
  result: "Result",
};

// The analyses and readouts that have a tab of their own; every other
// command's result goes to the Result tab.
const TAB_OF_COMMAND: Readonly<Record<string, ResultTabId>> = {
  "analysis.plot": "plot",
  "analysis.stats": "stats",
  "analysis.thermal": "thermal",
  "analysis.hotspots": "hotspots",
  "analysis.impact": "impact",
  "physics.pe_surface": "pe",
  "assembly.fly": "handoff",
  "assembly.beam_phase": "beam",
};

// A result tab that belongs to one section (R5_Readouts): choosing the
// section opens its tab, and choosing the tab selects the section.
export const TAB_SECTION: Partial<Record<Exclude<PaneTab, "view">, { ws: WorkspaceId; section: string }>> = {
  pe: { ws: "analyze", section: "pe" },
  json: { ws: "load", section: "json" },
};

export function sectionTab(ws: WorkspaceId, section: string): PaneTab | null {
  const hit = Object.entries(TAB_SECTION).find(([, v]) => v.ws === ws && v.section === section);
  return hit === undefined ? null : (hit[0] as PaneTab);
}

export function resultTabOf(command: string): ResultTabId {
  return TAB_OF_COMMAND[command] ?? "result";
}

// What each empty tab says: what it is, why it is empty and how to fill it.
export const EMPTY_TEXT: Record<ResultTabId, string> = {
  plot: "No plot yet. Choose the channels in Analyze › Plot and press Plot.",
  stats: "No statistics yet. Fly the ions, or compute them in Analyze › Stats.",
  thermal: "No temperature assessed yet. Choose a mass in Analyze › Thermal and assess it.",
  hotspots: "No hot-spot map yet. Set the threshold in Analyze › Hotspots and map them.",
  impact: "No impact map yet. Choose a surface in Analyze › Impact and show the impacts.",
  pe: "No PE surface yet. Choose a species in Analyze › PE surface and press Compute PE surface.",
  handoff: "No assembly flight yet. Fly the whole assembly (Fly › Flight) and the per-stage counts and seams land here.",
  beam: "No phase space yet. Open Ions › Beam: Fit to packet and Apply draw the packet here.",
  result: "No command result yet. A command run from a section's form shows its result here.",
};

// A tab's content: the command's result, or, for an analysis the engine
// refused or that failed, its reason in the engine's words.
export interface StoredResult {
  command: string;
  result?: unknown;
  refusal?: { kind: "refused" | "failed"; type: string | null; message: string };
}

// The commands whose refusal shows in their own tab rather than a dialog:
// the analyses, whose tab is open when they run.
export function refusesInTab(command: string): boolean {
  return resultTabOf(command) !== "result";
}

// The tabs the pane shows: the view (and in I/O the Deck JSON), Plot and
// Stats always; the other
// analyses in Analyze, or anywhere once they hold a result; the PE surface
// in Analyze, or anywhere once it holds one; with an assembly loaded, its
// Handoff (R6_Assemblies) and, in Ions, its Beam (R7_Beam), the Beam also
// anywhere once it holds one; Result once it holds one.
export function paneTabs(ws: WorkspaceId, filled: Partial<Record<ResultTabId, StoredResult>>, assembly = false): PaneTab[] {
  const always: PaneTab[] = ws === "load" ? ["view", "json", "plot", "stats"] : ["view", "plot", "stats"];
  const analyses: ResultTabId[] = ["thermal", "hotspots", "impact"];
  const shown = analyses.filter((t) => ws === "analyze" || filled[t] !== undefined);
  const pe: PaneTab[] = ws === "analyze" || filled.pe !== undefined ? ["pe"] : [];
  const asm: PaneTab[] = !assembly ? [] : ws === "ions" || filled.beam !== undefined ? ["beam", "handoff"] : ["handoff"];
  return [...always, ...shown, ...pe, ...asm, ...(filled.result !== undefined ? (["result"] as const) : [])];
}
