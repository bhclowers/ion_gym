// The open assembly as the engine shows it (assembly.show, assembly.seams):
// its stages, the beam in one line, the seams, what Solve all stages
// solves, what each choice of What flies flies, and the last flight's
// Handoff. Every word and number here is the engine's.

import { useMemo } from "react";
import type { AssemblySummary } from "../protocol/types";
import { useApp } from "./context";
import { useQuery } from "./queries";

export interface Tone {
  text: string;
  tone: string;
}

export interface StageRow {
  index: number;
  name: string;
  editing: boolean;
  born_here: boolean;
  coords_label: string;
  gas: string;
  frame: string;
  pose_text: string;
  exit_text: string;
  field: { state: string; label: string; tone: string };
  cost: { text: string; est_text: string | null; cached: boolean };
  source_flies: boolean;
  source_note: string | null;
}

export interface SeamRow {
  index: number;
  from_stage: string;
  to_stage: string;
  label: string;
  plane: string;
  measured?: boolean;
  text?: string;
  e_text?: string;
  dc_text?: string;
  tol_text?: string;
  verdict?: string;
  verdict_label?: string;
  tone?: string;
}

export interface FlyScope {
  id: "all" | "one";
  command: string;
  label: string;
  sub: string;
  births: string;
  seams: string;
  before: string;
  fly_label: string;
}

export interface HandoffRow {
  stage: string;
  label: string;
  span: string;
  values: Record<string, number | null>;
}

export interface Handoff {
  name: string;
  n: number;
  seed: number;
  births: string;
  columns: { key: string; label: string }[];
  stages: HandoffRow[];
  lost_at_birth: number;
  detected: number;
  transmitted: string;
  note: string | null;
  seams: SeamRow[];
  conventions: string[];
  stale: boolean;
  reason: string | null;
}

export interface AssemblyShow {
  name: string;
  schema: string;
  file: string | null;
  file_name: string | null;
  header: string;
  edited: boolean;
  chip: Tone;
  editing: string;
  birth: string | null;
  stages: StageRow[];
  beam: { line: string; kind: string };
  seams: SeamRow[];
  solve: { stages: string[]; cost: string; disabled: string | null; note: string };
  fly: FlyScope[];
  handoff: Handoff | null;
}

export function useAssembly(): AssemblySummary | null {
  return useApp((s) => s.state?.assembly ?? null);
}

// A query's answer, kept on screen while it is read again (the store keeps
// the last answer through a re-read); null before any, or on an error.
function answerOf<T>(entry: { status: string; result?: unknown } | undefined): T | null {
  return entry === undefined || entry.status === "error" || entry.result === undefined ? null : (entry.result as T);
}

// assembly.show for the current deck epoch, or null with no assembly.
export function useAssemblyShow(): { show: AssemblyShow | null; problem: string | null } {
  const asm = useAssembly();
  const entry = useQuery("assembly.show", asm === null ? null : {});
  return useMemo(
    () => ({
      show: asm === null ? null : answerOf<AssemblyShow>(entry),
      problem: entry?.status === "error" ? (entry.problem ?? null) : null,
    }),
    [asm, entry],
  );
}

// assembly.seams: each seam measured, or why it is not.
export function useSeams(): SeamRow[] | null {
  const asm = useAssembly();
  const entry = useQuery("assembly.seams", asm === null ? null : {});
  return answerOf<{ seams: SeamRow[] }>(entry)?.seams ?? null;
}

// The class of an engine tone (ok, info, warn, err, plain).
export function toneClass(tone: string | undefined): string {
  return `tone tone-${tone ?? "plain"}`;
}
