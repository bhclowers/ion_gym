// The View's Show on an open assembly (board R6_Assemblies): the whole
// assembly in the world frame, or one stage in its own frame, applied at
// once. Show is only what the views draw: the stage being edited does not
// change. The choices, their words and the default are the engine's
// (state.assembly.show); every view request carries the choice as its
// subject, except Show of the stage being edited, which is the loaded deck.

import type { AssemblySummary } from "../protocol/types";

// The subject the engine names the whole assembly by.
export const WHOLE_ASSEMBLY = "assembly";

// The Show in force: the choice made, when the engine still offers it, else
// the engine's default; null with no assembly (or an engine without Show).
export function showOf(asm: AssemblySummary | null | undefined, chosen: string | null): string | null {
  const show = asm?.show;
  if (show === undefined) return null;
  return chosen !== null && show.choices.some((c) => c.id === chosen) ? chosen : show.default;
}

// What the view requests carry for Show: nothing on a deck, or when Show is
// the stage being edited (the loaded deck itself); else the subject.
export function subjectArgsOf(asm: AssemblySummary | null | undefined, chosen: string | null): Record<string, unknown> {
  const show = showOf(asm, chosen);
  return show === null || show === asm?.editing ? {} : { subject: show };
}

// Whether the views draw the whole assembly.
export function showsWhole(asm: AssemblySummary | null | undefined, chosen: string | null): boolean {
  return showOf(asm, chosen) === WHOLE_ASSEMBLY;
}

// Whether the views draw the last assembly flight: under the whole
// assembly, and under one stage once the assembly has flown (that stage's
// part of it, board R12_Whole_assembly Q3).
export function drawsAssemblyFlight(asm: AssemblySummary | null | undefined, chosen: string | null): boolean {
  const show = showOf(asm, chosen);
  return show === WHOLE_ASSEMBLY || (show !== null && asm?.flight != null);
}

// The run whose paths the views draw: the last assembly flight under the
// whole assembly ("" before one, so the engine says why none is drawn) and
// under a stage once the assembly has flown, else the active stored run.
export function pathsRunOf(asm: AssemblySummary | null | undefined, chosen: string | null, active: string | null): string | null {
  return drawsAssemblyFlight(asm, chosen) ? (asm?.flight ?? "") : active;
}

// What view.paths and view.ion are asked with for Show: the subject, which
// names the stage being edited too while its part of the assembly flight is
// drawn (the loaded deck's own runs are not that part).
export function pathsSubjectArgsOf(asm: AssemblySummary | null | undefined, chosen: string | null): Record<string, unknown> {
  const show = showOf(asm, chosen);
  return show !== null && drawsAssemblyFlight(asm, chosen) ? { subject: show } : subjectArgsOf(asm, chosen);
}
