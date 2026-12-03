// The colors the viewer picks for the electrodes' legend entries (board
// R22 part B): one per entry (an electrode under Each electrode, a group
// under a drive choice; DC voltage takes none), each Colors choice keeping
// its own. Session memory per workspace, keyed by the electrode's name or
// the group's key, kept across edits, Undo and Redo, cleared by a new deck,
// never saved in the deck. The engine resolves, checks and states every
// pick (view.scene and view.capture take them as `picks`); the client holds
// only what was picked.

import type { Raw } from "./deck";

// A pick: a slot of the electrode family (from 1; it follows the theme),
// the theme's neutral, or a custom color drawn as given in every theme.
export type PickValue = { slot: number } | { neutral: true } | { color: string };

// The picks held in a workspace: Colors choice id → entry key → pick.
export type PickMemory = Record<string, Record<string, PickValue>>;

// The pick held for an entry, or null.
export function pickOf(memory: PickMemory | undefined, choice: string, key: string): PickValue | null {
  return memory?.[choice]?.[key] ?? null;
}

// The memory with one entry's pick set, or removed (null).
export function withPick(memory: PickMemory | undefined, choice: string, key: string, pick: PickValue | null): PickMemory {
  const mine = { ...(memory?.[choice] ?? {}) };
  if (pick === null) delete mine[key];
  else mine[key] = pick;
  const out = { ...(memory ?? {}), [choice]: mine };
  if (Object.keys(mine).length === 0) delete out[choice];
  return out;
}

// The memory without one choice's picks (the legend's Reset colors).
export function withoutChoice(memory: PickMemory | undefined, choice: string): PickMemory {
  const out = { ...(memory ?? {}) };
  delete out[choice];
  return out;
}

// What view.scene and view.capture are asked for: every pick held, as the
// engine's list ({} when none, so a request without picks is unchanged).
export function picksArgsOf(memory: PickMemory | undefined): Raw {
  const picks = Object.entries(memory ?? {}).flatMap(([choice, byKey]) => Object.entries(byKey).map(([key, p]) => ({ choice, key, ...p })));
  return picks.length > 0 ? { picks } : {};
}

// On an assembly the picks are kept per stage (board R23 Q5): one memory
// per stage, shared by the whole assembly and Show › that stage (the stage
// being edited too), so a picked color follows its electrode. A deck's own
// picks are under DECK_SCOPE; the whole assembly's own entries that span
// the stages (Drive kind) under the whole assembly's subject.
export type ScopedPicks = Record<string, PickMemory>;
export const DECK_SCOPE = "";

// The scope a pick is held under: the entry's own stage when it names one
// (the whole assembly's legend), else what Show draws (a stage, the whole
// assembly, or, with no assembly, the deck).
export function pickScopeOf(show: string | null, stage: string | null | undefined): string {
  return stage ?? show ?? DECK_SCOPE;
}

// What view.scene and view.capture are asked for under Show: one stage's
// (or the deck's) picks as its own; on the whole assembly (`whole`) every
// stage's, each naming its stage, and the whole assembly's own, naming
// none.
export function scopedPicksArgsOf(memory: ScopedPicks | undefined, show: string | null, whole: string | null): Raw {
  if (show === null || show !== whole) return picksArgsOf(memory?.[pickScopeOf(show, null)]);
  const picks = Object.entries(memory ?? {}).flatMap(([scope, m]) => {
    if (scope === DECK_SCOPE) return [];
    const own = (picksArgsOf(m)["picks"] as Raw[] | undefined) ?? [];
    return scope === whole ? own : own.map((p) => ({ stage: scope, ...p }));
  });
  return picks.length > 0 ? { picks } : {};
}

// The scoped memory with one choice's picks dropped: on the whole assembly
// (`whole` shown) from every scope, else from the one shown.
export function withoutChoiceScoped(memory: ScopedPicks | undefined, show: string | null, whole: string | null, choice: string): ScopedPicks {
  const out: ScopedPicks = { ...(memory ?? {}) };
  const scopes = show !== null && show === whole ? Object.keys(out) : [pickScopeOf(show, null)];
  for (const sc of scopes) out[sc] = withoutChoice(out[sc], choice);
  return out;
}
