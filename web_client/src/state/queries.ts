// Hooks that read engine queries for the panels: each asks the store to
// read it for the current deck epoch (the deck or the history changed) and
// returns the cached entry.

import { useEffect, useMemo } from "react";
import type { Advisory, ChoiceSources, CommandInfo, SchemaProperty } from "../protocol/types";
import { choiceLabelsOf } from "../forms/schema";
import { LABEL_MODE_ARG, LABEL_MODE_SOURCE, labelModeOf, withLabels } from "./commands";
import { useApp } from "./context";
import { queryKey, type QueryEntry } from "./store";
import type { Raw } from "./deck";
import { viewSceneKeyOf } from "./viewData";
import { viewAdvisoriesOf } from "../viewport/status";

// The "Name species by" preference (board R10_Ion_labels): the mode in
// effect (the viewer's, else the engine's default), the viewer's choice
// (undefined until one is made, when requests leave label_mode out), the
// schema argument its label and help come from (undefined when the engine
// has none), its choices and each one's name, as the engine gives them.
export interface LabelMode {
  mode: string | null;
  chosen: string | undefined;
  arg: SchemaProperty | undefined;
  choices: string[];
  names: Record<string, string>;
}

export function useLabelMode(): LabelMode {
  const source = useApp((s) => s.command(LABEL_MODE_SOURCE));
  const chosen = useApp((s) => s.prefs.ionLabels);
  const arg = source?.schema.properties?.[LABEL_MODE_ARG];
  return {
    mode: labelModeOf(source, chosen),
    chosen,
    arg,
    choices: (arg?.enum ?? []).filter((c): c is string => typeof c === "string"),
    names: choiceLabelsOf(arg?.["x-choice-labels"]) ?? {},
  };
}

// A command's arguments with the "Name species by" preference (withLabels).
export function useWithLabels(command: string): (args: Raw) => Raw {
  const info: CommandInfo | undefined = useApp((s) => s.command(command));
  const chosen = useApp((s) => s.prefs.ionLabels);
  return (args) => withLabels(info, args, chosen);
}

// args null: nothing to read (no deck, or nothing chosen yet). A query of
// the deck waits for one; `anyDeck`: a query that reads no deck (I/O ›
// Meshes' sizing and preview) is asked with or without one.
// `refusalIsAnswer`: a query asked for its refusal (store.ensureQuery): the
// engine's words are read where they are shown, not logged as a warning.
export function useQuery(name: string, args: Raw | null, anyDeck = false, refusalIsAnswer = false): QueryEntry | undefined {
  const key = args === null ? null : queryKey(name, args);
  const entry = useApp((s) => (key === null ? undefined : s.queries[key]));
  const epoch = useApp((s) => s.epoch);
  const ensure = useApp((s) => s.ensureQuery);
  const hasDeck = useApp((s) => s.state?.deck != null);
  const started = useApp((s) => s.started);
  const asks = anyDeck ? started : hasDeck;
  useEffect(() => {
    if (key !== null && args !== null && asks) void ensure(name, args, refusalIsAnswer ? { refusalIsAnswer } : undefined);
    // `key` stands for `args` (a fresh object on every render).
  }, [key, epoch, asks, ensure, name, refusalIsAnswer]);
  return entry;
}

export interface Choices {
  sources: ChoiceSources | null;
  problem: string | null;
}

export function useChoices(): Choices {
  const entry = useQuery("deck.choices", {});
  return useMemo(() => {
    const sources = (entry?.result as { sources?: ChoiceSources } | undefined)?.sources ?? null;
    return { sources, problem: entry?.status === "error" ? (entry.problem ?? null) : null };
  }, [entry]);
}

// A setter's current values (deck.values); `name` names the deck item for a
// named setter (a group, an electrode, a wave's prefix).
export interface DeckValues {
  values: Raw | null;
  loading: boolean;
  problem: string | null;
  // What the engine derives beside the values, read only (source.set: each
  // mass's m/z); null when it derives nothing.
  derived?: Raw | null;
}

export function useDeckValues(command: string, name: string | null | undefined): DeckValues {
  const args = useMemo(() => (name === null || name === undefined ? { command } : { command, name }), [command, name]);
  const entry = useQuery("deck.values", args);
  return useMemo(() => {
    const result = entry?.result as { values?: Raw; derived?: Raw } | undefined;
    const values = result?.values ?? null;
    return {
      derived: entry?.status === "error" ? null : (result?.derived ?? null),
      values: entry?.status === "error" ? null : values,
      loading: entry === undefined || entry.status === "loading",
      problem: entry?.status === "error" ? (entry.problem ?? null) : null,
    };
  }, [entry]);
}

// One setter's current values for several named deck items at once (the
// rows of a table), by name.
export function useDeckValuesMany(command: string, names: readonly string[]): Record<string, DeckValues> {
  const queries = useApp((s) => s.queries);
  const epoch = useApp((s) => s.epoch);
  const ensure = useApp((s) => s.ensureQuery);
  const hasDeck = useApp((s) => s.state?.deck != null);
  const key = JSON.stringify(names);
  useEffect(() => {
    if (!hasDeck) return;
    for (const name of names) void ensure("deck.values", { command, name });
    // `key` stands for `names` (a fresh array on every render).
  }, [key, epoch, hasDeck, ensure, command]);
  return useMemo(() => {
    const out: Record<string, DeckValues> = {};
    for (const name of names) {
      const entry = queries[queryKey("deck.values", { command, name })];
      const values = (entry?.result as { values?: Raw } | undefined)?.values ?? null;
      out[name] = {
        values: entry?.status === "error" ? null : values,
        loading: entry === undefined || entry.status === "loading",
        problem: entry?.status === "error" ? (entry.problem ?? null) : null,
      };
    }
    return out;
  }, [queries, key, command]);
}

export function useAdvisories(): { advisories: Advisory[] | null; problem: string | null } {
  const entry = useQuery("deck.advisories", {});
  return useMemo(() => {
    const list = (entry?.result as { advisories?: Advisory[] } | undefined)?.advisories ?? null;
    return { advisories: list, problem: entry?.status === "error" ? (entry.problem ?? null) : null };
  }, [entry]);
}

// The view advisories of what the View draws now (status.viewAdvisoriesOf):
// a held scene counts only while its key is the one the View would ask
// (viewSceneKeyOf), so a slice's advisory goes as soon as the slice, the
// deck or its state changes.
export function useViewAdvisories(): Advisory[] {
  const entry = useApp((s) => s.viewScene);
  const current = useApp((s) => s.viewScene !== null && s.viewScene.key === viewSceneKeyOf(s.state, s.meshPreviewArgs(), s.state === null ? {} : s.sceneArgs()));
  return useMemo(() => viewAdvisoriesOf(entry, current), [entry, current]);
}
