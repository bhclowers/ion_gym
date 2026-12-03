// What the client reads from a command's registry entry: its kinds, the
// unit and help of each argument, and what changing it costs. Units come
// only from the schema's "x-unit"; the client converts and infers none.

import type { CommandInfo, SchemaProperty } from "../protocol/types";

export const KINDS = ["query", "setting", "recorded", "undoable", "effect", "destructive", "job"] as const;
export type Kind = (typeof KINDS)[number];

export const KIND_HELP: Record<Kind, string> = {
  query: "reads only; not recorded in the history",
  setting: "a session setting or the viewer's preferences; changes no result and is not recorded in the history",
  recorded: "recorded in the history script",
  undoable: "edits the deck; Undo takes it back",
  effect: "acts outside the deck (files, caches)",
  destructive: "deletes something; asks before running",
  job: "runs as a job with progress; Stop ends it",
};

// A command's arguments with one preference applied: the argument set to
// it, or left out where it is the engine's default (or the viewer has not
// chosen, undefined). A command whose schema does not take the argument
// gets its arguments unchanged.
function withPreference(c: CommandInfo | undefined, args: Record<string, unknown>, arg: string, value: unknown): Record<string, unknown> {
  const prop = c?.schema.properties?.[arg];
  if (prop === undefined) return args;
  const rest = Object.fromEntries(Object.entries(args).filter(([k]) => k !== arg));
  return value === undefined || JSON.stringify(prop.default) === JSON.stringify(value) ? rest : { ...rest, [arg]: value };
}

// An analysis's arguments with the plot-colors palette's color scheme.
export function withScheme(c: CommandInfo | undefined, args: Record<string, unknown>, scheme: string): Record<string, unknown> {
  return withPreference(c, args, "scheme", scheme);
}

// A request that places records on an r-z deck's section (the hot-spot
// map), with the views' Radial choice (the store's radialArgs: the choice,
// or undefined at the engine's default or off r-z), so it lies as the views
// draw the paths.
export function withRadial(c: CommandInfo | undefined, args: Record<string, unknown>, radial: string | undefined): Record<string, unknown> {
  return withPreference(c, args, "radial", radial);
}

// The argument that names species by mass or m/z, and the command whose
// schema the "Name species by" preference reads its choices, their names,
// its help and its default from (every command that takes it shares one
// definition in the engine).
export const LABEL_MODE_ARG = "label_mode";
export const LABEL_MODE_SOURCE = "view.paths";

// A request that names species, with the "Name species by" preference
// (board R10_Ion_labels): label_mode set to it, or left out at the
// engine's default or before the viewer chooses (mode undefined).
export function withLabels(c: CommandInfo | undefined, args: Record<string, unknown>, mode: string | undefined): Record<string, unknown> {
  return withPreference(c, args, LABEL_MODE_ARG, mode);
}

// The mode species are named in: the one chosen, or the engine's default
// (the schema's), or null when the engine gives none.
export function labelModeOf(source: CommandInfo | undefined, chosen: string | undefined): string | null {
  if (chosen !== undefined) return chosen;
  const d = source?.schema.properties?.[LABEL_MODE_ARG]?.default;
  return typeof d === "string" ? d : null;
}

export function kindsOf(c: CommandInfo): Kind[] {
  const out: Kind[] = [c.query ? "query" : c.setting === true ? "setting" : "recorded"];
  if (c.edits_deck) out.push("undoable");
  if (c.effect) out.push("effect");
  if (c.destructive) out.push("destructive");
  if (c.job) out.push("job");
  return out;
}

// The unit an argument's schema declares, or null when it declares none.
export function unitOf(p: SchemaProperty | undefined): string | null {
  const u = p?.["x-unit"];
  return typeof u === "string" && u !== "" ? u : null;
}

// The argument's help text, as the engine wrote it.
export function helpOf(p: SchemaProperty | undefined): string | null {
  const d = p?.description?.trim();
  return d === undefined || d === "" ? null : d;
}

export function choicesFromOf(p: SchemaProperty | undefined): string | null {
  const s = p?.["x-choices-from"];
  return typeof s === "string" && s !== "" ? s : null;
}

// What running a command costs, from the stage it makes stale.
export const COST_LINE: Record<string, string> = {
  geometry: "Changing this rebuilds the geometry and re-solves the field",
  raster: "Changing this re-solves the field",
  solve: "Changing this re-solves the field",
  weights: "Re-weights the solved field; no re-solve",
  fly: "Affects the next flight only",
};

export function costLineOf(c: CommandInfo | undefined): string | null {
  const stage = c?.invalidates;
  if (stage === null || stage === undefined) return null;
  return COST_LINE[stage] ?? `Makes the ${stage} stage stale`;
}

// The argument that names the deck item a setter acts on (deck.values'
// `name`): the required, single-valued argument chosen from the deck.
export function identityArg(c: CommandInfo): string | null {
  const req = new Set(c.schema.required ?? []);
  const found = Object.entries(c.schema.properties).find(([k, p]) => {
    const types = Array.isArray(p.type) ? p.type : [p.type];
    return req.has(k) && choicesFromOf(p) !== null && !types.includes("array");
  });
  return found?.[0] ?? null;
}

// The unit of a deck field, read from the schema of the command that sets
// it: a deck field carries no unit of its own in deck.show, and the setter's
// schema is the engine's statement of it. [command, argument] per field;
// "*" means the argument of the same name.
export const FIELD_SETTERS: Record<string, Record<string, [string, string]>> = {
  electrode: { dc: ["drive.set_dc", "volts"] },
  source: { "*": ["source.set", "*"] },
  rf_group: { "*": ["drive.set_group", "*"] },
  dc_group: { "*": ["drive.set_dc_group", "*"] },
};

export function fieldUnit(
  kind: string,
  field: string,
  byName: (name: string) => CommandInfo | undefined,
): string | null {
  const table = FIELD_SETTERS[kind];
  if (table === undefined) return null;
  const entry = table[field] ?? table["*"];
  if (entry === undefined) return null;
  const [cmd, arg] = entry;
  return unitOf(byName(cmd)?.schema.properties[arg === "*" ? field : arg]);
}

export function firstLine(text: string): string {
  const line = text.split("\n")[0];
  return line === undefined ? "" : line.trim();
}
