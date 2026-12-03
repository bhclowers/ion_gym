// The viewer's preference profiles, kept by the engine (prefs.*): one file
// on this computer holding named profiles, one of them active, each with the
// client's preferences and layout records. The client reads the active
// profile at start, saves to it as changes are made (debounced), and asks
// the engine to make, rename, copy, delete, switch, export and import
// profiles. The records' shapes are the client's own (prefs.ts, layout.ts),
// validated here when they come back; the engine stores them as given.

export const PROFILES = "prefs.profiles";
export const SAVE_PROFILE = "prefs.save";
export const NEW_PROFILE = "prefs.new";
export const RENAME_PROFILE = "prefs.rename";
export const DUPLICATE_PROFILE = "prefs.duplicate";
export const DELETE_PROFILE = "prefs.delete";
export const ACTIVATE_PROFILE = "prefs.activate";
export const EXPORT_PROFILE = "prefs.export";
export const IMPORT_PROFILE = "prefs.import";
export const RESET_PROFILES = "prefs.reset";

// How long after the last change a save is sent: a slider dragged or a
// field typed in sends one save, not one per step.
export const SAVE_DELAY_MS = 500;

export interface ProfileRow {
  id: string;
  name: string;
  active: boolean;
}

// The engine's answer to prefs.profiles (and to every profile command but
// prefs.save): the file, whether it exists, why it cannot be used, the
// profiles, the active one's records (null: none saved, the defaults apply),
// where Export suggests writing it, and what the command did.
export interface ProfilesAnswer {
  file: string;
  found: boolean;
  problem: string | null;
  active: string;
  profiles: ProfileRow[];
  prefs: unknown;
  layout: unknown;
  export_path: string;
  note: string;
}

function isRow(v: unknown): v is ProfileRow {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return typeof o["id"] === "string" && typeof o["name"] === "string" && typeof o["active"] === "boolean";
}

// The answer read from a command's result, or what in it is not an answer
// (a defect between the engine and this client, named).
export function profilesOf(result: unknown): { ok: true; value: ProfilesAnswer } | { ok: false; problem: string } {
  if (typeof result !== "object" || result === null) return { ok: false, problem: `the engine's profiles answer is ${JSON.stringify(result)}, not an object` };
  const o = result as Record<string, unknown>;
  const strings = ["file", "active", "export_path", "note"].filter((k) => typeof o[k] !== "string");
  if (strings.length > 0) return { ok: false, problem: `the engine's profiles answer has no text ${strings.join(", ")}` };
  if (typeof o["found"] !== "boolean") return { ok: false, problem: "the engine's profiles answer does not say whether the file exists (found)" };
  if (o["problem"] !== null && typeof o["problem"] !== "string") return { ok: false, problem: "the engine's profiles answer has a problem that is not text" };
  const rows = o["profiles"];
  if (!Array.isArray(rows) || rows.length === 0 || !rows.every(isRow)) return { ok: false, problem: "the engine's profiles answer lists no profiles as {id, name, active}" };
  return { ok: true, value: o as unknown as ProfilesAnswer };
}

// The active profile's name, or its id when the answer does not list it.
export function activeName(a: ProfilesAnswer): string {
  return a.profiles.find((p) => p.id === a.active)?.name ?? a.active;
}
