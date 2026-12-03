// The browser tree's model, read from deck.show (the whole deck) and the
// engine state. Whatever the deck does not carry is shown as missing.

export type Raw = Record<string, unknown>;

export interface NamedItem {
  name: string;
  raw: Raw;
}

export interface DeckView {
  name: string | null;
  electrodes: NamedItem[] | null;
  rfGroups: NamedItem[] | null;
  dcGroups: NamedItem[] | null;
  source: Raw | null;
  stations: NamedItem[] | null;
  geometry: Raw | null;
  // How the engine names the deck's coordinates for display ("r-z", "x-y",
  // "3-D"); null when it does not say.
  coordsLabel: string | null;
  raw: Raw;
}

export type Selection =
  | { kind: "instrument" }
  | { kind: "electrode"; name: string }
  | { kind: "rf_group"; name: string }
  | { kind: "dc_group"; name: string }
  | { kind: "source" }
  | { kind: "station"; name: string }
  | { kind: "run"; name: string };

function isObject(v: unknown): v is Raw {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function named(list: unknown): NamedItem[] | null {
  if (!Array.isArray(list)) return null;
  return list.map((x, i) =>
    isObject(x) && typeof x["name"] === "string"
      ? { name: x["name"], raw: x }
      : { name: `#${i + 1} (unnamed)`, raw: isObject(x) ? x : { value: x } },
  );
}

// deck.show with no section answers {name, deck}: the whole deck. (With a
// section it answers {name, section, value}; the browser never asks for one.)
export function deckViewOf(result: unknown): DeckView | null {
  if (!isObject(result) || !isObject(result["deck"])) return null;
  const deck = result["deck"];
  const geometry = isObject(deck["geometry"]) ? deck["geometry"] : null;
  return {
    name: typeof deck["name"] === "string" ? deck["name"] : typeof result["name"] === "string" ? result["name"] : null,
    electrodes: named(geometry?.["electrodes"]),
    rfGroups: named(geometry?.["rf_groups"]),
    dcGroups: named(geometry?.["dc_groups"]),
    source: isObject(deck["source"]) ? deck["source"] : null,
    stations: named(deck["stations"]),
    geometry,
    coordsLabel: typeof result["coords_label"] === "string" ? result["coords_label"] : null,
    raw: deck,
  };
}

export function sameSelection(a: Selection | null, b: Selection | null): boolean {
  if (a === null || b === null) return a === b;
  if (a.kind !== b.kind) return false;
  return !("name" in a) || a.name === (b as { name: string }).name;
}

export function selectionKey(s: Selection): string {
  return "name" in s ? `${s.kind}:${s.name}` : s.kind;
}

// The properties the inspector lists for a selection, from the deck.
export function propertiesOf(sel: Selection, deck: DeckView | null, runs: string[], active: string | null): Raw | null {
  const find = (list: NamedItem[] | null, name: string) => list?.find((x) => x.name === name)?.raw ?? null;
  switch (sel.kind) {
    case "instrument":
      return deck === null ? null : { name: deck.name, ...(deck.geometry ?? {}) };
    case "electrode":
      return find(deck?.electrodes ?? null, sel.name);
    case "rf_group":
      return find(deck?.rfGroups ?? null, sel.name);
    case "dc_group":
      return find(deck?.dcGroups ?? null, sel.name);
    case "source":
      return deck?.source ?? null;
    case "station":
      return find(deck?.stations ?? null, sel.name);
    case "run":
      return runs.includes(sel.name) ? { name: sel.name, active: sel.name === active } : null;
  }
}

// The station fields station.set takes, as the deck writes them.
const STATION_FIELDS = ["kind", "on_hit", "axis", "pos_mm", "window"] as const;

function pick(props: Raw | null, keys: readonly string[]): Raw {
  if (props === null) return {};
  return Object.fromEntries(keys.filter((k) => k in props).map((k) => [k, props[k]]));
}

// The command the inspector offers for a selection, with the arguments that
// name the selected item (and, for an electrode, its present DC).
export function defaultCommandOf(sel: Selection, props: Raw | null): { name: string; prefill: Raw } | null {
  switch (sel.kind) {
    case "instrument":
      return { name: "deck.set_info", prefill: {} };
    case "electrode":
      return { name: "drive.set_dc", prefill: { electrode: sel.name, ...(typeof props?.["dc"] === "number" ? { volts: props["dc"] } : {}) } };
    case "rf_group":
      return { name: "drive.set_group", prefill: { name: sel.name } };
    case "dc_group":
      return { name: "drive.set_dc_group", prefill: { name: sel.name } };
    case "source":
      return { name: "source.set", prefill: {} };
    case "station":
      // station.set takes the station's fields as its own arguments.
      return { name: "station.set", prefill: { name: sel.name, ...pick(props, STATION_FIELDS) } };
    case "run":
      return { name: "run.select", prefill: { name: sel.name } };
  }
}
