// No form a panel or the command palette opens asks a person to type JSON
// (PI ruling, asked as a test). A panel opens a form from its section's
// Commands row (sectionActions), from its setter forms (the section's
// settings), and from a button that names a command (openCommand("...") in
// the shell's source, or one opened by a computed name, declared below). A
// field the client draws as a JSON text box (kind object or json, or a list
// that is not a comma list: forms/schema.ts fieldOf) is a failure, unless it
// is in KNOWN below with the board that removes it. KNOWN only shrinks: a
// new JSON field fails, and so does an entry that no longer is one (take it
// out of KNOWN when its board is built).
//
// The command palette (Ctrl+K) lists every command but the View's own
// (view.*). A command it lists goes to the section whose controls send it
// (paletteRoute), or to the dialog that holds it; only a command no section
// has a control of opens its form, and that form asks for no JSON either.

import { describe, expect, it } from "vitest";
import { fieldsOf, type FieldModel } from "../forms/schema";
import { recordedFixtures } from "../protocol/fixtures";
import type { Registry } from "../protocol/types";
import { APP_BAR_COMMANDS, WORKSPACES, WORKSPACE_SECTIONS, isViewPaneCommand, paletteCommands, paletteRoute, sectionActions, setterCommands } from "../state/workspaces";

const registry = recordedFixtures["registry"]?.response as Registry;

// Each field that is a JSON box today, "command.field", with what removes it.
const KNOWN: Record<string, string> = {};

// Buttons that open a command's form by a computed name, which the
// openCommand("...") scan cannot read: the call as it is written, and every
// command it can name. Fly › Flight's Options… with an assembly loaded opens
// What flies' choice: the whole assembly or the stage alone.
const OPENED_BY_NAME: Record<string, { file: string; commands: string[] }> = {
  "openCommand(chosen.command)": { file: "panels/AssemblyObjects.tsx", commands: ["assembly.fly", "fly.run"] },
};

function needsJson(f: FieldModel): boolean {
  return f.kind === "object" || f.kind === "json" || (f.kind === "array" && f.list === null);
}

const sources = import.meta.glob("../shell/**/*.tsx", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

// The commands a button in the shell's panels names: openCommand("name").
function buttonCommands(): Set<string> {
  const out = new Set<string>();
  for (const text of Object.values(sources)) {
    for (const m of text.matchAll(/openCommand\("([a-z_]+\.[a-z_]+)"\)/g)) out.add(m[1] as string);
  }
  return out;
}

// Every command whose form a panel opens, with where it is opened.
function panelForms(): Map<string, string[]> {
  const setters = setterCommands(registry.commands);
  const actions = registry.commands.map((c) => c.name).filter((n) => !setters.has(n) && !(APP_BAR_COMMANDS as readonly string[]).includes(n));
  const where = new Map<string, string[]>();
  const add = (name: string, place: string) => where.set(name, [...(where.get(name) ?? []), place]);
  for (const ws of WORKSPACES) {
    for (const section of WORKSPACE_SECTIONS[ws]) {
      for (const n of sectionActions(ws, section, actions)) add(n, `${ws} › ${section.label} › Commands`);
      for (const n of section.settings) add(n, `${ws} › ${section.label} › settings`);
    }
  }
  for (const n of buttonCommands()) add(n, "a panel button");
  for (const [call, b] of Object.entries(OPENED_BY_NAME)) for (const n of b.commands) add(n, `${b.file} ${call}`);
  return where;
}

// The JSON fields of the named commands' forms, with where each is opened.
function jsonFields(forms: Map<string, string[]>): Map<string, string[]> {
  const found = new Map<string, string[]>();
  for (const [name, places] of forms) {
    const info = registry.commands.find((c) => c.name === name);
    if (info === undefined) continue;
    for (const f of fieldsOf(info.schema)) if (needsJson(f)) found.set(`${name}.${f.name}`, places);
  }
  return found;
}

describe("forms opened from the panels", () => {
  const forms = panelForms();
  const found = jsonFields(forms);

  it("finds the panels' forms (the check reads something)", () => {
    expect(forms.size).toBeGreaterThan(20);
    expect(buttonCommands().has("fly.run")).toBe(true);
    expect(forms.get("geometry.set_symmetry")).toEqual(["solve › Symmetry › settings"]);
  });

  it("reads each button that opens a form by a computed name", () => {
    for (const [call, b] of Object.entries(OPENED_BY_NAME)) {
      const text = Object.entries(sources).find(([path]) => path.endsWith(b.file))?.[1] ?? "";
      expect(text.includes(call), `${b.file} no longer calls ${call}; name the forms its button opens here`).toBe(true);
    }
  });

  it("ask for no JSON, except the declared fields their boards remove", () => {
    const fresh = [...found.keys()].filter((k) => !(k in KNOWN)).map((k) => `${k} (${(found.get(k) ?? []).join("; ")})`);
    expect(fresh, "a form a panel opens asks for JSON; give it a control (a board first)").toEqual([]);
  });

  it("declare no field that no longer asks for JSON", () => {
    const stale = Object.keys(KNOWN).filter((k) => !found.has(k));
    expect(stale, "no longer a JSON field: take it out of KNOWN").toEqual([]);
  });
});

describe("the command palette", () => {
  const listed = paletteCommands(registry.commands).map((c) => c.name);

  it("lists every command but the View's own", () => {
    const view = registry.commands.map((c) => c.name).filter(isViewPaneCommand);
    expect(view.length).toBeGreaterThan(0);
    expect(listed.length).toBe(registry.commands.length - view.length);
    expect(listed.filter(isViewPaneCommand)).toEqual([]);
  });

  it("sends a command with a control to that control, and opens only forms that ask for no JSON", () => {
    const forms = new Map(listed.filter((n) => paletteRoute(n).kind === "form").map((n) => [n, ["the palette"]]));
    const json = [...jsonFields(forms).keys()];
    expect(json, "a form the palette opens asks for JSON; send the command to its control").toEqual([]);
    // the commands whose forms ask for JSON go to their controls
    expect(paletteRoute("geometry.set_symmetry")).toMatchObject({ kind: "section", ws: "solve", settings: true });
    expect(paletteRoute("station.set")).toMatchObject({ kind: "section", ws: "fly", control: "station.set" });
    expect(paletteRoute("drive.add_group")).toMatchObject({ kind: "section", ws: "drives", control: "drive.add_group" });
    expect(paletteRoute("drive.add_dc_group")).toMatchObject({ kind: "section", ws: "drives", control: "drive.build_dc_ladder" });
    expect(paletteRoute("cache.clear")).toMatchObject({ kind: "dialog", ws: "solve" });
  });
});
