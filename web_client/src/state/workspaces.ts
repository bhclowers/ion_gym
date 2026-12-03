// The workspaces of the top bar's tabs, in workflow order; the one table
// that places every command (by namespace, with a per-command override where
// a namespace splits across workspaces); and each workspace's sections.

// This file imports nothing: the manual's web-client reference reads it in
// plain Node (internal/tools/web_ui_reference.py), which resolves no
// extension-less import. Command lists here name their commands as text.

// Geometry merged into Drives in Revision 3 (R3_Drives): every voltage is
// set in Drives, and the symmetry moved to Solve beside the field method.
export const WORKSPACES = ["load", "drives", "solve", "ions", "physics", "fly", "analyze"] as const;
export type WorkspaceId = (typeof WORKSPACES)[number];

export const WORKSPACE_LABEL: Record<WorkspaceId, string> = {
  load: "I/O",
  drives: "Drives",
  solve: "Solve",
  ions: "Ions",
  physics: "Physics",
  fly: "Fly",
  analyze: "Analyze",
};

// The namespaces each workspace holds, in group order.
export const WORKSPACE_NAMESPACES: Record<WorkspaceId, readonly string[]> = {
  load: ["deck", "files", "assembly"],
  drives: ["drive", "electrode"],
  solve: ["field", "cache", "geometry"],
  ions: ["source"],
  physics: ["gas", "integration", "bounds", "physics"],
  fly: ["fly", "station", "run"],
  analyze: ["analysis"],
};

// Commands placed apart from their namespace's workspace: an assembly's
// flight in Fly (R6_Assemblies), its beam in Ions (R7_Beam), the PE surface
// in Analyze (PI, by name).
export const COMMAND_WORKSPACE: Readonly<Record<string, WorkspaceId>> = {
  "physics.pe_surface": "analyze",
  "assembly.fly": "fly",
  "assembly.beam": "ions",
  "assembly.set_beam": "ions",
  "assembly.beam_check": "ions",
  "assembly.beam_fit": "ions",
  "assembly.beam_phase": "ions",
};

export const WORKSPACE_HELP: Record<WorkspaceId, string> = {
  load: "Open a shipped example deck, or any file in the allowed folders (Files), or upload your own (a deck .json with its .stl meshes); edit the deck as JSON with its check; save it, or save it to this computer. A loaded deck opens in Drives.",
  drives: "Every voltage: each electrode's DC, RF groups and DC ladder; the RF groups, the DC ladders and the traveling waves.",
  solve: "How the field is derived, the declared symmetry and the grid pitch with its cost; solve it for the loaded deck; save, load or open saved fields; the field cache in its own dialog.",
  ions: "The ion source: how many ions, where they are born, their energies and masses, and the run seed.",
  physics: "The background gas, the integration settings and the bounding planes that shape a flight.",
  fly: "Fly the ions, the stations that record them, and the stored runs.",
  analyze: "Statistics, plots, impact maps and thermal assessments of the stored runs; the potential-energy surface of the solved field.",
};

// The plain key that opens each workspace: its place among the tabs.
export function workspaceKey(ws: WorkspaceId): string {
  return String(WORKSPACES.indexOf(ws) + 1);
}

export function workspaceOfKey(key: string): WorkspaceId | null {
  const i = Number(key) - 1;
  return /^[1-9]$/.test(key) ? (WORKSPACES[i] ?? null) : null;
}

// A workspace's sections, as tabs across the parameter column in this
// order; the selected one's parameters fill the column under them.
export interface SectionDef {
  id: string;
  label: string;
  // Setter forms the section shows, filled with the deck's values
  // (deck.values). The Drives setters live in their tables and cards.
  settings: readonly string[];
  // Action commands the section lists in its Commands row, each opening its
  // form: only those its own controls do not cover.
  actions: readonly string[];
  // Commands the section's own controls send or read (a button, a form, a
  // table, a readout the section draws): left out of its Commands row, and
  // the palette goes to them (paletteRoute). They stay in the palette, MCP
  // and scripts.
  covers?: readonly string[];
  // The workspace's section that also lists every action of the workspace
  // no section names (a command the engine added later stays reachable).
  rest?: boolean;
  // The deck.choices source whose number of values the list shows.
  count?: string;
  // The section's pane takes the column's height: its list scrolls inside
  // it, so the controls under the list stay in view at any window height.
  fill?: boolean;
  // The section's tab is off while no assembly is loaded; the text says
  // when it is on (R7_Beam).
  needsAssembly?: string;
  // The command whose refusal, asked with no assembly loaded, says why the
  // tab is off in the engine's words (its tooltip, and a click's note).
  offReasonFrom?: string;
  // Queries the section reads and draws as readouts under its forms
  // (R10_Physics_readouts); never listed as command buttons, still in the
  // palette.
  readouts?: readonly string[];
}

// A section's Commands row lists only what its own controls do not cover
// (covers): a field a person cannot type (a file's hash, a picture's frame, a
// whole structure) is filled by its control and never shown as a box.
export const WORKSPACE_SECTIONS: Record<WorkspaceId, readonly SectionDef[]> = {
  // R6_Files: Files (every file in the allowed folders, with Upload) and
  // JSON (the live deck as editable text, its check in the Deck JSON tab).
  load: [
    // the list (deck.examples) and Load
    { id: "examples", label: "Examples", settings: [], actions: [], covers: ["deck.examples", "deck.load"], fill: true },
    // R21: the folder picker's two commands beside files.list: the table,
    // Rescan, Browse… (files.folders) and its New folder…
    { id: "files", label: "Files", settings: [], actions: [], covers: ["files.list", "files.folders", "files.make_folder"], fill: true },
    // R15_STL_meshes (A): a deck from bare meshes, its own section after
    // Files; the View previews the meshes while it holds them. Make the deck
    // and the sizing readout the form asks as it changes.
    { id: "meshes", label: "Meshes", settings: [], actions: [], covers: ["deck.from_meshes", "deck.mesh_sizing"] },
    // R6_Assemblies: the loaded assembly, its stages, beam, seam and solve;
    // a path typed into assembly.load stays a command (the section opens
    // from Files or an upload)
    {
      id: "assembly",
      label: "Assembly",
      settings: [],
      actions: ["assembly.load"],
      covers: ["assembly.show", "assembly.select", "assembly.solve", "assembly.seams", "assembly.save", "assembly.close"],
    },
    // the editor's check, and Apply (deck.load_json; Files' upload sends it too)
    { id: "json", label: "JSON", settings: [], actions: [], covers: ["deck.check", "deck.load_json"] },
    {
      id: "deck",
      label: "Deck",
      settings: ["deck.set_info"],
      actions: ["deck.show", "deck.validate", "deck.advisories", "deck.choices", "deck.values", "deck.changes"],
      covers: ["deck.save"],
      rest: true,
    },
  ],
  // The Drives setters live in their tables and cards (covers).
  drives: [
    { id: "electrodes", label: "Electrodes", settings: [], actions: [], covers: ["drive.set_dc", "electrode.assign"], rest: true, count: "electrodes" },
    // Import groups' picker has no other way in
    {
      id: "rf",
      label: "RF groups",
      settings: [],
      actions: ["drive.import_groups"],
      covers: ["drive.add_group", "drive.remove_group", "drive.set_group", "drive.set_group_members"],
      count: "drive_groups",
    },
    {
      id: "dc",
      label: "DC ladders",
      settings: [],
      actions: [],
      covers: ["drive.build_dc_ladder", "drive.remove_dc_group", "drive.autonumber_dc", "drive.set_dc_group", "drive.set_dc_members"],
      count: "dc_groups",
    },
    { id: "tw", label: "Traveling waves", settings: [], actions: [], covers: ["drive.build_tw", "drive.reverse_tw", "drive.list_tw", "drive.retune_tw"], count: "travelling_waves" },
  ],
  solve: [
    { id: "method", label: "Field method", settings: ["geometry.set_field_method"], actions: [] },
    { id: "symmetry", label: "Symmetry", settings: ["geometry.set_symmetry"], actions: [] },
    // R6_Files: the grid pitch with its cost, before Apply
    { id: "grid", label: "Grid", settings: [], actions: [], covers: ["geometry.set_pitch", "geometry.sizing"] },
    // the field table's actions on a saved field, and Save field…; the solve
    // itself is the top bar's
    { id: "field", label: "Saved fields", settings: [], actions: ["field.solve", "field.list"], covers: ["field.load", "field.open", "field.save", "field.relabel"], rest: true, fill: true },
  ],
  ions: [
    { id: "source", label: "Source", settings: ["source.set"], actions: [], rest: true },
    // R7_Beam: the assembly's beam; its tab is off with no assembly loaded.
    // The Beam form reads assembly.beam and checks as it changes, Fit to
    // packet, Apply, and the phase-space result tab.
    {
      id: "beam",
      label: "Beam",
      settings: [],
      actions: [],
      covers: ["assembly.beam", "assembly.beam_check", "assembly.beam_fit", "assembly.set_beam", "assembly.beam_phase"],
      needsAssembly: "Shown while an assembly is loaded",
      offReasonFrom: "assembly.beam",
    },
    { id: "seed", label: "Run seed", settings: ["source.set_seed"], actions: [] },
  ],
  physics: [
    { id: "gas", label: "Gas", settings: ["gas.set"], actions: [], readouts: ["physics.cross_sections"] },
    { id: "integration", label: "Integration", settings: ["integration.set"], actions: [], readouts: ["physics.dt_limits"] },
    { id: "bounds", label: "Bounds", settings: ["bounds.set"], actions: [], rest: true },
  ],
  fly: [
    // Fly and Options… (fly.run); with an assembly loaded, What flies,
    // Options… and the Fly bar (assembly.fly)
    { id: "flight", label: "Flight", settings: [], actions: [], covers: ["fly.run", "assembly.fly"], rest: true },
    { id: "stations", label: "Stations", settings: [], actions: [], covers: ["station.set", "station.remove"], count: "stations" },
    { id: "runs", label: "Stored runs", settings: [], actions: ["run.clear"], covers: ["run.select", "run.save", "run.export", "run.load"], count: "runs" },
  ],
  // Each analysis section runs its analysis from its own form.
  analyze: [
    { id: "plot", label: "Plot", settings: [], actions: [], covers: ["analysis.plot"] },
    { id: "stats", label: "Stats", settings: [], actions: [], covers: ["analysis.stats"] },
    { id: "thermal", label: "Thermal", settings: [], actions: [], covers: ["analysis.thermal"] },
    { id: "hotspots", label: "Hotspots", settings: [], actions: [], covers: ["analysis.hotspots"] },
    // Impact stays the rest section: `rest` places the analyses no section
    // names (an engine addition), not the layout, and the PE surface is not
    // an analysis of a run.
    { id: "impact", label: "Impact", settings: [], actions: [], covers: ["analysis.impact"], rest: true },
    // R5_Readouts: the PE surface section, moved here from Physics (PI);
    // choosing it opens its result tab
    { id: "pe", label: "PE surface", settings: [], actions: [], covers: ["physics.pe_surface"] },
  ],
};

// Actions a workspace reaches from a dialog opened under its section list,
// not from a section's command row (CHARTER_ui 2a: housekeeping in
// dialogs): the field cache.
export const WORKSPACE_DIALOG_ACTIONS: Partial<Record<WorkspaceId, readonly string[]>> = {
  solve: ["cache.list", "cache.export", "cache.remove", "cache.clear"],
};

// The setter forms of each workspace, over all its sections.
const settingsOf = (w: WorkspaceId): readonly string[] => WORKSPACE_SECTIONS[w].flatMap((s) => s.settings);
export const WORKSPACE_SETTINGS: Record<WorkspaceId, readonly string[]> = {
  load: settingsOf("load"),
  drives: settingsOf("drives"),
  solve: settingsOf("solve"),
  ions: settingsOf("ions"),
  physics: settingsOf("physics"),
  fly: settingsOf("fly"),
  analyze: settingsOf("analyze"),
};

export function sectionDef(ws: WorkspaceId, id: string | undefined): SectionDef {
  const list = WORKSPACE_SECTIONS[ws];
  const found = list.find((s) => s.id === id) ?? list[0];
  if (found === undefined) throw new Error(`workspace ${ws} has no sections`);
  return found;
}

// Every command a section names: its settings, its Commands row, what its
// controls cover and its readouts.
function namedBy(s: SectionDef): string[] {
  return [...s.settings, ...s.actions, ...(s.covers ?? []), ...(s.readouts ?? [])];
}

// The section of a workspace that lists, sets or covers a command, or null.
export function sectionOf(ws: WorkspaceId, command: string): string | null {
  return WORKSPACE_SECTIONS[ws].find((s) => namedBy(s).includes(command))?.id ?? null;
}

// Commands no panel opens, reachable from scripts and MCP only (the
// palette goes to the control that does their work, PALETTE_CONTROL_OF):
// drive.add_dc_group takes a whole DC ladder as deck JSON, so the panel
// builds ladders with drive.build_dc_ladder instead; it still makes what
// the builder does not (a weighted ladder, a uniform group).
export const PALETTE_ONLY_COMMANDS = ["drive.add_dc_group"] as const;

// For a command no panel opens, the command whose control does its work: the
// palette goes there instead of opening a form that asks for JSON.
export const PALETTE_CONTROL_OF: Readonly<Record<string, string>> = {
  "drive.add_dc_group": "drive.build_dc_ladder",
};

// The action commands a section's Commands row lists: its own that the
// registry has, and, for the workspace's rest section, every action of the
// workspace that no section names (the palette-only ones left out). A
// command a section's controls cover is in no row.
export function sectionActions(ws: WorkspaceId, section: SectionDef, actions: readonly string[]): string[] {
  const own = section.actions.filter((n) => actions.includes(n));
  if (section.rest !== true) return own;
  const named = new Set([...WORKSPACE_SECTIONS[ws].flatMap(namedBy), ...(WORKSPACE_DIALOG_ACTIONS[ws] ?? []), ...PALETTE_ONLY_COMMANDS]);
  const rest = actions.filter((n) => workspaceOf(n) === ws && !named.has(n));
  return [...own, ...rest];
}

// Where the command palette takes a command: to the section whose own
// controls send it (or whose settings form sets it), focusing the control
// that sends `control`; to the dialog that holds it; or, for a command no
// section has a control of, to its form.
export type PaletteRoute =
  | { kind: "section"; ws: WorkspaceId; section: SectionDef; control: string; settings: boolean }
  | { kind: "dialog"; ws: WorkspaceId; dialog: "cache" }
  | { kind: "prefs" }
  | { kind: "form" };

export function paletteRoute(command: string): PaletteRoute {
  // the preference profiles: Preferences, whose profile picker sends them
  if ((PREFERENCES_COMMANDS as readonly string[]).includes(command)) return { kind: "prefs" };
  const control = PALETTE_CONTROL_OF[command] ?? command;
  const ws = workspaceOf(control);
  if (ws === null) return { kind: "form" };
  if ((WORKSPACE_DIALOG_ACTIONS[ws] ?? []).includes(control)) return { kind: "dialog", ws, dialog: "cache" };
  const section = WORKSPACE_SECTIONS[ws].find((s) => s.settings.includes(control) || (s.covers ?? []).includes(control) || (s.readouts ?? []).includes(control));
  if (section === undefined) return { kind: "form" };
  return { kind: "section", ws, section, control, settings: section.settings.includes(control) };
}

// Where a palette row says it goes ("Solve › Symmetry"), or null for a form.
export function paletteDestination(route: PaletteRoute): string | null {
  if (route.kind === "section") return `${WORKSPACE_LABEL[route.ws]} › ${route.section.label}`;
  if (route.kind === "dialog") return `${WORKSPACE_LABEL[route.ws]} › Field cache`;
  if (route.kind === "prefs") return "Preferences › Profile";
  return null;
}

// The commands the palette lists: every registered one but those only the
// View sends (view.*), which have no control of their own outside the View.
export function paletteCommands<T extends { name: string }>(commands: readonly T[]): T[] {
  return commands.filter((c) => !isViewPaneCommand(c.name));
}

// The setters: every command deck.values can fill (its `command` choices).
// They live in the sections' settings, not in the sections' command rows.
export function setterCommands(registry: { name: string; schema: { properties: Record<string, { enum?: unknown[] }> } }[]): Set<string> {
  const values = registry.find((c) => c.name === "deck.values");
  const names = values?.schema.properties["command"]?.enum ?? [];
  return new Set(names.filter((n): n is string => typeof n === "string"));
}

// Commands the top bar carries itself, outside every workspace, by name
// (Revert to the launch deck is in its File menu; the About window, read
// by session.about, in the ion_gym menu and at the foot of Preferences'
// section nav, board R25).
export const APP_BAR_COMMANDS = ["session.undo", "session.redo", "session.revert_launch", "session.about"] as const;

// Namespaces whose commands the views pane issues itself (the View tab's
// queries), outside every workspace's sections.
export const VIEW_PANE_NAMESPACES = ["view"] as const;

export function isViewPaneCommand(command: string): boolean {
  return (VIEW_PANE_NAMESPACES as readonly string[]).includes(namespaceOf(command));
}

export function namespaceOf(command: string): string {
  const dot = command.indexOf(".");
  return dot < 0 ? command : command.slice(0, dot);
}

export function workspaceOf(command: string): WorkspaceId | null {
  const override = COMMAND_WORKSPACE[command];
  if (override !== undefined) return override;
  const ns = namespaceOf(command);
  return WORKSPACES.find((w) => WORKSPACE_NAMESPACES[w].includes(ns)) ?? null;
}

// A workspace's commands grouped by namespace: its own namespaces in table
// order first, then the namespaces of commands placed there by override.
export function commandGroups(ws: WorkspaceId, names: string[]): { ns: string; commands: string[] }[] {
  const mine = names.filter((n) => workspaceOf(n) === ws);
  const order = [...WORKSPACE_NAMESPACES[ws]];
  for (const n of mine) if (!order.includes(namespaceOf(n))) order.push(namespaceOf(n));
  return order.map((ns) => ({ ns, commands: mine.filter((n) => namespaceOf(n) === ns) }));
}

// Commands that no workspace, not the top bar and not the views pane
// carries: reachable from the palette only, and reported in the status bar
// so none is hidden unseen.
export function unplacedCommands(names: string[]): string[] {
  return names.filter(
    (n) =>
      workspaceOf(n) === null &&
      !(APP_BAR_COMMANDS as readonly string[]).includes(n) &&
      !isViewPaneCommand(n) &&
      !(ACTIVITY_COMMANDS as readonly string[]).includes(n) &&
      !(PREFERENCES_COMMANDS as readonly string[]).includes(n),
  );
}

// Commands Preferences carries, outside every workspace: the viewer's
// preference profiles, read at start and saved as changes are made
// (prefs.save), and managed by the profile picker at the top of the dialog.
// Named one by one (as state/profiles.ts names them for the picker), so a
// new prefs command is reported unplaced.
export const PREFERENCES_COMMANDS = [
  "prefs.profiles",
  "prefs.save",
  "prefs.new",
  "prefs.rename",
  "prefs.duplicate",
  "prefs.delete",
  "prefs.activate",
  "prefs.export",
  "prefs.import",
  "prefs.reset",
] as const;

// --- track D: diagnostics ---
// Commands the Activity panel's header carries (board R7 Diagnostics): the
// build log and memory log settings, and Copy diagnostics.
export const ACTIVITY_COMMANDS = ["session.set_options", "session.diagnostics"] as const;
