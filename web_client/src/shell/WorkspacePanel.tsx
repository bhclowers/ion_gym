// The parameter column: the current workspace's sections as tabs across its
// top (R3_Tabs), then the selected section's parameters under them. A
// section shows the command form chosen from its command row or the
// palette, its settings (setter forms filled from the deck), its objects,
// and its command row. Results never show here; they open in their tab on
// the right.

import { IconChevronLeft, IconChevronRight, IconX } from "@tabler/icons-react";
import { useEffect, useId, useMemo, useRef, type ReactNode } from "react";
import { SchemaForm } from "../forms/SchemaForm";
import { SettingsForm, type SettingsEdit, type SettingsRow } from "../forms/SettingsForm";
import type { FieldModel, NoteFrom } from "../forms/schema";
import { useApp } from "../state/context";
import { useChoices, useDeckValues, useQuery } from "../state/queries";
import { isJobRunning } from "../state/store";
import {
  APP_BAR_COMMANDS,
  WORKSPACE_LABEL,
  WORKSPACE_SECTIONS,
  sectionActions,
  sectionDef,
  setterCommands,
  type SectionDef,
  type WorkspaceId,
} from "../state/workspaces";
import { CmdButton } from "./CmdButton";
import { AnalysisRunPicker, HotspotsSection, ImpactSection, PlotBuilder, StatsSection, ThermalSection } from "./panels/AnalyzeObjects";
import { AssemblySection } from "./panels/AssemblyObjects";
import { BeamSection } from "./panels/BeamObjects";
import { DcLaddersSection, ElectrodesSection, RfGroupsSection, TravellingWavesSection } from "./panels/DrivesObjects";
import { FlightSection, RunsSection, StationsSection } from "./panels/FlyObjects";
import { DeckFile, FilesSection, JsonSection } from "./panels/FilesObjects";
import { Examples, Outline } from "./panels/LoadObjects";
import { MadeSummary, MeshesSection } from "./panels/MeshesObjects";
import { PeSurfaceSection } from "./panels/PhysicsObjects";
import { CrossSectionsReadout, DtGuidance } from "./panels/PhysicsReadouts";
import { GridSection, SavedFieldsSection, SymmetrySettings } from "./panels/SolveObjects";
import { SourceSettings } from "./panels/SourceForm";
import { ICON_SIZE, ICON_STROKE } from "./ui";

// Bounds: one row per axis, min on and value, max on and value.
const BOUNDS_ROWS: SettingsRow[] = ["x", "y", "z"].map((a) => ({
  label: a,
  fields: [`${a}_min_on`, `${a}_min`, `${a}_max_on`, `${a}_max`],
}));

const SETTINGS_TITLE: Record<string, string> = {
  "deck.set_info": "Deck",
  "geometry.set_field_method": "Field method",
  "source.set": "Ion source",
  "source.set_seed": "Run seed",
  "gas.set": "Gas",
  "integration.set": "Integration",
  "bounds.set": "Bounding planes",
};

// A setter shown by its own view rather than the plain settings form: the
// source, in Simple or Advanced (R3_Source_simple, R3_Source_advanced).
const SETTINGS_VIEW: Record<string, () => ReactNode> = {
  "source.set": () => <SourceSettings key="source.set" />,
  "geometry.set_symmetry": () => <SymmetrySettings key="geometry.set_symmetry" />,
};

// Drawn under a setter's form and handed its edit state (R10_Physics_readouts:
// the Δt guidance, whose Use fills Time step as a typed change).
const SETTINGS_BELOW: Record<string, (edit: SettingsEdit) => ReactNode> = {
  "integration.set": (edit) => <DtGuidance edit={edit} />,
};

// Each section's own objects, beyond its settings and command row.
const SECTION_OBJECTS: Record<WorkspaceId, Record<string, () => ReactNode>> = {
  load: {
    examples: () => <Examples />,
    files: () => <FilesSection />,
    meshes: () => <MeshesSection />,
    assembly: () => <AssemblySection />,
    json: () => <JsonSection />,
    deck: () => (
      <>
        <DeckFile />
        <Outline />
      </>
    ),
  },
  drives: {
    electrodes: () => (
      <>
        <MadeSummary />
        <ElectrodesSection />
      </>
    ),
    rf: () => <RfGroupsSection />,
    dc: () => <DcLaddersSection />,
    tw: () => <TravellingWavesSection />,
  },
  solve: { grid: () => <GridSection />, field: () => <SavedFieldsSection /> },
  ions: { beam: () => <BeamSection /> },
  physics: { gas: () => <CrossSectionsReadout /> },
  fly: { flight: () => <FlightSection />, stations: () => <StationsSection />, runs: () => <RunsSection /> },
  analyze: {
    plot: () => <PlotBuilder />,
    stats: () => <StatsSection />,
    thermal: () => <ThermalSection />,
    hotspots: () => <HotspotsSection />,
    impact: () => <ImpactSection />,
    pe: () => <PeSurfaceSection />,
  },
};

// A workspace's extras: at the right end of the tab row (Solve's field
// cache), or on a line under the tabs for the selected section (Analyze's
// run, which the PE surface does not read: it drapes the active run).
const TAB_ROW_END: Partial<Record<WorkspaceId, () => ReactNode>> = {
  solve: () => <CacheButton />,
};
const UNDER_TABS: Partial<Record<WorkspaceId, (section: string) => ReactNode>> = {
  analyze: (section) => (section === "pe" ? null : <AnalysisRunPicker />),
};

// Opens the field-cache dialog.
function CacheButton() {
  const setOpen = useApp((s) => s.setOpen);
  return (
    <CmdButton command="cache.list" label="Field cache…" className="tab-row-btn" onClick={() => setOpen("cache", true)}>
      Field cache…
    </CmdButton>
  );
}

// The note a field names with x-note-from: the note of a deck.values derived
// value, in the engine's words ("This deck births 1,000 ions, numbered 0 to
// 999."); nothing while the deck's values are not read.
function DerivedNote({ from }: { from: NoteFrom }) {
  const current = useDeckValues(from.command, null);
  const d = current.derived?.[from.derived];
  const note = typeof d === "object" && d !== null && !Array.isArray(d) ? (d as Record<string, unknown>)["note"] : undefined;
  return typeof note === "string" && note !== "" ? (
    <div className="field-hint" data-note-from={`${from.command} ${from.derived}`}>
      {note}
    </div>
  ) : null;
}

const noteOf = (f: FieldModel) => (f.noteFrom === null ? null : <DerivedNote from={f.noteFrom} />);

function ActionForm() {
  const active = useApp((s) => s.activeCommand);
  const info = useApp((s) => (s.activeCommand === null ? undefined : s.command(s.activeCommand.name)));
  const run = useApp((s) => s.run);
  const close = useApp((s) => s.closeCommand);
  const job = useApp((s) => s.job);
  const { sources, problem } = useChoices();
  if (active === null) return null;
  return (
    <section className="panel-section action-form" aria-label="Command">
      <div className="section-head">
        <h3 className="section-title">Command</h3>
        <button type="button" className="icon-btn" aria-label="Close the command form" onClick={close}>
          <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
        </button>
      </div>
      {info === undefined ? (
        <p className="problem">{active.name} is not in the engine's command registry.</p>
      ) : (
        <SchemaForm
          key={active.serial}
          info={info}
          prefill={active.prefill}
          choices={sources}
          choicesProblem={problem}
          disabledReason={info.job && isJobRunning(job) ? `a job is running (${job?.name ?? ""}); stop it or wait` : null}
          onSubmit={(args) => run(info.name, args, { refusalToForm: true })}
          noteOf={noteOf}
        />
      )}
    </section>
  );
}

// The section's action commands, each a button opening its form above.
function CommandRow({ ws, section }: { ws: WorkspaceId; section: SectionDef }) {
  const registry = useApp((s) => s.registry);
  const active = useApp((s) => s.activeCommand?.name ?? null);
  const openCommand = useApp((s) => s.openCommand);
  const actions = useMemo(() => {
    const setters = setterCommands(registry);
    return registry.map((c) => c.name).filter((n) => !setters.has(n) && !(APP_BAR_COMMANDS as readonly string[]).includes(n));
  }, [registry]);
  const names = sectionActions(ws, section, actions);
  if (names.length === 0) return null;
  return (
    <div className="command-row" role="toolbar" aria-label={`${section.label} commands`}>
      <span className="command-row-label">Commands</span>
      {names.map((n) => {
        const info = registry.find((c) => c.name === n);
        return (
          <CmdButton
            key={n}
            command={n}
            label={n}
            title={info?.summary}
            pressed={active === n}
            className={info?.destructive ? "btn-cmd btn-cmd-danger" : "btn-cmd"}
            onClick={() => openCommand(n)}
          >
            {n}
          </CmdButton>
        );
      })}
    </div>
  );
}

function SectionCount({ source }: { source: string }) {
  const { sources } = useChoices();
  const n = sources?.[source]?.values.length;
  return n === undefined ? null : <span className="section-count num">{n}</span>;
}

// The button that hides or shows the parameter column.
function CollapseButton({ ws, collapsed, onToggle }: { ws: WorkspaceId; collapsed: boolean; onToggle: () => void }) {
  const label = WORKSPACE_LABEL[ws];
  return (
    <button
      type="button"
      className="icon-btn section-collapse"
      aria-expanded={!collapsed}
      aria-label={collapsed ? `Show the ${label} parameters` : `Hide the ${label} parameters`}
      title={collapsed ? "Show the parameters" : "Hide the parameters"}
      onClick={onToggle}
    >
      {collapsed ? <IconChevronRight size={ICON_SIZE} stroke={ICON_STROKE} /> : <IconChevronLeft size={ICON_SIZE} stroke={ICON_STROKE} />}
    </button>
  );
}

// Why the workspace's assembly-only section is off while no assembly is
// loaded: the refusal of the command it names (offReasonFrom), asked with no
// assembly (R7_Beam: Ions › Beam asks assembly.beam), in the engine's
// words; until the engine has answered with one, the section's own text.
// Null when no section needs an assembly or one is loaded.
function useOffReason(sections: readonly SectionDef[], assembly: boolean): string | null {
  const off = sections.find((s) => s.needsAssembly !== undefined);
  const command = off?.offReasonFrom;
  const entry = useQuery(command ?? "", command !== undefined && !assembly ? {} : null, false, true);
  if (off === undefined || assembly) return null;
  if (entry?.status === "error" && entry.problem !== undefined) return entry.problem;
  return off.needsAssembly ?? null;
}

// The sections as tabs across the column's top, the workspace's extras at
// the row's right end and under it, and the hide button at the far right.
// The tabs scroll sideways when the column is too narrow; they never wrap.
// Left and Right move between the tabs and select them.
function SectionTabs({ ws, current, base, onToggle }: { ws: WorkspaceId; current: string; base: string; onToggle: () => void }) {
  const setSection = useApp((s) => s.setSection);
  const assembly = useApp((s) => s.state?.assembly != null);
  const listRef = useRef<HTMLDivElement>(null);
  const sections = WORKSPACE_SECTIONS[ws];
  const clientNote = useApp((s) => s.clientNote);
  const why = useOffReason(sections, assembly);
  // Why a section's tab is off (R7_Beam: the Beam tab with no assembly), in
  // the engine's words, or null. An off tab does not open: a click says why
  // in the status bar and Activity; a tab that is already open when it goes
  // off stays open on its empty state.
  const offWhy = (s: SectionDef) => (s.needsAssembly !== undefined && !assembly ? why : null);
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const i = sections.findIndex((s) => s.id === current);
    const dir = e.key === "ArrowRight" ? 1 : sections.length - 1;
    // the next tab that is on, past any that are off
    let next: SectionDef | undefined;
    for (let k = 1; k < sections.length && next === undefined; k += 1) {
      const s = sections[(i + dir * k) % sections.length];
      if (s !== undefined && offWhy(s) === null) next = s;
    }
    if (next === undefined) return;
    e.preventDefault();
    setSection(ws, next.id);
    listRef.current?.querySelector<HTMLButtonElement>(`[data-section="${next.id}"]`)?.focus();
  };
  return (
    <div className="section-bar">
      <div className="section-bar-row">
        <div className="section-tabs" role="tablist" aria-label={`${WORKSPACE_LABEL[ws]} sections`} ref={listRef} onKeyDown={onKeyDown}>
          {sections.map((s) => (
            <button
              key={s.id}
              type="button"
              role="tab"
              id={`${base}-${s.id}-tab`}
              className="section-tab"
              data-section={s.id}
              aria-selected={s.id === current}
              aria-controls={`${base}-panel`}
              aria-disabled={offWhy(s) !== null || undefined}
              title={offWhy(s) ?? undefined}
              tabIndex={s.id === current ? 0 : -1}
              onClick={() => {
                const off = offWhy(s);
                if (off === null) setSection(ws, s.id);
                else clientNote("info", `${WORKSPACE_LABEL[ws]} › ${s.label} is off: ${off}`);
              }}
            >
              {s.label}
              {s.count !== undefined && <SectionCount source={s.count} />}
            </button>
          ))}
        </div>
        {TAB_ROW_END[ws]?.()}
        <CollapseButton ws={ws} collapsed={false} onToggle={onToggle} />
      </div>
      {UNDER_TABS[ws]?.(current)}
    </div>
  );
}

// A control that takes the focus: enabled fields and buttons (a button
// disabled with its reason stays focusable, aria-disabled).
const FOCUSABLE_CONTROL = "input:not([disabled]), select:not([disabled]), textarea:not([disabled]), button:not([disabled])";

// How long a section waits for the control the palette named to be drawn (a
// settings form waits for the deck's values, a card for its query) before
// it leaves the focus on the section's tab.
const FOCUS_WAIT_MS = 3000;

// The control in a section that sends `command`: the first field of its
// settings form, or the control marked for the palette, else the first
// control that names it (a form's first field).
function controlOf(root: HTMLElement, command: string, settings: boolean): HTMLElement | null {
  if (settings) return root.querySelector<HTMLElement>(`[data-settings="${command}"] form`)?.querySelector<HTMLElement>(FOCUSABLE_CONTROL) ?? null;
  const el = root.querySelector<HTMLElement>(`[data-command="${command}"][data-palette-target]`) ?? root.querySelector<HTMLElement>(`[data-command="${command}"]`);
  if (el === null) return null;
  return el.tagName === "FORM" ? el.querySelector<HTMLElement>(FOCUSABLE_CONTROL) : el;
}

// The palette sent a person here (goToCommand): focus the control that sends
// its command once it is drawn; meanwhile, and when this section draws none
// (a readout, a list the section reads), its tab.
function useFocusOnArrival(ws: WorkspaceId, section: string, pane: React.RefObject<HTMLElement | null>) {
  const req = useApp((s) => s.focusRequest);
  const clear = useApp((s) => s.clearFocusRequest);
  useEffect(() => {
    const root = pane.current;
    if (req === null || req.ws !== ws || req.section !== section || root === null) return;
    const found = () => controlOf(root, req.command, req.settings);
    const now = found();
    if (now !== null) {
      now.focus();
      clear(req.serial);
      return;
    }
    document.querySelector<HTMLElement>(`.section-tabs [data-section="${section}"]`)?.focus();
    const watch = new MutationObserver(() => {
      const el = found();
      if (el === null) return;
      el.focus();
      watch.disconnect();
      clear(req.serial);
    });
    watch.observe(root, { childList: true, subtree: true });
    const stop = window.setTimeout(() => {
      watch.disconnect();
      clear(req.serial);
    }, FOCUS_WAIT_MS);
    return () => {
      watch.disconnect();
      window.clearTimeout(stop);
    };
  }, [req, ws, section, pane, clear]);
}

function SectionPane({ ws, section }: { ws: WorkspaceId; section: SectionDef }) {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const objects = SECTION_OBJECTS[ws][section.id];
  const pane = useRef<HTMLElement>(null);
  useFocusOnArrival(ws, section.id, pane);
  return (
    <section ref={pane} className={section.fill ? "section-pane section-pane-fill" : "section-pane"} aria-label={`${section.label} settings`} data-section-pane={`${ws}.${section.id}`}>
      <ActionForm />
      {section.settings.length > 0 &&
        (hasDeck ? (
          section.settings.map(
            (c) => SETTINGS_VIEW[c]?.() ?? <SettingsForm key={c} command={c} title={SETTINGS_TITLE[c]} rows={c === "bounds.set" ? BOUNDS_ROWS : undefined} below={SETTINGS_BELOW[c]} />,
          )
        ) : (
          <p className="muted">The settings show once a deck is loaded. Open one in I/O.</p>
        ))}
      {objects?.()}
      <CommandRow ws={ws} section={section} />
    </section>
  );
}

// The section tabs over the selected section's pane; collapsed, only the
// button that shows the column again.
export function WorkspaceColumn({ collapsed, onToggle, paneStyle }: { collapsed: boolean; onToggle: () => void; paneStyle?: React.CSSProperties }) {
  const workspace = useApp((s) => s.workspace);
  const chosen = useApp((s) => s.sections[s.workspace]);
  const section = sectionDef(workspace, chosen);
  const base = useId();
  if (collapsed) {
    return (
      <div className="ws-column ws-column-collapsed" data-workspace-panel={workspace} aria-label={`${WORKSPACE_LABEL[workspace]} workspace`} role="region">
        <CollapseButton ws={workspace} collapsed onToggle={onToggle} />
      </div>
    );
  }
  return (
    <div className="ws-column" data-workspace-panel={workspace} aria-label={`${WORKSPACE_LABEL[workspace]} workspace`} role="region" style={paneStyle}>
      <SectionTabs ws={workspace} current={section.id} base={base} onToggle={onToggle} />
      <div className="section-scroll" role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-${section.id}-tab`}>
        <SectionPane key={`${workspace}.${section.id}`} ws={workspace} section={section} />
      </div>
    </div>
  );
}
