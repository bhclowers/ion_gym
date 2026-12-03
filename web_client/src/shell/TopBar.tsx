// The top bar, two rows. Row 1: the ion_gym menu on the 'ig' badge (the
// command palette, Help, About ion_gym, Preferences, Activity, Copy
// diagnostics and Quit),
// the deck and its coordinates, the File menu, Undo and Redo, the pipeline
// strip, Solve, Fly (under Fly › Flight's options) and Stop with the live job
// progress. Row 2: the workspaces as tabs (icon, name and key; the plain keys
// 1 to 7 open them), and at its right end the text size (A−, percent, A+) and
// the light/dark switch.

import {
  IconArrowBackUp,
  IconArrowForwardUp,
  IconChartLine,
  IconCircleCheck,
  IconCircleDashed,
  IconCircleX,
  IconFolder,
  IconLoader,
  IconAtom,
  IconBolt,
  IconMagnetic,
  IconMoon,
  IconPlayerPlay,
  IconPlayerStop,
  IconRoute,
  IconSun,
  IconWaveSine,
} from "@tabler/icons-react";
import { useRef } from "react";
import { formatNumber } from "../format";
import type { JobInfo } from "../protocol/types";
import { useEffectiveMode } from "../state/appearance";
import { useApp } from "../state/context";
import { TEXT_SCALE, nextTheme, stepTextScale, type CycleMode } from "../state/prefs";
import { flyRefusalOf, isJobRunning } from "../state/store";
import { MODE_LABEL } from "../theme/palettes";
import { WORKSPACES, WORKSPACE_LABEL, workspaceKey, type WorkspaceId } from "../state/workspaces";
import { ABOUT_LABEL, useOpenAbout } from "./AboutDialog";
import { useCopyDiagnostics } from "./Activity";
import { CmdButton } from "./CmdButton";
import { FileMenu } from "./FileMenu";
import { IconPendulum } from "./icons";
import { Menu } from "./Menu";
import { PipelineChips, SolveButton } from "./PipelineStrip";
import { StageSwitcher } from "./panels/AssemblyObjects";
import { ICON_SIZE, ICON_STROKE } from "./ui";

export const WORKSPACE_ICON: Record<WorkspaceId, typeof IconFolder> = {
  load: IconFolder,
  drives: IconWaveSine,
  solve: IconMagnetic,
  ions: IconAtom,
  physics: IconPendulum,
  fly: IconRoute,
  analyze: IconChartLine,
};

// The job's status as an icon shape, the pipeline strip's shapes: running
// the loader, done the tick, failed the cross; stopped the Stop button's
// square; anything else the dashed circle.
function jobIcon(job: JobInfo) {
  if (isJobRunning(job)) return IconLoader;
  switch (job.status) {
    case "done":
      return IconCircleCheck;
    case "failed":
      return IconCircleX;
    case "stopped":
      return IconPlayerStop;
    default:
      return IconCircleDashed;
  }
}

// The run readout (board R11_Top_bar, the compact form): the job's status as
// an icon on its status fill, a bar, the count and the elapsed time, each in
// a slot of fixed width (tabular figures), so the readout keeps one width
// whatever the job, its counts or its time, and with no job yet: nothing
// beside it moves as the numbers change. The job's name and status word are
// in the tooltip (with the engine's progress note, when the job gives one),
// in the accessible text and in Activity. A value longer
// than its slot ends in an ellipsis; the tooltip has it whole.
export function JobProgress({ job, precision }: { job: JobInfo | null; precision: number }) {
  const p = job?.progress ?? {};
  const counted = job !== null && typeof p.done === "number" && typeof p.total === "number";
  const count = counted ? `${p.done} / ${p.total}` : "";
  const elapsed = job !== null && typeof p.elapsed_s === "number" ? `${formatNumber(p.elapsed_s, precision)} s` : "";
  // the step's words when the engine gives them (a cache purge's entries
  // removed and bytes freed), in the tooltip with the rest
  const note = typeof p["note"] === "string" ? `· ${p["note"]}` : "";
  const whole = job === null ? undefined : [job.name, job.status, count, elapsed, note].filter((x) => x !== "").join(" ");
  const Icon = job === null ? null : jobIcon(job);
  return (
    <span className="job-progress" role="status" aria-live="polite" data-job-status={job?.status} title={whole}>
      <span className={`job-slot job-icon${job !== null ? ` job-${job.status}` : " job-none"}`} aria-hidden="true">
        {Icon !== null && <Icon size={14} stroke={ICON_STROKE} />}
      </span>
      {job !== null && <span className="sr-only">{`${job.name} ${job.status}`}</span>}
      {counted ? <progress className="job-slot job-bar" value={p.done} max={p.total} aria-label={`${job.name} progress`} /> : <span className="job-slot job-bar" aria-hidden="true" />}
      <span className="job-slot job-count num">{count}</span>
      <span className="job-slot job-elapsed num">{elapsed}</span>
    </span>
  );
}

function DeckBlock() {
  const deck = useApp((s) => s.state?.deck ?? null);
  const asm = useApp((s) => s.state?.assembly ?? null);
  // The engine's display name of the coordinates (deck.show coords_label),
  // else its coordinate code.
  const label = useApp((s) => s.deck?.coordsLabel ?? null);
  const code = useApp((s) => s.state?.capabilities?.coords ?? null);
  const coords = label ?? (code !== null ? `coords ${code}` : null);
  const electrodes = useApp((s) => s.deck?.electrodes?.length ?? null);
  if (deck === null) {
    return (
      <div className="deck-block">
        <span className="muted">No deck loaded</span>
        <span className="deck-coords">Open one in I/O</span>
      </div>
    );
  }
  if (asm !== null) {
    // an assembly: its name and the engine's line (R6_Assemblies)
    return (
      <div className="deck-block" title={`${asm.name}: an assembly; the stage being edited is ${asm.editing} (${deck ?? "no deck"}). ${asm.line}`}>
        <span className="deck-title">{asm.name}</span>
        <span className="deck-coords">{asm.line}</span>
      </div>
    );
  }
  const parts = [coords, electrodes !== null ? `${electrodes} electrode${electrodes === 1 ? "" : "s"}` : null];
  const line = parts.filter((p) => p !== null).join(" · ") || "coordinates not reported";
  return (
    <div className="deck-block" title={`${deck} (${line}). The engine does not report whether the deck is saved to a file.`}>
      <span className="deck-title">{deck}</span>
      <span className="deck-coords">{line}</span>
    </div>
  );
}

function RunControls() {
  const state = useApp((s) => s.state);
  const job = useApp((s) => s.job);
  const precision = useApp((s) => s.prefs.precision);
  const runFly = useApp((s) => s.runFly);
  const scope = useApp((s) => s.flyScope);
  const stopJob = useApp((s) => s.stopJob);
  // Fly flies what Fly › Flight's What flies says (R6_Assemblies)
  const command = state?.assembly != null && scope === "all" ? "assembly.fly" : "fly.run";
  const hasFly = useApp((s) => s.command(command) !== undefined);
  const running = isJobRunning(job);
  const flyReason = !hasFly
    ? `${command} is not in the engine's registry`
    : (state?.deck ?? null) === null
      ? "no deck is loaded"
      : running
        ? `a job is running (${job?.name ?? ""})`
        : flyRefusalOf(state, command);
  return (
    <div className="run-controls">
      <SolveButton />
      <CmdButton command={command} label={command === "assembly.fly" ? "Fly the assembly" : "Fly the ions"} className="btn-primary" disabledReason={flyReason} onClick={runFly}>
        <IconPlayerPlay size={ICON_SIZE} stroke={ICON_STROKE} /> Fly
      </CmdButton>
      <CmdButton action="job.stop" label="Stop" disabledReason={running ? null : "no job is running"} onClick={() => void stopJob()}>
        <IconPlayerStop size={ICON_SIZE} stroke={ICON_STROKE} /> Stop
      </CmdButton>
      <JobProgress job={job} precision={precision} />
    </div>
  );
}

// The ion_gym menu on the 'ig' badge: the application's utilities, each
// doing what its own control does elsewhere (Ctrl/Cmd K, the status bar's
// Activity, the Activity panel's Copy diagnostics, Preferences' About
// ion_gym). Quit asks first; when no launcher started the server the engine
// refuses it, in its own words.
function AppMenu() {
  const setOpen = useApp((s) => s.setOpen);
  const activityOpen = useApp((s) => s.open.activity);
  const requestQuit = useApp((s) => s.requestQuit);
  const diagnostics = useCopyDiagnostics();
  const about = useOpenAbout();
  return (
    <Menu
      name="ion_gym"
      className="app-menu"
      buttonClass="mark mark-btn"
      buttonLabel="ion_gym menu"
      title="ion_gym menu: command palette, help, about, preferences, activity, diagnostics, quit"
      button="ig"
      items={[
        { label: "Command palette", key: "Ctrl K", disabled: null, go: () => setOpen("palette", true), action: "palette" },
        { label: "Help", disabled: null, go: () => setOpen("help", true), action: "help" },
        { label: ABOUT_LABEL, disabled: about.reason, go: about.open, command: "session.about" },
        { label: "Preferences", disabled: null, go: () => setOpen("prefs", true), action: "preferences" },
        {
          label: "Activity",
          note: activityOpen ? "the panel is open: closes it" : "every log line of the session",
          disabled: null,
          go: () => setOpen("activity", !activityOpen),
          action: "activity",
        },
        { label: "Copy diagnostics", disabled: diagnostics.reason, go: diagnostics.open, action: "copy-diagnostics" },
        "sep",
        { label: "Quit ion_gym…", note: "stops the server; asks first", disabled: null, go: requestQuit, command: "shutdown" },
      ]}
    />
  );
}

// A key opens its workspace with the parameters shown: its maximized view
// restored and a folded parameter column unfolded, also when it is the
// workspace already shown (Enter and Space press it as a click does).
function WorkspaceTabs() {
  const workspace = useApp((s) => s.workspace);
  const openWorkspace = useApp((s) => s.openWorkspace);
  const ref = useRef<HTMLElement>(null);

  // Left and Right move between the workspaces.
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const buttons = Array.from(ref.current?.querySelectorAll<HTMLButtonElement>("button") ?? []);
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (i < 0) return;
    e.preventDefault();
    buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length]?.focus();
  };

  return (
    <nav className="ws-tabs" aria-label="Workspaces" ref={ref} onKeyDown={onKeyDown}>
      {WORKSPACES.map((w) => {
        const Icon = WORKSPACE_ICON[w];
        const key = workspaceKey(w);
        return (
          <button
            key={w}
            type="button"
            className="ws-tab"
            aria-current={w === workspace ? "page" : undefined}
            aria-label={WORKSPACE_LABEL[w]}
            aria-keyshortcuts={key}
            title={`${WORKSPACE_LABEL[w]} (${key})`}
            data-workspace={w}
            onClick={() => openWorkspace(w)}
          >
            <Icon size={16} stroke={1.8} aria-hidden="true" />
            <span className="ws-tab-name">{WORKSPACE_LABEL[w]}</span>
            <span className="ws-tab-key" aria-hidden="true">
              {key}
            </span>
          </button>
        );
      })}
    </nav>
  );
}

// A−, the scale in percent, A+: the text scale in steps; Ctrl/Cmd −, + and
// 0 do the same from anywhere.
function TextSizeGroup() {
  const scale = useApp((s) => s.prefs.textScale);
  const setPrefs = useApp((s) => s.setPrefs);
  return (
    <div className="text-size" role="group" aria-label="Text size">
      <CmdButton
        action="text-smaller"
        label="Smaller text (Ctrl minus)"
        className="text-size-btn text-size-down"
        disabledReason={scale <= TEXT_SCALE.min ? `the text is at its smallest, ${TEXT_SCALE.min}%` : null}
        onClick={() => setPrefs({ textScale: stepTextScale(scale, -1) })}
      >
        A−
      </CmdButton>
      <span className="text-size-value num" aria-live="polite" title="Ctrl 0 resets to 100%">
        {scale}%
      </span>
      <CmdButton
        action="text-larger"
        label="Larger text (Ctrl plus)"
        className="text-size-btn text-size-up"
        disabledReason={scale >= TEXT_SCALE.max ? `the text is at its largest, ${TEXT_SCALE.max}%` : null}
        onClick={() => setPrefs({ textScale: stepTextScale(scale, 1) })}
      >
        A+
      </CmdButton>
    </div>
  );
}

// The icon of the theme a click moves to (the switch cycles Dark, Light,
// Electric Bugaloo, prefs.THEME_CYCLE): a sun to light, a bolt to Electric
// Bugaloo, a moon back to dark. From a theme off the cycle (a CAD theme,
// chosen in Preferences) a click moves to Dark, the cycle's first.
const NEXT_THEME_ICON: Record<CycleMode, typeof IconSun> = { light: IconSun, dark: IconMoon, bugaloo: IconBolt };

function ThemeSwitch() {
  const theme = useApp((s) => s.prefs.theme);
  const setPrefs = useApp((s) => s.setPrefs);
  const mode = useEffectiveMode(theme);
  const next = nextTheme(mode);
  const Icon = NEXT_THEME_ICON[next];
  const label = `Switch to the ${MODE_LABEL[next]} theme`;
  return (
    <CmdButton action="theme" label={label} title={label} className="icon-btn icon-btn-framed" onClick={() => setPrefs({ theme: next })}>
      <Icon size={ICON_SIZE} stroke={ICON_STROKE} />
    </CmdButton>
  );
}

export function TopBar() {
  const canUndo = useApp((s) => s.state?.can_undo ?? false);
  const canRedo = useApp((s) => s.state?.can_redo ?? false);
  const run = useApp((s) => s.run);
  return (
    <header className="topbar">
      <div className="topbar-row topbar-main">
        <AppMenu />
        <DeckBlock />
        <StageSwitcher />
        <FileMenu />
        <div className="undo-redo">
          <CmdButton
            command="session.undo"
            label="Undo"
            title="Undo (Ctrl Z)"
            className="icon-btn icon-btn-framed"
            disabledReason={canUndo ? null : "the engine reports nothing to undo"}
            onClick={() => void run("session.undo", {})}
          >
            <IconArrowBackUp size={ICON_SIZE} stroke={ICON_STROKE} />
          </CmdButton>
          <CmdButton
            command="session.redo"
            label="Redo"
            title="Redo (Ctrl Shift Z)"
            className="icon-btn icon-btn-framed"
            disabledReason={canRedo ? null : "the engine reports nothing to redo"}
            onClick={() => void run("session.redo", {})}
          >
            <IconArrowForwardUp size={ICON_SIZE} stroke={ICON_STROKE} />
          </CmdButton>
        </div>
        <span className="spacer" />
        <PipelineChips />
        <RunControls />
      </div>
      <div className="topbar-row topbar-tabs">
        <WorkspaceTabs />
        <span className="spacer" />
        <div className="appearance-controls">
          <TextSizeGroup />
          <ThemeSwitch />
        </div>
      </div>
    </header>
  );
}
