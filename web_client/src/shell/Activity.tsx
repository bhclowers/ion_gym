// The session's activity (every log line from the engine and the server,
// and the client's notes on reads that failed) and the advisories (the
// deck's, deck.advisories, and the View's, view.scene's, with Copy all and a
// copy button on each line), each as a floating panel opened from the
// status bar. A
// level always shows as an icon and a word, never colour alone.
//
// The Activity panel's header (board R7 Diagnostics) holds the session's
// diagnostics settings, the engine's session.set_options: the build log
// (Quiet or Verbose) and the memory log (a switch), each with the engine's
// label, choice names and help; a Source filter beside Level; and Copy
// diagnostics, which opens the report (session.diagnostics) before it is
// copied. Disconnected, the settings and the report are off, with the
// reason.

import { IconAlertTriangle, IconBulb, IconCopy, IconInfoCircle, IconX } from "@tabler/icons-react";
import { useEffect, useId, useRef, useState } from "react";
import { choiceText, fieldOf, labelText, type FieldModel } from "../forms/schema";
import { firstLine } from "../state/commands";
import { useApp } from "../state/context";
import { clockOf, emptyText, filterActivity, offlineTitle, offlineWhyOf, sourcesOf } from "../state/diagnostics";
import { useAdvisories, useViewAdvisories } from "../state/queries";
import type { Panel } from "../state/store";
import { CopyAllButton, CopyLineButton, CopyStatus, useCopyText } from "./CopyText";
import { HelpTip } from "./HelpTip";
import { ICON_SIZE, ICON_STROKE } from "./ui";

export const LEVELS = ["info", "advisory", "warning"] as const;

const LEVEL_ICON = { info: IconInfoCircle, advisory: IconBulb, warning: IconAlertTriangle };

const SET_OPTIONS = "session.set_options";
const DIAGNOSTICS = "session.diagnostics";

// Sources whose lines are the program's own console text (a build's lines,
// the memory log's readings), shown in monospace.
const MONO_SOURCES = new Set(["build", "memory"]);

export function LevelBadge({ level }: { level: string }) {
  const Icon = LEVEL_ICON[level as keyof typeof LEVEL_ICON] ?? IconInfoCircle;
  return (
    <span className={`level level-${level}`} data-level={level}>
      <Icon size={14} stroke={ICON_STROKE} aria-hidden="true" /> {level}
    </span>
  );
}

function Floating({
  panel,
  title,
  subtitle,
  className,
  actions,
  children,
}: {
  panel: Panel;
  title: string;
  subtitle?: string;
  className?: string;
  // the header's own controls, before its close button (Copy all)
  actions?: React.ReactNode;
  children: React.ReactNode;
}) {
  const setOpen = useApp((s) => s.setOpen);
  const ref = useRef<HTMLElement>(null);
  useEffect(() => ref.current?.focus(), []);
  return (
    <aside className={`history-panel${className ? ` ${className}` : ""}`} aria-label={title} tabIndex={-1} ref={ref} onKeyDown={(e) => e.key === "Escape" && setOpen(panel, false)}>
      <header className="dialog-head">
        <h2>{title}</h2>
        {subtitle !== undefined && <span className="muted small diag-subtitle">{subtitle}</span>}
        {actions}
        <button type="button" className="icon-btn" aria-label={`Close ${title.toLowerCase()}`} onClick={() => setOpen(panel, false)}>
          <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
        </button>
      </header>
      {children}
    </aside>
  );
}

// --------------------------------------------------------- the settings

// Why the diagnostics settings cannot be used now, or null when they can.
function useOffReason(): string | null {
  const connection = useApp((s) => s.connection);
  const stopped = useApp((s) => s.stopped !== null);
  if (stopped) return "off: the server has stopped";
  if (connection === "closed") return "off: not connected";
  return null;
}

// One argument of session.set_options as the engine describes it.
function useOptionField(name: string): FieldModel | null {
  const info = useApp((s) => s.command(SET_OPTIONS));
  const p = info?.schema.properties[name];
  return p === undefined ? null : fieldOf(name, p, false);
}

function BuildLog({ off }: { off: string | null }) {
  const id = useId();
  const field = useOptionField("build_log");
  const value = useApp((s) => s.state?.options?.build_log ?? null);
  const setOptions = useApp((s) => s.setOptions);
  if (field === null) return <span className="muted">{`${SET_OPTIONS} has no build_log in the engine's registry`}</span>;
  const reason = off ?? (value === null ? "the engine's state carries no session options" : null);
  return (
    <div className="diag-setting" data-setting="build_log">
      <span id={id}>{labelText(field)}</span>
      <div role="radiogroup" aria-labelledby={id} aria-disabled={reason !== null || undefined} className="diag-seg">
        {field.options.map((o) => {
          const v = String(o);
          return (
            <button
              key={v}
              type="button"
              role="radio"
              className="diag-seg-btn"
              data-choice={v}
              aria-checked={v === value}
              aria-disabled={reason !== null || undefined}
              title={reason ?? undefined}
              onClick={() => {
                if (reason === null && v !== value) void setOptions({ build_log: v });
              }}
            >
              {choiceText(field, v)}
            </button>
          );
        })}
      </div>
      <HelpTip label={labelText(field)} text={field.help} cost={null} />
    </div>
  );
}

function MemoryLog({ off }: { off: string | null }) {
  const id = useId();
  const field = useOptionField("memory_log");
  const options = useApp((s) => s.state?.options ?? null);
  const setOptions = useApp((s) => s.setOptions);
  if (field === null) return <span className="muted">{`${SET_OPTIONS} has no memory_log in the engine's registry`}</span>;
  const on = options?.memory_log === "on";
  const reason = off ?? (options === null ? "the engine's state carries no session options" : null);
  const status = off !== null ? off : on ? `on · every ${options?.memory_log_every_s ?? "?"} s` : "off";
  return (
    <div className="diag-setting" data-setting="memory_log">
      <span id={id}>{labelText(field)}</span>
      <button
        type="button"
        role="switch"
        className="diag-switch"
        aria-checked={on && off === null}
        aria-labelledby={id}
        aria-disabled={reason !== null || undefined}
        title={reason ?? undefined}
        onClick={() => {
          if (reason === null) void setOptions({ memory_log: on ? "off" : "on" });
        }}
      >
        <span aria-hidden="true" className="diag-switch-knob" />
      </button>
      <span className="muted" data-memory-status>
        {status}
      </span>
      <HelpTip label={labelText(field)} text={field.help} cost={null} />
    </div>
  );
}

// Copy diagnostics wherever it is offered (this header, the ion_gym menu):
// why it cannot be used now (or null), its tooltip, and what it does.
// Offline it opens this client's own record (board R11 Offline palette
// note), never off.
export function useCopyDiagnostics(): { reason: string | null; title: string; open: () => void } {
  const offline = useApp(offlineWhyOf);
  const info = useApp((s) => s.command(DIAGNOSTICS));
  const openDiagnostics = useApp((s) => s.openDiagnostics);
  const reason = offline === null && info === undefined ? `${DIAGNOSTICS} is not in the engine's registry` : null;
  const title = offline !== null ? offlineTitle(offline) : (reason ?? `${DIAGNOSTICS}: ${firstLine(info?.doc ?? "")}`);
  return { reason, title, open: () => void openDiagnostics() };
}

function CopyDiagnostics() {
  const { reason, title, open } = useCopyDiagnostics();
  return (
    <button
      type="button"
      className="btn diag-copy"
      data-action="copy-diagnostics"
      aria-disabled={reason !== null || undefined}
      title={title}
      onClick={() => {
        if (reason === null) open();
      }}
    >
      <IconCopy size={16} stroke={ICON_STROKE} aria-hidden="true" /> Copy diagnostics
    </button>
  );
}

// --------------------------------------------------------- the lines

function ActivityList() {
  const activity = useApp((s) => s.activity);
  const memoryLogOn = useApp((s) => s.state?.options?.memory_log === "on");
  const off = useOffReason();
  const [level, setLevel] = useState("all");
  const [source, setSource] = useState("all");
  const levelId = useId();
  const sourceId = useId();
  const shown = filterActivity(activity, level, source);
  const ofLevel = filterActivity(activity, level, "all");
  return (
    <div className="activity">
      <div role="group" aria-label="Diagnostics settings" className="diag-settings">
        <BuildLog off={off} />
        <MemoryLog off={off} />
        <span className="spacer" />
        <CopyDiagnostics />
      </div>
      <div className="activity-filter">
        <label htmlFor={levelId}>Level</label>{" "}
        <select id={levelId} value={level} onChange={(e) => setLevel(e.target.value)}>
          <option value="all">all ({activity.length})</option>
          {LEVELS.map((l) => (
            <option key={l} value={l}>
              {l} ({activity.filter((a) => a.level === l).length})
            </option>
          ))}
        </select>
        <span id={sourceId}>Source</span>
        <div role="radiogroup" aria-labelledby={sourceId} className="diag-sources">
          {["all", ...sourcesOf(activity)].map((s) => (
            <button key={s} type="button" role="radio" className="diag-chip" data-source={s} aria-checked={s === source} onClick={() => setSource(s)}>
              {s === "all" ? "all" : `${s} (${ofLevel.filter((a) => a.source === s).length})`}
            </button>
          ))}
        </div>
      </div>
      {off !== null && (
        <p role="status" className="problem diag-offline">
          The engine is not connected, so the build log and the memory log are off; Copy diagnostics gives this client's own record. The lines below are
          the session's until the connection closed.
        </p>
      )}
      {shown.length === 0 ? (
        <p className="muted pad" data-empty>
          {emptyText(activity.length, level, source, memoryLogOn)}
        </p>
      ) : (
        <ol className="activity-list" aria-label="Activity lines">
          {shown.map((a, i) => (
            <li key={i} data-level={a.level} data-source={a.source}>
              <span className="num muted">{clockOf(a.at)}</span> <LevelBadge level={a.level} /> <span className="muted">{a.source}</span>{" "}
              <span className={`activity-text${MONO_SOURCES.has(a.source) ? " activity-mono" : ""}`}>{a.text}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

export function ActivityPanel() {
  const open = useApp((s) => s.open.activity);
  if (!open) return null;
  return (
    <Floating panel="activity" title="Activity" subtitle="every log line of the session, the engine's and the server's" className="activity-panel">
      <ActivityList />
    </Floating>
  );
}

// An advisory as one line of plain text, as the panel shows it: its level,
// its label (the engine's "Deck", "View") where it has one, and its text.
export function advisoryLine(a: { level?: string; label?: string; text: string }): string {
  return [a.level ?? "advisory", a.label, a.text].filter((x): x is string => x !== undefined).join(" · ");
}

// The deck's advisories (deck.advisories) and then the View's (where a slice
// is and what it found: view.scene's advisories), in one list; each line
// carries its kind in the engine's label ("Deck", "View") beside its level.
// Copy all in the header copies the list as plain text, one advisory per
// line; each line's own button copies that line.
export function AdvisoriesPanel() {
  const open = useApp((s) => s.open.advisories);
  const hasDeck = useApp((s) => s.state?.deck != null);
  const { advisories, problem } = useAdvisories();
  const fromView = useViewAdvisories();
  const { message, copy } = useCopyText();
  if (!open) return null;
  const deck = hasDeck ? advisories : [];
  const all = deck === null ? null : [...deck, ...fromView];
  const lines = (all ?? []).map(advisoryLine);
  const nothing = all === null ? (problem !== null ? "the advisories could not be read" : "the advisories are being read") : all.length === 0 ? "there is no advisory to copy" : null;
  return (
    <Floating panel="advisories" title="Advisories" actions={<CopyAllButton label="Copy all advisories" lines={lines} reason={nothing} copy={copy} />}>
      {problem !== null && <p className="problem">The advisories could not be read: {problem}</p>}
      {all !== null && all.length === 0 && <p className="muted pad">The engine has no advisory for this deck or its views.</p>}
      {all !== null && all.length > 0 && (
        <ol className="activity-list copy-lines" aria-label="Advisory list">
          {all.map((a, i) => (
            <li key={i} data-scope={a.scope}>
              <LevelBadge level={a.level ?? "advisory"} />
              {a.label !== undefined && (
                <>
                  {" "}
                  <span className="muted">{a.label}</span>
                </>
              )}{" "}
              <span className="activity-text">{a.text}</span>
              <CopyLineButton label={`Copy advisory ${i + 1}`} text={lines[i]!} copy={copy} />
            </li>
          ))}
        </ol>
      )}
      <CopyStatus message={message} />
    </Floating>
  );
}
