// The status bar, along the bottom: the last command and its outcome, the
// latest log line (its level as an icon and a word) opening the Activity
// panel, the count of
// the deck's and the View's advisories opening them, the History button,
// and the engine connection.

import { IconBulb, IconHistory, IconListDetails, IconPlug, IconPlugConnected, IconPlugConnectedX } from "@tabler/icons-react";
import { useApp } from "../state/context";
import { useAdvisories, useViewAdvisories } from "../state/queries";
import { unplacedCommands } from "../state/workspaces";
import { LevelBadge } from "./Activity";
import { CmdButton } from "./CmdButton";
import { ICON_STROKE } from "./ui";

export const CONNECTION_TEXT = {
  connecting: "connecting",
  open: "connected",
  closed: "disconnected",
  mock: "mock",
} as const;

// The deck's advisories and the View's (where a slice is and what it found:
// useViewAdvisories), counted together; shown while a deck is loaded or the
// View has an advisory of its own (the meshes' preview, before a deck).
function Advisories() {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const open = useApp((s) => s.open.advisories);
  const setOpen = useApp((s) => s.setOpen);
  const { advisories, problem } = useAdvisories();
  const fromView = useViewAdvisories();
  if (!hasDeck && fromView.length === 0) return null;
  const deckCount = hasDeck ? (advisories?.length ?? null) : 0;
  const n = deckCount === null ? null : deckCount + fromView.length;
  const text = problem !== null ? "advisories: not read" : n === null ? "advisories: reading" : `${n} ${n === 1 ? "advisory" : "advisories"}`;
  return (
    <CmdButton action="advisories" label={text} className="btn-ghost" pressed={open} title={problem ?? undefined} onClick={() => setOpen("advisories", !open)}>
      <IconBulb size={16} stroke={ICON_STROKE} /> {text}
    </CmdButton>
  );
}

export function StatusBar() {
  const outcome = useApp((s) => s.lastOutcome);
  const log = useApp((s) => s.log);
  const connection = useApp((s) => s.connection);
  const label = useApp((s) => s.transport.label);
  const historyOpen = useApp((s) => s.open.history);
  const activityOpen = useApp((s) => s.open.activity);
  const setOpen = useApp((s) => s.setOpen);
  const historyLength = useApp((s) => s.state?.history_length ?? null);
  const registry = useApp((s) => s.registry);
  const unplaced = unplacedCommands(registry.map((c) => c.name));
  const ConnIcon = connection === "open" ? IconPlugConnected : connection === "closed" ? IconPlugConnectedX : IconPlug;
  // --- track D: diagnostics --- the memory log's latest reading, as the
  // engine shows it, while it runs and the engine is connected
  const memory = useApp((s) => s.state?.memory ?? null);
  const showMemory = memory !== null && connection !== "closed";

  return (
    <footer className="statusbar">
      <span className="status-outcome" role="status" aria-live="polite" data-outcome={outcome?.status}>
        {outcome === null ? (
          <span className="muted">No command run yet.</span>
        ) : (
          <>
            <code>{outcome.command}</code> <span className={`outcome outcome-${outcome.status.replace(/\s+/g, "-")}`}>{outcome.status}</span>{" "}
            <span className="outcome-text">{outcome.text}</span>
          </>
        )}
      </span>
      <button
        type="button"
        className="btn btn-ghost status-log"
        aria-pressed={activityOpen}
        data-action="activity-latest"
        title="The latest log line; opens the Activity panel with every line of the session"
        onClick={() => setOpen("activity", !activityOpen)}
      >
        <IconListDetails size={16} stroke={ICON_STROKE} aria-hidden="true" />
        {log === null ? (
          <span className="muted">no log line yet</span>
        ) : (
          <span className="status-latest" data-latest-level={log.level}>
            <LevelBadge level={log.level} /> <span className="status-latest-text">{log.text}</span>
          </span>
        )}
      </button>
      <Advisories />
      {unplaced.length > 0 && <span className="status-log muted">in the palette only: {unplaced.join(", ")}</span>}
      <span className="spacer" />
      <CmdButton action="history" label="History" className="btn-ghost" pressed={historyOpen} onClick={() => setOpen("history", !historyOpen)}>
        <IconHistory size={16} stroke={ICON_STROKE} /> History{historyLength !== null && <span className="num"> ({historyLength})</span>}
      </CmdButton>
      <span className={`connection connection-${connection}`} title={showMemory ? memory.note : label} data-connection={connection}>
        <ConnIcon size={16} stroke={ICON_STROKE} aria-hidden="true" /> {label}: {CONNECTION_TEXT[connection]}
        {showMemory && (
          <span className="num" data-memory={memory.label}>
            {" "}
            · {memory.text}
          </span>
        )}
      </span>
    </footer>
  );
}
