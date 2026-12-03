// The Fly workspace's sections: Fly and Stop, the deck's stations (a table, StationsTable.tsx),
// and the stored runs (select, save, export, load) with the active one marked.

import { useId } from "react";
import { useApp } from "../../state/context";
import { flyRefusalOf, isJobRunning } from "../../state/store";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { AssemblyFlight } from "./AssemblyObjects";
import { StationsTable } from "./StationsTable";

// Fly › Flight's option (R6_Files): each Fly drops the stored runs first
// (fly.run replace_runs), off to start; its label and help are the
// engine's.
function ClearRunsOption() {
  const on = useApp((s) => s.flyReplaceRuns);
  const set = useApp((s) => s.setFlyReplaceRuns);
  const prop = useApp((s) => s.command("fly.run")?.schema.properties["replace_runs"]);
  const id = useId();
  if (prop === undefined) return null;
  return (
    <div className="check-row">
      <input id={id} type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} />
      <label htmlFor={id}>{prop["x-label"] ?? "replace_runs"}</label>
      <HelpTip label={prop["x-label"] ?? "replace_runs"} text={prop.description ?? null} cost={null} />
    </div>
  );
}

// With an assembly loaded, Fly › Flight chooses What flies
// (R6_Assemblies); otherwise Fly flies the deck.
export function FlightSection() {
  const assembly = useApp((s) => s.state?.assembly != null);
  return assembly ? <AssemblyFlight /> : <DeckFlight />;
}

function DeckFlight() {
  const run = useApp((s) => s.run);
  const flyArgs = useApp((s) => s.flyArgs);
  const stopJob = useApp((s) => s.stopJob);
  const openCommand = useApp((s) => s.openCommand);
  const job = useApp((s) => s.job);
  const hasDeck = useApp((s) => s.state?.deck != null);
  const refused = useApp((s) => flyRefusalOf(s.state, "fly.run"));
  const running = isJobRunning(job);
  return (
    <section className="panel-section" aria-label="Flight">
      <ClearRunsOption />
      <div className="button-row">
        <CmdButton
          command="fly.run"
          label="Fly (fly.run)"
          className="btn-primary"
          disabledReason={!hasDeck ? "no deck is loaded" : running ? `a job is running (${job?.name ?? ""})` : refused}
          onClick={() => void run("fly.run", flyArgs())}
        >
          Fly
        </CmdButton>
        <CmdButton action="job.stop" label="Stop the job" disabledReason={running ? null : "no job is running"} onClick={() => void stopJob()}>
          Stop
        </CmdButton>
        <CmdButton command="fly.run" label="Fly with options" paletteTarget onClick={() => openCommand("fly.run")}>
          Options...
        </CmdButton>
      </div>
    </section>
  );
}

export function StationsSection() {
  return (
    <section className="panel-section" aria-label="Stations">
      <StationsTable />
    </section>
  );
}

export function RunsSection() {
  const run = useApp((s) => s.run);
  const openCommand = useApp((s) => s.openCommand);
  const openSave = useApp((s) => s.openSave);
  const state = useApp((s) => s.state);
  const runs = state?.runs ?? [];
  return (
    <section className="panel-section" aria-label="Stored runs">
      {runs.length === 0 && <p className="muted">No run is stored. Fly the ions, or load a trajectory file.</p>}
      {runs.length > 0 && (
        <ul className="item-list" aria-label="Run list">
          {runs.map((r) => (
            <li key={r} className={`item-row${r === state?.active ? " active" : ""}`} data-run={r}>
              <span className="item-name">
                {r}
                {r === state?.active && <span className="chip"> active</span>}
              </span>
              <span className="button-row">
                <CmdButton
                  command="run.select"
                  label={`Select run ${r}`}
                  className="btn-cmd"
                  disabledReason={r === state?.active ? "this run is the active one" : null}
                  onClick={() => void run("run.select", { name: r })}
                >
                  Select
                </CmdButton>
                <CmdButton command="run.save" label={`Save run ${r}`} className="btn-cmd" onClick={() => openSave({ what: "run", run: r })}>
                  Save…
                </CmdButton>
                <CmdButton command="run.export" label={`Export run ${r}`} className="btn-cmd" onClick={() => openSave({ what: "export", run: r })}>
                  Export…
                </CmdButton>
              </span>
            </li>
          ))}
        </ul>
      )}
      <CmdButton command="run.load" label="Load a trajectory file" className="btn-cmd" onClick={() => openCommand("run.load")}>
        Load a run...
      </CmdButton>
    </section>
  );
}
