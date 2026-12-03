// The pipeline in the top bar (board R11_Top_bar, option A): a strip of six
// status squares in pipeline order, each an icon whose shape carries the
// status (never color alone), the stage's name, status and the engine's
// reason on hover and to assistive technology; then the first stage that is
// not fresh, named with its status, in a slot of fixed width (gone when every
// stage is fresh). The fill is the engine's status: pending,
// a stage that has not run for this deck, is quiet (the plain square, muted
// ink); stale, a stage that ran and an edit has since outdated, is amber;
// failed is red. And the Solve
// button, which runs only the field stages (field.solve: a solve, or a
// re-weight after a voltage change). Fly stays the only button that flies.

import { IconAlertTriangle, IconCircleCheck, IconCircleDashed, IconCircleX, IconLoader, IconRefresh } from "@tabler/icons-react";
import { useId } from "react";
import { STAGES, type EngineState, type StageName } from "../protocol/types";
import { useApp } from "../state/context";
import { isJobRunning } from "../state/store";
import { CmdButton } from "./CmdButton";
import { ICON_SIZE, ICON_STROKE } from "./ui";

// The stages field.solve brings up to date, in pipeline order.
export const FIELD_STAGES: readonly StageName[] = ["raster", "solve", "weights"];

// The first field stage that is not fresh, or null when the field is fresh.
export function firstStaleField(state: EngineState): StageName | null {
  return FIELD_STAGES.find((s) => state.pipeline[s] !== undefined && state.pipeline[s]?.status !== "fresh") ?? null;
}

// A stage's reason as the engine gave it, or null when it gave none.
function reasonOf(state: EngineState, stage: StageName): string | null {
  const r = state.pipeline[stage]?.reason ?? "";
  return r === "" ? null : r;
}

function iconFor(status: string) {
  switch (status) {
    case "fresh":
      return IconCircleCheck;
    case "stale":
      return IconAlertTriangle;
    case "running":
      return IconLoader;
    case "failed":
      return IconCircleX;
    case "pending":
      return IconCircleDashed;
    default:
      // a status the engine did not report (or one this client does not
      // know): the dashed circle, and the square's text names the status
      return IconCircleDashed;
  }
}

type Pipeline = EngineState["pipeline"];

// The pipeline the strip shows: the deck's (the stage being edited, on an
// assembly), with the whole assembly's Fly and Analyze in their place while
// the whole assembly is what flies (Fly › Flight's What flies): its flight
// is assembly.fly, which the stage's own Fly does not follow.
export function shownPipeline(state: EngineState | null, flyScope: "all" | "one"): Pipeline | null {
  if (state === null) return null;
  const whole = state.assembly?.pipeline;
  if (whole === undefined || flyScope !== "all") return state.pipeline;
  return { ...state.pipeline, fly: whole.fly, analyze: whole.analyze };
}

export function firstStale(pipeline: Pipeline | null): StageName | null {
  if (pipeline === null) return null;
  return STAGES.find((s) => pipeline[s] !== undefined && pipeline[s]?.status !== "fresh") ?? null;
}

// A stage's status as the engine reported it ("not reported" when it gave
// none), the engine's reason or null, and the tooltip naming all three.
function stageOf(pipeline: Pipeline | null, name: StageName): { status: string; reason: string | null; title: string } {
  const st = pipeline?.[name];
  const status = st?.status ?? "not reported";
  const reason = st !== undefined && st.reason !== "" ? st.reason : null;
  return { status, reason, title: `${name}: ${status}${reason !== null ? ` (${reason})` : ""}` };
}

const statusClass = (status: string) => `stage-${status.replace(/\s+/g, "-")}`;

export function PipelineChips() {
  const state = useApp((s) => s.state);
  const flyScope = useApp((s) => s.flyScope);
  const pipeline = shownPipeline(state, flyScope);
  const labelId = useId();
  const next = firstStale(pipeline);
  return (
    <div className="pipeline" role="group" aria-labelledby={labelId}>
      <span id={labelId} className="pipeline-label">
        Pipeline
      </span>
      <ol className="stages">
        {STAGES.map((name) => {
          const { status, reason, title } = stageOf(pipeline, name);
          const Icon = iconFor(status);
          return (
            <li key={name} className={`stage ${statusClass(status)}`} data-stage={name} data-status={status} title={title}>
              <Icon size={14} stroke={ICON_STROKE} aria-hidden="true" />
              <span className="sr-only">
                {name} {status}
                {reason !== null && `: ${reason}`}
              </span>
            </li>
          );
        })}
      </ol>
      {/* The first stage that is not fresh, named; with every stage fresh
          there is none and the slot goes, as the board draws it. */}
      {next !== null && <NextStage pipeline={pipeline} name={next} />}
    </div>
  );
}

function NextStage({ pipeline, name }: { pipeline: Pipeline | null; name: StageName }) {
  const { status, title } = stageOf(pipeline, name);
  return (
    <span className={`stage-next ${statusClass(status)}`} data-next-stage={name} data-status={status} title={title}>
      <span className="stage-name">{name}</span> {status}
    </span>
  );
}

export function SolveButton() {
  const state = useApp((s) => s.state);
  const job = useApp((s) => s.job);
  const run = useApp((s) => s.run);
  const known = useApp((s) => s.command);

  const cmd = "field.solve";
  const stale = state === null ? null : firstStaleField(state);
  let reason: string | null = null;
  if (state === null) reason = "waiting for the engine";
  else if (state.deck === null) reason = reasonOf(state, "geometry") ?? "no deck is loaded";
  else if (stale === null) {
    const why = reasonOf(state, "weights");
    reason = why === null ? "the field is fresh" : `the field is fresh: ${why}`;
  } else if (known(cmd) === undefined) reason = `${cmd} is not in the engine's registry`;
  else if (isJobRunning(job)) reason = `a job is running (${job?.name ?? ""})`;

  // What pressing it does: a re-weight when only the weights are stale, else
  // a solve; and the engine's reason the stage is stale.
  let title: string | undefined;
  if (state !== null && stale !== null) {
    const why = reasonOf(state, stale);
    const what = stale === "weights" ? "Re-weights the solved field (seconds, no re-solve)" : "Solves the field";
    title = `${what}: ${stale} is ${state.pipeline[stale]?.status ?? "stale"}${why !== null ? `, ${why}` : ""}`;
  }

  return (
    <CmdButton
      command={cmd}
      action="solve"
      label={`Solve: ${cmd}`}
      className="btn-outline"
      disabledReason={reason}
      title={title}
      onClick={() => void run(cmd, {})}
    >
      <IconRefresh size={ICON_SIZE} stroke={ICON_STROKE} /> Solve
    </CmdButton>
  );
}
