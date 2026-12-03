// Staged assemblies (board R6_Assemblies, amended by R7_Beam B2): I/O ›
// Assembly (the loaded assembly, its stages with the stage being edited,
// the beam in one line, each seam, Solve all stages; empty and refused
// states), the top bar's stage switcher, Fly › Flight's What flies, and
// Ions › Source's note naming the stage it edits. Every word about the
// assembly is the engine's (assembly.show, assembly.seams).

import { IconChevronDown, IconPlayerPlay, IconStack2 } from "@tabler/icons-react";
import { useEffect, useId, useRef, useState } from "react";
import { useApp } from "../../state/context";
import { toneClass, useAssembly, useAssemblyShow, useSeams, type FlyScope, type SeamRow, type StageRow } from "../../state/assembly";
import { flyRefusalOf, isJobRunning } from "../../state/store";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { ICON_SIZE, ICON_STROKE } from "../ui";

const SELECT = "assembly.select";

// --------------------------------------------------------- I/O › Assembly
export function AssemblySection() {
  const asm = useAssembly();
  const refusal = useApp((s) => s.sectionRefusals["assembly.load"] ?? null);
  return (
    <section className="panel-section assembly" aria-label="Assembly">
      {refusal !== null && <LoadRefused message={refusal.message} />}
      {asm === null ? <NoAssembly /> : <AssemblyLoaded />}
    </section>
  );
}

// The refused load, in the engine's words; the deck loaded before stays.
function LoadRefused({ message }: { message: string }) {
  const deck = useApp((s) => s.state?.deck ?? null);
  const asm = useAssembly();
  const sent = useApp((s) => s.lastOutcome);
  const body = message.replace(/^assembly\.load: /, "");
  const kept = asm !== null ? `the assembly loaded before stays (${asm.name})` : deck !== null ? `the deck loaded before stays (${deck})` : "nothing was loaded before";
  return (
    <div role="alert" className="asm-refused" data-refused={sent?.command === "assembly.load" ? "last" : "earlier"}>
      <strong>assembly.load refused</strong>
      <div>{body}</div>
      <div className="muted small">Nothing changed: {kept}.</div>
    </div>
  );
}

function NoAssembly() {
  const setSection = useApp((s) => s.setSection);
  const upload = useApp((s) => s.upload);
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="empty-state" data-assembly="none">
      <span className="empty-title">No assembly loaded</span>
      <span>
        An assembly (ion_gym.assembly/1) is one JSON file: posed stages, each an inline deck, a seam between neighbors, and a beam born from one stage. Opening one replaces the loaded deck; nothing is solved until you ask.
      </span>
      <span className="button-row">
        <CmdButton action="open-from-files" label="Open from Files…" className="btn-accent" onClick={() => setSection("load", "files")}>
          Open from Files…
        </CmdButton>
        <CmdButton action="upload-assembly" label="Upload…" onClick={() => input.current?.click()}>
          Upload…
        </CmdButton>
        <input ref={input} type="file" accept=".json" hidden aria-hidden="true" onChange={(e) => void upload(Array.from(e.target.files ?? []))} />
      </span>
    </div>
  );
}

function AssemblyLoaded() {
  const { show, problem } = useAssemblyShow();
  const run = useApp((s) => s.run);
  const openSave = useApp((s) => s.openSave);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const setSection = useApp((s) => s.setSection);
  const job = useApp((s) => s.job);
  const seams = useSeams();
  if (problem !== null) return <p className="problem">The assembly could not be read (assembly.show): {problem}</p>;
  if (show === null) return <p className="muted">Reading the assembly.</p>;
  const running = isJobRunning(job);
  const solveWhy = running ? `a job is running (${job?.name ?? ""})` : show.solve.disabled;
  return (
    <>
      <div className="asm-head">
        <div className="asm-title">
          <span className="asm-name">{show.name}</span>
          <span className={toneClass(show.chip.tone)} data-chip="edited">
            {show.chip.text}
          </span>
        </div>
        <span className="muted small">{show.header}</span>
        <span className="button-row">
          <CmdButton command="assembly.save" label="Save instrument…" className="btn-accent" onClick={() => openSave({ what: "assembly" })}>
            Save instrument…
          </CmdButton>
          <CmdButton command="assembly.close" label="Close assembly" title="assembly.close: back to a single deck (the stage being edited stays loaded as a deck)" onClick={() => void run("assembly.close", {})}>
            Close assembly
          </CmdButton>
        </span>
      </div>
      <StageTable stages={show.stages} />
      <div className="asm-grid">
        <span className="asm-label">Beam</span>
        <span className="asm-value" data-beam-line>
          <span>{show.beam.line}</span>
          <CmdButton
            action="edit-beam"
            label="Edit in Ions › Beam"
            onClick={() => {
              setWorkspace("ions");
              setSection("ions", "beam");
            }}
          >
            Edit in Ions › Beam
          </CmdButton>
        </span>
        <HelpTip label="beam" text="Every beam field, the ion count included, is edited in Ions › Beam. A beam born from a stage (beam.from_stage) is made by flying that stage's own source; it is set in the JSON." cost={null} />
        {show.seams.map((sm) => (
          <SeamLine key={sm.index} seam={(seams ?? []).find((x) => x.index === sm.index) ?? sm} />
        ))}
        <span className="asm-label">Solve</span>
        <span className="asm-value">
          <span className="button-row">
            <CmdButton command="assembly.solve" label="Solve all stages" className="btn-accent" disabledReason={solveWhy} title="assembly.solve: every stage not yet solved" onClick={() => void run("assembly.solve", {})}>
              Solve all stages
            </CmdButton>
            <span className="muted small" data-solve-cost>
              {show.solve.cost}
            </span>
          </span>
          <span className="muted small">{show.solve.note}</span>
        </span>
        <span />
      </div>
    </>
  );
}

// The stages in flight order; the selected row is the stage every workspace
// edits (assembly.select).
function StageTable({ stages }: { stages: StageRow[] }) {
  const run = useApp((s) => s.run);
  const job = useApp((s) => s.job);
  const name = useId();
  const busy = isJobRunning(job);
  return (
    <table className="data-table asm-stages" aria-label="Stages">
      <caption>
        Stages <span className="muted small">in flight order; the selected row is the one every workspace edits</span>
      </caption>
      <thead>
        <tr>
          <th scope="col">Edit</th>
          <th scope="col">Stage</th>
          <th scope="col">Placement (world)</th>
          <th scope="col">Field</th>
        </tr>
      </thead>
      <tbody>
        {stages.map((st) => (
          <tr key={st.name} className={st.editing ? "selected" : undefined} data-stage={st.name}>
            <td>
              <input
                type="radio"
                name={name}
                aria-label={`Edit ${st.name}`}
                checked={st.editing}
                aria-disabled={busy || undefined}
                title={busy ? `a job is running (${job?.name ?? ""})` : undefined}
                onChange={() => {
                  if (!busy && !st.editing) void run(SELECT, { stage: st.name });
                }}
              />
            </td>
            <th scope="row">
              {st.index} {st.name}
              <span className="asm-sub">{st.frame}</span>
              {st.born_here && <span className="tone tone-info">born here</span>}
            </th>
            <td>
              {st.pose_text}
              <span className="asm-sub">{st.exit_text}</span>
            </td>
            <td>
              <span className={toneClass(st.field.tone)} data-field-state={st.field.state}>
                {st.field.label}
              </span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SeamLine({ seam }: { seam: SeamRow }) {
  return (
    <>
      <span className="asm-label">
        Seam {seam.index} → {seam.index + 1}
      </span>
      <span className="asm-value" data-seam={seam.index}>
        <span>{seam.plane}</span>
        <span className={`small note-${seam.measured ? (seam.tone ?? "plain") : "plain"}`} data-seam-state={seam.measured === undefined ? "reading" : seam.measured ? seam.verdict : "unmeasured"}>
          {seam.text ?? "Reading the seam (assembly.seams)."}
        </span>
      </span>
      <HelpTip
        label="seam"
        text="The handoff plane: the stage's exit, stated in world coordinates. The ion leaves one stage's field there and enters the next's; fields are never blended, so the seam must lie where both are dead. assembly.seams measures the worst-case |E| on the plane from the two solves; above the limit it is a live seam: stated, never refused."
        cost={null}
      />
    </>
  );
}

// ------------------------------------------------------- the top bar's switcher
// "Editing 1 stack": the stage every workspace edits, chosen from a list of
// the stages (assembly.select). The list takes the focus on the stage being
// edited when it opens; Up and Down move between the stages (roving focus,
// as the section tabs' Left and Right do), Enter or Space picks one, Escape
// closes and gives the focus back to the button.
export function StageSwitcher() {
  const asm = useAssembly();
  const { show } = useAssemblyShow();
  const run = useApp((s) => s.run);
  const job = useApp((s) => s.job);
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listId = useId();
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (ref.current !== null && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  useEffect(() => {
    if (open) listRef.current?.querySelector<HTMLElement>('[role="option"][aria-selected="true"]')?.focus();
  }, [open]);
  if (asm === null) return null;
  const idx = asm.stages.findIndex((s) => s.name === asm.editing) + 1;
  const busy = isJobRunning(job);
  const pick = (stage: string) => {
    setOpen(false);
    if (stage !== asm.editing) void run(SELECT, { stage });
  };
  const onListKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const opts = Array.from(listRef.current?.querySelectorAll<HTMLElement>('[role="option"]') ?? []);
    const i = opts.indexOf(document.activeElement as HTMLElement);
    opts[(i + (e.key === "ArrowDown" ? 1 : opts.length - 1)) % opts.length]?.focus();
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "Escape" || !open) return;
    setOpen(false);
    buttonRef.current?.focus();
  };
  return (
    <div className="stage-switcher" ref={ref} onKeyDown={onKey}>
      <button
        ref={buttonRef}
        type="button"
        className="btn stage-switcher-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        aria-disabled={busy || undefined}
        title={busy ? `a job is running (${job?.name ?? ""})` : "The stage every workspace edits (assembly.select)"}
        onClick={() => !busy && setOpen(!open)}
      >
        <IconStack2 size={ICON_SIZE} stroke={ICON_STROKE} aria-hidden="true" />
        <span className="muted">Editing</span>
        <strong>
          {idx} {asm.editing}
        </strong>
        <IconChevronDown size={14} stroke={2} aria-hidden="true" />
      </button>
      {open && (
        <div className="stage-switcher-pop">
          <ul role="listbox" id={listId} aria-label="Stage to edit" ref={listRef} onKeyDown={onListKey}>
            {asm.stages.map((s, i) => {
              const row = show?.stages.find((r) => r.name === s.name);
              return (
                <li
                  key={s.name}
                  role="option"
                  aria-selected={s.name === asm.editing}
                  tabIndex={s.name === asm.editing ? 0 : -1}
                  data-stage={s.name}
                  onClick={() => pick(s.name)}
                  onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && pick(s.name)}
                >
                  <span className="stage-switcher-name">
                    {i + 1} {s.name}
                    {row !== undefined && (
                      <span className="asm-sub">
                        {row.frame} · {row.pose_text}
                      </span>
                    )}
                  </span>
                  {s.born_here && <span className="tone tone-info">born here</span>}
                </li>
              );
            })}
          </ul>
          <p className="muted small">Every workspace edits this stage. The View chooses what it shows separately.</p>
        </div>
      )}
    </div>
  );
}

// ----------------------------------------------------------- Fly › Flight
// What flies: the whole assembly (assembly.fly) or the stage being edited
// alone (fly.run); the top bar's Fly flies what this says.
export function AssemblyFlight() {
  const { show, problem } = useAssemblyShow();
  const scope = useApp((s) => s.flyScope);
  const setScope = useApp((s) => s.setFlyScope);
  const runFly = useApp((s) => s.runFly);
  const openCommand = useApp((s) => s.openCommand);
  const job = useApp((s) => s.job);
  const engine = useApp((s) => s.state);
  const label = useId();
  if (problem !== null) return <p className="problem">The assembly could not be read (assembly.show): {problem}</p>;
  if (show === null) return <p className="muted">Reading the assembly.</p>;
  const chosen: FlyScope | undefined = show.fly.find((f) => f.id === scope) ?? show.fly[0];
  if (chosen === undefined) return null;
  const running = isJobRunning(job);
  const flyWhy = running ? `a job is running (${job?.name ?? ""})` : flyRefusalOf(engine, chosen.command);
  return (
    <section className="panel-section" aria-label="Flight">
      <div className="asm-grid">
        <span className="asm-label" id={label}>
          What flies
        </span>
        <div role="radiogroup" aria-labelledby={label} className="fly-scopes">
          {show.fly.map((f) => (
            <button key={f.id} type="button" role="radio" aria-checked={f.id === chosen.id} className="fly-scope" data-scope={f.id} onClick={() => setScope(f.id)}>
              <strong>{f.label}</strong>
              <span className="small">{f.sub}</span>
            </button>
          ))}
        </div>
        <HelpTip
          label="what flies"
          text="Whole assembly: assembly.fly. The packet is born from the beam, posed into the world, flown through each stage in its own field and handed across each seam. This stage alone: fly.run on the stage being edited as an ordinary deck, from its own source, ending at its own bounds. The top bar's Fly flies what this says."
          cost={null}
        />
        <span className="asm-label">Births</span>
        <span data-fly-births>{chosen.births}</span>
        <span />
        <span className="asm-label">Seams</span>
        <span>{chosen.seams}</span>
        <span />
        <span className="asm-label">Before flying</span>
        <span data-fly-before>{chosen.before}</span>
        <span />
        <span className="asm-label">Options</span>
        <span>
          <CmdButton command={chosen.command} label="Options…" paletteTarget onClick={() => openCommand(chosen.command)}>
            Options…
          </CmdButton>
        </span>
        <span />
      </div>
      <div className="change-bar fly-bar">
        <span className="change-summary">{running ? `${job?.name ?? "a job"} is running` : "The top bar's Fly does the same: it reads What flies."}</span>
        <span className="spacer" />
        <CmdButton command={chosen.command} label={chosen.fly_label} className="btn-primary" disabledReason={flyWhy} title={chosen.command} onClick={runFly}>
          <IconPlayerPlay size={ICON_SIZE} stroke={ICON_STROKE} /> {chosen.fly_label}
        </CmdButton>
      </div>
    </section>
  );
}

// ---------------------------------------------------------- Ions › Source
// With an assembly loaded, the source edited is the stage being edited's;
// the engine says when that source does not fly in the assembly.
export function SourceStageNote() {
  const asm = useAssembly();
  const { show } = useAssemblyShow();
  if (asm === null) return null;
  const row = show?.stages.find((s) => s.name === asm.editing);
  return (
    <div className="asm-source-note" role="note" data-source-note={asm.editing}>
      <span>
        The source of stage <strong>{asm.editing}</strong>, the stage being edited.
      </span>
      {row?.born_here === true && <span className="tone tone-info">born here</span>}
      {row?.source_note != null && <span className="note-warn small">{row.source_note}</span>}
    </div>
  );
}
