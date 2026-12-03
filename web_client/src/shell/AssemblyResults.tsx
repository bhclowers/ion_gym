// The assembly's result tabs. Handoff (board R6_Assemblies): the last
// assembly flight per stage (entered, handed on, detected, lost by reason),
// the seams measured before it, and the conventions every count follows;
// stale, and saying which stage changed, once a stage or the beam changes.
// Beam (board R7_Beam B6): the packet's phase space per transverse plane
// with the declared ellipse (assembly.beam_phase), opened by Fit to packet
// and by Apply. Every number and word is the engine's.

import { useMemo, useState } from "react";
import { saveCsv } from "../plot/PlotData";
import { FigureView, type FigureDict } from "../plot/FigureView";
import { useApp } from "../state/context";
import { toneClass, useAssembly, useAssemblyShow, type Handoff } from "../state/assembly";
import { outgoing } from "../state/beam";
import { useQuery } from "../state/queries";
import { useEffectiveMode } from "../state/appearance";
import { dataColorsFor, paletteOf } from "../theme/palettes";
import { useBeam } from "./panels/BeamObjects";
import { CmdButton } from "./CmdButton";

const NONE = "—";

function cell(v: number | null | undefined): string {
  return v === null || v === undefined ? NONE : String(v);
}

// Both tables as CSV, with the assembly, the run, the seed and the
// conventions in its header lines.
function handoffCsv(name: string, h: Handoff): string {
  const q = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const lines = [`# assembly: ${name}`, `# run: ${h.name}`, `# ions: ${h.n}`, `# seed: ${h.seed}`, ...h.conventions.map((c) => `# ${c}`)];
  lines.push(["Stage", "Span (world), gas", ...h.columns.map((c) => c.label)].map(q).join(","));
  for (const r of h.stages) lines.push([r.label, r.span, ...h.columns.map((c) => cell(r.values[c.key]))].map(q).join(","));
  lines.push("");
  lines.push(["Seam", "Plane (world)", "Worst-case |E|", "DC part", "Limit", "Verdict"].map(q).join(","));
  for (const s of h.seams) lines.push([s.label, s.plane, s.e_text ?? NONE, s.dc_text ?? NONE, s.tol_text ?? NONE, s.verdict_label ?? NONE].map(q).join(","));
  return lines.join("\n") + "\n";
}

// The last assembly.fly the engine refused or that failed, in its words, at
// the top of the tab: above the empty text, or above the flight still held
// (a refusal changes nothing, so that flight is drawn as the engine states
// it, current or stale with its reason).
function FlyRefusal({ refusal }: { refusal: { message: string } | null }) {
  if (refusal === null) return null;
  return (
    <div className="result-refusal" role="alert">
      <pre className="error-message">{refusal.message}</pre>
    </div>
  );
}

export function HandoffTab() {
  const asm = useAssembly();
  const { show, problem } = useAssemblyShow();
  const job = useApp((s) => s.job);
  const refusal = useApp((s) => s.results.handoff?.refusal ?? null);
  if (asm === null) return <p className="pane-empty">No assembly loaded.</p>;
  if (problem !== null) return <p className="problem">The assembly could not be read (assembly.show): {problem}</p>;
  if (show === null) return <p className="muted">Reading the assembly.</p>;
  const h = show.handoff;
  const flying = job?.name === "assembly.fly" && job.status === "running";
  if (h === null) {
    return (
      <section className="result" aria-label="Handoff">
        <FlyRefusal refusal={refusal} />
        <p className="pane-empty" data-handoff="empty">
          {flying ? "Flying: the handoff fills when the flight ends." : "No assembly flight yet. Fly the whole assembly (Fly › Flight) and the per-stage counts and seams land here."}
        </p>
      </section>
    );
  }
  const live = h.seams.some((s) => s.verdict === "live");
  return (
    <section className="result handoff" aria-label="Handoff" data-handoff={h.stale ? "stale" : "current"}>
      <FlyRefusal refusal={refusal} />
      <div className="result-actions handoff-head">
        <h2 className="result-title">Handoff · {show.name}</h2>
        <span className="muted small">
          run “{h.name}” · {h.n} ions · seed {h.seed} · {h.seams.length === 0 ? "no seam" : live ? "seam live" : "seam dead"}
        </span>
        <span className={toneClass(h.stale ? "warn" : "ok")} data-chip="handoff">
          {h.stale ? "STALE" : "assembly.fly"}
        </span>
        <CmdButton action="export-handoff" label="Export CSV" title="Both tables, with the assembly, run, seed and conventions in the header" onClick={() => saveCsv(handoffCsv(show.name, h), `${show.name.replace(/[^\w.-]+/g, "_").slice(0, 60)}_handoff.csv`)}>
          Export CSV
        </CmdButton>
      </div>
      {h.stale && h.reason !== null && (
        <div role="status" className="handoff-stale">
          {h.reason}
        </div>
      )}
      <p className="small">{h.births}</p>
      <table className="data-table" aria-label="Stages">
        <caption>Stages</caption>
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col">Span (world), gas</th>
            {h.columns.map((c) => (
              <th key={c.key} scope="col" className="num">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {h.stages.map((r) => (
            <tr key={r.stage} data-stage={r.stage}>
              <th scope="row">{r.label}</th>
              <td>{r.span}</td>
              {h.columns.map((c) => (
                <td key={c.key} className="num" data-col={c.key}>
                  {cell(r.values[c.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {h.lost_at_birth > 0 && <p className="small">Lost at birth (born in metal or outside the domain): {h.lost_at_birth}</p>}
      <p className="handoff-trans" data-transmitted>
        {h.transmitted}
      </p>
      <table className="data-table" aria-label="Seams">
        <caption>Seams (assembly.seams, measured before the flight)</caption>
        <thead>
          <tr>
            <th scope="col">Seam</th>
            <th scope="col">Plane (world)</th>
            <th scope="col" className="num">
              Worst-case |E|
            </th>
            <th scope="col" className="num">
              DC part
            </th>
            <th scope="col" className="num">
              Limit
            </th>
            <th scope="col">Verdict</th>
          </tr>
        </thead>
        <tbody>
          {h.seams.map((s) => (
            <tr key={s.index}>
              <th scope="row">{s.label}</th>
              <td>{s.plane}</td>
              <td className="num">{s.e_text ?? NONE}</td>
              <td className="num">{s.dc_text ?? NONE}</td>
              <td className="num">{s.tol_text ?? NONE}</td>
              <td>
                <span className={toneClass(s.tone)}>{s.verdict_label ?? NONE}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="small">
        <strong>Conventions, as physics.staged_flight states them</strong>
        <ul>
          {h.conventions.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      </div>
    </section>
  );
}

interface PhasePlane {
  plane: string;
  figure: FigureDict;
  caption: string;
  table: { columns: string[]; rows: number[][] };
}

interface Phase {
  axis: string;
  planes: PhasePlane[];
  subtitle: string;
  legend: { label: string; color: string; kind: string }[];
}

export function BeamTab() {
  const asm = useAssembly();
  const { beam } = useBeam();
  const draft = useApp((s) => s.beamDraft);
  const palette = useApp((s) => s.prefs.palette);
  const mode = useEffectiveMode(useApp((s) => s.prefs.theme));
  const [asTable, setAsTable] = useState(false);
  const scheme = paletteOf(palette).scheme;
  // a light data color is shown as the same token's value in the mode in
  // effect (dark, Electric Bugaloo; none swaps in light)
  const shown = (c: string) => dataColorsFor(mode).get(c) ?? c;
  const args = useMemo(() => {
    if (asm === null || beam === null) return null;
    if (draft === null) return { scheme };
    return { form: outgoing(beam.tables, draft.form), fitted: draft.fitted !== null, scheme };
  }, [asm, beam, draft, scheme]);
  const entry = useQuery("assembly.beam_phase", args);
  if (asm === null) return <p className="pane-empty">No assembly is loaded, so there is no beam to show.</p>;
  const phase = entry?.status === "ok" ? (entry.result as Phase) : null;
  return (
    <section className="result beam-phase" aria-label="Beam" aria-busy={entry?.status === "loading" || undefined}>
      <div className="result-actions">
        <h2 className="result-title">Phase space of the packet, per transverse plane</h2>
        {phase !== null && <span className="muted small">{phase.subtitle}</span>}
        <span className="spacer" />
        <CmdButton action="table-view" label="Table" pressed={asTable} disabledReason={phase === null ? "no phase space to list" : null} onClick={() => setAsTable(!asTable)}>
          Table
        </CmdButton>
      </div>
      {entry?.status === "error" && (
        <p className="pane-empty" role="status" data-phase="none">
          {(entry.problem ?? "").replace(/^assembly\.beam_phase: /, "")}
        </p>
      )}
      {entry === undefined || (entry.status === "loading" && phase === null) ? <p className="muted">Drawing the phase space.</p> : null}
      {phase !== null && (
        <>
          <div className="phase-figs">
            {phase.planes.map((p) => (
              <figure key={p.plane} className="phase-fig" data-plane={p.plane}>
                <figcaption>{p.caption}</figcaption>
                {asTable ? <PhaseTable plane={p} /> : <FigureView figure={p.figure} label={`Phase space ${p.plane} against ${p.plane}′`} />}
              </figure>
            ))}
          </div>
          <div className="phase-legend">
            {phase.legend.map((l) => (
              <span key={l.kind} className="phase-key" data-key={l.kind}>
                <span aria-hidden="true" className={`phase-swatch phase-swatch-${l.kind}`} style={{ color: shown(l.color) }} />
                {l.label}
              </span>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

function PhaseTable({ plane }: { plane: PhasePlane }) {
  return (
    <div className="phase-table">
      <table className="data-table" aria-label={`Phase space ${plane.plane}`}>
        <thead>
          <tr>
            {plane.table.columns.map((c) => (
              <th key={c} scope="col" className="num">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {plane.table.rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j} className="num">
                  {v.toPrecision(5)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
