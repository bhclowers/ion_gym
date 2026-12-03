// I/O › Meshes (boards R15_STL_meshes, option A, and R15_STL_after): a
// deck from bare meshes. The drop area and Choose files… (from this
// computer), the table of the files as the mesh upload read them (a file
// not read struck through with the parser's reason), the units line, the
// settings from deck.from_meshes' schema, the engine's sizing readout
// (deck.mesh_sizing: none until a pitch is typed, the engine proposes
// none), then Clear and Make the deck. While the section holds read files
// the View draws their preview (view.mesh_preview); the View's Show ›
// Meshes / Raster at the pitch is MeshShowChoice below. After Make the deck
// opens in Drives › Electrodes with the engine's summary (MadeSummary).
// Nothing here names what the meshes are: only what the files say and what
// the engine measures from them (board R15_STL_meshes, decided f).

import { IconX } from "@tabler/icons-react";
import { useId, useMemo, useRef, useState, type DragEvent } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { FieldControl } from "../../forms/FieldControl";
import { choiceText, fieldOf, fixedUnitOf, labelText, type FieldModel } from "../../forms/schema";
import { useEffectiveMode } from "../../state/appearance";
import { useApp } from "../../state/context";
import {
  MAKE_COMMAND,
  MESH_PREVIEW_DECK,
  PREVIEW_COMMAND,
  SIZING_COMMAND,
  manifestOf,
  rasterWithoutPitchArgs,
  settingsFieldsOf,
  settingsValues,
  unreadRows,
  type MeshSizing,
  type MeshSizingRow,
  type MeshUploadRow,
} from "../../state/meshes";
import { useQuery } from "../../state/queries";
import { viewPalette } from "../../viewport/palette";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";

// The section's own words where the engine gives none (board
// R15_STL_meshes, "Every word": NEW client text).
const DROP_HEAD = "Drop .stl files here, one per electrode";
const DROP_FOOT = "From this computer. A mesh is read in millimeters, in the frame it was exported in.";
const NAMES_NOTE = "Names come from the file names (edit one here). The electrodes start at 0 V: their drives are set in Drives once the deck is made.";
const CLEAR_TITLE = "Empties this form and the preview (the loaded deck is unchanged)";
const MAKE_TITLE = `${MAKE_COMMAND}: builds the deck from these meshes and loads it (one undoable command, no solve)`;

// The answer to a query of the meshes: the engine's result, or its words
// when it refused, or that it is being read.
interface Asked<T> {
  result: T | null;
  problem: string | null;
  reading: boolean;
}

function useMeshQuery<T>(name: string, args: Record<string, unknown> | null, refusalIsAnswer = false): Asked<T> {
  const entry = useQuery(name, args, true, refusalIsAnswer);
  return {
    result: entry?.status === "ok" ? (entry.result as T) : null,
    problem: entry?.status === "error" ? (entry.problem ?? `${name} gave no reason`) : null,
    reading: args !== null && (entry === undefined || entry.status === "loading"),
  };
}

// The arguments the meshes' queries share (settled: as typed once typing
// paused), or null while no mesh is staged.
function useMeshArgs(): Record<string, unknown> | null {
  const text = useApp((s) => (Object.keys(manifestOf(s.meshes.rows)).length === 0 ? "null" : JSON.stringify(s.meshArgs())));
  return useMemo(() => JSON.parse(text) as Record<string, unknown> | null, [text]);
}

// The settings as typed: their arguments and each field that does not
// parse (read as text, so a render sees one value per change).
function useTypedSettings(): { args: Record<string, unknown>; errors: Record<string, string> } {
  const text = useApp((s) => JSON.stringify(s.meshSettings(true)));
  return useMemo(() => JSON.parse(text) as { args: Record<string, unknown>; errors: Record<string, string> }, [text]);
}

// deck.mesh_sizing of the meshes and settings as they stand.
export function useMeshSizing(): Asked<MeshSizing> {
  return useMeshQuery<MeshSizing>(SIZING_COMMAND, useMeshArgs());
}

// ---------------------------------------------------------------- drop

function DropArea() {
  const add = useApp((s) => s.addMeshFiles);
  const reading = useApp((s) => s.meshes.reading);
  const empty = useApp((s) => s.meshes.rows.length === 0);
  const input = useRef<HTMLInputElement>(null);
  const inputId = useId();
  const [over, setOver] = useState(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const files = Array.from(e.dataTransfer?.files ?? []);
    if (files.length > 0) void add(files);
  };
  return (
    <div
      className={`mesh-drop${empty ? " mesh-drop-empty" : ""}${over ? " mesh-drop-over" : ""}`}
      aria-busy={reading || undefined}
      data-mesh-drop={reading ? "reading" : empty ? "empty" : "held"}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
    >
      <span className="mesh-drop-head">{DROP_HEAD}</span>
      <span className="muted small">or</span>
      <label htmlFor={inputId} className="sr-only">
        Mesh files
      </label>
      <input
        id={inputId}
        ref={input}
        type="file"
        multiple
        accept=".stl"
        className="sr-only"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          if (files.length > 0) void add(files);
        }}
      />
      <CmdButton action="mesh-choose" label="Choose files…" className="btn-cmd" disabledReason={reading ? "reading the files" : null} onClick={() => input.current?.click()}>
        Choose files…
      </CmdButton>
      <span className="muted small mesh-drop-foot">{reading ? "Reading the files (upload)…" : DROP_FOOT}</span>
    </div>
  );
}

// ---------------------------------------------------------------- table

interface Swatch {
  color: string | null;
  dashed: boolean;
}

// Each mesh's color in the View's preview, by electrode name: the engine's
// mesh dimension, as the legend draws it (none while the preview is not
// drawn).
function useSwatches(): (name: string) => Swatch | null {
  const scene = useApp((s) => (s.viewScene?.deck === MESH_PREVIEW_DECK ? s.viewScene.scene : null));
  const theme = useApp((s) => s.prefs.theme);
  const mode = useEffectiveMode(theme);
  const palette = useMemo(() => (scene === null ? null : viewPalette(scene, mode, null)), [scene, mode]);
  return (name) => {
    const g = palette?.dimension?.groups.find((x) => x.key === name);
    return g === undefined || palette === null ? null : { color: palette.group(g), dashed: g.dash_px !== null };
  };
}

function SwatchBox({ swatch }: { swatch: Swatch | null }) {
  if (swatch === null || swatch.color === null) return <span className="mesh-swatch" aria-hidden="true" />;
  return <span className="mesh-swatch" aria-hidden="true" style={{ borderColor: swatch.color, borderStyle: swatch.dashed ? "dashed" : "solid" }} />;
}

function NameInput({ file, engineName }: { file: string; engineName: string | null }) {
  const typed = useApp((s) => s.meshes.names[file]);
  const setName = useApp((s) => s.setMeshName);
  return (
    <input
      className="mesh-name"
      aria-label={`Electrode of ${file}`}
      value={typed ?? engineName ?? ""}
      placeholder={engineName ?? undefined}
      onChange={(e) => setName(file, e.target.value)}
    />
  );
}

function MeshTable({ rows, sized }: { rows: MeshUploadRow[]; sized: MeshSizingRow[] | null }) {
  const swatchOf = useSwatches();
  // the engine's order (the sorted names: the electrodes' order) once it
  // has sized them, the drop's before; a file not read after them
  const read = rows.filter((r) => r.staged);
  const ordered = sized !== null ? [...sized.map((m) => read.find((r) => r.file === m.file)).filter((r): r is MeshUploadRow => r !== undefined), ...read.filter((r) => !sized.some((m) => m.file === r.file))] : read;
  const sizedOf = (file: string) => sized?.find((m) => m.file === file) ?? null;
  return (
    <table className="mesh-table" aria-label="Meshes">
      <thead>
        <tr>
          <th aria-label="Color" />
          <th scope="col">Electrode</th>
          <th scope="col">File</th>
          <th scope="col" className="num">
            Faces
          </th>
          <th scope="col" className="num">
            Extent (mm)
          </th>
          <th aria-label="Remove" />
        </tr>
      </thead>
      <tbody>
        {ordered.map((r) => {
          const m = sizedOf(r.file);
          return (
            <tr key={r.file} data-mesh={r.file}>
              <td>
                <SwatchBox swatch={m === null ? null : swatchOf(m.name)} />
              </td>
              <td>
                <NameInput file={r.file} engineName={m?.name ?? null} />
              </td>
              <td className="mono small">{r.file}</td>
              <td className="num">{(m?.faces ?? r.faces)?.toLocaleString("en-US") ?? "–"}</td>
              <td className="num">{m?.extent_text ?? "–"}</td>
              <td>
                <RemoveButton file={r.file} />
              </td>
            </tr>
          );
        })}
        {unreadRows(rows).map((r) => (
          <tr key={r.file} className="mesh-unread" data-mesh={r.file} data-unread>
            <td>
              <SwatchBox swatch={null} />
            </td>
            <td>
              <s>{r.file}</s>
            </td>
            <td className="mono small">{r.file}</td>
            <td className="num">–</td>
            <td className="mesh-reason">not read: {r.reason ?? "the upload gave no reason"}</td>
            <td>
              <RemoveButton file={r.file} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// One file out of the table (the tag selector's remove button: one
// component per pattern, charter 2a).
function RemoveButton({ file }: { file: string }) {
  const remove = useApp((s) => s.removeMeshFile);
  return (
    <button type="button" className="tag-remove" aria-label={`Remove ${file}`} title={`Remove ${file} from the meshes`} onClick={() => remove(file)}>
      <IconX aria-hidden="true" />
    </button>
  );
}

// ---------------------------------------------------------------- settings

function SettingField({ f, value, error, onChange, shown, emptyText }: { f: FieldModel; value: string; error: string | null; onChange: (v: string) => void; shown?: string; emptyText: string | null }) {
  const id = useId();
  return (
    <>
      <label htmlFor={id}>
        <ArgLabel f={f} />
      </label>
      <div className="grid-field">
        <span className="grid-input">
          <FieldControl
            f={f}
            id={id}
            value={shown ?? value}
            onChange={(v) => onChange(typeof v === "string" ? v : String(v))}
            choice={{ values: [] }}
            mode="form"
            invalid={error !== null}
            empty={emptyText ?? (f.kind === "enum" && f.hasDefault ? `default: ${choiceText(f, f.defaultValue)}` : undefined)}
          />
          {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
        </span>
        {error !== null && (
          <span className="field-error small" role="alert">
            {error}
          </span>
        )}
        {/* the 2-D route's assumption is stated where the choice is made
            (charter 1d) */}
        {f.kind === "enum" && f.help !== null && (
          <span className="muted small" data-help={f.name}>
            {f.help}
          </span>
        )}
      </div>
      {f.kind === "enum" ? <span /> : <HelpTip label={labelText(f)} text={f.help} cost={null} />}
    </>
  );
}

function Settings({ sizing }: { sizing: MeshSizing | null }) {
  const info = useApp((s) => s.command(MAKE_COMMAND));
  // what an empty field means, in the engine's words: deck.from_meshes',
  // else the sizing query's for the same argument (an empty pitch: no cost)
  const sizingInfo = useApp((s) => s.command(SIZING_COMMAND));
  const typed = useApp((s) => s.meshes.form);
  const setForm = useApp((s) => s.setMeshForm);
  const errors = useTypedSettings().errors;
  const fields = useMemo(() => settingsFieldsOf(info), [info]);
  if (info === undefined) return <p className="problem">{MAKE_COMMAND} is not in the engine's command registry.</p>;
  const emptyOf = (f: FieldModel): string | null => {
    const p = sizingInfo?.schema.properties[f.name];
    return f.emptyLabel ?? (p !== undefined ? fieldOf(f.name, p, false).emptyLabel : null);
  };
  const values = settingsValues(fields, typed);
  return (
    <div className="grid-form mesh-form" role="group" aria-label="Deck settings">
      {fields.map((f) => (
        <SettingField
          key={f.name}
          f={f}
          value={String(values[f.name] ?? "")}
          // the deck name the engine would give, until one is typed
          shown={f.name === "name" && typed["name"] === undefined ? (sizing?.deck_name ?? "") : undefined}
          error={errors[f.name] ?? null}
          emptyText={emptyOf(f)}
          onChange={(v) => setForm({ [f.name]: v })}
        />
      ))}
    </div>
  );
}

function SizingReadout({ asked }: { asked: Asked<MeshSizing> }) {
  const s = asked.result;
  if (s === null) {
    return (
      <div className="readout-box mesh-sizing" data-readout={SIZING_COMMAND} data-sizing={asked.problem !== null ? "refused" : "reading"}>
        {asked.problem !== null ? <p className="field-error small">{asked.problem}</p> : <p className="muted small">{SIZING_COMMAND}: reading the meshes…</p>}
      </div>
    );
  }
  const ranged = s.cost?.est_range_s != null;
  return (
    <>
      <dl className="readout readout-box mesh-sizing" data-readout={SIZING_COMMAND} data-sizing={s.pitch_mm === null ? "no-pitch" : "sized"} aria-busy={asked.reading || undefined}>
        {s.rows.map((r) => (
          <div key={r.key} className={`readout-row${ranged && r.key === "est" ? " warn" : ""}`} data-row={r.key}>
            <dt>{r.label}</dt>
            <dd>{r.text}</dd>
          </div>
        ))}
      </dl>
      {s.warnings.map((w) => (
        <p key={w} className="tone tone-warn mesh-warning" role="note">
          {w}
        </p>
      ))}
      {/* information in the engine's tone (cost advice, not a warning) */}
      {s.notes.map((n) => (
        <p key={n.text} className={`tone tone-${n.tone} mesh-note`} role="note">
          {n.text}
        </p>
      ))}
    </>
  );
}

// ---------------------------------------------------------------- bar

interface Bar {
  text: string;
  bad: boolean;
  makeWhy: string | null;
}

function barOf(o: {
  rows: MeshUploadRow[];
  reading: boolean;
  making: boolean;
  made: boolean;
  refused: boolean;
  settingsError: string | null;
  pitch: boolean;
  settled: boolean;
  sizing: Asked<MeshSizing>;
}): Bar {
  const unread = unreadRows(o.rows).length;
  if (o.rows.length === 0) return { text: o.reading ? "Reading the files…" : "No meshes", bad: false, makeWhy: o.reading ? "reading the files" : "drop the meshes first" };
  if (o.reading) return { text: "Reading the files…", bad: false, makeWhy: "reading the files" };
  if (unread > 0) {
    return { text: `${unread} of ${o.rows.length} files ${unread === 1 ? "is" : "are"} not an STL: remove ${unread === 1 ? "it" : "them"} (×), or drop a good one under the same name`, bad: true, makeWhy: "every file must read as an STL first" };
  }
  if (o.made) return { text: "The deck is loaded", bad: false, makeWhy: "made: Undo or Clear to start again" };
  if (o.making) return { text: `${MAKE_COMMAND}: making the deck…`, bad: false, makeWhy: "making the deck" };
  const s = o.sizing.result;
  const text = s?.text ?? o.sizing.problem ?? `${SIZING_COMMAND}: reading the meshes…`;
  if (o.refused) return { text: `Refused: ${MAKE_COMMAND}'s reason is above`, bad: true, makeWhy: "refused with these settings: the reason is above" };
  if (o.settingsError !== null) return { text, bad: false, makeWhy: o.settingsError };
  if (!o.pitch) return { text, bad: false, makeWhy: "set a pitch first" };
  if (o.sizing.problem !== null && o.settled) return { text, bad: true, makeWhy: o.sizing.problem };
  if (s === null || !o.settled || o.sizing.reading || s.pitch_mm === null) return { text, bad: false, makeWhy: "the cost is not stated yet" };
  return { text, bad: false, makeWhy: null };
}

// ---------------------------------------------------------------- section

export function MeshesSection() {
  const draft = useApp((s) => s.meshes);
  const clear = useApp((s) => s.clearMeshes);
  const make = useApp((s) => s.makeDeckFromMeshes);
  const made = useApp((s) => s.meshesMadeHere());
  const summary = useApp((s) => s.meshesMade?.summary ?? null);
  const info = useApp((s) => s.command(MAKE_COMMAND));
  const typedErrors = useTypedSettings();
  const typedKey = useApp((s) => JSON.stringify(s.meshMakeArgs()));
  // the queries are asked with the settings as they stood once typing
  // paused; Make waits for them to be those typed
  const settled = useApp((s) => {
    const m = s.meshes;
    return JSON.stringify(m.settled) === JSON.stringify({ names: m.names, form: m.form });
  });
  const sizing = useMeshSizing();
  const fields = useMemo(() => settingsFieldsOf(info), [info]);
  const firstError = Object.entries(typedErrors.errors)[0];
  const errorField = firstError === undefined ? null : fields.find((f) => f.name === firstError[0]);
  const refused = draft.refusal !== null && draft.refusal.args === typedKey;
  const bar = barOf({
    rows: draft.rows,
    reading: draft.reading,
    making: draft.making,
    made,
    refused,
    settingsError: firstError === undefined ? null : `${errorField !== undefined && errorField !== null ? labelText(errorField) : firstError[0]}: ${firstError[1]}`,
    pitch: typedErrors.args["pitch_mm"] !== undefined,
    settled,
    sizing,
  });
  const any = draft.rows.length > 0;
  const allRead = any && unreadRows(draft.rows).length === 0;
  return (
    <section className="panel-section meshes-section" aria-label="A deck from meshes">
      <DropArea />
      {draft.problem !== null && (
        <p className="field-error small" role="alert" data-mesh-problem>
          {draft.problem}
        </p>
      )}
      {draft.replaced.length > 0 && (
        <p className="muted small" role="status" data-mesh-replaced>
          Dropped again, so each replaces the row of its name: {draft.replaced.join(", ")}
        </p>
      )}
      {any && (
        <div className="mesh-held">
          <MeshTable rows={draft.rows} sized={sizing.result?.meshes ?? null} />
          {sizing.result !== null && <p className="muted small" data-units-line>{sizing.result.units_line}</p>}
          <p className="muted small">{NAMES_NOTE}</p>
        </div>
      )}
      {allRead && (
        <div className="mesh-settings">
          <Settings sizing={sizing.result} />
          <SizingReadout asked={sizing} />
        </div>
      )}
      {refused && draft.refusal !== null && (
        <p className="tone tone-err mesh-refusal" role="alert" data-mesh-refusal>
          {draft.refusal.message}
        </p>
      )}
      {made && summary !== null && (
        <p className="tone tone-ok mesh-made" role="status" data-mesh-made>
          {summary}
        </p>
      )}
      <div className="change-bar">
        <span className={`change-summary${bar.bad ? " field-error" : ""}`} data-mesh-bar>
          {bar.text}
        </span>
        <span className="spacer" />
        <CmdButton action="mesh-clear" label="Clear" title={CLEAR_TITLE} disabledReason={any || draft.problem !== null ? null : "nothing to clear"} onClick={clear}>
          Clear
        </CmdButton>
        <CmdButton command={MAKE_COMMAND} label={made ? "Made" : "Make the deck"} className="btn-primary" title={MAKE_TITLE} disabledReason={bar.makeWhy} onClick={() => void make()}>
          {made ? "Made" : "Make the deck"}
        </CmdButton>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- the View

// The View's Show while it draws the meshes' preview: view.mesh_preview's
// show, its label and choices the engine's; the raster off until a pitch
// is set, with the engine's reason (its refusal of a raster without one).
export function MeshShowChoice() {
  const info = useApp((s) => s.command(PREVIEW_COMMAND));
  const show = useApp((s) => s.meshes.show);
  const setShow = useApp((s) => s.setMeshShow);
  const args = useMeshArgs();
  const noPitch = args !== null && args["pitch_mm"] === undefined;
  // asked for its refusal: the reason is the answer, not a warning
  const refusal = useMeshQuery<unknown>(PREVIEW_COMMAND, noPitch && args !== null ? rasterWithoutPitchArgs(args) : null, true);
  const labelId = useId();
  const prop = info?.schema.properties["show"];
  if (prop === undefined) return null;
  const f = fieldOf("show", prop, false);
  const why = (choice: unknown) => {
    if (choice === "meshes" || !noPitch) return null;
    return refusal.problem ?? (refusal.reading ? `${PREVIEW_COMMAND}: asking why the raster is off…` : `${PREVIEW_COMMAND} drew a raster with no pitch`);
  };
  // the raster chosen, then the pitch emptied: the meshes are drawn
  const current = noPitch ? "meshes" : show;
  return (
    <span className="mesh-show" role="radiogroup" aria-labelledby={labelId} data-mesh-show={current}>
      <span id={labelId} className="sr-only">
        {labelText(f)}
      </span>
      {f.options.map((o) => {
        const reason = why(o);
        return (
          <button
            key={String(o)}
            type="button"
            role="radio"
            aria-checked={current === o}
            aria-disabled={reason !== null || undefined}
            title={reason ?? undefined}
            className="btn view-chip-btn"
            data-show={String(o)}
            onClick={() => {
              if (reason === null && typeof o === "string") setShow(o);
            }}
          >
            {choiceText(f, o)}
          </button>
        );
      })}
    </span>
  );
}

// ---------------------------------------------------------------- Drives

// The top of Drives › Electrodes after Make: the engine's summary of the
// deck made, until the next edit (board R15_STL_after, decided a), and the
// order its electrodes take (board R15_STL_after: client text).
export function MadeSummary() {
  const made = useApp((s) => (s.meshesMadeNow() ? s.meshesMade : null));
  if (made === null || made.summary === null) return null;
  return (
    <div className="tone tone-ok mesh-made panel-section" role="status" data-made-summary>
      <p className="small">{made.summary}</p>
      <p className="small">Electrodes are numbered in name order (the order of the field's bases). RF groups and DC ladders are made in their own tabs, as on any deck.</p>
    </div>
  );
}
