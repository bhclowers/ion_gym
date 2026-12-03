// The Drives workspace's sections (R3_Drives): the electrodes' table, where
// each electrode's DC, RF groups, DC ladder and ladder number are set; the
// RF groups table with Add group and Remove group; the DC ladder cards with
// the ladder builder (R28); and the traveling waves.

import { useId, useMemo, useState, type ReactNode } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { TagSelector, type TagOption } from "../../forms/TagSelector";
import { fieldsOf, labelText, parseText, type FieldModel } from "../../forms/schema";
import { formatNumber, inputNumber, type InputRounding } from "../../format";
import { useInputRounding } from "../../forms/SettingsForm";
import { costLineOf } from "../../state/commands";
import { useApp } from "../../state/context";
import type { NamedItem } from "../../state/deck";
import { useChoices, useDeckValuesMany } from "../../state/queries";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { ImportSummary } from "../ImportPicker";
import { DcBuilder } from "./DcLadders";
import { AddGroupForm, DcLadderCard, RemoveGroupForm, RfGroupTable } from "./DriveCards";
import { TravellingWaves, useWaves } from "./TravellingWaves";

interface DrivesLists {
  groups: string[];
  ladders: string[];
  electrodes: string[];
}

// Every Drives section needs the deck's groups, ladders and electrodes
// (deck.choices); until they are listed, the section says why it is empty.
function WithLists({ children }: { children: (lists: DrivesLists) => ReactNode }) {
  const hasDeck = useApp((s) => s.state?.deck != null);
  const { sources, problem } = useChoices();
  if (!hasDeck) return <p className="muted panel-section">No deck is loaded. Open one in the I/O workspace.</p>;
  if (problem !== null) return <p className="problem panel-section">The deck's groups could not be listed: {problem}</p>;
  if (sources === null) return <p className="muted panel-section">Listing the deck's groups.</p>;
  return (
    <>
      {children({
        groups: sources["drive_groups"]?.values ?? [],
        ladders: sources["dc_groups"]?.values ?? [],
        electrodes: sources["electrodes"]?.values ?? [],
      })}
    </>
  );
}

// An empty section: what it is, why it is empty, and how to start (a button
// of its own, or none when the section's head carries it).
function EmptyState({ title, text, action = null }: { title: string; text: string; action?: ReactNode }) {
  return (
    <div className="empty-state">
      <span className="empty-title">{title}</span>
      <span className="muted">{text}</span>
      {action}
    </div>
  );
}

function RfGroups({ groups, electrodes }: { groups: string[]; electrodes: string[] }) {
  const { waves, problem: wavesProblem } = useWaves();
  const [open, setOpen] = useState<"add" | "remove" | null>(null);
  // Groups a traveling wave owns are edited in its card.
  const owned = new Map<string, string>();
  for (const w of waves ?? []) for (const g of w.groups ?? []) owned.set(g, w.prefix);
  const rows = groups.filter((g) => !owned.has(g));
  const settings = useDeckValuesMany("drive.set_group", rows);
  const members = useDeckValuesMany("drive.set_group_members", rows);
  const key = JSON.stringify([rows.map((g) => [settings[g]?.values, members[g]?.values])]);
  const waveText = (waves ?? [])
    .filter((w) => (w.groups ?? []).some((g) => groups.includes(g)))
    .map((w) => {
      const gs = (w.groups ?? []).filter((g) => groups.includes(g));
      const span = gs.length > 2 ? `${gs[0]}–${gs[gs.length - 1]}` : gs.join(", ");
      return `${span} belong to the traveling wave ${w.prefix}`;
    });
  return (
    <section className="panel-section" aria-label="RF groups">
      <p className="section-note">
        {rows.length} group{rows.length === 1 ? "" : "s"}
        {waveText.length > 0 && ` · ${waveText.join(" · ")}`}
      </p>
      {wavesProblem !== null && <p className="problem">The traveling waves could not be listed ({wavesProblem}); every group is shown here.</p>}
      {groups.length === 0 ? (
        <EmptyState
          title="No RF groups in this deck"
          text="An RF group drives its member electrodes with one waveform on top of their DC."
          action={
            <CmdButton command="drive.add_group" label="Add group" onClick={() => setOpen("add")}>
              Add group
            </CmdButton>
          }
        />
      ) : (
        <RfGroupTable key={key} groups={rows} electrodes={electrodes} settings={settings} members={members} />
      )}
      <ImportSummary />
      <div className="button-row">
        {groups.length > 0 && (
          <CmdButton command="drive.add_group" label="Add group" pressed={open === "add"} onClick={() => setOpen(open === "add" ? null : "add")}>
            Add group
          </CmdButton>
        )}
        {groups.length > 0 && (
          <CmdButton command="drive.remove_group" label="Remove group…" pressed={open === "remove"} onClick={() => setOpen(open === "remove" ? null : "remove")}>
            Remove group…
          </CmdButton>
        )}
      </div>
      {open === "add" && <AddGroupForm />}
      {open === "remove" && <RemoveGroupForm groups={rows} />}
    </section>
  );
}

export function RfGroupsSection() {
  return <WithLists>{({ groups, electrodes }) => <RfGroups groups={groups} electrodes={electrodes} />}</WithLists>;
}

// The DC ladders (board R28): the count and New DC ladder… in the head, as
// Traveling waves has them; the builder inline when open; a card per
// ladder. Build closes the builder and the new ladder's card takes the
// focus.
function DcLadders({ ladders, electrodes }: { ladders: string[]; electrodes: string[] }) {
  const { sources } = useChoices();
  const [builder, setBuilder] = useState<{ open: boolean; serial: number }>({ open: false, serial: 0 });
  const [focus, setFocus] = useState<string | null>(null);
  const noElectrodes = electrodes.length === 0 ? String(sources?.["electrodes"]?.why ?? "") : null;
  return (
    <section className="panel-section" aria-label="DC ladders">
      <div className="section-head">
        <span className="muted small">{`${ladders.length} ladder${ladders.length === 1 ? "" : "s"}`}</span>
        <CmdButton
          command="drive.build_dc_ladder"
          label="New DC ladder"
          pressed={builder.open}
          disabledReason={noElectrodes}
          onClick={() => setBuilder((b) => ({ open: true, serial: b.serial + 1 }))}
        >
          New DC ladder…
        </CmdButton>
      </div>
      {noElectrodes !== null && <p className="muted small">New DC ladder… is unavailable: {noElectrodes}</p>}
      {builder.open && (
        <DcBuilder
          key={builder.serial}
          electrodes={electrodes}
          onClose={() => setBuilder((b) => ({ ...b, open: false }))}
          onBuilt={(name) => {
            setBuilder((b) => ({ ...b, open: false }));
            setFocus(name);
          }}
        />
      )}
      {ladders.length === 0 && !builder.open && (
        <EmptyState
          title="No DC ladders in this deck"
          text="A ladder sets its members’ DC from two end voltages, stepped along the ladder. New DC ladder… picks its electrodes by name or one at a time."
        />
      )}
      {ladders.map((l) => (
        <DcLadderCard key={l} name={l} electrodes={electrodes} focus={focus === l} />
      ))}
    </section>
  );
}

export function DcLaddersSection() {
  return <WithLists>{({ ladders, electrodes }) => <DcLadders ladders={ladders} electrodes={electrodes} />}</WithLists>;
}

export function TravellingWavesSection() {
  return <WithLists>{() => <TravellingWaves />}</WithLists>;
}

// ---------------------------------------------------------------- Electrodes

// One electrode's row as the deck holds it, in form values: its DC
// (drive.set_dc), its RF groups, its DC ladder ("" for none) and its number
// in the ladder (electrode.assign), each read from deck.show.
interface ElectrodeRow {
  dc: string;
  rf: string[];
  ladder: string;
  index: string;
}

// The DC shows at the viewer's decimal places (a ladder member's stepped DC
// is a long decimal); it is sent only when edited, then as typed.
function rowOf(e: NamedItem, round: InputRounding): ElectrodeRow {
  const dc = e.raw["dc"];
  const rf = e.raw["rf_groups"];
  const g = e.raw["dc_group"];
  const i = e.raw["dc_index"];
  return {
    dc: typeof dc === "number" ? String(inputNumber(dc, round)) : "",
    rf: Array.isArray(rf) ? rf.map(String) : [],
    ladder: typeof g === "string" ? g : "",
    index: typeof i === "number" ? String(i) : "",
  };
}

const sameStrings = (a: string[], b: string[]) => a.length === b.length && a.every((x, i) => x === b[i]);

// The fields the table's columns edit, from the two setters' schemas: the
// labels and units are the engine's.
function useElectrodeFields() {
  const setDc = useApp((s) => s.command("drive.set_dc"));
  const assign = useApp((s) => s.command("electrode.assign"));
  return useMemo(() => {
    const dcFields = setDc === undefined ? [] : fieldsOf(setDc.schema);
    const assignFields = assign === undefined ? [] : fieldsOf(assign.schema);
    const pick = (list: FieldModel[], n: string) => list.find((f) => f.name === n) ?? null;
    return {
      name: pick(dcFields, "electrode"),
      dc: pick(dcFields, "volts"),
      rf: pick(assignFields, "rf_groups"),
      ladder: pick(assignFields, "dc_group"),
      index: pick(assignFields, "dc_index"),
      setDc,
      assign,
    };
  }, [setDc, assign]);
}

// The Electrodes tab (R3_Drives): one row per electrode, its DC, its RF
// groups as tags, its DC ladder and its ladder number, each filled from the
// deck. Every change is listed in one change bar; Apply sends, per changed
// electrode, its memberships as one electrode.assign and then its DC as one
// drive.set_dc. Selecting a row's name selects the electrode in the views.
function ElectrodeTable({ electrodes, groups, ladders }: { electrodes: NamedItem[]; groups: string[]; ladders: string[] }) {
  const run = useApp((s) => s.run);
  const selection = useApp((s) => s.selection);
  const select = useApp((s) => s.select);
  const precision = useApp((s) => s.prefs.precision);
  const round = useInputRounding();
  const F = useElectrodeFields();
  const base = useId();
  const [edits, setEdits] = useState<Record<string, Partial<ElectrodeRow>>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);

  const deckRow = (e: NamedItem) => rowOf(e, round);
  const valueOf = (e: NamedItem): ElectrodeRow => ({ ...deckRow(e), ...(edits[e.name] ?? {}) });
  const setCell = (name: string, patch: Partial<ElectrodeRow>) => setEdits((old) => ({ ...old, [name]: { ...(old[name] ?? {}), ...patch } }));
  const dcText = (v: string) => {
    const n = Number(v);
    return v.trim() !== "" && Number.isFinite(n) ? formatNumber(n, precision) : v === "" ? "not set" : v;
  };
  const listText = (l: string[]) => (l.length === 0 ? "none" : l.join(", "));

  // What changed in one row, for the change bar, by the engine's labels.
  const changesOf = (e: NamedItem): string[] => {
    const was = deckRow(e);
    const now = valueOf(e);
    const out: string[] = [];
    const label = (f: FieldModel | null, fallback: string) => (f === null ? fallback : labelText(f));
    if (now.dc.trim() !== was.dc) out.push(`${e.name} ${label(F.dc, "volts")} ${dcText(was.dc)} → ${dcText(now.dc)}${F.dc?.unit ? ` ${F.dc.unit}` : ""}`);
    if (!sameStrings(now.rf, was.rf)) out.push(`${e.name} ${label(F.rf, "rf_groups")} ${listText(was.rf)} → ${listText(now.rf)}`);
    if (now.ladder !== was.ladder) out.push(`${e.name} ${label(F.ladder, "dc_group")} ${was.ladder || "none"} → ${now.ladder || "none"}`);
    if (now.ladder !== "" && now.index.trim() !== was.index) out.push(`${e.name} ${label(F.index, "dc_index")} ${was.index || "none"} → ${now.index.trim() || "none"}`);
    return out;
  };
  const changes = electrodes.flatMap(changesOf);
  const revert = () => {
    setEdits({});
    setErrors({});
  };

  // Per changed electrode: its memberships first (leaving a 'set' ladder
  // frees its DC), then its DC. The engine refuses what the deck cannot take.
  const apply = async () => {
    const errs: Record<string, string> = {};
    const plan: { name: string; args: Record<string, unknown> }[] = [];
    for (const e of electrodes) {
      const was = deckRow(e);
      const now = valueOf(e);
      const assign: Record<string, unknown> = {};
      if (!sameStrings(now.rf, was.rf)) assign["rf_groups"] = now.rf;
      if (now.ladder !== was.ladder) {
        if (now.ladder === "") Object.assign(assign, { clear_dc_group: true, clear_dc_index: true });
        else assign["dc_group"] = now.ladder;
      }
      if (now.ladder !== "" && now.index.trim() !== was.index) {
        if (now.index.trim() === "") assign["clear_dc_index"] = true;
        else if (F.index !== null) {
          const p = parseText(F.index, now.index.trim());
          if ("error" in p) errs[`${e.name}.index`] = p.error;
          else if ("value" in p) assign["dc_index"] = p.value;
        }
      }
      if (Object.keys(assign).length > 0) plan.push({ name: "electrode.assign", args: { name: e.name, ...assign } });
      if (now.dc.trim() !== was.dc && F.dc !== null) {
        const p = parseText(F.dc, now.dc.trim());
        if ("error" in p) errs[`${e.name}.dc`] = now.dc.trim() === "" ? "a value is needed" : p.error;
        else if ("value" in p) plan.push({ name: "drive.set_dc", args: { electrode: e.name, volts: p.value } });
      }
    }
    setErrors(errs);
    if (Object.keys(errs).length > 0) return;
    setBusy(true);
    for (const step of plan) await run(step.name, step.args);
    setBusy(false);
    revert();
  };

  if (F.setDc === undefined || F.assign === undefined) {
    return <p className="problem">{F.setDc === undefined ? "drive.set_dc" : "electrode.assign"} is not in the engine's command registry.</p>;
  }
  const groupOptions: TagOption[] = groups.map((g) => ({ value: g, label: g }));
  // A column's head: the engine's label and its help (the "?" the DC
  // ladders' settings show), with what a change costs.
  const header = (f: FieldModel | null, fallback: string, cost: string | null) =>
    f === null ? (
      <code className="arg-name">{fallback}</code>
    ) : (
      <>
        <ArgLabel f={f} /> <HelpTip label={labelText(f)} text={f.help} cost={cost} />
      </>
    );
  const dcCost = costLineOf(F.setDc);
  const assignCost = costLineOf(F.assign);
  const err = (key: string) =>
    errors[key] !== undefined && (
      <span role="alert" className="field-error small">
        {errors[key]}
      </span>
    );
  return (
    <div className="el-table-wrap">
      <div role="table" aria-label="Electrodes" className="el-table">
        <div role="row" className="el-grid el-head">
          <span role="columnheader">{header(F.name, "electrode", dcCost)}</span>
          <span role="columnheader" className="num">
            {header(F.dc, "volts", dcCost)}
          </span>
          <span role="columnheader">{header(F.rf, "rf_groups", assignCost)}</span>
          <span role="columnheader">{header(F.ladder, "dc_group", assignCost)}</span>
          <span role="columnheader">{header(F.index, "dc_index", assignCost)}</span>
        </div>
        {electrodes.map((e) => {
          const was = deckRow(e);
          const now = valueOf(e);
          const chosen = selection?.kind === "electrode" && selection.name === e.name;
          const id = `${base}-${e.name}`;
          return (
            <div key={e.name} role="row" className={`el-grid el-row${chosen ? " selected" : ""}`} data-electrode={e.name}>
              <span role="rowheader">
                <button type="button" className="el-name" aria-pressed={chosen} title="Select it in the views" onClick={() => select({ kind: "electrode", name: e.name })}>
                  {e.name}
                </button>
              </span>
              <label role="cell" className={`el-cell${now.dc.trim() !== was.dc ? " changed" : ""}`} htmlFor={`${id}-dc`}>
                <span className="sr-only">
                  {e.name} {F.dc === null ? "volts" : labelText(F.dc)}
                </span>
                <input
                  id={`${id}-dc`}
                  name="volts"
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  className="num"
                  data-unit={F.dc?.unit ?? undefined}
                  aria-invalid={errors[`${e.name}.dc`] !== undefined}
                  value={now.dc}
                  onChange={(ev) => setCell(e.name, { dc: ev.target.value })}
                />
                {F.dc?.unit && <span className="unit">{F.dc.unit}</span>}
                {err(`${e.name}.dc`)}
              </label>
              <span role="cell" className={`el-cell${!sameStrings(now.rf, was.rf) ? " changed" : ""}`}>
                <TagSelector
                  label={`${e.name} ${F.rf === null ? "rf_groups" : labelText(F.rf)}`}
                  options={groupOptions}
                  value={now.rf}
                  onChange={(next) => setCell(e.name, { rf: next })}
                  emptyText="none"
                  addLabel="+"
                  disabledWhy={groups.length === 0 && now.rf.length === 0 ? "none" : null}
                />
              </span>
              <label role="cell" className={`el-cell${now.ladder !== was.ladder ? " changed" : ""}`} htmlFor={`${id}-ladder`}>
                <span className="sr-only">
                  {e.name} {F.ladder === null ? "dc_group" : labelText(F.ladder)}
                </span>
                <select id={`${id}-ladder`} name="dc_group" value={now.ladder} onChange={(ev) => setCell(e.name, { ladder: ev.target.value })}>
                  <option value="">none</option>
                  {[...ladders, ...(now.ladder !== "" && !ladders.includes(now.ladder) ? [now.ladder] : [])].map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                </select>
              </label>
              <label role="cell" className={`el-cell${now.ladder !== "" && now.index.trim() !== was.index ? " changed" : ""}`} htmlFor={`${id}-index`}>
                <span className="sr-only">
                  {e.name} {F.index === null ? "dc_index" : labelText(F.index)}
                </span>
                <input
                  id={`${id}-index`}
                  name="dc_index"
                  type="text"
                  inputMode="numeric"
                  autoComplete="off"
                  className="num"
                  disabled={now.ladder === ""}
                  title={now.ladder === "" ? "no DC ladder" : undefined}
                  placeholder={now.ladder === "" ? "—" : undefined}
                  aria-invalid={errors[`${e.name}.index`] !== undefined}
                  value={now.ladder === "" ? "" : now.index}
                  onChange={(ev) => setCell(e.name, { index: ev.target.value })}
                />
                {err(`${e.name}.index`)}
              </label>
            </div>
          );
        })}
      </div>
      <div className="change-bar" data-changes={changes.length}>
        <span role="status" className="change-summary">
          {changes.length === 0 ? "No changes" : `${changes.length} change${changes.length === 1 ? "" : "s"}: ${changes.join("; ")}`}
        </span>
        <span className="spacer" />
        <button type="button" className="btn" aria-disabled={changes.length === 0 || undefined} onClick={() => changes.length > 0 && revert()}>
          Revert
        </button>
        <CmdButton
          command="drive.set_dc"
          label="Apply the electrode changes"
          className="btn-primary"
          disabledReason={busy ? "applying the changes" : changes.length === 0 ? "nothing changed" : null}
          onClick={() => void apply()}
        >
          Apply
        </CmdButton>
      </div>
      {costLineOf(F.setDc) !== null && <p className="pref-note">{costLineOf(F.setDc)}.</p>}
    </div>
  );
}

export function ElectrodesSection() {
  const deck = useApp((s) => s.deck);
  const deckProblem = useApp((s) => s.deckProblem);
  const round = useInputRounding();
  return (
    <WithLists>
      {({ groups, ladders }) =>
        deckProblem !== null ? (
          <p className="problem panel-section">The deck could not be read: {deckProblem}</p>
        ) : deck === null ? (
          <p className="muted panel-section">Reading the deck.</p>
        ) : deck.electrodes === null ? (
          <p className="muted panel-section">The deck data has no electrode list.</p>
        ) : (
          <section className="panel-section" aria-label="Electrodes and their drives">
            <p className="section-note">
              {deck.electrodes.length} electrode{deck.electrodes.length === 1 ? "" : "s"}. Each row is one electrode: its DC voltage, the RF groups it carries, and its DC
              ladder.
            </p>
            <ElectrodeTable key={JSON.stringify(deck.electrodes.map((e) => rowOf(e, round)))} electrodes={deck.electrodes} groups={groups} ladders={ladders} />
          </section>
        )
      }
    </WithLists>
  );
}
