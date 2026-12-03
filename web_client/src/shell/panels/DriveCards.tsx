// The Drives workspace's group editors.
//
// RF groups: one compact table, a row per group: its waveform, amplitude,
// frequency, phase and offset (drive.set_group, filled from the deck), its
// members as tags with an add box (drive.set_group_members), and, closed by
// default, its square and table settings. Every change in the table is
// listed in one change bar; Apply sends, per group, the changed settings as
// one command and the members as another. Groups a traveling wave owns are
// edited in its card, not here. Add group and Remove group sit under the
// table.
//
// DC ladders: a card per ladder: its settings (drive.set_dc_group) and its
// members in ladder order as numbered tags with Add by name
// (drive.set_dc_members), numbered by the number in their names or by z
// (drive.autonumber_dc).

import { ArgLabel } from "../../forms/ArgLabel";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { FieldControl } from "../../forms/FieldControl";
import { SettingsForm, parseSetting, sameForm, settingValueOf, useInputRounding } from "../../forms/SettingsForm";
import { TagSelector, type TagOption } from "../../forms/TagSelector";
import { labelText, fieldStep, fixedUnitOf, choiceState, fieldsOf, fixLine, listProblem, parseText, type FieldModel, type FormValue } from "../../forms/schema";
import { formatInStep, type DisplayStep } from "../../format";
import { costLineOf } from "../../state/commands";
import { useApp } from "../../state/context";
import type { DeckView } from "../../state/deck";
import { useChoices, useDeckValues, type DeckValues } from "../../state/queries";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { LadderAddByName } from "./DcLadders";

function listOf(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function sameList(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

function sameSet(a: string[], b: string[]): boolean {
  return sameList([...a].sort(), [...b].sort());
}

// ---------------------------------------------------------------- RF groups

// The table's columns, as on the board, and the settings under each row's
// disclosure; their names are the engine's labels.
const RF_COLUMNS = ["waveform", "amplitude_v", "frequency_hz", "phase_deg", "offset_v"] as const;
const RF_MORE = ["duty", "interp", "table_t_us", "table_v"] as const;

interface RfTableProps {
  groups: string[];
  electrodes: string[];
  settings: Record<string, DeckValues>;
  members: Record<string, DeckValues>;
}

// What one cell reads: its field, its group's deck value as a form value,
// and the edit, if any.
function useRfFields(): FieldModel[] {
  const info = useApp((s) => s.command("drive.set_group"));
  return useMemo(() => (info === undefined ? [] : fieldsOf(info.schema).filter((f) => f.name !== "name")), [info]);
}

// A value as the change bar reads it: in the step its field shows (the one
// chosen from the deck's value) for a field with a display form, else as
// typed with the field's unit.
function formatValue(f: FieldModel, v: FormValue, step: DisplayStep | null, precision: number): string {
  if (typeof v !== "string") return JSON.stringify(v);
  if (f.kind === "enum") return v === "" ? "not set" : String(f.options[Number(v)]);
  if (v === "") return "not set";
  const n = Number(v);
  if (step !== null && Number.isFinite(n)) return formatInStep(n, step, precision);
  return f.unit !== null ? `${v} ${f.unit}` : v;
}

export function RfGroupTable({ groups, electrodes, settings, members }: RfTableProps) {
  const run = useApp((s) => s.run);
  const precision = useApp((s) => s.prefs.precision);
  const info = useApp((s) => s.command("drive.set_group"));
  const { sources, problem } = useChoices();
  const fields = useRfFields();
  const base = useId();
  const [edits, setEdits] = useState<Record<string, Record<string, FormValue>>>({});
  const [memberEdits, setMemberEdits] = useState<Record<string, string[]>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const byName = (n: string) => fields.find((f) => f.name === n);

  const round = useInputRounding();
  const deckValue = (g: string, f: FieldModel) => settings[g]?.values?.[f.name];
  const baseOf = (g: string, f: FieldModel) => settingValueOf(f, deckValue(g, f), round);
  const valueOf = (g: string, f: FieldModel) => edits[g]?.[f.name] ?? baseOf(g, f);
  const membersOf = (g: string) => listOf(members[g]?.values?.["electrodes"]);
  const changedFields = (g: string) => fields.filter((f) => edits[g]?.[f.name] !== undefined && !sameForm(edits[g]?.[f.name], baseOf(g, f)));
  const membersChanged = (g: string) => memberEdits[g] !== undefined && !sameSet(memberEdits[g] as string[], membersOf(g));
  const changes = groups.flatMap((g) => [
    ...changedFields(g).map((f) => {
      const step = fieldStep(f, deckValue(g, f));
      return `${g} ${labelText(f)} ${formatValue(f, baseOf(g, f), step, precision)} → ${formatValue(f, valueOf(g, f), step, precision)}`;
    }),
    ...(membersChanged(g) ? [`${g} members`] : []),
  ]);
  // A comma list (table times, table volts) that does not parse is refused
  // in its cell as it is typed, and Apply waits for it.
  const live: Record<string, string> = {};
  for (const g of groups) {
    for (const f of changedFields(g)) {
      const p = listProblem(f, valueOf(g, f));
      if (p !== null) live[`${g}.${f.name}`] = p;
    }
  }
  const toFix = fixLine(live);

  const setCell = (g: string, n: string, v: FormValue) => setEdits((old) => ({ ...old, [g]: { ...(old[g] ?? {}), [n]: v } }));
  const revert = () => {
    setEdits({});
    setMemberEdits({});
    setErrors({});
  };

  // Each changed group: its settings as one command, its members as another.
  const apply = async () => {
    const errs: Record<string, string> = {};
    const plan: { name: string; args: Record<string, unknown> }[] = [];
    for (const g of groups) {
      const changed = changedFields(g);
      if (changed.length > 0) {
        const args: Record<string, unknown> = { name: g };
        for (const f of changed) {
          const p = parseSetting(f, valueOf(g, f), deckValue(g, f), baseOf(g, f));
          if ("error" in p) errs[`${g}.${f.name}`] = p.error;
          else args[f.name] = p.value;
        }
        plan.push({ name: "drive.set_group", args });
      }
      if (membersChanged(g)) {
        const chosen = memberEdits[g] as string[];
        // Members go in the deck's electrode order; one the deck no longer lists stays last.
        const ordered = [...electrodes.filter((e) => chosen.includes(e)), ...chosen.filter((e) => !electrodes.includes(e))];
        plan.push({ name: "drive.set_group_members", args: { name: g, electrodes: ordered } });
      }
    }
    setErrors(errs);
    if (Object.keys(errs).length > 0) return;
    setBusy(true);
    for (const step of plan) await run(step.name, step.args);
    setBusy(false);
    revert();
  };

  const cell = (g: string, f: FieldModel, label: string) => {
    const id = `${base}-${g}-${f.name}`;
    const changed = changedFields(g).includes(f);
    const err = live[`${g}.${f.name}`] ?? errors[`${g}.${f.name}`];
    return (
      <label key={f.name} role="cell" htmlFor={id} className={`rf-cell${changed ? " changed" : ""}`} data-field={f.name} data-changed={changed || undefined}>
        <span className="sr-only">
          {g} {label}
        </span>
        <FieldControl
          f={f}
          id={id}
          value={valueOf(g, f)}
          onChange={(v) => setCell(g, f.name, v)}
          choice={choiceState(f, sources, problem)}
          mode="settings"
          invalid={err !== undefined}
        />
        {fixedUnitOf(f) !== null && f.kind !== "enum" && <span className="unit">{fixedUnitOf(f)}</span>}
        {err !== undefined && (
          <span role="alert" className="field-error small">
            {err}
          </span>
        )}
      </label>
    );
  };

  if (info === undefined) return <p className="problem">drive.set_group is not in the engine's command registry.</p>;
  const electrodeOptions: TagOption[] = electrodes.map((e) => ({ value: e, label: e }));
  // A column's help: the engine's, with what a change costs (the "?" the DC
  // ladders' settings show).
  const help = (f: FieldModel) => <HelpTip label={labelText(f)} text={f.help} cost={costLineOf(info)} />;
  return (
    <div className="rf-table-wrap">
      <div role="table" aria-label="RF groups" className="rf-table">
        <div role="row" className="rf-grid rf-head">
          <span role="columnheader">Group</span>
          {RF_COLUMNS.map((n) => {
            const f = byName(n);
            return (
              <span key={n} role="columnheader">
                {f === undefined ? (
                  <code className="arg-name">{n}</code>
                ) : (
                  <>
                    <ArgLabel f={f} /> {help(f)}
                  </>
                )}
              </span>
            );
          })}
        </div>
        {groups.map((g) => {
          const s = settings[g];
          const m = members[g];
          const moreFields = RF_MORE.map(byName).filter((f): f is FieldModel => f !== undefined);
          return (
            <div key={g} role="row" className="rf-row" data-group={g}>
              {s?.problem !== null && s?.problem !== undefined ? (
                <p className="problem">
                  {g}: the settings could not be read: {s.problem}
                </p>
              ) : s === undefined || s.values === null ? (
                <p className="muted">{g}: reading the settings.</p>
              ) : (
                <div className="rf-grid">
                  <span role="rowheader" className="rf-name">
                    {g}
                  </span>
                  {RF_COLUMNS.map((n) => {
                    const f = byName(n);
                    return f === undefined ? <span key={n} role="cell" /> : cell(g, f, labelText(f));
                  })}
                </div>
              )}
              <div className="rf-members">
                <span className="rf-members-label">Members</span>
                {m?.problem !== null && m?.problem !== undefined ? (
                  <span className="problem">the members could not be read: {m.problem}</span>
                ) : m === undefined || m.values === null ? (
                  <span className="muted">reading the members</span>
                ) : (
                  <TagSelector
                    label={`${g} members`}
                    options={electrodeOptions}
                    value={memberEdits[g] ?? membersOf(g)}
                    onChange={(next) => setMemberEdits((old) => ({ ...old, [g]: next }))}
                    emptyText="No electrode"
                    addLabel="Add electrode"
                  />
                )}
              </div>
              {s !== undefined && s.values !== null && moreFields.length > 0 && (
                <details className="rf-more">
                  <summary>Square and table settings</summary>
                  <div className="rf-more-grid">
                    {moreFields.map((f) => (
                      <div key={f.name} className="rf-more-field">
                        <span className="rf-more-label">
                          <ArgLabel f={f} /> {help(f)}
                        </span>
                        {cell(g, f, labelText(f))}
                      </div>
                    ))}
                  </div>
                </details>
              )}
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
          command="drive.set_group"
          label="Apply the RF group changes"
          className="btn-primary"
          disabledReason={busy ? "applying the changes" : changes.length === 0 ? "nothing changed" : toFix}
          onClick={() => void apply()}
        >
          Apply
        </CmdButton>
      </div>
      {costLineOf(info) !== null && <p className="pref-note">{costLineOf(info)}.</p>}
    </div>
  );
}

const ADD_GROUP_FIELDS = ["waveform", "frequency_hz", "amplitude_v", "offset_v"];

// drive.add_group takes the group in its deck form: the RF group's fields
// as drive.set_group names them, plus its name.
export function AddGroupForm() {
  const run = useApp((s) => s.run);
  const info = useApp((s) => s.command("drive.set_group"));
  const fields = useMemo(
    () => (info === undefined ? [] : fieldsOf(info.schema).filter((f) => ADD_GROUP_FIELDS.includes(f.name))),
    [info],
  );
  const [name, setName] = useState("");
  const [values, setValues] = useState<Record<string, FormValue>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const base = useId();
  const add = () => {
    const errs: Record<string, string> = {};
    const group: Record<string, unknown> = { name: name.trim() };
    if (name.trim() === "") errs["name"] = "a name is needed";
    for (const f of fields) {
      const v = values[f.name];
      if (typeof v !== "string" || v.trim() === "") continue;
      const p = parseText(f, v.trim());
      if ("error" in p) errs[f.name] = p.error;
      else if ("value" in p) group[f.name] = p.value;
    }
    setErrors(errs);
    if (Object.keys(errs).length === 0) void run("drive.add_group", { group });
  };
  return (
    <section className="card" aria-label="Add an RF group">
      <h4 className="subsection-title">Add an RF group</h4>
      <div className="field">
        <label htmlFor={`${base}-name`}>name</label>
        <div className="field-control">
          <input id={`${base}-name`} type="text" value={name} aria-invalid={errors["name"] !== undefined} onChange={(e) => setName(e.target.value)} />
        </div>
        {errors["name"] !== undefined && <div role="alert" className="field-hint field-error">{errors["name"]}</div>}
      </div>
      {fields.map((f: FieldModel) => (
        <div key={f.name} className="field">
          <label htmlFor={`${base}-${f.name}`}>
            <ArgLabel f={f} />
            {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
          </label>
          <div className="field-control">
            <FieldControl
              f={f}
              id={`${base}-${f.name}`}
              value={values[f.name] ?? ""}
              onChange={(v) => setValues((old) => ({ ...old, [f.name]: v }))}
              choice={{ values: [] }}
              mode="form"
              invalid={errors[f.name] !== undefined}
              empty="not given"
            />
          </div>
          {errors[f.name] !== undefined && <div role="alert" className="field-hint field-error">{errors[f.name]}</div>}
        </div>
      ))}
      <div className="form-actions">
        <CmdButton command="drive.add_group" label="Add the RF group" className="btn-primary" onClick={add}>
          Add group
        </CmdButton>
      </div>
    </section>
  );
}

// Remove an RF group: choose it, then remove; the engine refuses a group an
// electrode still belongs to, and says which.
export function RemoveGroupForm({ groups }: { groups: string[] }) {
  const run = useApp((s) => s.run);
  const [chosen, setChosen] = useState("");
  const id = useId();
  return (
    <section className="card" aria-label="Remove an RF group">
      <div className="button-row">
        <label htmlFor={id}>Group to remove</label>
        <select id={id} value={chosen} onChange={(e) => setChosen(e.target.value)}>
          <option value="">choose a group…</option>
          {groups.map((g) => (
            <option key={g} value={g}>
              {g}
            </option>
          ))}
        </select>
        <CmdButton
          command="drive.remove_group"
          label="Remove the chosen RF group"
          className="btn-cmd btn-cmd-danger"
          disabledReason={chosen === "" ? "choose a group first" : null}
          onClick={() => void run("drive.remove_group", { name: chosen })}
        >
          Remove group
        </CmdButton>
      </div>
      <p className="pref-note">A group that still has members is refused; remove its members first.</p>
    </section>
  );
}

// ---------------------------------------------------------------- DC ladders

function LadderMembers({ name, initial, electrodes, deck }: { name: string; initial: string[]; electrodes: string[]; deck: DeckView | null }) {
  const run = useApp((s) => s.run);
  const [items, setItems] = useState<string[]>(initial);
  const ladderOf = (e: string): string | null => {
    const g = deck?.electrodes?.find((x) => x.name === e)?.raw["dc_group"];
    return typeof g === "string" && g !== "" ? g : null;
  };
  const options: TagOption[] = electrodes.map((e) => {
    const other = ladderOf(e);
    return { value: e, label: e, disabledReason: other !== null && other !== name ? `in ladder ${other}` : null };
  });
  const changed = !sameList(items, initial);
  return (
    <div className="members dc-members">
      <TagSelector label={`ladder ${name}`} options={options} value={items} onChange={setItems} emptyText="No electrode yet" ordered addLabel="Add electrode" />
      <LadderAddByName
        picked={items}
        ladder={name}
        hint={false}
        buttonLabel={`Add matching to ${name}`}
        onAdd={(added) => setItems((old) => [...old, ...added.filter((a) => !old.includes(a))])}
      />
      <div className="form-actions">
        <CmdButton
          command="drive.set_dc_members"
          label={`Apply ${name} members`}
          className="btn-primary"
          disabledReason={changed ? null : "the members are unchanged"}
          onClick={() => void run("drive.set_dc_members", { name, electrodes: items })}
        >
          Apply members
        </CmdButton>
        {changed && (
          <button type="button" className="btn" onClick={() => setItems(initial)}>
            Revert
          </button>
        )}
      </div>
    </div>
  );
}

export function DcLadderCard({ name, electrodes, focus = false }: { name: string; electrodes: string[]; focus?: boolean }) {
  const run = useApp((s) => s.run);
  const deck = useApp((s) => s.deck);
  const raster = useApp((s) => s.state?.pipeline["raster"]);
  const autonumber = useApp((s) => s.command("drive.autonumber_dc"));
  const byField = useMemo(() => (autonumber === undefined ? undefined : fieldsOf(autonumber.schema).find((f) => f.name === "by")), [autonumber]);
  const members = useDeckValues("drive.set_dc_members", name);
  const initial = listOf(members.values?.["electrodes"]);
  const card = useRef<HTMLElement>(null);
  // A ladder just built takes the focus (board R28, decided i).
  useEffect(() => {
    if (focus) card.current?.focus();
  }, [focus]);
  const autoReason =
    raster === undefined
      ? "the engine reports no raster stage"
      : raster.status !== "fresh"
        ? `auto-numbering needs a fresh field; the raster stage is ${raster.status}${raster.reason !== "" ? `: ${raster.reason}` : ""}`
        : null;
  return (
    <section ref={card} tabIndex={-1} className="card" aria-label={`DC ladder ${name}`} data-ladder={name}>
      <SettingsForm
        command="drive.set_dc_group"
        name={name}
        title={`DC ladder ${name}`}
        extra={
          <CmdButton command="drive.remove_dc_group" label={`Remove DC ladder ${name}`} className="btn-cmd btn-cmd-danger" onClick={() => void run("drive.remove_dc_group", { name })}>
            Remove ladder
          </CmdButton>
        }
      />
      <h4 className="subsection-title">Members, in ladder order</h4>
      {members.problem !== null ? (
        <p className="problem">The members could not be read: {members.problem}</p>
      ) : members.values === null ? (
        <p className="muted">Reading the members.</p>
      ) : (
        <LadderMembers key={JSON.stringify(initial)} name={name} initial={initial} electrodes={electrodes} deck={deck} />
      )}
      <div className="button-row dc-number-row">
        <CmdButton command="drive.autonumber_dc" label={`Order ${name} by name`} onClick={() => void run("drive.autonumber_dc", { name, by: "name" })}>
          Order by name
        </CmdButton>
        <CmdButton command="drive.autonumber_dc" label={`Auto-number ${name} by z`} disabledReason={autoReason} onClick={() => void run("drive.autonumber_dc", { name })}>
          Auto-number by z
        </CmdButton>
        {byField !== undefined && <HelpTip label={labelText(byField)} text={byField.help} cost={autonumber === undefined ? null : costLineOf(autonumber)} />}
      </div>
      {autoReason !== null && <p className="muted small">{autoReason}</p>}
    </section>
  );
}
