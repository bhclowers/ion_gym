// Drives › DC ladders (board R28): the ladder builder and Add by name.
//
// New DC ladder opens the builder inline, as New traveling wave opens its
// own: the ladder's name (the engine's next free DC<n> to start), its
// members picked one at a time or by a name pattern, their order (by the
// number in the name or as picked, the engine saying which and why), the
// first and last electrode voltages and the mode. The engine previews the
// ladder before the build (drive.build_dc_ladder with dry_run, asked once
// the form has been still for a moment): each member's number, name and
// voltage, a summary and every refusal, in its words. Build sends the same
// command without dry_run: one command, one undo step.
//
// Add by name, here and on each ladder's card, is the one AddByName: the
// engine matches the pattern (the same dry run with a pattern) and says how
// many matched, which it added and which it left out; the client appends
// what was added.

import { useId, useMemo, useState } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { FieldControl } from "../../forms/FieldControl";
import { TagSelector, type TagOption } from "../../forms/TagSelector";
import { choiceState, choiceText, fieldsOf, fixedUnitOf, initialValue, labelText, parseText, type FieldModel, type FormValue } from "../../forms/schema";
import { useApp } from "../../state/context";
import type { Raw } from "../../state/deck";
import { useChoices, useQuery } from "../../state/queries";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { AddByName, SaidLine, saidOf } from "./AddByName";
import { BuildPreview, useBuildPreview, type BuildAnswer } from "./BuildPreview";

const C = "drive.build_dc_ladder";

// The dry run that reads what the builder opens on: the engine's next free
// ladder name and its line under Order for an empty pick.
const OPENING_ARGS: Raw = { electrodes: [], dry_run: true };

// The engine's answer to a dry run (drive.build_dc_ladder), as far as the
// builder reads it beyond the preview's own part.
interface LadderAnswer extends BuildAnswer {
  name?: string;
  order?: string;
  order_said?: unknown;
}

// The builder's command and its fields, by name.
function useBuildFields() {
  const info = useApp((s) => s.command(C));
  const fields = useMemo(() => (info === undefined ? [] : fieldsOf(info.schema)), [info]);
  return { info, field: (n: string) => fields.find((f) => f.name === n) };
}

// A DC ladder's Add by name (the builder's and each ladder's card): the
// match leaves out an electrode in a ladder other than `ladder`.
export function LadderAddByName(props: { picked: string[]; ladder: string | null; onAdd: (added: string[]) => void; hint: boolean; buttonLabel: string }) {
  const { ladder, ...rest } = props;
  return <AddByName command={C} args={ladder !== null ? { name: ladder } : {}} {...rest} />;
}

// One of the builder's number fields (the first and last electrode
// voltages), with its unit and help, as the traveling-wave builder lays
// them out.
function NumberRow({ f, id, value, onChange, error }: { f: FieldModel; id: string; value: FormValue; onChange: (v: FormValue) => void; error: string | undefined }) {
  return (
    <div className="field" data-field={f.name}>
      <label htmlFor={id}>
        <ArgLabel f={f} />
        {fixedUnitOf(f) !== null && <span className="unit">{fixedUnitOf(f)}</span>}
        {f.required && (
          <span className="req" aria-label="required">
            *
          </span>
        )}
      </label>
      <div className="field-control">
        <FieldControl f={f} id={id} value={value} onChange={onChange} choice={{ values: [] }} mode="form" invalid={error !== undefined} />
      </div>
      <div className="field-hint">
        {f.help}
        {error !== undefined && (
          <span role="alert" className="field-error">
            {" "}
            {error}
          </span>
        )}
      </div>
    </div>
  );
}

const VOLTAGES = ["v_in", "v_out"] as const;

export function DcBuilder({ electrodes, onClose, onBuilt }: { electrodes: string[]; onClose: () => void; onBuilt: (name: string) => void }) {
  const send = useApp((s) => s.send);
  const deck = useApp((s) => s.deck);
  const { info, field } = useBuildFields();
  const { sources, problem } = useChoices();
  const base = useId();
  const opening = useQuery(C, OPENING_ARGS, false, true);
  const openAnswer = opening?.status === "ok" ? (opening.result as LadderAnswer) : null;
  const modeField = field("mode");
  const [name, setName] = useState<string | null>(null);
  const [members, setMembers] = useState<string[]>([]);
  const [order, setOrder] = useState<string | null>(null);
  const [values, setValues] = useState<Record<string, FormValue>>(() => ({
    v_in: "",
    v_out: "",
    mode: modeField === undefined ? "" : initialValue(modeField, { mode: modeField.defaultValue }),
  }));
  const [busy, setBusy] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);

  // The voltages as the engine takes them; one that does not parse is
  // refused in its field and holds the preview back.
  const errors: Record<string, string> = {};
  const volts: Record<string, number> = {};
  for (const n of VOLTAGES) {
    const f = field(n);
    const text = values[n];
    if (f === undefined || typeof text !== "string" || text.trim() === "") continue;
    const p = parseText(f, text.trim());
    if ("error" in p) errors[n] = p.error;
    else if ("value" in p && typeof p.value === "number") volts[n] = p.value;
  }
  const modeValue = modeField === undefined ? undefined : modeField.options[Number(values["mode"])];
  const buildArgs: Raw = {
    electrodes: members,
    ...(name !== null ? { name } : {}),
    ...(order !== null ? { order } : {}),
    ...volts,
    ...(typeof modeValue === "string" ? { mode: modeValue } : {}),
  };
  const asks = members.length > 0 && Object.keys(errors).length === 0;
  const preview = useBuildPreview<LadderAnswer>(C, asks ? { ...buildArgs, dry_run: true } : null);

  if (info === undefined) return <p className="problem">{C} is not in the engine's command registry.</p>;
  const nameField = field("name");
  const membersField = field("electrodes");
  const orderField = field("order");
  const answer = members.length > 0 ? preview.answer : openAnswer;
  const orderShown = order ?? (typeof answer?.order === "string" ? answer.order : null);
  const electrodeChoices = sources?.["electrodes"];
  const ladderOf = (e: string): string | null => {
    const g = deck?.electrodes?.find((x) => x.name === e)?.raw["dc_group"];
    return typeof g === "string" && g !== "" ? g : null;
  };
  const options: TagOption[] = electrodes.map((e) => {
    const other = ladderOf(e);
    return { value: e, label: e, disabledReason: other !== null ? `in ladder ${other}` : null };
  });
  const refused = (preview.answer?.refusals ?? []).length > 0;
  const why = busy
    ? "building the ladder"
    : Object.keys(errors).length > 0
      ? "a voltage does not parse (above)"
      : members.length < 2 || volts["v_in"] === undefined || volts["v_out"] === undefined
        ? "pick at least 2 electrodes and give both voltages"
        : preview.loading
          ? "waiting for the engine’s answer"
          : preview.problem !== null || refused
            ? "the engine refuses it (see the preview)"
            : null;
  const build = async () => {
    setBusy(true);
    const env = await send(C, buildArgs);
    setBusy(false);
    if (!env.ok) {
      setRefusal(env.message);
      return;
    }
    const group = (env.result as { group?: unknown }).group;
    onBuilt(typeof group === "string" ? group : "");
  };
  const fieldLabel = (f: FieldModel | undefined, fallback: string, id?: string) =>
    f === undefined ? (
      <code className="arg-name">{fallback}</code>
    ) : (
      <span className="dc-label">
        {id !== undefined ? (
          <label htmlFor={id}>
            <ArgLabel f={f} />
          </label>
        ) : (
          <ArgLabel f={f} />
        )}
        {f.required && (
          <span className="req" aria-label="required">
            *
          </span>
        )}{" "}
        <HelpTip label={labelText(f)} text={f.help} cost={null} />
      </span>
    );

  return (
    <section className="card dc-builder" aria-label="New DC ladder">
      <div className="section-head">
        <h4 className="subsection-title">New DC ladder</h4>
        <button type="button" className="btn btn-cmd" onClick={onClose}>
          Close
        </button>
      </div>
      <div className="field" data-field="name">
        {fieldLabel(nameField, "name", `${base}-name`)}
        <div className="field-control">
          <input id={`${base}-name`} name="name" type="text" autoComplete="off" spellCheck={false} value={name ?? openAnswer?.name ?? ""} onChange={(e) => setName(e.target.value)} />
        </div>
        {nameField?.help !== undefined && nameField.help !== null && <div className="field-hint">{nameField.help}</div>}
      </div>
      <div className="field-block dc-members" data-field="electrodes">
        {fieldLabel(membersField, "electrodes")}
        <TagSelector
          label="the ladder"
          options={options}
          value={members}
          onChange={setMembers}
          emptyText="No electrode yet"
          ordered
          addLabel="Add electrode"
          disabledWhy={electrodeChoices === undefined || electrodeChoices.values.length === 0 ? (electrodeChoices?.why ?? problem ?? "listing the electrodes") : null}
        />
        {members.length > 0 && <span className="muted small">{members.length} picked</span>}
      </div>
      <LadderAddByName
        picked={members}
        ladder={name ?? openAnswer?.name ?? null}
        hint
        buttonLabel="Add matching"
        onAdd={(added) => setMembers((old) => [...old, ...added.filter((a) => !old.includes(a))])}
      />
      {orderField !== undefined && (
        <fieldset className="dc-order" data-field="order">
          <legend>{fieldLabel(orderField, "order")}</legend>
          <span className="dc-order-choices">
            {orderField.options.map((o) => (
              <label key={String(o)} className="dc-radio">
                <input type="radio" name={`${base}-order`} value={String(o)} checked={orderShown === o} onChange={() => setOrder(String(o))} />
                {choiceText(orderField, o)}
              </label>
            ))}
          </span>
          <SaidLine said={saidOf(answer?.order_said)} className="dc-order-said" />
        </fieldset>
      )}
      {VOLTAGES.map((n) => {
        const f = field(n);
        return f === undefined ? null : (
          <NumberRow key={n} f={f} id={`${base}-${n}`} value={values[n] ?? ""} onChange={(v) => setValues((old) => ({ ...old, [n]: v }))} error={errors[n]} />
        );
      })}
      {modeField !== undefined && (
        <div className="field" data-field="mode">
          {fieldLabel(modeField, "mode", `${base}-mode`)}
          <div className="field-control">
            <FieldControl
              f={modeField}
              id={`${base}-mode`}
              value={values["mode"] ?? ""}
              onChange={(v) => setValues((old) => ({ ...old, mode: v }))}
              choice={choiceState(modeField, sources, problem)}
              mode="form"
            />
          </div>
        </div>
      )}
      <BuildPreview
        title="The ladder, as the engine will build it"
        answer={preview.answer}
        loading={preview.loading}
        problem={preview.problem}
        empty={members.length === 0 ? "Pick at least 2 electrodes; each one’s DC shows here." : null}
      />
      {refusal !== null && (
        <p role="alert" className="problem">
          {refusal}
        </p>
      )}
      <div className="form-actions">
        <CmdButton command={C} label="Build the DC ladder" className="btn-primary" disabledReason={why} onClick={() => void build()}>
          Build
        </CmdButton>
        {why !== null && <span className="muted small">{why}</span>}
      </div>
    </section>
  );
}
