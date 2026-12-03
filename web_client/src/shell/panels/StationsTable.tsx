// The stations, as on the R2_Fly board: one compact table, a row per
// station drawn on two lines, so it fits the parameter column at every Text
// size without scrolling sideways. Line 1: the name,
// kind, what happens on a hit (where station.set reads it; elsewhere the
// engine's reason) and the remove button ending the line; line 2: the plane
// (axis = position) under the name and kind, and the window on each of the
// other axes, in mm, under On hit. Two header lines keep each field's engine
// label over it. Rows fill from the deck (deck.values for station.set); Add
// station adds a row; × marks a row for removal. One change bar lists every
// change; Apply sends, per changed row, station.set with the whole station
// (a new name adds one, a renamed row also removes its old name) and
// station.remove for a removed row; Revert drops them. The choices, their
// labels, the units, the empty forms and the table's notes come from
// station.set's schema and texts; the empty table says what deck.choices
// says of its stations. A row whose kind gives the window another name
// (the engine's x-label-when: an aperture plate's window is its opening)
// shows that name over its window.

import { useId, useMemo, useState } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { choiceText, fieldsOf, labelText, labelTextAt, type FieldModel } from "../../forms/schema";
import { useApp } from "../../state/context";
import { useChoices, useDeckValuesMany, type DeckValues } from "../../state/queries";
import { CmdButton } from "../CmdButton";

interface Row {
  key: string;
  // The deck's name for this station; null for a row added here.
  orig: string | null;
  name: string;
  kind: string;
  onHit: string;
  axis: string;
  pos: string;
  // Window ends per axis, as typed ("" for no bound).
  win: Record<string, [string, string]>;
  removed: boolean;
}

function text(v: unknown): string {
  return typeof v === "number" ? String(v) : typeof v === "string" ? v : "";
}

function rowOf(name: string, v: Record<string, unknown>): Row {
  const w = (typeof v["window"] === "object" && v["window"] !== null ? v["window"] : {}) as Record<string, unknown>;
  const win: Record<string, [string, string]> = {};
  for (const [ax, ends] of Object.entries(w)) {
    if (Array.isArray(ends) && ends.length === 2) win[ax] = [text(ends[0]), text(ends[1])];
  }
  return { key: `deck:${name}`, orig: name, name, kind: text(v["kind"]), onHit: text(v["on_hit"]), axis: text(v["axis"]), pos: text(v["pos_mm"]), win, removed: false };
}

const same = (a: Row, b: Row) => JSON.stringify({ ...a, key: "" }) === JSON.stringify({ ...b, key: "" });

// A station's kind as a cell shows it: the engine's label for the value
// (station.set's choice labels), else the value as it is. The Stats tab's
// station table shows a station's kind the same way.
export const kindText = (kind: FieldModel | undefined, v: unknown): string => (kind === undefined ? String(v) : choiceText(kind, v));

// Why station.set does not read on_hit for this row (its "applies" note),
// or null when it does: each condition names another argument of the row.
function hitNotRead(f: FieldModel | undefined, r: Row): string | null {
  if (f === undefined || f.applies === null) return null;
  const held: Record<string, unknown> = { name: r.name, kind: r.kind, axis: r.axis };
  for (const [key, values] of Object.entries(f.applies.when)) {
    if (!values.some((x) => x === held[key])) return f.applies.note;
  }
  return null;
}

interface Built {
  args: Record<string, unknown>;
  error: string | null;
}

// station.set's arguments for a row, or what keeps it from being sent.
function argsOf(r: Row, axes: string[], hit: FieldModel | undefined): Built {
  if (r.name.trim() === "") return { args: {}, error: "a station needs a name" };
  const pos = Number(r.pos);
  if (r.pos.trim() === "" || !Number.isFinite(pos)) return { args: {}, error: `${r.name}: the position is not a number` };
  const args: Record<string, unknown> = { name: r.name.trim(), kind: r.kind, axis: r.axis, pos_mm: pos };
  if (hitNotRead(hit, r) === null) args["on_hit"] = r.onHit === "" ? null : r.onHit;
  const window: Record<string, [number, number]> = {};
  for (const ax of axes.filter((a) => a !== r.axis)) {
    const [lo, hi] = r.win[ax] ?? ["", ""];
    if (lo.trim() === "" && hi.trim() === "") continue;
    const a = Number(lo);
    const b = Number(hi);
    if (lo.trim() === "" || hi.trim() === "" || !Number.isFinite(a) || !Number.isFinite(b)) {
      return { args: {}, error: `${r.name}: the ${ax} window needs both ends as numbers, or neither` };
    }
    window[ax] = [a, b];
  }
  if (Object.keys(window).length > 0) args["window"] = window;
  return { args, error: null };
}

interface TableProps {
  base: Row[];
  fields: FieldModel[];
  // station.set's table texts (section, window); null when it gives none
  texts: Record<string, string> | null;
  // what deck.choices says when the deck has no station; null when it says
  // nothing
  none: string | null;
}

function Table({ base, fields, texts, none }: TableProps) {
  const run = useApp((s) => s.run);
  const id = useId();
  const [rows, setRows] = useState<Row[]>(base);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const field = (n: string) => fields.find((f) => f.name === n);
  const kindF = field("kind");
  const hitF = field("on_hit");
  const winF = field("window");
  const kinds = (kindF?.options ?? []).map(String);
  const hits = (hitF?.options ?? []).map(String);
  const axes = (field("axis")?.options ?? []).map(String);
  const unit = field("pos_mm")?.unit ?? null;
  const winUnit = winF?.unit ?? null;
  // Each argument's name as the engine labels it (its own name when it gives
  // none); a head shows ArgLabel, an accessible name the text.
  const name = (n: string) => {
    const f = field(n);
    return f === undefined ? n : labelText(f);
  };
  const head = (n: string) => {
    const f = field(n);
    return f === undefined ? <code className="arg-name">{n}</code> : <ArgLabel f={f} />;
  };

  const baseOf = (r: Row) => base.find((b) => b.key === r.key) ?? null;
  const changes = rows.flatMap((r): string[] => {
    const b = baseOf(r);
    if (b === null) return r.removed ? [] : [`new station ${r.name || "(unnamed)"}`];
    if (r.removed) return [`remove station ${b.name}`];
    if (same(r, b)) return [];
    return [r.name !== b.name ? `rename ${b.name} → ${r.name}` : `station ${r.name}`];
  });
  const set = (key: string, patch: Partial<Row>) => setRows((old) => old.map((r) => (r.key === key ? { ...r, ...patch } : r)));
  const setWin = (r: Row, ax: string, i: 0 | 1, v: string) => {
    const ends: [string, string] = [...(r.win[ax] ?? ["", ""])] as [string, string];
    ends[i] = v;
    set(r.key, { win: { ...r.win, [ax]: ends } });
  };
  const add = () =>
    setRows((old) => [
      ...old,
      { key: `new:${Date.now()}:${old.length}`, orig: null, name: "", kind: kinds[0] ?? "", onHit: hits[0] ?? "", axis: axes[0] ?? "", pos: "", win: {}, removed: false },
    ]);
  const revert = () => {
    setRows(base);
    setProblem(null);
  };

  // Every change checked first; then one command per changed row.
  const apply = async () => {
    const plan: { name: string; args: Record<string, unknown> }[] = [];
    for (const r of rows) {
      const b = baseOf(r);
      if (r.removed) {
        if (b !== null) plan.push({ name: "station.remove", args: { name: b.name } });
        continue;
      }
      if (b !== null && same(r, b)) continue;
      const built = argsOf(r, axes, hitF);
      if (built.error !== null) {
        setProblem(built.error);
        return;
      }
      plan.push({ name: "station.set", args: built.args });
      if (b !== null && r.name.trim() !== b.name) plan.push({ name: "station.remove", args: { name: b.name } });
    }
    setProblem(null);
    setBusy(true);
    for (const step of plan) await run(step.name, step.args);
    setBusy(false);
  };

  return (
    <>
      <div className="section-head">
        <span className="section-note">{texts?.["section"] ?? ""}</span>
        <CmdButton command="station.set" label="Add station" onClick={add}>
          Add station
        </CmdButton>
      </div>
      <div className="stations-scroll">
        <table className="data-table stations-table" aria-label="Stations">
          <thead>
            <tr className="station-line-1">
              <th scope="col">{head("name")}</th>
              <th scope="col">{head("kind")}</th>
              <th scope="col">{head("on_hit")}</th>
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
            <tr className="station-line-2">
              <th scope="col" colSpan={2}>
                {head("axis")} = {head("pos_mm")}
                {unit !== null ? ` (${unit})` : ""}
              </th>
              <th scope="col" colSpan={2}>
                {head("window")}
                {winUnit !== null ? ` (${winUnit})` : ""}
              </th>
            </tr>
          </thead>
          {rows.map((r) => {
            const b = baseOf(r);
            const label = r.name || "new station";
            const changed = b === null || !same(r, b);
            const notRead = hitNotRead(hitF, r);
            // the window's name for this row's kind (the engine's: an
            // aperture plate's window is its opening)
            const winName = winF === undefined ? "window" : labelTextAt(winF, { name: r.name, kind: r.kind, axis: r.axis });
            return (
              <tbody key={r.key} data-station={r.name} className={`station${changed ? " changed" : ""}${r.removed ? " removed" : ""}`}>
                <tr className="station-line-1">
                  <td>
                    <input aria-label={`Station ${name("name")}`} className="station-name" value={r.name} disabled={r.removed} onChange={(e) => set(r.key, { name: e.target.value })} />
                  </td>
                  <td>
                    <select aria-label={`${label} ${name("kind")}`} value={r.kind} disabled={r.removed} onChange={(e) => set(r.key, { kind: e.target.value })}>
                      {[...kinds, ...(kinds.includes(r.kind) ? [] : [r.kind])].map((k) => (
                        <option key={k} value={k}>
                          {kindText(kindF, k)}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    {notRead === null ? (
                      <select aria-label={`${label} ${name("on_hit")}`} value={r.onHit} disabled={r.removed} onChange={(e) => set(r.key, { onHit: e.target.value })}>
                        {r.onHit === "" && <option value="">{hitF?.emptyLabel ?? "—"}</option>}
                        {hits.map((h) => (
                          <option key={h} value={h}>
                            {h}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span className="muted small station-hit-note">{notRead}</span>
                    )}
                  </td>
                  <td className="station-remove">
                    {r.removed ? (
                      <button type="button" className="btn btn-cmd" onClick={() => set(r.key, { removed: false })}>
                        Keep
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="icon-btn icon-btn-framed"
                        aria-label={`Remove station ${label}`}
                        onClick={() => (b === null ? setRows((old) => old.filter((x) => x.key !== r.key)) : set(r.key, { removed: true }))}
                      >
                        ×
                      </button>
                    )}
                  </td>
                </tr>
                <tr className="station-line-2">
                  <td className="station-plane" colSpan={2}>
                    <select aria-label={`${label} ${name("axis")}`} value={r.axis} disabled={r.removed} onChange={(e) => set(r.key, { axis: e.target.value })}>
                      {axes.map((a) => (
                        <option key={a} value={a}>
                          {a}
                        </option>
                      ))}
                    </select>
                    {" = "}
                    <input
                      aria-label={`${label} ${name("pos_mm")}${unit !== null ? ` (${unit})` : ""}`}
                      className="num"
                      inputMode="decimal"
                      value={r.pos}
                      disabled={r.removed}
                      onChange={(e) => set(r.key, { pos: e.target.value })}
                    />
                  </td>
                  <td colSpan={2}>
                    <div className="station-window">
                      {winName !== name("window") && <span className="muted small station-window-label">{winName}</span>}
                      {axes
                        .filter((a) => a !== r.axis)
                        .map((ax) => (
                          <div key={ax} className="station-window-row">
                            <span>{ax}</span>
                            <input
                              aria-label={`${label} ${winName} ${ax} from${winUnit !== null ? ` (${winUnit})` : ""}`}
                              className="num"
                              inputMode="decimal"
                              placeholder={winF?.emptyLabel ?? undefined}
                              value={r.win[ax]?.[0] ?? ""}
                              disabled={r.removed}
                              onChange={(e) => setWin(r, ax, 0, e.target.value)}
                            />
                            <span>to</span>
                            <input
                              aria-label={`${label} ${winName} ${ax} to${winUnit !== null ? ` (${winUnit})` : ""}`}
                              className="num"
                              inputMode="decimal"
                              placeholder={winF?.emptyLabel ?? undefined}
                              value={r.win[ax]?.[1] ?? ""}
                              disabled={r.removed}
                              onChange={(e) => setWin(r, ax, 1, e.target.value)}
                            />
                          </div>
                        ))}
                    </div>
                  </td>
                </tr>
              </tbody>
            );
          })}
          {rows.length === 0 && (
            <tbody>
              <tr>
                <td colSpan={4} className="muted" data-stations-none>
                  {none ?? "—"}
                </td>
              </tr>
            </tbody>
          )}
        </table>
      </div>
      {texts?.["window"] !== undefined && (
        <p className="pref-note" id={`${id}-note`}>
          {texts["window"]}
        </p>
      )}
      {problem !== null && (
        <p className="problem" role="alert">
          {problem}
        </p>
      )}
      <div className="change-bar" data-changes={changes.length}>
        <span role="status" className="change-summary">
          {changes.length === 0 ? "No changes" : `${changes.length} change${changes.length === 1 ? "" : "s"}: ${changes.join("; ")}`}
        </span>
        <span className="spacer" />
        <button type="button" className="btn" aria-disabled={changes.length === 0 || undefined} onClick={() => changes.length > 0 && revert()}>
          Revert
        </button>
        <CmdButton
          command="station.set"
          label="Apply the station changes"
          className="btn-primary"
          disabledReason={busy ? "applying the changes" : changes.length === 0 ? "nothing changed" : null}
          onClick={() => void apply()}
        >
          Apply
        </CmdButton>
      </div>
    </>
  );
}

export function StationsTable() {
  const info = useApp((s) => s.command("station.set"));
  const hasDeck = useApp((s) => s.state?.deck != null);
  const { sources, problem } = useChoices();
  const names = useMemo(() => sources?.["stations"]?.values ?? [], [sources]);
  const values = useDeckValuesMany("station.set", names);
  const fields = useMemo(() => (info === undefined ? [] : fieldsOf(info.schema)), [info]);
  if (info === undefined) return <p className="problem">station.set is not in the engine's command registry.</p>;
  if (!hasDeck) return <p className="muted">No deck is loaded. Open one in the I/O workspace.</p>;
  if (problem !== null) return <p className="problem">The stations could not be listed: {problem}</p>;
  if (sources === null) return <p className="muted">Listing the stations.</p>;
  const failed = names.map((n) => [n, values[n] as DeckValues] as const).filter(([, v]) => v?.problem !== null && v?.problem !== undefined);
  if (failed.length > 0) {
    return (
      <p className="problem">
        The stations' settings could not be read: {failed.map(([n, v]) => `${n}: ${v.problem}`).join("; ")}
      </p>
    );
  }
  if (names.some((n) => values[n]?.values === null || values[n] === undefined)) return <p className="muted">Reading the stations' settings.</p>;
  const base = names.map((n) => rowOf(n, values[n]?.values ?? {}));
  return <Table key={JSON.stringify(base)} base={base} fields={fields} texts={info.texts ?? null} none={sources["stations"]?.why ?? null} />;
}
