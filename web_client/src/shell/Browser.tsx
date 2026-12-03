// The browser tree: the instrument, its electrodes with their DC, drive
// groups, ion source and stations (from deck.show), and the stored runs
// (from the engine state). Up/Down move, Left/Right fold, Enter selects.

import { IconChevronDown, IconChevronRight } from "@tabler/icons-react";
import { useMemo, useRef, useState } from "react";
import { formatNumber } from "../format";
import type { CommandInfo } from "../protocol/types";
import { fieldUnit } from "../state/commands";
import { useApp } from "../state/context";
import { sameSelection, selectionKey, type DeckView, type NamedItem, type Selection } from "../state/deck";

interface Node {
  id: string;
  label: string;
  detail?: string;
  selection?: Selection;
  children?: Node[];
  note?: string;
}

function group(id: string, label: string, items: NamedItem[] | null, make: (x: NamedItem) => Node): Node {
  if (items === null) return { id, label, note: "not in the deck data", children: [] };
  return { id, label: `${label} (${items.length})`, children: items.map(make) };
}

function treeOf(
  deckName: string | null,
  deck: DeckView | null,
  runs: string[],
  active: string | null,
  precision: number,
  byName: (n: string) => CommandInfo | undefined,
): Node[] {
  const dcUnit = fieldUnit("electrode", "dc", byName);
  const electrode = (e: NamedItem): Node => {
    const dc = e.raw["dc"];
    const detail = typeof dc === "number" ? `${formatNumber(dc, precision)}${dcUnit === null ? "" : ` ${dcUnit}`}` : "DC missing";
    return { id: `el:${e.name}`, label: e.name, detail, selection: { kind: "electrode", name: e.name } };
  };
  const drives: Node[] = [
    ...(deck?.rfGroups ?? []).map((g) => ({ id: `rf:${g.name}`, label: `RF ${g.name}`, selection: { kind: "rf_group", name: g.name } as Selection })),
    ...(deck?.dcGroups ?? []).map((g) => ({ id: `dc:${g.name}`, label: `DC ladder ${g.name}`, selection: { kind: "dc_group", name: g.name } as Selection })),
  ];
  const drivesMissing = deck !== null && deck.rfGroups === null && deck.dcGroups === null;
  const instrument: Node = {
    id: "instrument",
    label: deck?.name ?? deckName ?? "instrument",
    selection: { kind: "instrument" },
    children:
      deck === null
        ? []
        : [
            group("electrodes", "Electrodes", deck.electrodes, electrode),
            {
              id: "drives",
              label: `Drive groups (${drives.length})`,
              children: drives,
              ...(drivesMissing ? { note: "not in the deck data" } : {}),
            },
            deck.source === null
              ? { id: "source", label: "Ion source", note: "not in the deck data" }
              : { id: "source", label: "Ion source", selection: { kind: "source" } },
            group("stations", "Stations", deck.stations, (s) => ({
              id: `st:${s.name}`,
              label: s.name,
              detail: typeof s.raw["kind"] === "string" ? s.raw["kind"] : undefined,
              selection: { kind: "station", name: s.name },
            })),
          ],
  };
  const runNodes: Node = {
    id: "runs",
    label: `Runs (${runs.length})`,
    children: runs.map((r) => ({ id: `run:${r}`, label: r, detail: r === active ? "active" : undefined, selection: { kind: "run", name: r } })),
  };
  return [instrument, runNodes];
}

interface Flat {
  node: Node;
  depth: number;
  parent: string | null;
}

function flatten(nodes: Node[], collapsed: Set<string>, depth = 0, parent: string | null = null, out: Flat[] = []): Flat[] {
  for (const n of nodes) {
    out.push({ node: n, depth, parent });
    if (n.children !== undefined && !collapsed.has(n.id)) flatten(n.children, collapsed, depth + 1, n.id, out);
  }
  return out;
}

export function Browser() {
  const state = useApp((s) => s.state);
  const deck = useApp((s) => s.deck);
  const deckProblem = useApp((s) => s.deckProblem);
  const selection = useApp((s) => s.selection);
  const select = useApp((s) => s.select);
  const precision = useApp((s) => s.prefs.precision);
  const registry = useApp((s) => s.registry);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [focusId, setFocusId] = useState<string | null>(null);
  const ref = useRef<HTMLUListElement>(null);

  const byName = useMemo(() => (n: string) => registry.find((c) => c.name === n), [registry]);
  const nodes = useMemo(
    () => treeOf(state?.deck ?? null, deck, state?.runs ?? [], state?.active ?? null, precision, byName),
    [state, deck, precision, byName],
  );
  const flat = useMemo(() => flatten(nodes, collapsed), [nodes, collapsed]);

  if (state === null) return <p className="muted pad">Waiting for the engine.</p>;
  if (state.deck === null) {
    return (
      <div className="pad">
        <p className="muted">No deck is loaded. Open one in the I/O workspace.</p>
      </div>
    );
  }

  const current = focusId ?? flat[0]?.node.id ?? null;
  const toggle = (id: string) =>
    setCollapsed((old) => {
      const next = new Set(old);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const focusAt = (i: number) => {
    const target = flat[Math.max(0, Math.min(flat.length - 1, i))];
    if (target === undefined) return;
    setFocusId(target.node.id);
    const items = Array.from(ref.current?.querySelectorAll<HTMLElement>("[data-node]") ?? []);
    items.find((el) => el.dataset["node"] === target.node.id)?.focus();
  };

  const onKeyDown = (e: React.KeyboardEvent, i: number, f: Flat) => {
    const hasKids = f.node.children !== undefined;
    const open = hasKids && !collapsed.has(f.node.id);
    const keys: Record<string, () => void> = {
      ArrowDown: () => focusAt(i + 1),
      ArrowUp: () => focusAt(i - 1),
      Home: () => focusAt(0),
      End: () => focusAt(flat.length - 1),
      ArrowRight: () => (hasKids && !open ? toggle(f.node.id) : focusAt(i + 1)),
      ArrowLeft: () => (open ? toggle(f.node.id) : focusAt(flat.findIndex((x) => x.node.id === f.parent))),
      Enter: () => (f.node.selection ? select(f.node.selection) : hasKids && toggle(f.node.id)),
      " ": () => (f.node.selection ? select(f.node.selection) : hasKids && toggle(f.node.id)),
    };
    const act = keys[e.key];
    if (act === undefined) return;
    e.preventDefault();
    act();
  };

  return (
    <div className="browser">
      {deckProblem !== null && (
        <p className="problem" role="status">
          The deck could not be read: {deckProblem}
        </p>
      )}
      {deck === null && deckProblem === null && <p className="muted pad">Reading the deck.</p>}
      <ul className="tree" role="tree" aria-label="Instrument browser" ref={ref}>
        {flat.map((f, i) => {
          const n = f.node;
          const hasKids = n.children !== undefined;
          const selected = n.selection !== undefined && sameSelection(n.selection, selection);
          return (
            <li
              key={n.id}
              role="treeitem"
              aria-level={f.depth + 1}
              aria-selected={n.selection !== undefined ? selected : undefined}
              aria-expanded={hasKids ? !collapsed.has(n.id) : undefined}
              tabIndex={n.id === current ? 0 : -1}
              data-node={n.id}
              data-selection={n.selection ? selectionKey(n.selection) : undefined}
              className={`tree-item${selected ? " selected" : ""}`}
              style={{ paddingInlineStart: `calc(var(--ig-ui-space) * ${2 + f.depth * 4})` }}
              onClick={() => {
                setFocusId(n.id);
                if (n.selection) select(n.selection);
                else if (hasKids) toggle(n.id);
              }}
              onKeyDown={(e) => onKeyDown(e, i, f)}
            >
              <span
                className="tree-twisty"
                aria-hidden="true"
                onClick={(e) => {
                  if (!hasKids) return;
                  e.stopPropagation();
                  toggle(n.id);
                }}
              >
                {hasKids ? collapsed.has(n.id) ? <IconChevronRight size={14} /> : <IconChevronDown size={14} /> : null}
              </span>
              <span className="tree-label">{n.label}</span>
              {n.detail !== undefined && <span className="tree-detail num">{n.detail}</span>}
              {n.note !== undefined && <span className="tree-note">{n.note}</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
