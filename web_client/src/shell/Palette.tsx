// The command palette (Ctrl+K / Cmd+K): the workspaces with their keys
// ("Go to Solve", 3), then every registered command but the View's own
// (view.*), with its summary and kinds. Choosing a command goes to the
// section whose own controls send it and focuses that control (its row
// names the place), or to the dialog that holds it; a command no section has
// a control of opens its form.

import { useId, useMemo, useState } from "react";
import type { CommandInfo } from "../protocol/types";
import { useApp } from "../state/context";
import { WORKSPACES, WORKSPACE_LABEL, isViewPaneCommand, paletteCommands, paletteDestination, paletteRoute, workspaceKey, type WorkspaceId } from "../state/workspaces";
import { Dialog, KindBadges } from "./ui";

type Item = { kind: "workspace"; ws: WorkspaceId; text: string } | { kind: "command"; info: CommandInfo; text: string; dest: string | null };

function matches(text: string, query: string): boolean {
  const terms = query.toLowerCase().split(/\s+/).filter((t) => t !== "");
  const lower = text.toLowerCase();
  return terms.every((t) => lower.includes(t));
}

export function filterCommands(commands: CommandInfo[], query: string): CommandInfo[] {
  return commands.filter((c) => matches(`${c.name} ${c.summary}`, query));
}

function itemsFor(commands: CommandInfo[], query: string): Item[] {
  const places: Item[] = WORKSPACES.map((ws) => ({ kind: "workspace", ws, text: `Go to ${WORKSPACE_LABEL[ws]}` }));
  const cmds: Item[] = paletteCommands(commands).map((info) => ({ kind: "command", info, text: `${info.name} ${info.summary}`, dest: paletteDestination(paletteRoute(info.name)) }));
  return [...places, ...cmds].filter((it) => matches(it.text, query));
}

export function Palette() {
  const open = useApp((s) => s.open.palette);
  const registry = useApp((s) => s.registry);
  const setOpen = useApp((s) => s.setOpen);
  const goToCommand = useApp((s) => s.goToCommand);
  const openWorkspace = useApp((s) => s.openWorkspace);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const listId = useId();
  const items = useMemo(() => itemsFor(registry, query), [registry, query]);
  const viewOwn = useMemo(() => registry.filter((c) => isViewPaneCommand(c.name)).length, [registry]);

  if (!open) return null;
  const close = () => {
    setOpen("palette", false);
    setQuery("");
    setIndex(0);
  };
  const choose = (it: Item | undefined) => {
    if (it === undefined) return;
    close();
    // Go to a workspace is its key: the parameters shown
    if (it.kind === "workspace") openWorkspace(it.ws);
    else goToCommand(it.info.name);
  };
  const at = Math.min(index, Math.max(0, items.length - 1));
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") setIndex(Math.min(items.length - 1, at + 1));
    else if (e.key === "ArrowUp") setIndex(Math.max(0, at - 1));
    else if (e.key === "Enter") choose(items[at]);
    else return;
    e.preventDefault();
  };
  const commandCount = items.filter((it) => it.kind === "command").length;

  return (
    <Dialog title="Commands" onClose={close} className="palette" initialFocus="input">
      <input
        className="palette-input"
        role="combobox"
        aria-label="Find a command or a workspace"
        aria-expanded="true"
        aria-controls={listId}
        aria-activedescendant={items[at] ? `${listId}-${at}` : undefined}
        placeholder="Find a command by name or summary, or a workspace"
        value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          setIndex(0);
        }}
        onKeyDown={onKeyDown}
      />
      <p className="muted small" aria-live="polite">
        {commandCount} of {registry.length} commands
      </p>
      <ul id={listId} role="listbox" aria-label="Matches" className="palette-list">
        {items.map((it, i) => (
          <li
            key={it.kind === "workspace" ? `ws:${it.ws}` : it.info.name}
            id={`${listId}-${i}`}
            role="option"
            aria-selected={i === at}
            data-command={it.kind === "command" ? it.info.name : undefined}
            data-workspace={it.kind === "workspace" ? it.ws : undefined}
            className={i === at ? "active" : undefined}
            onMouseEnter={() => setIndex(i)}
            onClick={() => choose(it)}
          >
            {it.kind === "workspace" ? (
              <div className="palette-row">
                <span>{it.text}</span>
                <kbd className="key-hint">{workspaceKey(it.ws)}</kbd>
              </div>
            ) : (
              <>
                <div className="palette-row">
                  <code>{it.info.name}</code>
                  <KindBadges info={it.info} />
                  {it.dest !== null && (
                    <span className="palette-dest" data-dest>
                      {it.dest}
                    </span>
                  )}
                </div>
                <div className="muted small">{it.info.summary}</div>
              </>
            )}
          </li>
        ))}
      </ul>
      {viewOwn > 0 && <p className="muted small">Not listed: the {viewOwn} commands the View sends (view.*).</p>}
    </Dialog>
  );
}
