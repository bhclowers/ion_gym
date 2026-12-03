// Add by name: a name pattern and Add matching, in every builder that takes
// one (the DC ladder builder and each ladder's card, the traveling-wave
// builder). The builder's command matches the pattern in its dry run
// (drive.build_dc_ladder, drive.build_tw): the engine says how many matched,
// which it added and which it left out and why; the client appends what was
// added. One component for the pattern (charter 2a), the matching the
// engine's (match_names).

import { useId, useState } from "react";
import { ArgLabel } from "../../forms/ArgLabel";
import { fieldsOf, labelText } from "../../forms/schema";
import { useApp } from "../../state/context";
import type { Raw } from "../../state/deck";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";

export interface Said {
  text: string;
  tone: string;
}

// A line the engine says ({text, tone}), or null when it says none.
export function saidOf(v: unknown): Said | null {
  if (typeof v !== "object" || v === null) return null;
  const o = v as Record<string, unknown>;
  return typeof o["text"] === "string" ? { text: o["text"], tone: typeof o["tone"] === "string" ? o["tone"] : "plain" } : null;
}

// A line in the engine's words, in its tone (the match, a ladder's order).
export function SaidLine({ said, className }: { said: Said | null; className: string }) {
  if (said === null) return null;
  return (
    <p className={`said-line ${className}`} data-tone={said.tone} role="status" aria-live="polite">
      {said.text}
    </p>
  );
}

// `command` is the builder's command, asked with its dry run and the
// pattern; `args` are the other arguments it needs for the match (a DC
// ladder's name). The pattern's label and help are the command's. `hint`
// shows the help under the box as well as in its "?".
export function AddByName({
  command,
  args,
  picked,
  onAdd,
  hint,
  buttonLabel,
}: {
  command: string;
  args: Raw;
  picked: string[];
  onAdd: (added: string[]) => void;
  hint: boolean;
  buttonLabel: string;
}) {
  const send = useApp((s) => s.send);
  const info = useApp((s) => s.command(command));
  const f = info === undefined ? undefined : fieldsOf(info.schema).find((x) => x.name === "pattern");
  const id = useId();
  const [pattern, setPattern] = useState("");
  const [said, setSaid] = useState<Said | null>(null);
  const [busy, setBusy] = useState(false);
  if (info === undefined) return <p className="problem">{command} is not in the engine's command registry.</p>;
  if (f === undefined) return <p className="problem">{command} takes no name pattern.</p>;
  const add = async () => {
    if (pattern === "" || busy) return;
    setBusy(true);
    const env = await send(command, { ...args, electrodes: picked, pattern, dry_run: true });
    setBusy(false);
    if (!env.ok) {
      setSaid({ text: env.message, tone: "err" });
      return;
    }
    const answer = env.result as { added?: unknown; said?: unknown };
    onAdd(Array.isArray(answer.added) ? answer.added.filter((a): a is string => typeof a === "string") : []);
    setSaid(saidOf(answer.said));
  };
  return (
    <div className="by-name" data-field="pattern">
      <span className="by-name-label">
        <label htmlFor={id}>
          <ArgLabel f={f} />
        </label>{" "}
        <HelpTip label={labelText(f)} text={f.help} cost={null} />
      </span>
      <span className="by-name-row">
        <input
          id={id}
          name="pattern"
          type="text"
          autoComplete="off"
          spellCheck={false}
          className="by-name-pattern"
          value={pattern}
          onChange={(e) => setPattern(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              void add();
            } else if (e.key === "Escape") {
              setPattern("");
            }
          }}
        />
        <CmdButton
          command={command}
          label={buttonLabel}
          disabledReason={busy ? "asking the engine" : pattern === "" ? "type a pattern first" : null}
          onClick={() => void add()}
        >
          Add matching
        </CmdButton>
      </span>
      {hint && f.help !== null && <span className="field-hint">{f.help}</span>}
      <SaidLine said={said} className="by-name-said" />
    </div>
  );
}
