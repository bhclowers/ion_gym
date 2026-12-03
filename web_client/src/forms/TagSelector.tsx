// The tag selector: what is selected shows as removable tags, and an add box
// lists and filters the options not yet chosen (type to filter, pick or press
// Enter to add). With nothing selected it says what that means. The ordered
// variant (a DC ladder, a traveling wave's electrodes) numbers the tags and
// moves each earlier or later. An option that cannot be added is listed
// with the reason, and typing it says why. One component for every
// selection of deck values.

import { IconChevronLeft, IconChevronRight, IconX } from "@tabler/icons-react";
import { useId, useState } from "react";

export interface TagOption {
  value: string;
  // What the tag and the list show, e.g. "120 Da".
  label: string;
  // A second line in the list, e.g. "60 ions".
  detail?: string;
  // Why it cannot be added, e.g. "in ladder other"; absent when it can.
  disabledReason?: string | null;
}

export interface TagSelectorProps {
  // The accessible name of the selection, e.g. "Masses".
  label: string;
  options: TagOption[];
  value: string[];
  onChange: (next: string[]) => void;
  // What an empty selection means, e.g. "All masses (2)".
  emptyText: string;
  // Set when there is nothing to choose from, with the reason.
  disabledWhy?: string | null;
  // The order matters: numbered tags that move earlier or later.
  ordered?: boolean;
  // The add box's placeholder.
  addLabel?: string;
  // The add box's id, for a visible label that names the selection.
  id?: string;
}

function moved(items: string[], i: number, by: number): string[] {
  const j = i + by;
  if (j < 0 || j >= items.length) return items;
  const next = [...items];
  [next[i], next[j]] = [next[j] as string, next[i] as string];
  return next;
}

export function TagSelector({ label, options, value, onChange, emptyText, disabledWhy = null, ordered = false, addLabel = "Add…", id }: TagSelectorProps) {
  const listId = useId();
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const labelOf = (v: string) => options.find((o) => o.value === v)?.label ?? v;
  const remaining = options.filter((o) => !value.includes(o.value));

  // A typed or picked entry is added when it names a remaining option, by
  // its value or its label; one that cannot be added says why.
  const tryAdd = (entry: string, fromEnter: boolean) => {
    const t = entry.trim();
    const hit = remaining.find((o) => o.value === t || o.label === t);
    if (hit !== undefined && (hit.disabledReason ?? null) !== null) {
      setText(entry);
      setProblem(`${hit.label} cannot be added: ${hit.disabledReason}`);
      return;
    }
    if (hit !== undefined) {
      onChange([...value, hit.value]);
      setText("");
      setProblem(null);
      return;
    }
    setText(entry);
    if (fromEnter && t !== "") setProblem(`"${t}" is not one of ${remaining.map((o) => o.label).join(", ") || "the remaining choices (all are chosen)"}`);
    else setProblem(null);
  };

  if (disabledWhy !== null) {
    return (
      <div className="tag-selector" role="group" aria-label={label} aria-disabled="true">
        <span className="muted">{disabledWhy}</span>
      </div>
    );
  }

  const tag = (v: string, i: number) => (
    <>
      {ordered && <span className="tag-index num">{i + 1}</span>}
      <span className="tag-label">{labelOf(v)}</span>
      {!options.some((o) => o.value === v) && <span className="muted small"> (not among the choices)</span>}
      {ordered && (
        <>
          <button
            type="button"
            className="tag-remove"
            aria-label={`Move ${labelOf(v)} earlier`}
            aria-disabled={i === 0 || undefined}
            onClick={() => i > 0 && onChange(moved(value, i, -1))}
          >
            <IconChevronLeft aria-hidden="true" />
          </button>
          <button
            type="button"
            className="tag-remove"
            aria-label={`Move ${labelOf(v)} later`}
            aria-disabled={i === value.length - 1 || undefined}
            onClick={() => i < value.length - 1 && onChange(moved(value, i, 1))}
          >
            <IconChevronRight aria-hidden="true" />
          </button>
        </>
      )}
      <button type="button" className="tag-remove" aria-label={`Remove ${labelOf(v)}`} onClick={() => onChange(value.filter((x) => x !== v))}>
        <IconX aria-hidden="true" />
      </button>
    </>
  );

  return (
    <div className="tag-selector" role="group" aria-label={label}>
      {value.length === 0 && <span className="muted small tag-empty">{emptyText}</span>}
      {value.length > 0 &&
        (ordered ? (
          <ol className="tags" aria-label={`${label} order`}>
            {value.map((v, i) => (
              <li key={v} className="tag" data-member={v}>
                {tag(v, i)}
              </li>
            ))}
          </ol>
        ) : (
          <div className="tags">
            {value.map((v, i) => (
              <span key={v} className="tag" data-tag={v}>
                {tag(v, i)}
              </span>
            ))}
          </div>
        ))}
      {remaining.length > 0 && (
        <>
          <input
            id={id}
            className="tag-add"
            aria-label={`Add to ${label.toLowerCase()}`}
            list={listId}
            placeholder={addLabel}
            value={text}
            aria-invalid={problem !== null}
            onChange={(e) => tryAdd(e.target.value, false)}
            onKeyDown={(e) => {
              if (e.key !== "Enter") return;
              e.preventDefault();
              tryAdd(text, true);
            }}
          />
          <datalist id={listId}>
            {remaining.map((o) => (
              <option key={o.value} value={o.label}>
                {(o.disabledReason ?? null) !== null ? `cannot be added: ${o.disabledReason}` : o.detail}
              </option>
            ))}
          </datalist>
        </>
      )}
      {problem !== null && (
        <span role="alert" className="field-error small">
          {problem}
        </span>
      )}
    </div>
  );
}
