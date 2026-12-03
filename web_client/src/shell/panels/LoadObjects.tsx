// The I/O workspace's sections, as on the R2_Load board: the shipped
// example decks (deck.examples) as a short list (CHARTER_ui 2a): each
// deck's name and description cut to one line, its coordinates, and a "?"
// with the details and, from deck.check, its solve size and cost before it
// is loaded (R6_Files); Find filters by name and description; select a deck and
// Load, or double-click it (deck.load; the deck opens in Drives). Then an
// upload of a deck with its meshes (opened from I/O › Files, R6_Files),
// and the outline of the loaded deck under Deck.

import { IconUpload } from "@tabler/icons-react";
import { useEffect, useId, useState } from "react";
import { formatNumber } from "../../format";
import type { ExampleDeck } from "../../protocol/types";
import { useApp } from "../../state/context";
import type { DeckCheck } from "../../state/files";
import { queryKey } from "../../state/store";
import { Browser } from "../Browser";
import { CmdButton } from "../CmdButton";
import { HelpTip } from "../HelpTip";
import { ICON_SIZE, ICON_STROKE } from "../ui";
import { Properties } from "./Properties";

export function Upload() {
  const upload = useApp((s) => s.upload);
  const inputId = useId();
  const [files, setFiles] = useState<File[]>([]);
  return (
    <section className="panel-section upload" aria-label="Upload a deck">
      <h3 className="section-title">Upload a deck</h3>
      <p className="muted small">One deck .json and the .stl meshes it names. The server installs the meshes and loads the deck with deck.load_json.</p>
      <div className="upload-row">
        <label htmlFor={inputId} className="sr-only">
          Deck and mesh files
        </label>
        <input id={inputId} type="file" multiple accept=".json,.stl,application/json" onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
        <CmdButton
          command="deck.load_json"
          action="upload"
          label="Load and commit"
          className="btn-primary"
          disabledReason={files.length === 0 ? "choose a deck .json (and its .stl meshes) first" : null}
          onClick={() => void upload(files)}
        >
          <IconUpload size={ICON_SIZE} stroke={ICON_STROKE} /> Load and commit
        </CmdButton>
      </div>
      {files.length > 0 && <p className="muted small">Chosen: {files.map((f) => f.name).join(", ")}</p>}
    </section>
  );
}

// A deck's coordinates as the engine names them for display ("r-z"), or
// its coordinate code when it names none.
function coordsOf(ex: ExampleDeck): string | null {
  return typeof ex.coords_label === "string" && ex.coords_label !== "" ? ex.coords_label : (ex.coords ?? null);
}

// The question that sizes an example without loading it: deck.check of its
// file (a read; nothing is loaded, solved or flown).
function costArgs(ex: ExampleDeck) {
  return { path: ex.path };
}

// An example's solve size and cost, as deck.check gives it (R6_Files: the
// "?" gains the cost before the deck is loaded), in the engine's words: its
// sizing line; or why it is not sized, with the refusal or parse error; or
// the check's own refusal. An answer stays shown while the check is read
// again after a deck edit (the store re-reads queries per edit; a shipped
// example is read-only, so its answer does not change).
function ExampleCost({ ex }: { ex: ExampleDeck }) {
  const entry = useApp((s) => s.queries[queryKey("deck.check", costArgs(ex))]);
  if (entry?.status === "error") {
    return (
      <span className="deck-details-cost field-error" data-cost="refused">
        {entry.problem}
      </span>
    );
  }
  const check = entry?.result as DeckCheck | undefined;
  if (check === undefined) {
    return (
      <span className="deck-details-cost muted" data-cost="checking">
        deck.check: checking…
      </span>
    );
  }
  if (check.size !== null) {
    return (
      <span className="deck-details-cost" data-cost="sized">
        {check.size.text}
      </span>
    );
  }
  const reason = check.refusal ?? check.problems.find((p) => p.kind !== "advisory")?.text ?? null;
  return (
    <span className="deck-details-cost field-error" data-cost="not-sized">
      <span>{check.size_why}</span>
      {reason !== null && <span>{reason}</span>}
    </span>
  );
}

// A deck's details, shown by its "?" on hover and keyboard focus: the full
// name, the description, coordinates, depth and file, as the engine lists
// them, and its solve size and cost (deck.check).
function DeckDetails({ ex, precision }: { ex: ExampleDeck; precision: number }) {
  return (
    <span className="deck-details">
      <span className="deck-details-name">{ex.name}</span>
      <span className="deck-details-summary">{ex.summary}</span>
      <span className="deck-details-key">Coordinates</span>
      <span>{coordsOf(ex) ?? <span className="null">not given</span>}</span>
      <span className="deck-details-key">Depth</span>
      <span>{typeof ex.depth_mm === "number" ? `${formatNumber(ex.depth_mm, precision)} mm` : <span className="null">not given</span>}</span>
      <span className="deck-details-key">File</span>
      <span className="deck-details-file">{ex.rel}</span>
      <span className="deck-details-key">Size</span>
      <ExampleCost ex={ex} />
    </span>
  );
}

// What Find matches: the name and the description.
function matchesFind(ex: ExampleDeck, find: string): boolean {
  const t = find.trim().toLowerCase();
  return t === "" || ex.name.toLowerCase().includes(t) || ex.summary.toLowerCase().includes(t);
}

export function Examples() {
  const examples = useApp((s) => s.examples);
  const problem = useApp((s) => s.examplesProblem);
  const refresh = useApp((s) => s.refreshExamples);
  const run = useApp((s) => s.run);
  const started = useApp((s) => s.started);
  const precision = useApp((s) => s.prefs.precision);
  const loaded = useApp((s) => s.state?.deck ?? null);
  const ensure = useApp((s) => s.ensureQuery);
  const [find, setFind] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const listId = useId();

  useEffect(() => {
    if (started && examples === null && problem === null) void refresh();
  }, [started, examples, problem, refresh]);

  const all = examples ?? [];
  const shown = all.filter((ex) => matchesFind(ex, find));
  // The selection starts on the loaded deck when it is listed.
  const selectedPath = picked ?? all.find((ex) => ex.name === loaded)?.path ?? null;
  const selected = shown.find((ex) => ex.path === selectedPath) ?? null;
  // An example's cost is read when it is selected or its "?" opens, one
  // deck at a time, never for the whole list.
  const checkCost = (ex: ExampleDeck) => void ensure("deck.check", costArgs(ex));
  const selectedForCost = selected?.path ?? null;
  useEffect(() => {
    if (selectedForCost !== null) void ensure("deck.check", { path: selectedForCost });
  }, [selectedForCost, ensure]);
  const load = (ex: ExampleDeck) => void run("deck.load", { path: ex.path });
  const optionId = (ex: ExampleDeck) => `${listId}-${all.indexOf(ex)}`;

  // Up and Down move the selection, Home and End go to the ends, Enter loads.
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (shown.length === 0) return;
    const i = selected === null ? -1 : shown.indexOf(selected);
    let next: ExampleDeck | undefined;
    if (e.key === "ArrowDown") next = shown[Math.min(shown.length - 1, i + 1)];
    else if (e.key === "ArrowUp") next = shown[Math.max(0, i - 1)];
    else if (e.key === "Home") next = shown[0];
    else if (e.key === "End") next = shown[shown.length - 1];
    else if (e.key === "Enter" && selected !== null) {
      e.preventDefault();
      load(selected);
      return;
    } else return;
    e.preventDefault();
    if (next !== undefined) {
      setPicked(next.path);
      document.getElementById(optionId(next))?.scrollIntoView?.({ block: "nearest" });
    }
  };

  return (
    <section className="panel-section examples-section" aria-label="Shipped examples">
      <div className="examples-head">
        <span className="muted small">
          {examples === null ? "" : shown.length === all.length ? `${all.length} shipped decks` : `${shown.length} of ${all.length} shipped decks`}
        </span>
        <span className="spacer" />
        <input type="search" aria-label="Find a deck" placeholder="Find" value={find} onChange={(e) => setFind(e.target.value)} />
      </div>
      {problem !== null && (
        <div className="problem" role="alert">
          The example list could not be read: {problem}{" "}
          <CmdButton command="deck.examples" label="Read the example list again" className="btn-cmd" onClick={() => void refresh()}>
            Try again
          </CmdButton>
        </div>
      )}
      {examples === null && problem === null && <p className="muted">Reading the example list.</p>}
      {examples !== null && all.length === 0 && <p className="muted">The engine lists no shipped examples.</p>}
      {examples !== null && all.length > 0 && shown.length === 0 && <p className="muted">No deck matches "{find}".</p>}
      {shown.length > 0 && (
        <ul
          className="examples"
          role="listbox"
          aria-label="Example decks"
          tabIndex={0}
          aria-activedescendant={selected !== null ? optionId(selected) : undefined}
          onKeyDown={onKeyDown}
        >
          {shown.map((ex) => (
            <li
              key={ex.path}
              id={optionId(ex)}
              role="option"
              aria-selected={ex === selected}
              data-example={ex.rel}
              className={`example-row${ex === selected ? " selected" : ""}${ex.name === loaded ? " current" : ""}`}
              onClick={() => setPicked(ex.path)}
              onDoubleClick={() => load(ex)}
            >
              <div className="example-text">
                <span className="example-name">{ex.name}</span>
                <span className="example-summary">{ex.summary}</span>
                {typeof ex.problem === "string" && <span className="field-error small">{ex.problem}</span>}
              </div>
              {coordsOf(ex) !== null && <span className="coords-badge">{coordsOf(ex)}</span>}
              <HelpTip
                label={ex.name}
                text={null}
                cost={null}
                buttonLabel={`Details of ${ex.name}`}
                body={<DeckDetails ex={ex} precision={precision} />}
                onOpen={() => checkCost(ex)}
              />
            </li>
          ))}
        </ul>
      )}
      <div className="examples-foot">
        <span className="muted small examples-selected">{selected === null ? "No deck selected" : `Selected: ${selected.name}`}</span>
        <CmdButton
          command="deck.load"
          label={selected === null ? "Load" : `Load ${selected.name}`}
          className="btn-primary"
          disabledReason={selected === null ? "select a deck in the list first" : null}
          onClick={() => selected !== null && load(selected)}
        >
          Load
        </CmdButton>
      </div>
    </section>
  );
}

export function Outline() {
  const [open, setOpen] = useState(true);
  const selection = useApp((s) => s.selection);
  return (
    <section className="panel-section" aria-label="Outline">
      <button type="button" className="panel-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        Outline
      </button>
      {open && (
        <>
          <Browser />
          {selection !== null && <Properties selection={selection} />}
        </>
      )}
    </section>
  );
}
