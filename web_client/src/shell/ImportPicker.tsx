// The import picker (board R11 Deck files): drive.import_groups opens one
// dialog listing files.list's decks (the one file table, decks only); a row
// chosen, the engine's action ("Import drive groups") runs the command with
// its file. The action's label, its note and the reason it would refuse are
// files.list's; a refusal shows under the list and the dialog stays open.
// After an import, Drives › RF groups shows the engine's one-line summary
// (ImportSummary), with the refusals the deck then met.

import { useState } from "react";
import { useApp } from "../state/context";
import { useFiles, type FileRow } from "../state/files";
import { IMPORT_GROUPS } from "../state/store";
import { CmdButton } from "./CmdButton";
import { FileTable } from "./panels/FilesObjects";
import { Dialog } from "./ui";

type Status = { kind: "ready" } | { kind: "importing" } | { kind: "refused"; message: string };

function ImportPickerBody() {
  const close = useApp((s) => s.closeImportPicker);
  const send = useApp((s) => s.send);
  const setDriveImport = useApp((s) => s.setDriveImport);
  const { listing } = useFiles();
  const [chosen, setChosen] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "ready" });
  const decks = (listing?.files ?? []).filter((f) => f.kind === "deck");
  const row = decks.find((f) => f.path === chosen) ?? null;
  const action = row?.import_action ?? null;
  // the dialog is named by the engine's action, as every deck row words it
  const label = action?.label ?? decks.find((f) => f.import_action != null)?.import_action?.label ?? IMPORT_GROUPS;
  const why =
    status.kind === "importing"
      ? "importing"
      : row === null
        ? "choose a deck first"
        : action === null
          ? `files.list gives ${row.name} no import action`
          : action.disabled;

  const runImport = async () => {
    if (action === null || why !== null) return;
    setStatus({ kind: "importing" });
    const env = await send(action.command, action.args);
    if (!env.ok) {
      setStatus({ kind: "refused", message: env.message });
      return;
    }
    const r = env.result as { summary?: unknown; refusals?: unknown };
    const st = env.state;
    setDriveImport({
      summary: typeof r.summary === "string" ? r.summary : `${action.command} gave no summary`,
      refusals: Array.isArray(r.refusals) ? r.refusals.map(String) : [],
      deckSerial: st?.deck_serial ?? -1,
      historyLength: st?.history_length ?? -1,
    });
    close();
  };

  const noteOf = (f: FileRow, isChosen: boolean) => (f.import_action != null && (isChosen || f.loaded === true) ? f.import_action.note : null);

  const footer = (
    <>
      <span className="muted small dialog-foot-note" data-import-chosen>
        {row !== null ? row.name : "Choose a deck"}
      </span>
      <span className="spacer" />
      <button type="button" className="btn" onClick={close}>
        Cancel
      </button>
      <CmdButton command={IMPORT_GROUPS} label={status.kind === "importing" ? "Importing…" : label} className="btn-primary" disabledReason={why} onClick={() => void runImport()}>
        {status.kind === "importing" ? "Importing…" : label}
      </CmdButton>
    </>
  );

  return (
    <Dialog title={label} onClose={close} className="import-picker" footer={footer}>
      <p className="muted small">
        From a deck in the allowed folders (files.list): its RF groups and DC ladders replace the loaded deck's. Geometry, physics, integration and the source stay.
      </p>
      <FileTable fixedKind="deck" head={null} ariaLabel="Decks" pick={{ chosen, onChoose: (f) => setChosen(f.path), noteOf }} />
      {status.kind === "refused" && (
        <p className="field-error small" role="alert" data-import-refused>
          {status.message}
        </p>
      )}
    </Dialog>
  );
}

export function ImportPicker() {
  const open = useApp((s) => s.importPicker);
  return open ? <ImportPickerBody /> : null;
}

// Under the RF groups table: the last import's summary in the engine's
// words, while the deck it was made on is loaded; the refusals the deck met
// then, until the next edit (they are the import's, not the deck's now).
export function ImportSummary() {
  const imp = useApp((s) => s.driveImport);
  const serial = useApp((s) => s.state?.deck_serial ?? null);
  const history = useApp((s) => s.state?.history_length ?? null);
  if (imp === null || imp.deckSerial !== serial) return null;
  const fresh = imp.historyLength === history;
  return (
    <div className="import-summary" role="status" data-import-summary>
      <p className="small">{imp.summary}</p>
      {fresh && imp.refusals.length > 0 && (
        <ul className="small import-refusals">
          {imp.refusals.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
