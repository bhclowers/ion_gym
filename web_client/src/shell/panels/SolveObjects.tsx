// The Solve workspace's sections beyond its setter forms (board R6_Files):
// Grid, the pitch with its cost before Apply, and Saved fields, the file
// table of the fields in the allowed folders with Save field…. Both are
// built in FilesObjects with the other file surfaces. The field cache is its
// own dialog (shell/CacheDialog.tsx). Symmetry is a settings form
// (geometry.set_symmetry, filled by deck.values): the coordinates and a
// choice per axis, with the plane's position under a mirror.

import { SettingsForm } from "../../forms/SettingsForm";
import { useApp } from "../../state/context";
import { useDeckValues } from "../../state/queries";
import { CmdButton } from "../CmdButton";

export { GridSection, SavedFieldsSection } from "./FilesObjects";

const SYMMETRY = "geometry.set_symmetry";

// Solve › Symmetry: the deck's coordinates as the engine names them (deck.show
// coords_label), then the settings form. Where the deck's symmetry cannot be
// read (a deck built from a scene sets its planes in the scene), the engine's
// refusal stands in place of the controls, with a way to the JSON section it
// names.
export function SymmetrySettings() {
  const label = useApp((s) => s.deck?.coordsLabel ?? null);
  const current = useDeckValues(SYMMETRY, null);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const setSection = useApp((s) => s.setSection);
  if (current.problem !== null) {
    return (
      <section className="settings" aria-label={`Symmetry (${SYMMETRY})`} data-settings={SYMMETRY}>
        <p className="problem" role="alert">
          {current.problem}
        </p>
        <CmdButton
          action="open-json"
          label="Open I/O › JSON"
          onClick={() => {
            setWorkspace("load");
            setSection("load", "json");
          }}
        >
          Open I/O › JSON
        </CmdButton>
      </section>
    );
  }
  return (
    <>
      {label !== null && <p className="muted small">This deck: {label}.</p>}
      <SettingsForm command={SYMMETRY} title="Symmetry" />
    </>
  );
}
