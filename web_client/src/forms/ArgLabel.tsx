// An argument's name where a person reads it (a form label, a table head):
// the engine's label, or, when the engine gives none, the argument's own
// name in monospace, so a missing label is visible rather than invented.

import type { FieldModel } from "./schema";

export function ArgLabel({ f }: { f: FieldModel }) {
  if (f.label !== null) return <span className="field-name">{f.label}</span>;
  return (
    <code className="field-name arg-name" title="the engine gives this argument no label">
      {f.name}
    </code>
  );
}
