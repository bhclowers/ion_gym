// The engine's refusal of what a form sent, at the form's foot, when it
// names none of the form's fields (a refusal of one field shows under it).
// The same in every form that shows its own refusals: the settings form,
// the command form and the builders.

export function RefusalFoot({ text }: { text: string | null }) {
  if (text === null) return null;
  return (
    <p role="alert" className="field-error form-refusal" data-refusal="">
      {text}
    </p>
  );
}
