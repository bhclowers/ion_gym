// Preferences' profile picker, at the top of the dialog above the sections:
// the viewer's preference profiles, kept by the engine in one file on this
// computer (prefs.*). One row: Profile (a select naming each profile;
// choosing one switches to it, its preferences and layout applied at once),
// then New…, Rename…, Duplicate, Delete…, Export… and Import…. A step
// (a name to type, the confirmation of a delete, a file to write or read)
// takes the row under it and goes back on Escape; Duplicate acts at once.
// Under them, one status line in the engine's words: what the last command
// did, or its refusal; and when the preferences file cannot be used, the
// engine's problem with Set the file aside (prefs.reset).
//
// Its states: reading (before the engine answers; every control disabled
// with the reason), could not read (the reason; changes apply to this page
// only), ready, busy (a command sent: the controls disabled until it
// answers), a step open, a refusal (under the step or the row, the step
// kept), the file unusable (the problem, Set the file aside; the other
// controls disabled with the reason).
//
// Every label and help text of an argument is the engine's (the commands'
// schemas: x-label, description); the buttons' tooltips are the commands'
// summaries. A dialog's commands answer in the dialog (CHARTER_ui 2a): the
// store's profileCommand sends them and the outcome shows here.

import { useId, useState, type KeyboardEvent, type ReactNode } from "react";
import type { Envelope } from "../protocol/types";
import { useApp } from "../state/context";
import {
  ACTIVATE_PROFILE,
  DELETE_PROFILE,
  DUPLICATE_PROFILE,
  EXPORT_PROFILE,
  IMPORT_PROFILE,
  NEW_PROFILE,
  RENAME_PROFILE,
  RESET_PROFILES,
  activeName,
} from "../state/profiles";
import { CmdButton } from "./CmdButton";
import { HelpTip } from "./HelpTip";

type Step =
  | { kind: "new"; text: string }
  | { kind: "rename"; text: string }
  | { kind: "delete" }
  | { kind: "export"; text: string; replace: boolean }
  | { kind: "import"; text: string };

type Status = { tone: "note" | "refused"; text: string } | null;

// An argument's label and help in the engine's schema; the argument's name
// as code when the engine gives no label.
function useArg(command: string, arg: string): { label: string; help: string | null } {
  const prop = useApp((s) => s.command(command)?.schema.properties[arg]);
  return { label: prop?.["x-label"] ?? arg, help: prop?.description ?? null };
}

function useSummary(command: string): string | undefined {
  return useApp((s) => s.command(command)?.summary);
}

// The engine's note on an answer, or the answer's command when it gives none.
function noteOf(env: Envelope): string {
  if (!env.ok) return env.message;
  const r = env.result as { note?: unknown } | null;
  return typeof r?.note === "string" ? r.note : `${env.command}: done`;
}

// One text field of a step with its engine label and help, and the step's
// action beside it.
function StepField({
  label,
  help,
  value,
  onChange,
  wide,
  children,
}: {
  label: string;
  help: string | null;
  value: string;
  onChange: (v: string) => void;
  wide?: boolean;
  children?: ReactNode;
}) {
  const id = useId();
  return (
    <div className="pref-row">
      <label htmlFor={id} className="pref-label">
        {label}
      </label>
      {help !== null && <HelpTip label={label} text={help} cost={null} />}
      <input id={id} className={wide ? "profile-path" : undefined} value={value} onChange={(e) => onChange(e.target.value)} autoFocus />
      {children}
    </div>
  );
}

export function ProfilePicker() {
  const profiles = useApp((s) => s.profiles);
  const readProblem = useApp((s) => s.profilesProblem);
  const profileCommand = useApp((s) => s.profileCommand);
  const [step, setStep] = useState<Step | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<Status>(null);
  const selectId = useId();
  const profileArg = useArg(ACTIVATE_PROFILE, "profile");
  const newName = useArg(NEW_PROFILE, "name");
  const renameName = useArg(RENAME_PROFILE, "name");
  const exportPath = useArg(EXPORT_PROFILE, "path");
  const exportReplace = useArg(EXPORT_PROFILE, "replace");
  const importPath = useArg(IMPORT_PROFILE, "path");
  const tips = {
    new: useSummary(NEW_PROFILE),
    rename: useSummary(RENAME_PROFILE),
    duplicate: useSummary(DUPLICATE_PROFILE),
    delete: useSummary(DELETE_PROFILE),
    export: useSummary(EXPORT_PROFILE),
    import: useSummary(IMPORT_PROFILE),
    reset: useSummary(RESET_PROFILES),
  };

  const send = async (name: string, args: Record<string, unknown>, keepStep: boolean) => {
    setBusy(true);
    const env = await profileCommand(name, args);
    setBusy(false);
    setStatus({ tone: env.ok ? "note" : "refused", text: noteOf(env) });
    // a refusal keeps the step, so the name or the file can be changed
    if (env.ok || !keepStep) setStep(null);
  };

  // Escape inside a step goes back to the row, not out of Preferences.
  const onStepKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return;
    e.stopPropagation();
    setStep(null);
  };

  const fileProblem = profiles?.problem ?? null;
  const why =
    profiles === null
      ? (readProblem !== null ? `the profiles could not be read: ${readProblem}` : "reading the profiles")
      : busy
        ? "waiting for the engine"
        : fileProblem !== null
          ? "the preferences file cannot be used; set it aside first"
          : null;
  const active = profiles?.active ?? "";
  const name = profiles === null ? "" : activeName(profiles);
  const cancel = (
    <button type="button" className="btn" onClick={() => setStep(null)}>
      Cancel
    </button>
  );

  const stepRow = (s: Step): ReactNode => {
    if (s.kind === "new" || s.kind === "rename") {
      const arg = s.kind === "new" ? newName : renameName;
      const go = () =>
        void (s.kind === "new" ? send(NEW_PROFILE, { name: s.text }, true) : send(RENAME_PROFILE, { profile: active, name: s.text }, true));
      return (
        <StepField label={arg.label} help={arg.help} value={s.text} onChange={(text) => setStep({ ...s, text })}>
          <CmdButton command={s.kind === "new" ? NEW_PROFILE : RENAME_PROFILE} label={s.kind === "new" ? "Make profile" : "Rename"} className="btn-primary" disabledReason={busy ? "waiting for the engine" : s.text.trim() === "" ? "type a name first" : null} onClick={go} />
          {cancel}
        </StepField>
      );
    }
    if (s.kind === "delete") {
      return (
        <div className="pref-row" role="group" aria-label="Delete profile">
          <span>
            Delete the profile {name}? Its preferences and layout cannot be got back; Export keeps a copy.
          </span>
          <CmdButton command={DELETE_PROFILE} label={`Delete ${name}`} className="btn-danger" disabledReason={busy ? "waiting for the engine" : null} onClick={() => void send(DELETE_PROFILE, { profile: active }, true)} />
          {cancel}
        </div>
      );
    }
    if (s.kind === "export") {
      return (
        <StepField label={exportPath.label} help={exportPath.help} value={s.text} onChange={(text) => setStep({ ...s, text })} wide>
          <label className="radio">
            <input type="checkbox" checked={s.replace} onChange={(e) => setStep({ ...s, replace: e.target.checked })} /> {exportReplace.label}
          </label>
          <CmdButton command={EXPORT_PROFILE} label="Export" className="btn-primary" disabledReason={busy ? "waiting for the engine" : s.text.trim() === "" ? "type a file first" : null} onClick={() => void send(EXPORT_PROFILE, { profile: active, path: s.text.trim(), ...(s.replace ? { replace: true } : {}) }, true)} />
          {cancel}
        </StepField>
      );
    }
    return (
      <StepField label={importPath.label} help={importPath.help} value={s.text} onChange={(text) => setStep({ ...s, text })} wide>
        <CmdButton command={IMPORT_PROFILE} label="Import" className="btn-primary" disabledReason={busy ? "waiting for the engine" : s.text.trim() === "" ? "type a file first" : null} onClick={() => void send(IMPORT_PROFILE, { path: s.text.trim() }, true)} />
        {cancel}
      </StepField>
    );
  };

  return (
    <fieldset className="pref prefs-profile" data-prefs-profile="">
      <legend>{profileArg.label}</legend>
      <div className="pref-row">
        <select
          id={selectId}
          aria-label={profileArg.label}
          value={active}
          aria-disabled={why !== null || undefined}
          disabled={profiles === null}
          title={why ?? undefined}
          onChange={(e) => {
            if (why === null && e.target.value !== active) void send(ACTIVATE_PROFILE, { profile: e.target.value }, false);
          }}
        >
          {(profiles?.profiles ?? []).map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        {profileArg.help !== null && <HelpTip label={profileArg.label} text={profileArg.help} cost={null} />}
        <CmdButton command={NEW_PROFILE} label="New…" title={tips.new} disabledReason={why} onClick={() => setStep({ kind: "new", text: "" })} />
        <CmdButton command={RENAME_PROFILE} label="Rename…" title={tips.rename} disabledReason={why} onClick={() => setStep({ kind: "rename", text: name })} />
        <CmdButton command={DUPLICATE_PROFILE} label="Duplicate" title={tips.duplicate} disabledReason={why} onClick={() => void send(DUPLICATE_PROFILE, { profile: active }, false)} />
        <CmdButton
          command={DELETE_PROFILE}
          label="Delete…"
          title={tips.delete}
          disabledReason={why ?? ((profiles?.profiles.length ?? 0) < 2 ? `${name} is the only profile; one is always kept` : null)}
          onClick={() => setStep({ kind: "delete" })}
        />
        <CmdButton command={EXPORT_PROFILE} label="Export…" title={tips.export} disabledReason={why} onClick={() => setStep({ kind: "export", text: profiles?.export_path ?? "", replace: false })} />
        <CmdButton command={IMPORT_PROFILE} label="Import…" title={tips.import} disabledReason={why} onClick={() => setStep({ kind: "import", text: "" })} />
      </div>
      {step !== null && (
        <div className="profile-step" onKeyDown={onStepKey}>
          {stepRow(step)}
        </div>
      )}
      {fileProblem !== null && (
        <div className="pref-row">
          <p className="problem" role="alert" data-profile-problem="">
            {fileProblem}
          </p>
          <CmdButton command={RESET_PROFILES} label="Set the file aside" title={tips.reset} disabledReason={busy ? "waiting for the engine" : null} onClick={() => void send(RESET_PROFILES, {}, false)} />
        </div>
      )}
      {profiles === null && readProblem !== null && (
        <p className="problem" role="alert">
          The profiles could not be read: {readProblem}. Changes apply to this page only.
        </p>
      )}
      {status !== null && (
        <p className={status.tone === "refused" ? "field-error small" : "pref-note"} role={status.tone === "refused" ? "alert" : "status"} data-profile-status="">
          {status.text}
        </p>
      )}
    </fieldset>
  );
}
