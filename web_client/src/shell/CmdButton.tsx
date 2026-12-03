import type { ReactNode } from "react";

export interface CmdButtonProps {
  // The registered command the button runs or opens (data-command), if any.
  command?: string;
  // A control that is not a registered command (data-action).
  action?: string;
  label: string;
  onClick: () => void;
  // When set, the button is shown disabled with this reason as its tooltip;
  // it stays focusable so the reason can be read.
  disabledReason?: string | null;
  className?: string;
  pressed?: boolean;
  children?: ReactNode;
  title?: string;
  // The control the command palette focuses for `command` when the section
  // has several (Fly › Flight: Options…, not Fly, which would fly on a
  // second Enter); data-palette-target.
  paletteTarget?: boolean;
}

export function CmdButton({ command, action, label, onClick, disabledReason = null, className, pressed, children, title, paletteTarget }: CmdButtonProps) {
  const disabled = disabledReason !== null;
  return (
    <button
      type="button"
      className={`btn ${className ?? ""}`}
      aria-label={label}
      aria-disabled={disabled || undefined}
      aria-pressed={pressed}
      data-command={command}
      data-action={action}
      data-palette-target={paletteTarget || undefined}
      title={disabled ? disabledReason : title}
      onClick={() => {
        if (!disabled) onClick();
      }}
    >
      {children ?? label}
    </button>
  );
}
