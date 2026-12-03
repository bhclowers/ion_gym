// Small shared pieces of the shell: kind badges, the modal dialog frame,
// and a value readout with its unit.

import { useEffect, useId, useRef, type ReactNode } from "react";
import { IconX } from "@tabler/icons-react";
import type { CommandInfo } from "../protocol/types";
import { KIND_HELP, kindsOf } from "../state/commands";

export const ICON_SIZE = 18;
export const ICON_STROKE = 1.6;

export function KindBadges({ info }: { info: CommandInfo }) {
  return (
    <span className="kinds">
      {kindsOf(info).map((k) => (
        <span key={k} className={`kind kind-${k}`} title={KIND_HELP[k]}>
          {k}
        </span>
      ))}
    </span>
  );
}

const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export interface DialogProps {
  title: ReactNode;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  role?: "dialog" | "alertdialog";
  className?: string;
  // The element to focus first (a selector inside the dialog).
  initialFocus?: string;
  // What Escape does when it is not closing the dialog (a step inside it,
  // such as the folder picker of board R21, goes back first); unset:
  // Escape closes.
  onEscape?: () => void;
}

// A modal dialog: focus moves in, Tab stays inside, Escape closes (or goes
// back a step, onEscape), and focus returns to where it was.
export function Dialog({ title, onClose, children, footer, role = "dialog", className, initialFocus, onEscape }: DialogProps) {
  const ref = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    const root = ref.current;
    const first = (initialFocus ? root?.querySelector<HTMLElement>(initialFocus) : null) ?? root?.querySelector<HTMLElement>(FOCUSABLE);
    first?.focus();
    return () => before?.focus?.();
  }, [initialFocus]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      (onEscape ?? onClose)();
      return;
    }
    if (e.key !== "Tab" || ref.current === null) return;
    const items = Array.from(ref.current.querySelectorAll<HTMLElement>(FOCUSABLE));
    const first = items[0];
    const last = items[items.length - 1];
    if (first === undefined || last === undefined) return;
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  };

  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={ref} role={role} aria-modal="true" aria-labelledby={titleId} className={`dialog ${className ?? ""}`} onKeyDown={onKeyDown}>
        <header className="dialog-head">
          <h2 id={titleId}>{title}</h2>
          <button type="button" className="icon-btn" aria-label="Close this dialog" onClick={onClose}>
            <IconX size={ICON_SIZE} stroke={ICON_STROKE} />
          </button>
        </header>
        <div className="dialog-body">{children}</div>
        {footer !== undefined && <footer className="dialog-foot">{footer}</footer>}
      </div>
    </div>
  );
}

export function UnitValue({ text, unit }: { text: string; unit: string | null }) {
  return (
    <span className="value">
      <span className="num">{text}</span>
      {unit !== null && <span className="unit"> {unit}</span>}
    </span>
  );
}
