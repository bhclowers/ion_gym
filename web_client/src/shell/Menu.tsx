// The top bar's menus (File, the ion_gym menu on the 'ig' badge): a button
// and the list of actions under it, one component for both. The list opens
// on a click, Enter or Space and puts the focus on its first item that can
// be used; the Up and Down arrows move through the items; Escape closes it
// with the focus back on its button; a pointer-down anywhere outside it and
// its button closes it (the focus stays where the pointer went). Choosing an
// item closes the list, puts the focus back on the button (so a dialog the
// item opens returns the focus there) and runs the item. An item that
// cannot be used now reads disabled, with its reason as its tooltip.

import { useEffect, useRef, useState, type ReactNode } from "react";

export interface MenuItem {
  label: string;
  // The shortcut, as the menu shows it ("Ctrl O").
  key?: string;
  note?: string;
  // Why the item cannot be used now, or null.
  disabled: string | null;
  go: () => void;
  // The registered command the item runs or opens (data-command), if any.
  command?: string;
  // An item that is not a registered command (data-action).
  action?: string;
}

export type MenuEntry = MenuItem | "sep";

export interface MenuProps {
  // The list's accessible name.
  name: string;
  // The wrapper's and the button's classes.
  className: string;
  buttonClass: string;
  // The button's accessible name, when its content does not give one.
  buttonLabel?: string;
  title: string;
  button: ReactNode;
  items: MenuEntry[];
  // Shown after the button (a problem line).
  children?: ReactNode;
}

export function Menu({ name, className, buttonClass, buttonLabel, title, button, items, children }: MenuProps) {
  const [open, setOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    menuRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not([aria-disabled="true"])')?.focus();
    // in the capture phase, so a surface that keeps its pointer events to
    // itself (a view's plot) still closes the list
    const onDown = (e: PointerEvent) => {
      const t = e.target instanceof Node ? e.target : null;
      if (t !== null && (menuRef.current?.contains(t) === true || buttonRef.current?.contains(t) === true)) return;
      setOpen(false);
    };
    document.addEventListener("pointerdown", onDown, true);
    return () => document.removeEventListener("pointerdown", onDown, true);
  }, [open]);

  const close = () => {
    setOpen(false);
    buttonRef.current?.focus();
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const list = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]') ?? []);
    const i = list.indexOf(document.activeElement as HTMLButtonElement);
    list[(i + (e.key === "ArrowDown" ? 1 : list.length - 1)) % list.length]?.focus();
  };

  return (
    <div className={className}>
      <button
        ref={buttonRef}
        type="button"
        className={buttonClass}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={buttonLabel}
        title={title}
        onClick={() => (open ? close() : setOpen(true))}
      >
        {button}
      </button>
      {open && (
        <div className="menu" role="menu" aria-label={name} ref={menuRef} onKeyDown={onKeyDown}>
          {items.map((it, i) =>
            it === "sep" ? (
              <div key={i} role="separator" className="menu-sep" />
            ) : (
              <button
                key={it.label}
                type="button"
                role="menuitem"
                className="menu-item"
                data-command={it.command}
                data-action={it.action}
                aria-disabled={it.disabled !== null || undefined}
                title={it.disabled ?? undefined}
                onClick={() => {
                  if (it.disabled !== null) return;
                  close();
                  it.go();
                }}
              >
                <span className="menu-label">
                  {it.label}
                  {it.note !== undefined && <span className="menu-note">{it.note}</span>}
                </span>
                {it.key !== undefined && <span className="menu-key">{it.key}</span>}
              </button>
            ),
          )}
        </div>
      )}
      {children}
    </div>
  );
}
