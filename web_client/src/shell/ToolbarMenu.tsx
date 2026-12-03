// The view toolbar's menus (Field, Paths, Metal, Cut): a button and the
// non-modal dialog under it, one component for all. The dialog takes the
// focus when it opens; it closes on Escape (the focus back on its button),
// on its close button, on the button again, and on a pointer-down anywhere
// outside it and its button (the focus stays where the pointer went).
// Opening one closes any other open. The dialog hangs from its button's
// right edge; when that would carry it past the left edge of the pane it
// sits in (a menu near the toolbar's left end), it hangs from the button's
// left edge instead, so it is never drawn under the parameter column.

import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

// The one toolbar menu open, so opening another closes it.
let openMenu: { close: () => void } | null = null;

export interface ToolbarMenuProps {
  label: string;
  // The face folded to fit the toolbar's one row (the menu's word alone),
  // its whole face then said in the tooltip; null or absent: the face.
  shortLabel?: string | null;
  // The dialog's accessible name.
  name: string;
  title: string;
  // Why the menu cannot open (the button reads disabled), or null.
  disabledReason: string | null;
  // The button shows its setting as on.
  on: boolean;
  // The dialog's classes, and what takes the focus when it opens.
  popClass?: string;
  focusFirst?: string;
  // The button's look (a toolbar chip; the 3-D presets folded in a view's
  // header take the preset buttons' look).
  buttonClass?: string;
  // A drawn face in place of the label (a legend's swatch, board R22); the
  // label is then the button's accessible name.
  face?: ReactNode;
  children: (close: () => void) => ReactNode;
}

export function ToolbarMenu({ label, shortLabel = null, name, title, disabledReason, on, popClass = "field-pop paths-pop", focusFirst = '[role="radio"][aria-checked="true"]', buttonClass = "btn view-chip-btn", face, children }: ToolbarMenuProps) {
  const [open, setOpen] = useState(false);
  const btn = useRef<HTMLButtonElement>(null);
  const pop = useRef<HTMLDivElement>(null);
  const shown = open && disabledReason === null;
  const self = useRef({ close: () => setOpen(false) });
  // "end": hung from the button's right edge (the default); "start": from
  // its left edge, chosen before the first paint when "end" would cross the
  // pane's left edge and "start" stays inside its right edge
  const [align, setAlign] = useState<"end" | "start">("end");
  useLayoutEffect(() => {
    if (!shown) {
      setAlign("end");
      return;
    }
    const el = pop.current;
    const b = btn.current;
    if (el === null || b === null) return;
    const pane = (b.closest(".results-pane") ?? document.documentElement).getBoundingClientRect();
    const btnBox = b.getBoundingClientRect();
    const width = el.getBoundingClientRect().width;
    const endLeft = btnBox.right - width;
    const startRight = btnBox.left + width;
    if (endLeft < pane.left && startRight <= pane.right) setAlign("start");
  }, [shown]);
  useEffect(() => {
    if (shown) pop.current?.querySelector<HTMLElement>(focusFirst)?.focus();
  }, [shown, focusFirst]);
  useEffect(() => {
    if (!shown) return;
    const me = self.current;
    if (openMenu !== null && openMenu !== me) openMenu.close();
    openMenu = me;
    // in the capture phase, so a surface that keeps its pointer events to
    // itself (a view's plot) still closes the menu
    const onDown = (e: PointerEvent) => {
      const t = e.target instanceof Node ? e.target : null;
      if (t !== null && (pop.current?.contains(t) === true || btn.current?.contains(t) === true)) return;
      setOpen(false);
    };
    document.addEventListener("pointerdown", onDown, true);
    return () => {
      document.removeEventListener("pointerdown", onDown, true);
      if (openMenu === me) openMenu = null;
    };
  }, [shown]);
  const close = () => {
    setOpen(false);
    btn.current?.focus();
  };
  return (
    <div
      className="field-menu"
      onKeyDown={(e) => {
        if (e.key === "Escape" && shown) {
          e.preventDefault();
          e.stopPropagation();
          close();
        }
      }}
    >
      <button
        ref={btn}
        type="button"
        className={`${buttonClass} field-btn`}
        aria-haspopup="dialog"
        aria-expanded={shown}
        aria-disabled={disabledReason !== null || undefined}
        data-on={on || undefined}
        data-folded={shortLabel !== null || undefined}
        aria-label={face !== undefined ? label : undefined}
        title={disabledReason ?? (shortLabel !== null ? `${label} · ${title}` : title)}
        onClick={() => {
          if (disabledReason !== null) return;
          if (shown) close();
          else setOpen(true);
        }}
      >
        {face ?? shortLabel ?? label}
      </button>
      {shown && (
        <div ref={pop} role="dialog" aria-label={name} className={popClass} data-align={align}>
          {children(close)}
        </div>
      )}
    </div>
  );
}
