// A "?" button whose tooltip shows on hover and on keyboard focus: an
// argument's help text from the engine and what changing it costs, or, given
// a body, any short structured details (a deck's description and file).
// The one tooltip of the client: every "?" is this component, and its tip
// stays inside the window at any edge and any column width.

import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

// How long a tip stays after the pointer leaves, in ms: long enough to
// cross into the tip, short enough not to linger.
const CLOSE_DELAY_MS = 150;

// The gap kept between a tip and the window's edges, in px.
const EDGE_PX = 8;

// The tip's left edge: under the button, its right edge on the button's
// right (it opens leftward), moved right as far as it must to start inside
// the window and left as far as it must to end inside it. A tip wider than
// the window is narrowed to it (maxWidth), so both hold.
export function tipLeft(buttonRight: number, tipWidth: number, windowWidth: number): number {
  const most = windowWidth - EDGE_PX - tipWidth;
  return Math.max(EDGE_PX, Math.min(buttonRight - tipWidth, most));
}

export function HelpTip({
  label,
  text,
  cost,
  body,
  buttonLabel,
  onOpen,
}: {
  label: string;
  text: string | null;
  cost: string | null;
  // Structured content in place of the text and cost.
  body?: ReactNode;
  // The button's accessible name; "Help: <label>" when not given.
  buttonLabel?: string;
  // Called each time the tip opens (to read what the body shows).
  onOpen?: () => void;
}) {
  const [place, setPlace] = useState<CSSProperties | null>(null);
  // The tip's left edge once measured (tipLeft); null until then.
  const [left, setLeft] = useState<number | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const tip = useRef<HTMLSpanElement>(null);
  // The button's right edge when the tip opened; null when the button
  // could not be measured (the tip then keeps the stylesheet's place).
  const anchorRight = useRef<number | null>(null);
  const closing = useRef<ReturnType<typeof setTimeout> | null>(null);
  const id = useId();
  useEffect(
    () => () => {
      if (closing.current !== null) clearTimeout(closing.current);
    },
    [],
  );
  // Once the tip is drawn at its width, before the screen shows it: keep it
  // inside the window horizontally.
  useLayoutEffect(() => {
    if (place === null || anchorRight.current === null || tip.current === null) return;
    setLeft(tipLeft(anchorRight.current, tip.current.offsetWidth, window.innerWidth));
  }, [place]);
  if (text === null && cost === null && body === undefined) return null;
  const open = place !== null;
  // The tip is placed from the button's position on the page, so a list
  // that scrolls or clips its rows cannot cut it off: below the button, or
  // above it when there is more room there, never taller than the room (a
  // long text scrolls inside the tip), never wider than the window, and
  // moved along the button's row to stay inside it (tipLeft).
  const show = () => {
    if (closing.current !== null) clearTimeout(closing.current);
    closing.current = null;
    onOpen?.();
    setLeft(null);
    const r = button.current?.getBoundingClientRect();
    if (r === undefined) {
      anchorRight.current = null;
      setPlace({});
      return;
    }
    anchorRight.current = r.right;
    const below = window.innerHeight - r.bottom - EDGE_PX;
    const above = r.top - EDGE_PX;
    const right = Math.max(EDGE_PX, window.innerWidth - r.right);
    const maxWidth = window.innerWidth - 2 * EDGE_PX;
    setPlace(
      below >= above
        ? { position: "fixed", top: r.bottom + 2, right, maxHeight: below, maxWidth, overflowY: "auto" }
        : { position: "fixed", bottom: window.innerHeight - r.top + 2, top: "auto", right, maxHeight: above, maxWidth, overflowY: "auto" },
    );
  };
  // Closing waits a moment, so the pointer can move from the button into the
  // tip (to scroll a long text) without it closing.
  const hide = () => {
    if (closing.current !== null) clearTimeout(closing.current);
    closing.current = setTimeout(() => setPlace(null), CLOSE_DELAY_MS);
  };
  const setOpen = (on: boolean) => (on ? show() : hide());
  return (
    <span className="helptip" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button
        ref={button}
        type="button"
        className="helptip-btn"
        aria-label={buttonLabel ?? `Help: ${label}`}
        aria-describedby={id}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === "Escape" && open) {
            e.stopPropagation();
            setPlace(null);
          }
        }}
      >
        ?
      </button>
      <span
        ref={tip}
        role="tooltip"
        id={id}
        className={`helptip-text${body !== undefined ? " helptip-body" : ""}`}
        hidden={!open}
        style={place === null ? undefined : left === null ? place : { ...place, left, right: "auto" }}
      >
        {body ?? (
          <>
            {text !== null && <span className="helptip-doc">{text}</span>}
            {cost !== null && <span className="helptip-cost">{cost}</span>}
          </>
        )}
      </span>
    </span>
  );
}
