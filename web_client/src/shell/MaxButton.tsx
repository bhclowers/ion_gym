// The maximize button of a view's header (R4 review), shared by the PE
// surface's figures, and the minimize button beside it there. Each is a
// toggle: pressed while its state holds, its label saying what a press does.

const MAX_ICON = { grow: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", shrink: "M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5" } as const;
// Minimize draws a bar; restoring from it, a plus.
const MIN_ICON = { collapse: "M5 12h14", expand: "M12 5v14M5 12h14" } as const;

function Glyph({ d }: { d: string }) {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

export function MaxButton({ on, toggle, label }: { on: boolean; toggle: () => void; label?: string }) {
  const text = label ?? (on ? "Restore the views (M or Esc)" : "Maximize this view (M)");
  return (
    <button type="button" className="view-max" aria-label={text} title={text} aria-pressed={on} onClick={toggle}>
      <Glyph d={on ? MAX_ICON.shrink : MAX_ICON.grow} />
    </button>
  );
}

export function MinButton({ on, toggle, label }: { on: boolean; toggle: () => void; label: string }) {
  return (
    <button type="button" className="view-max" aria-label={label} title={label} aria-pressed={on} onClick={toggle}>
      <Glyph d={on ? MIN_ICON.expand : MIN_ICON.collapse} />
    </button>
  );
}
