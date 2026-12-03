// A draggable divider between two panels. It reports the drag distance in
// CSS pixels from where the drag started; the arrow keys move it by a step.

import { useRef } from "react";

const KEY_STEP_PX = 16;

export interface DividerProps {
  orientation: "vertical" | "horizontal";
  label: string;
  // Called when a drag or key move starts; returns nothing.
  onStart: () => void;
  // The distance moved since the start, in CSS pixels (right or down positive).
  onMove: (delta: number) => void;
  // The size the divider controls, for assistive technology.
  valueText?: string;
}

export function Divider({ orientation, label, onStart, onMove, valueText }: DividerProps) {
  const origin = useRef<number | null>(null);
  const vertical = orientation === "vertical";
  return (
    <div
      role="separator"
      tabIndex={0}
      aria-orientation={orientation}
      aria-label={label}
      aria-valuetext={valueText}
      className={`divider divider-${orientation}`}
      onPointerDown={(e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture?.(e.pointerId);
        origin.current = vertical ? e.clientX : e.clientY;
        onStart();
      }}
      onPointerMove={(e) => {
        if (origin.current === null) return;
        onMove((vertical ? e.clientX : e.clientY) - origin.current);
      }}
      onPointerUp={(e) => {
        origin.current = null;
        e.currentTarget.releasePointerCapture?.(e.pointerId);
      }}
      onKeyDown={(e) => {
        const back = vertical ? "ArrowLeft" : "ArrowUp";
        const fwd = vertical ? "ArrowRight" : "ArrowDown";
        if (e.key !== back && e.key !== fwd) return;
        e.preventDefault();
        onStart();
        onMove(e.key === fwd ? KEY_STEP_PX : -KEY_STEP_PX);
      }}
    />
  );
}
