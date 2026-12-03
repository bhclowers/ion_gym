// Which views are moving (PI ruling: view motion quality). While a view's
// camera moves under an orbit, a pan, a wheel zoom or a keyboard step, only
// that view is redrawn, at one device pixel per CSS pixel, its paths as plain
// one-pixel lines with no casing; the frame after it comes to rest, every
// view is drawn again at full quality. This module only keeps the state: the
// renderer draws by it. Pure: no React, no GL; the clock is passed in.

// A camera change and what made it. A drag (orbit, pan) moves the view
// while the pointer is held; a wheel notch or a key step is one move, and
// the view rests a short time after the last one.
export type MotionInput = "orbit" | "pan" | "wheel" | "key";

// A wheel burst or held key repeats every few tens of ms (a key's repeat
// after its first delay, a mouse wheel's notches); the view rests this long
// after the last one, so a burst is drawn as one motion.
export const MOTION_SETTLE_MS = 120;

// A view frame that holds the page this long (ms, from submitting it to the
// browser's next frame, the GPU's work included) is noted in Activity (and
// so in Copy diagnostics), at most once every SLOW_NOTE_EVERY_MS.
export const SLOW_FRAME_MS = 250;
export const SLOW_NOTE_EVERY_MS = 5000;

// What a drawn frame reports (the renderer's FrameStats).
export interface FrameReport {
  drawn: readonly string[];
  moving: readonly string[];
  all: boolean;
  calls: number;
  lines: number;
  triangles: number;
  points: number;
  ms: number;
}

// The Activity line for a frame that held the page `held` ms, or null when
// it is not slow or a line was written less than SLOW_NOTE_EVERY_MS before
// (`lastAt`, the time of that frame; `at`, this one's).
export function slowFrameNote(held: number, s: FrameReport, dpr: number, at: number, lastAt: number): string | null {
  if (held < SLOW_FRAME_MS || at - lastAt < SLOW_NOTE_EVERY_MS) return null;
  return (
    `views: a frame held the page ${held.toFixed(0)} ms (${s.all ? "every view" : "the moving view"} at ` +
    `${s.moving.length > 0 ? "motion" : "full"} quality, ${s.drawn.length} drawn; ${s.ms.toFixed(1)} ms to submit; ` +
    `${s.calls} draw calls, ${s.lines} line segments, ${s.triangles} triangles, ${s.points} points; pixel ratio ${dpr})`
  );
}

export interface MotionClock {
  // The next animation frame.
  frame(cb: () => void): number;
  cancelFrame(id: number): void;
  // A timer.
  after(ms: number, cb: () => void): number;
  cancelAfter(id: number): void;
}

interface TileMotion {
  // a drag is held on the view
  held: boolean;
  // its camera has changed since the drag or step began
  moving: boolean;
  frame: number | null;
  timer: number | null;
}

export class ViewMotion {
  private readonly tiles = new Map<string, TileMotion>();

  constructor(
    private readonly clock: MotionClock,
    // A view came to rest: draw every view at full quality.
    private readonly onRest: (id: string) => void,
    private readonly settleMs: number = MOTION_SETTLE_MS,
  ) {}

  // The views moving now (a drag held with no camera change yet is not).
  moving(): ReadonlySet<string> {
    return new Set([...this.tiles].flatMap(([id, t]) => (t.moving ? [id] : [])));
  }

  isMoving(id: string): boolean {
    return this.tiles.get(id)?.moving === true;
  }

  // A drag starts on a view (the orbit controls' start, a 2-D pan's press):
  // the view moves until it is released, however long the pointer pauses.
  grab(id: string): void {
    const t = this.tile(id);
    t.held = true;
    this.cancelFrame(t);
  }

  // The drag ends: the view rests one frame later, unless it moves again
  // or a wheel or key step is still settling.
  release(id: string): void {
    const t = this.tiles.get(id);
    if (t === undefined) return;
    t.held = false;
    if (t.timer !== null) return;
    // a press and release with no camera change (a click) never moved
    if (!t.moving) {
      this.tiles.delete(id);
      return;
    }
    this.cancelFrame(t);
    t.frame = this.clock.frame(() => {
      t.frame = null;
      this.rest(id, t);
    });
  }

  // The camera of a view changed. True when this is motion (drawn as the
  // view moving); false when it is not: a change with no drag held and no
  // wheel or key step (a preset, Fit, a camera put in place), which is drawn
  // at full quality at once.
  moved(id: string, input: MotionInput): boolean {
    const held = this.tiles.get(id)?.held === true;
    const step = input === "wheel" || input === "key";
    if (!held && !step && !this.isMoving(id)) return false;
    const t = this.tile(id);
    t.moving = true;
    if (t.held) return true;
    // one more step: the view rests settleMs after the last one
    this.cancelFrame(t);
    if (t.timer !== null) this.clock.cancelAfter(t.timer);
    t.timer = this.clock.after(this.settleMs, () => {
      t.timer = null;
      if (!t.held) this.rest(id, t);
    });
    return true;
  }

  // The view is put at rest now (a preset or Fit after a move): no motion
  // frame follows; the caller draws at full quality.
  stop(id: string): void {
    const t = this.tiles.get(id);
    if (t === undefined) return;
    this.cancelFrame(t);
    if (t.timer !== null) this.clock.cancelAfter(t.timer);
    this.tiles.delete(id);
  }

  dispose(): void {
    for (const id of [...this.tiles.keys()]) this.stop(id);
  }

  private tile(id: string): TileMotion {
    let t = this.tiles.get(id);
    if (t === undefined) {
      t = { held: false, frame: null, timer: null, moving: false };
      this.tiles.set(id, t);
    }
    return t;
  }

  private cancelFrame(t: TileMotion): void {
    if (t.frame !== null) this.clock.cancelFrame(t.frame);
    t.frame = null;
  }

  private rest(id: string, t: TileMotion): void {
    if (this.tiles.get(id) !== t) return;
    this.tiles.delete(id);
    this.onRest(id);
  }
}
