// The view toolbar's Metal and Colors menus (board R19). Metal: what the
// views draw (Draw: the shapes the deck declares, or the solver's grid), how
// it is filled (Solid, See-through, Outline only) and one Opacity stepper,
// and the edges' opacity (Lines: following the fill, or its own stepper);
// the face names the Draw. Colors: what the electrodes' colors show, a drive
// dimension on their edges or their DC voltage or each electrode on their
// fill; a choice the deck cannot use is listed, disabled, with the engine's
// reason. Both are drawn by the client with no request: session memory, per
// workspace, never saved in the deck. Every word, choice, step and reason is
// the engine's (the theme tokens' paths.metal, view.scene's draw and
// electrode_colors).

import { useId, useMemo } from "react";
import { useApp } from "../state/context";
import {
  AS_SOLVED,
  OUTLINE,
  PATH_TOKENS,
  drawOf,
  fillChoice,
  linesFollowChoice,
  metalLineOpacityOf,
  metalLookOf,
  opacityShownOf,
  opacityStep,
  type MetalLook,
} from "../state/pathLook";
import { colorsChoiceOf } from "../viewport/palette";
import type { SceneData, SchemeMeta } from "../viewport/sceneTypes";
import { Stepper } from "./Stepper";
import { ToolbarMenu } from "./ToolbarMenu";

const METAL = PATH_TOKENS.metal;

// The metal settings in force in this workspace.
export function useMetalLook(): MetalLook {
  const chosen = useApp((s) => s.viewMetal[s.workspace]);
  return useMemo(() => metalLookOf(chosen), [chosen]);
}

// The Draw the views draw now: As solved on the meshes' preview (its point
// is the raster or the files' own faces) and wherever the engine offers no
// Draw, else the workspace's choice, else the engine's default.
export function useDraw(): string {
  const look = useMetalLook();
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const previewing = useApp((s) => s.meshPreviewArgs() !== null);
  return previewing ? AS_SOLVED : drawOf(scene?.draw, look.draw);
}

// A Draw choice's words: the engine's (view.scene draw), else the tokens'.
function drawChoices(scene: SceneData | null) {
  return scene?.draw?.choices ?? METAL.draw.choices;
}

function MenuHead({ title, close, closeLabel }: { title: string; close: () => void; closeLabel: string }) {
  return (
    <div className="field-pop-head">
      <strong>{title}</strong>
      <span className="muted">{METAL.scope}</span>
      <span className="spacer" />
      <button type="button" className="icon-btn field-pop-close" aria-label={closeLabel} title="Close (Esc)" onClick={close}>
        ×
      </button>
    </div>
  );
}

function DrawRow({ scene, draw }: { scene: SceneData | null; draw: string }) {
  const set = useApp((s) => s.setMetalLook);
  const id = useId();
  const choices = drawChoices(scene);
  const why = scene?.draw === undefined ? "the engine sent no Draw for this view" : scene.draw.enabled ? null : scene.draw.reason;
  const help = choices.find((c) => c.id === draw)?.help ?? "";
  return (
    <>
      <div role="radiogroup" aria-labelledby={id} className="metal-draw" aria-disabled={why !== null || undefined} title={why ?? undefined}>
        <span id={id} className="metal-draw-label">
          {scene?.draw?.label ?? METAL.draw.label}
        </span>
        {choices.map((c) => (
          <button
            key={c.id}
            type="button"
            role="radio"
            className="btn view-chip-btn metal-draw-choice"
            data-choice={c.id}
            aria-checked={c.id === draw}
            aria-disabled={why !== null || undefined}
            title={why ?? c.help}
            onClick={() => {
              if (why === null) set({ draw: c.id });
            }}
          >
            {c.label}
          </button>
        ))}
      </div>
      <p className="muted metal-draw-help">{why ?? help}</p>
    </>
  );
}

// Lines: the edges' opacity. Follow the fill (on to start) draws them at
// the fill's opacity, 1.0 for Outline only; while it follows, the stepper
// shows that value, greyed with the tokens' reason. Off, the stepper's step
// applies under every fill, starting from the value drawn when it was
// cleared (linesFollowChoice). Its steps are the Opacity steps.
function LinesRow() {
  const look = useMetalLook();
  const set = useApp((s) => s.setMetalLook);
  const lines = METAL.lines;
  const off = look.linesFollow ? lines.following_why : null;
  return (
    <div className="metal-lines">
      <span className="metal-lines-label" title={lines.help}>
        {lines.label}
      </span>
      <label className="metal-lines-follow" title={lines.follow.help}>
        <input type="checkbox" checked={look.linesFollow} onChange={(e) => set(linesFollowChoice(look, e.target.checked))} /> {lines.follow.label}
      </label>
      <div className="metal-see-steps metal-lines-steps" aria-disabled={off !== null || undefined} title={off ?? lines.help}>
        <Stepper
          name={lines.label}
          format={(v) => v.toFixed(1)}
          less={lines.less}
          more={lines.more}
          steps={METAL.opacity.steps}
          value={metalLineOpacityOf(look)}
          disabledReason={off}
          onStep={(v) => set({ lines: v })}
        />
      </div>
    </div>
  );
}

function MetalBody({ close }: { close: () => void }) {
  const look = useMetalLook();
  const set = useApp((s) => s.setMetalLook);
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const draw = useDraw();
  const id = useId();
  const opacity = METAL.opacity;
  const off = look.fill === OUTLINE ? opacity.outline_why : null;
  const shown = opacityShownOf(look);
  const fillLabel = (f: string) => METAL.fills.find((x) => x.id === f)?.label ?? f;
  return (
    <div className="field-pop-body">
      <MenuHead title={METAL.label} close={close} closeLabel={`Close the ${METAL.label} settings (Esc)`} />
      <DrawRow scene={scene} draw={draw} />
      <div id={id} className="metal-fill-label">
        {METAL.fill_label}
      </div>
      <div role="radiogroup" aria-labelledby={id} className="metal-fills">
        {METAL.fills.map((f) => (
          <button key={f.id} type="button" role="radio" className="metal-fill" data-choice={f.id} aria-checked={f.id === look.fill} onClick={() => set(fillChoice(look, f.id))}>
            <strong>{f.label}</strong>
            <span className="muted">{f.help}</span>
          </button>
        ))}
      </div>
      <div className="field-row metal-see">
        <span>{opacity.label}</span>
        <div className="metal-see-steps" aria-disabled={off !== null || undefined} title={off ?? opacity.help}>
          <Stepper name={opacity.label} format={(v) => v.toFixed(1)} less="Less opaque" more="More opaque" steps={opacity.steps} value={shown} disabledReason={off} onStep={(v) => set(opacityStep(v))} />
        </div>
        <span className="muted metal-see-note">{off !== null ? `${off} (kept at ${look.seeThrough.toFixed(1)})` : fillLabel(look.fill)}</span>
      </div>
      <LinesRow />
      <p className="muted metal-note">{METAL.note}</p>
    </div>
  );
}

// The Metal button: its face names the Draw ("Metal: As designed"), or the
// menu's word alone when the toolbar row is folded (the face whole in its
// tooltip).
export function MetalMenuButton({ short = false }: { short?: boolean }) {
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const draw = useDraw();
  const label = drawChoices(scene).find((c) => c.id === draw)?.label ?? draw;
  return (
    <ToolbarMenu
      label={`${METAL.label}: ${label}`}
      shortLabel={short ? METAL.label : null}
      name={METAL.label}
      title={METAL.title}
      disabledReason={scene === null ? "nothing is drawn" : null}
      on={false}
    >
      {(close) => <MetalBody close={close} />}
    </ToolbarMenu>
  );
}

// ---------------------------------------------------------------- Colors

// The Colors menu's scheme line: the DC voltage scale and fill set in force,
// in the engine's words, and its link, which opens Preferences at Electrode
// colors (the schemes are chosen there only).
function SchemeFoot({ scheme, close }: { scheme: SchemeMeta; close: () => void }) {
  const openPrefsAt = useApp((s) => s.openPrefsAt);
  return (
    <p className="muted metal-note" data-colors-scheme="">
      {scheme.foot.text} ·{" "}
      <button
        type="button"
        className="link-btn"
        data-action="electrode-colors-prefs"
        title={scheme.foot.title}
        onClick={() => {
          close();
          openPrefsAt("electrode-colors");
        }}
      >
        {scheme.foot.link}
      </button>
    </p>
  );
}

function ColorsBody({ close }: { close: () => void }) {
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const look = useMetalLook();
  const set = useApp((s) => s.setMetalLook);
  const id = useId();
  const menu = scene?.electrode_colors;
  if (scene === null || menu === undefined) return null;
  const current = colorsChoiceOf(scene, look.colors);
  return (
    <div className="field-pop-body">
      <MenuHead title={menu.label} close={close} closeLabel={`Close the ${menu.label} settings (Esc)`} />
      <div role="radiogroup" aria-labelledby={id} className="metal-fills colors-choices">
        <span id={id} className="sr-only">
          {menu.label}
        </span>
        {menu.choices.map((c) => (
          <button
            key={c.id}
            type="button"
            role="radio"
            className="metal-fill"
            data-choice={c.id}
            aria-checked={c.id === current?.id}
            aria-disabled={!c.enabled || undefined}
            title={c.enabled ? c.help : (c.reason ?? undefined)}
            onClick={() => {
              if (c.enabled) set({ colors: c.id });
            }}
          >
            <strong>{c.label}</strong>
            <span className="muted">{c.enabled ? `${c.help}${c.id === menu.default ? " (the deck's default)" : ""}` : `Not on this deck: ${c.reason ?? ""}`}</span>
          </button>
        ))}
      </div>
      <p className="muted metal-note">{menu.foot}</p>
      {menu.scheme !== undefined && <SchemeFoot scheme={menu.scheme} close={close} />}
    </div>
  );
}

// The Colors button, on every deck: its face names the choice in force
// ("Colors: DC voltage"), or the menu's word alone when the row is folded.
export function ColorsMenuButton({ short = false }: { short?: boolean }) {
  const scene = useApp((s) => s.viewScene?.scene ?? null);
  const look = useMetalLook();
  const menu = scene?.electrode_colors;
  const current = scene === null ? null : colorsChoiceOf(scene, look.colors);
  const word = menu?.label ?? METAL.colors.label;
  const why = scene === null ? "nothing is drawn" : menu === undefined ? "the engine sent no Colors for this view" : current === null ? (menu.choices.find((c) => c.reason !== null)?.reason ?? "no choice applies") : null;
  return (
    <ToolbarMenu
      label={current === null ? word : `${word}: ${current.label}`}
      shortLabel={short ? word : null}
      name={word}
      title={menu?.title ?? METAL.colors.title}
      disabledReason={why}
      on={false}
    >
      {(close) => <ColorsBody close={close} />}
    </ToolbarMenu>
  );
}
