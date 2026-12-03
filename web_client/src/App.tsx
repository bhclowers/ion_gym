// The shell: the two-row top bar (deck, undo, pipeline and run controls;
// the workspace tabs), then the parameter column, the current workspace's
// sections as tabs over the selected section's parameters, on the left
// (right or under the views by preference),
// the views and results as tabs beside them, and the status bar. The layout
// is read from the store's layout record.

import { useEffect, useRef } from "react";
import { StoreProvider, useApp, useAppStore } from "./state/context";
import { SIZE_LIMITS, clampSize } from "./state/layout";
import { PLOT_TEXT_SCALE, TEXT_SCALE, glowDrawn, glowOf, stepTextScale } from "./state/prefs";
import { applyPalette, paletteOf } from "./theme/palettes";
import type { AppState, AppStore } from "./state/store";
import { workspaceOfKey } from "./state/workspaces";
import { AboutDialog } from "./shell/AboutDialog";
import { ActivityPanel, AdvisoriesPanel } from "./shell/Activity";
import { CacheDialog } from "./shell/CacheDialog";
import { ConfirmDialog, ErrorDialog, HelpDialog, Notices, QuitDialog } from "./shell/Dialogs";
import { DiagnosticsDialog } from "./shell/DiagnosticsDialog";
import { Divider } from "./shell/Divider";
import { HistoryPanel } from "./shell/HistoryPanel";
import { Palette } from "./shell/Palette";
import { Preferences } from "./shell/Preferences";
import { ResultsPane } from "./shell/ResultsPane";
import { ImportPicker } from "./shell/ImportPicker";
import { RevertDialog, SaveDialog } from "./shell/SaveDialog";
import { StatusBar } from "./shell/StatusBar";
import { TopBar } from "./shell/TopBar";
import { WorkspaceColumn } from "./shell/WorkspacePanel";

function isTextTarget(t: EventTarget | null): boolean {
  if (!(t instanceof HTMLElement)) return false;
  return t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName);
}

// A modal dialog or the palette is open: the global keys stay quiet.
function dialogOpen(s: AppState): boolean {
  return (
    s.open.palette ||
    s.open.prefs ||
    s.open.about ||
    s.open.help ||
    s.open.cache ||
    s.errors.length > 0 ||
    s.confirm !== null ||
    s.quitConfirm !== null ||
    s.saveDialog !== null ||
    s.revertConfirm
  );
}

function useGlobalKeys() {
  const store = useAppStore();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const s = store.getState();
      const mod = e.ctrlKey || e.metaKey;
      if (!mod) {
        // Plain 1-7 open the workspaces in tab order, as their tabs do: the
        // parameters shown (store openWorkspace).
        const ws = workspaceOfKey(e.key);
        if (ws === null || e.altKey || e.shiftKey || isTextTarget(e.target) || dialogOpen(s)) return;
        e.preventDefault();
        s.openWorkspace(ws);
        return;
      }
      const key = e.key.toLowerCase();
      // Ctrl/Cmd +, =, − and 0 set the text scale from anywhere; the
      // browser's own zoom on the same keys is held back.
      const scaleStep = TEXT_SCALE_KEYS[key];
      if (scaleStep !== undefined && !e.altKey) {
        e.preventDefault();
        const now = s.prefs.textScale;
        s.setPrefs({ textScale: scaleStep === 0 ? TEXT_SCALE.base : stepTextScale(now, scaleStep) });
        return;
      }
      if (key === "k") {
        e.preventDefault();
        s.setOpen("palette", !s.open.palette);
        return;
      }
      // Ctrl/Cmd O opens I/O › Files and Ctrl/Cmd S the save dialog for
      // the deck (the File menu), from anywhere, text fields included; the
      // browser's own open and save are held back.
      if ((key === "o" || key === "s") && !e.altKey && !e.shiftKey) {
        e.preventDefault();
        if (dialogOpen(s)) return;
        if (key === "o") {
          s.setWorkspace("load");
          s.setSection("load", "files");
        } else if (s.state?.deck != null) s.openSave({ what: "deck" });
        return;
      }
      if (isTextTarget(e.target) || dialogOpen(s)) return;
      if (key === "z" && !e.shiftKey && s.state?.can_undo) {
        e.preventDefault();
        void s.run("session.undo", {});
      } else if (((key === "z" && e.shiftKey) || key === "y") && s.state?.can_redo) {
        e.preventDefault();
        void s.run("session.redo", {});
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [store]);
}

// The keys that change the text scale with Ctrl or Cmd: steps up or down,
// or 0 to reset.
const TEXT_SCALE_KEYS: Readonly<Record<string, number>> = { "+": 1, "=": 1, "-": -1, "_": -1, "0": 0 };

// The appearance on the root element: the theme (data-theme, absent for
// the system's), the glow (data-glow="on" while it is drawn: Electric
// Bugaloo with the glow wanted), the palette's token set, the text scale,
// and the plot and view text scale (the views' text reads it in scale.css).
function useAppearance() {
  const theme = useApp((s) => s.prefs.theme);
  const glow = useApp((s) => glowDrawn(s.prefs.theme, glowOf(s.prefs)));
  const palette = useApp((s) => s.prefs.palette);
  const scale = useApp((s) => s.prefs.textScale);
  const plotScale = useApp((s) => s.prefs.plotTextScale);
  useEffect(() => document.documentElement.style.setProperty("--ig-plot-scale", String(plotScale / PLOT_TEXT_SCALE.base)), [plotScale]);
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
  }, [theme]);
  useEffect(() => {
    const root = document.documentElement;
    if (glow) root.setAttribute("data-glow", "on");
    else root.removeAttribute("data-glow");
  }, [glow]);
  useEffect(() => applyPalette(document.documentElement, paletteOf(palette)), [palette]);
  useEffect(() => document.documentElement.style.setProperty("--ig-ui-scale", String(scale / TEXT_SCALE.base)), [scale]);
}

type SizeKey = keyof typeof SIZE_LIMITS;

function px(v: number | null): string | undefined {
  return v === null ? undefined : `${v}px`;
}

function Body() {
  const layout = useApp((s) => s.layout());
  const update = useApp((s) => s.updateLayout);
  // A maximized view fills the workspace below the top bar: the parameters
  // are hidden until it is restored.
  const maximized = useApp((s) => s.maximizedView()) !== null;
  const sideRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const base = useRef(0);

  const resize = (key: SizeKey, value: number) => update({ sizes: { ...layout.sizes, [key]: clampSize(key, value) } });
  const fold = () => update({ collapsed: { ...layout.collapsed, panel: !layout.collapsed.panel } });
  const width = (el: HTMLElement | null) => el?.getBoundingClientRect().width ?? 0;
  const height = (el: HTMLElement | null) => el?.getBoundingClientRect().height ?? 0;
  const where = layout.panel;
  const collapsed = layout.collapsed.panel;

  // The panel width sizes the parameter column, its section tabs included.
  const column = (
    <div className={`side-col side-${where}`} ref={sideRef}>
      <WorkspaceColumn collapsed={collapsed} onToggle={fold} paneStyle={where === "bottom" ? undefined : { width: px(layout.sizes.panelWidth) }} />
    </div>
  );
  const sideDivider = (
    <Divider
      orientation="vertical"
      label="Resize the parameters"
      onStart={() => {
        base.current = width(sideRef.current?.querySelector(".ws-column") ?? null);
      }}
      onMove={(d) => resize("panelWidth", where === "left" ? base.current + d : base.current - d)}
    />
  );

  // The views keep their place in the tree when maximized (only the
  // parameters and dividers drop out), so nothing remounts and the
  // focused view keeps the focus.
  if (where === "bottom") {
    return (
      <div className="body panel-bottom">
        <div className="center">
          <ResultsPane />
          {!collapsed && !maximized && (
            <Divider
              orientation="horizontal"
              label="Resize the parameters under the views"
              onStart={() => {
                base.current = height(bottomRef.current);
              }}
              onMove={(d) => resize("bottomHeight", base.current - d)}
            />
          )}
          {!maximized && (
            <div className="bottom-panel" ref={bottomRef} style={{ height: collapsed ? undefined : px(layout.sizes.bottomHeight) }}>
              {column}
            </div>
          )}
        </div>
      </div>
    );
  }
  return (
    <div className={`body panel-${where}`}>
      {where === "left" && !maximized && column}
      {where === "left" && !collapsed && !maximized && sideDivider}
      <div className="center">
        <ResultsPane />
      </div>
      {where === "right" && !collapsed && !maximized && sideDivider}
      {where === "right" && !maximized && column}
    </div>
  );
}

function Shell() {
  const start = useApp((s) => s.start);
  const shutdown = useApp((s) => s.shutdown);
  const fatal = useApp((s) => s.fatal);
  const label = useApp((s) => s.transport.label);
  useEffect(() => {
    void start();
    return () => shutdown();
  }, [start, shutdown]);
  useAppearance();
  useGlobalKeys();

  if (fatal !== null) {
    return (
      <div className="fatal" role="alert">
        <h1>ion_gym cannot start</h1>
        <p>The {label} could not be used:</p>
        <pre className="error-message">{fatal}</pre>
      </div>
    );
  }
  return (
    <div className="app">
      <TopBar />
      <Notices />
      <Body />
      <StatusBar />
      <HistoryPanel />
      <ActivityPanel />
      <AdvisoriesPanel />
      <Palette />
      <Preferences />
      {/* after Preferences, so it stacks over it when opened from there */}
      <AboutDialog />
      <HelpDialog />
      <CacheDialog />
      <SaveDialog />
      <ImportPicker />
      <RevertDialog />
      <ConfirmDialog />
      <QuitDialog />
      <ErrorDialog />
      <DiagnosticsDialog />
    </div>
  );
}

// Once the server has quit, the whole shell gives way to this page; with the
// shell unmounted nothing listens or sends any more.
function Stopped({ text, stoppedJob }: { text: string | null; stoppedJob: string | null }) {
  return (
    <div className="fatal stopped" role="alert">
      <h1>ion_gym has stopped</h1>
      {text !== null ? (
        <p className="stopped-text">The server: {text}</p>
      ) : (
        <p className="stopped-text">The server accepted the quit and is shutting down.</p>
      )}
      {stoppedJob !== null && text === null && (
        <p>
          It stopped <code>{stoppedJob}</code>.
        </p>
      )}
      <p>Close this tab. Run ion-gym ui again to start a new session.</p>
    </div>
  );
}

function Root() {
  const stopped = useApp((s) => s.stopped);
  return stopped === null ? <Shell /> : <Stopped text={stopped.text} stoppedJob={stopped.stoppedJob} />;
}

export function App({ store }: { store: AppStore }) {
  return (
    <StoreProvider store={store}>
      <Root />
    </StoreProvider>
  );
}

export function NoToken() {
  return (
    <div className="fatal" role="alert">
      <h1>ion_gym</h1>
      <p>
        This page needs the address that <code>ion-gym ui</code> prints: it carries the access token after <code>#t=</code>.
      </p>
      <p>The token is kept in memory only, so reloading the page drops it; open the printed address again.</p>
    </div>
  );
}
