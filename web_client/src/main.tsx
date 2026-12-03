import "./styles/fonts.css";
import "./theme/tokens.css";
import "./theme/scale.css";
import "./styles/app.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App, NoToken } from "./App";
import { HttpTransport, takeTokenFromLocation } from "./protocol/httpTransport";
import type { Transport } from "./protocol/transport";
import { createAppStore } from "./state/store";

async function chooseTransport(): Promise<Transport | null> {
  const token = takeTokenFromLocation(window.location, window.history);
  if (token !== null) return new HttpTransport(token);
  // Development only: "?mock" replays the recorded fixtures. The production
  // build drops this branch and the fixtures with it.
  if (import.meta.env.DEV && new URLSearchParams(window.location.search).has("mock")) {
    const { createMockTransport } = await import("./protocol/fixtures");
    return createMockTransport({ jobDelayMs: 800 });
  }
  return null;
}

async function boot(): Promise<void> {
  const el = document.getElementById("root");
  if (el === null) throw new Error("index.html has no #root element");
  const root = createRoot(el);
  const transport = await chooseTransport();
  if (transport === null) {
    root.render(<NoToken />);
    return;
  }
  const store = createAppStore(transport);
  root.render(
    <StrictMode>
      <App store={store} />
    </StrictMode>,
  );
}

void boot();
