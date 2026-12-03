// The theme in effect: the preference, or the system's choice when the
// preference is "system" (light or dark: the system never picks Electric
// Bugaloo). The top bar's theme switch shows and steps this one.

import { useEffect, useState } from "react";
import type { Mode } from "../theme/palettes";
import type { Theme } from "./prefs";

const DARK_QUERY = "(prefers-color-scheme: dark)";

function systemMode(): Mode {
  // A browser without matchMedia (a test page) has no system preference:
  // light, the theme reviewed first.
  if (typeof window.matchMedia !== "function") return "light";
  return window.matchMedia(DARK_QUERY).matches ? "dark" : "light";
}

// The theme in effect now, outside a component (a request that carries the
// theme, such as Capture's).
export function effectiveMode(theme: Theme): Mode {
  return theme === "system" ? systemMode() : theme;
}

export function useEffectiveMode(theme: Theme): Mode {
  const [system, setSystem] = useState<Mode>(systemMode);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia(DARK_QUERY);
    const onChange = () => setSystem(mq.matches ? "dark" : "light");
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return theme === "system" ? system : theme;
}
