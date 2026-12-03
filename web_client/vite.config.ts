import react from "@vitejs/plugin-react";
import plotlyPackage from "plotly.js-dist-min/package.json" with { type: "json" };
import { defineConfig } from "vitest/config";

// Plotly ships as its package's own minified file, named by its version, so
// the file is the same bytes and the same name in every build until Plotly
// itself changes (src/plot/plotly.ts loads it).
const PLOTLY_FILE = "plotly.min.js";
const plotlyVersion = plotlyPackage.version;

function assetName(info: { names?: string[]; name?: string }): string {
  const names = info.names ?? (info.name !== undefined ? [info.name] : []);
  return names.includes(PLOTLY_FILE) ? `assets/plotly-${plotlyVersion}.min.js` : "assets/[name]-[hash][extname]";
}

// The client is served by the ion_gym server from the same origin, so every
// asset path is relative and nothing is fetched from another host.
export default defineConfig({
  base: "./",
  plugins: [react()],
  // Binary array frames in fixtures/arrays are imported inline by the mock
  // transport (development and tests only).
  assetsInclude: ["**/*.bin"],
  build: {
    sourcemap: false,
    // The development-only mock transport and its fixtures must never reach
    // the shipped bundle; main.tsx guards that import with import.meta.env.DEV.
    chunkSizeWarningLimit: 600,
    // The licenses of every package the bundle carries, written beside it
    // on every build so the notices ship with the code they cover
    // (THIRD_PARTY_NOTICES.md at the repository root points here).
    license: { fileName: "THIRD_PARTY_LICENSES.md" },
    rolldownOptions: { output: { assetFileNames: assetName } },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
    setupFiles: ["src/test/setup.ts"],
    restoreMocks: true,
    // The palette previews and the contrast test read the generated token
    // file's text, the Electrodes table's column test reads app.css's and
    // the plot text test reads scale.css's (no test imports them as style
    // sheets); vitest empties CSS it does not process.
    css: { include: [/theme\/tokens\.css/, /theme\/scale\.css/, /styles\/app\.css/] },
  },
});
