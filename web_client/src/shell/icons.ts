// Icons drawn for ion_gym in the Tabler style (24-unit grid, line only,
// round caps), made with Tabler's own factory so they take the same size,
// stroke and color props as every other icon in the bar.

import { createReactComponent } from "@tabler/icons-react";

// The Physics workspace: a pendulum, its rod and bob with two faint earlier
// positions (R3_Physics_icon, candidate E2, drawn without its pivot bar: the
// PI's ruling of 2026-11-23).
export const IconPendulum = createReactComponent("outline", "pendulum", "Pendulum", [
  ["path", { d: "M4.9 14.9a1.8 1.8 0 1 0 3.6 0a1.8 1.8 0 1 0-3.6 0M10.2 16a1.8 1.8 0 1 0 3.6 0a1.8 1.8 0 1 0-3.6 0", strokeOpacity: "0.35", key: "ghosts" }],
  ["path", { d: "M12 3l4.2 9.5M14.7 14.9a2.6 2.6 0 1 0 5.2 0a2.6 2.6 0 1 0-5.2 0", key: "rod-bob" }],
]);
