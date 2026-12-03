// The Capture button of the View toolbar: what view.capture is asked for,
// built from what the views show. The views on screen, whether the run's
// paths are shown, the sections' cuts, the field layer with its Shading and
// Contours switches (none while the density draws, which holds the field
// off), the plot and path palettes, Plot and view text (the capture's
// text_scale, so the PNG's text follows the viewer's setting), and the
// theme in effect (board R13 Q4: the PNG comes out as the views look, its
// note naming the theme). The engine
// draws them with its static renderer, writes the PNG under a name it
// chooses in the allowed outputs folder, and says in its result's note what
// it drew and what it did not; the client only follows the download link
// for that file.

import type { SceneData } from "../viewport/sceneTypes";
import type { Raw } from "./deck";
import { fieldOff, sceneCutArgsOf, type FieldSettings } from "./fieldLayer";
import type { Mode } from "../theme/palettes";
import { PLOT_TEXT_SCALE } from "../theme/plotText";

export const CAPTURE_COMMAND = "view.capture";

export interface CaptureInput {
  // The ids of the views on screen (a maximized view alone).
  views: string[];
  scene: SceneData | null;
  // The section cuts the user moved, by deck axis (mm).
  cuts: Record<string, number>;
  // Show › Paths.
  paths: boolean;
  // The field layer as the views draw it; null while it is held off.
  field: FieldSettings | null;
  // The plot palette's scheme and the path palette's id (Preferences).
  scheme: string;
  pathPalette: string;
  // Plot and view text, percent (Preferences).
  plotTextScale: number;
  // The theme in effect (the system's choice resolved).
  mode: Mode;
}

export function captureArgsOf(i: CaptureInput): Raw {
  const args: Raw = {
    views: [...i.views],
    paths: i.paths,
    scheme: i.scheme,
    path_palette: i.pathPalette,
    text_scale: i.plotTextScale / PLOT_TEXT_SCALE.base,
    theme: i.mode,
    ...sceneCutArgsOf(i.scene, i.cuts),
  };
  const f = i.field;
  if (f !== null && !fieldOff(f)) {
    args["field_layer"] = { quantity: f.quantity, drive: f.drive, range: f.range, lines: f.lines, contours: f.contours, shading: f.shading };
  }
  return args;
}
