# Third-party notices

ion_gym is licensed under the GNU General Public License v3 (see
`LICENSE`). It ships the following third-party material, each under its
own license.

## The web client bundle

The browser client in `ion_gym/web/static/` is built from open-source
JavaScript packages: React and React DOM, the scheduler and
use-sync-external-store packages they use, three.js, Plotly
(plotly.js-dist-min), Tabler Icons and Zustand. All are MIT-licensed.
Their license texts, one per bundled package with its version, are in
`ion_gym/web/static/THIRD_PARTY_LICENSES.md`, which the client's build
writes from the packages it actually bundles every time it runs.

## The Inter typeface

The client's text is set in Inter, by The Inter Project Authors,
licensed under the SIL Open Font License 1.1. The font files are in
`ion_gym/web/static/assets/`; the license text is
`ion_gym/web/static/INTER_FONT_LICENSE.txt`.

## Python dependencies

NumPy, SciPy, numba, Matplotlib, Plotly for Python, Starlette, uvicorn
and the other Python packages ion_gym uses are installed by pip from
their own distributions under their own licenses; this repository does
not include them.

## Color schemes

The electrode color schemes a viewer chooses in Preferences › Appearance ›
Electrode colors are stored as hex colors in
`ion_gym/viz/colormaps/`, one file per scheme, each stating its source and
license (`source`). Teal–orange, the
default DC voltage scale and fill set, and the Purple–teal and Teal–red DC
voltage scales are ion_gym's own. The others were sampled once from these
libraries; the copyright notices and the license texts are in
`ion_gym/viz/COLOR_SCHEME_LICENSES.txt`.

| Scheme | Used as | Source | License | Copyright |
|---|---|---|---|---|
| coolwarm | DC voltage scale | matplotlib (Kenneth Moreland's diverging map) | Matplotlib License | Copyright (c) 2012- Matplotlib Development Team; All Rights Reserved |
| seismic | DC voltage scale | matplotlib | Matplotlib License | Copyright (c) 2012- Matplotlib Development Team; All Rights Reserved |
| turbo | fill set | Google's Turbo, as matplotlib ships it | Apache License 2.0 | Copyright 2019 Google LLC |
| bright | fill set | seaborn 0.13.2 | BSD 3-Clause License | Copyright (c) 2012-2023, Michael L. Waskom; All rights reserved |
| Plotly, Dark24 | fill sets | plotly (`plotly.colors.qualitative`) | MIT License | Copyright (c) 2016-2024 Plotly Technologies Inc. |

Changes made (as the Apache License 2.0, section 4(b), asks for turbo;
stated for every scheme): the values were sampled from the library and
stored as hex colors. A DC voltage scale was sampled at 11 even steps
between a cut at each end (so its poles read on the surfaces) and is
re-centered in OKLab on the viewer's electrode neutral, so 0 V is that
neutral. A fill set keeps the library's order with its blue, gray and
muddy colors left out, and bright's dark version lifts a color under OKLCH
lightness 0.62 to 0.62, its hue kept; turbo was sampled at nine even
points and reordered so each color follows the one most unlike it. The
legends name each scheme after its library ("coolwarm (matplotlib)",
"Plotly (plotly)"): after the library, not identical to it.

## Imported themes and color maps

Themes and color maps imported from outside sets ship unreviewed, each
file naming its source in its `imported` field; the source files ship
unchanged under `ion_gym/viz/sources/`, each folder with its project's
license.

| Source | Used as | Files | License | Copyright |
|---|---|---|---|---|
| Base16/Tinted Theming (tinted-theming/schemes) | themes: Outrun Dark, Gruvbox Dark Hard, Monokai, Solarized Dark, GitHub Light Colorblind, Gruvbox Light Hard | `sources/base16/` | MIT License | Copyright (c) 2022 Tinted Theming, and each scheme's author as its file names |
| KiCad color schemes (pointhi/kicad-color-schemes) | theme: KiCad 2020 | `sources/kicad/` | CC0 1.0 Universal | none claimed |
| Scientific colour maps 9.0 (Fabio Crameri), as cmcrameri ships them | field scales imola (Magnitude), vik (Signed); DC voltage scale vik | `sources/crameri/` | MIT License | Copyright (c) 2020 Fabio Crameri |
| matplotlib | field scales gnuplot2, turbo (Magnitude), seismic (Signed) | none: sampled from the installed matplotlib | Matplotlib License (turbo: Apache License 2.0, Copyright 2019 Google LLC) | Copyright (c) 2012- Matplotlib Development Team |

Changes made: a theme maps a scheme's colors onto ion_gym's slots (its
file holds the colors it took); a color map was sampled at 11 stops per
theme by its menu's rule (a Magnitude end trimmed to show on the surface,
a Signed map re-centered on the theme's signed middle, a DC scale sampled
from 0.1 to 0.9 and re-centered on the electrode neutral).

The field scales (plasma, viridis, cividis, coolwarm, PuOr) are not stored:
they are sampled by name at run time from the installed matplotlib, which
carries its own license.

## Data

The SDS diffusion-jump table, `ion_gym/physics/sds_jump_icdf.dat`, is
ion_gym's own: a Monte Carlo of the procedure published by Appelhans and
Dahl, made by `tools/regen_sds_tables.py` (`docs/SDS_MODEL.md`). The color
schemes and the imported themes and color maps above are the only
third-party data that ships.
