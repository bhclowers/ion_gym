# ion_gym web client reference

*Generated from the engine's command registry (what each command and argument means: labels, units, help) and the web client's workspace layout (where each command is reached). Regenerate after a command or layout change; do not edit by hand.*

Start the client with `ion-gym ui`. The top bar holds the workspaces as tabs, in workflow order, each opened by its number key; the right-hand pane holds the views and the results. A section's controls send its commands; its Commands row lists only those no control of its own sends. Every command but the View's own (view.*) is also in the command palette (Ctrl/Cmd K), which goes to the control that sends it, or opens the form of a command no section has a control of.

## Workspaces

### I/O (key 1)

Open a shipped example deck, or any file in the allowed folders (Files), or upload your own (a deck .json with its .stl meshes); edit the deck as JSON with its check; save it, or save it to this computer. A loaded deck opens in Drives.

- **Examples**
  - its controls send: `deck.examples`, `deck.load`
- **Files**
  - its controls send: `files.list`, `files.folders`, `files.make_folder`
- **Meshes**
  - its controls send: `deck.from_meshes`, `deck.mesh_sizing`
- **Assembly**
  - its controls send: `assembly.show`, `assembly.select`, `assembly.solve`, `assembly.seams`, `assembly.save`, `assembly.close`
  - commands: `assembly.load`
- **JSON**
  - its controls send: `deck.check`, `deck.load_json`
- **Deck**
  - settings: `deck.set_info`
  - its controls send: `deck.save`
  - commands: `deck.show`, `deck.validate`, `deck.advisories`, `deck.choices`, `deck.values`, `deck.changes`, `files.save_name`

### Drives (key 2)

Every voltage: each electrode's DC, RF groups and DC ladder; the RF groups, the DC ladders and the traveling waves.

- **Electrodes**
  - its controls send: `drive.set_dc`, `electrode.assign`
- **RF groups**
  - its controls send: `drive.add_group`, `drive.remove_group`, `drive.set_group`, `drive.set_group_members`
  - commands: `drive.import_groups`
- **DC ladders**
  - its controls send: `drive.build_dc_ladder`, `drive.remove_dc_group`, `drive.autonumber_dc`, `drive.set_dc_group`, `drive.set_dc_members`
- **Traveling waves**
  - its controls send: `drive.build_tw`, `drive.reverse_tw`, `drive.list_tw`, `drive.retune_tw`

### Solve (key 3)

How the field is derived, the declared symmetry and the grid pitch with its cost; solve it for the loaded deck; save, load or open saved fields; the field cache in its own dialog.

- **Field method**
  - settings: `geometry.set_field_method`
- **Symmetry**
  - settings: `geometry.set_symmetry`
- **Grid**
  - its controls send: `geometry.set_pitch`, `geometry.sizing`
- **Saved fields**
  - its controls send: `field.load`, `field.open`, `field.save`, `field.relabel`
  - commands: `field.solve`, `field.list`
- **in a dialog**: `cache.list`, `cache.export`, `cache.remove`, `cache.clear`

### Ions (key 4)

The ion source: how many ions, where they are born, their energies and masses, and the run seed.

- **Source**
  - settings: `source.set`
- **Beam** (shown while an assembly is loaded)
  - its controls send: `assembly.beam`, `assembly.beam_check`, `assembly.beam_fit`, `assembly.set_beam`, `assembly.beam_phase`
- **Run seed**
  - settings: `source.set_seed`

### Physics (key 5)

The background gas, the integration settings and the bounding planes that shape a flight.

- **Gas**
  - settings: `gas.set`
  - readouts: `physics.cross_sections`
- **Integration**
  - settings: `integration.set`
  - readouts: `physics.dt_limits`
- **Bounds**
  - settings: `bounds.set`

### Fly (key 6)

Fly the ions, the stations that record them, and the stored runs.

- **Flight**
  - its controls send: `fly.run`, `assembly.fly`
- **Stations**
  - its controls send: `station.set`, `station.remove`
- **Stored runs**
  - its controls send: `run.select`, `run.save`, `run.export`, `run.load`
  - commands: `run.clear`

### Analyze (key 7)

Statistics, plots, impact maps and thermal assessments of the stored runs; the potential-energy surface of the solved field.

- **Plot**
  - its controls send: `analysis.plot`
- **Stats**
  - its controls send: `analysis.stats`
- **Thermal**
  - its controls send: `analysis.thermal`
- **Hotspots**
  - its controls send: `analysis.hotspots`
- **Impact**
  - its controls send: `analysis.impact`
- **PE surface**
  - its controls send: `physics.pe_surface`

### Outside the workspaces

- **Top bar** (Undo, Redo, File menu, the ion_gym menu's About ion_gym, also at the foot of Preferences' section nav): `session.undo`, `session.redo`, `session.revert_launch`, `session.about`
- **Views pane** (the View tab's queries): `view.capture`, `view.density`, `view.field`, `view.field_export`, `view.ion`, `view.mesh_preview`, `view.paths`, `view.pe_drape_color`, `view.probe`, `view.scene`
- **Activity panel**: `session.set_options`, `session.diagnostics`
- **Command palette only**: `drive.add_dc_group`

### The right-hand pane

Tabs, in order: View, Deck JSON, Plot, Stats, Thermal, Hotspots, Impact, PE surface, Handoff, Beam, Result. View, Plot and Stats are always shown, and Deck JSON in I/O; a result tab is shown in the workspace that runs its command, and anywhere once it holds a result.

## Commands by namespace

Each command with its arguments as the engine states them: the label a control shows, the type, the unit (values travel in this unit; a display form shows them in the units named), the default, the values it takes, and its help text.

### `analysis`

#### `analysis.hotspots`

Hot-spot map of a stored run (the active run when name is empty): each spatial cell is the MAXIMUM recorded kinetic energy it hosted (a lone hot sample cannot hide under cold ones); a cell at or above the floor (threshold_ev; empty: the default of the deck the run flew, traj_stats.default_hot_threshold, which refuses a vacuum deck) is hot. Takes the first n_ions ions of the species `masses` keeps (empty: every ion); needs a recorded ke_ev channel. The map lies on one of the deck's 2-D views (plane: the viewport's axial section on an r-z deck; x–y, z–x or z–y on a planar or 3-D deck), each cell the maximum over the axis the plane leaves out (a projection, not a slice). On an r-z deck each record lies where the views draw it under `radial`: at its own signed x across the section plane (the recorded y) under 'signed'; at r = sqrt(y² + z²) on the half plane r >= 0 under 'r'. No record is mirrored or copied. The cells are binned at about cell_mm over the samples' extent (viz_core.hotspot_cells); a binning over viz_core.HOTSPOT_MAX_CELLS cells is refused with the count and the smallest cell that fits. Returns the map (map: the cells' edges h_edges and v_edges, every cell's maximum as values (v rows by h columns, row 0 the lowest, NaN where no point was recorded), the floor, the hottest value, the hot cells' box hot_extent (None when no cell reached the floor, no_hot then saying so), the frame the map opens on (open_frame: the hot cells' box padded by half its size, else the map's extent), the cell asked and drawn, the scale (theme scales.hotspot: its stops per theme mode, title, label and unit), the legend's words, the hover's words, the metal (the view the map lies on and the radial choice to ask view.scene with, or the reason none is drawn) and the mapped ions' paths on the plane (path_decimation's rule, stated)), the summary line, the hot-cell count, the threshold's basis, the species mapped (species, masses), the number of ions mapped (n_ions), the plane with its label, its axes (name, unit, channel) and the deck's planes, why the plane was chosen (plane_choice), what the map's maximum runs over (projected_along), the radial choice in force (radial; None off r-z), and a note saying what was and was not drawn; deck_note when the run does not record the deck it flew and the loaded deck was read in its place; every note again as one list (notes, result_notes: the provenance notes first, a metal left out last); and the map's table (tables, result_table: one row per cell holding a sample, its center, maximum kinetic energy and whether it is hot); picture_args, the arguments that ask for the map as a picture at its opening frame in the light theme. With capture, instead: the map as a PNG drawn by the static renderer (viz_core.hotspot_map_png), as bytes with the file name.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `plane` | Plane | str \| None |  | none | one of `"zr"` (z–r section), `"zx"` (z–x), `"zy"` (z–y), `"xy"` (x–y) | The view the map lies on, as the viewport names it: 'zr' (the z–r section) on an r-z deck; 'xy', 'zx' or 'zy' on a planar or 3-D deck, z horizontal. Each cell is the maximum along the axis the plane leaves out. Empty: the deck's first view (the viewport's primary: z–r on r-z, x–y on a planar deck, z–x on a 3-D deck). |
| `n_ions` | Ions | int |  | 40 | ≥ 1 | How many ions to map, from the first of the selected species; >= 1. |
| `masses` | Mass | list \| None |  | none | from the session's `masses` | Mass keys of the ions to map (as deck.choices lists them, each with its ion count); empty: every ion (all masses). |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `cell_mm` | Cell size | float | mm | 0.12 | > 0.0 | Edge of one spatial cell of the map; > 0. |
| `threshold_ev` | Hot above | float \| None | eV | none | ≥ 0.0 | Floor of the map: a cell whose hottest sample is at or above it counts as hot, and only those are drawn; ≥ 0 (a kinetic energy is never negative). Empty: the deck's default, a multiple of kT at the gas temperature (refused for a vacuum deck). |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `capture` | Capture | dict \| None |  | none |  | A picture of the map instead of the map's data: {frame: [h0, h1, v0, v1] (mm, the region drawn), theme (a theme mode; light when left out), text_scale (the plot text scale; 1 when left out), draw ('as_designed' or 'as_solved': the metal as the View's Metal › Draw), cut_mm (the View's cuts, as view.scene takes them), paths (true: the mapped ions' paths)}. Returns the PNG as bytes with its file name. Empty: the map's data. |

#### `analysis.impact`

Arrivals of a stored run (the active run when name is empty) at the deck's stations and enabled boundary faces (physics.stations .impact_hits: one crossing convention with the statistics). Returns every hit, the surfaces that have hits and, when `figure`, the impact figure for `station` (empty: the first surface with hits): where the ions land on `plane`, and the histogram along `hist_axis`. Colors follow the declared masses of the deck the run flew (its provenance; declared_masses) when more than one species arrives; deck_note says when the run does not record that deck and the loaded deck was read in its place; notes lists every note (result_notes). With the figure, its table (result_table): every arrival on the surface drawn, under physics.stations.HIT_COLUMNS, each mass named as its species.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `station` | Surface | str \| None |  | none | from the session's `impact_surfaces` | The impact surface to draw: a station, or an enabled boundary face labeled like 'x=+100'. Empty: the first surface with arrivals. |
| `plane` | Plane | str |  | "yz" | one of `"yz"`, `"xy"`, `"xz"` | The plane the landing positions are drawn in. |
| `hist_axis` | Histogram of | str |  | "t" | one of `"t"`, `"y"`, `"z"`, `"x"` | What the histogram counts: arrival time t (us) or a landing coordinate (mm). |
| `scatter_color` | Point color | str \| None |  | none |  | Color of the landing points (a CSS color); empty: the color scheme's first color. Ignored when several species arrive (each mass gets its own color). |
| `hist_color` | Bar color | str \| None |  | none |  | Color of the histogram bars (a CSS color); empty: the color scheme's third color. Ignored when several species arrive. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | Color palette of the impacts: one color per declared mass when several species arrive, else the points and the histogram (unless their colors are given). |
| `figure` | Draw the figure | bool |  | true |  | Also return the impact figure; false returns the hits only. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |

#### `analysis.plot`

Plot channel y against x, or a histogram of x, for a stored run (the active run when name is empty). mode: 'traj' (every recorded point), 'end' (one end point per ion), 'hist' (x over the end points) or 'hist_traj' (x over every sample). group: 'ion', 'all together', 'fate' or 'mass'. masses: mass keys to keep (empty: every ion). x defaults to t (the time), a channel every run records; empty y: the axial coordinate of the deck the run flew, the axis its views draw horizontal (view_scene.axial_row: recorded as x on an r-z deck, z on a planar or 3-D deck); empty group: 'mass' when the run holds more than one recorded mass, else 'ion'. An explicit value is always obeyed. Returns the figure (a Plotly figure dict), the plotted series (what a CSV export of the plot writes), what was left out and why, the x, y and group used, and in `defaults` each argument that took a default with the reason. The derived channels and the default y read the deck the run flew (its provenance); deck_note says when the run does not record it and the loaded deck was read in its place; notes lists every note (result_notes); series_columns names the series' fields as a table's columns, with their units.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `x` | x | str |  | "t" | from the session's `channels` | Channel on the horizontal axis: recorded in the run, or derived (speed, ke_ev, radius, e_field, e_axial). Default: t, the time. |
| `y` | y | str \| None |  | none | from the session's `channels` | Channel on the vertical axis; not used by the histogram modes. Empty: the axial coordinate of the deck the run flew, the axis its views draw horizontal (recorded as x on an r-z deck, z on a planar or 3-D deck). |
| `mode` | Data | str |  | "traj" | one of `"traj"`, `"end"`, `"hist"`, `"hist_traj"` | 'traj': every recorded point; 'end': one point per ion at its final state; 'hist': histogram of x over the end points; 'hist_traj': histogram of x over every sample. |
| `group` | Color by | str \| None |  | none | one of `"ion"`, `"all together"`, `"fate"`, `"mass"` | Coloring: 'ion' a color per ion; 'all together' one series; 'fate' by outcome; 'mass' one color per species, each ion by its own recorded mass. Empty: 'mass' when the run holds more than one recorded mass, else 'ion'. |
| `bins` | Bins | int |  | 20 | ≥ 1 | Histogram bins (histogram modes only); about the square root of the number of ions is a good start. |
| `masses` | Mass | list \| None |  | none | from the session's `masses` | Mass keys of the ions to plot (as deck.choices lists them, each with its ion count); empty: every ion. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | Color palette for per-ion, per-mass and single-series colors; fate colors stay fixed. |
| `alpha` | Opacity | float |  | 0.7 |  | Opacity of lines and markers, 0 to 1. |
| `line_mode` | Draw as | str |  | "lines" | one of `"lines"`, `"markers"`, `"lines+markers"` | Draw each path as lines, markers at the recorded points, or both. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |

#### `analysis.stats`

Ensemble statistics of the last flight (physics.stats.ensemble_stats): the pooled statistics and one set per mass (empty when the deck declares one mass or none). transmitted_fate names the fate that counts as transmitted; empty: the deck's rule. Returns with them the unit of each quantity (units), how a front end shows the quantities that have a display form (display, engine.display: transmission, a fraction, as a percent; the time-of-flight σ and FWHM in ns; the values stay in their units) and the name of each fate code (fate_names). Each per_mz row names its species (label: ion_label with the deck's charge, in label_mode) and, when it gives no FWHM or R (one arrival, or every arrival at one instant), why (tof_note); species_heading names the column (ion_mode_noun), as stats_markdown writes them; mass_columns names the by-mass table's columns (its FWHM is 2.355 σ). Also the declared stations' table (stations: viz_core.station_stats rows; with two or more masses each station's all-ions row, its time, width and R left out with the reason, then a row per mass with its species label), or why there is none (station_note); the table's columns, their help and footnote; the delivered spread (physics.stats.delivered_spread_parts: the line, the cells per axis, the pitch and the advisory or None); and the words of the choice between the two tables (statistics_for).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `transmitted_fate` | Transmitted fate | int \| None |  | none |  | The fate code counted as transmitted; empty: the deck's rule. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |

#### `analysis.thermal`

Two-estimator temperature assessment of a stored run (the active run when name is empty), traj_stats.thermal_assessment. The estimators take ONE ion mass: it assesses the ions `masses` keeps, each at its own recorded mass, and refuses, naming the species, unless exactly one remains. Empty `masses` on a run holding more than one recorded mass assesses the mass with the most ions (a tie: the lowest mass, viz_core.most_ions_mass); on a run holding one, every ion. Ions with no recorded mass are left out and counted. tail_pctl: the percentile the tail fit starts from. Returns the assessment data, the figure (a Plotly figure dict, or figure_error), the counts, which mass was assessed (mass_key, mass_label) and why (mass_choice: 'selected', "the run's only mass" or 'most ions'), and the run's ion count per mass (mass_counts). The gas bath, the RF periods and the title's drive summary are the deck the run flew (its provenance); deck_note says when the run does not record it and the loaded deck was read in its place; notes lists every note (result_notes). With the figure, its tables (result_table): the estimators per axis, then the histograms the figure draws, bin by bin.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `masses` | Mass | list \| None |  | none | from the session's `masses` | Mass keys of the ions to assess (as deck.choices lists them, each with its ion count); empty: the run's mass with the most ions (a tie: the lowest mass); the estimators take one mass, so a selection must leave exactly one species. |
| `tail_pctl` | Tail-fit from | float |  | 20.0 | ≥ 0.0, ≤ 100.0 | Percentile of the kinetic-energy distribution the tail fit starts from (0 to 100). |
| `bins` | Bins | int |  | 80 | ≥ 1 | Histogram bins for the velocity and energy distributions. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | Color palette of the x, y and z histograms (its first three colors) and the T_slope curve (its fourth); the Gaussian and the T_var curve keep the text color. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |

### `assembly`

#### `assembly.beam`

The open assembly's beam: its kind (from_stage: born by flying a stage's own source; declared: a packet stamped with the declaration it was generated from; literal: rows with no stamp; single: one ion), a chip and a status line saying so, the ion count, the mass and charge, the run seed a declaration draws with and where it comes from, the declaration as the form shows it (when stamped), and the tables the form needs (formats, scalars with labels and units, distributions and their parameters, plane fields, the Twiss units, the curvature above which a fitted ellipse is approximate). For a beam born from a stage, what makes it and where its source is edited. Refuses when no assembly is open.

Kinds: query.

No arguments.

#### `assembly.beam_check`

Check a declaration without writing anything: each refusal by its field in beam_spec's words (n, a format, the axis, a plane's field, a scalar or one of its parameters, the seed, the mass), emittance, beta and alpha per plane that passes (beam_spec.envelope_to_twiss, with TWISS_UNITS), describe()'s lines, and a status line. Refuses when no assembly is open.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `n` | Ions | int \| None |  | none |  | How many ions the declaration draws. |
| `position_format` | Position | str \| None |  | none | one of `"xyz"` (x, y, z), `"cylindrical"` (r, θ, z), `"beam_envelope"` (Beam envelope) | The position format (beam_spec.POSITION_FORMATS). |
| `velocity_format` | Velocity | str \| None |  | none | one of `"velocity_vector"` (Velocity), `"direction_speed"` (Direction, speed), `"direction_ke"` (Direction, energy), `"direction_momentum"` (Direction, momentum), `"beam_envelope"` (Beam envelope) | The velocity format (beam_spec.VELOCITY_FORMATS); beam_envelope in either sets both. |
| `axis` | Axis | str \| None |  | none | one of `"x"`, `"y"`, `"z"` | The direction a beam envelope travels; divergences are angles relative to it. |
| `axis_sign` | Direction of travel | float \| None |  | none |  | +1: toward +axis; -1: toward -axis (beam envelope). |
| `scalars` | Scalars | dict \| None |  | none |  | {scalar: {kind, parameters}}: each scalar the formats need (and tob_us), its distribution and parameters. |
| `planes` | Planes | dict \| None |  | none |  | {plane: {size_mm, divergence_mrad, focus_mm, center_mm, mean_angle_mrad, distribution}} of a beam envelope, one per transverse plane. |
| `seed` | Seed | int \| None |  | none |  | The seed of every random draw; empty: the run seed (source.seed of the stage being edited). |

#### `assembly.beam_fit`

Fit a beam envelope to the packet's rows (beam_spec.derive_declaration) and return it as the form shows it, with each plane's curvature (beam_spec.curvature_frac: 0 when the rows are an ellipse, toward 1 for a curved filament) and its text, the worst, the threshold above which the fit describes the packet only approximately (FIT_CURVATURE_WARN) and that warning. Below FIT_CURVATURE_MIN_IONS rows the form still fills, but no curvature is read: each plane's curvature is None, curvature_unread and the text say why (the count and the minimum), worst is None and nothing warns. Writes nothing: the form fills, and assembly.set_beam writes. Refuses a beam born from a stage (its rows exist only when it flies), one ion, and an assembly with no ion mass.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `axis` | Axis | str \| None |  | none | one of `"x"`, `"y"`, `"z"` | The direction of travel; empty: the component with the largest mean speed. |

#### `assembly.beam_phase`

The packet's phase space per transverse plane (viz.beam_phase): each ion's position against its angle to the direction of travel, with the ellipse of a declared envelope (beam_spec.envelope_ellipse, two sigma) over it: the form's declaration when given, else the packet's stamp, else none. Each plane carries its figure, a caption (the declaration's emittance, or the rows' curvature when the form was fitted to the packet or there is no declaration), the rows' curvature (beam_spec.curvature_frac; None below FIT_CURVATURE_MIN_IONS, with curvature_unread saying why and the caption saying it was not read), and the q, q' values as a table. Refuses a beam born from a stage (its rows exist only when it flies) and one ion.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `form` | Declaration | dict \| None |  | none |  | A declaration as the form sends it, whose ellipse is drawn; empty: the packet's stamp (beam.source), if any. |
| `fitted` | Fitted | bool |  | false |  | The declaration was fitted to the packet (assembly.beam_fit): the captions give the curvature. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | The series colors: the points first, the ellipse second. |

#### `assembly.close`

Close the assembly, leaving a single deck: the stage being edited stays loaded as the deck, with its build. Edits not saved stay in the history (Undo reopens the assembly as it was). Refuses when no assembly is open.

Kinds: recorded, undoable. Makes stale: the geometry stage.

No arguments.

#### `assembly.fly`

Fly the assembly's beam through every stage (staged_flight. fly_packet): born from the birth stage's source (beam.from_stage) or the document's packet, posed into the world, flown through each stage in its own field and handed across each seam. Every stage whose build is not current is solved first, inside this job (through the solver's caches). The seams are measured before the flight. Keeps the flight as the assembly's Handoff (assembly.show): per stage entered, handed on, detected and lost by reason, every count over the whole packet; and every ion's path in world coordinates, which the View's whole assembly draws (view.paths with subject 'assembly'). A one-ion beam flies as a packet of one. seed: the packet's base seed (collisions); empty: the beam's own, else 0; the one used is recorded here. Run as a job, it reports progress per stage solved and per ion, and can be stopped (a stopped flight keeps nothing: its counts would cover part of the packet).

Kinds: recorded, job.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `seed` | Seed | int \| None |  | none |  | The packet's base seed (each ion's collisions); empty: the beam's own seed, else 0. |

#### `assembly.load`

Open an assembly (an ion_gym.assembly/1 document) from a file or as text, replacing the loaded deck. It is read and checked (staged_flight.check_assembly: the schema, the stages and their inline specs, gas, exits, poses, stations, one charge, the declared metal's clearance, the beam) and NOTHING is solved; its first stage becomes the live deck (the stage being edited). Refuses, in the core's words, a document any check refuses; the deck loaded before then stays. Returns the assembly's name, its stages and the stage being edited.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Assembly file | str \| None |  | none |  | The assembly JSON file to open; empty: give it as text. |
| `text` | Assembly JSON | str \| None |  | none |  | The whole assembly as JSON text; empty: give a file. |
| `loaded_from` | Loaded from | str \| None |  | none |  | The file the text came from, against which inline stages resolve their meshes. Empty: none. |

#### `assembly.save`

Write the assembly document with every stage's current deck inline (the edits made in every workspace) and the beam as edited. With a path: writes that file, .json added when its name lacks it, refusing a name ending in another file kind's ending (deckfile.save_name), one inside the shipped examples and a folder that does not exist; the assembly then counts as saved there. Without one: returns the bytes and the file name, for a front end to send to this computer (the name given in filename, .json added when it lacks it; empty, the assembly's own file name); the assembly does not count as saved. Returns {path, n_bytes, written} (the file written, its size on disk) or {data, filename, n_bytes}.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | File | str \| None |  | none |  | The assembly file to write (.json, added when the name lacks it); empty: the bytes are returned for a download instead. |
| `filename` | File name | str \| None |  | none |  | The name the file is sent to this computer under, without a folder (its ending added when it lacks it); empty: the engine's own name for it. Only for a file sent, not one written into a folder. |

#### `assembly.seams`

Each seam (a stage's exit plane, in world coordinates) measured on the two stages' solved fields (staged_flight.measure_seam): the worst-case \|E\| on the plane over every drive phase, its DC part, the limit, and the verdict (dead, or live: stated, never refused). A seam whose two stages are not both solved for their geometry and drive as they stand is listed unmeasured, with the reason. Refuses when no assembly is open.

Kinds: query.

No arguments.

#### `assembly.select`

Make a stage the live deck: the stage every workspace edits, solves and draws. Its edits write back to the assembly document; the stage edited before keeps its edits and its build. Refuses a name that is not one of the assembly's stages.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `stage` | Stage | str |  | required | from the session's `stages` | The stage to edit, by name. |

#### `assembly.set_beam`

Regenerate the assembly's packet from a declaration (beam_spec.generate_packet, at the assembly's beam.mz) and stamp it with the declaration (beam.source); one undoable command. The packet it replaces (literal rows, a stamped packet or one ion) goes, and Undo brings it back; the result says when it carried no stamp. Every random draw takes the run seed, recorded here. Refuses a beam born from a stage (beam.from_stage: set in the JSON), an assembly with no ion mass, a list distribution (an array: declared in the JSON), and every refusal assembly.beam_check states, naming its field.

Kinds: recorded, undoable.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `n` | Ions | int \| None |  | none |  | How many ions the declaration draws. |
| `position_format` | Position | str \| None |  | none | one of `"xyz"` (x, y, z), `"cylindrical"` (r, θ, z), `"beam_envelope"` (Beam envelope) | The position format (beam_spec.POSITION_FORMATS). |
| `velocity_format` | Velocity | str \| None |  | none | one of `"velocity_vector"` (Velocity), `"direction_speed"` (Direction, speed), `"direction_ke"` (Direction, energy), `"direction_momentum"` (Direction, momentum), `"beam_envelope"` (Beam envelope) | The velocity format (beam_spec.VELOCITY_FORMATS); beam_envelope in either sets both. |
| `axis` | Axis | str \| None |  | none | one of `"x"`, `"y"`, `"z"` | The direction a beam envelope travels; divergences are angles relative to it. |
| `axis_sign` | Direction of travel | float \| None |  | none |  | +1: toward +axis; -1: toward -axis (beam envelope). |
| `scalars` | Scalars | dict \| None |  | none |  | {scalar: {kind, parameters}}: each scalar the formats need (and tob_us), its distribution and parameters. |
| `planes` | Planes | dict \| None |  | none |  | {plane: {size_mm, divergence_mrad, focus_mm, center_mm, mean_angle_mrad, distribution}} of a beam envelope, one per transverse plane. |
| `seed` | Seed | int \| None |  | none |  | The seed of every random draw; empty: the run seed (source.seed of the stage being edited). |

#### `assembly.show`

The open assembly as plain data: its name, file and schema, whether it is edited since it was loaded or saved, its stages in flight order (name, coordinates, gas, pose and exit in words, field state, the cost of solving it, born here), the beam in one line, the seams (each stage's exit, in world coordinates), what Solve all stages would solve and what it costs, what each choice of What flies flies (the whole assembly or the stage being edited alone: births, seams, what is solved first), and the last assembly flight's Handoff (per stage entered, handed on, detected and lost by reason; the seams measured before it; stale once a stage or the beam changes). Refuses when no assembly is open.

Kinds: query.

No arguments.

#### `assembly.solve`

Solve (or load from the cache) and weight the field of each named stage, in flight order; empty: every stage whose field is not current for its geometry and drive. Each stage builds exactly as field.solve builds a deck (through the solver's caches). Returns, per stage, where its field came from (field_source: 'session', 'cache', 'solved' or 'built', as field.solve), its seed and its ion count. Run as a job, it reports progress per stage and can be stopped.

Kinds: recorded, job.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `stages` | Stages | list \| None |  | none | from the session's `stages` | The stages to solve, by name; empty: every stage not yet solved for its geometry and drive. |

### `bounds`

#### `bounds.set`

Set the bounding planes.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `x_min_on` | Plane at x min | bool \| None |  | none |  | Enable the bounding plane at x = x_min: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `x_min` | x min | float \| None | mm | none |  | Position of the min bounding plane on x (used when x_min_on is on). On an r-z deck x is the axis and y the radius. |
| `x_max_on` | Plane at x max | bool \| None |  | none |  | Enable the bounding plane at x = x_max: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `x_max` | x max | float \| None | mm | none |  | Position of the max bounding plane on x (used when x_max_on is on). On an r-z deck x is the axis and y the radius. |
| `y_min_on` | Plane at y min | bool \| None |  | none |  | Enable the bounding plane at y = y_min: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `y_min` | y min | float \| None | mm | none |  | Position of the min bounding plane on y (used when y_min_on is on). On an r-z deck x is the axis and y the radius. |
| `y_max_on` | Plane at y max | bool \| None |  | none |  | Enable the bounding plane at y = y_max: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `y_max` | y max | float \| None | mm | none |  | Position of the max bounding plane on y (used when y_max_on is on). On an r-z deck x is the axis and y the radius. |
| `z_min_on` | Plane at z min | bool \| None |  | none |  | Enable the bounding plane at z = z_min: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `z_min` | z min | float \| None | mm | none |  | Position of the min bounding plane on z (used when z_min_on is on). On an r-z deck x is the axis and y the radius. |
| `z_max_on` | Plane at z max | bool \| None |  | none |  | Enable the bounding plane at z = z_max: an ion crossing it ends with fate 'bounding plane' (code 3). Off: no plane there. |
| `z_max` | z max | float \| None | mm | none |  | Position of the max bounding plane on z (used when z_max_on is on). On an r-z deck x is the axis and y the radius. |

### `cache`

#### `cache.clear`

Purge the whole solved-field cache, as a job: every disk entry AND every in-process basis cache (planar, r-z, STL, 3-D compose gradients); the next solve recomputes. Each entry is deleted whole, one after another; progress gives entries done of the total and a note with the bytes freed so far. A stop takes effect between entries: the result says how many were removed, the bytes freed and how many remain, each left whole. Returns disk_entries (removed), bytes_freed, total (entries found), remaining, missing (already gone), stopped, memory_entries (in-memory fields dropped) and note. A purge that fails part way is refused with what was removed, the in-memory count and each path not deleted, never reported as a clear.

Kinds: recorded, effect, destructive, job.

No arguments.

#### `cache.export`

Export one cache entry as a portable field bundle plus the deck JSON that produced it (field_io.export_field_bundle). An entry that predates descriptors exports its arrays only (deck None).

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `key` | Cache entry | str |  | required | from the session's `cache_keys` | The field-cache entry to export (cache.list names them). |
| `out_dir` | Export folder | str |  | required |  | Folder the field bundle (.npz) and the deck JSON are written to; an existing folder (files.folders lists them, files.make_folder makes one). |

#### `cache.list`

The disk cache's entries (fa_cache.entries), one row each with what a cache listing shows: key; deck (the deck that solved it) and produced_by (every deck that used it); shape (grid nodes per axis of one stored array), pitch_mm and n_electrodes (null when the entry does not record them); bytes; arrays (count); created and modified (ISO 8601 with the UTC offset; modified moves on every reuse) and mtime (seconds); the descriptor; and any problem reading it. Rows are sorted by key. Also the cache root and total_bytes; units gives the unit of each quantity.

Kinds: query.

No arguments.

#### `cache.remove`

Remove the cache entries named, as a job; each one's next build re-solves. Every key is checked before any entry is touched: a key that is not a cache key, or names a link, refuses the whole removal. The in-process caches are kept. Each entry is deleted whole, one after another; progress gives entries done of the total and a note with the bytes freed so far. A stop takes effect between entries: the result says how many were removed, the bytes freed and how many remain, each left whole. Returns disk_entries (removed), bytes_freed, total (keys named), remaining, missing (already gone), stopped, memory_entries (0: none dropped) and note. A removal that fails part way is refused with what was removed and each path not deleted, never reported as done. One history entry, however many keys.

Kinds: recorded, effect, destructive, job.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `keys` | Cache entries | list |  | required | from the session's `cache_keys` | The field-cache entries to delete (cache.list names them); each one's next build re-solves. |

### `deck`

#### `deck.advisories`

The loaded deck's advisories (SimSpec.advisories): configurations that are legal but ill-advised, each stating its reason. A flight still runs; the build raises each as an advisory warning. Returns {advisories: [{text, level: 'advisory', scope: 'deck', label}]} (empty when there are none). A front end shows them with the view advisories view.scene returns (scope 'view': where the views are cut), each kind under its label.

Kinds: query.

No arguments.

#### `deck.changes`

What changed in the loaded deck since it was loaded from, or last saved to, a file: as the edit commands that make the change (sections.edit_commands), each with its object and what changed from what, and n_changes, the count of changed values. When those commands do not reproduce the deck exactly (an electrode's shapes, a reordered list), reproduces is false and other lists the values they leave out. Also where Save deck writes unless told otherwise (save_default: the deck's own folder unless that is the shipped examples, then the outputs folder), whether a file is already there and its plan (what a save to a folder writes besides the deck: the meshes it reads, when they are in the mesh cache; None otherwise), and the same for the Deck JSON tab's text (save_text_default: the file name with '_edited', deck.save text).

Kinds: query.

No arguments.

#### `deck.check`

Check a deck given as text or as a file without loading it: does it parse, the refusals deck.load_json would meet, its advisories, what solving it costs (sim_build.sizing_for) and what differs from the loaded deck, each with the line of the text it sits on (None when it names no value of the text). passes: it parses and nothing refuses it, so Apply would load it. Each change gives the earliest pipeline stage it alone makes stale (raster, solve, weights, fly); text that edits the source of a loaded deck whose source is not set lists source.is_set false to true, as Apply sets it. A deck file's relative resources (STL files) resolve beside it; text's beside loaded_from, as deck.load_json reads them, and against the working folder without one.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `text` | Deck JSON | str \| None |  | none |  | The deck as JSON text; give this or path. |
| `path` | Deck file | str \| None |  | none |  | A deck JSON file to check; give this or text. |
| `loaded_from` | Loaded from | str \| None |  | none |  | With text: the deck file the text came from, against which its relative resources (STL files) resolve, as deck.load_json takes it. Empty: none. Refused with path, whose resources resolve beside that file. |
| `min_feature_mm` | Smallest feature | float \| None | mm | none | > 0.0 | The narrowest gap that matters; sizes it in cells at the deck's pitch. Empty: not sized. |

#### `deck.choices`

The values each dynamic argument may take now (engine.choices): for every source an argument names in its schema (x-choices-from), the names the commands accept, in the deck's own order where it has one. An empty source says why (no deck is loaded, no stored run). Returns {sources: {source: {values: [...], why: null or text}}}; masses also carries counts, the number of the active run's ions at each mass, in the order of values, and mode_labels, {label_mode: [each mass as ion_label names it in that mode, with the charge the run flew]}; deck_masses carries labels, each of the deck's masses as m/z with its mass and charge, in the order of values.

Kinds: query.

No arguments.

#### `deck.examples`

The shipped example decks, for a front end's I/O workspace: each deck's path, its path inside the examples folder, its name, the first line of its notes, whole (summary; a deck whose notes are one paragraph gives all of it, and a front end shortens it for its layout), its solve coordinates and depth, and coords_label, how they are shown ('r-z', 'x-y' or '3-D', engine.display.coords_label). A JSON file there that is not a deck (no geometry) is not listed; one that cannot be read is listed with its problem, never dropped. A deck marked "_ui_hidden": true ships (notebooks and tests fly it) but is not offered as an example: it is left out of decks and named in hidden (its path inside the examples folder), so a front end can say how many are held back.

Kinds: query.

No arguments.

#### `deck.from_meshes`

Make a deck from the staged meshes and load it, as one undoable command; nothing is solved. One electrode per mesh, in the order of the sorted names, each at 0 V, no RF groups (drives are set as on any deck); the ion source not set (source.is_set false: nothing places one, and fly.run refuses until source.set sets it); the domain is the meshes' box with the margin on every side, at the pitch, solved in full 3-D or in 2-D as solve_as states (io.stl_upload.spec_from_upload). The meshes are installed by their content in the uploads folder, side by side under their file names (io.stl_upload.install_dir, as an uploaded deck's are), and the deck reads them there with a stl_manifest, so its JSON alone reloads on this machine. Before anything is installed the meshes are voxelized as the route builds them, at the preview pitch (io.stl_upload. mesh_overlap). Refuses by name: no meshes, a file that is not an STL or not staged, a name used twice, overlapping metal (the meshes by name, the node, how many more), a mesh the pitch leaves no node of, and anything deck.load_json refuses. Returns the summary with the deck's name, its electrodes, the pitch, the margin, how it is solved, where its meshes are installed and notes.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `meshes` | Meshes | dict |  | required |  | The staged meshes as {file name: sha256}, as the mesh upload answers (its manifest): each is read again from the uploads folder and its bytes checked against the sha256. |
| `pitch_mm` | Pitch | float | mm | required | > 0.0 | The solve's node spacing, mm per node. It has no default: the engine proposes no pitch. |
| `name` | Deck name | str \| None |  | none |  | The new deck's name. Empty: user_mesh_deck, one generic name for every mesh set (never read from the files' names). |
| `names` | Electrode names | dict \| None |  | none |  | {file name: electrode name} for the meshes whose electrode is named otherwise than its file. Empty: every electrode takes its file's name without the extension. Electrodes are numbered in the order of the sorted names. |
| `margin_mm` | Margin | float | mm | 2.0 | ≥ 0.0 | Vacuum around the meshes on every side, mm. |
| `solve_as` | Solve as | str |  | "3d" | one of `"3d"` (Full 3-D), `"2d"` (2-D (x–y plane)) | 2-D works in the x–y plane: each mesh is cut across z at its own centroid, and that section is solved as unchanging along z (the views draw it over the meshes' z extent). Full 3-D solves the meshes as they are. Either way the views take z as the axial coordinate, as on every 3-D deck: export the meshes with their axis along z. |

#### `deck.load`

Open a deck from a JSON file.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Deck file | str |  | required |  | The deck JSON file to open. |

#### `deck.load_json`

Replace the deck with one given as JSON text. loaded_from: the deck file the text came from, against which its relative resources (STL files) resolve; empty when it has none. The text is read as JSON only, never as a file name. Its STL meshes are checked before it replaces the deck (io.stl_resolve.preflight_stls): a mesh that cannot be found, or does not match the deck's manifest, refuses with the report naming it, and the loaded deck stays. Text that edits the source of a loaded deck whose source is not set sets it (source_set_by_text), and notes says so.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `text` | Deck JSON | str |  | required |  | The whole deck as JSON text. |
| `loaded_from` | Loaded from | str \| None |  | none |  | The deck file the text came from: its relative resources (STL files) resolve against it. Empty: none. |

#### `deck.mesh_sizing`

What the staged meshes are and what a deck made from them costs, before anything is made: one row per mesh (electrode label in the order of the sorted names, name, file, faces, extent in mm, its box in the deck's frame), what they span together (units_line: read as millimeters, and that every mesh starts at 0, 0, 0 when it does), the default deck name (deck_name: io.stl_upload.DEFAULT_MESH_DECK_NAME, one generic name, never read from the files) and the deck's frame offset. With a pitch: the cost of the deck's solve as its route runs it (sim_build.sizing_for of the deck deck.from_meshes would make, 2-D sized as 2-D) as labeled lines (rows: Domain, Grid, Memory, Est. solve) and fields (cost). Without one: no cost, and the engine's words that it proposes none. warnings: the units check on the meshes' own union (physics.sizing. units_warnings, before the margin), then the cost's other warnings. notes: the cost's information, each {text, tone 'info'} (cost advice, such as a symmetry fold not declared; none without a pitch). Refuses, every problem by name, what deck.from_meshes refuses about the meshes and names.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `meshes` | Meshes | dict |  | required |  | The staged meshes as {file name: sha256}, as the mesh upload answers (its manifest): each is read again from the uploads folder and its bytes checked against the sha256. |
| `names` | Electrode names | dict \| None |  | none |  | {file name: electrode name} for the meshes whose electrode is named otherwise than its file. Empty: every electrode takes its file's name without the extension. Electrodes are numbered in the order of the sorted names. |
| `pitch_mm` | Pitch | float \| None | mm | none | > 0.0 | The solve's node spacing, mm per node. It has no default: the engine proposes no pitch. Empty: no cost and no raster. |
| `margin_mm` | Margin | float | mm | 2.0 | ≥ 0.0 | Vacuum around the meshes on every side, mm. |
| `solve_as` | Solve as | str |  | "3d" | one of `"3d"` (Full 3-D), `"2d"` (2-D (x–y plane)) | 2-D works in the x–y plane: each mesh is cut across z at its own centroid, and that section is solved as unchanging along z (the views draw it over the meshes' z extent). Full 3-D solves the meshes as they are. Either way the views take z as the axial coordinate, as on every 3-D deck: export the meshes with their axis along z. |

#### `deck.save`

Write the loaded deck (every edit and undo applied) as a deck JSON file. With a path: writes that file, .json added when its name lacks it, refusing a name ending in another file kind's ending (.csv, .npz; deckfile.save_name), a path inside the shipped examples (read-only) and a folder that does not exist; the deck then counts as saved there (deck.changes). Without one: returns the bytes and the file name, for a front end to send to this computer (the name given in filename, .json added when it lacks it; empty, deck.changes' save_default name); the deck does not count as saved, since the engine cannot read that file back. A mesh folder inside this machine's mesh cache (the uploads folder) is written as '.' (io.stl_upload.portable_stl_dir); with a path, the meshes it reads are then written beside the file (one with the same bytes already there is kept). Every destination is checked before anything is written, and the save refuses by name: a different file of the same name, a mesh name that is not a bare file name, and a destination outside the allowed folders; a write that fails leaves nothing this save wrote. The notes say so, as deck.changes' save_default plan says before the save; sent to this computer, the deck and those meshes go as one zip laid out the same way (deckfile.zip_name_of: the deck's name with .zip), as data (a deckfile.SentFile, the temporary file a front end streams). A relative mesh folder in a deck written to another folder than its own is rewritten to reach the same meshes from there (not copied); every such rewrite is stated in notes. With text: that deck text is written (or returned) instead of the loaded deck, refused unless deck.check passes it (deck.load_json's refusals); as given, unless a mesh folder is rewritten, then as its JSON with the rewrite stated. The loaded deck and the file it counts as saved to stay as they are; the download's name is the loaded deck's file name with '_edited' (deck.changes save_text_default). Returns {path, n_bytes, written, notes} (path: the file written; n_bytes: every byte the save wrote, the meshes written beside the deck included; written: [{path, n_bytes}], the deck first, measured on disk) or {data, filename, n_bytes, notes}.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | File | str \| None |  | none |  | The deck file to write (.json, added when the name lacks it); empty: the bytes are returned for a download instead. |
| `text` | Deck text | str \| None |  | none |  | Write this deck text instead of the loaded deck (the Deck JSON tab's edited text), refused unless deck.check passes it; the loaded deck and the file it counts as saved to are unchanged. |
| `filename` | File name | str \| None |  | none |  | The name the file is sent to this computer under, without a folder (its ending added when it lacks it); empty: the engine's own name for it. Only for a file sent, not one written into a folder. |

#### `deck.set_info`

Set the deck's name and notes.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Deck name | str \| None |  | none |  | The deck's name; a flight's stored run is named after it. |
| `notes` | Notes | str \| None |  | none |  | Free-text notes kept with the deck. |

#### `deck.show`

The loaded deck as it is now (every edit and undo applied), as plain data: the whole deck, or one top-level section of it (source, geometry, stations, ...), with its name and coords_label, how its solve coordinates are shown ('r-z', 'x-y' or '3-D', engine.display.coords_label). Refuses an unknown section, naming the deck's sections.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `section` | Section | str \| None |  | none | from the session's `deck_sections` | One top-level section of the deck (source, geometry, stations, ...); empty: the whole deck. |

#### `deck.validate`

Check the loaded deck; returns the list of refusals (empty when the deck is valid).

Kinds: query.

No arguments.

#### `deck.values`

The loaded deck's current value of every argument a setter command takes, read from the place that command writes, in the argument's own unit: what a form for that command starts from. Running the setter with these values changes nothing. clear_* flags are not values and are left out. Returns {command, name, values: {argument: value}}; source.set adds derived, read only: each mass's m/z, with its label, and total_ions, the number of ions a flight births (n_ions per mass times the masses, SourceSpec.total_ions: the solver's own count) with its note, the count and the numbers the ions take in words.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `command` | Setter | str |  | required | one of `"source.set"`, `"integration.set"`, `"gas.set"`, `"bounds.set"`, `"deck.set_info"`, `"geometry.set_field_method"`, `"drive.set_group"`, `"drive.set_dc_group"`, `"electrode.assign"`, `"drive.set_dc"`, `"source.set_seed"`, `"drive.set_group_members"`, `"drive.set_dc_members"`, `"drive.retune_tw"`, `"station.set"`, `"geometry.set_symmetry"` | The setter whose values to read. |
| `name` | Object name | str \| None |  | none |  | For a setter of one named object, the object: the electrode (drive.set_dc, electrode.assign), the RF drive group (drive.set_group, drive.set_group_members), the DC ladder (drive.set_dc_group, drive.set_dc_members), the traveling wave's prefix (drive.retune_tw) or the station (station.set). Empty for the others. |

### `drive`

#### `drive.add_dc_group`

Add a DC ladder, given in its deck form.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `group` | DC ladder | dict |  | required |  | The DC ladder as a deck writes it: {name, v_in, v_out, interp ('linear' or 'weights'), mode ('set' or 'add'), uniform}; its name must be new. A key a DC ladder does not have is refused by name. |

#### `drive.add_group`

Add an RF drive group, given in its deck form.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `group` | RF group | dict |  | required |  | The RF drive group as a deck writes it: {name, waveform, amplitude_v, frequency_hz, phase_deg, offset_v, duty, table_t_us, table_v, interp}; its name must be new. A key an RF group does not have is refused by name. |

#### `drive.autonumber_dc`

Number a DC ladder's members 1, 2, ... in one of two ways. By z (the default): by ascending axial center of their solve masks (io.lattice.mask_axial_center_mm), so the first electrode voltage lands on the member at the lowest axial position; the order comes from the geometry the solver used, so it needs the field built for the deck's current geometry, and it is refused on a 2-D x-y cross-section (no axial order) and for a member with no solve mask. By name: by the number in the members' names (the order drive.build_dc_ladder builds by), with no solve; a name with no number, or two that order the same, is refused by name. Returns the members in their new order (with their axial centers, by z).

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | DC ladder | str |  | required | from the session's `dc_groups` | The DC ladder to number. |
| `by` | Number by | str |  | "z" | one of `"z"` (Axial position (z)), `"name"` (The number in the name) | z: by the members' axial positions in the solved field (needs a fresh field). name: by the number in their names, digit runs compared as whole numbers (E9 before E10); no solve needed. |

#### `drive.build_dc_ladder`

Make a DC ladder from its electrodes in one step: a new linear ladder (interp 'linear', not uniform) whose members are numbered 1 to N in ladder order, so the first electrode voltage lands on the first member and the last on the last, those between stepped evenly. The order is the electrodes' order as given, or by the number in their names (digit runs compared as whole numbers, so E9 comes before E10), read once here and stored as ladder numbers. A name pattern adds every electrode it matches, in the deck's order, after those given; one already in another DC ladder is left out and named. With dry_run nothing changes: the answer is what the build would do (the match, the members in order with each one's voltage, the order and why, a one-line summary and every refusal), for a front end to show before the build. Returns the ladder, its members in order and the summary.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `electrodes` | Members | list |  | required | from the session's `electrodes` | The ladder's electrodes, as picked (with any the pattern adds, at least 2). Each must be in no other DC ladder. |
| `name` | Ladder name | str \| None |  | none |  | A name no ladder in the deck has; the next free DC1, DC2, … to start. |
| `pattern` | Add by name | str \| None |  | none |  | * stands for any run of characters and ? for one; the pattern matches the whole name, capital and small letters as written. Its matches are added after the electrodes given, in the deck's order; one in another DC ladder is left out and named. |
| `order` | Order | str \| None |  | none | one of `"number"` (By the number in the name), `"picked"` (As picked) | number: by the numbers in the names, compared piece by piece (003_E1 before 038_E36, E9 before E10); a name with no number, or two that order the same (E01 and E1), is refused by name. picked: as the electrodes are given. Empty: by number when every name has one, else as picked. |
| `v_in` | First electrode voltage | float \| None | V | none |  | The voltage on the first electrode of the ladder. Needed to build. |
| `v_out` | Last electrode voltage | float \| None | V | none |  | The voltage on the last electrode; those between are stepped evenly by their number. Needed to build. |
| `mode` | Mode | str |  | "set" | one of `"set"`, `"add"` | 'set': the ladder owns its members' DC (derived from the first and last voltages; drive.set_dc refuses them). 'add': a float rail: each member keeps its own DC and the ladder's value is added on top. |
| `dry_run` | Preview only | bool |  | false |  | Answer what the build would do and change nothing: the match of the pattern (matched, added, not_added, said), the members in order with each one's voltage (members, columns), the order and why (order, order_said), a summary and the refusals. |

#### `drive.build_tw`

Lay a traveling wave on an ordered list of electrodes in one step (io.sim_spec.build_travelling_wave): n_phases RF groups named <prefix>0, <prefix>1, ... at stepped phases, and electrode j assigned to group j % n_phases (added to its other RF groups). A previous wave with the same prefix is replaced unless replace_existing is false. A name pattern adds every electrode it matches, in the deck's order, after those given; the phases step along that order. With dry_run nothing changes: the answer is the match, the ladder as the build would take it and the build's refusal, if any (the build tried on a copy of the deck), for a front end to show before the build. Returns the groups created and the electrodes assigned.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `electrodes` | Ladder, in order | list |  | required | from the session's `electrodes` | The ladder's electrodes in order along the wave (with any the pattern adds, at least 2); electrode j drives with phase group j % n_phases. |
| `pattern` | Add by name | str \| None |  | none |  | * stands for any run of characters and ? for one; the pattern matches the whole name, capital and small letters as written. Its matches are added after the electrodes given, in the deck's order, the order the phases step along. One in another wave or RF group is added too: the builder adds the phase group to its others. |
| `n_phases` | Phases | int \| None |  | none |  | Number of distinct phases, >= 2 (4 and 8 are common for SLIM). Needed to build. |
| `waveform` | Waveform | str |  | "square" | one of `"sin"`, `"square"`, `"table"` | 'square' (the stepped SLIM traveling wave) or 'sin'. A 'table' wave needs breakpoints the builder does not give, so it is refused. |
| `electrodes_up` | Electrodes up | int \| None |  | none |  | Square wave: how many adjacent ladder electrodes are high at any instant, 1..n_phases-1; sets each group's duty to electrodes_up / n_phases. Empty: duty 0.5. |
| `frequency_hz` | Frequency | float | Hz (shown in MHz, kHz, Hz) | 25000.0 |  | Drive frequency of every phase group. |
| `amplitude_v` | Amplitude (0-to-peak) | float | V | 50.0 |  | Amplitude, zero to peak, of every phase group. A unipolar 0..V drive is amplitude V/2 with offset V/2. |
| `offset_v` | Offset | float | V | 0.0 |  | Static offset of every phase group (0: bipolar about ground). |
| `phase_step_deg` | Phase step | float \| None | deg | none |  | Phase step from one group to the next. The sign sets the direction of travel (drive.reverse_tw flips it). Empty: the wave moves away from the first ladder electrode, toward the last: -360 / n_phases, since each later electrode then lags the one before it (with 2 phases, 180, a standing pattern either way). |
| `start_phase_deg` | Start phase | float | deg | 0.0 |  | Phase of the first group; group k gets start + k x step. It sets where the wave's wells sit at t = 0, which matters for a slow wave whose wells barely move during a flight; it does not change the step or the direction. |
| `prefix` | Group prefix | str |  | "TW" |  | Name prefix of the phase groups (<prefix>0, <prefix>1, ...); not ending in a digit. |
| `replace_existing` | Replace existing wave | bool |  | true |  | Replace a wave already built with this prefix (its groups and assignments). False refuses when a group of that name exists. |
| `dry_run` | Preview only | bool |  | false |  | Answer what the build would do and change nothing: the match of the pattern (matched, added, not_added, said), the ladder as the build would take it (electrodes) and the build's refusals, found by building on a copy of the deck. |

#### `drive.import_groups`

Replace the loaded deck's RF drive groups and DC ladders with another deck's (io.sim_spec.load_drive_template), leaving geometry, physics, integration and source as they are. Every electrode's group and ladder membership is cleared, since the old groups are gone; each electrode keeps its own DC. Refuses a file that is not a readable, valid deck. Returns the groups removed and loaded, how many electrodes had their membership cleared, so the swap is never silent, and the refusals the deck now meets until electrodes join the new groups (a DC ladder needs its members), which a solve would give; summary says it all in one line.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Deck file | str |  | required |  | The deck JSON file whose drive groups and DC ladders to take. |

#### `drive.list_tw`

The traveling waves in the loaded deck, read as the core reads them (RF groups named <prefix><integer>, two or more per prefix), and kept when they are waves (is_wave: three or more phase groups, or two with a direction of travel). For each: prefix, n_phases, groups in phase order, the ladder's electrodes (in an order that reproduces the cyclic assignment, or None), each group's members, and the shared waveform, electrodes_up, duty, frequency_hz, amplitude_v, offset_v and phase_step_deg; start_phase_deg is the first group's phase, the start the step counts from (any start is the same wave shifted in time; drive.build_tw and drive.retune_tw take it as Start phase). toward is the ladder electrode the wave moves toward (the first or the last of `electrodes`, from the sign of the phase step: io.sim_spec.tw_heading; drive.reverse_tw swaps it); it is None, with the reason in toward_why, for a step of 0 or 180 deg (a standing pattern), an unknown step, a 'table' waveform (it ignores the phase), groups that differ in waveform or frequency, or an unknown ladder order. A parameter the deck does not determine is None and named in not_recoverable with the reason; also_matched names other groups the prefix matches, which retune and reverse also change. A ladder named like a wave that is not one (a confinement pair RF1, RF2 at 0 and 180 deg) is in not_waves instead, with the same fields and a note saying why. Returns {travelling_waves: [...], not_waves: [...]}.

Kinds: query.

No arguments.

#### `drive.remove_dc_group`

Remove a DC ladder no electrode belongs to.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | DC ladder | str |  | required | from the session's `dc_groups` | The DC ladder to remove; refused while an electrode belongs to it. |

#### `drive.remove_group`

Remove an RF drive group no electrode belongs to.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | RF group | str |  | required | from the session's `drive_groups` | The RF drive group to remove; refused while an electrode belongs to it. |

#### `drive.retune_tw`

Retune an existing traveling wave in one step (io.sim_spec.retune_travelling_wave): every value given is written to every phase group of the wave (every RF group whose name starts with the prefix); each group keeps its phase unless phase_step_deg re-steps the ladder or start_phase_deg moves its start. Empty arguments are unchanged. Returns the groups retuned.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `prefix` | Traveling wave | str |  | required | from the session's `travelling_waves` | The wave's group-name prefix (drive.list_tw lists them). |
| `amplitude_v` | Amplitude (0-to-peak) | float \| None | V | none |  | Amplitude, zero to peak, of every phase group. |
| `frequency_hz` | Frequency | float \| None | Hz (shown in MHz, kHz, Hz) | none |  | Drive frequency of every phase group. |
| `waveform` | Waveform | str \| None |  | none | one of `"sin"`, `"square"`, `"table"` | Waveform of every phase group: 'square' or 'sin' ('table' needs breakpoints and is refused unless the groups have them). |
| `offset_v` | Offset | float \| None | V | none |  | Static offset of every phase group. |
| `electrodes_up` | Electrodes up | int \| None |  | none |  | Square wave: electrodes high at any instant, 1..N-1 for the wave's N phase groups; sets each group's duty to electrodes_up / N. |
| `phase_step_deg` | Phase step | float \| None | deg | none |  | Re-step the ladder: group k (in phase-index order) gets phase start + k x step, the start kept unless Start phase is given. Empty: every phase is kept. |
| `start_phase_deg` | Start phase | float \| None | deg | none |  | Phase of the first group. Alone, it shifts every phase by one angle (the steps kept); with a phase step, group k gets start + k x step. It sets where the wave's wells sit at t = 0, which matters for a slow wave. Empty: kept. |

#### `drive.reverse_tw`

Reverse a traveling wave's direction of travel (io.sim_spec.reverse_travelling_wave): every phase of the groups whose name starts with the prefix is negated; amplitude, frequency, waveform, duty and offset are untouched. Doing it twice restores the wave. Returns the groups reversed.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `prefix` | Traveling wave | str |  | required | from the session's `travelling_waves` | The wave's group-name prefix (drive.list_tw lists them). Every group whose name starts with it is reversed, so a ladder split into halves stays continuous. |

#### `drive.set_dc`

Set one electrode's DC voltage.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `electrode` | Electrode | str |  | required | from the session's `electrodes` | The electrode to set. A member of a 'set'-mode DC ladder is refused: its DC comes from the ladder's first and last electrode voltages. |
| `volts` | DC voltages | float | V | required |  | Static (DC) potential on the electrode. In an 'add'-mode ladder the ladder's value is added on top of it. |

#### `drive.set_dc_group`

Set one DC ladder's end voltages and mode.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | DC ladder | str |  | required | from the session's `dc_groups` | The DC ladder to change. |
| `v_in` | First electrode voltage | float \| None | V | none |  | The voltage on the first electrode of the ladder, the member with the lowest ladder number (on every member of a uniform ladder). A re-weight, never a re-solve. |
| `v_out` | Last electrode voltage | float \| None | V | none |  | The voltage on the last electrode, the member with the highest ladder number; those between are stepped evenly by their number (or placed by their dc_weight). A uniform ladder copies the first. |
| `mode` | Mode | str \| None |  | none | one of `"set"`, `"add"` | 'set': the ladder owns its members' DC (derived from the first and last voltages; drive.set_dc refuses them). 'add': a float rail: each member keeps its own DC and the ladder's value is added on top. |

#### `drive.set_dc_members`

Set a DC ladder's whole membership and order in one step: afterwards exactly these electrodes belong to it, numbered in the order given (dc_index consecutive from the ladder's current lowest number, 0 for a ladder with none), so v_in lands on the first and v_out on the last. The same members in the same order change nothing (their numbers are kept). Electrodes that leave lose their ladder and number. An electrode in another ladder is refused (it leaves that ladder first). Returns the ladder, its members in order, and the electrodes added and removed.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | DC ladder | str |  | required | from the session's `dc_groups` | The DC ladder. |
| `electrodes` | Members, in order | list |  | required | from the session's `electrodes` | Every electrode in the ladder afterwards, in ladder order (v_in on the first, v_out on the last). A ladder that is not uniform needs at least 2; a uniform one may have none. |

#### `drive.set_group`

Set one RF drive group's fields.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Group | str |  | required | from the session's `drive_groups` | The RF drive group to change. |
| `amplitude_v` | Amplitude (0-to-peak) | float \| None | V | none |  | Drive amplitude, zero to peak: the group's electrodes get amplitude_v x w(t) on top of their DC (100 V is 200 V peak to peak). A table waveform's values multiply it. |
| `frequency_hz` | Frequency | float \| None | Hz (shown in MHz, kHz, Hz) | none |  | Drive frequency; for a stepped traveling wave, each phase group's rate. A sin or square drive at 0 Hz is a constant. A table waveform takes its timing from its table instead. |
| `phase_deg` | Phase | float \| None | deg | none |  | Phase offset of the waveform, w = sin(2 pi f t + phase). A traveling wave is groups stepped in phase; two confinement rails run 180 deg apart. |
| `offset_v` | Offset | float \| None | V | none |  | Static offset added to the waveform: V(t) = amplitude_v x w(t) + offset_v. Folds into the static field; amplitude 0 with an offset is a pure DC drive. |
| `waveform` | Waveform | str \| None |  | none | one of `"sin"`, `"square"`, `"table"` | 'sin' (analytic), 'square' (stepped: the traveling-wave and digital-trap drive; duty sets its high fraction) or 'table' (piecewise in time from table_t_us and table_v). |
| `duty` | Duty | float \| None |  | none |  | Square waves: the fraction of each period the drive is high (0.5 = half up, half down; with 8 stepped phase groups 0.25 holds two electrodes up). Strictly between 0 and 1. |
| `table_t_us` | Table times | list \| None | us | none |  | Table waveform: breakpoint times, strictly increasing, on the lab clock (time of birth plus flight time). Outside the table the waveform holds its end values. |
| `table_v` | Table volts | list \| None | V | none |  | Table waveform: the dimensionless multiplier of amplitude_v at each breakpoint, one per time in table_t_us. A step [0, 1] at [0, tau] is a delayed extraction pulse. |
| `interp` | Interpolation | str \| None |  | none | one of `"hold"`, `"linear"` | Table waveform: 'hold' (each value holds until the next breakpoint: stepped switching) or 'linear' (ramps between breakpoints). |

#### `drive.set_group_members`

Set an RF drive group's whole membership in one step: afterwards exactly these electrodes belong to it. Each electrode's other RF groups are untouched (an electrode may carry several drives). Returns the group, its members, and the electrodes added and removed.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | RF group | str |  | required | from the session's `drive_groups` | The RF drive group. |
| `electrodes` | Members | list |  | required | from the session's `electrodes` | Every electrode that belongs to the group afterwards; [] leaves it with none (a drive group may have no member). |

### `electrode`

#### `electrode.assign`

Set one electrode's drive-group and DC-ladder membership.

Kinds: recorded, undoable. Makes stale: the weights stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Electrode | str |  | required | from the session's `electrodes` | The electrode to change. |
| `rf_groups` | RF groups | list \| None |  | none | from the session's `drive_groups` | Every RF drive group this electrode belongs to (it may carry several drives at once, plus its DC). Replaces the whole list; [] leaves it in none. |
| `dc_group` | DC ladder | str \| None |  | none | from the session's `dc_groups` | The DC ladder this electrode belongs to, independent of its RF groups (clear_dc_group takes it out). |
| `dc_index` | Ladder number | int \| None |  | none |  | Its number in the ladder: the first electrode voltage lands on the lowest, the last on the highest, taps equally spaced by number. Stored as a number: a name is read only when asked (drive.build_dc_ladder's order by number, drive.autonumber_dc by name), comparing its digits as whole numbers, so E9 comes before E10. |
| `clear_dc_group` | Leave the DC ladder | bool |  | false |  | Take the electrode out of its DC ladder (an empty dc_group means unchanged). |
| `clear_dc_index` | Clear the ladder number | bool |  | false |  | Remove the electrode's ladder number (an empty dc_index means unchanged). |

### `field`

#### `field.list`

The saved field files (field_io.scan_fields): path, label, deck name, key, whether each matches the loaded deck's geometry, and any problem reading it (an unreadable file is a row, not a drop).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `directory` | Folder | str \| None |  | none |  | Folder to scan; empty: the fields folder. |

#### `field.load`

Reinstate a saved field for the loaded deck (field_io.load_field), so its next build is a cache hit with no re-solve. Refuses unless the file's key equals the deck's.

Kinds: recorded.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Field file | str |  | required |  | The saved field file (.field.npz); its key must equal the loaded deck's (same geometry and solve settings). |

#### `field.open`

Open a saved field file with its own deck: the deck the file records (field_io.read_spec_from_field) replaces the loaded one, and the file's field is reinstated for it (field_io.load_field), so its next build is a cache hit with no re-solve. Refuses a file that records no deck (saved before field files carried theirs), a deck that does not validate, and a field whose key is not its own deck's (the solver code changed since it was saved); the loaded deck is then unchanged.

Kinds: recorded, undoable. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Field file | str |  | required |  | The saved field file (.field.npz) whose own deck to open. |

#### `field.relabel`

Relabel a saved field in the local registry (field_io.set_label; never rewrites the field file).

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Field file | str |  | required |  | The saved field file. |
| `label` | Label | str |  | required |  | The new display label (not empty); kept in the local registry, never written into the file. |
| `directory` | Folder | str \| None |  | none |  | The fields folder whose registry holds the label; empty: the default fields folder. |

#### `field.save`

Save the loaded deck's solved field from the cache (never a re-solve) with its deck JSON beside it (field_io.save_field); the file names are the engine's (<deck>__<key8>.field.npz and .spec.json). Refuses when the deck has not been solved. Returns path (the field file), deck (the deck JSON, or None), n_bytes (both files' sizes on disk, in all), written ([{path, n_bytes}], the field file first) and notes: when the cache entry records no deck (an entry solved before entries recorded theirs, or from a deck with an empty name), no deck JSON is written, and the note says so. With send: the field file alone is sent to this computer instead (it carries its deck, so it opens alone; deckfile.FIELD_ONLY), as data (a deckfile.SentFile, the temporary file a front end streams), with filename, n_bytes and notes; no folder, label or deck JSON is written, and refused with a folder or a label (both belong to a folder the engine writes).

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `label` | Label | str \| None |  | none |  | Label stored with the saved field; empty: none. |
| `directory` | Folder | str \| None |  | none |  | Folder to save into, an existing one; empty: the fields folder. |
| `send` | Send to this computer | bool |  | false |  | Send the field file to this computer (the browser saves it) instead of writing it into a folder. |

#### `field.solve`

Solve (or load from cache) and weight the field for the loaded deck. seed fixes the births built with it; left empty, the deck's own seed is used, or a fresh one in random mode, and the one used is recorded here so a replayed script reproduces it. force rebuilds even when the last build still matches the deck. new_run: a new flight follows, so a random-mode deck with no seed draws fresh births (as each Fly does). Returns the seed, the ion count and field_source: 'session' (the session's build already matched; nothing was built), 'cache' (built from the solved field already in the disk cache), 'solved' (no disk entry before, one after: the field was solved now and cached), or 'built' (no disk entry before or after: served from this process's memory cache, or a route that keeps no solved field on disk).

Kinds: recorded, job.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `seed` | Seed | int \| None |  | none |  | Run seed the births are built with; empty: the deck's own seed, or a fresh one in random mode. |
| `force` | Solve again | bool |  | false |  | Rebuild even when the session's build already matches the deck (the solved field still comes from the cache when it is there). |
| `new_run` | For a new flight | bool |  | false |  | A new flight follows: a random-mode deck with no seed given draws fresh births, as each flight does. |

### `files`

#### `files.folders`

The folders a save may be pointed at, for a folder picker: places (the allowed folders, read-only last, each with path, label, note, role, read_only, exists, writable and why), and with a directory, here (that folder: path, label, place, crumbs from the place down, exists, writable, why, note, up and up_why), its folders (name, path, label, opens and open_why, writable, why and note; links followed, dot folders left out, by name), and the files there of the save's endings (for_command: names only, nothing opened), with files_note, empty (the sentence when the folder holds nothing listed), left_out and left_out_text past the listing limit, kinds_text and make_folder_why (why files.make_folder would refuse here, or None). writable is False, with why in the engine's words, outside the allowed folders, inside the read-only examples, for a file, for a folder that does not exist (the engine's own places excepted: the first save makes them) and for one the server may not write in.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `directory` | Folder | str \| None |  | none |  | The folder to show: an allowed folder or any folder inside one; empty: the allowed folders alone. |
| `for_command` | For the save | str \| None |  | none | one of `"deck.save"` (Save deck), `"assembly.save"` (Save instrument), `"field.save"` (Save solved field), `"run.save"` (Save run), `"run.export"` (Export run), `"cache.export"` (Export from the field cache) | The save the folder is for: the files of its endings are listed, by name; empty: folders only. |

#### `files.list`

Every file of a listed kind in the allowed folders (or one of them), one row each: path, name, folder, kind, size in bytes, when it was last written (seconds since the epoch), its label, a chip saying whether it fits the loaded deck (text and tone: ok, info, warn, err or plain), a note, any problem reading it, and its actions (the command that opens it with its arguments, or the reason that command would refuse). A deck row also says whether it is the loaded deck's file (loaded) and carries import_action: Import drive groups (drive.import_groups) with its note, for the import picker; it is not one of the row's actions. Also the folders with their roles and the count of each kind. A file listed twice (a folder inside another) is listed once. A folder inside an allowed folder is listed one level deep, as the allowed folders are (the shipped examples through their subfolders).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `kind` | Kind of file | str \| None |  | none | one of `"deck"` (Decks), `"assembly"` (Assemblies), `"field"` (Fields), `"run"` (Run files), `"export"` (Exports) | List only this kind; empty: every kind. |
| `directory` | Folder | str \| None |  | none |  | List only this folder: an allowed folder or any folder inside one; empty: every allowed folder. |

#### `files.make_folder`

Make one new folder, name, inside directory (an allowed folder or a folder inside one); returns its path, name and directory. Refuses an empty name, one with a space at either end, one holding '/' or '\', one starting with '.' ('.' and '..' included: such folders are not listed), a name already taken there, and a directory the server may not write in (files.folders' words: read-only, missing, a file, its permissions). One of the engine's own places not made yet is made first.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `directory` | In folder | str |  | required |  | The folder to make the new one in: an allowed folder or any folder inside one. |
| `name` | New folder name | str |  | required |  | The new folder's name: one folder, no '/'. |

#### `files.save_name`

The file name a save writes for a name given, before the save: name with the save's ending added when it lacks it (a deck or an assembly .json, a run's trajectory file .traj.npz, run.export's csv .csv and npz .traj.npz, view.capture .png, view.field_export .csv), or the reason the save would refuse it (a name ending in another file kind's ending, or an empty one), in the save's own words. Returns {for_command, kind, given, name, ending, what, added, problem, local} (what: the file as a sentence names it; added: the ending was added): name None when problem is not. The save itself applies the same rule (deckfile.save_name), so the name a front end shows is the name written.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `for_command` | For the save | str |  | required | one of `"deck.save"`, `"assembly.save"`, `"run.save"`, `"run.export"`, `"view.capture"`, `"view.field_export"`, `"field.save"`, `"download"`, `"view.field"`, `"physics.pe_surface"` | The save the name is for; download: a file sent from the allowed folders. |
| `name` | File name | str \| None |  | none |  | The file name as given, without its folder; empty for field.save, which names its own file. |
| `kind` | Format | str \| None |  | none | one of `"csv"`, `"npz"` | run.export's format (csv or npz); empty for every other save. |
| `text` | Deck text | str \| None |  | none |  | deck.save of this deck text (the Deck JSON tab's): whether its meshes go with it in a zip; empty: the loaded deck's. |

### `fly`

#### `fly.run`

Fly the loaded deck's ions. Builds the field first when the deck has changed since the last build (through the solver's caches). The seed used is recorded here, so a replayed script flies the same ions. ions: inclusive [first, last] index ranges to fly (empty: every ion), checked against the deck's ion count before anything is built; a stopped flight records the ranges that actually flew, so its replay flies exactly those. The flight is stored as a run under `name` (recorded, so a replay names it the same) and becomes the active run; a failed flight stores the ions that flew as '<name> (failed)'. workers: thread count (0: the package default). keep_traj: keep each ion's trajectory (False: fates and summaries only). check_every: ions between progress reports (0: about twenty per flight). replace_runs: drop the stored runs first (named in runs_cleared). Returns the flight (seed, ions flown of the total, how it ended, elapsed seconds) with the count of each fate code and its name (fate_counts, fate_names). Run as a job, it reports progress with the partial results and can be stopped; a stopped flight keeps the ions that flew.

Kinds: recorded, job.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `seed` | Seed | int \| None |  | none |  | Run seed; empty: the build's (the deck's own, or a fresh one in random mode). |
| `ions` | Ions to fly | list \| None |  | none |  | Ions to fly, as ranges first-last (0-99) or single ions (7), separated by commas, ascending and not overlapping; empty: every ion. Sent as inclusive [first, last] pairs, [[0, 99], [7, 7]]. |
| `name` | Run name | str \| None |  | none |  | Name of the stored run; empty: the deck's name and the time. |
| `workers` | Workers | int |  | 0 | ≥ 0 | Flight threads; 0: the package default. At most this machine's logical cores. Results are identical for a seed at any count. |
| `keep_traj` | Keep trajectories | bool |  | true |  | Keep each ion's trajectory; false keeps fates and summaries only (low memory). |
| `check_every` | Report every | int |  | 0 | ≥ 0 | Ions between progress reports; 0: about twenty reports per flight. |
| `replace_runs` | Clear stored runs | bool |  | false |  | Drop every stored run before this flight, once its field is built, so this flight's is the only one kept (the result counts them in runs_cleared). Off: the earlier runs stay beside it. |

### `gas`

#### `gas.set`

Set the background gas.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `enabled` | Gas on | bool \| None |  | none |  | Background gas on or off; off flies in vacuum (no collisions). |
| `gas` | Gas | str \| None |  | none | one of `"He"`, `"H2"`, `"N2"`, `"air"`, `"Ar"`, `"CO2"`, `"Kr"`, `"Xe"` | Buffer gas, a preset of the gas table (it sets the neutral mass). |
| `T_k` | Temperature | float \| None | K | none | > 0.0 | Buffer-gas temperature; sets the thermal velocity ions relax toward. Finite and > 0 (an absolute temperature). |
| `P_torr` | Pressure | float \| None | Torr | none |  | Buffer-gas pressure. Finite, > 0 when gas is on. |
| `sigma_m2` | Cross section | float \| None | m^2 | none |  | Hard-sphere ion-neutral cross section, flown for every ion under sigma_model 'fixed' (and the fallback for a gas the CCS fit does not cover). Larger means more frequent collisions; typical for N2 about 2.3e-18 m^2. |
| `sigma_model` | Cross-section model | str \| None |  | none | one of `"fixed"`, `"ccs_fit"` | Where the hard-sphere cross section comes from: 'fixed' (sigma_m2 for every ion) or 'ccs_fit' (the N2 drift-tube CCS fit at each ion's mass; another gas falls back to sigma_m2 with a warning). |
| `model` | Collision model | str \| None |  | none | one of `"hs"`, `"sds"` | Collision physics: 'hs' (discrete elastic hard-sphere collisions) or 'sds' (statistical diffusion: mobility-limited drift plus diffusion, for pressures where collisions are too frequent to sample). Whether any collisions run is set by enabled. |
| `gas_diam_nm` | Gas molecule diameter | float \| None | nm | none |  | Neutral gas molecule diameter, read only by the SDS model: it converts mobilities between gases and enters the mass-based mobility estimate. Air: about 0.366 nm. |

### `geometry`

#### `geometry.set_field_method`

Set how the field is derived.

Kinds: recorded, undoable. Makes stale: the raster stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `field_method` | Field method | str \| None |  | none | one of `"electrode_aware"`, `"plain_gradient"` | How E is differenced from the potential, on the 3-D routes: 'electrode_aware' corrects the field at metal surfaces (needed when ions pass close to electrodes); 'plain_gradient' skips that pass (faster; correct when ions stay off the surfaces). A planar deck always takes the plain gradient and an r-z deck the electrode-aware one, whatever is set here. |
| `channel_dtype` | Field precision | str \| None |  | none | one of `"float64"`, `"float32"` | Stored precision of the 3-D routes' drive-channel field stacks: float32 halves their memory; the gradient is always computed in float64, only storage changes. Planar and r-z decks do not read it. |

#### `geometry.set_pitch`

Set the solve's grid pitch (io.sim_spec.set_pitch): the domain is re-counted in cells at the new pitch, its walls moving outward by less than a cell where the extents do not divide; electrode shapes, voltages, source and gas never move. The solved field no longer matches (the cache keeps the old one). Refuses a pitch of 0 or less, the deck's own pitch, and a pitch set_pitch cannot apply (it names the axis and the way out). Returns the pitch before and after and what moved.

Kinds: recorded, undoable. Makes stale: the raster stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `pitch_mm` | Grid pitch | float | mm | required |  | The solve's node spacing (geometry.mm_per_gu), mm per node; more than 0. |

#### `geometry.set_symmetry`

Set the declared symmetry: the coordinates and each axis's plane. Each axis is none, a mirror plane or translational. Only the parts given change; an axis set to anything but a mirror drops its plane position. The result is checked by the deck's own rules (SymmetrySpec.validate) before it is written. Refused on a deck built from a scene, whose mirror planes are scene.grid.mirror. Returns the symmetry as stored, the parts changed and the plane positions dropped.

Kinds: recorded, undoable. Makes stale: the raster stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `coords` | Coordinates | str \| None |  | none | one of `"rz"` (r-z), `"xyz"` (x, y, z) | How the deck is solved: 'rz', axisymmetric in two dimensions (x the axis, y the radius), or 'xyz', Cartesian (two-dimensional when the depth is 0). Changing it re-solves the field. |
| `x` | x | str \| None |  | none | one of `"none"` (None), `"mirror"` (Mirror), `"translational"` (Translational) | The symmetry declared along x: 'none'; 'mirror', a plane the field is mirrored across, so the stored grid is half the domain (the electrodes are checked against it before the solve); or 'translational', the field does not change along x. Changing it re-solves the field. |
| `x_plane_mm` | Mirror plane at x | float \| None | mm | none | read only when: a mirror only | Where the x mirror plane lies, as its x coordinate; empty: the domain's midline. Read only for a mirror on x; setting x to anything else drops it. |
| `y` | y | str \| None |  | none | one of `"none"` (None), `"mirror"` (Mirror), `"translational"` (Translational); read only when: not in r-z: y is the radius, and the r-z solver handles its axis at y = 0 | The symmetry declared along y: 'none'; 'mirror', a plane the field is mirrored across, so the stored grid is half the domain (the electrodes are checked against it before the solve); or 'translational', the field does not change along y. Changing it re-solves the field. Not declared on an r-z deck: there y is the radius. |
| `y_plane_mm` | Mirror plane at y | float \| None | mm | none | read only when: a mirror only | Where the y mirror plane lies, as its y coordinate; empty: the domain's midline. Read only for a mirror on y; setting y to anything else drops it. |
| `z` | z | str \| None |  | none | one of `"none"` (None), `"mirror"` (Mirror), `"translational"` (Translational); read only when: not read in r-z: the deck is two-dimensional | The symmetry declared along z: 'none'; 'mirror', a plane the field is mirrored across, so the stored grid is half the domain (the electrodes are checked against it before the solve); or 'translational', the field does not change along z. Changing it re-solves the field. Not read on an r-z deck, which is two-dimensional. |
| `z_plane_mm` | Mirror plane at z | float \| None | mm | none | read only when: a mirror only | Where the z mirror plane lies, as its z coordinate; empty: the domain's midline. Read only for a mirror on z; setting z to anything else drops it. |

#### `geometry.sizing`

What solving the loaded deck costs at its own pitch (now) and at a candidate pitch (at), before the pitch is set: the grid, the nodes, the solver, the estimated solve time and the bases' memory (sim_build.sizing_for), the estimator's warnings and notes (information, such as cost advice), and what geometry.set_pitch would move. Refuses a candidate set_pitch cannot apply, in its words.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `pitch_mm` | Grid pitch | float \| None | mm | none |  | The candidate pitch, mm per node; empty: the deck's own. |
| `min_feature_mm` | Smallest feature | float \| None | mm | none | > 0.0 | The narrowest gap that matters; only sized in cells at the pitch (fewer than 6 cells is a sizing warning), never written into the deck. Empty: not sized. |

### `integration`

#### `integration.set`

Set integration fields.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `dt_ns` | Time step | float \| None | ns | none | > 0.0 | Integration time step. Smaller is more accurate and slower; it must resolve the fastest drive. A deck that states null derives it from the drives (the fastest active drive period / 250; 1 ns with no drive); this command sets a number (empty means unchanged). With gas, the hard-sphere advisory asks for dt <= 1/20 of the mean collision time of an ion at its birth speed (every birth term added: the beam at ke_hi, the drift, the source temperature and the per-axis velocity spread), never slower than the gas's thermal speed. |
| `t_max_us` | Longest flight | float \| None | us | none | > 0.0 | Longest an ion is flown; an ion still flying then ends with fate 'time out'. > 0. |
| `rec_every` | Record every | int \| None |  | none | ≥ 1 | Record one trajectory point every N integration steps (N >= 1). Storage only: it changes how densely the path is saved, not the physics. |
| `max_records` | Points per ion | int \| None |  | none |  | Most trajectory points recorded per ion. A flight that needs more STOPS RECORDING (it does not thin) while the ion keeps flying; the flight warns before and names where recording stopped. Raise it, or rec_every, to record a whole long flight. |
| `record_channels` | Extra channels | list \| None |  | none | from the session's `recordable_channels` | Extra per-point channels recorded along each trajectory besides t, x, y, z, vx, vy, vz (e.g. ke_ev, e_field, n_col). The radial channels (radius, e_axial, e_radial) need the deck's instrument axis, built in on r-z. |

### `physics`

#### `physics.cross_sections`

The hard-sphere cross section each of the deck's masses flies, at the deck's charge, from the pieces physics.ccs.ion_sigma_m2 is made of (the CCS fit, its domain, the fixed value), read from the deck alone: nothing is solved or flown. Returns kind 'fit' (the per-ion CCS fit in N2: each mass's CCS, its cross section and whether the fit is extrapolated there, with the fit's class, coefficients, fitted range, scatter and temperature), 'fixed' (the deck's cross section for every ion), 'fallback' (the fit does not apply to the deck's gas, so the flight flies the deck's cross section, with the reason), 'sds' (the SDS model reads no cross section) or 'off' (no gas); each worded, with a units map. Each mass is named as ion_label names it, in label_mode. Refuses a cross-section model the deck's validation refuses, in its words, and a deck that declares no mass.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |

#### `physics.dt_limits`

The clocks that bound the deck's integration time step (physics.step_limits.dt_limits, the numbers behind the step advisories), read from the deck alone: nothing is solved or flown. Each clock in play (the fastest RF period; the hard-sphere collision time or the SDS damping time of the tightest species) gives a recommended step and the step above which the deck is flagged, with its label, a sentence stating what sets it, whether it governs and whether the step is over its flag; the hard-sphere clock times each mass at the speed its ions are born with (every birth term added: the beam at ke_hi, the drift, the source's thermal bath and the per-axis velocity spread), never slower than the gas's thermal speed, and names which speed it timed (speed_from, speed_note). Returns those limits, the deck's step (dt_ns) and the setter argument it is (integration.set dt_ns), the verdict on it compared exactly: 'within' (at most the recommended step), 'above_recommended' (above it, under every flag), 'over_flag' (above a flag: an advisory says so) or 'unbounded' (no RF drive and no gas), worded; the recommended step and the clock that governs it (the smallest); suggest_ns, that step rounded down to two significant digits; the clocks not in play with why; and a units map. A gas clock's species is named as ion_label names it, in label_mode. Refuses in dt_limits' own words a deck whose gas clock cannot be evaluated (an invalid cross-section model, no mass).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |

#### `physics.pe_surface`

The potential-energy sheet an ion of one of the deck's masses sees on one plane of the solved field (through the core, viz.pe_view). Needs a field solved for the deck's geometry and weighted with its current drive (field.solve); refused otherwise, and refused in the core's words for what the core cannot draw (a table drive in pseudopotential mode, a plane the deck has not got, a cut off the grid). Returns the node grid on the solved lattice, never resampled (pe: eV per node, f4, NaN where not drawn; metal nodes carry their electrode's plateau), the in-plane coordinates (a_mm, b_mm; axes names them, and which one is horizontal), the metal and trust_ring masks and the electrode labels, the electrode plateaus, the scale (over the trusted vacuum nodes) with its contour levels and its colors (the theme's continuous scale as stops, and the look each theme mode gives the sheet), the landscape's heights (linear, pe; asinh, pe_asinh), the stride it draws at and its mesh's step, the drape (the run's paths of that species with their heights, the scope used and why, the species color from scheme, the ion and fate of each segment with the fates' names, the paths draped; on r-z each point once at its signed radius, rz_signed_radius, with the breaks where a path changes sides away from the axis), the drape's default color as view.pe_drape_color states it (drape_color: the color, the halo and their contrast against the sheet), readouts, the conventions text, the notes (one list of {text, tone, about, label}, analysis.result_notes: the sheet's and the drape's, the draped run's provenance first), the lab time it was drawn at and whether one applies, and weights_signature: the drive it was computed for (session state's signatures.weights moves when the drive changes, and the result is then stale). With csv, instead: every node of the sheet as a CSV file at full precision, as bytes with the file name (the drape left out).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `species` | Species | str \| None |  | none | from the session's `deck_masses` | The ion: one of the deck's masses (source.mz_list, as deck.choices lists them under deck_masses), at the deck's one charge. Empty: the deck's mass when it lists one. |
| `component` | Component | str |  | "effective" | one of `"effective"` (Effective), `"dc"` (DC part), `"pseudopotential"` (Pseudopotential) | 'effective': the DC potential energy plus the Dehmelt pseudopotential, the surface the secular motion rides; 'dc': the mass-independent part (static, channel offsets, 'instant' drives at the lab time); 'pseudopotential': the pseudopotential alone (effective minus dc). |
| `plane` | Plane | str \| None |  | none | one of `"rz"` (z–r), `"xy"` (x–y), `"xz"` (x–z), `"yz"` (y–z); read only when: 3-D decks only | The plane of the solved field: 'rz' on an r-z deck, 'xy' on a planar deck, 'xy', 'xz' or 'yz' on a 3-D deck. Empty: the deck's first plane. |
| `cut_node` | Cut | int \| None |  | none | read only when: 3-D decks only | 3-D decks: the node along the plane's normal the plane cuts (0 to the node count less one; the result states the count and the position in mm). Empty: the electrode-dense node, the one with the most metal. Or give cut_mm instead. |
| `cut_mm` | Cut at | float \| None | mm | none | read only when: 3-D decks only | 3-D decks: where the plane cuts along its normal, in mm; the nearest node is taken (the result states it), and a position outside the solved field takes its nearest edge node and says so. Give this or cut_node, not both. Empty: cut_node's choice. |
| `electrodes` | Electrodes | str |  | "barrier" | one of `"barrier"` (Barrier), `"dc"` (DC bias), `"hole"` (Hole) | Where an electrode sits on the PE scale. 'barrier': the median PE on the trusted vacuum just outside it, the wall a secular ion must climb; a landmark, not a PE value. 'dc': charge times its DC voltage (an RF rod reads 0 V there, a valley where the wall is). 'hole': no plateau. |
| `trust_cells` | Trust radius | int |  | 2 |  | Nodes this many cells from metal are not drawn: the pseudopotential diverges at the metal surface, where the adiabatic approximation has already failed. An arbitrary display parameter, not a physical one: the result states it. 1 to 6 cells. |
| `lab_time_us` | Lab time | float \| None | us | none |  | The lab time the 'instant' drive groups (slow waves the ions surf, tables) are drawn at, from 0 to integration.t_max_us. Empty: t = 0. A deck with no instant drive draws the same sheet at every time; the result says so. |
| `drape` | Drape the run's paths | bool |  | true |  | Drape the stored run's paths of the chosen species on the sheet. Off: no paths. |
| `drape_scope` | Drape scope | str |  | "auto" | one of `"auto"` (Auto), `"slice"` (Slab near the cut), `"path"` (Whole path, projected); read only when: 3-D decks, with the drape on | 3-D decks: which part of each path is draped. 'auto': the whole path when the source launches across the plane, otherwise the points near the cut; 'slice': only the points in a slab around the cut (10 % of the sheet's larger extent, at least 3 cells); 'path': every point, projected onto the plane. The result states the scope used and why. On r-z each recorded point is drawn once, at the signed radius sign(y) * sqrt(y^2 + z^2) on the mirrored sheet; on a planar deck every point is projected. |
| `drape_run` | Run | str \| None |  | none | from the session's `runs`; read only when: with the drape on | The stored run whose paths are draped; empty: the active run. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | The palette the draped paths take their species color from, as paths by mass take it in the views: a front end sends its viewer's path palette (the plot palette's scheme when the path palette is the same as the plot palette). |
| `csv` | Export CSV | bool |  | false |  | Write the sheet as a CSV file instead of the surface: every node at full precision (the surface sends single precision), with the deck, field key, weights signature, what is drawn and the notes in its header (true: the file's bytes and name; the drape is not written). |

### `prefs`

#### `prefs.activate`

Make a profile the active one: a front end applies its preferences and layout at once, and changes save to it from then on. Returns the profiles, with the profile's preferences and layout.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `profile` | Profile | str |  | required |  | The profile's id, as prefs.profiles lists it (each profile's id is beside its name). |

#### `prefs.delete`

Delete a profile; its preferences and layout cannot be got back (Export keeps a copy). Refuses the last profile. Deleting the active profile makes the first one left active. Returns the profiles.

Kinds: setting, effect, destructive.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `profile` | Profile | str |  | required |  | The profile's id, as prefs.profiles lists it (each profile's id is beside its name). |

#### `prefs.duplicate`

Copy a profile (its preferences and layout) under a new name and make the copy the active profile. Returns the profiles, the copy active.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `profile` | Profile | str |  | required |  | The profile's id, as prefs.profiles lists it (each profile's id is beside its name). |
| `name` | Name | str \| None |  | none |  | The name shown for the profile: up to 60 characters, unique among the profiles regardless of case. Empty: the profile's name and 'copy'. |

#### `prefs.export`

Write one profile to a profile file (a .json file holding its name, preferences and layout), to keep a copy or to import it on another computer. Refuses a name that does not end in .json, a file that exists unless replace is on, and a path inside the shipped examples. Returns the profiles, with the file written.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | File | str |  | required |  | The profile file to write: a path ending in .json, in an allowed folder. |
| `profile` | Profile | str \| None |  | none |  | The profile's id, as prefs.profiles lists it (each profile's id is beside its name). Empty: the active profile. |
| `replace` | Replace | bool |  | false |  | Write over a file already at the path; off: such a file is refused, and left as it is. |

#### `prefs.import`

Add the profile a profile file holds (one prefs.export wrote) and make it the active profile. The file is checked whole first: one that is not a profile file, or holds a bad name or record, is refused by name and nothing is added. A name another profile has gets " (2)" after it. Returns the profiles, the new one active.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | File | str |  | required |  | The profile file to read: one prefs.export wrote, in an allowed folder. |
| `name` | Name | str \| None |  | none |  | The name shown for the profile: up to 60 characters, unique among the profiles regardless of case. Empty: the name the file gives. |

#### `prefs.new`

Make a new profile holding nothing (the front end's defaults apply) and make it the active one. Refuses a name another profile has, and while the preferences file cannot be used. Returns the profiles, the new one active.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Name | str |  | required |  | The name shown for the profile: up to 60 characters, unique among the profiles regardless of case. |

#### `prefs.profiles`

The preference profiles: the active one's preferences and layout, and every profile by id and name. Reads the preferences file (under ION_GYM_CONFIG, else ~/.ion_gym) and writes nothing. When there is no file yet, one profile, Default, holding nothing (the front end's defaults apply), with found false; when the file cannot be read or is not a valid preferences file, the same, with problem naming the file and what is wrong (the file is kept; prefs.reset sets it aside).

Kinds: query.

No arguments.

#### `prefs.rename`

Rename a profile; its id stays. Refuses a name another profile has. Returns the profiles.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `profile` | Profile | str |  | required |  | The profile's id, as prefs.profiles lists it (each profile's id is beside its name). |
| `name` | New name | str |  | required |  | The name shown for the profile: up to 60 characters, unique among the profiles regardless of case. |

#### `prefs.reset`

Set aside a preferences file that cannot be used: it is renamed beside itself (preferences.unreadable-<n>.json, every byte kept) so a new file can start, holding the defaults. Refuses when the file is fine or missing: nothing needs setting aside. Returns the profiles (the defaults) and the backup's path.

Kinds: setting, effect.

No arguments.

#### `prefs.save`

Save the active profile's preferences, its layout, or both, as the front end's own records (JSON objects, each at most 256 KB as JSON), replacing what the profile held. A front end saves as changes are made. Starts the preferences file when there is none. Refuses when neither is given, when one is not an object or is too large, and while the file cannot be used (prefs.reset). Returns the profile saved, what was saved and the file.

Kinds: setting, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `prefs` | Preferences | dict \| None |  | none |  | The front end's preferences record, saved whole into the active profile; empty: left as it is. |
| `layout` | Layout | dict \| None |  | none |  | The front end's panel layout record, saved whole into the active profile; empty: left as it is. |

### `run`

#### `run.clear`

Drop every stored run (and its trajectories' memory).

Kinds: recorded, destructive.

No arguments.

#### `run.export`

A run as a file: kind 'csv' (one row per recorded step, full float64, with the ion index and fate) or 'npz' (the trajectory file, exactly what run.save writes). With a path, writes it and returns the path written and n_bytes (the file's size on disk; written lists it): a name lacking the kind's ending (.csv; .traj.npz for 'npz') gets it, one ending in another file kind's ending is refused (deckfile.save_name). Without one, returns the bytes with the file name they are offered under (a front end sends them to this computer): the name given in filename, with the kind's ending added as a path's name gets it; empty, the run's name with that ending.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `kind` | Format | str |  | required | one of `"csv"`, `"npz"` | 'csv': one row per recorded step, full float64, with the ion index and fate; 'npz': the trajectory file run.save writes. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `path` | File | str \| None |  | none |  | File to write (.csv or .traj.npz by format, added when the name lacks it), in an existing folder; empty: the bytes are returned instead. |
| `dtype` | Number type | str |  | "float64" | one of `"float64"`, `"float32"` | Precision of the trajectory file: float64 is exactly what was flown; float32 keeps about 7 significant digits at about half the size (the time column stays float64). Read by kind 'npz' only. |
| `filename` | File name | str \| None |  | none |  | The name the file is sent to this computer under, without a folder (its ending added when it lacks it); empty: the engine's own name for it. Only for a file sent, not one written into a folder. |

#### `run.load`

Load a trajectory file as a stored run and make it active. An ion with no stored summary loads with an empty one (its fate, mass and end point read as unknown, and are counted). A geometry that does not match the loaded deck warns and loads. name empty: 'loaded: <label>' and the time, recorded so a replay names it the same.

Kinds: recorded.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `path` | Run file | str |  | required |  | The trajectory file (.traj.npz) to load. |
| `name` | Run name | str \| None |  | none |  | Name for the stored run; empty: 'loaded: <label>' and the time. |

#### `run.save`

Save a run's trajectories as a trajectory file (the active run when name is empty); returns the path written, the run and n_bytes (the file's size on disk; written lists it). path empty: the trajectories folder, named for the deck. A path whose name lacks .traj.npz gets it; one ending in another file kind's ending (.csv, .json, a field's .npz) is refused (deckfile.save_name). dtype: float64 (exact) or float32 (half size; time kept float64). With send: the file is sent to this computer instead, as data (a deckfile.SentFile, the temporary file a front end streams) with filename (the name given in filename, its ending added; empty: the name the trajectories folder would give it) and n_bytes; refused with a path.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `label` | Label | str \| None |  | none |  | Label stored in the file and used in its name; empty: none. |
| `path` | File | str \| None |  | none |  | File to write (.traj.npz, added when the name lacks it), in an existing folder; empty: the trajectories folder, named for the deck. |
| `dtype` | Number type | str |  | "float64" | one of `"float64"`, `"float32"` | Precision of the trajectory file: float64 is exactly what was flown; float32 keeps about 7 significant digits at about half the size (the time column stays float64). |
| `send` | Send to this computer | bool |  | false |  | Send the trajectory file to this computer (the browser saves it) instead of writing it into a folder. |
| `filename` | File name | str \| None |  | none |  | The name the file is sent to this computer under, without a folder (its ending added when it lacks it); empty: the engine's own name for it. Only for a file sent, not one written into a folder. |

#### `run.select`

Make a stored run the active one.

Kinds: recorded.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Run | str |  | required | from the session's `runs` | The stored run to make active. |

### `session`

#### `session.about`

What the About window shows: ion_gym's name and one-line description, the version line as the diagnostics report gives it, the copyright, acknowledgment and license texts, and the documents it opens (the full license text, the third-party notices and the two license files they point to), each with its file's path, lines and size, or why it is missing. With document: that document's text as the file reads, unchanged, with the line about it; refused, naming the path looked at, when the file is not in this installation. Needs no deck.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `document` | Document | str \| None |  | none | one of `"license"` (Full license text), `"notices"` (Third-party notices), `"web_licenses"` (Web client package licenses), `"inter_license"` (Inter font license) | One document to read whole, as the file reads; empty: the About summary. |

#### `session.diagnostics`

The session's diagnostics report, to read and to copy into a bug report: versions, the deck and its file, coordinates, pipeline states and reasons, the field key, the settings, memory, the recent failures with their type and short traceback, the last log lines and the last History steps. Returns it as text (the report as it is copied) and as data. A front end's own log lines, which never reached the engine, are added under their own heading.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `client_lines` | Client lines | list |  | [] |  | This front end's own log lines (its notes on reads that failed, its error reports), one text each; the last 50 are added to the report. |

#### `session.redo`

Re-apply the deck edit the last undo took back. Returns what that changed, as session.undo does.

Kinds: recorded. Makes stale: the geometry stage.

No arguments.

#### `session.revert_launch`

Return to the deck the session started with, as it was then (a later save over its file does not change it), and drop every stored run, which Undo does not bring back (the deck itself can be undone). The launch deck's text is recorded here, so a replayed script reverts to the same deck. Refuses in a session that started with no deck. Returns the deck's name, the runs dropped and what changed in the deck.

Kinds: recorded, undoable, destructive. Makes stale: the geometry stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `text` | Launch deck JSON | str \| None |  | none |  | The launch deck as JSON; empty: the one this session started with (recorded here). |
| `loaded_from` | Loaded from | str \| None |  | none |  | The launch deck's file, against which its relative resources resolve; empty: the one this session started with. |

#### `session.set_options`

Set the session's settings: the build log (quiet or verbose), the memory log (off or on) and the record RAM budget (GB). A session setting: it changes no deck, result or file, is not recorded in History, and resets when the server restarts. Returns the settings as they now are (with the record ceiling in force), which ones changed, and a line saying what each does. Refuses a call that sets none, and a budget that is not a positive, finite number of GB.

Kinds: setting.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `build_log` | Build log | str \| None |  | none | one of `"quiet"` (Quiet), `"verbose"` (Verbose) | Verbose: the engine prints what each build does and why (reuse or rebuild and the reason, the solver's progress, the cache) into the session's log, as source "build". Quiet: a build reports only its outcome. A session setting: it changes no result and is not recorded in History. |
| `memory_log` | Memory log | str \| None |  | none | one of `"off"` (Off), `"on"` (On) | Log this server's memory every 30 s into the session's log, as source "memory", for catching growth over a long session; the latest reading is in the session state. The quantity is the process footprint on macOS (what Activity Monitor shows) and RSS elsewhere. Diagnostic only: it records use, it does not limit it (that is the record RAM budget). It runs on its own thread, so it keeps recording while the engine is busy. Off by default; a session setting, not recorded in History. |
| `record_budget_gb` | Record RAM budget | float \| None | GB | none |  | The memory a flight's trajectory record may use, in GB: the next build refuses a deck whose record would be larger, before anything is built, and warns at half of it. Empty: derived from this machine's RAM. A ceiling for this machine, not part of the deck: a session setting, not recorded in History; a server takes it at start with --record-budget-gb. |

#### `session.undo`

Restore the deck as it was before the last deck edit. Returns what that changed: each differing deck field with its value before and after (n_changes, and the first changes).

Kinds: recorded. Makes stale: the geometry stage.

No arguments.

### `source`

#### `source.set`

Set ion-source fields.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `n_ions` | Num Ions | int \| None |  | none | ≥ 1 | Ions flown per listed mass: a flight has n_ions x the number of masses in mz_list (50 with four masses flies 200, 50 of each). |
| `distribution` | Distribution | str \| None |  | none | one of `"point"`, `"disc"`, `"line"`, `"grid"`, `"box"`, `"gaussian"`, `"file"` | Spatial pattern of the births: point (all at the center), disc (uniform over a disc of radius r_mm normal to the source axis), line (evenly along the source axis over the deck's len_mm), grid (a square lattice of half-width r_mm), box (uniform at random inside box_mm), gaussian (truncated Gaussian: fwhm_mm and trunc_mm) or file (the rows of the deck's births_file). |
| `x0_mm` | Center x | float \| None | mm | none |  | Center of the birth cloud, x. On an r-z deck x is the axis. |
| `y0_mm` | Center y | float \| None | mm | none |  | Center of the birth cloud, y. On an r-z deck y is the radius. |
| `z0_mm` | Center z | float \| None | mm | none |  | Center of the birth cloud, z. Read on every deck; on an r-z deck the birth radius is sqrt(y^2 + z^2), so y = 0, z = 2 mm is born 2 mm off the axis. |
| `r_mm` | Radius | float \| None | mm | none | ≥ 0.0; read only when: disc or grid only | Radius of a disc source, or half-width of a grid source; not read by the other distributions. |
| `axis` | Axis | str \| None |  | none | one of `"x"`, `"y"`, `"z"`; read only when: disc, grid or line only | The source axis: a disc or a grid lies in the plane normal to it ('x': the y-z plane), and a line runs along it from the center for the deck's len_mm. Not read by the other distributions. On an r-z deck x is the symmetry axis: 'x' puts a disc or grid across it, centered on (x0, y0, z0); 'y' or 'z' puts it in a plane through the axis, and each ion is flown at its distance from the axis, sqrt(y^2 + z^2). |
| `box_mm` | Box size | list \| None | mm | none | 3 values: dx, dy, dz; read only when: box only | Box source: full extents [dx, dy, dz], centered on (x0, y0, z0); each ion is placed uniformly at random inside. 0 on an axis collapses it. |
| `fwhm_mm` | FWHM | list \| None | mm | none | 3 values: x, y, z; read only when: gaussian only | Gaussian source: FWHM [x, y, z] of the birth cloud. 0 on an axis means no spread there; all three 0 is refused (that is a point source). |
| `trunc_mm` | Truncate at | list \| None | mm | none | 3 values: x, y, z; read only when: gaussian only | Gaussian source: truncation half-widths [x, y, z], required with fwhm_mm. An axis with a spread needs at least 1 sigma; a truncation on an axis with no spread is refused. |
| `ke_lo` | Lowest energy | float \| None | eV | none | ≥ 0.0 | Lower bound of the directed beam's birth kinetic energy, the energy of its mean motion: each ion draws uniformly in [ke_lo, ke_hi], directed along direction, and any thermal spread (temperature_k) is added to it. Equal bounds give one energy; both 0 give no beam (a purely thermal source). A deck that states a temperature and leaves the energies out gets 0 for each: thermal births. |
| `ke_hi` | Highest energy | float \| None | eV | none | ≥ 0.0 | Upper bound of the directed beam's birth kinetic energy; not below ke_lo. With gas, the hard-sphere step advisory times the beam at this energy. |
| `temperature_k` | Temperature | float \| None | K | none | ≥ 0.0 | Thermal spread of the birth velocities: each lab axis gets an independent Gaussian kick with sigma = sqrt(kT/m), ADDED to the directed beam (a beam at a temperature); for a purely thermal source set ke_lo = ke_hi = 0 (a deck that states a temperature and no energies is read so). 0: no thermal spread, a perfectly cold beam; in a TOF that removes the turn-around term, so its resolution is optimistic. For an anisotropic beam the deck's per-axis dv_fwhm_ms sets each axis separately. |
| `direction` | Direction | list \| None |  | none | 3 values: x, y, z | Launch direction [x, y, z] the beam energy is directed along; normalized, so only the direction matters ([0, 0, 1] fires along z). A zero vector drops the beam, with an advisory: the energy is still drawn but not added, and any thermal spread stays. |
| `mz_list` | Masses | list \| None | Da | none |  | Ion masses in Da (not m/z; the name is historical), flown as a mix, n_ions of each. m/z = mass / \|charge\| is derived for display. |
| `charge` | Charge | int \| None | e | none |  | Signed whole-number charge state of every ion (e.g. 1, -2; 0 is a neutral). |

#### `source.set_seed`

Set the run seed: a number fixes every run (bit-identical reruns); null draws a fresh seed for every run (random mode).

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `seed` | Seed | int \| None |  | none |  | Run seed: a number fixes births, birth times and collision draws, so reruns are bit-identical and two tunes compare on common random numbers. Empty (null): random mode, a fresh seed per run, printed and recorded with the run. |

### `station`

#### `station.remove`

Remove a station by name.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Station | str |  | required | from the session's `stations` | The station to remove. |

#### `station.set`

Add a station, or replace the one with the same name: a plane at axis = pos_mm, with an optional window over the other two axes. Every field is given (deck.values reads a station's current ones), and the station is checked by the deck's own rules (StationSpec.validate) before it is written. Returns the station as stored and whether it replaced one.

Kinds: recorded, undoable. Makes stale: the fly stage.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Name | str |  | required |  | The station's name: a new name adds a station, an existing one (deck.choices 'stations') replaces it. |
| `kind` | Kind | str |  | required | one of `"detect"` (detect), `"impact_plane"` (impact plane), `"aperture_plate"` (aperture plate) | 'detect': a measuring plane, its behavior set by on_hit. 'impact_plane': a plane that stops ions; an ion crossing it inside the window ends there (fate 'station impact plane'); an empty window is the whole plane. 'aperture_plate': a physical plate whose window is its opening; an ion crossing it outside the opening ends there (fate 'station aperture plate'); an empty window is a wall. |
| `axis` | Axis | str |  | required | one of `"x"`, `"y"`, `"z"` | The axis the plane is normal to. On an r-z deck x is the axis and y the radius. |
| `pos_mm` | Position | float | mm | required |  | Position of the plane on its axis. |
| `on_hit` | On hit | str \| None |  | none | one of `"pass"`, `"splat"`; read only when: detect only; the kind sets what a plate stops | detect only, and required there: 'pass' logs the crossing and the ion continues; 'splat' ends an ion crossing inside the window (fate 'station detect'). Must be empty for an impact_plane or an aperture_plate. |
| `window` | Window | dict \| None | mm | none |  | The window: {axis: [lo, hi]} on one or both of the other two axes, lo < hi; for an aperture_plate, its opening. Empty: no window (a detect station or an impact_plane covers the whole plane; an aperture_plate is a wall). |

### `view`

#### `view.capture`

A picture of the loaded deck's views, for reports and MCP: the solved electrodes (the session's build of the deck as it stands) and a stored run's ion paths, drawn by the core's static renderer (viz_core.scene_from_simspec and render_mpl) and written as a PNG. Each view is a panel with the axial coordinate horizontal, at true scale, cut where the views cut (cut_mm, as view.scene takes it); a 3-D deck is drawn in two or more views, never one; an r-z section draws its paths where radial places them, as the views do. With field_layer, the field the views draw, as contour lines at the views' levels. A view the static renderer has no panel for (the 3-D view) or that the deck does not draw is left out, with the reason. Returns path, renderer 'matplotlib', the views drawn (view.scene ids) with the renderer's panel for each, the views left out and why (left_out), the stamp, the run drawn (or why none), the path palette its paths by mass take (the viewer's, sent by a front end; the default for any other caller), the plot text scale and the sizes the renderer drew at in pt (text; the viewer's scale from a front end, 1 for any other caller), the theme it is drawn in (theme: the viewer's from a front end, light for any other caller), whether the file replaced one (replaced), what was drawn (drawn, the text sizes among it, and the station and bound names left out where they would overlap) and what was not (not_drawn), and a note saying both. The legend names each mass as ion_label does, in label_mode with the charge the run flew. The metal takes the viewer's electrode neutral, picked colors and DC voltage scale and fill set (electrode_scheme) as view.scene does, and the note names the scheme and each pick drawn. On a stage of an assembly that has flown (subject a stage, no run named), the paths are that stage's part of the last assembly flight, in the stage's own frame, as view.paths draws them.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `views` | Views | list \| None |  | none |  | View ids to draw (as view.scene lists them; a view the static renderer cannot draw is left out and named); empty: every section and projection of the deck the static renderer draws. |
| `cut_mm` | Section cuts | dict \| None | mm | none |  | Where the sections cut a 3-D deck (and a planar deck's axial views), as {axis: position}; on an r-z deck, x (the axis) places the end-on view's axial node when rz_end_on is 'cut'. An axis left out cuts through the source position (the nearest node to it), or, when the source is not set, through the domain's middle node. No slice is moved to find metal: one whose plane crosses no metal of the labels drawn stays where it is, and the result's advisories say where it looked and what it found. A position given here is never moved but to the domain: one outside it is cut at the domain's nearest edge node, and the advisories say so. |
| `paths` | Paths | bool |  | true |  | Draw the run's recorded paths; false: no paths (the views' Show › Paths off). |
| `field_layer` | Field layer | dict \| None |  | none |  | The field the views draw, as view.field takes it: {quantity, drive, range, lines}, with the switches {contours, shading} the views draw it with; a key left out takes the layer's default. The capture draws contour lines only and says so. Empty: no field. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run whose paths are drawn; empty: the active run (no paths when no run is stored). |
| `path` | File | str \| None |  | none |  | PNG file to write (.png, added when the name lacks it); empty: a new file in the session's figure folder. |
| `dpi` | Resolution | int \| None |  | none |  | Dots per inch of the PNG, 1 to 1200 (view_scene.CAPTURE_DPI_MAX); empty: 150 (view_scene.CAPTURE_DPI). |
| `scheme` | Plot palette | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | The plot palette; the paths take it when path_palette is 'same'. |
| `path_palette` | Path palette | str |  | "same" | one of `"same"`, `"ion_gym"`, `"okabe_ito"`, `"deep"` | The colors of the paths by mass: 'same' follows the plot palette (scheme); any other is that palette. |
| `text_scale` | Text scale | float |  | 1.0 |  | The plot text scale, 0.8 to 2.0: the theme's font sizes (title, axis labels, ticks, legend) times it, none under 9 pt, and the renderer's other text times it; the picture's size and dpi do not change. A front end sends its viewer's plot text setting. |
| `theme` | Theme | str |  | "light" | one of `"light"` (Light), `"dark"` (Dark), `"bugaloo"` (Electric Bugaloo), `"slate"` (Slate CAD), `"blueprint"` (Blueprint), `"paper"` (Paper), `"kicad_2020"` (KiCad 2020), `"outrun_dark"` (Outrun Dark), `"gruvbox_dark_hard"` (Gruvbox Dark Hard), `"monokai"` (Monokai), `"solarized_dark"` (Solarized Dark), `"github_light_colorblind"` (GitHub Light Colorblind), `"gruvbox_light_hard"` (Gruvbox Light Hard) | The theme the picture is drawn in (the figure's surface, text, axes, metal, drive and series colors), as the viewer sees the views; the note names it. A front end sends its viewer's theme; light for any other caller. |
| `draw` | Draw | str |  | "as_designed" | one of `"as_designed"` (As designed), `"as_solved"` (As solved) | The metal drawn, as the View's Metal › Draw: 'as_designed', the shapes the deck declares filled (SCHEMATIC), or 'as_solved', the solver's own labels as cells. |
| `colors` | Colors | str \| None |  | none |  | What the electrodes' fills show, as the View's Colors: a drive dimension (kind, rf_group, tw_phase, dc_ladder), dc_voltage or each, every one on the fill with the edge in the axis ink; a choice the deck cannot use is refused with the reason. Empty: the deck's default (view.scene electrode_colors.default). |
| `opacity` | Opacity | float |  | 1.0 |  | The metal's fill opacity, as the View's Metal › Fill: one of the Opacity steps (1.0 Solid, a step under it See-through), or 0 for Outline only. |
| `lines` | Lines | float |  | 1.0 |  | The opacity of the electrodes' edges, as the View's Metal › Lines draws them: one of the Opacity steps. A front end sends the opacity its views draw the edges at (the fill's while Lines follows the fill: 1.0 over Solid and Outline only, the See-through step over See-through). |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `neutral` | Electrode neutral | dict \| None |  | none |  | The electrode neutral per theme, {mode: choice} (light and dark; Preferences › Appearance › Electrode neutral): the color of an electrode at 0 V under DC voltage and of one in no group under a drive choice; the DC scale's middle follows it. A mode left out takes its default. |
| `picks` | Picked colors | list \| None |  | none |  | Colors the viewer picked, one per legend entry: a list of {choice, key, and one of slot, neutral or color}. choice: 'each' (key an electrode's name) or a drive dimension (kind, rf_group, tw_phase, dc_ladder; key a group's key); DC voltage takes none. slot: one of the electrode family's colors (1 to 8, in the theme's own version); neutral: true, the theme's electrode neutral; color: '#rrggbb', drawn as given in every theme. Each pick colors its entry under its own choice only; a custom color is checked (contrast on each surface and on the darkest 3-D face, ΔE from the path palette's first color, the blue hues, a look-alike entry) and warned, never refused. A malformed pick is refused; one whose electrode or group the deck does not have is left out with a note. Empty: none. The note names each pick drawn. |
| `electrode_scheme` | Electrode colors | dict \| None |  | none |  | The electrodes' DC voltage scale and fill set, {dc, fills} (Preferences › Appearance › Electrode colors; one choice for every theme that offers them, each theme drawing its own version): dc one of theme.scheme_choice_ids('dc'), its stops re-centered on the electrode neutral; fills one of theme.scheme_choice_ids('fills'), the colors of Each electrode and the drive groups in order, past its last color the neutral. A kind left out takes its default (Teal–orange); Electric Bugaloo keeps its own colors. The legends and the statement name the schemes drawn. |

#### `view.density`

Where a stored run's ions spent their time (the active run when name is empty), binned into the cells of each 2-D view the deck draws, for the viewport to draw in place of the paths. Every record of every ion of the chosen species is binned, none thinned; each record counts the time it stands for (half the interval to each neighboring record), so a cell holds the ion-time spent in it (ion·µs). On an r-z deck the section's cells are cells of the z-r plane, not divided by r, each record binned where radial draws the paths (its signed x, or r). Returns per view the counts f4 (nv, nh, rows on the vertical axis), their log10 (level; NaN where a cell holds no time, which draws nothing), the extent, the range (lo and hi of level; count_lo, count_hi) and its text; the scale (kind 'density': the viewer's Magnitude choice in its density version, log, from the surface); the weight's label and unit; the normalization; the cell size and its note; the species chosen and offered; the ions and records binned; the status line; and ends, the end of every ion of the species (view.paths ends, colored by mass) for the end marks. A run flown on another geometry is not drawn: drawable false and the reason. Refuses no run, a run that kept no trajectories, and a species the run does not hold.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `species` | Species | str |  | "all" |  | 'all': every ion; else one mass, by its key as species lists them. |
| `cell_mm` | Cell size | float \| None |  | none |  | The side of a cell, mm; empty: half the solve pitch, coarsened to a whole multiple of it when a view would hold more than a million cells (the note says so). |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | Color palette of the end marks' mass colors. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |

#### `view.field`

The solved field as a layer of the views, shaded and contoured. Needs a field solved for the deck's geometry (field.solve); refused otherwise, and refused in the core's words for what the core cannot draw (a table drive has no RF peak). For each 2-D view, the node values of the quantity on that view's cut, never resampled (values f4, rows on the view's vertical axis, NaN on metal nodes; the same cut and cell edges as view.scene's metal): an r-z section is the solved plane mirrored about the axis, its end-on view one axial node revolved (rings, with that node's metal rings beside them, metal); the 3-D view shades none and says so, and cut_frames outlines the cuts it marks. The quantity with its name, symbol and unit; the drive it is drawn at (RF peak or DC only) with each drive group's voltage there; one scale for every view from every vacuum node of the solved field (lo, hi, the rule, the clipped count, and the kind of scale it is drawn on: 'magnitude' or 'signed', whose colors are the viewer's choice of that kind in the theme's scales.choices, the default named; no colors); the contour levels and each view's contour lines (segments with their level); the legend's words; the stamp, field key and the Weights signature the field was weighted with, and whether the deck's drive has moved since (stale, with the banner and the re-weight action); zero, with the reason, when every vacuum node reads 0 (nothing to shade); csv_refused, why the cuts cannot be exported now (None: they can); notes and a status line. With csv, instead: the node values of every drawn cut as a CSV file (field_layer.cuts_csv: the same nodes at full precision, the deck, field key, quantity and drive in its '#' lines), as bytes with the file name, refused as csv_refused says; view.field_export writes the same file to disk instead (for a caller that takes no download).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `quantity` | Quantity | str |  | "potential" | one of `"potential"`, `"e_mag"`, `"e_axial"` | 'potential': φ in V; 'e_mag': \|E\| in V/mm; 'e_axial': the axial component of E in V/mm, signed. |
| `drive` | Drive | str |  | "rf_peak" | one of `"rf_peak"`, `"dc"` | 'rf_peak': every drive group at the reference peak instant ω t = π/2 on its own clock (a sine group at amplitude × cos(phase)), on the DC; 'dc': every drive group at 0 V, offsets kept. A table drive has no RF peak. |
| `range` | Range | str |  | "auto" | one of `"auto"`, `"full"` | 'auto': up to the 99th percentile of \|value\| over the vacuum nodes, nodes beyond at the end colors; 'full': the largest. |
| `lines` | Contour lines | int |  | 8 |  | About how many contour lines (0: none), 0 to 40; the levels are round steps, so the count drawn can differ and the result states it. |
| `cut_mm` | Section cuts | dict \| None | mm | none |  | Where the sections cut a 3-D deck (and a planar deck's axial views), as {axis: position}; on an r-z deck, x (the axis) places the end-on view's axial node when rz_end_on is 'cut'. An axis left out cuts through the source position (the nearest node to it), or, when the source is not set, through the domain's middle node. No slice is moved to find metal: one whose plane crosses no metal of the labels drawn stays where it is, and the result's advisories say where it looked and what it found. A position given here is never moved but to the domain: one outside it is cut at the domain's nearest edge node, and the advisories say so. |
| `views` | Views | list \| None |  | none |  | View ids to draw (as view.scene lists them); empty: every view of the deck. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |
| `csv` | Export cuts (CSV) | bool |  | false |  | Write the node values of every drawn cut as a CSV file, with the deck, field key, quantity and drive in its header (true: the file's bytes and name instead of the layer); refused while the field is drawn for an earlier drive or reads 0, as csv_refused says. |

#### `view.field_export`

The node values of every cut the field layer draws, written as a CSV file: the file view.field returns as bytes with csv (the same nodes at full precision, the deck, field key, quantity and drive in its '#' lines), for a caller that takes no download (MCP). The cuts are view.field's for the same quantity, drive, range, cuts, views, radial and subject, refused as its csv_refused says (a stale or zero field, no cut drawn) and wherever view.field refuses. Writes path (a .csv file; one already there is replaced, and the result says so), or a new file under the export's own name in the session's figure folder. Returns path, n_bytes, n_rows, the rows of each view, the field key, replaced and a status line.

Kinds: recorded, effect.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `quantity` | Quantity | str |  | "potential" | one of `"potential"`, `"e_mag"`, `"e_axial"` | 'potential': φ in V; 'e_mag': \|E\| in V/mm; 'e_axial': the axial component of E in V/mm, signed. |
| `drive` | Drive | str |  | "rf_peak" | one of `"rf_peak"`, `"dc"` | 'rf_peak': every drive group at the reference peak instant ω t = π/2 on its own clock (a sine group at amplitude × cos(phase)), on the DC; 'dc': every drive group at 0 V, offsets kept. A table drive has no RF peak. |
| `range` | Range | str |  | "auto" | one of `"auto"`, `"full"` | 'auto': up to the 99th percentile of \|value\| over the vacuum nodes, nodes beyond at the end colors; 'full': the largest. |
| `cut_mm` | Section cuts | dict \| None | mm | none |  | Where the sections cut a 3-D deck (and a planar deck's axial views), as {axis: position}; on an r-z deck, x (the axis) places the end-on view's axial node when rz_end_on is 'cut'. An axis left out cuts through the source position (the nearest node to it), or, when the source is not set, through the domain's middle node. No slice is moved to find metal: one whose plane crosses no metal of the labels drawn stays where it is, and the result's advisories say where it looked and what it found. A position given here is never moved but to the domain: one outside it is cut at the domain's nearest edge node, and the advisories say so. |
| `views` | Views | list \| None |  | none |  | View ids to draw (as view.scene lists them); empty: every view of the deck. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |
| `path` | File | str \| None |  | none |  | CSV file to write (.csv, added when the name lacks it; in a folder that exists); empty: a new file in the session's figure folder, named as the export names it. |

#### `view.ion`

One ion of a stored run, for the card shown when its path is picked. Returns its species, birth and end (time, position in the deck's axes, an r-z deck's in the z–r section's as radial places the paths, and kinetic energy, from its first and last records, undecimated), its fate code and name, the electrode its end point lies in (fate 0 is a metal strike: named for it only, as the electrode whose metal the flight's own metal test finds at the end point), the records kept, the card's rows and a status line. The species is named in label_mode, as view.paths names its series.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `ion` | Ion | int |  | required |  | The ion number, as view.paths' ion lists it. |
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |

#### `view.mesh_preview`

What the View draws of the staged meshes before anything is loaded, in view.scene's shapes, so the viewport draws it as a deck. show 'meshes': the meshes as their files give them, stamped SCHEMATIC (no pitch needed): the 3-D view their own triangles and feature edges (mesh3d; over face_budget triangles, not drawn, with the reason), and the three principal sections as the faces each plane cuts (authored), with no label cells (sections empty: there is no lattice before a pitch). show 'raster': the deck deck.from_meshes would make, as view.scene draws a deck not yet solved: the route's pre-solve raster at the preview pitch (stamped PREVIEW; banner: both pitches when the preview pitch is coarser). Both cut their sections by the deck's default-cut rule for a deck whose source is not set, as the deck made starts: through the middle (the raster: of its domain, view.scene's rule; the meshes: of their box, which the deck's domain surrounds with an even margin), never moved to find metal; a section whose plane crosses no metal (the meshes: no face) says so in the advisories (view.scene's view advisories). Both are drawn in the deck's frame (pending.frame_note) and color the electrodes one per mesh, in the order of the sorted names, from the validated drive slots (drives: the 'mesh' dimension); pending carries the banner that nothing is loaded and the note for the preview. Refuses the raster without a pitch, a raster the route cannot draw (overlapping metal in deck.from_meshes' words), and what deck.mesh_sizing refuses.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `meshes` | Meshes | dict |  | required |  | The staged meshes as {file name: sha256}, as the mesh upload answers (its manifest): each is read again from the uploads folder and its bytes checked against the sha256. |
| `names` | Electrode names | dict \| None |  | none |  | {file name: electrode name} for the meshes whose electrode is named otherwise than its file. Empty: every electrode takes its file's name without the extension. Electrodes are numbered in the order of the sorted names. |
| `pitch_mm` | Pitch | float \| None | mm | none | > 0.0 | The solve's node spacing, mm per node. It has no default: the engine proposes no pitch. Empty: no cost and no raster. |
| `margin_mm` | Margin | float | mm | 2.0 | ≥ 0.0 | Vacuum around the meshes on every side, mm. |
| `solve_as` | Solve as | str |  | "3d" | one of `"3d"` (Full 3-D), `"2d"` (2-D (x–y plane)) | 2-D works in the x–y plane: each mesh is cut across z at its own centroid, and that section is solved as unchanging along z (the views draw it over the meshes' z extent). Full 3-D solves the meshes as they are. Either way the views take z as the axial coordinate, as on every 3-D deck: export the meshes with their axis along z. |
| `show` | Show | str |  | "meshes" | one of `"meshes"` (Meshes), `"raster"` (Raster at the pitch) | 'meshes': the meshes as their files give them (SCHEMATIC). 'raster': the route's raster at the pitch, as the solver will see it (PREVIEW); it needs a pitch. |
| `face_budget` | Surface triangles | int \| None |  | none | ≥ 1 | Triangle budget of the 3-D view; past it the meshes' 3-D view is not drawn and says why (the raster's surface is pooled, as view.scene's). Empty: 400,000. |

#### `view.paths`

A stored run's ion paths for the viewport (the active run when name is empty). Returns positions (deck frame, mm) and, on an r-z deck whose section draws its paths at r (radial 'r'), the radius r = sqrt(y^2 + z^2) (derived); the radial choice drawn; times (each record's time, decimated as the positions, when the run records t); offsets (path p is records offsets[p] to offsets[p+1]); per path its ion number, mass, fate and series (colored by mass, by fate or in one color, each series with its label and color in light and dark); which channel each view draws on each axis; how each path's end is marked; the channels a path can be colored by (color_channels); the legend's title; and the decimation, stated: every record when they fit max_points, else every k-th record with the first and last kept, and every j-th ion past max_paths. Colored by a channel: values, the channel's value at every record sent, and color_scale (the scale kind by the values' sign, the range and its text; records with no value in the unknown gray). Colored in one color: one_color (each theme's color, its contrast on each theme's surface, the warning under 3:1 and the menu's note). A run flown on another geometry than the deck's (their solved-field keys differ) is not drawn: drawable is false, the reason says why, and no arrays are sent. live: the running fly.run's ions finished since `since`, before the run is stored, thinned as the stored run will be (view_scene.live_path_decimation) and colored by the flight's masses, with live: done, total, since, batch, stored (false), j, k, the fate counts, the note and disabled (why the live paths take no recorded channel, and why no density, while no run is stored). ends: the last record of every ion, none thinned, for the end marks. On an assembly, subject 'assembly' draws the last assembly flight in world coordinates, and subject a stage, once the assembly has flown, that stage's part of it in the stage's own frame (part names it); a flight from before an edit is drawn, stale stating why. An assembly flight's paths take the channels speed, kinetic energy and time (no velocity component: its stages fly in frames posed against the world).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `name` | Run | str \| None |  | none | from the session's `runs` | The stored run; empty: the active run. |
| `color_by` | Color by | str |  | "mass" | one of `"mass"` (Mass), `"fate"` (Fate), `"channel"` (Recorded channel), `"one"` (One color) | 'mass': one color per species, from the color scheme; 'fate': hit metal or left through a bound, the fate colors; 'channel': a channel the run recorded (channel), each record on the magnitude or signed scale by the values' sign, the range stated; 'one': every path in one color (color or slot). |
| `channel` | Channel | str \| None |  | none |  | With color_by 'channel': a channel the run recorded, as color_channels lists them (the time and the run's record channels; on an assembly flight the speed, the kinetic energy and the time). |
| `color` | Color | str \| None |  | none |  | With color_by 'one': a custom color, #rrggbb, drawn as given in both themes. |
| `slot` | Palette slot | int \| None |  | none |  | With color_by 'one': a slot of the color scheme, from 1; its light value in the light theme, its dark value in the dark. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | Color palette of the mass colors (as the analysis plots take it); fate colors stay fixed. |
| `label_mode` | Name species by | str \| None |  | "mass" | one of `"mass"` (mass (Da)), `"m/z"` (m/z) | Name each species by its mass in Da ('mass') or by m/z = mass / \|charge\| ('m/z'). Display only; empty: mass. |
| `max_points` | Most points | int |  | 1000000 |  | Most path points sent; past it every path keeps every k-th record and its first and last. |
| `max_paths` | Most paths | int |  | 5000 |  | Most paths sent; past it every j-th ion in ion order. |
| `live` | Live flight | bool |  | false |  | Read the running fly.run's finished ions instead of a stored run: those finished since the first `since`, in the order they finished, thinned as the stored run will be, with live (done, total, stored false, j, k, the note and the fate counts). Refuses when no fly.run runs, or when it keeps no trajectories. |
| `since` | Ions held | int |  | 0 |  | With live: how many finished ions the client already holds (the done of its last live answer). |
| `ends` | Ends only | bool |  | false |  | Send only where each ion ended: the last record of every ion, none thinned, for the end marks. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |

#### `view.pe_drape_color`

The one color the PE surface's draped paths take on the Map and the Landscape (the result's Paths menu), and what it reads like there: the color in every theme mode (the text ink; the draped mass's path color, as the views color it by mass, from the run and the path palette; a slot of the path palette; or a custom color drawn as given in every theme), the halo under it (on or off), and its contrast against the sheet drawn in each mode (the topo look, or the viewer's Magnitude scale) on the Map and on the Landscape at each opacity step, bare and with the halo, with the menu's note per mode and step and a warning under 3:1 (drape_statement). Cheap: nothing of the surface is computed; physics.pe_surface states the default's (drape_color).

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `color_by` | Color | str |  | "ink" | one of `"ink"` (Ink), `"species"` (Species), `"slot"` (Path palette slot), `"custom"` (Custom) | The drape's color: 'ink' (the theme's text ink), 'species' (the draped mass's path color: needs species and a run), 'slot' (a slot of the path palette, scheme) or 'custom' (color, drawn as given in every theme). |
| `slot` | Slot | int \| None |  | none |  | color_by 'slot': the path palette's slot, from 1. |
| `color` | Custom color | str \| None |  | none |  | color_by 'custom': '#rrggbb'. |
| `halo` | Halo | bool |  | true |  | A band in the background color under the draped paths on the Map and the Landscape, so a path keeps its color over any part of the sheet. On to start; apart from the View’s Paths › Halo. |
| `species` | Species | str \| None |  | none | from the session's `deck_masses` | The ion: one of the deck's masses (source.mz_list, as deck.choices lists them under deck_masses), at the deck's one charge. Empty: the deck's mass when it lists one. |
| `drape_run` | Run | str \| None |  | none | from the session's `runs` | The stored run whose paths are draped; empty: the active run. |
| `scheme` | Color scheme | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | The palette the draped paths take their species color from, as paths by mass take it in the views: a front end sends its viewer's path palette (the plot palette's scheme when the path palette is the same as the plot palette). |
| `magnitude` | Magnitude scale | str \| None |  | none |  | The viewer's Magnitude scale (theme scales.choices.magnitude), the sheet's colors where the look is the Magnitude scale. Empty: the default. |
| `pe_surface` | PE surface look | str \| None |  | none |  | The viewer's PE surface look where the theme's look is topo (theme scales.choices.pe_surface: 'topo' or 'magnitude'). Empty: the default. |

#### `view.probe`

The solved field at one point of a 2-D view (a click in the view), and what lies there. Needs a field solved for the deck's geometry (field.solve); refuses a 3-D view, a view not drawn, and a point outside the view's domain or the solved nodes. Returns the point in the view's axes and the deck frame, the quantity at the drive snapshot (the field layer's choices) interpolated linearly between the nodes around the point (4 on a 2-D route, 8 in 3-D), as the kernels sample the arrays they fly (\|E\| from the interpolated components), the nearest node with its value and label (a half-node tie rounds up), whether the point lies in metal and, if it does, that electrode's card (drives in words, its declared shapes' extents (Design, authored.design_lines), its solved extent, the active run's ions that end in it), the readout's lines and a status line. In metal: on a 2-D route, by the flight's own metal test, which picks the same node; on a 3-D route, when the nearest node is an electrode's, with a Flight row on the card when the flight's test (all eight nodes around the point in metal) says an ion there would not strike.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `view` | View | str |  | required |  | A 2-D view id, as view.scene lists them. |
| `h_mm` | Horizontal | float | mm | required |  | The point on the view's horizontal axis. |
| `v_mm` | Vertical | float | mm | required |  | The point on the view's vertical axis. |
| `quantity` | Quantity | str |  | "potential" | one of `"potential"`, `"e_mag"`, `"e_axial"` | As view.field: 'potential', 'e_mag' or 'e_axial'. |
| `drive` | Drive | str |  | "rf_peak" | one of `"rf_peak"`, `"dc"` | As view.field: 'rf_peak' or 'dc'. |
| `cut_mm` | Section cuts | dict \| None | mm | none |  | Where the sections cut a 3-D deck (and a planar deck's axial views), as {axis: position}; on an r-z deck, x (the axis) places the end-on view's axial node when rz_end_on is 'cut'. An axis left out cuts through the source position (the nearest node to it), or, when the source is not set, through the domain's middle node. No slice is moved to find metal: one whose plane crosses no metal of the labels drawn stays where it is, and the result's advisories say where it looked and what it found. A position given here is never moved but to the domain: one outside it is cut at the domain's nearest edge node, and the advisories say so. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |

#### `view.scene`

What the viewport draws for the loaded deck. Returns the views (view_scene.AXIS_TABLE: id, label, kind, axes with name, unit, deck axis and trajectory channel, extent in mm, enabled or the reason not, stamp, note, primary), the label array each 2-D view draws as cells with each electrode's outline as closed runs along the exact staircase (sections; an r-z end-on view as rings, with what a hover over them names: view_scene.end_on_hover), the 3-D view's surface (mesh3d) and what was coarsened to fit its budget (pooled), every electrode's drive membership in each drive dimension (electrodes), the drive dimensions the outlines are colored by, one at a time, with their colors, dashes and the default (drives), the authored overlay of each view (authored: the declared shapes, or an STL's faces cut by the view, as runs in the cells' frame, SCHEMATIC; the reason where a view has none), the fixed colors, the bounds and stations (marks), the source (solved or preview) with its stamp and pitches, the stamp's words on screen, once for every view (stamp_label: stamp, text, title; view_scene.stamp_label), each view's cut (axis, its name on screen, node, position, node count, step, text, whether its plane crosses metal, the why when it is drawn elsewhere than put, its advisory), the view advisories (advisories: {text, level, scope 'view', label, view}, one per view and slice: a slice that crosses no metal stays where it was put and says where it looked and what it found; a slice drawn at the domain's nearest edge says why; shown with the deck's advisories, never over the views), the cuts as the 3-D view marks them (cut_frames: a closed outline of each cut plane in the deck frame), the field layer's menu (field_layer: view.field's choices with their labels, the steps and the defaults after a solve), the stops of each scale kind's default for paths colored by a channel (path_scales: magnitude and signed, in light and dark), the 3-D surface's feature edges per body (mesh3d.feature_edges, for the metal drawn as outlines only), each electrode's drives in words (electrodes hover_text), the Cut menu's choices and words (cut_menu) and the 3-D cut drawn (cut3d: a plane on a 3-D or planar deck, the surface clipped there and capped with the section at the cut node, mesh3d.caps and mesh3d.cut; an r-z deck's opening), the Paths menu's Radial row on an r-z deck (path_radial: its words, each choice with the z–r section's vertical axis, and the one chosen, by which the views list that axis), the Metal menu's Draw (draw: As designed, the default, or As solved, with the stamp said under each and Show's toggle under each: draw_block), the Colors menu (electrode_colors: its choices, default and legends; each electrode's resolved fill colors on its row; with the viewer's electrode neutral per theme, neutral, the viewer's DC voltage scale and fill set, electrode_scheme, named in the legends and in its scheme words (the menu's foot among them), and the colors the viewer picked for legend entries, picks, each stated with its checks, and the popover's words, pick), the declared metal of each view (declared: viz.declared, the shapes the deck declares filled, and the 3-D view's declared bodies), and geometry_id. With have equal to geometry_id, the arrays are left out and only the metadata returns.

Kinds: query.

| Argument | Label | Type | Unit | Default | Values | Help |
|---|---|---|---|---|---|---|
| `views` | Views | list \| None |  | none |  | View ids to draw (as the result's views list them); empty: every view of the deck. |
| `source` | Electrodes from | str |  | "auto" | one of `"auto"`, `"solved"`, `"preview"` | 'solved': the build's own label array (refused when the deck is not solved as it stands); 'preview': the route's pre-solve raster; 'auto': solved when the session's build matches the deck's geometry, else the preview. |
| `cut_mm` | Section cuts | dict \| None | mm | none |  | Where the sections cut a 3-D deck (and a planar deck's axial views), as {axis: position}; on an r-z deck, x (the axis) places the end-on view's axial node when rz_end_on is 'cut'. An axis left out cuts through the source position (the nearest node to it), or, when the source is not set, through the domain's middle node. No slice is moved to find metal: one whose plane crosses no metal of the labels drawn stays where it is, and the result's advisories say where it looked and what it found. A position given here is never moved but to the domain: one outside it is cut at the domain's nearest edge node, and the advisories say so. |
| `rz_end_on` | End-on view | str |  | "projection" | one of `"projection"`, `"cut"`; read only when: r-z decks only | r-z decks: the end-on view draws every axial node's rings projected along the axis ('projection'), or the rings of one axial node ('cut': the x cut, where the field layer draws that node's field). |
| `have` | Geometry held | str \| None |  | none |  | The geometry_id the client already holds; when it is current, the arrays are left out. |
| `face_budget` | Surface triangles | int \| None |  | none |  | Triangle budget of the 3-D surface; past it the surface is pooled and the result says so. Empty: 400,000. |
| `cut3d` | 3-D cut | dict \| None |  | none |  | Cut the 3-D view of a 3-D or planar deck, as {axis, keep}: the plane normal to axis at that axis's section cut (cut_mm, one cut per axis), keeping the metal 'below' or 'above' it, capped with the section at the cut node; the axes are those the deck's sections cut (cut_menu). On the whole assembly (subject 'assembly'): one plane normal to a world axis, at cut_mm's position on it (empty: by the default-cut rule), each stage it crosses cut in its own frame at its own node, an r-z stage revolved the whole turn and then cut; {axis: 'none'} for no plane. Empty: the whole surface; on the whole assembly the default plane, through its axis (cut_menu plane_default). |
| `opening` | Opening | str \| None |  | none | read only when: r-z decks only | r-z decks: the 3-D view's opening, 'quarter' (the revolve from 90 to 360 degrees), 'half' (180 to 360: the z–r section faces the camera) or 'none' (the whole revolve, no cut faces); empty: 'quarter'. On the whole assembly: 'quarter' cuts the quarter between the two world planes through its axis away from every stage (with no plane), 'none' or empty none. |
| `radial` | Radial | str |  | "signed" | one of `"signed"` (Signed x), `"r"` (Distance r); read only when: r-z decks only | r-z decks: where the axial section draws the paths across the axis, and its title (z–x section under 'signed', z–r section under 'r'). 'signed': Each point at its signed position across the section plane: x, the end-on view's horizontal axis (the deck's y). An orbit about the axis swings between + and −, as the mirrored metal does; a point off the plane is projected onto it. 'r': Each point at its distance from the axis, r = √(y² + z²), never negative: for clearance questions, such as how near the ions come to an ion funnel's rings. An orbit about the axis draws as one line, and a crossing of the axis looks like a bounce. |
| `subject` | Show | str \| None |  | none |  | On an open assembly: 'assembly', the whole assembly in the world frame (each stage's own section placed by its declared pose, the seams dashed, the assembly flight's paths), or a stage's name, that stage in its own frame as any deck. Empty: the loaded deck (on an assembly, the stage being edited). |
| `neutral` | Electrode neutral | dict \| None |  | none |  | The electrode neutral per theme, {mode: choice} (light and dark; Preferences › Appearance › Electrode neutral): the color of an electrode at 0 V under DC voltage and of one in no group under a drive choice; the DC scale's middle follows it. A mode left out takes its default. |
| `picks` | Picked colors | list \| None |  | none |  | Colors the viewer picked, one per legend entry: a list of {choice, key, and one of slot, neutral or color}. choice: 'each' (key an electrode's name) or a drive dimension (kind, rf_group, tw_phase, dc_ladder; key a group's key); DC voltage takes none. slot: one of the electrode family's colors (1 to 8, in the theme's own version); neutral: true, the theme's electrode neutral; color: '#rrggbb', drawn as given in every theme. Each pick colors its entry under its own choice only; a custom color is checked (contrast on each surface and on the darkest 3-D face, ΔE from the path palette's first color, the blue hues, a look-alike entry) and warned, never refused. A malformed pick is refused; one whose electrode or group the deck does not have is left out with a note. Empty: none. |
| `scheme` | Path palette | str |  | "ion_gym" | one of `"ion_gym"`, `"okabe_ito"`, `"deep"`, `"Plotly"`, `"D3"`, `"G10"`, `"T10"`, `"Dark24"`, `"Set1"`, `"Set2"`, `"Bold"`, `"Safe"`, `"Vivid"` | The palette the ion paths take by mass (the viewer's path palette): a custom pick's ΔE is measured from its first color. |
| `electrode_scheme` | Electrode colors | dict \| None |  | none |  | The electrodes' DC voltage scale and fill set, {dc, fills} (Preferences › Appearance › Electrode colors; one choice for every theme that offers them, each theme drawing its own version): dc one of theme.scheme_choice_ids('dc'), its stops re-centered on the electrode neutral; fills one of theme.scheme_choice_ids('fills'), the colors of Each electrode and the drive groups in order, past its last color the neutral. A kind left out takes its default (Teal–orange); Electric Bugaloo keeps its own colors. The legends and the statement name the schemes drawn. |
