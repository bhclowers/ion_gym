# ion_gym — module map, linkage, and verification

## Linkage diagram

```
                       ┌───────────── front ends ─────────────────┐
                       │ web/   web client's server (ion-gym ui)  │
                       │ mcp/   MCP server (ion-gym mcp)          │
                       │ cli    the ion-gym command               │
                       └───────────────────┬──────────────────────┘
                                           │
                             engine/  (session, commands)
                                           │
                          sim_build  (dispatch: build_run/…)
              ┌───────────┬───────────┬────┴──────┬─────────────┬────────────┐
        build_planar   build_rz   build_stl   build_stl3d   build_scene3d /
        (2-D planar)   (r-z cyl)  (STL 2-D)   (STL 3-D)     build_shapes3d
              │            │          │            │         (analytic 3-D)
       ┌──────┴────┐   solver2d   voxelize     voxelize +          │
  solver3d  multigrid3d (cyl 1/r) (Rung-2)     solver3d /     multigrid3d
  (3-D SOR) (V-cycle)              scene3d     multigrid3d    + tracer3d
                                                   │
                                             tracer3d (3-D channel kernel)
                                                   │
                                          collision3d + sds (HS / SDS gas)

  spec layer:   sim_spec (SimSpec — single source of truth) · symmetry
                (verified folds) · flight_conditions (re-weight w/o re-solve)
  staged:       staged_flight (multi-FA assemblies, declared seams) ·
                stations (detect/record planes) · drift_extension
                (exact ballistic flight to declared out-of-domain planes)
  I/O layer:    spec_io / assembly (documents) · fa_cache + basis_cache
                (content-hashed solved bases) · field_io · births · records
  legacy fly:   ionbench (reference-tracer equivalence path) ·
                tracer_numba (its 2-D field build and sampler)
  drivers:      ensemble_driver (threaded fly + storage)
```

## Core modules

Names in these tables are module basenames. Each lives in one subpackage:
`ion_gym.io` holds sim_spec, fa_cache, basis_cache and stl_upload;
`ion_gym.viz` holds viz_core, pe_view and design_maps; `cad/` is
`ion_gym.cad`; every other module in the tables is in `ion_gym.physics`
(so `sim_build` is `ion_gym.physics.sim_build`). `docs/PUBLIC_API.md`
gives the import path of every name scripts should use.

| module | purpose | verified by |
|---|---|---|
| `sim_spec` | Declarative SimSpec (geometry/source/gas/integration/bounds/stations); JSON round-trip; advisories (sub-cell source, voxelized-metal O(h)); the single source of truth | round-trip in app flows; every gate builds from it |
| `symmetry` | Declared symmetry (mirror/translation) VERIFIED per-problem before folding | refusal tests (false planes refused); `test_planar_fold` |
| `sim_build` | `build_run`/`build_needs_solve`/`build_route` dispatch: spec → correct builder | every end-to-end gate routes through it; `test_route_conformance` |
| `build_planar` | 2-D planar raster + multigrid solve + planar fly | einzel external-reference cross-validation (`validate_einzel_planar`); Mathieu quad gates |
| `build_rz` | Cylindrical (r-z) solve (1/r term) + r-z fly | funnel cross-validation (`validate_einzel_rz`); Kingdon log law 0.000% (internal validation record) |
| `build_stl` | STL → 2-D slice masks → planar solve | `test_stl3d` mid-z == 2-D bit-level; `test_stl_rods` |
| `build_stl3d` | Full 3-D STL: voxelize → `solve_bases_mg` → `fly3d` | `test_stl3d` gates; einzel focus-vs-voltage sweep |
| `build_scene3d`, `build_shapes3d` | Analytic 3-D geometry (CSG scenes; per-shape extrusion) | `test_scene_resolution`; `test_shape_extrusion` |
| `solver2d` | 2-D Laplace (planar + cylindrical), edge-ghost boundary handling | `test_solver_analytic`; `test_solver_convergence` |
| `solver3d` | 3-D SOR (validated kernel), `optimal_omega`, theta face-fractions | `test_solver3d_analytic`; `test_solver3d_nz1` |
| `multigrid3d` | V-cycle: full-cycle criterion + verified symmetric-subspace projection | box vs tight-SOR truth 7.9e-6 V; `test_multigrid` |
| `tracer`, `tracer3d` | Planar/r-z and 3-D multi-channel kernels (arbitrary per-electrode RF) | `test_multidrive`/`test_multidrive3d` vs frozen references |
| `staged_flight`, `stations` | Multi-FA assemblies: per-stage lattices, declared seams, face-identity bounds; detect/record station crossings | `test_staged_flight`; `test_assembly_json` |
| `flight_conditions` | Re-weight voltages/drives/ion/gas without re-solving (basis reuse; refuses geometry-key changes) | `internal` fc gate |
| `drift_extension` | Exact ballistic flight to declared stations/bounds beyond the solved domain; refuses gas / hot edges by name | einzel analytic hand-check (internal validation record) |
| `collision3d`, `sds` | HS + SDS collision models (the same 3-D gas on every route); SDS jump statistics regenerated by `tools/regen_sds_tables.py` (see `docs/SDS_MODEL.md`) | `validate_collisions_c1`; `test_planar_gas_3d`; `test_sds_transport`; `test_sds_vs_hs`; `test_sds_regen_tables` |
| `voxelize`, `scene3d`, `rasterize3d` | STL voxelizer (Rung-2), analytic CSG scenes, field-array → masks | Rung-2 STL import ±5.5 µm (internal validation record) |
| `fa_cache`, `basis_cache` | Content-hashed solved-basis caches keyed on every geometry-affecting field; `fa_cache.entries` is the inventory a cache listing shows (per entry: the deck that solved it, grid shape, pitch, electrode count, size, created and modified times, problems reading it) | `test_fa_cache`; `test_stl_cache`; `test_cache_inventory_problems` |
| `ensemble_driver` | Threaded fly, storage toggles, NPZ export | `test_reproducible_fly`; `test_per_ion_mass` |
| `optimize` | OptimizeSpec (dotted SimSpec paths + bounds + metric) → CMA-ES over any buildable geometry | `test_optimize` (einzel focus recovery) |
| `flyer_plane` | Canonical width-plane flyer with first-event electrode-hit detection (EXIT/HIT/LOST/STUCK) | reference-tracer equivalence fixture; no gate in `tests/` imports it |
| `ballistic` | Field-free motion along one axis added to a two-axis deck (speed from energy, ballistic position, transverse walk); every value an argument | `test_ballistic` (speed vs SI kinetic energy, linear position, seeded draw, mass-free walk) |
| `mathieu` | Mathieu/Hill stability exponent; RF amplitude for a target q (`rf_amplitude_for_q`) | notebook `V02_mathieu_stability`; the HCD study notebook (RF from q) |
| `waveform` | THE drive waveform: `wave_unit` (sin, cos, square with duty, hold and linear tables; 0 Hz is the constant it states), the one evaluator the planar, r-z and 3-D kernels, the PE surfaces, `drive_voltage` and the field export call; `group_kind`, `group_om`, `group_wave` for a deck group | `test_drive_waveforms`; `test_rz_table_drive` |
| `pseudopotential` | The one Dehmelt formula (`dehmelt_ev`) and coherent composition rule (`compose_pseudo_ev`: same-frequency fields summed with their phases before squaring; squares folded in/anti-phase with pi^2/6; tables refused) every route's PE surface, the on-axis landscape and the mosaic plane use | `test_pseudopotential`; `test_zero_hz_drive` |
| `ionbench`, `tracer_numba` | Legacy reference-tracer equivalence path; `tracer_numba` holds only the 2-D field build and jitted bilinear sampler it shares with `tracer_tdep` | `test_ionbench_native_equiv`; `test_fa_cache` (field build) |
| `engine/` (session, registry, choices, display, pipeline, capabilities, runs, jobs, dispatch, confine, deckfile, script, diagnostics, prewarm, assembly, deck, drive, field, files, fly, grid, run, analysis, cache, sections, session_cmds, view, physics, beam, meshes, prefs) | The engine every front end drives (`prefs` holds the preference profiles' commands over `io.preferences`, `prefs.profiles`, `prefs.save`, `prefs.new`, `prefs.rename`, `prefs.duplicate`, `prefs.delete`, `prefs.activate`, `prefs.export`, `prefs.import` and `prefs.reset`, settings that are not recorded; `assembly` (in `engine/` and `engine/commands/`) holds the open staged assembly, an ion_gym.assembly/1 document: the stage being edited is the live deck, so every command edits, solves and draws it, while the other stages wait parked with their own builds; edits write back to the document, and the undo snapshot carries the assembly; its commands are `assembly.load` (checked without solving, `staged_flight.check_assembly`), `assembly.show`, `assembly.select`, `assembly.solve`, `assembly.seams` (`staged_flight.measure_seam`), `assembly.fly` (`staged_flight.fly_packet`, its per-stage counts from `staged_flight.stage_counts`, kept as the Handoff and marked stale when a stage or the beam changes), `assembly.save` and `assembly.close`; `beam` holds the assembly's beam commands over `physics.beam_spec` and its label tables: `assembly.beam` (the beam's kind, its declaration and the tables a form needs), `assembly.set_beam` (regenerate the packet from a declaration and stamp it, undoable), `assembly.beam_check`, `assembly.beam_fit` (Fit to packet: an envelope fitted to the packet's rows, with each plane's curvature, `beam_spec.curvature_frac`) and `assembly.beam_phase` (the packet's phase space per plane with the declared ellipse, `viz.beam_phase`); `diagnostics` keeps a session's log tail, its recent failures with their short tracebacks (`short_traceback`, the last frames, which a failed envelope also carries) and the memory log (an `io.telemetry` heartbeat on its own thread, its latest reading in the session state), and builds `session.diagnostics`' report, as text and as data, its version line shared with `session.about` (the About window: the package's About texts, kept once as constants in `ion_gym/__init__.py`, and the license documents beside the package and in the web client's static folder, each read as the file reads or refused naming the path looked at); `session.set_options` sets the build log, the memory log and the record RAM budget (GB; refused unless positive and finite, `physics.sizing.check_record_budget_gb`; the session state's options carry it and the ceiling in force, `sizing.record_ceiling`, and a build is not reused across a budget change), session settings (registry `setting`: run with `Session.call`, not recorded); `prewarm` compiles the r-z flight kernels and imports plotly on a postage-stamp deck, on a daemon thread `ion-gym ui` and `ion-gym mcp` start (`--no-prewarm` leaves it out), so the first flight does not pay the compile; it says when it starts and how long it took (output source "prewarm"), and a failure prints a WARNING line and the traceback and never stops the front end; deck through physics hold its commands, in `engine/commands/`; `files` holds `files.list`, every deck, assembly, field, run file and export in the allowed folders with its fit to the loaded deck and each opening command's refusal stated beforehand; `grid` holds `geometry.set_pitch` (through `io.sim_spec.set_pitch`) and `geometry.sizing` (the solve's cost at a candidate pitch); `meshes` holds a deck from bare meshes, staged by the web server's upload (its mesh form) and named by {file name: sha256}: `deck.mesh_sizing` (the mesh table, the units line, the default deck name and, with a pitch, the cost of the deck they make), `view.mesh_preview` (the View's preview before anything loads: the meshes as their files give them, SCHEMATIC, or the route's raster at the pitch, PREVIEW, in view.scene's shapes, one color per mesh from the drive slots) and `deck.from_meshes` (the deck made, its meshes installed by content with a stl_manifest, checked as deck.load_json checks a deck, undoable); `deck.save` to a folder writes the meshes of a deck in the mesh cache beside the file; `deckfile` holds what the file commands share: where a value sits in a deck's JSON text (for `deck.check`'s lines), the solve size as one line, the deck as last loaded or saved (for `deck.changes`), where Save deck writes by default (never the read-only examples), and the allowed folders with their roles; `physics` holds `physics.dt_limits` and `physics.cross_sections`, read from the deck alone: the clocks that bound the time step (`step_limits.dt_limits`, each worded) with the verdict on the deck's step, the clock that governs, the recommended step rounded down to two digits and the clocks not in play; and the hard-sphere cross section each mass flies, from `ccs`'s pure pieces (the fit, extrapolated, fixed, the fallback; none under SDS or in vacuum); and `physics.pe_surface`, the PE sheet of one of the deck's masses on a plane of the solved field through `viz.pe_view` (node values never resampled, metal and trust-ring masks, electrode plateaus, scale and contour levels, the landscape's heights, the run's paths of that species draped with the scope used and why, readouts and conventions), stamped with the Weights signature it was computed for, which session state's `signatures` lets a front end mark stale; `view` holds the viewport's queries over `viz.view_scene` (`view.scene`: the views, the label array each draws, solved or preview and stamped, the 3-D surface within a face budget, every electrode's drive membership and color, bounds and stations; `view.paths`: a stored run's paths in the deck frame with the r-z radius, each path's mass, fate and color, decimated by `view_scene.path_decimation` and saying so, and not drawn when the run flew in another geometry than the deck's, by solved-field key; with live, the running fly.run's ions finished since the client's last batch, read from the flight's `runs.LiveFlight` snapshot and thinned by `view_scene.live_path_decimation` as the stored run will be; with ends, every ion's last record; `view.density`: where a stored run's ions spent their time in each 2-D view's cells, through `viz.path_density`, with the end of every ion of the species; `view.field`: the solved field as a layer of the views through `viz.field_layer`, the node values on each view's cut with one scale, contour lines, the drive it is drawn at and whether the deck's drive has moved since; with csv, the node values of every drawn cut as a CSV file (bytes and file name, offered by the web server as a download), refused while the field is stale or zero as its `csv_refused` says; `view.field_export` writes that file to disk, for a caller that takes no download (MCP); `view.scene` also takes the 3-D cut (`cut3d`, clipped and capped with the section) or an r-z deck's opening, and words each electrode's drives; `view.probe`: the solved field at a point of a 2-D view, linear between the nodes as the kernels sample it, and the electrode there; `view.ion`: one ion's card, birth, end, fate and the electrode its end point lies in; on an open assembly each takes a subject, the View's Show: a stage's name draws that stage in its own frame through `assembly.StageView`, and 'assembly' the whole assembly in the world frame, each stage's own section placed by its declared pose with its own stamp, the seams at the declared exits and the last assembly flight's paths, which `assembly.fly` now keeps, in world coordinates with each record's stage; `view.field`, `view.density` and `view.probe` refuse the whole assembly in `view_scene.ASSEMBLY_NOT_DRAWN`'s words); `sections` holds the per-section edit commands and `edit_commands`, which turns an edited copy of a deck into those commands; `runs` keeps the built field and flown ensemble, and a running flight's finished ions (`LiveFlight`: taken at each progress report on the flight's thread, read as a snapshot under a lock); `jobs` runs a long command off the caller's thread with progress and stop; `dispatch` runs a command the way every front end does (query, recorded or job, by its registration), and gives a flight's progress with its fate counts and what view.paths live can read; `confine` checks the paths a client passes against allowed folders, and the files a deck entering a confined session names inside its own JSON (meshes, births file; `deckfile.confine_deck`, before anything reads them); `script` exports and replays a session's history, which `ion-gym run` uses): a Session holds the deck, the command history and undo (spec snapshots); every user action is a registered command with a typed, unit-bearing schema, each argument with its help text and, where its values are fixed, its choices (the deck's own constants) or, where they come from the deck or the session, its value source; `choices` computes those sources (electrodes, drive groups, DC ladders, traveling waves, stations, impact surfaces, runs, channels, masses with each one's ion count, the deck's masses with each one's label, recordable channels, cache keys, deck sections) for `deck.choices`; an optional argument whose empty value means something too long for a selector names its short form (schema "empty", JSON Schema "x-empty"), the full meaning staying in its help text; a plain list names its item type and, at a fixed count, what each value is (metadata "items" and "parts"; JSON Schema "items", "minItems"/"maxItems" and "x-parts"), and a call with another count or item type refuses by name; an argument a front end's short form shows names how (metadata "simple", JSON Schema "x-simple": its label there, its row, a note, the arguments it sets to the same value; source.set flags the web client's Simple), and one read only under a condition names it with the reason (metadata "applies", JSON Schema "x-applies": a value of another argument or a capability of the deck); `deck.values` for source.set also returns each mass's m/z (`derived`, from `ion_envelope.mz_value`) and the ions a flight births (`SourceSpec.total_ions`, the rule `sim_build.generate_births` uses); the analysis commands open on defaults (t and z for the plot's axes, the run's mass count for its grouping, `viz_core.most_ions_mass` for the thermal assessment's species) and report what they used; pipeline stages (geometry, raster, solve, weights, fly, analyze) are fresh or stale from signatures read off the solver's own cache keys, each with a reason (a stale one says what moved, a fresh one what it holds); capability queries from declared attributes; `display` declares how a front end shows a quantity sent in base units (a frequency in Hz, kHz or MHz by magnitude, a fraction as a percent; schema "display", JSON Schema "x-display", analysis.stats "display") and a deck's coordinates ('r-z', 'x-y', '3-D'); every figure a command returns carries the ion_gym (light) template explicitly, and a front end recolors the frame for its own light or dark theme and, in dark, shows each of the theme's light data colors as the same token's dark value (`theme.palettes`: the plot palettes ion_gym, Okabe-Ito and Deep, the analysis schemes; the modes' text color, which reference curves and outlines are drawn in). Imports only the core (`test_layers`) | `test_engine`; `test_engine_choices`; `test_engine_values`; `test_engine_files`; `test_engine_assembly`; `test_engine_beam`; `test_engine_prewarm`; `test_engine_record_budget`; `test_engine_physics_readouts`; `test_engine_meshes` |
| `web/` (protocol, app, downloads, events, tee, launch) | The web front end (`ion-gym ui`, the `[web]` extra): a local server on 127.0.0.1 that serves the browser client and runs the engine's commands for it. `protocol` is the wire format the server and client share: the result envelope (ok, refused, failed), large arrays as `{"$array": id}` references served as 8-byte-aligned binary frames with their unit, non-finite numbers as `{"$num": ...}` (browsers cannot parse NaN), and the bounded `ArrayStore`. `app` is the Starlette app over one Session (`Backend` does the work without a server; `Guard` checks the Host, the Origin and the per-launch Bearer token, except on a download link); `downloads` holds a command's bytes or a file in the allowed folders for one download through `GET /api/download/<token>` (a token made like the launch token, scoped to one result, single use, expiring; a file confined again when it is served and streamed from disk); `events` fans the server-sent events (state, job, job_end, history, log) out to a capped number of streams; `tee` copies the engine's stdout, stderr and warnings into `log` events while the server runs (the terminal still gets everything; whole lines, a level the engine states, a source by the printing thread's tag: engine, build, memory or prewarm, a per-source rate cap that says what it left out); `launch` binds 127.0.0.1, writes the token to a user-only file removed at exit (SIGTERM included), sets the session's record RAM budget (`--record-budget-gb`), starts the kernel prewarm once the tee is in place (`engine.prewarm`; `--no-prewarm`), and serves with uvicorn | `test_web_protocol`; `test_web_fixtures` (the recorded fixtures in `web_client/fixtures/`); `test_web_server`; `test_web_downloads`; `test_web_upload`; `test_web_launch`; `test_web_tee` |
| `mcp/` (server, tools) | The MCP server (`ion-gym mcp`, the optional `[mcp]` extra): one headless Session behind the Model Context Protocol over stdio, for an AI client. `tools` generates one tool per registered command (schema from `Registry.json_schema`, kind from the registration) and shapes results (trimmed arrays; a figure becomes an HTML file plus a summary, no browser started); `server` runs commands through `engine.dispatch` (queries with `Session.call`, everything else with `Session.execute`, solve and fly as jobs with progress) and confines every path argument with `engine.confine`; it sets the session's record RAM budget at start (`--record-budget-gb`; `session_set_options` changes it later) and starts the kernel prewarm once the protocol holds stdout (`engine.prewarm`; `--no-prewarm`) | `test_mcp_tools`; `test_mcp_session` |
| `cad/` (fit_geometry, stl_channels, cadquery_emit) | Fit analytic scenes from voxel masks; build an STL-channel deck from a CadQuery registry; emit CAD | `test_cadquery_emit`; fit_geometry and stl_channels have no gate in `tests/` |

## imaging / reporting

| module | role |
|--------|------|
| `viz_core.py` | **The** image/report framework. `Scene` (bodies / rays / field slabs / bounds / provenance) ← adapter `scene_from_simspec` → renderers `render_mpl` (multi-axis xy/xz/yz, per-group legend), `to_plotly`/`to_plotly_views`, `report()`. Metal is decomposed from the SOLVER'S OWN mask (display == solver input); fields are the solver's own arrays. Every panel is stamped SOLVER-DERIVED or SCHEMATIC. Owns the zoom policy: plotly axes are never scale-anchored. A staged assembly is drawn whole by placing each stage's own scene by its pose's translation (`scene_translate`) and joining them (`scene_join`: each body its own, the seams drawn dashed, the flight's world paths). | `test_viz_core`; `validate_examples_draw`; `test_view_assembly` |
| `pe_view.py`, `design_maps.py` | PE-surface rendering; design-space maps | `test_pe_view`; `validate_pe_surface` |
| `view_scene.py` | The viewport's scene as plain data, for every front end. `AXIS_TABLE` is the one table of views per deck kind (r-z: the z–r section, x–y end-on, 3-D; planar and 3-D: x–y, z–x, z–y with z horizontal, 3-D): each axis's name on screen, unit, deck axis and trajectory channel (r = sqrt(y² + z²) on r-z). `LabelGrid` places an electrode label array in the deck frame (node 0, pitch; node-centered cells): `solved_label_grid` reads the build's own `model.ele`, `preview_label_grid` the route's own pre-solve raster on the builder's lattice, stamped PREVIEW, at `sim_build.preview_pitch` with both pitches stated when coarser. `view_list` says which views draw (and why not), `section_cells` gives a 2-D view's labels as cells with the exact staircase edges, `rz_end_on` an r-z deck's end-on rings, and `surface_mesh` the 3-D view's surface within a triangle budget (3-D: the exposed label faces, merged, block-pooled past the budget; r-z: the section revolved in a 270° cutaway whose cut faces are the section; planar: the section extruded over the declared axial extent, SCHEMATIC), saying what it coarsened; `feature_edges` states each body's feature edges (the surface's, and the r-z cut faces') for the metal drawn as outlines only. `path_decimation` is the one rule for sending ion paths: every record when they fit, else every k-th record with the first and last kept, every j-th ion past the path budget, stated; `live_path_decimation` applies it to a running flight's batch (j from the flight's ion count, each batch its share of the points), so the live paths are the stored run's, and `end_records` sends each ion's last record only. Each view's cut carries its node, node count and step (`cut_info`), `section_image` cuts any per-node array exactly as the labels are cut, and `cut_frames` outlines each cut plane for the 3-D view; an r-z end-on view can show one axial node (`rz_end_on(grid, node)`). `cut_surface` cuts a 3-D or planar deck's surface at a node (the kept cells clipped at the plane, capped with the section at that node, never pooled) and `OPENINGS` are an r-z deck's 3-D openings (quarter, half, none). `RZ_RADIAL` places an r-z section's paths (signed x or r) and titles the section by the choice (z–x or z–r section). The View's Show on an assembly: `show_choices` (the whole assembly, then each stage), `assembly_placement` (what the whole assembly can draw exactly: r-z stages on one axis, posed by a translation along it; anything else refused with the reason), `place_section` and `place_stations` (a stage's own section and stations moved by its pose), and `ASSEMBLY_NOT_DRAWN` (the reason for each tool the whole assembly does not draw). The whole assembly's one cut routine: a world plane (`plane_in_deck`) or the quarter about its axis (`ASSEMBLY_OPENINGS`, `axis_line`, `quarter_in_deck`, `quarter_side`, `crop_quarter`), its stamps under each Draw (`assembly_designed_label`, MIXED naming a stage with no declared body; `assembly_solved_label`). | `test_view_pick`; `test_view_scene`; `test_view_paths`; `test_view_paths_color`; `test_engine_view_field`; `test_view_assembly`; `test_view_assembly_cut_colors` |
| `assembly_metal.py` | The whole assembly's metal under its one cut routine: `stage_surface` (a stage's solved or preview 3-D surface cut in its own frame: a 3-D or planar stage by its own cut or with the quarter's cells taken out; an r-z stage's solved section revolved the whole turn as a solid and trimmed, `revolved_surface`), and `place_section` (a stage's own 2-D section, cells or declared fill, moved into a world section by a sign and a shift per axis, nothing resampled). | `test_view_assembly_cut_colors`; `test_view_assembly` |
| `field_layer.py` | The field layer of the views (`view.field`): the quantity (potential, \|E\|, E axial) at a drive snapshot (RF peak or DC only, `physics.waveform.snapshot_weight`) read from each model's own `potential_at_drive` / `efield_at_drive` (the arrays the kernel flies), the node values on each 2-D view's cut never resampled (NaN on metal), one scale from every vacuum node of the solved field (Auto: the 99th percentile of \|value\|; Full: the largest; signed quantities about a neutral 0), contour levels (`pe_view.pe_contour_levels`) and their lines by marching squares, the r-z end-on rings at one axial node, the scale's kind (magnitude or signed: the viewer's choice of that kind colors it, never stops sent), the Field menu's words and defaults (from the theme's field controls), why a zero field is zero, and every drawn cut's node values as one CSV (`cuts_csv`: the same nodes the layer draws, `section_nodes` and `ring_nodes`, at full precision, deck-frame coordinates, the deck, field key, quantity and drive in its '#' lines). | `test_engine_view_field` |
| `beam_phase.py` | A packet's phase space in one transverse plane (`assembly.beam_phase`): each ion's position against its angle to the direction of travel (transverse over axial velocity, in mrad; `plane_points`), and the figure with a declared envelope's two-sigma ellipse (`physics.beam_spec.envelope_ellipse`) dashed over the points, the series colored from the plot scheme. | `test_engine_beam` |
| `path_color.py` | How `view.paths` colors paths neither by mass nor by fate. By a recorded channel: the channels a path can be colored by (the time and the run's record channels, each with its label, the phrase a legend reads and its unit; positions and velocity components left out, their names being deck-frame names) and the scale a channel's values take, signed (-lim to +lim, neutral at 0) when they run from below zero to above it, else magnitude, with the range stated and records with no value counted; the stops of each kind's default scale (`field_layer.scale_stops`). In one color: a palette slot (its light and dark values) or a custom #rrggbb drawn as given in both themes, with its WCAG contrast against each theme's surface and a warning under 3:1. | `test_view_paths_color` |
| `path_density.py` | Where a run's ions spent their time, binned into each 2-D view's cells (`view.density`): every record of every ion, none thinned, each weighted by the time it stands for (`record_weights`: half the interval to each neighboring record, so an ion's weights sum to its flight time); an r-z section's cells are cells of the z–r plane, not divided by r; cells at whole multiples of the cell size, half the solve pitch by default and coarsened, stated, past a million cells in one view (`cell_size`); per view the counts in ion·µs, their log10 (NaN where a cell holds no time) and the range text. | `test_view_density` |
| `authored.py` | The authored layer, one implementation for the viewport. The shape-outline rules: `shape_outline` (a rect rotated about its center, an ellipse sampled at `ELLIPSE_SEGMENTS`, a polygon's points) and `electrode_primitives` (a cutout child as a hole, a boolean difference, or a reported ghost; `clip_half` for a stored mirror half). `authored_overlay` gives each view's declared shapes, or the STL faces it cuts, as runs in the frame its label cells use (SCHEMATIC): the STL meshes are placed by the builders' own transform (`build_stl.stl_slab_meshes`, `build_stl3d.stl_grid_meshes`), and the images across each mirror the display unfolds are drawn too; a view with none says why. | no gate in `tests/` (its tests were parked with the geometry editor) |
| `theme_registry.py` | The theme registry: one JSON file per whole theme in `themes/` (Light, Dark, Electric Bugaloo, and the CAD themes Slate CAD, Blueprint and Paper, each on a base; and the imported themes from Base16/Tinted Theming and the KiCad color schemes, shipped unreviewed, each naming its source file under `sources/` in its `imported` field, `imported_ids`): its id, label, order, base, the system preference it answers and its source, and its slots (its colors and every value it holds per theme, documented in the module). Merges a theme onto its base (key by key; lists and the whole-value slots replace) and refuses, naming the file and key, an unknown slot, a color that is not #rrggbb, a missing field or base, a loop in the base chain, a shared order and a system preference no theme or two themes answer. | `test_theme` |
| `color_rule.py` | The color rule an imported color map or electrode scheme is held to, as OKLCH numbers: no pink at either end of a field scale or a DC voltage scale (magenta to rose, or a pale dusty rose; pink inside is fine) and no muddy pastel ("baby food": a dull mustard, khaki, olive or pea) at any stop or in a fill set (`is_pink`, `is_baby_food`, `misses`). The importers refuse a map that breaks it; a plot palette and a theme's own colors are not bound. | `test_theme` |
| `colormap_registry.py` | The color-map registry: one JSON file per color map or palette a viewer chooses in `colormaps/` (the field's Magnitude and Signed scales, the electrodes' DC voltage scales and fill sets, the plot palettes): its id, label, kind (sequential, diverging, categorical), the menus that offer it with its place in each and the choice id it is offered as, its source (name, author, license, library), its words, and its version per theme (a theme it leaves out takes its base's, `version`), or the theme slot that holds them for a map that is the themes' own. The menus' words and defaults stay in `theme_tokens.json`. Refuses, naming the file and key, an unknown or missing field, a field none of its menus takes, a kind that is not its menus', a menu that is not one, a version not in its menu's form, a theme id that is not a theme, a color that is not #rrggbb, a library that is not one, an order or choice id another map in the menu holds, a menu no map offers and a default its menu does not offer. | `test_theme`; `test_theme_electrode_schemes` |
| `theme.py` | The one source of fonts, sizes, line weights and colors, light and dark, read from `theme_tokens.json` beside it, from the theme files in `themes/` through `theme_registry` (`MODES`, `DEFAULT_MODE` and every per-theme value; `themes_json`, written as the web client's `themes.json`) and from the color-map files in `colormaps/` through `colormap_registry` (the field scales, electrode schemes and plot palettes; `plot_palettes_json`, written as the web client's `plotPalettes.json`). Hands each renderer its form: a Plotly template (`plotly_template`), matplotlib rcParams, `viz_core.STYLE` keys, the web client's CSS custom properties (`ui_css`, written as its `tokens.css`). `drive_colors` gives each drive slot's color in every mode (the electrode fills of the drive choices and of Each electrode), under one slot, dash and neutral rule; the electrodes' neutral is chosen per mode among the mode's checked choices (`check_neutral`, `neutral_hex`, `electrode_neutral_menu` with each choice's note), and the DC voltage scale's 11 stops are mixed through it in OKLab (`dc_voltage_stops`, `mix_oklab`); the electrodes' DC voltage scale and fill set are chosen apart, one choice for both themes, among the schemes the color-map files hold (the dc and fills menus: Teal–orange, ion_gym's own, the default of both, and schemes sampled once from matplotlib, ColorBrewer, seaborn and cmocean; `check_scheme`, `scheme_words`, `electrode_scheme_menu` with each scheme's note per neutral), a library scale's stored stops re-centered on the viewer's neutral by one OKLab rule (`recenter_stops`), a fill set with fewer than eight colors giving the neutral past its last (`drive_colors`, `scheme_fills`), each scheme checked against the fill gates in every offered neutral with its misses stated (`electrode_scheme_checks`); `electrode_fill_checks` checks every electrode fill (the drive colors, every offered neutral and the DC voltage scale's stops through it) for normal vision and contrast, with no color-blind check, and each offered neutral apart from the eight fills; `picked_color_checks` checks a color a viewer picks for an electrode (contrast on each surface and on the darkest 3-D face, ΔE from the path palette's first color, the blue hues) and words its warnings; `pe_drape_contrast` measures a draped path's color against the PE sheet drawn in a mode, on the map and on the landscape at each opacity step, bare and with its halo; `lighting_3d` gives the 3-D views' lights, the metal's per mode. The field scales a viewer chooses (the color-map files' magnitude and signed menus: magnitude plasma, viridis, cividis; signed Blue–red, Purple–orange; each a light and dark pair), the path palette (`path_palettes`, `path_scheme`: 'same' follows the plot palette) and the field controls (`field_controls`: shading and contours with their keys, steps and defaults) come resolved from `field_colors`: each choice's stops per mode, the contour ink over each stop at each shading opacity (by `contrast_ratio` over the `blend`ed stop) and the opacity note (`scale_checks`, with `delta_e`), which the token writer writes as the web client's `fieldColors.json`. The plot text scale (`text_scale_range`: font.text_scale's range and step, and font.size_min, the smallest size scaled text is drawn at) and `scaled_font_sizes` (the font sizes at a scale, floored, a scale outside the range refused by name) size `view.capture`'s text (`viz_core.TextSizes`); the web client reads the same tokens for its Plot and view text preference. Importing it applies nothing; `pin_template` sets the template on one figure as its own, which the engine does to every figure it returns, so a command's figure never depends on the process's Plotly default. | `test_theme`; `test_theme_electrode_schemes`; `test_engine_analysis` |

New subsystems get pictures by writing an ADAPTER to `Scene`, not another
plotting script.

## Other modules

The supporting modules, by package. Most are reached through the modules
above rather than called directly.

**`ion_gym`**
- `cli`: the `ion-gym` command (`ui`, `mcp`, `run`, `validate`, `--version`).
- `advisories`: `IonGymAdvisory`, the warning category for legal but
  ill-advised configurations and for fallbacks taken on the deck's behalf.
- `progress`: quote-then-run and progress reporting for long notebook cells.

**`ion_gym.io`**
- `paths`: every path ion_gym reads or writes (examples, the user data
  root, outputs, caches, the config root); `docs/DATA_LAYOUT.md`
  describes it.
- `preferences`: the viewer's preferences file under the config root
  (`ION_GYM_CONFIG`, else `~/.ion_gym`): named profiles, one active, each
  a front end's preferences and layout as given; read without writing,
  written atomically; a file it cannot use is reported by name, left as
  it is and every write refused until it is set aside.
- `spec_io`: one loader for any JSON a user hands ion_gym, deck or assembly.
- `assembly`: declarative multi-FA placement documents.
- `deck_params`: shows a deck's inherited physics and overrides it by name.
- `births`: writes the birth table that `distribution: "file"` reads.
- `field_io`: portable solved fields; `field_cycle_io`: the applied
  E-field exported over a time window.
- `records`: name-addressed access to trajectory columns.
- `results_bank`: ensemble results banked as self-describing `.npz` files.
- `run_provenance`: what a saved run needs in order to be flown again.
- `stl_resolve`: STL file resolution and preflight for STL decks (on the
  solve path: cached fields are keyed on its code).
- `stl_upload`: the STL import core (sizing, bundles), and the upload door
  that installs the mesh bytes arriving with a deck (`install_stl_payload`),
  kept off the solve path; bare meshes with no deck are staged one by one
  at their content address (`stage_meshes`, `install_dir`), measured
  (`units_line`), named `DEFAULT_MESH_DECK_NAME` unless a name is given,
  made into a deck that reads them
  with a stl_manifest (`spec_from_meshes`, `spec_from_upload`) and
  voxelized as the deck's route builds them to find overlapping metal
  (`mesh_overlap`); the 2-D route's assumption is stated
  (`PLANE_2D_ASSUMPTION`). The pitch has no default.
- `lattice`: the conversion from mm to grid units.
- `telemetry`: process-memory telemetry for long sessions (the memory
  heartbeat on its own thread, the footprint or RSS reading, the leak
  indicators, the one-line format), used by the engine's memory log; and
  the per-thread output source tag (`output_source`) that
  says which part of the program printed a line ("build", "memory").
- `jcad_export`: native-shape decks as JupyterCAD `.jcad` documents.
- `kicad_export`: a deck's planar copper (two extrude layers) as a pair of mirrored KiCad board files, net-assigned zones; `emit_footprint_library` (symbol + TOP/BOT footprints, a via per copper piece, `no_via_nets` for pieces too narrow for one); `emit_routed_block` (one placed footprint with net-assigned tracks, plane zones and the stackup, as a board to copy into a larger one).

**`ion_gym.physics`**
- `constants`: physical constants, the one authority.
- `kinematics`: kinetic energy from speed and speed from kinetic energy,
  the one conversion every route, reader and notebook calls; an ion's
  Maxwell mean speed.
- `step_limits`: the named limits on the time step (RF period,
  hard-sphere collision time, SDS relaxation time) that the app's dt
  guidance and a notebook read.
- `ccs`: per-ion hard-sphere cross sections (CCS fit or fixed).
- `rz_axis`: on-axis quantities of a solved r-z deck: the low-field
  drift time between two planes (the Mason-Schamp mobility of `ccs`),
  and the RF time-averaged landscape (the static potential plus the
  gas-weighted effective potential of `pseudopotential`) with its axial
  wells and axial force; any other symmetry is refused by name
  (`AxisRefused`). Notebook `V07_sds_vs_hs_rf` reads it.
- `beam_spec`: declarative ion-source formats and distributions.
- `ion_envelope`: the per-ion birth and fate record shared by every route;
  `birth_domain` reports an ion born outside the solved domain.
- `raster2d`: the 2-D raster shared by the planar routes; `interp`:
  generic grid interpolation.
- `tracer_rz` (r-z), `tracer_tw2d` (2-D multi-channel, traveling wave),
  `tracer_tdep` (fast-adjust superposition with voltages(t)): the
  tracers beside `tracer` and `tracer3d`. `tracer3d_v61_frozen` is the
  frozen 3-D reference `test_multidrive3d` compares against.
- `ionbench_numba`: numba port of the multi-FA flight in `ionbench`;
  `plane_gate`: terminate/record/port planes for the width-plane flyer,
  and packet replay between benches; `beam_interface`: a beam measured at
  a named port plane, handed from producer to consumer.
- `transporter`: validity gate for the periodic transporter plane pair.
- `tunnelling`: whether one integrator step can carry an ion through metal.
- `numba_rng`: a flight leaves numba's random state as it found it.
- `solve_code`: the identity of the code that solves a field, part of
  the field cache key.
- `sizing`: the solve-cost estimate for every geometry source.
- `stats`: impact and fate statistics; `traj_stats`: thermal and
  confinement statistics over trajectory ensembles.
- `w1_wiley`: the on-axis, piecewise-uniform-field model of a plate stack
  (Wiley–McLaren generalized to N fields).
- `cell_board`, `cell_screen`: parametric SLIM cross sections (including
  the promotion of a two-board slice to a 3-D segmented traveling-wave
  device) and their resumable Sobol screen.
- `candidate_pool`: evaluates independent optimization candidates on a
  bounded thread pool, splitting the session's worker threads between
  them.
- `slab_field`: closed-form fields between two parallel boards from a
  prescribed surface potential (analytic modes or sampled maps, even and
  odd parts, grounded in-plane margin), handed to the 3-D build as
  precomputed bases.
- `mosaic`: polygon tilings of the board plane, their fabrication-rule
  check and their assignment to RF, traveling-wave and DC nets.
- `mosaic_raster`: quantizes a board-surface potential map to a pixel
  net map under minimum-feature and gap rules, and builds its masks and
  spec.
- `fab_copper`: board copper as exact lines and arcs (offsets and fronts
  of a center path, band pads with ends inset parallel to the fronts),
  flattened within a stated deviation on the copper side; the solver
  raster, the deck polygons and the fab checks (clearance, largest
  circle, largest bare circle, mirror symmetry) all come from the same
  shapes.
- `run_export`: flies one deck for a run figure.

**`ion_gym.viz`**
- `ensemble_figs`: ensemble-statistics figures.
- `run_figures`: the Impact Analysis view of one flight and its print export.
- `stability_figure`: computed (a, q) charts with flown survival markers.
- `workflow_figure`: one deck from unit-potential solutions through
  applied voltages to recorded flights.
- `deck_scheme`: an abbreviated deck listing beside the instrument.
- `nb_panels`: the notebooks' instrument intro panel.

## Standalone validation scripts (`tests/validate_*.py`, run directly)
Reproducible evidence for: collisions C1, einzel (planar and r-z), example
rendering, PE surface, quadrupole Q3 and STL einzel. The broader external-reference cross-validation history lives
in the internal validation record and does not ship.
