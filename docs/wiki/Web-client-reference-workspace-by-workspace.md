<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# 13. Web client reference (workspace by workspace)

Every command below is documented from the engine itself: this chapter is generated from the engine's command registry, which holds each command's help and each argument's label, unit and help, and from the web client's layout, which places each command in a workspace and a section. The client shows the same text: a parameter's ? gives its help. The command names (deck.load, fly.run, ...) are the ones the client's buttons carry, and the ones a script, ion-gym run and the MCP server use. The full arguments, with their defaults, ranges and help, are in docs/UI_REFERENCE.md beside this manual.

![web_window](images/web_window.png)

*The web client's window on the shipped einzel lens: the workspaces as tabs across the top in workflow order (keys 1 to 7), the File menu and the run controls (the pipeline, Solve, Fly, Stop) beside them; the selected workspace's sections over its parameter column on the left; the views and results on the right; the status bar along the bottom.*

**Keys.** 1 to 7 open the workspaces, and Left and Right move between their tabs; a workspace's key or tab shows its parameters, restoring a maximized view and unfolding a folded parameter column. In the views: F fits, 0 resets (2-D fit, 3-D iso), M maximizes or restores the focused view, Escape clears a selection and then restores, V and Shift+V step to the next and the previous view (a maximized view: the next is maximized), S and C switch the field's shading and contours, \[ and \] step the selected ion, comma and period step the cut one node (Shift: five), arrows pan a 2-D view and rotate the 3-D view 15° a step about the screen's axes (Shift and arrows pan it). Anywhere: Ctrl/Cmd K the command palette, Ctrl/Cmd O open, Ctrl/Cmd S save, Ctrl/Cmd +, - and 0 the text size.

## I/O (key 1)

Open a shipped example deck, or any file in the allowed folders (Files), or upload your own (a deck .json with its .stl meshes); edit the deck as JSON with its check; save it, or save it to this computer. A loaded deck opens in Drives.

**Examples.**

- **deck.examples** — The shipped example decks, for a front end's I/O workspace: each deck's path, its path inside the examples folder, its name, the first line of its notes, whole (summary; a deck whose notes are one paragraph gives all of it, and a front end shortens it for its layout), its solve coordinates and depth, and coords_label, how they are shown ('r-z', 'x-y' or '3-D', engine.display.coords_label).
- **deck.load** — Open a deck from a JSON file. Arguments: Deck file.

**Files.**

- **files.list** — Every file of a listed kind in the allowed folders (or one of them), one row each: path, name, folder, kind, size in bytes, when it was last written (seconds since the epoch), its label, a chip saying whether it fits the loaded deck (text and tone: ok, info, warn, err or plain), a note, any problem reading it, and its actions (the command that opens it with its arguments, or the reason that command would refuse). Arguments: Kind of file; Folder.
- **files.folders** — The folders a save may be pointed at, for a folder picker: places (the allowed folders, read-only last, each with path, label, note, role, read_only, exists, writable and why), and with a directory, here (that folder: path, label, place, crumbs from the place down, exists, writable, why, note, up and up_why), its folders (name, path, label, opens and open_why, writable, why and note; links followed, dot folders left out, by name), and the files there of the save's endings (for_command: names only, nothing opened), with files_note, empty (the sentence when the folder holds nothing listed), left_out and left_out_text past the listing limit, kinds_text and make_folder_why (why files.make_folder would refuse here, or None). Arguments: Folder; For the save.
- **files.make_folder** — Make one new folder, name, inside directory (an allowed folder or a folder inside one); returns its path, name and directory. Arguments: In folder; New folder name.

**Meshes.**

- **deck.from_meshes** — Make a deck from the staged meshes and load it, as one undoable command; nothing is solved. Arguments: Meshes; Pitch (mm); Deck name; Electrode names; Margin (mm); Solve as.
- **deck.mesh_sizing** — What the staged meshes are and what a deck made from them costs, before anything is made: one row per mesh (electrode label in the order of the sorted names, name, file, faces, extent in mm, its box in the deck's frame), what they span together (units_line: read as millimeters, and that every mesh starts at 0, 0, 0 when it does), the default deck name (deck_name: io.stl_upload.DEFAULT_MESH_DECK_NAME, one generic name, never read from the files) and the deck's frame offset. Arguments: Meshes; Electrode names; Pitch (mm); Margin (mm); Solve as.

**Assembly.**

- **assembly.show** — The open assembly as plain data: its name, file and schema, whether it is edited since it was loaded or saved, its stages in flight order (name, coordinates, gas, pose and exit in words, field state, the cost of solving it, born here), the beam in one line, the seams (each stage's exit, in world coordinates), what Solve all stages would solve and what it costs, what each choice of What flies flies (the whole assembly or the stage being edited alone: births, seams, what is solved first), and the last assembly flight's Handoff (per stage entered, handed on, detected and lost by reason; the seams measured before it; stale once a stage or the beam changes).
- **assembly.select** — Make a stage the live deck: the stage every workspace edits, solves and draws. Arguments: Stage.
- **assembly.solve** — Solve (or load from the cache) and weight the field of each named stage, in flight order; empty: every stage whose field is not current for its geometry and drive. Arguments: Stages.
- **assembly.seams** — Each seam (a stage's exit plane, in world coordinates) measured on the two stages' solved fields (staged_flight.measure_seam): the worst-case \|E\| on the plane over every drive phase, its DC part, the limit, and the verdict (dead, or live: stated, never refused).
- **assembly.save** — Write the assembly document with every stage's current deck inline (the edits made in every workspace) and the beam as edited. Arguments: File; File name.
- **assembly.close** — Close the assembly, leaving a single deck: the stage being edited stays loaded as the deck, with its build.
- **assembly.load** — Open an assembly (an ion_gym.assembly/1 document) from a file or as text, replacing the loaded deck. Arguments: Assembly file; Assembly JSON; Loaded from.

**JSON.**

- **deck.check** — Check a deck given as text or as a file without loading it: does it parse, the refusals deck.load_json would meet, its advisories, what solving it costs (sim_build.sizing_for) and what differs from the loaded deck, each with the line of the text it sits on (None when it names no value of the text). Arguments: Deck JSON; Deck file; Loaded from; Smallest feature (mm).
- **deck.load_json** — Replace the deck with one given as JSON text. Arguments: Deck JSON; Loaded from.

**Deck.**

- **deck.set_info** — Set the deck's name and notes. Arguments: Deck name; Notes.
- **deck.save** — Write the loaded deck (every edit and undo applied) as a deck JSON file. Arguments: File; Deck text; File name.
- **deck.show** — The loaded deck as it is now (every edit and undo applied), as plain data: the whole deck, or one top-level section of it (source, geometry, stations, ...), with its name and coords_label, how its solve coordinates are shown ('r-z', 'x-y' or '3-D', engine.display.coords_label). Arguments: Section.
- **deck.validate** — Check the loaded deck; returns the list of refusals (empty when the deck is valid).
- **deck.advisories** — The loaded deck's advisories (SimSpec.advisories): configurations that are legal but ill-advised, each stating its reason.
- **deck.choices** — The values each dynamic argument may take now (engine.choices): for every source an argument names in its schema (x-choices-from), the names the commands accept, in the deck's own order where it has one.
- **deck.values** — The loaded deck's current value of every argument a setter command takes, read from the place that command writes, in the argument's own unit: what a form for that command starts from. Arguments: Setter; Object name.
- **deck.changes** — What changed in the loaded deck since it was loaded from, or last saved to, a file: as the edit commands that make the change (sections.edit_commands), each with its object and what changed from what, and n_changes, the count of changed values.
- **files.save_name** — The file name a save writes for a name given, before the save: name with the save's ending added when it lacks it (a deck or an assembly .json, a run's trajectory file .traj.npz, run.export's csv .csv and npz .traj.npz, view.capture .png, view.field_export .csv), or the reason the save would refuse it (a name ending in another file kind's ending, or an empty one), in the save's own words. Arguments: For the save; File name; Format; Deck text.

![web_load_json](images/web_load_json.png)

*I/O › JSON: the live deck as editable JSON in the Deck JSON tab, checked as you type; Apply loads the edited text.*

![web_assembly_load](images/web_assembly_load.png)

*I/O › Assembly on the shipped funnel-to-hexapole assembly: its stages, the stage being edited (every workspace edits that stage's deck), the seams and the beam.*

## Drives (key 2)

Every voltage: each electrode's DC, RF groups and DC ladder; the RF groups, the DC ladders and the traveling waves.

**Electrodes.**

- **drive.set_dc** — Set one electrode's DC voltage. Arguments: Electrode; DC voltages (V).
- **electrode.assign** — Set one electrode's drive-group and DC-ladder membership. Arguments: Electrode; RF groups; DC ladder; Ladder number; Leave the DC ladder; Clear the ladder number.

**RF groups.**

- **drive.add_group** — Add an RF drive group, given in its deck form. Arguments: RF group.
- **drive.remove_group** — Remove an RF drive group no electrode belongs to. Arguments: RF group.
- **drive.set_group** — Set one RF drive group's fields. Arguments: Group; Amplitude (0-to-peak) (V); Frequency (Hz); Phase (deg); Offset (V); Waveform; Duty; Table times (us); Table volts (V); Interpolation.
- **drive.set_group_members** — Set an RF drive group's whole membership in one step: afterwards exactly these electrodes belong to it. Arguments: RF group; Members.
- **drive.import_groups** — Replace the loaded deck's RF drive groups and DC ladders with another deck's (io.sim_spec.load_drive_template), leaving geometry, physics, integration and source as they are. Arguments: Deck file.

**DC ladders.**

- **drive.build_dc_ladder** — Make a DC ladder from its electrodes in one step: a new linear ladder (interp 'linear', not uniform) whose members are numbered 1 to N in ladder order, so the first electrode voltage lands on the first member and the last on the last, those between stepped evenly. Arguments: Members; Ladder name; Add by name; Order; First electrode voltage (V); Last electrode voltage (V); Mode; Preview only.
- **drive.remove_dc_group** — Remove a DC ladder no electrode belongs to. Arguments: DC ladder.
- **drive.autonumber_dc** — Number a DC ladder's members 1, 2, ... Arguments: DC ladder; Number by.
- **drive.set_dc_group** — Set one DC ladder's end voltages and mode. Arguments: DC ladder; First electrode voltage (V); Last electrode voltage (V); Mode.
- **drive.set_dc_members** — Set a DC ladder's whole membership and order in one step: afterwards exactly these electrodes belong to it, numbered in the order given (dc_index consecutive from the ladder's current lowest number, 0 for a ladder with none), so v_in lands on the first and v_out on the last. Arguments: DC ladder; Members, in order.

**Traveling waves.**

- **drive.build_tw** — Lay a traveling wave on an ordered list of electrodes in one step (io.sim_spec.build_travelling_wave): n_phases RF groups named \<prefix\>0, \<prefix\>1, ... Arguments: Ladder, in order; Add by name; Phases; Waveform; Electrodes up; Frequency (Hz); Amplitude (0-to-peak) (V); Offset (V); Phase step (deg); Start phase (deg); Group prefix; Replace existing wave; Preview only.
- **drive.reverse_tw** — Reverse a traveling wave's direction of travel (io.sim_spec.reverse_travelling_wave): every phase of the groups whose name starts with the prefix is negated; amplitude, frequency, waveform, duty and offset are untouched. Arguments: Traveling wave.
- **drive.list_tw** — The traveling waves in the loaded deck, read as the core reads them (RF groups named \<prefix\>\<integer\>, two or more per prefix), and kept when they are waves (is_wave: three or more phase groups, or two with a direction of travel).
- **drive.retune_tw** — Retune an existing traveling wave in one step (io.sim_spec.retune_travelling_wave): every value given is written to every phase group of the wave (every RF group whose name starts with the prefix); each group keeps its phase unless phase_step_deg re-steps the ladder or start_phase_deg moves its start. Arguments: Traveling wave; Amplitude (0-to-peak) (V); Frequency (Hz); Waveform; Offset (V); Electrodes up; Phase step (deg); Start phase (deg).

![web_drives_electrodes](images/web_drives_electrodes.png)

*Drives › Electrodes on the shipped ion funnel: every electrode with its DC, the RF groups it belongs to and its DC ladder, in one table.*

![web_drives_rf](images/web_drives_rf.png)

*Drives › RF groups: each group's waveform, amplitude (0 to peak), frequency and phase; an A/B pair, here the funnel's RFA and RFB, sits on adjacent rows.*

![web_drives_dc](images/web_drives_dc.png)

*Drives › DC ladders: a ladder's input and output voltages and its members in order, here the funnel's ladder; the members' DC follows from their numbers.*

## Solve (key 3)

How the field is derived, the declared symmetry and the grid pitch with its cost; solve it for the loaded deck; save, load or open saved fields; the field cache in its own dialog.

**Field method.**

- **geometry.set_field_method** — Set how the field is derived. Arguments: Field method; Field precision.

**Symmetry.**

- **geometry.set_symmetry** — Set the declared symmetry: the coordinates and each axis's plane. Arguments: Coordinates; x; Mirror plane at x (mm); y; Mirror plane at y (mm); z; Mirror plane at z (mm).

**Grid.**

- **geometry.set_pitch** — Set the solve's grid pitch (io.sim_spec.set_pitch): the domain is re-counted in cells at the new pitch, its walls moving outward by less than a cell where the extents do not divide; electrode shapes, voltages, source and gas never move. Arguments: Grid pitch (mm).
- **geometry.sizing** — What solving the loaded deck costs at its own pitch (now) and at a candidate pitch (at), before the pitch is set: the grid, the nodes, the solver, the estimated solve time and the bases' memory (sim_build.sizing_for), the estimator's warnings and notes (information, such as cost advice), and what geometry.set_pitch would move. Arguments: Grid pitch (mm); Smallest feature (mm).

**Saved fields.**

- **field.load** — Reinstate a saved field for the loaded deck (field_io.load_field), so its next build is a cache hit with no re-solve. Arguments: Field file.
- **field.open** — Open a saved field file with its own deck: the deck the file records (field_io.read_spec_from_field) replaces the loaded one, and the file's field is reinstated for it (field_io.load_field), so its next build is a cache hit with no re-solve. Arguments: Field file.
- **field.save** — Save the loaded deck's solved field from the cache (never a re-solve) with its deck JSON beside it (field_io.save_field); the file names are the engine's (\<deck\>\_\_\<key8\>.field.npz and .spec.json). Arguments: Label; Folder; Send to this computer.
- **field.relabel** — Relabel a saved field in the local registry (field_io.set_label; never rewrites the field file). Arguments: Field file; Label; Folder.
- **field.solve** — Solve (or load from cache) and weight the field for the loaded deck. Arguments: Seed; Solve again; For a new flight.
- **field.list** — The saved field files (field_io.scan_fields): path, label, deck name, key, whether each matches the loaded deck's geometry, and any problem reading it (an unreadable file is a row, not a drop). Arguments: Folder.

**In the field cache dialog.**

- **cache.list** — The disk cache's entries (fa_cache.entries), one row each with what a cache listing shows: key; deck (the deck that solved it) and produced_by (every deck that used it); shape (grid nodes per axis of one stored array), pitch_mm and n_electrodes (null when the entry does not record them); bytes; arrays (count); created and modified (ISO 8601 with the UTC offset; modified moves on every reuse) and mtime (seconds); the descriptor; and any problem reading it.
- **cache.export** — Export one cache entry as a portable field bundle plus the deck JSON that produced it (field_io.export_field_bundle). Arguments: Cache entry; Export folder.
- **cache.remove** — Remove the cache entries named, as a job; each one's next build re-solves. Arguments: Cache entries.
- **cache.clear** — Purge the whole solved-field cache, as a job: every disk entry AND every in-process basis cache (planar, r-z, STL, 3-D compose gradients); the next solve recomputes.

![web_solve_grid](images/web_solve_grid.png)

*Solve › Grid on the einzel lens, with a candidate pitch of 0.05 mm typed over the deck's 0.1 mm and not applied: beside the field, the grid at the deck's pitch; under the form, what solving at the candidate would cost (the grid and its nodes, the solver, the time estimated from this machine's past solves, the memory of the bases) before Apply. The field cache opens in its own dialog.*

## Ions (key 4)

The ion source: how many ions, where they are born, their energies and masses, and the run seed.

**Source.**

- **source.set** — Set ion-source fields. Arguments: Num Ions; Distribution; Center x (mm); Center y (mm); Center z (mm); Radius (mm); Axis; Box size (mm); FWHM (mm); Truncate at (mm); Lowest energy (eV); Highest energy (eV); Temperature (K); Direction; Masses (Da); Charge (e).

**Beam.** Shown while an assembly is loaded.

- **assembly.beam** — The open assembly's beam: its kind (from_stage: born by flying a stage's own source; declared: a packet stamped with the declaration it was generated from; literal: rows with no stamp; single: one ion), a chip and a status line saying so, the ion count, the mass and charge, the run seed a declaration draws with and where it comes from, the declaration as the form shows it (when stamped), and the tables the form needs (formats, scalars with labels and units, distributions and their parameters, plane fields, the Twiss units, the curvature above which a fitted ellipse is approximate).
- **assembly.beam_check** — Check a declaration without writing anything: each refusal by its field in beam_spec's words (n, a format, the axis, a plane's field, a scalar or one of its parameters, the seed, the mass), emittance, beta and alpha per plane that passes (beam_spec.envelope_to_twiss, with TWISS_UNITS), describe()'s lines, and a status line. Arguments: Ions; Position; Velocity; Axis; Direction of travel; Scalars; Planes; Seed.
- **assembly.beam_fit** — Fit a beam envelope to the packet's rows (beam_spec.derive_declaration) and return it as the form shows it, with each plane's curvature (beam_spec.curvature_frac: 0 when the rows are an ellipse, toward 1 for a curved filament) and its text, the worst, the threshold above which the fit describes the packet only approximately (FIT_CURVATURE_WARN) and that warning. Arguments: Axis.
- **assembly.set_beam** — Regenerate the assembly's packet from a declaration (beam_spec.generate_packet, at the assembly's beam.mz) and stamp it with the declaration (beam.source); one undoable command. Arguments: Ions; Position; Velocity; Axis; Direction of travel; Scalars; Planes; Seed.
- **assembly.beam_phase** — The packet's phase space per transverse plane (viz.beam_phase): each ion's position against its angle to the direction of travel, with the ellipse of a declared envelope (beam_spec.envelope_ellipse, two sigma) over it: the form's declaration when given, else the packet's stamp, else none. Arguments: Declaration; Fitted; Color scheme.

**Run seed.**

- **source.set_seed** — Set the run seed: a number fixes every run (bit-identical reruns); null draws a fresh seed for every run (random mode). Arguments: Seed.

## Physics (key 5)

The background gas, the integration settings and the bounding planes that shape a flight.

**Gas.**

- **gas.set** — Set the background gas. Arguments: Gas on; Gas; Temperature (K); Pressure (Torr); Cross section (m^2); Cross-section model; Collision model; Gas molecule diameter (nm).
- **physics.cross_sections** — The hard-sphere cross section each of the deck's masses flies, at the deck's charge, from the pieces physics.ccs.ion_sigma_m2 is made of (the CCS fit, its domain, the fixed value), read from the deck alone: nothing is solved or flown. Arguments: Name species by.

**Integration.**

- **integration.set** — Set integration fields. Arguments: Time step (ns); Longest flight (us); Record every; Points per ion; Extra channels.
- **physics.dt_limits** — The clocks that bound the deck's integration time step (physics.step_limits.dt_limits, the numbers behind the step advisories), read from the deck alone: nothing is solved or flown. Arguments: Name species by.

**Bounds.**

- **bounds.set** — Set the bounding planes. Arguments: Plane at x min; x min (mm); Plane at x max; x max (mm); Plane at y min; y min (mm); Plane at y max; y max (mm); Plane at z min; z min (mm); Plane at z max; z max (mm).

![web_physics_gas](images/web_physics_gas.png)

*Physics › Gas: the collision model, the gas, its pressure and temperature (the funnel's N2 at 2.5 Torr, hard-sphere), with the cross section flown for each species read out under the form.*

## Fly (key 6)

Fly the ions, the stations that record them, and the stored runs.

**Flight.**

- **fly.run** — Fly the loaded deck's ions. Arguments: Seed; Ions to fly; Run name; Workers; Keep trajectories; Report every; Clear stored runs.
- **assembly.fly** — Fly the assembly's beam through every stage (staged_flight. Arguments: Seed.

**Stations.**

- **station.set** — Add a station, or replace the one with the same name: a plane at axis = pos_mm, with an optional window over the other two axes. Arguments: Name; Kind; Axis; Position (mm); On hit; Window (mm).
- **station.remove** — Remove a station by name. Arguments: Station.

**Stored runs.**

- **run.select** — Make a stored run the active one. Arguments: Run.
- **run.save** — Save a run's trajectories as a trajectory file (the active run when name is empty); returns the path written, the run and n_bytes (the file's size on disk; written lists it). Arguments: Run; Label; File; Number type; Send to this computer; File name.
- **run.export** — A run as a file: kind 'csv' (one row per recorded step, full float64, with the ion index and fate) or 'npz' (the trajectory file, exactly what run.save writes). Arguments: Format; Run; File; Number type; File name.
- **run.load** — Load a trajectory file as a stored run and make it active. Arguments: Run file; Run name.
- **run.clear** — Drop every stored run (and its trajectories' memory).

![web_fly_stations](images/web_fly_stations.png)

*Fly › Stations on the einzel lens: the deck's stations in one table, one row each on two lines (name, kind, what a hit does and the remove button; then the plane as axis and position, and the window on each of the other two axes, in mm), here the einzel's pass-through detector at x = 219 mm with a window of -15 to 15 mm in y and in z.*

![web_fly_runs](images/web_fly_runs.png)

*Fly › Stored runs: every flight is kept as a run; the active one is what the views and the analyses read.*

![web_assembly_handoff](images/web_assembly_handoff.png)

*After Fly with the funnel-to-hexapole assembly loaded: the Handoff tab counts, stage by stage, the ions that entered, were handed on, were detected or were lost, and why.*

## Analyze (key 7)

Statistics, plots, impact maps and thermal assessments of the stored runs; the potential-energy surface of the solved field.

**Plot.**

- **analysis.plot** — Plot channel y against x, or a histogram of x, for a stored run (the active run when name is empty). Arguments: x; y; Data; Color by; Bins; Mass; Color scheme; Opacity; Draw as; Name species by; Run.

**Stats.**

- **analysis.stats** — Ensemble statistics of the last flight (physics.stats.ensemble_stats): the pooled statistics and one set per mass (empty when the deck declares one mass or none). Arguments: Transmitted fate; Name species by.

**Thermal.**

- **analysis.thermal** — Two-estimator temperature assessment of a stored run (the active run when name is empty), traj_stats.thermal_assessment. Arguments: Mass; Tail-fit from; Bins; Name species by; Color scheme; Run.

**Hotspots.**

- **analysis.hotspots** — Hot-spot map of a stored run (the active run when name is empty): each spatial cell is the MAXIMUM recorded kinetic energy it hosted (a lone hot sample cannot hide under cold ones); a cell at or above the floor (threshold_ev; empty: the default of the deck the run flew, traj_stats.default_hot_threshold, which refuses a vacuum deck) is hot. Arguments: Plane; Ions; Mass; Name species by; Cell size (mm); Hot above (eV); Run; Radial; Capture.

**Impact.**

- **analysis.impact** — Arrivals of a stored run (the active run when name is empty) at the deck's stations and enabled boundary faces (physics.stations .impact_hits: one crossing convention with the statistics). Arguments: Surface; Plane; Histogram of; Point color; Bar color; Name species by; Color scheme; Draw the figure; Run.

**PE surface.**

- **physics.pe_surface** — The potential-energy sheet an ion of one of the deck's masses sees on one plane of the solved field (through the core, viz.pe_view). Arguments: Species; Component; Plane; Cut; Cut at (mm); Electrodes; Trust radius; Lab time (us); Drape the run's paths; Drape scope; Run; Color scheme; Export CSV.

![web_analyze_plot](images/web_analyze_plot.png)

*Analyze › Plot: any recorded or derived channel against another, or a histogram, for the active run; Plot fills the Plot tab. Here the shipped Orbitrap (r-z, quadro-logarithmic) after a flight of its one m/z 500 ion: the time t across and x, the deck's trap axis, up, so the plot shows the ion's oscillation along the axis over the 50 µs flight.*

![web_analyze_impact](images/web_analyze_impact.png)

*Analyze › Impact: where the run's ions crossed a surface (a station or a boundary face) and the histogram of their arrival times or positions. Here the shipped RF Drift Cell (r-z, 3.5 Torr helium) after a flight of 1000 ions of its one species (the deck flies 100; Num Ions in Ions › Source was set to 1000 before the flight), at the deck's pass-through detector station (x = 77.25 mm, a window of -2.5 to 2.5 mm in y and in z), the crossings drawn in the yz plane and the histogram of their arrival times.*

![web_analyze_pe](images/web_analyze_pe.png)

*Analyze › PE surface: the effective potential-energy surface of the funnel's solved field for one of its three species (DC plus the pseudopotential of the RF), as a map and a landscape, each of which can be maximized.*

## Outside the workspaces

**Top bar.** Undo and Redo, and in the File menu Revert to the launch deck:

- **session.undo** — Restore the deck as it was before the last deck edit.
- **session.redo** — Re-apply the deck edit the last undo took back.
- **session.revert_launch** — Return to the deck the session started with, as it was then (a later save over its file does not change it), and drop every stored run, which Undo does not bring back (the deck itself can be undone). Arguments: Launch deck JSON; Loaded from.
- **session.about** — What the About window shows: ion_gym's name and one-line description, the version line as the diagnostics report gives it, the copyright, acknowledgment and license texts, and the documents it opens (the full license text, the third-party notices and the two license files they point to), each with its file's path, lines and size, or why it is missing. Arguments: Document.

**Views and results.** The right-hand pane's tabs, in order: View, Deck JSON, Plot, Stats, Thermal, Hotspots, Impact, PE surface, Handoff, Beam, Result. View, Plot and Stats are always shown; a result tab is shown in the workspace that runs its command, and anywhere once it holds a result. The views draw what these queries return:

- **view.capture** — A picture of the loaded deck's views, for reports and MCP: the solved electrodes (the session's build of the deck as it stands) and a stored run's ion paths, drawn by the core's static renderer (viz_core.scene_from_simspec and render_mpl) and written as a PNG. Arguments: Views; Section cuts (mm); Paths; Field layer; Run; File; Resolution; Plot palette; Path palette; Text scale; Theme; Draw; Colors; Opacity; Lines; Radial; Show; Name species by; Electrode neutral; Picked colors; Electrode colors.
- **view.density** — Where a stored run's ions spent their time (the active run when name is empty), binned into the cells of each 2-D view the deck draws, for the viewport to draw in place of the paths. Arguments: Run; Species; Cell size; Color scheme; Name species by; Radial; Show.
- **view.field** — The solved field as a layer of the views, shaded and contoured. Arguments: Quantity; Drive; Range; Contour lines; Section cuts (mm); Views; Radial; Show; Export cuts (CSV).
- **view.field_export** — The node values of every cut the field layer draws, written as a CSV file: the file view.field returns as bytes with csv (the same nodes at full precision, the deck, field key, quantity and drive in its '#' lines), for a caller that takes no download (MCP). Arguments: Quantity; Drive; Range; Section cuts (mm); Views; Radial; Show; File.
- **view.ion** — One ion of a stored run, for the card shown when its path is picked. Arguments: Ion; Run; Radial; Show; Name species by.
- **view.mesh_preview** — What the View draws of the staged meshes before anything is loaded, in view.scene's shapes, so the viewport draws it as a deck. Arguments: Meshes; Electrode names; Pitch (mm); Margin (mm); Solve as; Show; Surface triangles.
- **view.paths** — A stored run's ion paths for the viewport (the active run when name is empty). Arguments: Run; Color by; Channel; Color; Palette slot; Color scheme; Name species by; Most points; Most paths; Live flight; Ions held; Ends only; Radial; Show.
- **view.pe_drape_color** — The one color the PE surface's draped paths take on the Map and the Landscape (the result's Paths menu), and what it reads like there: the color in every theme mode (the text ink; the draped mass's path color, as the views color it by mass, from the run and the path palette; a slot of the path palette; or a custom color drawn as given in every theme), the halo under it (on or off), and its contrast against the sheet drawn in each mode (the topo look, or the viewer's Magnitude scale) on the Map and on the Landscape at each opacity step, bare and with the halo, with the menu's note per mode and step and a warning under 3:1 (drape_statement). Arguments: Color; Slot; Custom color; Halo; Species; Run; Color scheme; Magnitude scale; PE surface look.
- **view.probe** — The solved field at one point of a 2-D view (a click in the view), and what lies there. Arguments: View; Horizontal (mm); Vertical (mm); Quantity; Drive; Section cuts (mm); Radial; Show.
- **view.scene** — What the viewport draws for the loaded deck. Arguments: Views; Electrodes from; Section cuts (mm); End-on view; Geometry held; Surface triangles; 3-D cut; Opening; Radial; Show; Electrode neutral; Picked colors; Path palette; Electrode colors.

![web_view_3d](images/web_view_3d.png)

*A 3-D deck after a flight (the shipped quadrupole of STL rods): the views show the principal sections and the 3-D view, each of which can be maximized (M) and fitted (F).*

**Status bar, History and Activity.** The status bar names the last command and its outcome, opens the Activity panel (every log line of the session, with Copy diagnostics) and the deck's advisories, and History: the session as the script of recorded commands. The Advisories and History panels each have Copy all in their header and a copy button on each line (History copies the commands as sent). In History, a path in a folder the server knows reads from that folder's name, as I/O › Files names it (examples/einzel_round_r-z.json); the line's tooltip and its copy keep the full path. The Activity panel's header carries:

- **session.set_options** — Set the session's settings: the build log (quiet or verbose), the memory log (off or on) and the record RAM budget (GB). Arguments: Build log; Memory log; Record RAM budget (GB).
- **session.diagnostics** — The session's diagnostics report, to read and to copy into a bug report: versions, the deck and its file, coordinates, pipeline states and reasons, the field key, the settings, memory, the recent failures with their type and short traceback, the last log lines and the last History steps. Arguments: Client lines.

![web_history](images/web_history.png)

*The History panel (status bar): the session as the script of its recorded commands, one per line, which ion-gym run replays.*

**File menu.** Open (I/O › Files), upload a deck with its meshes, save the deck or save it to this computer, save the solved field, save or export a run, save an assembly to this computer, revert to the launch deck; each item says why when it is off.

![web_file_menu](images/web_file_menu.png)

*The File menu: open, upload, save the deck or save it to this computer, save the solved field, save or export a run, save an assembly to this computer, and revert to the launch deck. Each item says why when it is off.*

**Command palette.** Ctrl/Cmd K finds any workspace or command by name or summary, but the commands the View sends (view.\*). Choosing a command goes to the section whose own control sends it and focuses that control, its row naming the place; a command no section has a control of opens its form. Commands no panel opens: drive.add_dc_group.

![web_palette](images/web_palette.png)

*The command palette (Ctrl/Cmd K): every workspace and every engine command but the View's own, found by name or summary; a command's row names the section whose control it goes to.*

**Preferences** (the ion_gym menu): Appearance (theme, palettes, text size, and plot and view text size), Views, Numbers (precision, and naming species by mass or m/z) and General. Preferences are kept in the browser; they change how values are shown, never the deck. **About ion_gym** (the ion_gym menu, and the foot of Preferences' sections): the version line, which Copy diagnostics carries too, the copyright, the acknowledgment and the license, with the full license text and the third-party notices a click away.

## A deck from meshes (I/O › Meshes)

I/O › Meshes makes a deck from bare .stl files, one per electrode, with no deck file. Nothing is assumed about the meshes: the section shows what the files say (their names, faces and extents) and what the engine measures from them, and the pitch has no default.

- **Drop the files** (or Choose files…). Each is read as an STL, in millimeters, in the frame it was exported in. A file that does not read is struck through with the reason; its × removes it. The units line gives the meshes' span together, and a span below 1 mm or above 2 m is warned about.
- **Look before anything is loaded.** The View draws the meshes as their files give them, stamped SCHEMATIC, one color per mesh in the order of their sorted names; the loaded deck is unchanged. The views take z as the axial coordinate, as on every 3-D deck: export the meshes with their axis along z.
- **Set a pitch.** The cost appears for the pitch you type: the domain, the grid, the memory and the estimated solve time, given as a range when it scales far from this machine's earlier solves. Show › Raster at the pitch then draws the meshes as the solver will see them, stamped PREVIEW.

![web_load_meshes](images/web_load_meshes.png)

*I/O › Meshes with the four .STL files of examples/quad_assembly dropped and a pitch of 0.5 mm typed: the table as the files read, the units line, the cost of a solve at that pitch, and the View's preview of the meshes as their files give them (stamped SCHEMATIC). Nothing is loaded until Make the deck.*

- **Choose Solve as.** Full 3-D solves the meshes as they are. 2-D works in the x–y plane: each mesh is cut across z at its own centroid, and that section is solved as unchanging along z.
- **Make the deck** (deck.from_meshes, one undoable command): one electrode per mesh, at 0 V, in the order of the sorted names, and nothing solved; the ion source is not set: meshes say nothing about where ions are born, and nothing places a source for them. Fly waits, with that reason, until the source is set in Ions › Source (or with source.set): its fields hold placeholder values, and Apply sets the source as shown, or with any change made. The client moves to Drives › Electrodes, where the drives are set as on any deck. Overlapping metal is refused, with the meshes by name and where they overlap.
- **Save it.** File › Save deck… writes the deck and, beside it, its meshes, so the folder holds the whole deck. On the machine that made it, the deck file alone also reloads: the meshes are found by their content.

## Worked examples

Each figure below is a real flight of a shipped example deck (I/O › Examples), driven through the web client by the capture pipeline: nothing is mocked, and the set is regenerated after any change to the client.

### Kingdon Trap (examples/kingdon_trap_rz.json)

![web_example_kingdon_orbits](images/web_example_kingdon_orbits.png)

*Kingdon Trap after a flight: the field has no radial minimum, so the ions are held by angular momentum, orbiting the charged central rod inside the grounded can (the deck's notes: r stays within 8.4 to 10.1 mm over the 400 µs flight).*

![web_example_kingdon_radius](images/web_example_kingdon_radius.png)

*Kingdon Trap: Analyze › Plot with Data hist_traj and x the radius: a histogram over every recorded sample, so each radius counts by the time the ions spend there.*

### Quadrupole (2D, analytic) (examples/quadrupole_analytic_rods_2d.json)

![web_example_quad_paths](images/web_example_quad_paths.png)

*Quadrupole (2D, analytic) after a flight: m/z 100 (q = 0.40, stable) and m/z 30 (q = 1.33, unstable) flown together and colored by mass; the stable mass stays bounded while the unstable one grows and strikes a rod or the ejection window, the Mathieu stability demonstration in one flight.*

![web_example_quad_hist_x](images/web_example_quad_hist_x.png)

*Quadrupole (2D, analytic): Analyze › Plot with Data hist_traj and x the x coordinate: every recorded sample counts, so the histogram shows where the ions dwell across the gap between the rods.*

![web_example_quad_field](images/web_example_quad_field.png)

*Quadrupole (2D, analytic): the same flight with the view's Shading and Contours both on (S and C), the field drawn under the paths with its contour lines.*

### Reflectron TOF (oa) (examples/reflectron_tof_oa_with_detector.json)

![web_example_reflectron_paths](images/web_example_reflectron_paths.png)

*Reflectron TOF (oa) after a flight: orthogonal acceleration out of the source, the field-free flight tube, the gridded mirror's turnaround and the return to the detector plate beside the source, for m/z 100 and 500, 1000 ions each (2000 in all: the deck flies 24 each, and Num Ions in Ions › Source was set to 1000 before the flight).*

![web_example_reflectron_impact](images/web_example_reflectron_impact.png)

*Reflectron TOF (oa), 1000 ions of each of m/z 100 and 500 (2000 in all): Analyze › Impact at the deck's detector station above the plate (y = 33.5 mm, windowed to x = 21 to 35 mm), drawn in the xy plane; the histogram of arrival times is the mass spectrum, two masses and two peaks. The deck's notes say its resolution is not converged: the flight times hold, the peak widths do not.*

### Orbitrap (r-z, quadro-logarithmic) (examples/orbitrap_rz.json)

![web_example_orbitrap_views](images/web_example_orbitrap_views.png)

*Orbitrap (r-z, quadro-logarithmic) after a flight: one m/z 500 ion born on the populated orbit. The kernel carries the full 3-D motion of an r-z deck, so the ion orbits the spindle while it oscillates along the axis; the views include the 3-D view, which turns with the mouse.*
