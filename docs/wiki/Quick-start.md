<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# 2. Quick start

## 2.1 Installation

The toolkit installs as a Python package, in an environment of its own (the README walks through each step). Install Miniconda (https://docs.anaconda.com/miniconda/), put the repository in ~/ion_gym (C:\ion_gym on Windows, and cd C:\ion_gym below), outside any synced folder such as OneDrive or iCloud Drive, and type these lines in a terminal (on Windows, the Anaconda Prompt), one at a time. requirements.txt installs the toolkit with its web client, notebooks and test gates (the extras all and web); the last line starts the application.

    conda create -n ion_gym python=3.12 -y
    conda activate ion_gym
    cd ~/ion_gym
    python -m pip install -r requirements.txt
    ion-gym ui

The MCP server (ion-gym mcp) is one more extra: python -m pip install -e ".\[all,web,mcp\]" installs everything with it, and docs/ADVANCED_SETUP.md lists every extra and the other ways to install. Each later time, activate the environment, change to the folder and run ion-gym ui. The first run after installation is slower than every later one: the physics kernels compile on first use and are cached to disk, and field solves are banked so a repeated build is a cache hit. Nothing needs to be configured. The one thing written outside the repository is the solved-field cache, in ~/.ion_gym_cache by default; set the ION_GYM_CACHE environment variable to move it.

A minimal session loads a specification, builds the field, and flies ions:

    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.physics.sim_build import build_run
     
    spec = SimSpec.from_json('examples/einzel_round_r-z.json')
    model, fly, col_names, births = build_run(spec, verbose=True)
     
    traj, summary = fly(0)          # fly ion 0
    print(col_names)                # what the columns of traj mean
    print(summary['tof'], summary['kind'])

Load specifications by **path**, not by pasting their text. A specification loaded from a path records where it came from, so relative resources — an STL directory, a births file — resolve against the specification rather than against your current working directory. This is what makes a specification plus its resources portable.

The returned fly is a function: calling fly(i) flies ion i and returns its trajectory array and a summary dictionary. Building the model and flying ions are separate steps because the field is expensive and the flight is cheap; one solved field serves any number of ions. In the summary, tof is when the flight ended and kind is the numeric fate code saying how — section 9 lists the vocabulary (for this deck every ion ends on the declared bounding plane, kind 3).

## 2.2 Viewing the trajectories

A raw trajectory array is rarely what you want to look at as a table. However, to view the flight, hand the flown paths back to the framework's own renderer — the same path every figure in this manual took:

    from ion_gym.viz.viz_core import scene_from_simspec, report
     
    trajs, fates = [], []
    for i in range(len(births)):
        tr, summ = fly(i)
        if tr is not None and len(tr):
            trajs.append(tr)
            fates.append(str(summ.get('kind', '')))
     
    sc = scene_from_simspec(spec, model, field='phi',
                            trajs=trajs, fates=fates)
    report([sc], 'outputs/einzel_quickstart', name='einzel quickstart')

The report draws the electrodes as solved, the equipotentials of the field the ions actually flew through, and every path colored by how its flight ended — and for a three-dimensional model it does so in each principal plane, because a single projection of a 3-D instrument hides exactly the off-axis behavior you are usually looking for.

## 2.3 The same flight in the application — a worked example

The web client runs the identical loop with buttons instead of code. Start it with ion-gym ui (it needs the web extra of section 2.1); it opens in your browser, and the URL it prints reattaches to the same session if the page is closed. This walk uses the same shipped deck the script above loads, the einzel lens, and its figures are real captures of the client on that deck.

The window has three regions. Across the top: the ion_gym menu (the “ig” badge: the command palette, Help, About ion_gym, Preferences, Activity, Copy diagnostics and Quit), the loaded deck's name and coordinates, the File menu, Undo and Redo, the pipeline chips that say which stage of the solve is fresh, and the run controls — Solve, Fly, Stop and the running job's progress; under them, the seven workspaces as tabs in workflow order, I/O, Drives, Solve, Ions, Physics, Fly and Analyze, opened by the keys 1 to 7. On the left, the selected workspace's sections as tabs over its parameter column; every parameter carries the engine's label and unit, and its ? gives the engine's help and what changing it costs. On the right, the View tab first, then the results, one tab each (Plot, Stats, Thermal, Hotspots, Impact, PE surface); running an analysis opens its tab. The status bar runs along the bottom: the last command and its outcome, the latest log line (it opens the Activity panel with every line of the session), the deck's advisories, and History, the session as a replayable script. A command the engine refuses says why, in the engine's words. Ctrl/Cmd K opens the command palette, which finds any command or workspace.

With no deck named on the command line (ion-gym ui --deck path/to/spec.json loads one at start), the client opens on I/O with no deck. A deck whose time step is coarser than its gas and drives call for says so in Physics › Integration, which reads out the clocks that bound the step and recommends one that clears them. The Ion Funnel (r-z) example is such a deck: it shows the full chain of RF confinement, a DC ladder and hard-sphere collisions in 2.5 Torr N₂, but its shipped 2 ns step is over the hard-sphere limit, about 0.27 ns, at that pressure. Use the recommended step, at a correspondingly longer run, before quoting numbers from the funnel.

**Step 1 — load the deck.** Open I/O (key 1) and its Examples section, and select the einzel lens in the list (Find filters it by name or description). Its ? shows the deck's coordinates, its file and what solving it costs, before you load it; Load, a double-click or Enter opens it, and the client moves on to Drives.

![web_load_examples](images/web_load_examples.png)

*Step 1 -- I/O › Examples lists the shipped decks, each with its one-line description. Selecting one and opening its ? shows its coordinates, file and what solving it costs before you load it; Load (or a double-click, or Enter) opens it. Here the shipped einzel lens is selected and not yet loaded.*

**Step 2 — check the ion source.** Ions › Source shows what the deck declares: 12 ions born on a disc of 3 mm radius, 100 eV along +x, at mass 120 Da and charge 1. The Species table holds one mass per row, in daltons, with the *m/z* the engine derives beside it; the charge state, a signed integer, applies to every mass. Add a species flies a second mass, and the total flown is Num Ions times the number of masses, read out under Num Ions. Simple shows these main settings; Advanced shows every field of the source.

![web_ions_source](images/web_ions_source.png)

*Step 2 -- Ions › Source, Simple, on the einzel lens: one row per mass in the Species table (in daltons, with the m/z the engine derives beside it), the charge that applies to every mass, how many ions fly per mass, the energy and the start position. Advanced shows every field.*

**Step 3 — check the flight conditions.** Physics › Integration carries the deck's integration settings: a 2 ns time step and a 60 µs longest flight, with the clocks that bound the time step read out under the form. Physics › Gas shows collisions off (vacuum) for this deck. What these forms show is what the integrator receives.

![web_physics_integration](images/web_physics_integration.png)

*Step 3 -- Physics › Integration: the time step, the longest flight and the recording, as the integrator receives them. Under the form, the readout of the clocks that bound the time step: this DC lens in vacuum has none (no RF drive, no gas), and it says so; a deck with RF or gas lists each clock.*

**Step 4 — press Fly**. Fly, at the top right, solves the field first when the deck needs it (a few seconds for this geometry; the pipeline chips track each stage, and the job's progress shows beside Stop), then flies the ions, and the paths draw over the solved electrodes in the View tab. Solve alone runs only the field stages; Stop ends a running job. The views are the deck's sections, as the engine derives them from its coordinates; a 3-D deck also has a 3-D view you can orbit, and M maximizes the focused view.

![web_fly_paths](images/web_fly_paths.png)

*Step 4 -- Fly: the field is solved first when the deck needs it (the pipeline chips track each stage), the ions fly as a job with its progress beside Stop, and the paths draw over the solved electrodes in the View tab.*

**Step 5 — show the field.** The view's Show group switches the field's Shading and Contours (S and C while the view has the focus); the Field button beside them chooses the quantity drawn and its color scale. With Contours on, the lines are the equipotentials the ions flew through, each colored by its potential. For this DC lens the potential energy of an ion is its charge times the potential, so the lines show the three-tube focusing structure directly. The figure for this step turns Shading off so the lines and the paths stay readable.

![web_view_contours](images/web_view_contours.png)

*Step 5 -- the potential the ions flew through: the view's Show menu, with Shading off and Contours on (S and C while the view has the focus), so the equipotential lines of the three tubes and the paths stay readable.*

**Step 6 — read the result**. After every flight the Stats tab fills itself: the transmission, the time of flight, the resolving power and the final radius, the statistics by mass, and where the ions ended (the fates of section 9), or a row per station when the deck declares stations. The status bar names the last command and its outcome, and History lists the session as a replayable script. For this deck expect all 12 ions to complete, every one ending on the bounding plane past the lens (the beam is focused through and exits the domain), with a median time of flight near 19 µs. Analyze › Plot plots any recorded channel against any other for the same run (press Plot after choosing).

![web_stats](images/web_stats.png)

*Step 6 -- the result: after every flight the Stats tab fills itself with the run's statistics, here with a row for the einzel's detector station, and the status bar names the last command and its outcome.*
