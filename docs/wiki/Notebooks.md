<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# Notebooks

The teaching series (00 to 12) builds from the Laplace equation to a multi-stage instrument. The V series checks the physics against known answers.

## Validation at a glance

One row per validation notebook. The headline lines are the notebook's own printed output, and the figure under each notebook below is one of its own, from the same executed run; the run time is that run's, on the machine that built these pages, with the field cache warm.

| Notebook | What it checks | Run time | Headline (printed by the notebook) |
|---|---|---:|---|
| [`V01_fields_vs_laplace`](#v01--the-field-solver-against-closed-form-laplace-solutions) | V01 · The field solver against closed-form Laplace solutions | 1.3 s | PASS — linear field exact to rounding (direct solve)<br>PASS — the plain gradient halves the face field and a surface-born ion arrives short by q dV/(2N); electrode-aware is exact |
| [`V02_mathieu_stability`](#v02--mathieu-stability--secular-frequencies) | V02 · Mathieu stability & secular frequencies | 3.3 s | all 11 points measured; worst \|rel\| = 0.0066 (Gate 1: < 0.02) |
| [`V03_pseudopotential_vs_rf`](#v03--pseudopotential-vs-direct-rf) | V03 · Pseudopotential vs direct RF | 1 s | PASS — A: direct integration matches exact Floquet theory to <2% across the full stable range<br>PASS — B: Dehmelt <3% inside its declared q<~0.4 domain; departure monotone, +5%@q~0.53, +20%@q~0.84 |
| [`V04_time_of_flight`](#v04--time-of-flight) | V04 · Time of flight | 3.1 s | PASS — B: sqrt(m) law holds to 2.2e-15 (machine level)<br>PASS — D: the time-focused mirror nulls dT/dK to first order in-window; the hard mirror does not |
| [`V05_thermalization`](#v05--thermalization-against-maxwell-boltzmann--three-flight-paths) | V05 · Thermalization against Maxwell-Boltzmann — three flight paths | 1 s | measured temperature T_meas = 300.6 K (+0.2% vs bath)<br>PASS — every axis, vz included, HEATS to the bath from a 30 K start |
| [`V06_transport_einstein`](#v06--transport-and-the-einstein-relation) | V06 · Transport and the Einstein relation | 4.7 s | Einstein ratio (D/K)/(kT_meas/q) = 1.010<br>PASS — in a DC field SDS gives the mobility it was given and agrees with HS at 1 and 2 Torr |
| [`V07_sds_vs_hs_rf`](#v07--sds-against-hard-sphere-collisions-in-an-rf-device) | V07 · SDS against hard-sphere collisions in an RF device | 23.5 s | 12 agree, 3 depart, 5 untested; gamma/Omega of the departures: 0.493, 0.0616, 0.493<br>6 of 16 points depart: m/z 1424 at 0.5 Torr, m/z 116 at 0.5 Torr, m/z 116 at 1 Torr, m/z 616 at 2.5 Torr, m/z 116 at 2.5 Torr, m/z 116 at 4 Torr |
| [`V08_sds_pressure_range`](#v08--sds-transport-from-1-torr-to-atmospheric-pressure) | V08 · SDS transport from 1 Torr to atmospheric pressure | 2.2 s | PASS - flown mobility follows the model's K at every pressure, and the recovered K0 is constant from 1 to 760 Torr<br>PASS - in a static field the three routes fly the model's K and close the Einstein relation, and agree with each other within the scatter<br>PASS - every route takes the one SDS step, the routes agree, and the step meets the exact answer to second order |

## Every notebook

### 00 — The Laplace equation: why every instrument in this series starts with it, and how a computer actually solves it

`notebooks/00_laplace_numerics.ipynb`

Every notebook after this one does the same first step: *solve the field*. Before trusting that step, you should know what equation is being solved, why it is the right equation, and what the computer is actually doing while you wait. This notebook builds all three, from Coulomb's law to a working solver you write …

### 01 — The einzel lens: solve, fly, and tune

`notebooks/01_einzel_lens.ipynb`

**Purpose.** Walk the `ion_gym` code path module by module, outside the GUI, on the simplest shipped device: the round einzel lens (r-z, native primitives, no external simulator). Each stage is a separate, plain code block, deliberately kept independent so an optimization loop (CMA-ES or otherwise) can later call the …

### 02 — The RF quadrupole: oscillations, mass filtering, and the Mathieu diagram

`notebooks/02_quadrupole.ipynb`

**Purpose.** The einzel notebook was electrostatics: solve once, fly. This one adds **time**: a radio-frequency drive that confines ions with a field that has no static minimum at all. We look at the CAD meshes in 3-D, fly ions released *off-axis* so their oscillations show, watch two masses meet opposite fates in the …

### 03 — The ion funnel: moving ions through a gas

`notebooks/03_ion_funnel.ipynb`

* The funnel geometry: a stack of rings whose apertures shrink, driven by RF on alternating rings and a DC ladder along the stack. * Why the RF confines rather than ejects — the pseudopotential wall, seen in the solved field. * **Integration time versus record time**: `dt_ns` sets the physics, `rec_every` sets only …

### 04 — Field export: any device, one drive cycle

`notebooks/04_field_export.ipynb`

* Loading a geometry from JSON and reading its electrodes and groups. * Declaring **per-electrode voltages** and **per-group frequencies** interactively — nothing is inherited silently from the file. * Choosing **solver parameters**: the field method (electrode-aware vs plain gradient) and the working precision …

### 05 — Trajectory files: save once, analyze anywhere

`notebooks/05_trajectory_files.ipynb`

* **Where these files live** and what is inside one. * Loading a run back and plotting the paths — without re-flying anything. * **Kinetic energy along each axis** ($x$, $y$, $z$) — derived exactly from the stored channels, which answers a natural worry: only the *net* KE is stored as a channel, but the full velocity …

### 06 — Why real Paul traps are the "wrong" shape: holes, stretched endcaps, and the sign of the field error

`notebooks/06_paul_trap_geometry.ipynb`

**Who this is for.** A 1st- or 2nd-year chemistry or physics graduate student who has met the quadrupole (notebook 02) and is now looking at a 3-D trap.

### 07 — Time-lag (delayed-extraction) autotune

`notebooks/07_time_lag_autotune.ipynb`

**Purpose.** Derive and demonstrate Wiley–McLaren time-lag focusing on the refined oa-TOF example — *outside* the web client (co-tuning is a demonstration, not a UI feature). The web client exposes the knobs (pulse delay τ as the pulser group's Table times in Drives › RF groups, source temperature as Temperature in …

### 08 — Authoring geometry natively: the shapes route

`notebooks/08_shapes_io.ipynb`

**Who this is for.** Anyone who wants to build an instrument in `ion_gym` and has been asking "where do I draw the electrodes?"

### 09 — The drift-tube design matrix: which stack of circuit boards gives the most uniform field

`notebooks/09_drift_tube_matrix.ipynb`

A drift tube measures how fast an ion moves through a gas under a weak electric field. When the field $E$ is small enough that the ion's energy stays close to thermal, the drift velocity is proportional to the field, $v_d = K E$, and the constant $K$ is the ion's **mobility**. Mobility depends on the ion's collision …

### 27 — The Orbitrap: orbital trapping, image current, and the Fourier route to m/z

`notebooks/10_orbitrap.ipynb`

In 1923 Kingdon showed that ions attracted to a thin charged wire can be trapped on stable orbits around it. Knight (1981) added shaped end electrodes to superimpose an axial potential well, and Makarov (2000) perfected the idea into the **Orbitrap**: a spindle-shaped central electrode inside a barrel-shaped outer …

### 11 — A multi-FA instrument, end to end, through the API

`notebooks/11_multi_fa_instrument_api.ipynb`

This notebook flies a complete two-stage ion-optical instrument — an **ion funnel** feeding a **hexapole ion guide** — entirely from Python, with no web client in the loop. If you have never met either device:

### 12 — The engine session: the web client's commands, from Python

`notebooks/12_engine_session.ipynb`

The web client (`ion-gym ui`) and the MCP server (`ion-gym mcp`) are two front ends on one engine, `ion_gym.engine`. A `Session` holds a loaded deck, its solved field and the stored runs; every user action is a registered command with a dotted name (`deck.load`, `drive.set_dc`, `field.solve`, `fly.run`, …

### V01 · The field solver against closed-form Laplace solutions

`notebooks/V01_fields_vs_laplace.ipynb`

**Purpose.** First notebook of the **validation series**: demonstrate, against *analytic* electrostatics (not against another simulator), that the `ion_gym` field solve is correct, and quantify its error and convergence order at working resolutions. Three cases with closed forms: parallel plates (linear potential), …

![V01 · The field solver against closed-form Laplace solutions](images/notebook_V01_fields_vs_laplace.png)

### V02 · Mathieu stability & secular frequencies

`notebooks/V02_mathieu_stability.ipynb`

**Purpose.** V03 anchored the direct-RF integrator against exact Floquet theory at four q points and one stability bracket. V02 is the **enumerated coverage** around those anchors: a dense q ladder along a=0, the a≠0 axis that a DC quadrupole offset opens (untouched by V03), an m/z ladder set by one calibration, and …

![V02 · Mathieu stability & secular frequencies](images/notebook_V02_mathieu_stability.png)

### V03 · Pseudopotential vs direct RF

`notebooks/V03_pseudopotential_vs_rf.ipynb`

**Purpose.** `pe_surface` draws the Dehmelt effective potential — a *visualization concept*. The tracer always integrates the real time-varying field. This notebook proves the picture is quantitatively trustworthy where its own docstring claims validity (adiabatic regime, Mathieu q ≲ 0.4), measures exactly how it …

![V03 · Pseudopotential vs direct RF](images/notebook_V03_pseudopotential_vs_rf.png)

### V04 · Time of flight

`notebooks/V04_time_of_flight.ipynb`

**Purpose.** Certify the pipeline's **timing fidelity** — the quantity every future resolution claim rests on. Four contracts: (1) flight time in a uniform field against the closed form, with the dt-convergence table, (2) the √m calibration law, (3) the Wiley–McLaren two-stage space focus against the piecewise …

![V04 · Time of flight](images/notebook_V04_time_of_flight.png)

### V05 · Thermalization against Maxwell-Boltzmann — three flight paths

`notebooks/V05_thermalization.ipynb`

**Purpose.** Validate collisional thermalization on ALL THREE flight paths, each against the analytic truth of its own collision contract. Ions flown in neutral gas with **no fields** must relax to the gas temperature. What "relax" means depends on the path's documented model:

![V05 · Thermalization against Maxwell-Boltzmann — three flight paths](images/notebook_V05_thermalization.png)

### V06 · Transport and the Einstein relation

`notebooks/V06_transport_einstein.ipynb`

**Purpose.** Validate ion transport in gas: drift velocity linear in field (mobility K), diffusion from mean-square displacement (D), and the **Einstein closure D/K = kT/q** — the fluctuation-dissipation statement that ties V05's thermal statistics to directed transport. HS is tested against kinetic theory and the …

![V06 · Transport and the Einstein relation](images/notebook_V06_transport_einstein.png)

### V07 · SDS against hard-sphere collisions in an RF device

`notebooks/V07_sds_vs_hs_rf.ipynb`

**Purpose.** Measure how the SDS gas model behaves in RF devices, which lie outside the conditions it was built for, and test what explains its departures from the hard-sphere (HS) model. Appelhans and Dahl built SDS for ions at thermal equilibrium with the gas in static fields at low field, and validated it for Cs⁺ …

![V07 · SDS against hard-sphere collisions in an RF device](images/notebook_V07_sds_vs_hs_rf.png)

### V08 · SDS transport from 1 Torr to atmospheric pressure

`notebooks/V08_sds_pressure_range.ipynb`

**Purpose.** Check ion_gym's statistical diffusion simulation (SDS) in a static field across the pressure range the method was built for. Appelhans and Dahl validated SDS for ions in a DC drift cell from 6 to 640 Torr [1]. ion_gym's SDS departs from the published formulation in stated ways (jumps scaled by the …

![V08 · SDS transport from 1 Torr to atmospheric pressure](images/notebook_V08_sds_pressure_range.png)
