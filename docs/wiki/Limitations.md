<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# 12. Limitations

The following are properties of the ion_gym approach, not defects. Knowing them is the difference between a simulation you can defend and one you cannot.

- **Electrostatics only.** Laplace's equation with conductors at fixed potentials. No magnetic fields. No dielectric materials. No space charge, so the results are single-ion results: they do not describe a beam dense enough for ion-ion repulsion to matter, and they will not reproduce space-charge limits on transmission or trapping capacity.

- **A uniform grid.** Everything is discretized at one pitch. Accuracy is governed by that pitch, and a feature a few cells across is resolved only roughly. Notebook V01 measures a slit as deep as it is wide against a fine-grid reference: with its edges on grid nodes it is closed outright at 1 cell across, and its own contribution to the potential on its axis is off by 29% at 2 cells, 25% at 3, 11% at 4 and 6% at 6; with its edges mid-cell, by 20% at 2 and 3 cells, 13% at 4, 10% at 6 and 6% at 12. Within 10% takes about 6 cells across with the edges on nodes and 8 with them mid-cell. There is no local refinement, so a fine feature inside a large domain forces a fine pitch everywhere and the cost grows as the cube of the refinement in three dimensions.

- **Voxelized surfaces.** A curved or angled electrode becomes a staircase of grid cells. This matters most where the surface field matters most — near sharp features and in narrow gaps — and it is a discretization error that no choice of gradient method removes.

- **A fixed time step.** The integrator does not adapt. The error of an integration step grows steeply with how much the force changes within the step, so the step must be chosen against the fastest motion present — the RF period in a driven device, the sharpest field gradient in a static one — not against the transit time. An adaptive integrator would detect a too-coarse step and shrink it; this one will integrate an undersampled oscillation into a smooth, plausible, wrong trajectory. Verifying convergence is therefore the user's responsibility, and the check is mechanical: halve Δt, re-fly, and confirm the observable you are reporting does not move (section 7.1).

- **Statistical collisions.** Both gas models treat the gas statistically. HS samples one collision at a time and needs a step well under the mean time between collisions (section 7.3); SDS is a diffusion-and-mobility treatment valid when many collisions occur over the drift length or time resolution of interest, whatever the step. A single uniform drift of the gas can be declared, but there is no computed flow field: jets, expansions, and pressure gradients across one region are out of scope, and a step change in pressure between the stages of an assembly is an idealization of a differential-pumping aperture, not a simulation of one.

- **SDS is a low-field model.** Its mobility does not depend on the field: an ion flies K = K0 (760/P)(T/273.15), times its charge, at any E/N, and diffuses at the gas temperature. The notebooks fly SDS at 15.5 to 18 Td (V06, V09), inside the 8 to 31 Td over which V06 measures the hard-sphere mobility to be flat in the field. At a high field, where real mobilities depend on the field and ions heat above the gas temperature, SDS still flies the low-field mobility and the gas-temperature diffusion, so it is not meant for high fields: fly HS there (section 7.3).

- **The pseudopotential is a picture.** As described in section 8 it is an adiabatic approximation used for display. Its RF term is built from the whole of the field the ions fly: a slice of a 3-D route carries all three of its components, and the planar and r-z fields have no component out of their plane.

- **SDS has no RF heating.** An RF field drives ions through the gas and heats them, and SDS has no term for that heating, so in an RF device SDS can depart from HS. Notebook V08 measured both: they agreed in an RF drift cell, and in an RF ion funnel at 2.5 Torr SDS held back all 200 ions of m/z 116 that HS carried through. Where RF heating matters, fly HS (section 7.3).

- **Symmetry is a declaration.** A mirror plane is applied because the specification asserts it. Asserting a symmetry the voltages do not actually have produces a field that is wrong in a way the solver cannot detect.
