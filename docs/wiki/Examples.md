<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# Examples

Every example deck I/O › Examples offers, with the opening of its own notes. Load any of them in the web client (I/O › Examples) or with `SimSpec.from_json`.

Each picture is the deck's electrodes as the solver receives them, drawn from the route's pre-solve raster at the deck's own pitch (the View's PREVIEW metal; reading a deck solves nothing). The metal is filled gray and each electrode outlined in the color of its drive, the View's default coloring; on an electrode in two or more groups the colors alternate. 3-D decks are shown in their three sections. The sizing columns are the engine's quote (deck.check), as I/O › Examples shows it; the solve time is estimated from the solve records of the machine that built these pages.

| Deck | File | Route | Electrodes | Gas | Drive | Grid nodes | Est. solve |
|---|---|---|---:|---|---|---|---|
| [CDMS ELIT (Gated)](#cdms-elit-gated) | `cdms_elit_gated_rz.json` | r-z | 24 | vacuum | RF; DC, fixed | 2393 × 119 = 284,767 at 0.127 mm, LU | < 1 s |
| [CDMS ELIT](#cdms-elit) | `cdms_elit_rz.json` | r-z | 11 | vacuum | DC, fixed | 1482 × 237 = 351,234 at 0.0635 mm, LU | < 1 s |
| [Drift Tube IMS](#drift-tube-ims) | `drift_tube_mason_schamp.json` | r-z | 28 | He 1 Torr, HS | DC ladder | 343 × 59 = 20,237 at 0.25 mm, LU | < 1 s |
| [Einzel Lens (r-z)](#einzel-lens-r-z) | `einzel_round_r-z.json` | r-z | 3 | vacuum | DC, fixed | 2201 × 221 = 486,421 at 0.1 mm, LU | 1 s |
| [Hexapole (3D)](#hexapole-3d) | `hexapole_native_3d.json` | 3-D | 6 | vacuum | RF | 105 × 105 × 334 = 3,682,350 at 0.15 mm, multigrid | 53 s |
| [Ion Funnel (r-z)](#ion-funnel-r-z) | `ion_funnel_rz.json` | r-z | 19 | N2 2.5 Torr, HS | RF; DC ladder; DC, fixed | 781 × 193 = 150,733 at 0.05 mm, LU | < 1 s |
| [Kingdon Trap](#kingdon-trap) | `kingdon_trap_rz.json` | r-z | 4 | vacuum | DC, fixed | 821 × 138 = 113,298 at 0.1 mm, LU | < 1 s |
| [Orbitrap (r-z, quadro-logarithmic)](#orbitrap-r-z-quadro-logarithmic) | `orbitrap_rz.json` | r-z | 2 | vacuum | DC, fixed | 481 × 241 = 115,921 at 0.05 mm, LU | < 1 s |
| [Paul trap (r-z, hyperbolic)](#paul-trap-r-z-hyperbolic) | `paul_trap_r-z_he_cooling.json` | r-z | 3 | He 0.02 Torr, HS | RF | 261 × 151 = 39,411 at 0.1 mm, LU | < 1 s |
| [Quadrupole (2D, analytic)](#quadrupole-2d-analytic) | `quadrupole_analytic_rods_2d.json` | x-y | 4 | vacuum | RF | 140 × 140 = 19,600 at 0.2 mm, LU | < 1 s |
| [Quadrupole (3D, STL Rods)](#quadrupole-3d-stl-rods) | `quadrupole_stl_rods_full_3-d.json` | 3-D | 4 | vacuum | RF | 42 × 42 × 242 = 426,888 at 0.5 mm, multigrid | 13 s |
| [Reflectron TOF (oa, refined)](#reflectron-tof-oa-refined) | `reflectron_tof_oa_refined_wm_matched.json` | x-y | 33 | vacuum | DC, fixed | 161 × 1145 = 184,345 at 0.25 mm, LU | < 1 s |
| [Reflectron TOF (oa)](#reflectron-tof-oa) | `reflectron_tof_oa_with_detector.json` | x-y | 33 | vacuum | DC, fixed | 81 × 421 = 34,101 at 0.5 mm, LU | < 1 s |
| [RF Drift Cell](#rf-drift-cell) | `rf_drift_cell_allen_bush.json` | r-z | 56 | He 3.5 Torr, HS | RF; DC ladder | 693 × 53 = 36,729 at 0.125 mm, LU | < 1 s |
| [Native Shapes](#native-shapes) | `slim_surround_mini_3-d_native_shapes.json` | 3-D | 10 | vacuum | RF; Traveling wave | 81 × 41 × 17 = 56,457 at 0.1 mm, multigrid | 9 s |
| [SLIM (2D)](#slim-2d) | `slim_tetramer_confinement_2-d_acrossxgap.json` | x-y | 4 | N2 2.5 Torr, HS | RF; DC, fixed | 247 × 64 = 15,808 at 0.05 mm, LU | < 1 s |
| [SLIM (3D)](#slim-3d) | `slim_tetramer_full_3-d_transport_generic.json` | 3-D | 11 | N2 2.5 Torr, HS | RF; Traveling wave; DC, fixed | 742 × 248 × 33 = 6,072,528 at 0.05 mm, multigrid | 2.7 min |

### CDMS ELIT (Gated)

`examples/cdms_elit_gated_rz.json`

![CDMS ELIT (Gated)](images/example_cdms_elit_gated_rz.png)

Gated electrostatic linear ion trap for CDMS with its injection column, solved in r-z. REFERENCE: trap design and dimensions from J. A. Hogan & M. F. Jarrold, 'Optimized Electrostatic Linear Ion Trap for Charge Detection Mass Spectrometry', J. Am. Soc. Mass Spectrom. 29, 2086-2095 (2018), DOI 10.1007/s13361-018-2007-x …

### CDMS ELIT

`examples/cdms_elit_rz.json`

![CDMS ELIT](images/example_cdms_elit_rz.png)

Electrostatic linear ion trap for CDMS in its trapped state, in vacuum, solved in r-z. Electrostatic linear ion trap for CDMS, r-z symmetry, built from J. A. Hogan & M. F. Jarrold, J. Am. Soc. Mass Spectrom. 29, 2086-2095 (2018), DOI 10.1007/s13361-018-2007-x (cylindrical trap): mirror electrodes l=4.57 mm, ID=13.97 …

### Drift Tube IMS

`examples/drift_tube_mason_schamp.json`

![Drift Tube IMS](images/example_drift_tube_mason_schamp.png)

Stacked-ring DC drift tube, no RF, flying C60 ions in 1 Torr helium, solved in r-z. Certified example: Mason-Schamp absolute-rate referee (all four gates PASS). Stacked-ring DC guide, NO RF: 28 rings w 0.5 / pitch 3 / r_in 8 / depth 6 mm (Bohnhorst-2016 ratios w/p 0.167, d/p 2.0), ladder 16.2->0 V = 0.2 V/mm (6.9 Td). …

### Einzel Lens (r-z)

`examples/einzel_round_r-z.json`

![Einzel Lens (r-z)](images/example_einzel_round_r-z.png)

Three-tube einzel lens in decelerating mode, in vacuum, solved in r-z. Three-tube einzel lens, cylindrically symmetric, solved in r-z. Geometry after Abdulla & Hussein (2020): three coaxial tubes each 25 mm long, bores 30/24/30 mm diameter, with 6 mm axial overlap between adjacent tubes -- the tubes interleave rather …

### Hexapole (3D)

`examples/hexapole_native_3d.json`

![Hexapole (3D)](images/example_hexapole_native_3d.png)

RF hexapole of six round rods, authored as native shapes and solved in full 3-D. NATIVE ion_gym 3-D hexapole: 6 round rods, radius 1.498 mm, rod-center radius 4.29 mm at 30+k*60 deg; inscribed field radius r0 = 2.792 mm; length 50 mm. AUTHORED IN SIGNED WORLD COORDINATES, centered on the origin: rods at +-R about …

### Ion Funnel (r-z)

`examples/ion_funnel_rz.json`

![Ion Funnel (r-z)](images/example_ion_funnel_rz.png)

Stacked-ring RF ion funnel in N2 with a hard-sphere gas model, solved in r-z. Stacked-ring ion funnel with a conductance-limit exit, r-z symmetric. Geometry of record: 18 ring electrodes, thickness 0.6 mm, gap 1.4 mm (pitch 2.0 mm), inner diameter tapering 12.5 mm down to 2.50 mm, wall (OD-ID)/2 = 2.00 mm on every …

### Kingdon Trap

`examples/kingdon_trap_rz.json`

![Kingdon Trap](images/example_kingdon_trap_rz.png)

Kingdon trap: a charged rod on the axis of a grounded can, solved in r-z. Kingdon trap: a charged inner rod (-2300 V) on the axis of a grounded can, r-z symmetric. The radial field is logarithmic - no radial minimum - so nothing is trapped by the field alone: ions are held by ANGULAR MOMENTUM, orbiting the rod (launch …

### Orbitrap (r-z, quadro-logarithmic)

`examples/orbitrap_rz.json`

![Orbitrap (r-z, quadro-logarithmic)](images/example_orbitrap_rz.png)

Orbitrap with a quadro-logarithmic field, cylindrically symmetric, solved in r-z. Orbitrap, cylindrically symmetric, solved in r-z (x = trap axis, y = radius; the kernel carries full 3-D Cartesian state, so the orbital motion is real). Both electrodes are truncated equipotentials of the quadro-logarithmic field U = …

### Paul trap (r-z, hyperbolic)

`examples/paul_trap_r-z_he_cooling.json`

![Paul trap (r-z, hyperbolic)](images/example_paul_trap_r-z_he_cooling.png)

Hyperbolic quadrupole ion trap with helium cooling, solved in r-z. 3-D quadrupole ion trap, cylindrically symmetric, solved in r-z. Geometry after the Finnigan ITMS/ITD as documented in the two trap papers: ring inner radius r0 = 10.00 mm; endcap apex at z0 = 7.83 mm -- the COMMERCIAL geometry, i.e. endcaps moved …

### Quadrupole (2D, analytic)

`examples/quadrupole_analytic_rods_2d.json`

![Quadrupole (2D, analytic)](images/example_quadrupole_analytic_rods_2d.png)

Four-rod RF quadrupole from analytic circles, solved as a 2-D cross-section. Four-rod RF quadrupole built entirely from analytic circle shapes — no STL files. Rod radius 4.408 mm at r0 = 3.84 mm (rod/r0 = 1.148, the classic cylindrical approximation); RF 241.34 V zero-to-peak at 2.0 MHz puts m/z 100 at q = 0.40 …

### Quadrupole (3D, STL Rods)

`examples/quadrupole_stl_rods_full_3-d.json`

![Quadrupole (3D, STL Rods)](images/example_quadrupole_stl_rods_full_3-d.png)

Four-rod RF quadrupole from STL rod meshes, 120 mm long, solved in full 3-D. The four-rod quadrupole as built: 8.67 mm rods, 120 mm long, solved in full 3-D so the axial transport is real rather than assumed. STL files live in examples/quad_assembly/ (resolved relative to this spec); stl_manifest carries their sha256 …

### Reflectron TOF (oa, refined)

`examples/reflectron_tof_oa_refined_wm_matched.json`

![Reflectron TOF (oa, refined)](images/example_reflectron_tof_oa_refined_wm_matched.png)

Orthogonal-acceleration reflectron TOF with the first-order design rules applied, 2-D. Domain trimmed to the active region: x sliced to [55, 95] mm of the original frame and re-zeroed (x' = x - 55); 0-55 mm was field-free vacuum. All x positions in the notes below are the OLD frame. Source plates are clipped at the …

### Reflectron TOF (oa)

`examples/reflectron_tof_oa_with_detector.json`

![Reflectron TOF (oa)](images/example_reflectron_tof_oa_with_detector.png)

Orthogonal-acceleration reflectron TOF with a detector plate, solved in 2-D (x-y). Domain trimmed to the active region: x sliced to [55, 95] mm of the original frame and re-zeroed (x' = x - 55); 0-55 mm was field-free vacuum. All x positions in the notes below are the OLD frame. Source plates are clipped at the new …

### RF Drift Cell

`examples/rf_drift_cell_allen_bush.json`

![RF Drift Cell](images/example_rf_drift_cell_allen_bush.png)

RF-confining stacked-ring drift cell in 3.5 Torr helium, solved in r-z. Allen & Bush 2016 geometry: 56 rings x 0.5 mm, pitch 1.5 mm, i.d. 5 mm, r_out 6 mm (ours); RF 200 Vpp @ 2.8 MHz alternating; E/P 0.507 V/cm/Torr -> 0.17745 V/mm, ladder 14.640 V over 82.5 mm; 3.5 Torr He 298 K. ION: GRGDS [M+2H]2+, mass 492.5 Da …

### Native Shapes

`examples/slim_surround_mini_3-d_native_shapes.json`

![Native Shapes](images/example_slim_surround_mini_3-d_native_shapes.png)

Surround SLIM in miniature from native extruded shapes, solved in 3-D with a z mirror. NATIVE extruded inline shapes on the shapes3d route — no geometry-file import, no STL: x-y cross-sections (circle rods, rect rails, one cutout bore) each carrying extrude {axis,lo_mm,hi_mm}, z-mirrored about the plane at 0. The …

### SLIM (2D)

`examples/slim_tetramer_confinement_2-d_acrossxgap.json`

![SLIM (2D)](images/example_slim_tetramer_confinement_2-d_acrossxgap.png)

SLIM confinement across the x gap by RF rails in 2.5 Torr N2, a 2-D cross-section. Across-channel x gap confinement plane; ions travel into the screen. RF rails (opposite phase) confine ions in the gap. 100.0 V @ 800 kHz, guard 7.5 V, 2.5 Torr N2.

### SLIM (3D)

`examples/slim_tetramer_full_3-d_transport_generic.json`

![SLIM (3D)](images/example_slim_tetramer_full_3-d_transport_generic.png)

SLIM tetramer in full 3-D: RF rails confine, traveling DC rungs carry the ions. SLIM tetramer, full 3-D, authored natively as inline extruded shapes (no geometry files). Axes: x = transport (37 mm), y = board gap (mirror axis; half-domain 0..2.05 mm with grid.mirror='y' giving two boards and a 2.75 mm gap between …
