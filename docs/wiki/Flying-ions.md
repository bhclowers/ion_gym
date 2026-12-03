<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# 7. Flying ions

## 7.1 The integrator

Trajectories are integrated by velocity Verlet on the planar and r-z routes and by the classical fourth-order Runge-Kutta method on the 3-D routes, the same scheme commonly used for trajectory integration **\[1\]**; under SDS every route takes the model's own relaxation step instead (section 7.3). The field is sampled at the ion's position by trilinear interpolation between the eight surrounding grid nodes, which is what makes the grid pitch the dominant accuracy parameter: the interpolated field is smooth, but it is smooth between samples of a field that was itself computed on that grid.

The time step is declared rather than adapted. This is a current design choice that could be modified in the future, though the present approach is clean and valid. The practical consequence is that the step must be checked against the fastest motion in the problem — for an RF device, against the RF period, not against the transit time. A step that comfortably resolves the drift will silently misrepresent the micromotion.

The reason is worth spelling out. An integration step assumes the force varies smoothly ACROSS the step: its error per step grows steeply with how much the field changes within one Δt. Motion in a 3D RF trap or a tight lens is oscillatory, and sampling an oscillation with too few points per cycle does not merely blur it — it aliases it, producing a trajectory that is systematically wrong (spurious heating or damping, a shifted secular frequency) while looking perfectly smooth. That is why the engine recommends 250 steps per period of the FASTEST drive present and flags fewer than 100, and why a vacuum TOF drift tolerates a far coarser step than the same ion inside an RF device.

Convergence in Δt is checked the same way convergence is always checked: halve the step, re-fly, and compare the observable you actually care about (a time-of-flight, a transmitted fraction, a spot size). If the answer moves, the first step was too coarse; if it does not, you have measured — not assumed — that the step is converged. The toolkit will not do this for you, deliberately: which observable must be converged is a physics judgment, not a solver setting. However, there are recommendations returned to the user in the UI that estimate the time step needed.

## 7.2 Time-varying drives

Electrodes are grouped, and each group carries a waveform: sine, cosine, square with an adjustable duty cycle, or an arbitrary tabulated shape. The field seen by an ion is the static field plus the sum of each group's field weighted by its waveform at that instant. This is a full time-domain treatment — the RF is integrated as it actually varies, not approximated — and it is what makes traveling-wave devices expressible: a traveling wave is a set of groups with a phase progression.

## 7.3 Collisions with background gas

Two gas models are available, and they occupy opposite ends of the pressure axis. HS treats collisions as discrete events: between collisions the ion flies the electric field unperturbed; at each step a collision probability is computed from the hard-sphere cross-section, the gas density and the relative speed, and when a collision fires, a gas atom is drawn from the thermal distribution and the pair scatter elastically. Every kick is individually resolved, which is exactly right when collisions are sparse — a collision cell at tens of millitorr, a funnel entrance — and increasingly expensive and unnecessary as pressure rises and thousands of collisions occur per RF cycle.

SDS — the Statistical Diffusion Simulation of Appelhans and Dahl \[4\] — is the other end of the axis. Rather than tracking individual collisions, SDS applies two effects per time step: a viscous damping of the acceleration toward the local mobility-limited drift velocity, and a random-walk displacement whose shape is drawn from tabulated diffusion statistics and whose size is set by the Einstein relation, D = K kT/q, at the mobility in use. The published model scales the jumps by a hard-sphere mean free path instead, which can disagree with the mobility; that is the one departure, and the model's other assumptions are inherited with it — in particular it is a statistical treatment, valid when many collisions occur over the drift length or time resolution of interest, not a single-collision model. In a static field, notebook V09 measures SDS against its own declared transport from 1 Torr to atmospheric pressure: the flown mobility stays within 3.1% of the declared one and diffusion closes the Einstein relation at every pressure. Every route takes the same SDS step: it reads the field once, at the middle of the step, and solves the relaxation toward the drift velocity exactly for that field, so it is exact in a static, uniform field at any step and second order in a field that changes in time or along the path. In V09's uniform sine field the three routes agree to 4 parts in 10⁸; with 63 steps per drive period the step stays within 0.05% of the exact amplitude from γΔt = 0.1 to 10, and at γΔt = 1 and ω/γ = 1 (6 steps per period) it carries 4% more amplitude and 4.8° more lag than the exact answer. SDS is a low-field model: its mobility does not depend on the field, so an ion flies the same mobility and diffuses at the gas temperature at any E/N. The notebooks fly it at 15.5 to 18 Td (V06, V09); it is not meant for high fields, where mobilities depend on the field and ions heat, and there HS is the model to fly. SDS also has no term for the heating an RF field causes, so in an RF device it can depart from HS (V08, below); where RF heating matters, fly HS.

The choice between them is therefore a physics statement, not a preference: HS where individual collisions are the phenomenon (energy relaxation, collision counting, low pressure), SDS where the gas acts as a continuum drag-and-diffusion bath (mobility-dominated transport). In a static field SDS agrees with HS within 2.5% at the pressures measured, 1 to 14 Torr, when both fly one mobility: notebook V06 measures SDS's mobility at 0.993 ± 0.009 of HS's at 1 Torr and 0.984 ± 0.006 at 2 Torr (an m/z 100 ion in N₂), and V08's RF-free drift tube at 0.975 to 0.977 from 1.75 to 14 Torr (a heavy ion in helium). In an RF device the pressure alone does not settle it: in notebook V08, SDS agreed with HS in an RF drift cell but failed in an RF ion funnel, where at 2.5 Torr SDS held back all 200 ions of m/z 116 and HS carried all 200 through. SDS needs many collisions over the distances and times that matter — the drift length, or the time resolution of interest — not within each step: in notebook V06 it agrees with HS at about 0.02–0.04 collisions per step. Running HS deep into the mobility regime is paying per-collision cost for a statistically determined answer.

Both models read the same declaration. Pressure is authored in torr (P_torr — the canonical pressure field; the derived pascal field of older files is retired), temperature in kelvin, and the gas is chosen by name from the shared table — He, H2, N2, air, Ar, CO2, Kr, Xe — or characterized explicitly by cross-section (HS) and molecular diameter (SDS). A uniform drift of the gas can be declared as a flow vector (collisions.flow_mm_us, in mm/µs): collisions are then sampled in the moving gas frame on every route, which is how a drift tube's counterflow or a funnel's carrier flow enters the physics. A planar (2-D) model refuses a flow component along its unsolved axis rather than silently projecting it away.

Two measured properties of these models are worth knowing before quoting numbers from them. HS applies at most one collision per step, so a coarse step undercounts collisions and the ions come out too mobile, which shortens drift times: for an m/z 100 ion in N₂ at 2 Torr, notebook V06 measures the mobility 16.6% above the Chapman-Enskog value at a 5 ns step, 6.3% at 2 ns, 3.1% at 1 ns and 1.4% at 0.5 ns, each within about 0.5% (2048 ions). The 1 ns and 0.5 ns steps differ by 2.7 standard errors, so 1 ns has not converged. Demonstrate a Δt plateau before certifying a drift time. How much the step matters depends on the observable: for the same ion in the same gas, the ion temperature that notebook V05 measures reads 2.0% above the 300 K bath at 5 ns and 0.2% at 1 ns. SDS reproduces realistic mobilities, and its diffusion closes the Einstein relation by construction: its jump size is tied to the mobility, and at the same operating point D/K measures 0.88 × kT/q, within the scatter of the diffusion estimate. Notebook V06 measures the HS step bias and the SDS closure against the shipped kernels and asserts bands around them (the HS mobility within 0.95–1.10 of the Chapman-Enskog value at 1 ns and falling as the step shrinks, the SDS D/K within 0.75–1.25 × kT/q), so a silent change to either model fails a notebook rather than a reader.

Bookkeeping follows the physics: under HS each ion's collision count is recorded (n_col); under SDS it is deliberately absent — the model has no discrete collision events to count, and recording 0 would read as a vacuum flight. The engine likewise derives the two step-size ceilings — resolving the fastest drive, and, under HS, a twentieth of the mean time between collisions at the speed the ions are born with — from the declared gas and drive, and warns when the declared Δt violates either (the web client reads both out under Physics › Integration). A deck flying SDS with an RF drive gets a named advisory: SDS holds every ion at the gas temperature and has no term for the heating an RF field causes, which grows with the gas-to-ion mass ratio the advisory lists for each mass. Notebook V08 measured SDS against HS in two RF devices: close in an RF drift cell (a heavy ion in helium), wrong in an ion funnel (a light ion in N₂, where the RF makes axial wells): at 2.5 Torr SDS held back all 200 ions of m/z 116, and HS carried all 200 through.

### HS or SDS?

The choice as sections 7.3 and the notebooks measure it. SDS fits where the gas acts as a drag-and-diffusion bath, many collisions occur over the distances and times that matter, and the field is low: SDS flies a mobility that does not depend on the field and diffuses at the gas temperature (flown at 15.5 to 18 Td in V06 and V08; V06 measures the hard-sphere mobility flat from 8 to 31 Td). SDS has no term for the heating an RF field causes; with an RF drive, check it against HS (V07 measured it agree in an RF drift cell and fail in an ion funnel), and where RF heating matters, fly HS. Under HS, show a time-step plateau before quoting a drift time (V06).

```mermaid
flowchart TD
    gas{"Background gas declared?"}
    vac["Vacuum: no collision model"]
    phen{"Are individual collisions the phenomenon?<br/>energy relaxation, collision counting, low pressure"}
    many{"Many collisions over the drift length<br/>or the time resolution of interest?"}
    low{"Low field? The mobility does not depend<br/>on E/N and ions are not heated by it<br/>(SDS flown at 15.5 to 18 Td, V06 and V08)"}
    rf{"RF drive present?"}
    hs["HS: hard-sphere collisions, one per step at most<br/>demonstrate a time-step plateau (V06)"]
    sds["SDS: mobility-limited drift and diffusion<br/>agrees with HS in a static field (V06, V07)"]
    check["SDS has no RF heating: fly HS as well and compare<br/>SDS agreed in an RF drift cell and failed<br/>in an RF ion funnel (V07); the engine flags SDS with RF<br/>where RF heating matters, fly HS"]
    gas -- no --> vac
    gas -- yes --> phen
    phen -- yes --> hs
    phen -- "no: the gas is a bath" --> many
    many -- no --> hs
    many -- yes --> low
    low -- "no: high field" --> hs
    low -- yes --> rf
    rf -- no --> sds
    rf -- yes --> check
```


## 7.4 Units

One unit convention runs through the whole toolkit. Mixing these up is the most common source of results that are wrong by exactly a factor of a thousand:

| **Quantity** | **Unit** |
|:---|:---|
| Length | millimeters (mm) |
| Time | microseconds (µs) |
| Velocity | mm/µs (numerically equal to km/s) |
| Potential | volts (V) |
| Electric field | volts per millimeter (V/mm) |
| Energy | electronvolts (eV) |
| Mass | daltons (Da); the ion mass list carries masses, and charge is a separate signed integer |
| Pressure / temperature | Torr / kelvin |

The physical constants behind all of this live in one module (ion_gym.physics.constants — CODATA 2018 and exact SI-2019 values): every kernel, builder and notebook reads the same e, kB, NA and atomic mass constant, so a quantity computed two ways cannot disagree in the fifth digit because two files remembered different vintages.

## 7.5 Stations: detectors and apertures

A flight that nothing measures is a demonstration, not an experiment. A station is a declared plane in the instrument — carried by the specification like everything else (the top-level stations list) — at a position on one axis, with optional rectangular windows over the other two. There are three kinds, named for what they are physically:

- detect — a measuring plane. Its on_hit field says what a hit does: "pass" logs the crossing and lets the ion continue (the arrival time is the first in-window crossing, interpolated exactly between the recorded points that bracket it); "splat" is an absorbing detector face — the ion ends there, fate 6 (station detect).

- impact_plane — a plane that stops ions. An ion crossing inside the window ends there, fate 7 (station impact plane); outside the window it passes. An empty window covers the whole plane, so every ion that reaches it stops.

- aperture_plate — a physical plate with an opening; the window is the opening, and the station editor labels it Opening. An ion crossing inside the opening passes through; outside it, the ion splats on the plate, fate 5 (station aperture plate). An empty window is a solid wall.

Mind the inversion between the aperture plate and the other two kinds: a detect or impact_plane window is where ions are stopped (a detector patch, or a target, sitting on the beam), while an aperture_plate window is where they are not (a hole in a plate). The same numbers mean opposite fates under the two senses, and clearing the window of an aperture plate turns it into a wall. The station editor's reference text states this beside the controls.

Decks saved before schema_version 2 used impact_plane for the plate with an opening. Such a deck with a windowed impact_plane is refused when it loads, with a message naming aperture_plate as the kind that keeps its behavior; change the kind (or, to mean the new impact plane, declare schema_version 2). An impact_plane with an empty window was a wall before and still is one; its ions now end on fate 7.

Stations are honored in the kernel on every route — planar, r-z, full 3-D, and every stage of a multi-stage instrument, where a stage's stations are authored in that stage's own frame, exactly as when the stage flies alone. Termination is at the exact interpolated crossing, in either crossing direction, not at the next recorded sample. Fates 5, 6 and 7 take part in the same fate vocabulary, colors and statistics as every other outcome, and the impact analysis (Analyze › Impact in the web client) reads arrivals at a detect station the same way for a single stage and for an assembly. On an impact_plane it reads an ion's first crossing inside the window. On an aperture_plate it reads the splats: an ion's first crossing outside the opening, or every crossing of a wall; an ion passing through the opening is not an impact.

## 7.6 Beyond the solved domain: the ballistic extension

Field-free flight is a straight line, and a straight line's crossing of a plane is exact algebra. So when a flight leaves the solved domain through a face with a declared bound or station beyond it — the detector far downstream of a lens, say — the trajectory is extended by one analytically exact record to honor the declaration: a reachable terminating bound ends the flight exactly on its plane; a wall or detector patch beyond the domain stops the ion with its own fate; a pass detector simply gets its crossing. No field is invented to do this, and the extension refuses by name when its premise fails: when background gas is declared (field-free is not collision-free), or when the escape face still carries residual field above a stated ceiling (the fringe has not decayed there — pad the domain instead).

A deck that declares nothing beyond its domain is untouched by any of this: leaving the box is then simply the fate the flight reports.
