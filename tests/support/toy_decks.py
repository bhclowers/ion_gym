"""toy_decks.py -- tiny decks, built in code, for tests of behavior.

A test that checks plumbing (sessions, replay, refusals, seeds, units,
drive equivalences, RNG state) needs a deck on each route, not an
instrument: solving and flying a shipped instrument costs seconds to
minutes and proves nothing more about the plumbing. These decks are a few
simple electrodes on a coarse 0.5 mm lattice, so every solve is a few
thousand nodes, and their flights are one to three ions for a few
microseconds. Tests that are ABOUT a shipped deck read that deck instead.

Every deck states every physics key (nothing loads at a default) and
passes SimSpec.validate(). The names:

    planar_rf    planar quadrupole cross-section, RF on RFA/RFB, ions
                 drift along z through a declared axial extent
    rz           three-tube einzel-like lens in r-z, DC only, vacuum, with
                 a pass-through detector station before the exit bound
    rz_rf        r-z ring stack, RF on RFA/RFB, a linear DC ladder on all
                 but the first ring, N2 hard-sphere gas, two masses
    xyz_rf       3-D quadrupole of native extruded round rods (shapes3d)
    xyz_stl_rf   the same quadrupole as four STL box meshes written beside
                 the deck (stl3d; meshes resolve against the deck folder)
    planar_stl_rf  planar_rf with the same STL box meshes (the 2-D STL
                 route)

deck(name) returns a JSON-ready dict (the STL decks only through write,
which also writes their meshes); write(name, folder) writes the deck as
<folder>/<name>.json and returns the path. gas_assembly() is a one-stage
staged-flight assembly in gas, for packet tests; two_stage_assembly() adds
a second stage (the r-z lens) across a seam, and declared_assembly() gives
it a declared (or literal) packet in place of a stage-born beam;
curved_assembly() gives it a literal packet whose y phase space is curved
(one an ellipse fits only approximately). mixed_assembly() joins stages of
different kinds: the r-z lens turned onto world z by its pose, then the 3-D
quadrupole in a signed frame centered on its axis (quad_on_axis), posed
after the seam on the same axis, with a detector.
"""
import copy
import hashlib
import json
from pathlib import Path

PITCH_MM = 0.5
RF_FREQUENCY_HZ = 2.0e6
# quadrupole RF amplitude: q about 0.8 for m/z 100 at r0 = 1.75 mm, with a
# pseudopotential well (about 10 eV) deeper than the 10 V a test adds to one
# rod, so the ions still leave through the far end, not into a wall
QUAD_RF_V = 100.0
COLOR = [200, 60, 60]


def _rf_groups(amplitude_v):
    """RFA and RFB: one sine frequency, 180 degrees apart."""
    return [dict(name=n, frequency_hz=RF_FREQUENCY_HZ,
                 amplitude_v=float(amplitude_v), phase_deg=ph, duty=0.5,
                 offset_v=0.0, waveform="sin", table_t_us=[], table_v=[],
                 interp="hold", pe_mode=None)
            for n, ph in (("RFA", 0.0), ("RFB", 180.0))]


def _electrode(name, shapes, *, dc=0.0, rf=(), stl=None, dc_group=None,
               dc_index=None):
    return dict(name=name, shapes=shapes, stl=stl, is_grid=False,
                dc=float(dc), rf_groups=list(rf), dc_group=dc_group,
                dc_index=dc_index, dc_weight=None, color=list(COLOR),
                basis=None)


def _geometry(width, height, depth, coords, electrodes, *, rf_amplitude_v=None,
              dc_groups=(), axial_extent=None, stl_dir=None):
    return dict(width_mm=float(width), height_mm=float(height),
                depth_mm=float(depth), axial_extent_mm=axial_extent,
                mm_per_gu=PITCH_MM,
                symmetry=dict(coords=coords,
                              planes=dict(x="none", y="none", z="none")),
                stl_dir=stl_dir, stl_manifest=None, electrodes=electrodes,
                rf_groups=([] if rf_amplitude_v is None
                           else _rf_groups(rf_amplitude_v)),
                dc_groups=list(dc_groups))


def _source(*, distribution, x0, y0, z0, axis, ke_ev, mz_list, r_mm=0.0,
            box_mm=(0.0, 0.0, 0.0), n_ions=2):
    direction = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0],
                 "z": [0.0, 0.0, 1.0]}[axis]
    return dict(n_ions=n_ions, distribution=distribution, x0_mm=float(x0),
                y0_mm=float(y0), z0_mm=float(z0), r_mm=float(r_mm),
                len_mm=0.0, box_mm=list(box_mm), axis=axis,
                direction=direction, ke_lo=float(ke_ev), ke_hi=float(ke_ev),
                temperature_k=0.0, mz_list=[float(m) for m in mz_list],
                charge=1, tob_span_us=0.0, births_file=None, seed=None)


def _collisions(*, gas_torr=None):
    """Vacuum, or N2 hard-sphere gas at gas_torr and 300 K."""
    return dict(enabled=gas_torr is not None, gas="N2", T_k=300.0,
                P_torr=float(gas_torr or 0.0), model="hs",
                gas_diam_nm=0.366, flow_mm_us=[0.0, 0.0, 0.0],
                sigma_model="ccs_fit")


def _integration(*, t_max_us, dt_ns=2.0, rec_every=4):
    return dict(dt_ns=float(dt_ns), t_max_us=float(t_max_us),
                rec_every=int(rec_every), max_records=100000,
                record_channels=["speed", "ke_ev", "e_field"])


def _bounds(width, height, depth, *, x_max=False, z_max=False):
    return dict(x_min_on=False, x_max_on=x_max, y_min_on=False,
                y_max_on=False, z_min_on=False, z_max_on=z_max,
                x_min=0.0, x_max=float(width), y_min=0.0,
                y_max=float(height), z_min=0.0, z_max=float(depth))


def _deck(name, summary, geometry, source, collisions, integration, bounds,
          *, builder="", view_mode="2d"):
    return dict(schema_version=1, name=name,
                notes=f"{summary}\nA toy deck for behavior tests: coarse "
                      f"lattice, few electrodes, short flights.",
                geometry=geometry, source=source, collisions=collisions,
                integration=integration, bounds=bounds,
                view=dict(mode=view_mode, planes=["xy"],
                          equipotential_lines=8, show_field=False,
                          color_by="fate", decimate=1),
                builder=builder, import_path="", scene=None, stations=[])


# ---- the decks -------------------------------------------------------------

# quadrupole rod centres about the domain centre (planar and 3-D decks)
QUAD_CENTRE_MM = (5.0, 5.0)
QUAD_ROD_OFFSET_MM = 3.0       # rod centre from the axis
QUAD_ROD_RADIUS_MM = 1.25      # inscribed radius r0 = 1.75 mm
QUAD_RODS = (("rod_px", (+1, 0), "RFA"), ("rod_mx", (-1, 0), "RFA"),
             ("rod_py", (0, +1), "RFB"), ("rod_my", (0, -1), "RFB"))


def _quad_shapes(extrude=None):
    out = []
    cx, cy = QUAD_CENTRE_MM
    for name, (sx, sy), grp in QUAD_RODS:
        shape = dict(type="ellipse", cx_mm=cx + sx * QUAD_ROD_OFFSET_MM,
                     cy_mm=cy + sy * QUAD_ROD_OFFSET_MM,
                     rx_mm=QUAD_ROD_RADIUS_MM, ry_mm=QUAD_ROD_RADIUS_MM)
        if extrude is not None:
            shape["extrude"] = dict(extrude)
        out.append(_electrode(name, [shape], rf=[grp]))
    return out


PLANAR_LENGTH_MM = 8.0         # the planar quadrupole's axial extent


def planar_rf():
    """Planar RF quadrupole, 10 x 10 mm (21 x 21 nodes); ions drift 8 mm
    along z at 2 eV, about 4 us."""
    w = h = 10.0
    geo = _geometry(w, h, 0.0, "xyz", _quad_shapes(), rf_amplitude_v=QUAD_RF_V,
                    axial_extent=[0.0, PLANAR_LENGTH_MM])
    src = _source(distribution="box", x0=5.0, y0=5.0, z0=0.0, axis="z",
                  ke_ev=2.0, mz_list=[100.0], box_mm=(1.0, 1.0, 0.0))
    return _deck("toy planar RF quadrupole",
                 "Toy planar RF quadrupole: four round rods, 0.5 mm lattice.",
                 geo, src, _collisions(), _integration(t_max_us=10.0),
                 _bounds(w, h, PLANAR_LENGTH_MM, z_max=True))


def rz():
    """Three-tube lens in r-z, 20 x 5 mm (41 x 11 nodes), DC only, vacuum;
    10 eV ions cross in about 5 us."""
    w, h = 20.0, 5.0

    def tube(name, x, width, r_in, dc):
        return _electrode(name, [dict(type="rect", x_mm=x, y_mm=r_in,
                                      width_mm=width, height_mm=1.0)], dc=dc)
    els = [tube("entrance", 4.0, 4.0, 3.0, 0.0),
           tube("centre", 8.5, 3.0, 2.5, 5.0),
           tube("exit", 12.0, 4.0, 3.0, 0.0)]
    src = _source(distribution="disc", x0=1.0, y0=0.0, z0=0.0, axis="x",
                  ke_ev=10.0, mz_list=[100.0], r_mm=1.0)
    d = _deck("toy r-z lens",
              "Toy three-tube lens in r-z: DC only, 0.5 mm lattice.",
              _geometry(w, h, 0.0, "rz", els), src, _collisions(),
              _integration(t_max_us=10.0), _bounds(w, h, 0.0, x_max=True))
    # a transparent detector before the exit bound, windowed to the exit
    # tube's bore, as the shipped lens decks carry (it changes no flight)
    d["stations"] = [dict(name="detector", kind="detect", on_hit="pass",
                          axis="x", pos_mm=RZ_DETECTOR_MM,
                          window=dict(y=[-3.0, 3.0], z=[-3.0, 3.0]))]
    return d


RZ_DETECTOR_MM = 19.0


RZ_RF_LADDER = dict(name="ladder", v_in=8.0, v_out=0.0, interp="linear",
                    mode="set", uniform=False)


def rz_rf():
    """Six-ring RF stack in r-z, 20 x 5 mm (41 x 11 nodes): RFA/RFB
    alternate, ring 1 is a free DC electrode, rings 2-6 a linear ladder;
    N2 hard-sphere gas at 1 Torr; two masses."""
    w, h = 20.0, 5.0
    n = 6
    els = []
    lad = RZ_RF_LADDER
    for i in range(1, n + 1):
        shape = [dict(type="rect", x_mm=3.0 + 2.5 * (i - 1), y_mm=2.0,
                      width_mm=1.0, height_mm=1.5)]
        grp = ["RFA" if i % 2 else "RFB"]
        if i == 1:
            els.append(_electrode(f"ring_{i:02d}", shape, dc=10.0, rf=grp))
        else:
            k = i - 1                       # ladder index 1..n-1
            dc = lad["v_in"] + (lad["v_out"] - lad["v_in"]) * (k - 1) / (n - 2)
            els.append(_electrode(f"ring_{i:02d}", shape, dc=dc, rf=grp,
                                  dc_group=lad["name"], dc_index=k))
    geo = _geometry(w, h, 0.0, "rz", els, rf_amplitude_v=30.0,
                    dc_groups=[dict(lad)])
    src = _source(distribution="disc", x0=1.0, y0=0.0, z0=0.0, axis="x",
                  ke_ev=1.0, mz_list=[100.0, 200.0], r_mm=0.5, n_ions=1)
    return _deck("toy r-z RF ring stack",
                 "Toy r-z RF ring stack with a DC ladder, in N2 at 1 Torr.",
                 geo, src, _collisions(gas_torr=1.0),
                 _integration(t_max_us=3.0, dt_ns=1.0),
                 _bounds(w, h, 0.0, x_max=True))


XYZ_DEPTH_MM = 6.0


def xyz_rf():
    """3-D quadrupole of native extruded rods, 10 x 10 x 6 mm (21 x 21 x 13
    nodes); 1 eV ions drift along z for about 4 us."""
    w = h = 10.0
    d = XYZ_DEPTH_MM
    geo = _geometry(w, h, d, "xyz",
                    _quad_shapes(extrude=dict(axis="z", lo_mm=0.0, hi_mm=d)),
                    rf_amplitude_v=QUAD_RF_V)
    src = _source(distribution="box", x0=5.0, y0=5.0, z0=0.5, axis="z",
                  ke_ev=1.0, mz_list=[100.0], box_mm=(1.0, 1.0, 0.0))
    return _deck("toy 3-D RF quadrupole",
                 "Toy 3-D RF quadrupole of extruded round rods, 0.5 mm "
                 "lattice.", geo, src, _collisions(),
                 _integration(t_max_us=10.0), _bounds(w, h, d, z_max=True),
                 builder="shapes3d", view_mode="3d")


def _box_stl(name, lo, hi):
    """An axis-aligned box as an ASCII STL solid (12 outward triangles)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [((0, 0, -1), (0, 2, 1)), ((0, 0, -1), (0, 3, 2)),
             ((0, 0, 1), (4, 5, 6)), ((0, 0, 1), (4, 6, 7)),
             ((0, -1, 0), (0, 1, 5)), ((0, -1, 0), (0, 5, 4)),
             ((0, 1, 0), (3, 7, 6)), ((0, 1, 0), (3, 6, 2)),
             ((-1, 0, 0), (0, 4, 7)), ((-1, 0, 0), (0, 7, 3)),
             ((1, 0, 0), (1, 2, 6)), ((1, 0, 0), (1, 6, 5))]
    lines = [f"solid {name}"]
    for n, tri in faces:
        lines.append(f"  facet normal {n[0]} {n[1]} {n[2]}")
        lines.append("    outer loop")
        lines += [f"      vertex {v[i][0]} {v[i][1]} {v[i][2]}" for i in tri]
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


QUAD_BOX_HALF_MM = 0.9          # square rods 1.8 mm across


def _stl_meshes():
    """{file name: STL text}: the quadrupole's rods as square boxes the
    full depth of the domain."""
    out = {}
    cx, cy = QUAD_CENTRE_MM
    a = QUAD_BOX_HALF_MM
    for name, (sx, sy), _grp in QUAD_RODS:
        x = cx + sx * QUAD_ROD_OFFSET_MM
        y = cy + sy * QUAD_ROD_OFFSET_MM
        out[f"{name}.stl"] = _box_stl(name, (x - a, y - a, 0.0),
                                      (x + a, y + a, XYZ_DEPTH_MM))
    return out


def _xyz_stl_rf(meshes):
    d = xyz_rf()
    d["name"] = "toy 3-D RF quadrupole (STL)"
    d["notes"] = d["notes"].replace("extruded round rods",
                                    "STL box rods")
    d["builder"] = ""
    g = d["geometry"]
    g["stl_dir"] = "."
    g["stl_manifest"] = {f: hashlib.sha256(t.encode("utf-8")).hexdigest()
                         for f, t in meshes.items()}
    for el, f in zip(g["electrodes"], meshes):
        el["shapes"] = []
        el["stl"] = f
    return d


def _planar_stl_rf(meshes):
    """planar_rf with the rods as the STL box meshes (the 2-D STL route
    slices them across z)."""
    d = planar_rf()
    d["name"] = "toy planar RF quadrupole (STL)"
    d["notes"] = d["notes"].replace("four round rods", "four STL box rods")
    g = d["geometry"]
    g["stl_dir"] = "."
    g["stl_manifest"] = {f: hashlib.sha256(t.encode("utf-8")).hexdigest()
                         for f, t in meshes.items()}
    for el, f in zip(g["electrodes"], meshes):
        el["shapes"] = []
        el["stl"] = f
    return d


BUILDERS = {"planar_rf": planar_rf, "rz": rz, "rz_rf": rz_rf,
            "xyz_rf": xyz_rf}
STL_BUILDERS = {"xyz_stl_rf": _xyz_stl_rf, "planar_stl_rf": _planar_stl_rf}
NAMES = tuple(BUILDERS) + tuple(STL_BUILDERS)


def deck(name):
    """The named toy deck as a fresh JSON-ready dict."""
    if name in STL_BUILDERS:
        raise ValueError(f"the STL toy deck {name!r} needs its meshes on "
                         f"disk: use write({name!r}, folder)")
    if name not in BUILDERS:
        raise ValueError(f"no toy deck {name!r}; known: {NAMES}")
    return copy.deepcopy(BUILDERS[name]())


ASSEMBLY_GAS_TORR = 0.05       # mean free path about 0.6 mm
ASSEMBLY_DETECTOR_MM = 3.5     # before the entrance tube (x = 4 mm)


def gas_assembly():
    """A one-stage staged-flight assembly (ion_gym.assembly/1): the rz
    lens in N2 at ASSEMBLY_GAS_TORR with a pass-through detector 2.5 mm
    past the source, before any metal, so every 10 eV ion arrives after a
    few collisions (a heavy ion on N2 turns at most 16 degrees per
    collision); its beam is born from that stage's source."""
    spec = deck("rz")
    spec["collisions"] = _collisions(gas_torr=ASSEMBLY_GAS_TORR)
    spec["stations"] = [dict(name="DETECTOR", kind="detect", on_hit="pass",
                             axis="x", pos_mm=ASSEMBLY_DETECTOR_MM,
                             window={})]
    return {"schema": "ion_gym.assembly/1", "name": "toy gas stack",
            "stages": [{"name": "stack", "spec": spec, "gas": "spec"}],
            "beam": {"mz": 100.0, "from_stage": "stack"}}


def write_assembly(folder, doc=None, name="assembly.json"):
    """Write an assembly (gas_assembly() when none is given) as
    <folder>/<name>; returns the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(gas_assembly() if doc is None else doc,
                               indent=1), encoding="utf-8")
    return path


SEAM_MM = 18.0                 # the two-stage toy's seam, world x


def two_stage_assembly(n=20, stack_gas="spec"):
    """A two-stage staged-flight assembly: stage 1 'stack' is
    gas_assembly()'s stage without its detector, handing on at an exit
    seam at x = SEAM_MM; stage 2 'lens2' is the toy r-z lens posed at
    x = SEAM_MM, in vacuum, with its own detector. The beam is born from
    stack's source, n ions per mass. stack_gas is stack's gas mode: 'spec'
    (its N2, in which the 10 eV ions scatter into the tubes before the
    seam) or 'vacuum' (they cross the seam and reach lens2's detector)."""
    doc = gas_assembly()
    doc["name"] = "toy gas stack (2-stage variant)"
    stack = doc["stages"][0]
    stack["gas"] = stack_gas
    stack["spec"]["stations"] = []
    stack["exit"] = {"axis": "x", "value_mm": SEAM_MM, "sign": 1}
    stack["pose"] = {"offset_mm": [0.0, 0.0, 0.0]}
    lens2 = {"name": "lens2", "spec": deck("rz"), "gas": "vacuum",
             "pose": {"offset_mm": [SEAM_MM, 0.0, 0.0]}}
    doc["stages"].append(lens2)
    doc["beam"]["n"] = int(n)
    return doc


# The declared packet of declared_assembly(): a beam envelope along +x, in
# the words of physics.beam_spec (generate_packet's declaration).
BEAM_DECLARATION = {
    "n": 200, "seed": 7, "position_format": "beam_envelope",
    "velocity_format": "beam_envelope", "axis": "x", "axis_sign": 1.0,
    "planes": {"y": {"size_mm": 0.5, "divergence_mrad": 10.0,
                     "focus_mm": 0.0, "seed": 7},
               "z": {"size_mm": 0.5, "divergence_mrad": 8.0,
                     "focus_mm": 5.0, "seed": 7}},
    "scalars": {"ke_ev": {"kind": "gaussian", "mean": 10.0, "sigma": 0.5,
                          "seed": 7},
                "x_mm": {"kind": "single", "value": 1.0},
                "tob_us": {"kind": "single", "value": 0.0}}}


def declared_assembly(n=200, stamped=True):
    """two_stage_assembly() with a declared packet in place of
    beam.from_stage: BEAM_DECLARATION realised at n ions (m/z 100) and,
    when stamped, stamped with it (beam.source); unstamped, the same rows
    are a literal packet."""
    from ion_gym.physics.beam_spec import generate_packet
    doc = two_stage_assembly()
    doc["name"] = "toy gas stack (2-stage variant, declared packet)"
    decl = copy.deepcopy(BEAM_DECLARATION)
    decl["n"] = int(n)
    beam = {"mz": 100.0, "ions": generate_packet(decl, mass_amu=100.0)}
    if stamped:
        beam["source"] = decl
    doc["beam"] = beam
    return doc


# The y angle kick of curved_assembly()'s packet, in rad per mm^3 of y about
# its center: a thin lens with spherical aberration at the packet's plane.
# At 0.08 the y plane's curvature score is about 0.76, far above
# beam_spec.FIT_CURVATURE_WARN; z stays the declared ellipse.
CURVED_Y_RAD_PER_MM3 = 0.08


def curved_assembly(n=200):
    """declared_assembly(n, stamped=False) with each ion's y angle bent by
    CURVED_Y_RAD_PER_MM3 * y^3 (y about the packet's center): a literal
    packet whose y phase space is an S-shaped filament, which an ellipse
    fits only approximately."""
    doc = declared_assembly(n=n, stamped=False)
    doc["name"] = "toy gas stack (2-stage variant, curved literal packet)"
    rows = doc["beam"]["ions"]
    y0 = sum(r[1] for r in rows) / len(rows)
    for r in rows:
        r[4] = r[4] + r[3] * CURVED_Y_RAD_PER_MM3 * (r[1] - y0) ** 3
    return doc


# The mixed toy (the whole assembly's 3-D view): the 3-D quadrupole's
# signed frame (geometry.origin_mm), so its axis is the deck's x = y = 0 and
# its region frame (the stored frame) is shifted from its deck frame; the
# pose that puts that axis on world z; its detector, in its own frame.
QUAD_ORIGIN_MM = (-QUAD_CENTRE_MM[0], -QUAD_CENTRE_MM[1])
MIXED_POSE_LENS = {"offset_mm": [0.0, 0.0, 0.0], "rot_deg": [0.0, -90.0, 0.0]}
MIXED_POSE_QUAD = {"offset_mm": [QUAD_ORIGIN_MM[0], QUAD_ORIGIN_MM[1],
                                 SEAM_MM]}
MIXED_DETECTOR_MM = 5.5


def quad_on_axis():
    """xyz_rf in a signed frame centered on its axis: origin_mm at minus the
    rods' center, every rod and the source moved by it (the same metal, the
    deck frame's x = y = 0 on the axis)."""
    d = xyz_rf()
    d["name"] = "toy 3-D RF quadrupole (on its axis)"
    g = d["geometry"]
    g["origin_mm"] = list(QUAD_ORIGIN_MM)
    for el in g["electrodes"]:
        for sh in el["shapes"]:
            sh["cx_mm"] += QUAD_ORIGIN_MM[0]
            sh["cy_mm"] += QUAD_ORIGIN_MM[1]
    d["source"]["x0_mm"] += QUAD_ORIGIN_MM[0]
    d["source"]["y0_mm"] += QUAD_ORIGIN_MM[1]
    return d


def mixed_assembly(n=4):
    """A two-stage assembly of different kinds: stage 1 'lens' is the toy
    r-z lens (no detector) turned onto world z (MIXED_POSE_LENS: its axial
    x becomes world z), in vacuum, handing on at an exit seam at world
    z = SEAM_MM; stage 2 'quad' is quad_on_axis() posed by MIXED_POSE_QUAD
    (its region frame's origin at minus the deck origin, so the deck's axis
    lands on world x = y = 0, its z from the seam), in vacuum, with a
    pass-through detector at its own z = MIXED_DETECTOR_MM. The beam is
    born from the lens's source, n ions."""
    lens = deck("rz")
    lens["stations"] = []
    quad = quad_on_axis()
    quad["stations"] = [dict(name="DETECTOR", kind="detect", on_hit="pass",
                             axis="z", pos_mm=MIXED_DETECTOR_MM, window={})]
    return {"schema": "ion_gym.assembly/1",
            "name": "toy mixed assembly (r-z lens, 3-D quadrupole)",
            "stages": [
                {"name": "lens", "spec": lens, "gas": "vacuum",
                 "pose": copy.deepcopy(MIXED_POSE_LENS),
                 "exit": {"axis": "z", "value_mm": SEAM_MM, "sign": 1}},
                {"name": "quad", "spec": quad, "gas": "vacuum",
                 "pose": copy.deepcopy(MIXED_POSE_QUAD)}],
            "beam": {"mz": 100.0, "from_stage": "lens", "n": int(n)}}


def write(name, folder):
    """Write the named toy deck (and, for the STL deck, its meshes) into
    folder; returns the deck's path, <folder>/<name>.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if name in STL_BUILDERS:
        meshes = _stl_meshes()
        for f, text in meshes.items():
            (folder / f).write_text(text, encoding="utf-8")
        d = STL_BUILDERS[name](meshes)
    else:
        d = deck(name)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return path
