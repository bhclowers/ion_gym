"""The assembly beam commands (Ions › Beam): assembly.beam,
assembly.beam_check, assembly.set_beam, assembly.beam_fit and
assembly.beam_phase, on the two-stage toy assembly with a declared packet,
the same rows as a literal packet, a curved literal packet, and a beam born
from a stage (tests/support/toy_decks: declared_assembly, curved_assembly,
two_stage_assembly).

Pinned here, one test per command (its result and its refusals):
  * assembly.beam states the beam's kind, its declaration as a form, and
    the form's tables in beam_spec's own labels and units;
  * assembly.beam_check refuses by field in beam_spec's words and states
    emittance, beta (in mm, B7) and alpha per plane;
  * assembly.set_beam regenerates and stamps the packet at the run seed,
    says when the packet it replaced had no stamp, and Undo restores it;
  * assembly.beam_fit fits the rows and states each plane's curvature,
    warning only for a curved packet;
  * assembly.beam_phase draws each transverse plane with the ellipse;
and the fit's curvature score (beam_spec.curvature_frac) on synthetic
phase spaces: an ellipse, upright or tilted, scores near 0; an S-shaped
filament and an aberrated focus score high.
No solve and no flight.
"""
import copy
import json

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.commands.beam import form_of
from ion_gym.physics import beam_spec as BS
from tests.support import toy_decks


def _open(doc, seed=7):
    """A session with the assembly opened as text and the run seed set on
    the stage being edited (the toy decks are in random mode)."""
    s = Session()
    s.execute("assembly.load", {"text": json.dumps(doc)})
    if seed is not None:
        s.execute("source.set_seed", {"seed": seed})
    return s


def _form(**over):
    f = form_of(copy.deepcopy(toy_decks.BEAM_DECLARATION))
    f.update(over)
    return f


def test_beam_states_its_kind_its_declaration_and_the_tables(tmp_path):
    s = _open(toy_decks.declared_assembly())
    b = s.call("assembly.beam", {})
    assert b["kind"] == "declared" and b["n_rows"] == 200
    assert b["chip"] == {"text": "packet · 200 ions · stamped", "tone": "ok"}
    assert b["status"] == ("assembly.beam: declared packet, 200 ions, "
                           "beam_envelope along +x, seed 7")
    assert b["mass_label"] == "m/z 100 (100 Da, 1+)" and b["seed"] == 7
    assert b["form"] == _form()
    assert "seed" not in b["form"]["planes"]["y"]
    t = b["tables"]
    assert [f["label"] for f in t["position_formats"]] == [
        "x, y, z", "r, θ, z", "Beam envelope"]
    assert t["scalars"]["ke_ev"] == {"label": "kinetic energy", "unit": "eV"}
    assert t["twiss_units"]["beta"] == "mm"
    gauss = [d for d in t["distributions"] if d["id"] == "gaussian"][0]
    assert [p["label"] for p in gauss["params"]] == ["mean", "σ"]
    lit = _open(toy_decks.declared_assembly(stamped=False)).call(
        "assembly.beam", {})
    assert lit["kind"] == "literal" and lit["form"] is None
    assert lit["chip"] == {"text": "packet · 200 literal rows · no stamp",
                           "tone": "warn"}
    born = _open(toy_decks.two_stage_assembly()).call("assembly.beam", {})
    assert born["kind"] == "from_stage"
    assert born["from_stage"]["title"] == ("This beam is born from stage "
                                           "'stack' (beam.from_stage)")
    with pytest.raises(CommandRefused, match="no assembly is loaded"):
        Session().call("assembly.beam", {})


def test_beam_check_refuses_by_field_and_states_beta_in_mm():
    s = _open(toy_decks.declared_assembly())
    ok = s.call("assembly.beam_check", _form())
    assert ok["ok"] and ok["refusals"] == []
    y = ok["planes"]["y"]
    assert (y["emittance_text"], y["beta_text"], y["alpha_text"]) == (
        "5 mm·mrad", "50 mm", "0")
    assert any("β 50 mm" in line for line in ok["describe"])
    assert ok["status"].startswith("assembly.beam_check: the declaration "
                                   "passes; ε y 5 mm·mrad")
    planes = _form()["planes"]
    planes["y"].update(divergence_mrad=12.0, focus_mm=60.0)
    bad = s.call("assembly.beam_check", _form(planes=planes))
    assert not bad["ok"] and "y" not in bad["planes"]
    (r,) = bad["refusals"]
    assert r["field"] == "planes.y.focus_mm"
    assert "|focus| must be < 41.667 mm" in r["message"]
    lst = _form(scalars=dict(_form()["scalars"],
                             ke_ev={"kind": "list", "values": [1.0]}))
    got = s.call("assembly.beam_check", lst)["refusals"]
    assert got[0]["field"] == "scalars.ke_ev" and "JSON" in got[0]["message"]
    got = s.call("assembly.beam_check", _form(n=0))["refusals"]
    assert got[0] == {"field": "n", "label": "Ions",
                      "message": "a packet needs at least 1 ion; got n = 0"}
    assert bad["status"] == "assembly.beam_check refused y focus at"
    rnd = _open(toy_decks.declared_assembly(), seed=None)
    got = rnd.call("assembly.beam_check", _form())["refusals"]
    assert got[0]["field"] == "seed"


def test_set_beam_stamps_the_packet_and_undo_restores_the_literal_one():
    doc = toy_decks.declared_assembly(stamped=False)
    s = _open(doc)
    out = s.execute("assembly.set_beam", _form(n=50))
    assert out["n"] == 50 and out["seed"] == 7
    assert out["replaced"] == {"kind": "literal", "n_rows": 200,
                               "stamped": False}
    assert out["note"].startswith("The packet replaced had no stamp: 200 "
                                  "literal rows")
    b = s.call("assembly.beam", {})
    assert b["kind"] == "declared" and b["n_rows"] == 50
    assert s.assembly.doc["beam"]["source"]["planes"]["y"]["seed"] == 7
    assert s.history[-1]["args"]["seed"] == 7
    s.execute("session.undo", {})
    assert s.assembly.doc["beam"] == doc["beam"]
    with pytest.raises(CommandRefused, match="born from stage 'stack'"):
        _open(toy_decks.two_stage_assembly()).execute("assembly.set_beam",
                                                      _form())
    nomass = toy_decks.declared_assembly(stamped=False)
    nomass["beam"]["mz"] = 0
    with pytest.raises(CommandRefused, match="declares no ion mass"):
        _open(nomass).execute("assembly.set_beam", _form())


def test_curvature_frac_reads_curves_not_tilts():
    rng = np.random.default_rng(3)
    for n in (200, 2000):
        g = rng.standard_normal((2, n))
        r, th = np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        qp = 0.008 * g[1]
        ellipses = {"upright gaussian": (0.5 * g[0], 0.01 * g[1]),
                    "upright uniform": (0.5 * r * np.cos(th),
                                        0.01 * r * np.sin(th)),
                    "tilted": (0.5 * g[0] + 40.0 * qp, qp)}
        # the finite-N floor: the cubic's two extra terms fit noise, about
        # 2/N per direction
        for name, (q, qp_) in ellipses.items():
            assert BS.curvature_frac(q, qp_) < 15.0 / n, (name, n)
        q = rng.uniform(-1.0, 1.0, n)
        s_filament = 0.01 * q ** 3 + 0.0005 * rng.standard_normal(n)
        assert BS.curvature_frac(q, s_filament) > 0.85, n
        qp = rng.uniform(-0.01, 0.01, n)
        focus = 1.0e6 * qp ** 3 + 0.02 * rng.standard_normal(n)
        assert BS.curvature_frac(focus, qp) > 0.95, n
    assert BS.curvature_frac(np.ones(5), np.arange(5.0)) == 0.0
    assert BS.curvature_frac(np.arange(5.0), 2.0 * np.arange(5.0)) == 0.0


def test_beam_fit_fits_the_rows_and_states_each_curvature():
    s = _open(toy_decks.declared_assembly(stamped=False))
    d = s.call("assembly.beam_fit", {})
    assert d["form"]["axis"] == "x" and set(d["form"]["planes"]) == {"y", "z"}
    assert set(d["curvature"]) == {"y", "z"} and d["filled"] == 9
    assert d["warn_above"] == BS.FIT_CURVATURE_WARN
    # the declared rows are an ellipse in each plane: no warning
    assert d["text"] == "Fitted to 200 ions, axis x; curvature y 0.01, z 0.03."
    assert d["warning"] is None and d["worst"] < BS.FIT_CURVATURE_WARN
    assert d["status"] == "assembly.beam_fit: fitted to 200 rows; worst " \
                          "curvature 0.03"
    # the fit's y size is the rows' own spread in y
    rows = np.asarray(s.assembly.doc["beam"]["ions"])
    assert d["form"]["planes"]["y"]["size_mm"] == pytest.approx(
        float(np.std(rows[:, 1])))
    bent = _open(toy_decks.curved_assembly()).call("assembly.beam_fit", {})
    assert bent["curvature"]["y"] > 0.5 > bent["curvature"]["z"]
    assert bent["warning"].startswith(
        f"The fit describes this packet only approximately (worst curvature "
        f"{bent['curvature']['y']:.2f}; 0 is an ellipse).")
    assert bent["status"].endswith(f"(y), above {BS.FIT_CURVATURE_WARN:g}")
    # below the minimum ion count the form still fills, the curvature is
    # not read (said, with the count and the minimum) and nothing warns,
    # even for a curved packet; the phase captions say the same
    reason = (f"the curvature cannot be read from 10 ions; at least "
              f"{BS.FIT_CURVATURE_MIN_IONS} are needed to tell a curve from "
              f"noise")
    for doc in (toy_decks.declared_assembly(n=10, stamped=False),
                toy_decks.curved_assembly(n=10)):
        few = _open(doc).call("assembly.beam_fit", {})
        assert few["filled"] == 9 and few["form"]["planes"]["y"]["size_mm"]
        assert few["curvature"] == {"y": None, "z": None}
        assert few["curvature_unread"] == reason
        assert few["warning"] is None and few["worst"] is None
        assert few["text"] == f"Fitted to 10 ions, axis x; y and z: {reason}."
    cap = _open(toy_decks.declared_assembly(n=10, stamped=False)).call(
        "assembly.beam_phase", {})["planes"][0]
    assert cap["caption"] == (f"y plane · curvature not read (10 ions; at "
                              f"least {BS.FIT_CURVATURE_MIN_IONS} needed)")
    assert cap["curvature"] is None and cap["curvature_unread"] == reason
    with pytest.raises(CommandRefused, match="no packet to fit"):
        _open(toy_decks.two_stage_assembly()).call("assembly.beam_fit", {})


def test_beam_phase_draws_each_transverse_plane_with_its_ellipse():
    s = _open(toy_decks.declared_assembly())
    p = s.call("assembly.beam_phase", {})
    assert p["axis"] == "x" and [q["plane"] for q in p["planes"]] == ["y", "z"]
    y = p["planes"][0]
    assert y["caption"] == "y plane · ε 5 mm·mrad" and y["n"] == 200
    assert len(y["figure"]["data"]) == 2                 # points, ellipse
    assert y["figure"]["data"][1]["line"]["dash"] == "dash"
    assert y["figure"]["layout"]["yaxis"]["title"]["text"] == "y′ (mrad)"
    assert len(y["table"]["rows"]) == 200
    assert p["subtitle"] == "the stamped packet against its declaration"
    assert [x["kind"] for x in p["legend"]] == ["points", "ellipse"]
    lit = _open(toy_decks.declared_assembly(stamped=False)).call(
        "assembly.beam_phase", {})
    assert len(lit["planes"][0]["figure"]["data"]) == 1  # no declaration
    assert lit["planes"][0]["caption"].startswith("y plane · curvature ")
    with pytest.raises(CommandRefused, match="has no rows to draw"):
        _open(toy_decks.two_stage_assembly()).call("assembly.beam_phase", {})
