"""Physics' readouts of the deck (the Physics workspace) on the toy
decks of tests/support/toy_decks.py, read only (nothing solved or flown):

  D1  physics.dt_limits states step_limits.dt_limits' own numbers, the
      clock that governs (the smallest recommended step), each clock in
      play and not in play, and the verdict on the deck's step, compared
      exactly: within, above the recommended step, over a flag, unbounded;
  D2  suggest_ns is the recommended step rounded DOWN to two significant
      digits, so the step Use and Apply set clears the step advisory;
  D3  the refusals, in dt_limits' own words;
  C1  physics.cross_sections: per declared mass the cross section
      ccs.ion_sigma_m2 flies (fit, extrapolated, fixed, fallback), without
      the console warnings ion_sigma_m2 raises; SDS and gas off say why
      none is flown; refusals by name;
  L1  both readouts name each species in label_mode (mass or m/z), as
      ion_label does, mass by default;
  C2  on a He hard-sphere deck under the CCS fit (the fallback), the
      readouts (dt_limits, cross_sections, deck.advisories with its step
      check) raise no IonGymAdvisory, and building the deck still raises
      the fallback advisory, once;
  T1  deck.values source.set's total_ions is SourceSpec.total_ions, the
      count generate_births births and its births-file check holds a file
      to.
"""
import json
import warnings

import pytest

import ion_gym.engine.commands  # noqa: F401  (registers the commands)
from ion_gym.advisories import IonGymAdvisory
from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.commands.physics import suggest_step_ns
from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.ccs import ion_sigma_m2
from ion_gym.physics.sim_build import build_run, generate_births
from ion_gym.physics.step_limits import dt_limits
from tests.support import toy_decks

DT = "physics.dt_limits"
XS = "physics.cross_sections"


def _session(name="rz_rf", **edits):
    """A session holding the toy deck with each section's edits."""
    d = toy_decks.deck(name)
    for section, values in edits.items():
        d[section].update(values)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    return s


def _advisories(s):
    return [a["text"] for a in s.call("deck.advisories")["advisories"]]


# --------------------------------------------------------------- D1-D3
def test_dt_limits_states_the_clocks_and_the_verdict():
    # as shipped: N2 at 1 Torr, the 200 Da ion sets the hard-sphere clock;
    # its 1 ns step sits 6e-5 under the limit and reads within
    s = _session()
    r = s.call(DT)
    core = dt_limits(s.spec)
    assert [x["id"] for x in r["limits"]] == ["rf", "hs"]
    for row, lim in zip(r["limits"], core):
        assert row["recommended_ns"] == lim["recommended_ns"]
        assert row["flag_above_ns"] == lim["flag_above_ns"]
    hs = r["limits"][1]
    assert hs["mass_da"] == 200.0 and hs["species"] == "200 Da, 1+"
    assert hs["governs"] and not r["limits"][0]["governs"]
    assert r["governs"] == "hs" and r["recommended_ns"] == hs["recommended_ns"]
    assert r["verdict"] == "within" and r["dt_ns"] == 1.0
    assert [o["id"] for o in r["not_in_play"]] == ["sds"]
    assert r["setter"] == {"command": "integration.set", "argument": "dt_ns"}
    # the cross section fixed: the 100 Da ion collides every 9.4 ns, so the
    # 1 ns step is over the hard-sphere flag, and only that row is over
    s = _session(collisions={"sigma_model": "fixed"})
    r = s.call(DT)
    assert r["verdict"] == "over_flag"
    assert [x["over"] for x in r["limits"]] == [False, True]
    assert "over the hard-sphere limit, 0.4709 ns" in r["verdict_text"]
    # in vacuum at 3 ns: above the RF's recommended 2 ns, under its 5 ns flag
    s = _session(collisions={"enabled": False}, integration={"dt_ns": 3.0})
    r = s.call(DT)
    assert r["verdict"] == "above_recommended" and r["governs"] == "rf"
    assert [o["id"] for o in r["not_in_play"]] == ["gas"]
    assert "167 steps per RF period" in r["verdict_text"]
    # SDS: the damping time is a clock, the RF period sets the step
    r = _session(collisions={"model": "sds"}).call(DT)
    assert [x["id"] for x in r["limits"]] == ["rf", "sds"]
    assert r["governs"] == "rf" and r["not_in_play"][0]["id"] == "hs"
    # the r-z lens: no RF and no gas, nothing bounds the step
    r = _session("rz").call(DT)
    assert r["verdict"] == "unbounded" and r["limits"] == []
    assert r["suggest_ns"] is None and r["recommended_ns"] is None
    assert [o["id"] for o in r["not_in_play"]] == ["rf", "gas"]


@pytest.mark.parametrize("rec, want", [
    (0.47087897630717607, 0.47), (0.47, 0.47), (0.479, 0.47),
    (1.0000636333755732, 1.0), (15.981709946377885, 15.0), (2.0, 2.0),
    (0.0999, 0.099)])
def test_suggest_rounds_down_to_two_digits(rec, want):
    assert suggest_step_ns(rec) == want
    assert suggest_step_ns(rec) <= rec


def test_use_then_apply_clears_the_step_advisory():
    # the board's three states over a limit: after integration.set dt_ns
    # suggest_ns the step is within, and the hard-sphere warning is gone
    for edits, left in (({"sigma_model": "fixed"}, 0), ({"gas": "He"}, 1)):
        s = _session(collisions=edits)
        r = s.call(DT)
        assert r["verdict"] == "over_flag"
        assert any("hard-sphere step" in a for a in _advisories(s))
        s.execute("integration.set", {"dt_ns": r["suggest_ns"]})
        assert s.call(DT)["verdict"] == "within"
        assert not any("hard-sphere step" in a for a in _advisories(s))
        assert len(_advisories(s)) == left


def test_dt_limits_refusals():
    with pytest.raises(CommandRefused, match=f"{DT}: no deck is loaded"):
        Session().call(DT)
    s = _session()
    s.spec.source.mz_list = []
    with pytest.raises(CommandRefused,
                       match=f"{DT}: source.mz_list is empty"):
        s.call(DT)
    s = _session()
    s.spec.collisions.sigma_model = "bogus"
    with pytest.raises(CommandRefused, match="sigma_model 'bogus' is unknown"):
        s.call(DT)


# --------------------------------------------------------------------- C1
def _flown(s, mass):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ion_sigma_m2(s.spec.collisions, mass,
                            int(s.spec.source.charge))


@pytest.mark.parametrize("edits, kind, sources", [
    ({}, "fit", ["fit", "fit"]),
    ({"collisions": {"sigma_model": "fixed"}}, "fixed", ["fixed", "fixed"]),
    ({"collisions": {"gas": "He"}}, "fallback", ["fallback", "fallback"]),
    ({"source": {"mz_list": [100.0, 5000.0]}}, "fit",
     ["fit", "EXTRAPOLATED"])])
def test_cross_sections_equal_what_the_kernel_flies(edits, kind, sources):
    s = _session(**edits)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = s.call(XS)
    assert [str(w.message) for w in caught] == []     # no console warning
    assert r["kind"] == kind
    assert [x["source"] for x in r["species"]] == sources
    for row in r["species"]:
        assert row["sigma_m2"] == _flown(s, row["mass_da"])
    assert r["legacy_default"] == (kind == "fallback")
    if kind == "fit":
        assert r["fit"]["gas"] == "N2"
        assert all(x["ccs_A2"] * 1e-20 == pytest.approx(x["sigma_m2"],
                                                        rel=1e-15)
                   for x in r["species"])


def test_cross_sections_say_why_none_is_flown_and_refuse_by_name():
    r = _session(collisions={"model": "sds"}).call(XS)
    assert r["kind"] == "sds" and r["species"] == []
    r = _session("rz").call(XS)
    assert r["kind"] == "off" and r["species"] == []
    with pytest.raises(CommandRefused, match=f"{XS}: no deck is loaded"):
        Session().call(XS)
    s = _session()
    s.spec.collisions.sigma_model = "bogus"
    with pytest.raises(CommandRefused, match="sigma_model 'bogus' is unknown"):
        s.call(XS)
    s = _session()
    s.spec.source.mz_list = []
    with pytest.raises(CommandRefused, match=f"{XS}: source.mz_list is empty"):
        s.call(XS)


# --------------------------------------------------------------------- L1
def test_readouts_name_species_by_label_mode():
    # at 2+, so mass and m/z differ: each species named as ion_label names
    # it in label_mode (the viewer's Name species by), mass by default
    s = _session(source={"charge": 2})
    names = {"mass": ["100 Da, 2+", "200 Da, 2+"],
             "m/z": ["m/z 50 (2+)", "m/z 100 (2+)"]}
    for mode, args in (("mass", {}), ("mass", {"label_mode": "mass"}),
                       ("m/z", {"label_mode": "m/z"})):
        xs = s.call(XS, args)
        assert [r["label"] for r in xs["species"]] == names[mode]
        (hs,) = [r for r in s.call(DT, args)["limits"] if r["id"] == "hs"]
        want = names[mode][[100.0, 200.0].index(hs["mass_da"])]
        assert hs["species"] == want
        assert hs["sentence"].startswith(f"{want}: mean free path")
    for cmd in (DT, XS):
        with pytest.raises(CommandRefused, match="label_mode"):
            s.call(cmd, {"label_mode": "Da"})


# --------------------------------------------------------------------- C2
def _ion_gym_advisories(caught):
    return [str(w.message) for w in caught
            if issubclass(w.category, IonGymAdvisory)]


def test_readouts_raise_no_advisory_and_a_build_still_does(monkeypatch,
                                                           tmp_path):
    # the toy deck in He: the CCS fit does not apply, so it falls back
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))
    s = _session(collisions={"gas": "He"})
    # "always" resets the once-per-text default, so a text an earlier test
    # raised is counted here too
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IonGymAdvisory)
        assert [x["id"] for x in s.call(DT)["limits"]] == ["rf", "hs"]
        assert s.call(XS)["kind"] == "fallback"
        assert sum("does not apply" in a for a in _advisories(s)) == 1
    assert _ion_gym_advisories(caught) == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IonGymAdvisory)
        build_run(s.spec)
    fell = [a for a in _ion_gym_advisories(caught) if "does not apply" in a]
    assert len(fell) == 1, fell


# --------------------------------------------------------------------- T1
def test_total_ions_is_the_count_generate_births_births(tmp_path):
    for masses, n, text in (([100.0, 200.0], 1, "1 × 2 masses"),
                            ([100.0], 3, "3 × 1 mass")):
        s = _session(source={"mz_list": masses, "n_ions": n, "seed": 7})
        t = s.call("deck.values", {"command": "source.set"})["derived"][
            "total_ions"]
        assert t["value"] == s.spec.source.total_ions()[0] == n * len(masses)
        assert t["text"] == text and t["after"] == "n_ions"
        assert t["from"] == ["n_ions", "mz_list"]
        assert len(generate_births(s.spec)) == t["value"]
    # an empty mass list is one block, as generate_births has always taken it
    spec = SimSpec.from_dict(toy_decks.deck("rz_rf"))
    spec.source.mz_list = []
    spec.source.n_ions = 4
    assert spec.source.total_ions() == (4, 1)
    # the births-file check holds the file to the same count
    spec = SimSpec.from_dict(toy_decks.deck("rz_rf"))
    path = tmp_path / "births.csv"
    path.write_text("x,y,z,vx,vy,vz\n" + "0,0,0,1,0,0\n" * 3,
                    encoding="utf-8")
    spec.source.distribution = "file"
    spec.source.births_file = str(path)
    spec.source.seed = 7
    with pytest.raises(ValueError, match=r"n_ions=1 x 2 masses = 2"):
        generate_births(spec)
    path.write_text("x,y,z,vx,vy,vz\n" + "0,0,0,1,0,0\n" * 2,
                    encoding="utf-8")
    assert generate_births(spec).shape == (2, 7)
