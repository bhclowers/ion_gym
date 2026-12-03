"""
The command line reports a user's mistake in one line with exit status 2,
and has --version.

A missing, malformed or refused deck ended in a traceback with status 1,
the same as a crash, and there was no --version.
"""
import json

import pytest

import ion_gym
from ion_gym import cli
from ion_gym.io.paths import repo_root

DECK = repo_root() / "examples" / "ion_funnel_rz.json"


def _error(capsys):
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return err


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"ion-gym {ion_gym.__version__}"


def test_malformed_json_is_a_usage_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    assert cli.main(["validate", str(bad)]) == cli.USAGE_ERROR
    assert "JSONDecodeError" in _error(capsys)


def test_a_deck_without_a_source_block_is_a_usage_error(tmp_path, capsys):
    d = json.loads(DECK.read_text())
    del d["source"]
    p = tmp_path / "nosource.json"
    p.write_text(json.dumps(d))
    assert cli.main(["validate", str(p)]) == cli.USAGE_ERROR
    assert "'source'" in _error(capsys)


def test_validate_passes_a_good_deck(capsys):
    assert cli.main(["validate", str(DECK)]) == 0
    assert "VALID" in capsys.readouterr().out


def test_validate_refuses_what_build_run_refuses(tmp_path, capsys):
    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.physics.sim_build import build_run
    d = json.loads(DECK.read_text())
    d["integration"]["dt_ns"] = -1.0
    p = tmp_path / "negdt.json"
    p.write_text(json.dumps(d))
    assert cli.main(["validate", str(p)]) == 1
    out = capsys.readouterr().out
    assert "INVALID" in out and "REFUSED: integration.dt_ns" in out
    # the same deck is refused by build_run, before anything is built
    with pytest.raises(ValueError, match="integration.dt_ns"):
        build_run(SimSpec.from_json(str(p)))


def test_validate_on_an_unreadable_deck_is_a_usage_error(tmp_path, capsys):
    assert cli.main(["validate", str(tmp_path / "no.json")]) == 2
    assert "cannot open deck" in _error(capsys)
