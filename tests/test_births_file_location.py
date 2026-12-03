"""
A relative births_file is read beside the deck, never from the working
folder (review R-07).

It was looked up in the working folder first, so a same-named file there
silently replaced the deck's ions; the saved deck records only the
relative name, so nothing later revealed it.

A births file that is refused (wrong columns, a value that is not a
number, not UTF-8) is named, never quoted: its header was echoed, so a
deck naming any text file read out its first line.
"""
import traceback

import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec, reflectron_vacuum_spec

HEADER = "x,y,z,vx,vy,vz\n"


def _deck(tmp_path):
    deck_dir = tmp_path / "deck"
    deck_dir.mkdir()
    spec = reflectron_vacuum_spec()
    spec.source.distribution = "file"
    spec.source.births_file = "births.csv"
    spec.source.n_ions = 2
    spec.source.mz_list = [100.0]
    spec.to_json(str(deck_dir / "deck.json"))
    return deck_dir


def test_the_deck_folder_wins_over_the_working_folder(tmp_path,
                                                      monkeypatch):
    from ion_gym.physics.sim_build import generate_births
    deck_dir = _deck(tmp_path)
    (deck_dir / "births.csv").write_text(HEADER + "1,0.1,0,0,0,0\n"
                                         "1,0.2,0,0,0,0\n")
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "births.csv").write_text(HEADER + "5,3,0,0,0,0\n5,3,0,0,0,0\n")
    monkeypatch.chdir(other)
    b = np.asarray(generate_births(SimSpec.from_json(
        str(deck_dir / "deck.json"))))
    assert b[0, 0] == 1.0 and b[0, 1] == pytest.approx(0.1)


def test_missing_beside_the_deck_is_refused_not_found_elsewhere(
        tmp_path, monkeypatch):
    from ion_gym.physics.sim_build import generate_births
    deck_dir = _deck(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "births.csv").write_text(HEADER + "5,3,0,0,0,0\n5,3,0,0,0,0\n")
    monkeypatch.chdir(other)
    with pytest.raises(FileNotFoundError, match="read beside the deck"):
        generate_births(SimSpec.from_json(str(deck_dir / "deck.json")))


def test_a_refused_births_file_quotes_none_of_its_text(tmp_path):
    # the refusal names the file, the columns and the line, never the
    # file's text: a deck can name any text file (the toy r-z lens)
    import json

    from ion_gym.physics.sim_build import generate_births
    from tests.support import toy_decks
    d = toy_decks.deck("rz")
    d["source"].update(distribution="file", births_file="births.csv",
                       n_ions=1)
    deck = tmp_path / "deck.json"
    deck.write_text(json.dumps(d), encoding="utf-8")
    births = tmp_path / "births.csv"
    births.write_text("TOPSECRET,vx\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"header names 2 column\(s\), of "
                                         r"which \['vx'\] are birth") as e:
        generate_births(SimSpec.from_json(str(deck)))
    assert "TOPSECRET" not in str(e.value)
    births.write_text(HEADER + "1,0,SECRETVALUE,0,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2, column 'z' is not a "
                                         "number") as e:
        generate_births(SimSpec.from_json(str(deck)))
    # nor in the traceback a diagnostics report shows (no chained cause)
    assert "SECRETVALUE" not in "".join(traceback.format_exception(e.value))
    births.write_bytes(HEADER.encode() + b"1,0,\xff\xfe,0,0,0\n")
    with pytest.raises(ValueError, match="is not UTF-8 text") as e:
        generate_births(SimSpec.from_json(str(deck)))
    assert "0xff" not in "".join(traceback.format_exception(e.value))
