"""
Rewriting the solve-rate records (sizing._store_rates) over an unreadable
file says so.

The store read the existing file to keep other machines' records; an
unreadable or non-mapping file was replaced by {} silently, so every
other machine's records vanished with no message. It is still replaced
(the file is broken), but by name. Records loaded from one cache root
are never written over another's.

The estimate policy: the quote is the median of the records nearest the
grid, each scaled to it; when even the nearest is more than
SOLVE_RATES_FAR times smaller than the grid, the spread of those scaled
times is a range the estimate's text names (two or more records whose
times differ are needed, and the note says so otherwise). A write merges
the file's records (another process's included) with this process's new
ones, each identical record once, the most recent SOLVE_RATES_KEEP kept
by their own times; a record another process trimmed stays trimmed.
Rates files are fixtures in a temporary cache; the toy r-z lens is only
sized, never solved.
"""
import json

import pytest

from ion_gym.physics import sizing


@pytest.mark.parametrize("content,said", [
    ("{not json", "unreadable"),
    ("[1, 2, 3]", "not a mapping"),
], ids=["corrupt", "list"])
def test_rewriting_a_broken_rates_file_is_announced(content, said, tmp_path,
                                                    monkeypatch, capsys):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))
    (tmp_path / sizing.SOLVE_RATES_FILE).write_text(content,
                                                    encoding="utf-8")
    monkeypatch.setattr(sizing, "_RATES", {})
    sizing._store_rates()
    out = capsys.readouterr().out
    assert said in out and sizing.SOLVE_RATES_FILE in out
    stored = json.loads((tmp_path / sizing.SOLVE_RATES_FILE).read_text())
    assert isinstance(stored, dict) and len(stored) == 1


def test_a_good_file_keeps_other_machines(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))
    (tmp_path / sizing.SOLVE_RATES_FILE).write_text(
        json.dumps({"other-machine": {"lu": [[1, 2]], "mg": []}}),
        encoding="utf-8")
    monkeypatch.setattr(sizing, "_RATES", {})
    sizing._store_rates()
    assert capsys.readouterr().out == ""
    stored = json.loads((tmp_path / sizing.SOLVE_RATES_FILE).read_text())
    assert "other-machine" in stored and len(stored) == 2


def test_records_stay_with_their_cache_root(tmp_path, monkeypatch):
    """A process whose first quote ran under another cache root (a test's)
    once wrote that root's records, none, over the real root's history."""
    real, other = tmp_path / "real", tmp_path / "other"
    real.mkdir()
    other.mkdir()
    key = sizing._machine_key()
    history = [dict(n=80_000, when="earlier", basis_s=0.5)]
    (real / sizing.SOLVE_RATES_FILE).write_text(
        json.dumps({key: {"lu": [], "mg": history}}), encoding="utf-8")
    monkeypatch.setattr(sizing, "_RATES", {})
    monkeypatch.setenv("ION_GYM_CACHE", str(other))
    sizing.solve_seconds("mg", 1e6, 2)
    monkeypatch.setenv("ION_GYM_CACHE", str(real))
    sizing.record_solve("mg", 20_000, basis_s=0.4)
    kept = json.loads((real / sizing.SOLVE_RATES_FILE).read_text())[key]
    assert [r["n"] for r in kept["mg"]] == [80_000, 20_000]
    assert not (other / sizing.SOLVE_RATES_FILE).exists()


def _rates(root, monkeypatch, *, lu=(), mg=()):
    """A rates file for this machine in a fresh cache at `root`."""
    monkeypatch.setenv("ION_GYM_CACHE", str(root))
    monkeypatch.setattr(sizing, "_RATES", {})
    monkeypatch.setattr(sizing, "_PENDING", {})
    (root / sizing.SOLVE_RATES_FILE).write_text(json.dumps(
        {sizing._machine_key(): {"lu": list(lu), "mg": list(mg)}}),
        encoding="utf-8")


def test_the_quote_is_the_median_of_the_nearest_records(tmp_path,
                                                        monkeypatch):
    """The nearest record slow, its two neighbours not: the quote is the
    median of the three nearest, scaled, not the nearest alone; a far
    record is not among them; near the grid, no range."""
    recs = [dict(n=20_000, when="a", basis_s=5.0),
            dict(n=19_000, when="b", basis_s=1.0),
            dict(n=21_000, when="c", basis_s=1.2),
            dict(n=2_000_000, when="d", basis_s=90.0)]
    _rates(tmp_path, monkeypatch, mg=recs)
    t, note, rng = sizing.solve_seconds("mg", 20_000, 2)
    each = sorted(2 * sizing._scale(r["basis_s"], 20_000, r["n"],
                                    sizing.MG_BASIS_EXP) for r in recs[:3])
    assert t == pytest.approx(each[1]) and rng is None
    assert ("multigrid: 2 basis solve(s), the median of this machine's 3 "
            "solves nearest in size, scaled (19,000 to 21,000 nodes)") == note


def test_records_far_smaller_than_the_grid_give_a_range(tmp_path,
                                                        monkeypatch):
    """The toy r-z lens (sized only) against LU records about 20 times
    smaller: the median, and the range the estimate's text names; one
    such record: no range, and the note says why; records near the grid:
    the text as before, with no range."""
    from ion_gym.engine.deckfile import sizing_summary
    from ion_gym.io.spec_io import load_any_spec
    from tests.support import toy_decks
    spec = load_any_spec(json.dumps(toy_decks.deck("rz")))
    far = [dict(n=20 + i, when=w, factor_s=f, back_s=0.1)
           for i, (w, f) in enumerate((("a", 10.0), ("b", 40.0),
                                       ("c", 20.0)))]
    _rates(tmp_path, monkeypatch, lu=far)
    s = sizing_summary(spec)
    n, k = s["n_nodes_solved"], s["n_electrodes"]
    each = sorted(sizing._scale(r["factor_s"], n, r["n"], sizing.LU_FACTOR_EXP)
                  + k * sizing._scale(r["back_s"], n, r["n"],
                                      sizing.LU_BACK_EXP) for r in far)
    assert s["est_solve_s"] == pytest.approx(each[1])
    assert s["est_range_s"] == pytest.approx([each[0], each[2]])
    fmt = sizing.fmt_time
    assert s["est_text"] == (f"{fmt(each[1])} (range {fmt(each[0])} to "
                             f"{fmt(each[2])})")
    assert f"est. {s['est_text']}, bases" in s["text"]
    assert (f"the nearest is {n / 22:,.0f}× smaller than this grid, so the "
            f"estimate is a range: their spread, scaled up") in s["rate_note"]
    _rates(tmp_path, monkeypatch, lu=far[:1])
    one = sizing_summary(spec)
    assert one["est_range_s"] is None and "range" not in one["est_text"]
    assert one["rate_note"].endswith(
        "a range needs two or more solves whose times differ")
    _rates(tmp_path, monkeypatch, lu=[dict(r, n=r["n"] + 400) for r in far])
    near = sizing_summary(spec)
    assert near["est_range_s"] is None and "range" not in near["est_text"]
    assert "smaller than this grid" not in near["rate_note"]


def test_a_write_merges_the_records_another_process_wrote(tmp_path,
                                                          monkeypatch):
    """This process writes, another adds a record to the file, this one
    writes again: the file keeps both processes' records, each once, and
    this process holds the merge; the most recent SOLVE_RATES_KEEP stay,
    by their own times. A record another process trimmed from the file
    is not brought back by this process's next write (it held it, and
    the file no longer does): the file keeps the newer ones."""
    import time
    _rates(tmp_path, monkeypatch)
    monkeypatch.setattr(sizing, "SOLVE_RATES_KEEP", 3)
    key, path = sizing._machine_key(), tmp_path / sizing.SOLVE_RATES_FILE

    def another(*ns):
        # another process: reads the file, adds records, keeps the last 3
        doc = json.loads(path.read_text())
        now = time.strftime("%Y-%m-%d %H:%M")
        doc[key]["mg"] = (doc[key]["mg"] + [dict(n=n, when=now, basis_s=0.6)
                                            for n in ns])[-3:]
        path.write_text(json.dumps(doc), encoding="utf-8")

    sizing.record_solve("mg", 20_000, basis_s=0.4)
    another(30_000)
    sizing.record_solve("mg", 40_000, basis_s=0.8)
    kept = json.loads(path.read_text())[key]["mg"]
    assert [r["n"] for r in kept] == [20_000, 30_000, 40_000]
    assert sizing._load_rates(sizing._rates_path())["mg"] == kept
    sizing.record_solve("mg", 50_000, basis_s=1.0)
    kept = json.loads(path.read_text())[key]["mg"]
    assert [r["n"] for r in kept] == [30_000, 40_000, 50_000]
    # the other process trims 30,000 and 40,000, which this one holds
    another(60_000, 70_000)
    sizing.record_solve("mg", 80_000, basis_s=1.2)
    kept = json.loads(path.read_text())[key]["mg"]
    assert [r["n"] for r in kept] == [60_000, 70_000, 80_000]
    # a record with no readable time sorts as the oldest: trimmed first
    doc = json.loads(path.read_text())
    doc[key]["mg"].append(dict(n=90_000, when="later", basis_s=1.0))
    path.write_text(json.dumps(doc), encoding="utf-8")
    sizing.record_solve("mg", 100_000, basis_s=1.4)
    kept = json.loads(path.read_text())[key]["mg"]
    assert [r["n"] for r in kept] == [70_000, 80_000, 100_000]
