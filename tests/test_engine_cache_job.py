"""cache.remove (the entries named) and cache.clear (the whole cache) as
jobs.

Pinned here, on synthetic entries in a temporary cache (ION_GYM_CACHE; no
deck is solved or flown):
  * progress gives entries done of the total and a note with the entries
    removed and the bytes freed so far; the result says what was removed;
    a removal is ONE history entry, keys and all;
  * a stop takes effect between entries: the entries not reached are
    left whole, and the result says how many were removed, the bytes
    freed and how many remain;
  * an entry that cannot be fully deleted fails the job loudly
    (refused, naming the path), after every other entry is removed;
  * other commands answer while the purge runs (the web bridge's
    cache.list returns while the job is held mid-purge);
  * a key that is not a cache key refuses before any entry is touched,
    and a run() of either is refused (each is submitted as a job).
"""
import hashlib
import threading

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.io import fa_cache

N_FILES = 3
FILE_BYTES = 1000
WAIT_S = 30


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    root.mkdir()
    monkeypatch.setenv("ION_GYM_CACHE", str(root))
    return root


def _entries(root, n, tag="e"):
    """n synthetic entries of N_FILES files of FILE_BYTES each; their
    keys, sorted (the purge's order)."""
    keys = []
    for i in range(n):
        key = hashlib.sha256(f"{tag}{i}".encode()).hexdigest()[:16]
        d = root / key
        d.mkdir()
        for j in range(N_FILES):
            (d / f"a{j}.npy").write_bytes(bytes(FILE_BYTES))
        keys.append(key)
    return sorted(keys)


def _whole(root, key):
    d = root / key
    return d.is_dir() and sorted(p.name for p in d.iterdir()) == [
        f"a{j}.npy" for j in range(N_FILES)]


def _hook(monkeypatch, before=None, after=None):
    """Wrap fa_cache._purge_tree (one call per entry) with calls before
    and after each entry."""
    real = fa_cache._purge_tree

    def wrapped(path):
        if before is not None:
            before(path)
        out = real(path)
        if after is not None:
            after(path)
        return out
    monkeypatch.setattr(fa_cache, "_purge_tree", wrapped)


def test_progress_result_and_one_history_entry(cache, monkeypatch):
    keys = _entries(cache, 5)
    d = Dispatcher(Session())
    seen = []
    _hook(monkeypatch, before=lambda p: seen.append(d.progress()))
    job = d.submit("cache.remove", {"keys": keys[:4]})
    job.join(WAIT_S)
    assert job.status == "done", job.as_dict()
    # before entry k: k entries done of 4, and the bytes freed so far
    assert [(p["done"], p["total"]) for p in seen] == [(k, 4)
                                                       for k in range(4)]
    assert seen[0]["note"] == "Removed 0 of 4 entries; 0 B freed"
    assert seen[2]["note"] == "Removed 2 of 4 entries; 6 kB freed"
    r = job.result
    assert (r["disk_entries"], r["bytes_freed"], r["remaining"],
            r["stopped"], r["memory_entries"]) == (4, 4 * 3000, 0, False, 0)
    assert r["note"] == "Removed 4 of 4 entries; 12 kB freed."
    # the named entries went; the other stayed whole
    assert [k for k in keys if (cache / k).exists()] == [keys[4]]
    assert _whole(cache, keys[4])
    assert d.session.history == [dict(cmd="cache.remove",
                                      args=dict(keys=keys[:4]))]


def test_a_stop_ends_between_entries_and_leaves_the_rest_whole(
        cache, monkeypatch):
    keys = _entries(cache, 6)
    d = Dispatcher(Session())
    done = []

    def after(path):
        done.append(path)
        if len(done) == 2:
            d.stop("test")
    _hook(monkeypatch, after=after)
    job = d.submit("cache.clear", {})
    job.join(WAIT_S)
    assert job.status == "stopped", job.as_dict()
    r = job.result
    assert (r["disk_entries"], r["total"], r["remaining"], r["stopped"],
            r["bytes_freed"]) == (2, 6, 4, True, 2 * 3000)
    assert r["note"].startswith("Stopped after removing 2 of 6 entries; "
                                "6 kB freed; 4 entries remain, each left "
                                "whole.")
    assert not (cache / keys[0]).exists() and not (cache / keys[1]).exists()
    assert all(_whole(cache, k) for k in keys[2:])


def test_an_entry_not_deleted_fails_the_job_loudly(cache, monkeypatch):
    keys = _entries(cache, 3)
    real = fa_cache._purge_tree
    stuck = str(cache / keys[1])

    def purge(path):
        if path == stuck:
            return {path + "/a0.npy": "PermissionError: denied"}, 0, 0
        return real(path)
    monkeypatch.setattr(fa_cache, "_purge_tree", purge)
    d = Dispatcher(Session())
    job = d.submit("cache.clear", {})
    job.join(WAIT_S)
    assert job.status == "failed"
    assert isinstance(job.error, CommandRefused)
    msg = str(job.error)
    assert "partly cleared" in msg and "2 entries removed" in msg
    assert "could not delete 1 path(s)" in msg and "a0.npy" in msg
    assert not (cache / keys[0]).exists() and not (cache / keys[2]).exists()
    # a refused purge is not recorded as done
    assert d.session.history == []


def test_other_commands_answer_while_the_purge_runs(cache, monkeypatch,
                                                    tmp_path):
    from ion_gym.web.app import Backend
    keys = _entries(cache, 3)
    held, release = threading.Event(), threading.Event()

    def before(path):
        held.set()
        assert release.wait(WAIT_S), "the test never released the purge"
    _hook(monkeypatch, before=before)
    b = Backend(uploads=tmp_path / "uploads")
    status, env = b.submit_job("cache.remove", {"keys": keys})
    assert status == 200, env
    job = b.dispatch.current_job()
    try:
        assert held.wait(WAIT_S)
        answers = []
        t = threading.Thread(target=lambda: answers.append(
            b.command("cache.list", {})))
        t.start()
        t.join(10)
        assert answers, "cache.list waited for the purge"
        status, env = answers[0]
        assert status == 200 and len(env["result"]["entries"]) == 3
    finally:
        release.set()
    job.join(WAIT_S)
    assert job.status == "done" and job.result["disk_entries"] == 3


def test_bad_keys_refuse_before_anything_is_touched(cache):
    keys = _entries(cache, 2)
    d = Dispatcher(Session())
    for name, args in (("cache.clear", {}), ("cache.remove", {"keys": keys})):
        with pytest.raises(CommandRefused, match="runs as a job"):
            d.run(name, args)
    job = d.submit("cache.remove", {"keys": [keys[0], "../victim"]})
    job.join(WAIT_S)
    assert job.status == "failed" and isinstance(job.error, CommandRefused)
    assert "is not a cache entry key" in str(job.error)
    assert all(_whole(cache, k) for k in keys)
