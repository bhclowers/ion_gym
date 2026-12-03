"""cache.*: the solved-field cache (io.fa_cache): list, export, remove,
clear.

Every command here but cache.list changes files outside the session, so
they are effect commands, which a replayed script skips unless asked.
cache.remove (the entries named) and cache.clear (the whole cache) run as
jobs, one command and one history entry however many entries: a purge
of thousands of entries takes a while, other commands answer meanwhile,
and a stop ends it between entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine.registry import CommandRefused, command


@command("cache.list", query=True)
@dataclass
class List:
    """The disk cache's entries (fa_cache.entries), one row each with what
    a cache listing shows: key; deck (the deck that solved it) and
    produced_by (every deck that used it); shape (grid nodes per axis of
    one stored array), pitch_mm and n_electrodes (null when the entry
    does not record them); bytes; arrays (count); created and modified
    (ISO 8601 with the UTC offset; modified moves on every reuse) and
    mtime (seconds); the descriptor; and any problem reading it. Rows
    are sorted by key. Also the cache root and total_bytes; units gives
    the unit of each quantity."""

    def run(self, session):
        from ion_gym.io import fa_cache
        from ion_gym.io.paths import cache_root
        try:
            inv = fa_cache.entries()
        except OSError as e:
            raise CommandRefused("cache.list", f"the cache is unreadable: "
                                               f"{e}") from e
        return dict(root=str(cache_root()), entries=inv,
                    total_bytes=sum(e["bytes"] for e in inv),
                    units=dict(bytes="B", total_bytes="B", pitch_mm="mm",
                               mtime="s", shape="nodes"))


@command("cache.export", effect=True)
@dataclass
class Export:
    """Export one cache entry as a portable field bundle plus the deck
    JSON that produced it (field_io.export_field_bundle). An entry that
    predates descriptors exports its arrays only (deck None)."""
    key: str = field(metadata={
        "label": "Cache entry",
        "doc": "The field-cache entry to export (cache.list names them).",
        "choices_from": "cache_keys"})
    out_dir: str = field(metadata={
        "label": "Export folder",
        "doc": "Folder the field bundle (.npz) and the deck JSON are "
               "written to; an existing folder (files.folders lists them, "
               "files.make_folder makes one)."})

    def run(self, session):
        from ion_gym.engine.deckfile import save_folder
        from ion_gym.io import fa_cache
        from ion_gym.io.field_io import export_field_bundle
        from ion_gym.io.paths import cache_root
        try:
            # the key first: one that is not a cache key, or names a link,
            # is refused before the export folder is looked at
            fa_cache.entry_dir(self.key, str(cache_root()))
        except ValueError as e:
            raise CommandRefused("cache.export",
                                 f"{type(e).__name__}: {e}") from e
        save_folder("cache.export", self.out_dir)
        try:
            # a key that is not a cache key, or an entry that is a link,
            # is a ValueError (fa_cache.entry_dir), raised before the
            # export folder is made
            npz, deck = export_field_bundle(self.key, self.out_dir)
        except (OSError, ValueError) as e:
            raise CommandRefused("cache.export",
                                 f"{type(e).__name__}: {e}") from e
        return dict(path=str(npz), deck=None if deck is None else str(deck))


@command("cache.remove", effect=True, destructive=True, job=True)
@dataclass
class Remove:
    """Remove the cache entries named, as a job; each one's next build
    re-solves. Every key is checked before any entry is touched: a key
    that is not a cache key, or names a link, refuses the whole removal.
    The in-process caches are kept. Each entry is deleted whole, one
    after another; progress gives entries done of the total and a note
    with the bytes freed so far. A stop takes effect between entries: the
    result says how many were removed, the bytes freed and how many
    remain, each left whole. Returns disk_entries (removed), bytes_freed,
    total (keys named), remaining, missing (already gone), stopped,
    memory_entries (0: none dropped) and note. A removal that fails part
    way is refused with what was removed and each path not deleted, never
    reported as done. One history entry, however many keys."""
    keys: list = field(metadata={
        "label": "Cache entries", "items": str, "choices_from": "cache_keys",
        "doc": "The field-cache entries to delete (cache.list names them); "
               "each one's next build re-solves."})

    def run(self, session):
        return _purge(session, "cache.remove", self.keys)


_SIZE_UNITS = ("B", "kB", "MB", "GB", "TB")


def size_text(n: int) -> str:
    """A byte count in decimal units to three significant figures, as the
    cache listing reads ("4.59 MB", "17.5 kB", "512 B")."""
    v, i = float(n), 0
    while v >= 1000 and i < len(_SIZE_UNITS) - 1:
        v /= 1000
        i += 1
    return f"{int(n)} B" if i == 0 else f"{v:.3g} {_SIZE_UNITS[i]}"


def _entries(n: int) -> str:
    return f"{n:,} entr{'y' if n == 1 else 'ies'}"


def purge_progress_note(removed: int, total: int, freed: int) -> str:
    """A cache purge's progress in words: entries removed of the total
    and the bytes freed so far."""
    return (f"Removed {removed:,} of {_entries(total)}; {size_text(freed)} "
            f"freed")


def purge_note(r, memory_entries: int | None) -> str:
    """How a cache purge ended, in words (r: fa_cache.PurgeResult;
    memory_entries: in-memory entries dropped, None when the purge named
    its entries and left the in-memory caches alone)."""
    if r.total == 0 and memory_entries is not None:
        head = "The disk cache was already empty."
    elif r.stopped:
        head = (f"Stopped after removing {r.removed:,} of "
                f"{_entries(r.total)}; {size_text(r.bytes_freed)} freed; "
                f"{_entries(r.remaining)} remain, each left whole.")
    else:
        head = (f"Removed {r.removed:,} of {_entries(r.total)}; "
                f"{size_text(r.bytes_freed)} freed.")
    parts = [head]
    if r.missing:
        verb = "was" if r.missing == 1 else "were"
        parts.append(f"{_entries(r.missing)} {verb} already gone.")
    if r.unsized:
        parts.append(f"{r.unsized:,} file(s) could not be sized, so the "
                     f"bytes freed are a lower bound.")
    if memory_entries is not None:
        parts.append(f"In-memory fields dropped: {memory_entries:,}.")
    return " ".join(parts)


@command("cache.clear", effect=True, destructive=True, job=True)
@dataclass
class Clear:
    """Purge the whole solved-field cache, as a job: every disk entry AND
    every in-process basis cache (planar, r-z, STL, 3-D compose
    gradients); the next solve recomputes. Each entry is deleted whole,
    one after another; progress gives entries done of the total and a
    note with the bytes freed so far. A stop takes effect between
    entries: the result says how many were removed, the bytes freed and
    how many remain, each left whole. Returns disk_entries (removed),
    bytes_freed, total (entries found), remaining, missing (already
    gone), stopped, memory_entries (in-memory fields dropped) and note. A
    purge that fails part way is refused with what was removed, the
    in-memory count and each path not deleted, never reported as a
    clear."""

    def run(self, session):
        return _purge(session, "cache.clear", None)


def _purge(session, C: str, keys: list | None) -> dict:
    """cache.remove (keys: the entries named) and cache.clear (keys None:
    the whole cache and the in-process caches): delete the entries one
    whole entry at a time (fa_cache.purge_entries), reporting progress
    on the command's own job and stopping between entries when it is
    stopped. Run directly (a script replay, a test), it does the same
    with no progress."""
    from ion_gym.engine.jobs import Progress, own_job
    from ion_gym.io import fa_cache
    from ion_gym.io.paths import cache_root
    root = str(cache_root())
    mem = None
    if keys is None:
        # Only jobs build fields, and a session runs one job at a time, so
        # no build of this session reads these caches while they are
        # dropped; a build in another session of the process keeps the
        # arrays it already holds and at worst solves again.
        mem = _drop_memory_caches()
        names = fa_cache.purge_names(root)
    elif not keys:
        raise CommandRefused(C, "no entries named: give the keys of the "
                                "entries to delete (cache.list names "
                                "them)")
    else:
        try:
            # every key is checked before any entry is touched
            for k in keys:
                fa_cache.entry_dir(k, root)
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        names = list(dict.fromkeys(keys))
    job = own_job(session, C)
    on_entry = should_stop = None
    if job is not None:
        job.latest = Progress(0, len(names),
                              purge_progress_note(0, len(names), 0))

        def on_entry(done, total, removed, freed):
            job.latest = Progress(done, total,
                                  purge_progress_note(removed, total, freed))

        def should_stop():
            return job.stopping
    try:
        r = fa_cache.purge_entries(root, names, on_entry=on_entry,
                                   should_stop=should_stop)
    except OSError as e:
        what = ("not fully removed" if mem is None else
                f"partly cleared: {mem} in-memory entries dropped")
        raise CommandRefused(C, f"{what}; disk cache: {e}") from e
    return dict(disk_entries=int(r.removed), bytes_freed=int(r.bytes_freed),
                total=int(r.total), remaining=int(r.remaining),
                missing=int(r.missing), stopped=bool(r.stopped),
                memory_entries=0 if mem is None else int(mem),
                note=purge_note(r, mem))


def _drop_memory_caches() -> int:
    """Drop every in-process basis cache (planar, r-z, STL, 3-D compose
    gradients); the entries dropped."""
    from ion_gym.physics import build_planar, build_rz, build_stl, \
        build_stl3d
    return (build_planar.clear_memory_cache()
            + build_rz.clear_memory_cache()
            + build_stl.clear_memory_cache()
            + build_stl3d.clear_memory_cache())
