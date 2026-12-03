"""
ion_gym.fa_cache
----------------
Persistence for solved node-centred field grids (build scope item 2).

Design:
  * Big arrays (phi, and the derived V/m fields Ez, Eu the kernel reads) are
    stored as raw .npy so they can be loaded ZERO-COPY via np.load(mmap_mode)
    and indexed directly by the Numba sampler — no deserialisation, shared
    page cache across processes.
  * Metadata (geometry, voltages, symmetry, grid spacing, solver conventions,
    array shapes/dtypes) lives in a JSON sidecar. The CACHE KEY is a hash of
    the canonicalised metadata, so any config change misses the cache
    automatically.
  * Writes are ATOMIC: arrays + sidecar are written to a temp dir and renamed
    into place only once all are complete, so a crashed/half-written entry is
    never visible. Load asserts shape/dtype/key match the sidecar — a
    truncated .npy (which memmaps as silent garbage) is caught, not flown.

Layout:
    <root>/<key>/
        meta.json      # spec + array manifest (shape, dtype, sha256 head)
        phi.npy        # solved potential (nz, nu)  -- for plotting
        Ez.npy, Eu.npy # V/m on the mirror-extended grid -- for the kernel
        Z.npy, Ue.npy  # axes (Ue is the extended transverse axis)

Nothing here imports numba; it just produces memmappable arrays, which
the builders' jitted kernels read in place.
"""

import hashlib
import json
import os
import re
import tempfile
import numpy as np

from ion_gym.io.paths import cache_root

CACHE_VERSION = 2                       # bump to invalidate all entries
# v2: planar bases now solved by the DIRECT engine
# (sparse LU, exact) instead of multigrid (tol-approximate, residual
# ~7e-4 of V_BASIS). Banked mg bases must not be served next to
# direct solves — engine change is a result change.


def _root(root):
    """The cache root a call uses: the caller's, else paths.cache_root()
    resolved NOW (never frozen at import)."""
    return str(cache_root()) if root is None else root


def __getattr__(name):
    # DEFAULT_ROOT is kept as a public name (notebooks 01-05 and V01-V06
    # and internal tools read it) but resolved on every access, so it
    # always agrees with what store/load use.
    if name == "DEFAULT_ROOT":
        return str(cache_root())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------- key / spec
def _canonical(obj):
    """Deterministic JSON for hashing: sorted keys, rounded floats so trivial
    fp noise doesn't fork the cache, arrays -> nested lists."""
    def norm(x):
        if isinstance(x, float):
            return round(x, 10)
        if isinstance(x, (np.floating,)):
            return round(float(x), 10)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.ndarray):
            return [norm(v) for v in x.tolist()]
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        if isinstance(x, dict):
            return {k: norm(x[k]) for k in sorted(x)}
        return x
    return json.dumps(norm(obj), sort_keys=True, separators=(",", ":"))


def spec_key(spec):
    """spec: any JSON-able dict fully describing the solve (geometry, voltages,
    h, symmetry, edge_ghost, solver version...). Returns a short hex key."""
    payload = _canonical({"v": CACHE_VERSION, "spec": spec})
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# The form of a cache key: spec_key's 16 lowercase hex digits. Every entry
# the cache writes is a folder named by one; a name of any other form (a
# path, '..', '.web', the numba kernels) is not an entry.
KEY_FORM = re.compile(r"[0-9a-f]{16}")


def entry_dir(key, root):
    """The folder of the cache entry `key` under the cache root `root`
    (it need not exist). REFUSES (ValueError), by name, a key that is not
    a cache key (16 lowercase hex digits, as spec_key makes them and
    cache.list names them): a key names an entry and is never a path, so
    '/abs', '../x' and '..' cannot reach outside the cache. REFUSES an
    entry folder that is a link: it would lead outside the cache. Every
    function here and in field_io that takes a key from a caller finds its
    folder through this one."""
    if not isinstance(key, str) or KEY_FORM.fullmatch(key) is None:
        raise ValueError(
            f"{key!r} is not a cache entry key: a key is 16 lowercase hex "
            f"digits, as cache.list names them, never a path")
    p = os.path.join(root, key)
    if os.path.islink(p):
        raise ValueError(
            f"cache entry {key} is a link (to {os.path.realpath(p)}), not a "
            f"folder of the cache at {root}; it is not read or removed "
            f"through the cache")
    return p


# ---------------------------------------------------------------- write / read
def _sha_head(a, n=4096):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)[:n].tobytes()).hexdigest()[:16]


def _entry_complete(dest):
    """True when every array meta.json lists is on disk. Unreadable
    meta.json counts as incomplete (the entry cannot be served)."""
    try:
        with open(os.path.join(dest, "meta.json"), encoding="utf-8") as f:
            names = list((json.load(f).get("arrays") or {}))
    except (OSError, ValueError, AttributeError):
        return False
    return all(os.path.exists(os.path.join(dest, n + ".npy"))
               for n in names)


def store(spec, arrays, root=None):
    """Atomically write {name: ndarray} under the spec's key. Returns the key."""
    root = _root(root)
    key = spec_key(spec)
    dest = os.path.join(root, key)
    if os.path.isdir(dest) and os.path.exists(os.path.join(dest, "meta.json")):
        if _entry_complete(dest):
            return key                               # already cached
        # meta.json present but an array it lists is not: a partial entry
        # (e.g. a pre-fix in-place import that crashed). Served as complete
        # it would fail every load; replaced by this solve instead
        fail = remove_tree(dest)
        if fail:
            raise CachePurgeIncomplete(0, 0, fail)
        print(f"fa_cache: entry {key} was INCOMPLETE (arrays listed in "
              f"meta.json missing); replacing it with this solve")
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".{key}.", dir=root)
    ok = False
    lost_race = False
    try:
        manifest = {}
        for name, a in arrays.items():
            a = np.ascontiguousarray(a)
            np.save(os.path.join(tmp, name + ".npy"), a)
            manifest[name] = dict(shape=list(a.shape), dtype=str(a.dtype),
                                  sha_head=_sha_head(a))
        meta = dict(key=key, version=CACHE_VERSION, spec=spec, arrays=manifest)
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        # atomic publish: rename the temp dir into place. os.replace onto an
        # existing dir fails, so only the first writer wins; a concurrent
        # writer's rename raises and we treat the existing entry as valid.
        try:
            os.replace(tmp, dest)
            ok = True
        except OSError:
            if not os.path.exists(os.path.join(dest, "meta.json")):
                raise
            # someone else finished it: theirs is served, ours is a
            # duplicate to remove (it used to be left behind -- a full field
            # copy per lost race, invisible to entries(); review F9)
            ok = lost_race = True
    finally:
        if (lost_race or not ok) and os.path.isdir(tmp):
            fail = remove_tree(tmp)
            if fail:
                print(f"fa_cache: could not remove the unused temp copy "
                      f"{tmp} ({len(fail)} path(s) failed, e.g. "
                      f"{next(iter(fail.items()))}); clear_all removes it")
    return key


def has(key, root=None):
    """True when a complete entry for `key` (16 hex) is on disk at this
    cache version: what load would serve, checked without loading an
    array. A front end reads it to say whether a build came from the
    cache or solved."""
    dest = entry_dir(key, _root(root))
    try:
        with open(os.path.join(dest, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False                  # no entry, or one load would refuse
    return (meta.get("key") == key and meta.get("version") == CACHE_VERSION
            and _entry_complete(dest))


def load(spec_or_key, root=None, mmap=True, names=None):
    """Load a cache entry. Returns (arrays_dict, meta) or (None, None) on miss.
    arrays are memmapped read-only by default (zero-copy). Integrity: the
    sidecar's shape/dtype/sha_head must match each loaded array or it raises."""
    root = _root(root)
    key = spec_or_key if isinstance(spec_or_key, str) and len(spec_or_key) == 16 \
        else spec_key(spec_or_key)
    dest = entry_dir(key, root)
    mpath = os.path.join(dest, "meta.json")
    if not os.path.exists(mpath):
        return None, None
    with open(mpath, encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("key") != key or meta.get("version") != CACHE_VERSION:
        return None, None
    out = {}
    want = names or list(meta["arrays"])
    for name in want:
        p = os.path.join(dest, name + ".npy")
        if not os.path.exists(p):
            raise IOError(f"cache {key}: missing array {name}")
        try:
            a = np.load(p, mmap_mode="r" if mmap else None)
        except (ValueError, OSError, EOFError) as e:
            # numpy raises here if the .npy header promises more bytes than the
            # file holds (truncated write) -- normalise to the cache error type
            raise IOError(f"cache {key}: {name} unreadable ({e}) "
                          f"-- truncated or corrupt entry")
        m = meta["arrays"][name]
        if list(a.shape) != m["shape"] or str(a.dtype) != m["dtype"]:
            raise IOError(f"cache {key}: {name} shape/dtype mismatch "
                          f"(got {a.shape}/{a.dtype}, meta {m['shape']}/{m['dtype']}) "
                          f"-- truncated or corrupt entry")
        # the head hash the docstring promises (it was recorded at store
        # and never checked here, review F5); 4 KB, no copy of a memmap
        if m.get("sha_head") is None or _sha_head(a) != m["sha_head"]:
            raise IOError(f"cache {key}: {name} head hash "
                          f"{'missing' if m.get('sha_head') is None else 'mismatch'}"
                          f" -- corrupt entry; remove it (Cache tab) and "
                          f"re-solve")
        out[name] = a
    return out, meta


def verify(spec_or_key, root=None):
    """Full integrity check (reads arrays, recomputes head sha). Returns bool;
    a missing, truncated, or tampered entry returns False rather than raising."""
    try:
        arrs, meta = load(spec_or_key, root=root, mmap=False)
    except (IOError, OSError):
        return False
    if arrs is None:
        return False
    for name, a in arrs.items():
        if _sha_head(a) != meta["arrays"][name]["sha_head"]:
            return False
    return True


def annotate(spec_or_key, name, label=None, root=None,
             spec_json=None):
    """DESCRIPTIVE provenance: record which named spec
    produced or resolved a cache entry, in a `provenance.json` SIDECAR —
    deliberately not meta.json, which is the validation document and is
    never mutated after publish, and deliberately not the key: names are
    not geometry.  The mapping is many-to-one BY DESIGN (same geometry,
    different voltages or names share one entry), so records accumulate
    as a list; a repeat (name, label) refreshes its timestamp instead of
    duplicating.  Purely cosmetic: nothing reads it for correctness, a
    corrupt sidecar is reported and rebuilt, and an unwritable one warns
    without failing the store/load that triggered it."""
    import time
    key = (spec_or_key if isinstance(spec_or_key, str)
           else spec_key(spec_or_key))
    name = (name or "").strip()
    if not name:
        return                      # nothing to record — not an error
    dest = entry_dir(key, os.path.expanduser(_root(root)))
    if not os.path.isdir(dest):
        return                      # entry gone (cleared mid-flight) — moot
    ppath = os.path.join(dest, "provenance.json")
    recs = []
    if os.path.exists(ppath):
        try:
            with open(ppath, encoding="utf-8") as f:
                recs = json.load(f)
            if not isinstance(recs, list):
                raise ValueError(f"expected a list, got {type(recs).__name__}")
        except (OSError, ValueError) as e:
            print(f"fa_cache: provenance sidecar unreadable for {key} "
                  f"({e}) — rebuilding it (descriptive data only).")
            recs = []
    now = time.strftime("%Y-%m-%d %H:%M")
    for r in recs:
        if r.get("name") == name and r.get("label") == label:
            r["when"] = now
            if spec_json is not None:
                r["spec_json"] = spec_json
            break
    else:
        rec = dict(name=name, label=label, when=now)
        if spec_json is not None:
            rec["spec_json"] = spec_json
        recs.append(rec)
    try:
        fd, tmp = tempfile.mkstemp(dir=dest, prefix=".prov.")
        with os.fdopen(fd, "w") as f:
            json.dump(recs, f, indent=1)
        os.replace(tmp, ppath)
    except OSError as e:
        print(f"fa_cache: could not write provenance for {key} ({e}) — "
              f"the entry works; only the Cache-tab 'produced by' column "
              f"is affected.")


def _iso_time(t):
    """A file time (seconds since the epoch) as ISO 8601 local time with
    its UTC offset, to the second."""
    from datetime import datetime
    return datetime.fromtimestamp(t).astimezone().isoformat(
        timespec="seconds")


def _solve_description(key_spec, precs):
    """(deck, pitch_mm, n_electrodes) of an entry, for a listing.

    deck: the name of the deck that solved the entry, the latest
    provenance record with a descriptor (written at the solve; a deck
    that only reused the entry is recorded without one), else the latest
    record's name, else None. pitch_mm and n_electrodes: from the key's
    own description of the solve when it carries them (the 2-D and r-z
    keys hold the geometry), else from the deck JSON a record carries
    (the 3-D key is a hash), else None."""
    recs = [r for r in precs if isinstance(r, dict)]
    solved = [r for r in recs if r.get("label")] or recs
    deck = solved[-1].get("name") if solved else None
    geo = key_spec if isinstance(key_spec, dict) else {}
    if "mm_per_gu" not in geo:
        def _jsons(rs):
            return [r for r in rs if isinstance(r.get("spec_json"), dict)]
        with_json = _jsons(solved) or _jsons(recs)
        geo = (with_json[-1]["spec_json"].get("geometry") or {}
               if with_json else {})
    pitch = geo.get("mm_per_gu")
    els = geo.get("electrodes")
    return (deck, None if pitch is None else float(pitch),
            len(els) if isinstance(els, list) else None)


def entries(root=None):
    """Inventory of the disk basis cache: a list of dicts, one per entry,
    with key, size in bytes, array count, mtime, and the entry's stored
    spec name/shape when available. Read-only — powers the Cache tab's
    per-item view so a user can see what is on disk and how big each item
    is before deciding what to remove. Never raises on a malformed entry;
    it is reported with what could be read.

    Each row also carries what a cache listing shows, so no front end
    derives it: deck (the deck that solved it), shape (the grid of one
    stored array, nodes per axis), pitch_mm, n_electrodes
    (_solve_description; None when the entry does not record it),
    modified (the folder's time, ISO 8601; reuse rewrites the provenance
    file inside, so this is the last use) and created (meta.json's time,
    written once at the solve; None without one)."""
    root = os.path.expanduser(_root(root))
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p) or name.startswith("."):
            continue
        size, unsized = _tree_bytes(p)
        n_arr = sum(f.endswith(".npy") for _dp, _dn, fn in os.walk(p)
                    for f in fn)
        # unsized_files > 0 means `bytes` is a LOWER BOUND (an
        # unreadable file used to vanish from the count silently)
        mtime = os.path.getmtime(p)
        rec = dict(key=name, bytes=size, unsized_files=unsized,
                   arrays=n_arr, mtime=mtime, modified=_iso_time(mtime),
                   created=None, spec_name=None, shape=None, produced_by=[],
                   deck=None, pitch_mm=None, n_electrodes=None,
                   descriptor=None, has_spec_json=False, problems=[])
        precs, key_spec = [], None
        ppath = os.path.join(p, "provenance.json")
        if os.path.exists(ppath):
            try:
                with open(ppath, encoding="utf-8") as f:
                    precs = json.load(f)
                if not isinstance(precs, list):
                    # a sidecar that parses to something else is as
                    # unreadable as a corrupt one, and is reported so
                    raise ValueError(f"expected a list, got "
                                     f"{type(precs).__name__}")
                rec["produced_by"] = [
                    r.get("name") for r in precs
                    if isinstance(r, dict) and r.get("name")]
                # descriptor + exportability:
                # surface the store-time label and whether a full
                # spec JSON rides in provenance (the Export path).
                labels = [r.get("label") for r in precs
                          if isinstance(r, dict) and r.get("label")]
                rec["descriptor"] = labels[-1] if labels else None
                rec["has_spec_json"] = any(
                    isinstance(r, dict) and r.get("spec_json")
                    for r in precs)
            except (OSError, ValueError) as e:
                # descriptive only, but an unreadable sidecar must not look
                # like an absent one (the Cache tab would call the entry
                # "pre-descriptor"): the row carries the reason
                precs = []
                rec["problems"].append(
                    f"provenance.json unreadable ({type(e).__name__}: {e})")
        meta_p = os.path.join(p, "meta.json")
        if os.path.exists(meta_p):
            try:
                with open(meta_p, encoding="utf-8") as f:
                    meta = json.load(f)
                spec = meta.get("spec", {}) or {}
                rec["spec_name"] = (spec.get("name")
                                    if isinstance(spec, dict) else None)
                arrs = meta.get("arrays", {}) or {}
                if arrs:
                    any_a = next(iter(arrs.values()))
                    rec["shape"] = any_a.get("shape")
                key_spec = spec
                rec["created"] = _iso_time(os.path.getmtime(meta_p))
            except (OSError, ValueError, KeyError, AttributeError) as e:
                # the rest of the row is still reported, with the reason
                rec["problems"].append(
                    f"meta.json unreadable ({type(e).__name__}: {e})")
        rec["deck"], rec["pitch_mm"], rec["n_electrodes"] = \
            _solve_description(key_spec, precs)
        out.append(rec)
    return out


class CachePurgeIncomplete(OSError):
    """A purge that could not delete everything. Raised AFTER
    every deletable entry is gone, carrying what WAS removed and each path
    that was not, so the caller reports a partial purge as partial.
    remaining: entries not attempted because the purge was stopped first
    (each left whole)."""

    def __init__(self, n_removed, bytes_freed, failures, remaining=0):
        self.n_removed = n_removed
        self.bytes_freed = bytes_freed
        self.failures = dict(failures)        # {path: reason}
        self.remaining = int(remaining)
        shown = "; ".join(f"{p} ({w})" for p, w in
                          list(self.failures.items())[:5])
        more = (f" (+{len(self.failures) - 5} more)"
                if len(self.failures) > 5 else "")
        left = (f"; stopped with {self.remaining} entries not attempted "
                f"(left whole)" if self.remaining else "")
        super().__init__(
            f"cache purge incomplete: {n_removed} entries removed "
            f"({bytes_freed / 1e6:.1f} MB); could not delete "
            f"{len(self.failures)} path(s): {shown}{more}{left}")


def _purge_tree(path):
    """Delete a directory tree in ONE walk, sizing each file as it goes:
    (failures, bytes_removed, n_unsized). failures is {path: reason} for
    every file or directory that could NOT be deleted ({} = fully gone; a
    missing tree is already gone). bytes_removed counts the files actually
    deleted (each sized by lstat just before its delete, so a link counts
    as the link, which is what deleting it frees); n_unsized counts files
    deleted that could not be sized first, so bytes_removed is then a lower
    bound. Sizing in the deleting walk replaces a separate sizing walk of
    the same tree."""
    path = str(path)
    failures = {}
    removed = unsized = 0
    if not os.path.lexists(path):
        return failures, removed, unsized
    for dirpath, dirnames, filenames in os.walk(path, topdown=False):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                size = os.lstat(fp).st_size
            except OSError:
                # sized or not, the file is still deleted; a file that
                # cannot be sized makes the freed total a lower bound,
                # which the caller states
                size = None
            try:
                os.remove(fp)
            except OSError as e:
                failures[fp] = f"{type(e).__name__}: {e.strerror or e}"
                continue
            if size is None:
                unsized += 1
            else:
                removed += size
        for d in dirnames:
            dp = os.path.join(dirpath, d)
            if os.path.islink(dp):
                try:
                    os.remove(dp)
                except OSError as e:
                    failures[dp] = f"{type(e).__name__}: {e.strerror or e}"
            elif os.path.isdir(dp) and dp not in failures:
                try:
                    os.rmdir(dp)
                except OSError as e:
                    if not any(k.startswith(dp + os.sep) for k in failures):
                        failures[dp] = (f"{type(e).__name__}: "
                                        f"{e.strerror or e}")
    try:
        os.rmdir(path)
    except OSError as e:
        if not any(k.startswith(path + os.sep) for k in failures):
            failures[path] = f"{type(e).__name__}: {e.strerror or e}"
    return failures, removed, unsized


def remove_tree(path):
    """Delete a directory tree; return {path: reason} for every file or
    directory that could NOT be deleted ({} = fully gone; a missing tree
    is already gone). The reporting counterpart of
    shutil.rmtree(ignore_errors=True), which made failed deletes look
    like successes. (_purge_tree also says how many bytes went.)"""
    return _purge_tree(path)[0]


def _tree_bytes(path):
    """(bytes, n_unsized): total size of the files under `path`, and how
    many could not be sized -- reported, never silently dropped."""
    size = unsized = 0
    for dirpath, _dn, fn in os.walk(path):
        for f in fn:
            try:
                size += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                unsized += 1
    return size, unsized


def remove(key, root=None):
    """Remove ONE cache entry by key. Returns (removed_bool, bytes_freed).
    Selective counterpart to clear_all for the Cache tab. A missing key is
    reported (removed=False), not an error; an entry that cannot be fully
    deleted RAISES CachePurgeIncomplete naming each path (it used to
    report success after rmtree(ignore_errors=True)). A key that is not a
    cache key, or an entry folder that is a link, is REFUSED (ValueError,
    entry_dir): an absolute or '../' key once deleted a folder outside the
    cache."""
    root = os.path.expanduser(_root(root))
    p = entry_dir(key, root)
    if not os.path.isdir(p):
        return False, 0
    failures, freed, unsized = _purge_tree(p)
    if failures:
        raise CachePurgeIncomplete(0, 0, failures)
    if unsized:
        print(f"fa_cache: {unsized} file(s) in {key} could not be sized; "
              f"{freed / 1e6:.1f} MB freed is a lower bound")
    return True, freed


# Folders under the cache root that are NOT cache entries and that
# clear_all keeps. ".web" holds the per-launch token files of running web
# servers (ion_gym.web.launch): clearing the cache must not lock a running
# server's second clients out. (A leading dot already keeps a folder out of
# entries(); clear_all removes dotted folders such as the numba kernels on
# purpose, so this list names the exceptions.)
RESERVED_DIRS = (".web",)


def purge_names(root=None):
    """The folders under `root` that clear_all removes, sorted: every
    directory that is not a link and not in RESERVED_DIRS. Loose files at
    the root are not cache entries and are kept (e.g. sizing's per-machine
    solve_rates.json). [] when the root does not exist."""
    root = os.path.expanduser(_root(root))
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p) or os.path.islink(p):
            continue             # not an entry folder: a file or a link
        if name in RESERVED_DIRS:
            continue             # not a cache entry (RESERVED_DIRS)
        out.append(name)
    return out


class PurgeResult:
    """How a purge (purge_entries) ended. removed: entries deleted whole;
    bytes_freed: their bytes (a lower bound when unsized > 0: files
    deleted that could not be sized); missing: names already gone (or not
    a folder) when reached; remaining: names not attempted because the
    purge was stopped first, each left whole; stopped: whether it was;
    total: the names asked for."""

    def __init__(self, total):
        self.total = int(total)
        self.removed = self.bytes_freed = self.unsized = 0
        self.missing = self.remaining = 0
        self.stopped = False

    def as_dict(self) -> dict:
        return dict(total=self.total, removed=self.removed,
                    bytes_freed=self.bytes_freed, unsized=self.unsized,
                    missing=self.missing, remaining=self.remaining,
                    stopped=self.stopped)


def purge_entries(root, names, on_entry=None, should_stop=None):
    """Delete the entry folders `names` under `root`, one whole entry at a
    time, each in one walk (_purge_tree). Returns a PurgeResult.

    should_stop(): asked BEFORE each entry; True ends the purge there, so
    an entry is never left half deleted by a stop, and the names not
    reached are counted as remaining. on_entry(attempted, total, removed,
    bytes_freed): called after each entry, for progress.

    A name that is a link is not followed or removed and is a failure; a
    name already gone (or not a folder) is counted as missing. An entry
    that cannot be fully deleted does not stop the purge: every other
    entry is still removed, and then CachePurgeIncomplete (an OSError) is
    raised with the counts, each failed path and the remaining count -- a
    failed delete is never counted as removed. The caller validates the
    names (entry_dir for keys a client gave; purge_names for all)."""
    root = os.path.expanduser(_root(root))
    names = list(names)
    r = PurgeResult(len(names))
    failures = {}
    attempted = 0
    for name in names:
        if should_stop is not None and should_stop():
            r.stopped = True
            break
        attempted += 1
        p = os.path.join(root, name)
        if os.path.islink(p):
            failures[p] = ("a link, not an entry folder of the cache; not "
                           "followed or removed")
        elif not os.path.isdir(p):
            r.missing += 1
        else:
            fail, freed, unsized = _purge_tree(p)
            if fail:
                failures.update(fail)
            else:
                r.removed += 1
                r.bytes_freed += freed
                r.unsized += unsized
        if on_entry is not None:
            on_entry(attempted, r.total, r.removed, r.bytes_freed)
    r.remaining = r.total - attempted
    if failures:
        raise CachePurgeIncomplete(r.removed, r.bytes_freed, failures,
                                   remaining=r.remaining)
    return r


def clear_all(root=None):
    """Remove every cached basis set under `root` (purge_names, then
    purge_entries). Returns (n_entries, bytes_freed), counting ONLY
    entries actually deleted. If any entry could not be fully deleted,
    every other entry is still removed and then CachePurgeIncomplete (an
    OSError) is raised with the counts and each failed path -- a failed
    delete is never counted as a purge."""
    root = os.path.expanduser(_root(root))
    r = purge_entries(root, purge_names(root))
    if r.unsized:
        print(f"fa_cache: {r.unsized} file(s) could not be sized; "
              f"{r.bytes_freed / 1e6:.1f} MB freed is a lower bound")
    return r.removed, r.bytes_freed
