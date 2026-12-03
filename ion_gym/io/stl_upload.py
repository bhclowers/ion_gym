"""
stl_upload.py — user-facing STL import for ion_gym.

Design decisions implemented:

(a) The user sets the voxel pitch. ion_gym makes NO assumption about the
    shape or type of optic imported — no feature detection, no pitch
    proposal. What it DOES provide is the COST of the chosen pitch: domain
    (union AABB), grid dims, memory (n_electrode float32 bases), and an
    estimated solve/calc time — so the user picks pitch against real cost,
    plus a units sanity check (extent only).
(b) A coarse preview voxelization catches unit (mm-vs-inch/m) and
    registration errors for pennies before the real solve.
(c) The voltage table rows ARE the fast-adjust voltage vector: row order =
    basis index = the quad_N.stl convention shared with the external export
    path.
(d) Persistence bundle = sim.json + bases/*.npz + geometry/*.stl +
    manifest.json carrying a sha256 content hash over (geometry bytes,
    pitch, domain, symmetry, solver version). Hash mismatch (including a
    solver-version bump) => re-solve; never silently reuse stale bases.

This module is the core (sizing / hash / bundle / spec), front-end-free
and unit-tested in test_stl_upload.py.

It also holds the upload door for a whole deck: install_stl_payload
installs the mesh bytes that arrive with a deck's JSON (the web server's
upload), has_folder_part is the bare-name rule
it and field_io apply, and portable_stl_dir rewrites an installed deck's
mesh folder for saving; bare meshes with no deck are staged one by one
(stage_meshes) at the same content addresses (install_dir), for a deck
made from them later (spec_from_meshes, spec_from_upload). They live
here, not in io.stl_resolve, because
that module is on the solve path (physics.solve_code keys every cached
field on its code).
"""
from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:                    # ruff F821: the "SimSpec" return
    from ion_gym.io.sim_spec import SimSpec   # annotation's name source
    from ion_gym.physics.sizing import SizingProposal  # annotations only
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SOLVER_VERSION = "solver3d/nz1-v51"      # the hand tag; see below


def bundle_solver_version() -> str:
    """The solver identity a bundle's bases are certified against: the
    hand tag plus physics.solve_code's key of the solve-path code, so a
    bundle solved by other code reads as stale (re-solve) without anyone
    having to remember to bump the tag."""
    from ion_gym.physics.solve_code import solve_code_key
    return f"{SOLVER_VERSION}+{solve_code_key()}"


# mesh ingest has ONE owner: STL bytes are parsed through
# stl_resolve.parse_stl_bytes, a deck's files with their declared placement
# through stl_resolve.load_mesh, and trimesh's import through
# stl_resolve._require_trimesh. This module used to call trimesh.load
# itself in three places and carry its own _require_trimesh.
from ion_gym.io.stl_resolve import parse_stl_bytes        # noqa: E402


# ----------------------------------------------- upload door: deck + bytes
# A deck that arrives as bytes with its meshes (the web server's upload)
# is installed here. This code is kept OFF the
# solve path: io.stl_resolve is listed whole in
# physics.solve_code.SOLVE_MODULES, so an edit there re-keys every cached
# field, and an upload fix changes no solve.
def bare_name_problem(name) -> str | None:
    """Why `name` is not a bare file name, or None when it is: not text,
    empty, '.' or '..', a folder part ('/' or '\\'), or a control character
    (U+0000 to U+001F, U+007F: a NUL names no file at all, and the others
    make a name no one can read or type back)."""
    if not isinstance(name, str):
        return f"not text ({type(name).__name__})"
    if name in ("", ".", ".."):
        return "empty" if name == "" else f"{name!r} names a folder"
    if "/" in name or "\\" in name:
        return "a folder part ('/' or '\\')"
    ctrl = sorted({c for c in name if ord(c) < 0x20 or ord(c) == 0x7F})
    if ctrl:
        return ("a control character ("
                + ", ".join(f"U+{ord(c):04X}" for c in ctrl) + ")")
    return None


def has_folder_part(name) -> bool:
    """True when `name` is not a bare file name (bare_name_problem): empty,
    '.' or '..', with a folder part ('/' or '\\'), or with a control
    character. An upload's meshes are installed side by side in one folder
    under their names, so only a bare name is the file the deck will read;
    the upload doors refuse any other, by name and with the reason. THE one
    rule: field_io.import_field_bundle applies it to a field file's
    member names too, and deck.save to the meshes it writes beside a
    deck."""
    return bare_name_problem(name) is not None


def bare_name_problems(names) -> list[str]:
    """Each name that is not a bare file name, with why: ["'x\\x00y.stl'
    (a control character (U+0000))", ...], in the order given."""
    return [f"{n!r} ({bare_name_problem(n)})" for n in names
            if has_folder_part(n)]


def _payload_digest(name_to_sha256):
    """Content address of a mesh set: sha256 over sorted (name, byte-hash)
    pairs. THE one derivation -- computable from raw bytes at install time
    and from a spec's stl_manifest alone at re-load time, which is what
    lets a previously installed deck resolve from its JSON with no bytes
    re-supplied."""
    h = hashlib.sha256()
    for n in sorted(name_to_sha256):
        h.update(n.encode())
        h.update(bytes.fromhex(name_to_sha256[n]))
    return h.hexdigest()


def install_dir(workdir, name_to_sha256) -> Path:
    """The folder a mesh set {file name: sha256} is installed in under
    `workdir`: its content address (_payload_digest, first 16 hex). One
    rule for a deck's meshes (install_stl_payload), a staged mesh (a set
    of one, stage_meshes) and a deck made from staged meshes."""
    return Path(workdir) / _payload_digest(name_to_sha256)[:16]


def _write_if_changed(path: Path, data: bytes) -> None:
    """Write `data` to `path` unless it already holds exactly those bytes:
    an untouched file keeps its mtime, so a deck reading it stays the
    same deck across reloads. Written atomically (a temporary file of its
    own beside it, then os.replace): a reader never sees part of a mesh,
    and two writers never share a file."""
    import os
    from ion_gym.io.sim_spec import create_temp_beside
    if path.exists() and path.read_bytes() == data:
        return
    fd, tmp = create_temp_beside(path)
    done = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        done = True
    finally:
        if not done and os.path.exists(tmp):
            os.remove(tmp)


def install_stl_payload(doc, payload, workdir):
    """Make an in-memory spec DOCUMENT's STL references resolvable by
    materializing the mesh bytes that arrived with it.

    A spec and the meshes it names are ONE unit. Any transport that
    carries bytes without a filesystem path (a browser upload, a message
    body, a notebook string) strands a relative ``stl_dir``: there is no
    anchor, so resolution falls back to the process CWD and the solve
    refuses. This function is that transport's other half -- it takes the
    meshes too and writes them somewhere the spec can point at.

    doc      : the PARSED spec JSON (mutated in place: geometry.stl_dir is
               set to the absolute directory the meshes were written to).
               Operating on the document, not a SimSpec, is deliberate --
               the rewrite must happen BEFORE the spec is built and drawn,
               so no consumer ever sees the unresolvable state.
    payload  : {filename: bytes} of the STL files supplied alongside.
    workdir  : root for materialized decks (caller's choice; no path is
               baked in here). Deck bytes land in a CONTENT-ADDRESSED
               subdirectory, so re-supplying the same deck reuses the same
               directory and the bases cache key (which hashes STL bytes)
               stays stable across loads.

    Returns (directory | None, notes). None means the document declares no
    STL electrodes and nothing was written. REFUSES, by name, when a
    declared mesh is absent from the payload or when supplied bytes do not
    match the document's stl_manifest -- a deck solved from the wrong
    meshes is wrong silently, which is the failure this refuses to allow.
    REFUSES, by name and before anything is written, a mesh name with a
    folder part (has_folder_part): the meshes are installed side by side,
    so such a name would make the deck read a file other than the one
    installed and checked. The note says "verified" only of meshes the
    manifest covers, and names any it does not.
    """
    geom = doc.get("geometry") if isinstance(doc, dict) else None
    if not isinstance(geom, dict):
        if payload:
            raise ValueError(
                f"{len(payload)} STL file(s) supplied with a document that "
                f"has no 'geometry' section to attach them to "
                f"({', '.join(sorted(payload))}) -- a staged assembly or a "
                f"non-spec document is not handled by this door")
        return None, []
    needed = [el.get("stl") for el in geom.get("electrodes", [])
              if isinstance(el, dict) and el.get("stl")]
    if not needed:
        # Not an STL deck. Extra meshes are a visible, reported decision.
        notes = ([f"**ignored {len(payload)} STL file(s):** this deck "
                  f"declares no STL electrodes."] if payload else [])
        return None, notes

    folders = bare_name_problems(dict.fromkeys(needed))
    if folders:
        raise ValueError(
            f"this deck names {len(folders)} mesh file(s) that are not bare "
            f"file names: {', '.join(folders)}. An uploaded deck's meshes "
            f"are installed side by side in one folder, so each electrode's "
            f"stl must be a bare file name; edit those names in the deck "
            f"(and in its stl_manifest) and upload it again")
    manifest = geom.get("stl_manifest") or {}
    missing = [n for n in dict.fromkeys(needed) if n not in payload]
    if missing and not payload:
        # JSON alone. The manifest names every mesh AND its sha256, which
        # fully determines the content address below -- so a deck whose
        # meshes were installed by an earlier load resolves EXACTLY, with
        # every byte re-verified. Not a search, not a guess: either the
        # manifest-addressed directory holds the exact bytes, or refuse.
        if all(n in manifest for n in dict.fromkeys(needed)):
            cand = install_dir(workdir, {n: manifest[n]
                                         for n in dict.fromkeys(needed)})
            if cand.is_dir():
                stale = [n for n in dict.fromkeys(needed)
                         if not (cand / n).exists()
                         or hashlib.sha256(
                             (cand / n).read_bytes()
                         ).hexdigest() != manifest[n]]
                if not stale:
                    geom["stl_dir"] = str(cand.resolve())
                    return cand, [
                        f"**{len(set(needed))} STL file(s) found from a "
                        f"previous install** at `{cand.resolve()}` -- every "
                        f"file re-verified against the spec's manifest; "
                        f"`geometry.stl_dir` now points there."]
    if missing:
        raise FileNotFoundError(
            f"this deck references {len(set(needed))} STL file(s) and "
            f"{len(missing)} did not arrive with it: {', '.join(missing)}"
            f"\n  -> select the spec .json AND its .stl files TOGETHER in "
            f"the picker (Cmd/Ctrl-click; they are one unit -- the upload "
            f"carries bytes, not the folder they sit in). A deck loaded "
            f"this way once resolves from the .json alone afterwards.")

    bad = [n for n in dict.fromkeys(needed)
           if n in manifest
           and hashlib.sha256(payload[n]).hexdigest() != manifest[n]]
    if bad:
        raise ValueError(
            f"STL bytes do not match the spec's stl_manifest for: "
            f"{', '.join(bad)}\n  -> these are not the meshes this deck "
            f"was authored with; re-export the deck or supply the "
            f"matching files")

    # content address over (name, bytes) of exactly the meshes in use --
    # via the SAME function the manifest-only path uses, so the two can
    # never derive different addresses for the same deck
    out = install_dir(workdir, {n: hashlib.sha256(payload[n]).hexdigest()
                                for n in dict.fromkeys(needed)})
    out.mkdir(parents=True, exist_ok=True)
    for n in dict.fromkeys(needed):
        # n is a bare name (refused above otherwise): the file written is
        # the file the deck reads, <stl_dir>/<n>
        _write_if_changed(out / n, payload[n])
    geom["stl_dir"] = str(out.resolve())

    # "verified" is said only of meshes the manifest covers
    unlisted = [n for n in dict.fromkeys(needed) if n not in manifest]
    if not manifest:
        checked = " (spec carries no manifest to verify against)"
    elif unlisted:
        checked = (f"; {len(set(needed)) - len(unlisted)} verified against "
                   f"the spec's manifest, {len(unlisted)} not in the spec's "
                   f"manifest, so unverified: {', '.join(unlisted)}")
    else:
        checked = " and verified against the spec's manifest"
    notes = [f"**{len(set(needed))} STL file(s) installed** to "
             f"`{out.resolve()}`" + checked
             + "; `geometry.stl_dir` in the editor now points there, so "
               "what is displayed is what solves."]
    extra = [n for n in payload if n not in set(needed)]
    if extra:
        notes.append(f"**ignored {len(extra)} unreferenced STL file(s):** "
                     f"{', '.join(sorted(extra))}")
    return out, notes


def portable_stl_dir(doc, cache_root):
    """Make a spec DOCUMENT portable for saving: when geometry.stl_dir
    points inside the app's own mesh cache (`cache_root`, where
    install_stl_payload materializes uploaded meshes), rewrite it to
    "." in the document. The cache path is a fact about ONE machine's
    session, and a saved deck carrying it breaks everywhere else --
    while "." plus the intact stl_manifest is the portable truth: the
    deck resolves beside its meshes on any path load, and resolves from
    the JSON alone through the manifest-addressed reload on the machine
    that installed it. A user-managed absolute stl_dir OUTSIDE the cache
    is a deliberate declaration and is left untouched.

    Mutates doc in place; returns a note string when it rewrote,
    None otherwise. Never touches spec objects -- the LIVE session keeps
    its absolute dir (it must keep solving); only the saved copy is
    normalized.
    """
    geom = doc.get("geometry") if isinstance(doc, dict) else None
    if not isinstance(geom, dict):
        return None
    raw = geom.get("stl_dir")
    if not raw:
        return None
    d = Path(raw)
    if not d.is_absolute():
        return None
    try:
        d.resolve().relative_to(Path(cache_root).resolve())
    except ValueError:
        return None            # user-managed absolute dir: theirs, kept
    geom["stl_dir"] = "."
    return PORTABLE_NOTE


# portable_stl_dir's note: a deck saved as one file (a download) whose
# meshes stay in this machine's mesh cache
PORTABLE_NOTE = ('stl_dir rewritten to "." for portability (it pointed into '
                 'this machine\'s mesh cache); keep the .stl files with the '
                 'saved JSON, or reload the JSON alone on this machine and '
                 'the meshes resolve by manifest')


# ------------------------------------------------- staged meshes (no deck)
# Bare meshes that arrive with no deck (the web server's mesh upload) are
# staged one by one: each is installed as a mesh set of one, at the content
# address install_dir gives it, so a front end refers to it by (file name,
# sha256) alone and the engine finds and re-verifies the bytes from that.
def staged_path(workdir, filename, sha256) -> Path:
    """Where the staged mesh `filename` with these bytes (sha256) lives
    under `workdir`. REFUSES (ValueError, naming it) a name that is not a
    bare file name (has_folder_part) and a place that resolves outside
    `workdir` (a linked folder): the front ends refuse such names first,
    and this holds for any other caller."""
    problem = bare_name_problem(filename)
    if problem is not None:
        raise ValueError(f"staged mesh {filename!r}: {problem}; a staged "
                         f"mesh is named by a bare file name")
    p = install_dir(workdir, {filename: sha256}) / filename
    root = Path(workdir).resolve()
    if not p.resolve().is_relative_to(root):
        raise ValueError(f"staged mesh {filename!r}: its place {p} resolves "
                         f"to {p.resolve()}, outside the staging folder "
                         f"{root}")
    return p


def stage_meshes(files, workdir) -> List[dict]:
    """Stage bare meshes: `files` is [(bare file name, bytes)]. Each is
    read as an STL (load_mesh_bytes) and, when it reads, installed at
    staged_path; one that does not read is not written, and its row says
    why (a front end strikes that file, not the whole upload). Returns
    one row per file, in the order given: {file, sha256, staged, faces
    (or None), reason (None when staged)}. The caller has refused a name
    with a folder part (has_folder_part) and a name sent twice; a name
    with one is REFUSED here too (ValueError, naming each), before any
    file is written."""
    bad = bare_name_problems(name for name, _data in files)
    if bad:
        raise ValueError(f"stage_meshes: mesh name(s) that are not bare file "
                         f"names: {', '.join(bad)}; nothing was staged")
    rows = []
    for name, data in files:
        sha = hashlib.sha256(data).hexdigest()
        try:
            info = load_mesh_bytes(name, data)
        except ValueError as e:
            # parse_stl_bytes' refusal of bytes that are not a sound mesh
            # (no triangles, an open surface, ...), kept as this file's row
            rows.append(dict(file=name, sha256=sha, staged=False, faces=None,
                             reason=str(e)))
            continue
        p = staged_path(workdir, name, sha)
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_if_changed(p, data)
        rows.append(dict(file=name, sha256=sha, staged=True,
                         faces=int(info.n_faces), reason=None))
    return rows


# the name of a deck made from meshes when none is given: one generic name,
# never read from the files. A prefix the file names share is no name:
# numbered files ("003_E1", "038_E36") share only "0".
DEFAULT_MESH_DECK_NAME = "user_mesh_deck"


# ------------------------------------------------------------- mesh info
@dataclass
class MeshInfo:
    name: str                 # electrode label (defaults to file stem)
    filename: str
    data: bytes               # raw STL bytes (hash + bundle source)
    n_faces: int
    aabb_min: np.ndarray      # (3,) mm (as-authored units, assumed mm)
    aabb_max: np.ndarray

    @property
    def extent(self):
        return self.aabb_max - self.aabb_min


def load_mesh_bytes(filename: str, data: bytes) -> MeshInfo:
    m = parse_stl_bytes(data, name=f"uploaded STL {filename!r}")
    lo, hi = np.asarray(m.bounds[0], float), np.asarray(m.bounds[1], float)
    return MeshInfo(name=Path(filename).stem, filename=filename, data=data,
                    n_faces=len(m.faces), aabb_min=lo, aabb_max=hi)


# a mesh whose box starts within this distance of 0 on every axis is said
# to start at 0, 0, 0 (a CAD export writes a part frame's corner as 0 or
# as float noise around it)
ORIGIN_TOL_MM = 1e-6


def length_text(v: float) -> str:
    """A length in mm as the mesh table and the units line write it: one
    decimal from 1 mm up, three significant digits below (a mesh read in
    the wrong units is small, and one decimal would round it to 0)."""
    v = float(v)
    return f"{v:.1f}" if abs(v) >= 1.0 else f"{v:.3g}"


def extent_text(ext) -> str:
    """'1.8 × 1.8 × 6.0': a box's three sides (mm, length_text)."""
    return " × ".join(length_text(v) for v in ext)


def meshes_box(meshes: List[MeshInfo]):
    """(lo, hi) of the meshes' boxes together (mm, as exported)."""
    return (np.min([m.aabb_min for m in meshes], axis=0),
            np.max([m.aabb_max for m in meshes], axis=0))


def all_start_at_origin(meshes: List[MeshInfo]) -> bool:
    """True when every mesh's box starts at 0, 0, 0 (ORIGIN_TOL_MM): a
    fact measured from the files, stated, never read as a diagnosis."""
    return bool(meshes) and all(
        bool(np.all(np.abs(m.aabb_min) <= ORIGIN_TOL_MM)) for m in meshes)


def units_line(meshes: List[MeshInfo]) -> str:
    """What the meshes span together, and that it is read as
    millimeters (the one unit convention); when every mesh's box starts
    at 0, 0, 0, that fact too. 'Together the meshes span 7.8 × 7.8 × 6.0
    mm, read as millimeters.'"""
    if not meshes:
        raise ValueError("units_line: no meshes")
    lo, hi = meshes_box(meshes)
    span = extent_text(hi - lo)
    if len(meshes) == 1:
        line = f"The mesh spans {span} mm, read as millimeters"
        origin = "; its extent starts at 0, 0, 0."
    else:
        line = f"Together the meshes span {span} mm, read as millimeters"
        origin = "; every mesh's extent starts at 0, 0, 0."
    return line + (origin if all_start_at_origin(meshes) else ".")


# --------------------------------------------------------- sizing proposal
# ONE cost model: stl_upload used to carry its OWN
# SizingProposal + propose_sizing with a "rough SOR estimate" that (a)
# used the wrong solver's constants and (b) carried a spurious extra
# `/ 1e3` factor — so an STL import estimated 1000x too FAST (a
# 274 M-voxel import read 2.8 min here while the real solve status bar
# read ~48 h from sizing.py's estimator). Two cost models is one too
# many; the duplicate is deleted and this delegates to
# sizing.propose_sizing_from_aabbs, the SAME authority sizing_for /
# build_run's status bar use. The STL readout and the solve estimate now
# agree by construction, on the corrected multigrid throughput.


# the vacuum around a deck made from meshes, on every side, unless the
# caller names another: a named default for every mesh set, shown and
# editable where the pitch is set
DEFAULT_MARGIN_MM = 2.0


def propose_sizing(meshes: List[MeshInfo], *, pitch: float,
                   margin_mm: float = DEFAULT_MARGIN_MM) -> SizingProposal:
    """Domain from the union AABB + margin, and the SOLVE-TIME / memory
    COST at the user's chosen pitch, via the one shared estimator
    (sizing.propose_sizing_from_aabbs). Makes NO assumption about the
    optic — no feature detection, no pitch proposal: the pitch has no
    default (it had 0.5 mm, a proposal). The user sets the pitch; this
    only reports what it will cost. The domain is the 3-D one a deck made
    from these meshes gets (spec_from_upload); a 2-D deck's own cost is
    sim_build.sizing_for of that deck."""
    if not meshes:
        raise ValueError("no meshes loaded")
    from ion_gym.physics.sizing import propose_sizing_from_aabbs \
        # deferred to call time (io stands below physics)
    return propose_sizing_from_aabbs(
        [m.aabb_min for m in meshes], [m.aabb_max for m in meshes],
        len(meshes), pitch=float(pitch), margin_mm=margin_mm)


# --------------------------------------------------------------- manifest
def manifest_hash(meshes: List[MeshInfo], pitch: float,
                  domain_min, domain_max, symmetry: Optional[dict] = None,
                  solver_version: Optional[str] = None) -> str:
    """sha256 over everything that invalidates a solved basis set.
    Meshes are sorted by name so upload order never changes the key.
    solver_version None = this installation's bundle_solver_version()."""
    if solver_version is None:
        solver_version = bundle_solver_version()
    h = hashlib.sha256()
    for m in sorted(meshes, key=lambda m: m.name):
        h.update(m.name.encode())
        h.update(m.data)
    h.update(f"{pitch:.9g}".encode())
    h.update(np.asarray(domain_min, float).tobytes())
    h.update(np.asarray(domain_max, float).tobytes())
    h.update(json.dumps(symmetry or {}, sort_keys=True).encode())
    h.update(solver_version.encode())
    return h.hexdigest()


def save_bundle(dirpath, spec_json: str, meshes: List[MeshInfo],
                bases: Dict[str, np.ndarray], sizing: SizingProposal,
                symmetry: Optional[dict] = None) -> Path:
    """Write the portable unit: sim.json + geometry/ + bases/ + manifest.
    Move the folder (or zip it) and ion_gym elsewhere reproduces the run
    without re-solving — the manifest hash certifies the bases were solved
    from these meshes, this grid and this solver code. The bases are
    stored at full precision (float64), so the round trip is exact; they
    were float32, which the certification did not say."""
    d = Path(dirpath)
    (d / "geometry").mkdir(parents=True, exist_ok=True)
    (d / "bases").mkdir(exist_ok=True)
    (d / "sim.json").write_text(spec_json, encoding="utf-8")
    for m in meshes:
        (d / "geometry" / m.filename).write_bytes(m.data)
    for name, arr in bases.items():
        np.savez_compressed(d / "bases" / f"{name}.npz",
                            basis=np.asarray(arr, np.float64))
    version = bundle_solver_version()
    man = dict(
        hash=manifest_hash(meshes, sizing.pitch, sizing.domain_min,
                           sizing.domain_max, symmetry, version),
        solver_version=version, basis_dtype="float64", pitch=sizing.pitch,
        domain_min=list(map(float, sizing.domain_min)),
        domain_max=list(map(float, sizing.domain_max)),
        dims=list(sizing.dims), symmetry=symmetry or {},
        electrodes=[m.name for m in sorted(meshes, key=lambda m: m.name)],
        created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return d


def load_bundle(dirpath):
    """Load a bundle; returns (manifest, meshes, bases, fresh: bool).
    fresh=False (hash mismatch — geometry/pitch/domain/symmetry/solver
    version changed) means the bases are STALE: re-solve, never reuse."""
    d = Path(dirpath)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    # .stl and .STL alike: a case-sensitive glob dropped the shipped
    # upper-case meshes on Linux and macOS, so the hash missed them and
    # the bundle read as stale
    meshes = [load_mesh_bytes(p.name, p.read_bytes())
              for p in sorted((d / "geometry").iterdir())
              if p.suffix.lower() == ".stl"]
    bases = {}
    for p in sorted((d / "bases").glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            bases[p.stem] = z["basis"]
    now = manifest_hash(meshes, man["pitch"], man["domain_min"],
                        man["domain_max"], man.get("symmetry") or {},
                        man.get("solver_version", ""))
    fresh = (now == man["hash"]
             and man.get("solver_version") == bundle_solver_version())
    return man, meshes, bases, fresh


# ------------------------------------------------------------- preview
def preview_pitch(spec):
    """(pitch_mm, note) for the pre-solve raster of `spec`'s route:
    sim_build.preview_pitch, except on the 2-D STL route (stl2d), which
    that leaves at the solve pitch at any size (it prices the 2-D shape
    routes by shape work and the 3-D routes by voxels, and stl2d by
    neither). stl2d's slab is held to the 3-D preview's voxel budget
    (sim_build.PREVIEW_VOXEL_BUDGET), counted in its nodes (sizing_for's
    n_voxels: one layer on a 2-D route), coarsened by the same search and
    stated in the same words: within the budget (the solve pitch, None);
    over it, the pitch that fits and the note that the preview is drawn
    there while the solve keeps its own; refused with the numbers when
    the search finds none."""
    import copy

    from ion_gym.physics import sim_build
    if sim_build.build_route(spec).builder != "stl2d":
        return sim_build.preview_pitch(spec)
    budget = sim_build.PREVIEW_VOXEL_BUDGET
    h = float(spec.geometry.mm_per_gu)
    n = int(sim_build.sizing_for(spec).n_voxels)
    rv = n / budget
    if rv <= 1.0:
        return h, None
    # nodes scale as pitch^-2 on the slab: the first guess is exact up to
    # set_pitch's lattice adjustment, then the search grows it
    hp = float(f"{h * rv ** 0.5:.3g}")
    for _ in range(sim_build.PREVIEW_PITCH_TRIES):
        trial = copy.deepcopy(spec)
        sim_build.set_pitch(trial, hp)
        if sim_build.sizing_for(trial).n_voxels <= budget:
            return hp, (f"electrode preview drawn at {hp:g} mm/gu; the solve "
                        f"uses {h:g} mm/gu. At the solve pitch the preview "
                        f"would be {rv:.1f}x the voxel budget "
                        f"({n / 1e6:.1f}M of {budget / 1e6:.0f}M).")
        hp = float(f"{hp * sim_build.PREVIEW_PITCH_STEP:.3g}")
    raise ValueError(
        f"preview_pitch: no preview pitch up to {hp:g} mm/gu fits the "
        f"preview voxel budget for {spec.name!r} (solve pitch {h:g} mm/gu, "
        f"{n:,} nodes)")


# ------------------------------------------------------------- validation
def mesh_overlap(spec):
    """(overlap, pitch_mm, note): the deck's STL meshes voxelized as its
    route builds them, to find interpenetrating electrodes before a
    solve. overlap is the voxelizer's own refusal, a
    voxelize.ElectrodeOverlap (the pair by electrode number, one node and
    the count of overlapping nodes), or None when clean. Both routes
    voxelize at the preview pitch (preview_pitch: the solve pitch unless
    that is over the preview budget, then coarser, and `note` says so;
    the solve voxelizes again at its own pitch): the 2-D route (stl2d)
    slices as its build does, the 3-D route (stl3d) voxelizes as the
    preview does. Any OTHER refusal of the voxelizer (a mesh that leaves
    no node at this pitch) propagates, and so does a route that is not an
    STL one: a check that did not run is not a clean result."""
    import copy

    from ion_gym.physics import sim_build
    from ion_gym.physics.voxelize import ElectrodeOverlap
    route = sim_build.build_route(spec).builder
    if route == "stl2d":
        from ion_gym.physics.build_stl import stl_masks_2d
        voxelize = stl_masks_2d
    elif route == "stl3d":
        voxelize = sim_build.preview_masks3d
    else:
        raise ValueError(f"mesh_overlap: route {route!r} is not an STL "
                         f"route (stl2d, stl3d); its electrodes are not "
                         f"meshes to voxelize")
    h = float(spec.geometry.mm_per_gu)
    hp, note = preview_pitch(spec)
    sp = spec
    if hp != h:
        sp = copy.deepcopy(spec)
        sim_build.set_pitch(sp, hp)
    try:
        got = voxelize(sp)
    except ElectrodeOverlap as e:
        return e, float(hp), note
    if got is None:
        # preview_masks3d draws nothing over its voxel budget
        raise ValueError(f"mesh_overlap: the meshes were not voxelized at "
                         f"{hp:g} mm (over the preview's voxel budget), so "
                         f"overlapping metal was not checked")
    return None, float(hp), note


def check_mask_overlaps(spec):
    """Detect interpenetrating electrodes. The voxelizer itself REFUSES
    overlapping solids (correct-physics-over-flying-wrong), raising
    ValueError('electrode i overlaps j at node ...'); this wraps that
    refusal into a report the UI can show. Returns [] when clean, else
    [(message,)] describing the collision. One cause can be CAD parts
    exported to STL individually, in PART frames rather than the
    assembly frame. Any OTHER failure of the check propagates: a check
    that did not run is not a clean result. The overlap is recognised by
    its TYPE, voxelize.ElectrodeOverlap -- this matched the word
    'overlaps' in the message. Voxelized as the deck's route builds it
    (mesh_overlap): a 3-D deck was checked on the 2-D route's slab, which
    cuts each mesh at its own centroid."""
    overlap, _h, _note = mesh_overlap(spec)
    return [] if overlap is None else [(str(overlap),)]


# What the 2-D route (stl2d, build_stl.stl_slab_meshes) assumes about the
# meshes, stated where the choice is made: each mesh's section is taken at
# its own centroid's z and solved as unchanging along z.
PLANE_2D_ASSUMPTION = (
    "2-D works in the x–y plane: each mesh is cut across z at its own "
    "centroid, and that section is solved as unchanging along z (the views "
    "draw it over the meshes' z extent). Full 3-D solves the meshes as they "
    "are.")

# The view convention every 3-D deck shares (viz.view_scene.axial_row: z on
# every kind), stated where the meshes are chosen and in their preview: the
# views and Stretch take z as the axial coordinate, whatever the meshes are.
AXIAL_CONVENTION = (
    "Either way the views take z as the axial coordinate, as on every 3-D "
    "deck: export the meshes with their axis along z.")


def spec_from_meshes(meshes: List[MeshInfo], sizing: SizingProposal,
                     stl_dir, *, files: Optional[Dict[str, str]] = None,
                     voltages: Optional[Dict[str, float]] = None,
                     rf_groups: Optional[Dict[str, str]] = None,
                     solve_3d: bool = False,
                     name="stl_upload") -> "SimSpec":
    """A SimSpec on the validated build_stl path (ElectrodeSpec.stl +
    geometry.stl_dir; build_run dispatches on stl presence at
    depth_mm=0) for meshes whose bytes are already in `stl_dir`. Writes
    nothing.

    files: {mesh name: its file under stl_dir}; default each mesh's own
    file name. geometry.stl_manifest carries the sha256 of each mesh's
    bytes under that file, so the deck verifies its meshes on every load
    and, with stl_dir in the uploads folder, the JSON alone finds them
    again (install_stl_payload's manifest reload).

    Frame convention (pinned from stl_masks_2d): the solver grid spans
    (0..width_mm, 0..height_mm); the CAD->build translation of -domain_min
    is DECLARED in geometry.frame_offset_mm and applied at the single
    mesh-ingest point, stl_resolve.load_mesh. Row/basis order = sorted
    electrode names = the quad_N.stl convention. A 2-D deck
    (solve_3d False) takes the assumption PLANE_2D_ASSUMPTION states.
    """
    from ion_gym.io.sim_spec import (SimSpec, ElectrodeSpec, GeometrySpec, SourceSpec,
                          RFGroupSpec)
    from ion_gym.io.stl_resolve import load_mesh
    wd = Path(stl_dir)
    off = -np.asarray(sizing.domain_min, float)
    files = files or {}
    voltages = voltages or {}
    rf_groups = rf_groups or {}
    electrodes, manifest = [], {}
    for m in sorted(meshes, key=lambda m: m.name):
        grp = rf_groups.get(m.name) or None
        f = files.get(m.name, m.filename)
        manifest[f] = hashlib.sha256(m.data).hexdigest()
        electrodes.append(ElectrodeSpec(
            name=m.name, stl=f,
            dc=float(voltages.get(m.name, 0.0)), rf_groups=([grp] if grp else [])))
    # Every distinct group name becomes a real RFGroupSpec so the Voltages
    # tab (which builds its options from geometry.rf_groups) can render and
    # edit it, and _sync_spec round-trips instead of erasing. Amplitude/
    # frequency/phase start at 0 — the USER sets the drive (no assumptions
    # about the optic).
    group_specs = [RFGroupSpec(name=g, amplitude_v=0.0, frequency_hz=0.0,
                               phase_deg=0.0)
                   for g in sorted({g for g in rf_groups.values() if g})]
    ext = np.asarray(sizing.domain_max, float) - np.asarray(
        sizing.domain_min, float)
    geo = GeometrySpec(
        width_mm=float(ext[0]), height_mm=float(ext[1]),
        depth_mm=float(ext[2]) if solve_3d else 0.0,
        # axial_extent_mm is set below from the meshes as INGESTED
        mm_per_gu=float(sizing.pitch), stl_dir=str(wd),
        stl_manifest=manifest,
        # DECLARED (2a.3): the measured CAD->build translation as
        # first-class data (was notes prose only). build = uploaded +
        # frame_offset_mm; plane_mm declarations on this spec are in the
        # BUILD frame.
        frame_offset_mm=[float(v) for v in off],
        electrodes=electrodes, rf_groups=group_specs)
    spec = SimSpec(name=name, geometry=geo, source=SourceSpec())
    if not solve_3d:
        # measured ONCE at spec creation and DECLARED into the JSON (the
        # draw path reads only the declaration): the bodies' BUILD-frame
        # z-span, so 2-D transport views draw finite electrodes; the user
        # can edit it like any other config value. Read through THE mesh
        # ingest point, which applies the declared placement (the
        # offset used to be re-added to native bounds by hand here).
        zs = [load_mesh(spec, el, stl_dir=wd).bounds[:, 2]
              for el in electrodes]
        geo.axial_extent_mm = [float(min(z[0] for z in zs)),
                               float(max(z[1] for z in zs))]
    spec.notes = (f"STL upload: build = uploaded + {off.tolist()} mm "
                  f"(domain_min -> origin), declared in geometry."
                  f"frame_offset_mm and applied at mesh ingest; files on "
                  f"disk ARE the uploaded bytes (manifest hash matches).")
    return spec


def spec_from_upload(meshes: List[MeshInfo], voltages: Dict[str, float],
                     sizing: SizingProposal, workdir,
                     rf_groups: Optional[Dict[str, str]] = None,
                     solve_3d: bool = False,
                     name="stl_upload") -> "SimSpec":
    """Write the meshes' bytes to workdir, each under its own file name,
    and return spec_from_meshes' SimSpec reading them there (with their
    stl_manifest). The files are byte-for-byte the uploaded meshes -- no
    translated build artifacts: placement rides in
    geometry.frame_offset_mm -- so the manifest over the as-uploaded
    bytes describes exactly the files on disk (the copies were once
    translated while the hash covered the originals: two byte-states,
    one hash). A file already holding those bytes is left untouched."""
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    for m in meshes:
        # AS-UPLOADED BYTES ON DISK: no translation is baked into
        # the copies; placement rides in the declaration
        _write_if_changed(wd / m.filename, m.data)
    return spec_from_meshes(meshes, sizing, wd, voltages=voltages,
                            rf_groups=rf_groups, solve_3d=solve_3d, name=name)
