# Data layout and path resolution

Every path ion_gym reads or writes is resolved in one module,
`ion_gym.io.paths`; no module hardcodes an absolute path. Where things go
depends on whether ion_gym runs from a **source checkout** (a clone, with
`pyproject.toml` beside the `ion_gym/` package) or from an **installed
package** (`pip install`).

## What ion_gym reads

**Example decks** — `paths.examples_dir()`:
- checkout: `<checkout>/examples/`
- installed: the copy the wheel carries at `ion_gym/examples/`

The web client lists them in I/O › Examples (the engine's
`deck.examples`). Shipped examples are read-only: `deck.save` refuses a
path inside that folder, so save an edited example under a new name.

**User data root** — `paths.data_root()`, the first of these that exists:
1. the folder passed to `paths.set_data_root(...)`;
2. the `ION_GYM_DATA` environment variable;
3. `<checkout>/geometry`;
4. `<checkout>`;
5. `ion_gym/data` inside the package;
6. the `ion_gym` package folder;
7. the current working folder.

For an installed package, items 3 and 4 refer to the package folder.
A folder you name explicitly (items 1 and 2) must exist: it is refused
rather than skipped in favor of the next candidate.
`paths.uploads_dir()` (`<data root>/uploads`) is where the web client's
upload (I/O › Files › Upload…, a deck with its meshes) installs the
meshes, under `decks/`. Set `ION_GYM_DATA`, or call `paths.set_data_root(...)` at the
top of a script or notebook, to keep that data elsewhere.

An STL deck finds its meshes in `geometry.stl_dir`, resolved relative to
the deck file, so a deck and its meshes travel together.

## What ion_gym writes

Per-machine output goes under an **output root**: the checkout root in a
clone, the current working folder for an installed package (never inside
the Python installation).

| Output | Location | Override |
|---|---|---|
| figures and reports | `<output root>/outputs/` (`paths.outputs_dir()`) | — |
| solved fields you save, and their label registry | `<output root>/fields/` (`paths.fields_dir()`) | `ION_GYM_FIELDS` |
| trajectories you save (`*.traj.npz`) | `<output root>/trajectories/` (`paths.trajectories_dir()`) | `ION_GYM_TRAJECTORIES` |

## Preferences

`paths.config_root()` is `ION_GYM_CONFIG` if set, else `~/.ion_gym`. It
holds `preferences.json`: the web client's preferences and panel layout,
as named profiles with one active (`io.preferences`), so they stay the
same from one session to the next. It is kept apart from the cache, so
clearing the cache never loses them. A file ion_gym cannot read is
reported, left as it is, and set aside only when you ask
(Preferences › Profile).

## Caches

`paths.cache_root()` is `ION_GYM_CACHE` if set, else `~/.ion_gym_cache`.
It holds:
- the solved per-electrode fields, keyed by geometry and by the code that
  solves them (`physics.solve_code`), so a deck with unchanged geometry
  loads its fields instead of solving again, and a change to a solver or a
  rasterizer re-solves each cached field once, on first use. Entries
  solved by older code stay on disk until cleared;
- the compiled numba kernels, under `.numba/<key>`, where the key is a hash
  of the physics source, so editing any physics module recompiles every
  kernel rather than leaving a stale one in use. A `NUMBA_CACHE_DIR` you
  set is used instead, with a warning that it is not keyed by the source.

Deleting the cache folder is always safe: fields are re-solved and kernels
recompiled on next use. The web client's field cache dialog (in Solve)
lists, exports, removes and clears the entries (`cache.list`,
`cache.export`, `cache.remove`, `cache.clear`); removing and clearing run
as jobs that can be stopped between entries, each entry left whole.
