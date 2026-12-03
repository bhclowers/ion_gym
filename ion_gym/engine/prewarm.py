"""Startup prewarm for the interactive front ends (the web server and the
MCP server).

Telemetry hang dumps (9 pulse-stale events) split
three ways: 5x the numba dispatcher compiling / cache-loading the r-z
kernel on the FIRST fly (importlib._path_stat under load_overload), 3x
scipy splu factorizing a large grid (that IS the solve; the app's Fly
path already runs it on a worker thread), and 1x pe_figure_3d stuck in a
lazy plotly import. The compile and import classes are pure first-use
cost: they recur every time the kernel cache is invalidated (fresh
container, any kernel signature change) and land as a 15-60 s freeze on
whatever thread first touches them.

This module pays those costs in a background daemon thread at startup,
on a postage-stamp problem, so the first user click finds warm kernels
and loaded modules. It changes no physics and no numbers: the same
compilations happen either way; only WHEN moves.

A flight started while the prewarm compiles is safe and correct: numba
compiles, and loads from its disk cache, under one process-wide compiler
lock and looks the signature up again once it holds the lock, so a
flight that needs a kernel the prewarm is compiling waits for that
compile and then reuses it (it never compiles the kernel twice or runs a
half-built one). Nothing else is shared but the field caches, keyed by
geometry, so the prewarm's throwaway deck and the user's deck never
meet.

What the prewarm prints is tagged with the output source "prewarm"
(io.telemetry.output_source), so a front end that shows the engine's
output (the web server's log events) can tell its lines from the user's
build.

Not handled here: the splu class (genuine compute, already off the UI
thread on the Fly path) and the PE tabs' on-UI-thread compute() wiring
(it should adopt the app's existing worker+poll
pattern, but that touches the two-parent-Bokeh history).
"""
import sys
import threading
import time
import traceback

from ion_gym.io.telemetry import output_source

# the output source what the prewarm prints carries
SOURCE = "prewarm"
# the prewarm thread's name
THREAD_NAME = "ion_gym-prewarm"


def _tiny_rz_spec():
    """Smallest r-z deck that exercises the flight kernel signatures:
    2 x 1 mm at 0.2 mm/gu (11 x 6 nodes), one electrode, one ion, 0.05 us.
    Values are warm-up scaffolding, not physics choices — nothing is
    measured on this deck."""
    from ion_gym.io.sim_spec import (SimSpec, GeometrySpec, ElectrodeSpec,
                                     ShapeSpec, SourceSpec, CollisionSpec,
                                     IntegrationSpec, SymmetrySpec)
    return SimSpec(
        name="prewarm (throwaway)",
        geometry=GeometrySpec(
            width_mm=2.0, height_mm=1.0, mm_per_gu=0.2,
            symmetry=SymmetrySpec(coords="rz"),
            electrodes=[ElectrodeSpec(name="w", dc=-1.0, shapes=[ShapeSpec(
                type="rect", params={"x_mm": 0.8, "y_mm": 0.6,
                                     "width_mm": 0.4, "height_mm": 0.2})])]),
        source=SourceSpec(n_ions=1, distribution="point", x0_mm=0.1,
                          y0_mm=0.1, z0_mm=0.0, axis="x",
                          direction=[1.0, 0.0, 0.0], ke_lo=1.0, ke_hi=1.0,
                          mz_list=[100.0]),
        collisions=CollisionSpec(enabled=False),
        integration=IntegrationSpec(dt_ns=1.0, t_max_us=0.05, rec_every=1))


def prewarm(verbose: bool = True) -> bool:
    """Compile the r-z flight kernels and import plotly, synchronously.
    Says when it starts and how long it took (verbose). Returns True when
    it finished, False when it failed. A failure is never silent: a
    WARNING line with the exception's type and message, then its
    traceback, go to stderr (a broken prewarm must be visible, not a
    mystery slow first click), and the caller keeps running."""
    with output_source(SOURCE):
        t0 = time.time()
        if verbose:
            print("[prewarm] compiling the r-z flight kernels and loading "
                  "plotly in the background", file=sys.stderr, flush=True)
        try:
            from ion_gym.physics.sim_build import build_run
            spec = _tiny_rz_spec()
            _model, fly, _cols, _births = build_run(spec, verbose=False)
            fly(0)                               # compiles _fly_rec_full
            import plotly.graph_objects  # noqa: F401  (pe_figure_3d's import)
        except Exception as e:                    # noqa: BLE001 — reported,
            # not swallowed: prewarm runs on a daemon thread where an
            # uncaught exception dies invisibly; printing the cause and its
            # traceback IS the surfacing. The front end remains fully
            # functional (the first flight just pays the compile), so this
            # must never take it down.
            print(f"WARNING [prewarm] FAILED after {time.time() - t0:.1f} s "
                  f"({type(e).__name__}: {e}); the first flight or figure "
                  f"will pay the compile/import cost instead",
                  file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            return False
        if verbose:
            print(f"[prewarm] r-z kernels compiled + plotly loaded in "
                  f"{time.time() - t0:.1f} s (background; the first flight "
                  f"will not pay this)", file=sys.stderr, flush=True)
        return True


def start_prewarm_thread() -> threading.Thread:
    """Start prewarm() on a daemon thread and return at once (the thread,
    for tests). The caller is never delayed: nothing here waits for it."""
    t = threading.Thread(target=prewarm, name=THREAD_NAME, daemon=True)
    t.start()
    return t
