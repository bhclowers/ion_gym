"""Candidate-level parallelism for optimization screens.

An optimization screen evaluates many INDEPENDENT candidates, each of
which solves its own fields and flies its own ensemble. The ensemble
driver already fans the ions of one candidate over a thread pool; the
solve of a planar candidate (a sparse LU factorization) runs on one
core and releases the GIL while it does. Running several candidates at
once therefore overlaps one candidate's solve with another's flight and
keeps every core busy through the whole screen, where a serial loop
over candidates leaves most of them idle during each solve.

Two guarantees make this safe without any change to the evaluators:
  * a seeded flight returns identical results at any worker count
    (the ensemble driver's contract), so splitting the worker threads
    between candidates changes throughput, never numbers;
  * the solve cache publishes each entry atomically (fa_cache.store),
    so two candidates writing different keys cannot corrupt each other,
    and two writing the SAME key leave one valid entry.

Nothing here is physics: the worker split is a session choice, like the
ensemble worker count beside the workbench's Fly button.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from typing import Callable, Optional, Sequence


def split_workers(n_workers: int, n_parallel: int) -> tuple:
    """(candidates at once, flight threads per candidate) for a session
    with n_workers threads in total. n_parallel candidates each fly with
    max(1, n_workers // n_parallel) threads, so the product never exceeds
    n_workers by more than the rounding floor. n_parallel is clamped to
    [1, n_workers]: more concurrent candidates than threads would only
    time-slice."""
    n_workers = int(n_workers)
    if n_workers < 1:
        raise ValueError(f"split_workers: n_workers must be >= 1, "
                         f"got {n_workers}")
    n_parallel = max(1, min(int(n_parallel), n_workers))
    return n_parallel, max(1, n_workers // n_parallel)


def pooled_map(fn: Callable, items: Sequence, *, n_parallel: int,
               on_result: Optional[Callable[[int, object], None]] = None
               ) -> list:
    """fn(item) for every item, up to n_parallel at once, results in
    ITEM ORDER. on_result(index, result) is called on the caller's
    thread as each finishes (completion order), for progress lines.

    Failure is never hidden: the first exception stops submission of
    further items, the items already running finish, and the exception
    is re-raised with the failing item's index in its message chain.
    A KeyboardInterrupt cancels the queued items the same way.
    """
    items = list(items)
    n_parallel = max(1, int(n_parallel))
    if not items:
        return []
    if n_parallel == 1:
        out = []
        for i, it in enumerate(items):
            r = _call(fn, i, it)
            if on_result is not None:
                on_result(i, r)
            out.append(r)
        return out

    results = [None] * len(items)
    pending = {}
    next_i = 0
    pool = ThreadPoolExecutor(max_workers=n_parallel,
                              thread_name_prefix="candidate")
    try:
        while next_i < len(items) and len(pending) < n_parallel:
            pending[pool.submit(_call, fn, next_i, items[next_i])] = next_i
            next_i += 1
        while pending:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in done:
                i = pending.pop(fut)
                r = fut.result()          # re-raises a worker's exception
                results[i] = r
                if on_result is not None:
                    on_result(i, r)
                if next_i < len(items):
                    pending[pool.submit(_call, fn, next_i,
                                        items[next_i])] = next_i
                    next_i += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def _call(fn, i, item):
    try:
        return fn(item)
    except Exception as e:
        raise RuntimeError(f"candidate {i} failed: "
                           f"{type(e).__name__}: {e}") from e
