"""Concurrent ensembles of independent equilibrium solves on CPU (Item G).

A parameter scan or an ensemble optimization solves ``N`` *independent*
equilibria (different boundaries / ``phiedge`` / profiles).  Each forward
solve runs on the host behind :func:`jax.pure_callback`
(:mod:`vmex.core.implicit`) or directly through
:func:`vmex.core.solver.solve` / :func:`vmex.core.multigrid.solve_multigrid`,
and — crucially — **releases the Python GIL while XLA executes the compiled
iteration lanes**.  A plain :class:`concurrent.futures.ThreadPoolExecutor` over
those independent solves therefore overlaps their XLA execution and gives real
wall-clock speedup, while every result stays *byte-identical* to solving that
input alone (the solves share no mutable state).

Measured strong scaling (10-core host, 8 balanced ``phiedge`` solves): 1.79x
with 2 workers, 3.29x with 8.  The scaling is deliberately sub-linear: XLA
already multithreads *within* one solve, so as the worker count approaches
the core count the per-solve XLA threads contend — the ensemble speedup and
the intra-solve speedup draw from the same cores.  See :doc:`/explanation/architecture`
for the full mechanism study (why threading beats ``pmap`` across forced host
devices and ``vmap`` over the callback here), the honest limits (Amdahl on
imbalanced heterogeneous ensembles; the launch-bound implicit adjoint
overlaps far less than the forward solve), and the multi-GPU design sketch.

This module is a thin, additive concurrency layer: it changes nothing in the
single-solve path (which stays byte-identical) and imposes no new dependency.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Iterable, Sequence

from solvax.parallel import available_cpus
from solvax.parallel import map_independent as map_ensemble


__all__ = [
    "ProcessWorkers",
    "available_cpus",
    "evaluate_problems",
    "finite_difference_gradient",
    "finite_difference_jacobian",
    "map_ensemble",
    "solve_ensemble",
]

_worker_fn: Any = None


def _start_worker(build, cores, gpu, cache_dir, slots) -> None:
    """Pin one spawned worker to its share of the node, then build its function."""
    global _worker_fn
    with slots.get_lock():
        slot = slots.value
        slots.value += 1
    if cores:
        os.sched_setaffinity(0, cores[slot])
    if gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu[slot]
    if cache_dir:
        os.environ["VMEX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    _worker_fn = build()


def _call_worker(item: Any) -> Any:
    return _worker_fn(item)


class ProcessWorkers:
    """A pool of spawned processes, each with its own cores or GPU group.

    ``build`` is a picklable zero-argument factory run once per worker; it
    returns the function ``map`` applies, for example a problem's ``residual``.
    Workers share ``cache_dir`` so only the first compiles.  ``threads`` cores
    are pinned to each worker from the cores this process may use, which also
    sizes XLA's pool.  ``gpus`` lists device ids dealt round-robin, so
    ``gpus=[0, 1], workers=4`` gives two workers per GPU.  A script that
    creates this must guard it with ``if __name__ == "__main__"``.  By default
    there is one worker per GPU in ``gpus``, otherwise one per ``threads`` cores.
    """

    def __init__(self, build: Callable[[], Callable], workers: int | None = None,
                 *, threads: int = 1, gpus: Sequence[int] = (),
                 cache_dir: Any = None) -> None:
        workers = workers or len(gpus) or max(available_cpus() // threads, 1)
        cores: list[list[int]] = []
        if not gpus and hasattr(os, "sched_getaffinity"):
            free = sorted(os.sched_getaffinity(0))
            if workers * threads > len(free):
                raise ValueError(f"{workers} x {threads} exceeds {len(free)} cores")
            cores = [free[i * threads:(i + 1) * threads] for i in range(workers)]
        gpu = [str(gpus[i % len(gpus)]) for i in range(workers)] if gpus else []
        context = multiprocessing.get_context("spawn")
        slots = context.Value("i", 0)
        self._pool = ProcessPoolExecutor(
            workers, mp_context=context, initializer=_start_worker,
            initargs=(build, cores, gpu, cache_dir, slots))

    def map(self, items: Iterable[Any]) -> list[Any]:
        """Apply the workers' function to ``items``, keeping their order."""
        return list(self._pool.map(_call_worker, items))

    def __enter__(self) -> "ProcessWorkers":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._pool.shutdown()


def finite_difference_jacobian(
    fun: Callable[[Any], Any],
    x: Any,
    *,
    method: str = "3-point",
    rel_step: float | None = None,
    workers: int | None = None,
    pool: ProcessWorkers | None = None,
) -> Any:
    """Differentiate an opaque host function with independent parallel probes.

    ``method="3-point"`` (default) is central and second-order accurate;
    ``"2-point"`` is forward and first-order accurate.  ``workers=None`` uses
    :func:`map_ensemble`, while ``workers=1`` is deterministic serial
    execution.  Every probe receives its own copy of ``x`` and ``fun`` must not
    mutate shared state.  With ``pool``, the probes run in that pool's
    processes through its own function, and ``fun`` and ``workers`` are unused.
    """
    import numpy as np

    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional decision vector")
    if method not in ("2-point", "3-point"):
        raise ValueError("method must be '2-point' or '3-point'")
    if rel_step is None:
        rel_step = np.finfo(float).eps ** (0.5 if method == "2-point" else 1.0 / 3.0)
    if not np.isfinite(rel_step) or rel_step <= 0.0:
        raise ValueError("rel_step must be finite and positive")
    step = float(rel_step) * np.maximum(1.0, np.abs(x))

    points: list[np.ndarray] = []
    if method == "2-point":
        points.append(x.copy())
        for j in range(x.size):
            point = x.copy()
            point[j] += step[j]
            points.append(point)
    else:
        for j in range(x.size):
            minus = x.copy()
            plus = x.copy()
            minus[j] -= step[j]
            plus[j] += step[j]
            points.extend((minus, plus))

    if not points:
        points.append(x.copy())
    values = [np.asarray(value, dtype=float).ravel() for value in (
        pool.map(points) if pool else map_ensemble(fun, points, workers=workers)
    )]
    size = values[0].size
    if any(value.size != size for value in values):
        raise ValueError("fun output size changed between finite-difference probes")
    jacobian = np.empty((size, x.size), dtype=float)
    if method == "2-point":
        base = values[0]
        for j in range(x.size):
            jacobian[:, j] = (values[j + 1] - base) / step[j]
    else:
        for j in range(x.size):
            jacobian[:, j] = (values[2 * j + 1] - values[2 * j]) / (2.0 * step[j])
    return jacobian


def finite_difference_gradient(
    fun: Callable[[Any], Any], x: Any, **kwargs: Any
) -> Any:
    """Parallel finite-difference gradient of a scalar host function."""
    return finite_difference_jacobian(fun, x, **kwargs).reshape(-1)


def evaluate_problems(
    problems: Sequence[Any],
    xs: Sequence[Any] | None = None,
    *,
    derivatives: bool = True,
    workers: int | None = None,
    return_exceptions: bool = False,
) -> list[Any]:
    """Evaluate independent problem objects concurrently in input order.

    Use one problem per ensemble or multistart member so each equilibrium cache
    remains local.  ``xs`` defaults to each problem's ``x0``.
    """
    if xs is None:
        xs = [problem.x0 for problem in problems]
    if len(problems) != len(xs):
        raise ValueError("problems and xs must have equal length")

    def _one(item: tuple[Any, Any]) -> Any:
        problem, x = item
        return problem.evaluate(x, derivatives=derivatives)

    return map_ensemble(
        _one,
        list(zip(problems, xs)),
        workers=workers,
        return_exceptions=return_exceptions,
    )


def solve_ensemble(
    inputs: Sequence[Any],
    *,
    workers: int | None = None,
    multigrid: bool = True,
    return_exceptions: bool = False,
    devices: Sequence[Any] | None = None,
    **solve_kwargs: Any,
) -> list[Any]:
    """Solve ``N`` independent :class:`~vmex.core.input.VmecInput` concurrently.

    Threads :func:`vmex.core.multigrid.solve_multigrid` (``multigrid=True``,
    default — runs each input's ``NS_ARRAY`` ladder) or
    :func:`vmex.core.solver.solve` (``multigrid=False``, single grid) over the
    ensemble on CPU, returning the list of
    :class:`~vmex.core.solver.SolveResult` in input order.  Each result is
    byte-identical to solving that input by itself (verified in
    ``tests/test_parallel.py``): the helper only overlaps the solves' XLA
    execution — it does not touch the numerics, the convergence path, or the
    default single-solve code path.

    Extra ``**solve_kwargs`` (e.g. ``verbose``, ``ftol``, ``initial_state``)
    are forwarded unchanged to every solve.  ``workers`` and
    ``return_exceptions`` behave as in :func:`map_ensemble`.  A member that
    exhausts its iteration budget returns its last state with
    ``converged=False`` rather than ending the scan; pass
    ``raise_on_max_iterations=True`` to raise instead.

    ``devices`` deals member ``k`` to ``devices[k % len(devices)]`` with one
    worker per device unless ``workers`` is given, and returns every result
    on ``devices[0]``, so member states stack.  It replaces ``device``, which
    keeps every member on one device.  With neither given, the members are
    dealt over this process's GPUs when it has more than one, the GPU is
    recommended for the first member, the user chose no JAX placement, and no
    other task of a Slurm step without ``jax.distributed`` sees the same GPUs.

    Best speedup comes from a *balanced* ensemble — a parameter scan at fixed
    resolution, where the members share a compiled executable and take a
    similar iteration count.  A heterogeneous ensemble is limited by its
    slowest member (Amdahl); see :doc:`/explanation/architecture`.
    """
    # Imported lazily so importing ``vmex.parallel`` stays cheap and free of a
    # hard import cycle with the solver modules.
    from .multigrid import solve_multigrid
    from .solver import solve

    runner = solve_multigrid if multigrid else solve
    solve_kwargs.setdefault("raise_on_max_iterations", False)
    if devices is None and "device" not in solve_kwargs and inputs:
        devices = _spread_devices(inputs[0], multigrid)
    elif devices is not None and "device" in solve_kwargs:
        raise ValueError("devices replaces device")
    devices = list(devices or [])
    workers = workers or len(devices) or None

    def _one(item: tuple[int, Any]) -> Any:
        k, inp = item
        if not devices:
            return runner(inp, **solve_kwargs)
        return _moved(runner(inp, device=devices[k % len(devices)], **solve_kwargs), devices[0])

    return map_ensemble(
        _one, list(enumerate(inputs)), workers=workers,
        return_exceptions=return_exceptions,
    )


def _spread_devices(inp: Any, multigrid: bool) -> list[Any] | None:
    """This process's GPUs, when ``solve_ensemble`` should spread over them."""
    import re

    import jax

    from .device import _user_selected_placement, recommended_device
    from .errors import notice_once
    from .solver import resolution_from_input

    try:
        gpus = jax.local_devices(backend="gpu")
    except RuntimeError:
        return None
    ns = int(inp.ns_array[-1]) if multigrid and len(inp.ns_array) else None
    if len(gpus) < 2 or _user_selected_placement() or recommended_device(
            resolution_from_input(inp, ns=ns)) != "gpu":
        return None
    tasks = os.environ.get("SLURM_NTASKS_PER_NODE") or os.environ.get("SLURM_NTASKS") or "1"
    if int(re.match(r"\d*", tasks).group() or 1) > 1 and jax.process_count() == 1:
        notice_once("ensemble-shared", (
            f"solve_ensemble keeps every member on one GPU: this Slurm step has {tasks} tasks that "
            f"see the same {len(gpus)} GPUs without jax.distributed. Pass devices=[...] to spread."))
        return None
    notice_once("ensemble-spread", (
        f"solve_ensemble deals the members over this process's {len(gpus)} GPUs, every stage of a "
        "member on its GPU, and returns the results on the first. Pass devices=[...] to choose them "
        "or device=... for one device."))
    return gpus


def _moved(result: Any, device: Any) -> Any:
    """``result`` with its JAX arrays on ``device``; other fields unchanged."""
    import dataclasses

    import jax

    def put(value: Any) -> Any:
        return jax.tree.map(
            lambda leaf: jax.device_put(leaf, device) if isinstance(leaf, jax.Array) else leaf, value)

    return dataclasses.replace(result, **{
        f.name: put(getattr(result, f.name)) for f in dataclasses.fields(result) if f.init})
