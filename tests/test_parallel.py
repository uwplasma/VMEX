"""Concurrent ensemble solves (``vmex.core.parallel``, Item G / issue #41).

The contract of the threaded ensemble helpers is *byte-identical* results:
solving ``N`` independent inputs through a thread pool must reproduce, bit for
bit, the outcome of solving each one alone (the concurrency only overlaps the
GIL-releasing XLA execution windows — it touches no numerics).  These tests
assert exactly that on a varied ensemble, plus the small behavioural surface
(ordering, worker clamping, exception policy).  Strong-scaling *timing* is a
measurement, not a unit test — it lives in ``examples/parallel_ensemble_scan.py``;
the mechanism is explained in ``docs/explanation/architecture.rst``.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vmex.core import parallel
from vmex.core.input import VmecInput
from vmex.core.solver import solve

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"


# A varied, deliberately SMALL ensemble (single grid, modest ns) so the test is
# CI-cheap: solovev (2D ncurr=0), circular_tokamak (2D, more modes) and
# li383_low_res (3D, ncurr=1 / lconm1).
_DECKS = ("solovev", "circular_tokamak", "li383_low_res")


def _small(name: str) -> VmecInput:
    inp = VmecInput.from_file(str(DATA_DIR / f"input.{name}"))
    ns = 11 if name == "solovev" else 13
    return dataclasses.replace(
        inp, ns_array=[ns], ftol_array=[1e-11], niter_array=[3000]
    )


def _state_max_abs_diff(a, b) -> float:
    return max(
        float(np.max(np.abs(np.asarray(getattr(a, f)) - np.asarray(getattr(b, f)))))
        for f in ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin")
    )


@pytest.mark.parametrize(
    "workers", [2, pytest.param(4, marks=pytest.mark.full)]
)
def test_solve_ensemble_bit_identical_to_serial(workers):
    """Threaded ``solve_ensemble`` == serial solve, bit for bit, per member."""
    inputs = [_small(d) for d in _DECKS]

    serial = [solve(inp) for inp in inputs]
    ensemble = parallel.solve_ensemble(inputs, workers=workers, multigrid=False)

    assert len(ensemble) == len(serial)
    for name, a, b in zip(_DECKS, serial, ensemble):
        # iteration count and convergence flag identical
        assert int(a.iterations) == int(b.iterations), name
        assert bool(a.converged) == bool(b.converged), name
        # converged state bit-identical (exact zero difference)
        assert _state_max_abs_diff(a.state, b.state) == 0.0, name


@pytest.mark.full
def test_solve_ensemble_multigrid_matches_serial():
    """The default (multigrid) path is likewise bit-identical to a serial run."""
    inp = _small("li383_low_res")
    # a small phiedge scan — the balanced same-structure ensemble use case
    inputs = [
        dataclasses.replace(inp, phiedge=float(inp.phiedge) * m)
        for m in (0.98, 1.0, 1.02)
    ]
    from vmex.core.multigrid import solve_multigrid

    serial = [solve_multigrid(x) for x in inputs]
    ensemble = parallel.solve_ensemble(inputs, workers=3)  # multigrid=True default

    for a, b in zip(serial, ensemble):
        assert int(a.iterations) == int(b.iterations)
        assert _state_max_abs_diff(a.state, b.state) == 0.0


def test_map_ensemble_preserves_order_and_is_serial_at_one_worker():
    """``map_ensemble`` keeps input order; workers=1 is a clean serial loop."""
    items = list(range(10))
    fn = lambda k: k * k  # noqa: E731
    assert parallel.map_ensemble(fn, items, workers=1) == [k * k for k in items]
    assert parallel.map_ensemble(fn, items, workers=4) == [k * k for k in items]
    assert parallel.map_ensemble(fn, []) == []


def test_cpu_count_and_map_come_from_solvax():
    import solvax.parallel

    assert parallel.available_cpus is solvax.parallel.available_cpus
    assert parallel.map_ensemble is solvax.parallel.map_independent


def test_map_ensemble_exception_policy():
    def boom(k: int) -> int:
        if k == 2:
            raise ValueError(f"boom {k}")
        return k

    # default: propagate the first failure (serial-loop semantics)
    with pytest.raises(ValueError, match="boom 2"):
        parallel.map_ensemble(boom, [0, 1, 2, 3], workers=2)

    # return_exceptions=True: one bad member does not abort the batch
    out = parallel.map_ensemble(
        boom, [0, 1, 2, 3], workers=2, return_exceptions=True
    )
    assert out[0] == 0 and out[1] == 1 and out[3] == 3
    assert isinstance(out[2], ValueError)


def test_parallel_module_exposed_as_vmex_attribute():
    import vmex

    assert vmex.parallel is parallel


def test_parallel_finite_difference_and_problem_ensemble():
    """Automatic worker utilities are accurate, ordered, and backend-neutral."""
    from vmex.core.problem import FunctionProblem

    matrix = np.array([[2.0, -1.0], [0.5, 3.0]])
    jacobian = parallel.finite_difference_jacobian(
        lambda x: matrix @ x,
        np.array([0.3, -0.7]),
        workers=None,
    )
    np.testing.assert_allclose(jacobian, matrix, rtol=1e-10, atol=1e-10)
    gradient = parallel.finite_difference_gradient(
        lambda x: 0.5 * x @ matrix.T @ matrix @ x,
        np.array([0.3, -0.7]),
        workers=2,
    )
    np.testing.assert_allclose(gradient, matrix.T @ matrix @ [0.3, -0.7], rtol=1e-9)

    problems = [
        FunctionProblem([float(i)], fun=lambda x, i=i: float((x[0] - i) ** 2))
        for i in range(3)
    ]
    evaluations = parallel.evaluate_problems(problems, workers=None, derivatives=False)
    assert [evaluation.value for evaluation in evaluations] == [0.0, 0.0, 0.0]

    forward = parallel.finite_difference_jacobian(
        lambda x: matrix @ x,
        np.array([0.3, -0.7]),
        method="2-point",
        rel_step=1e-6,
        workers=1,
    )
    np.testing.assert_allclose(forward, matrix, rtol=1e-9, atol=1e-9)
    assert parallel.finite_difference_jacobian(
        lambda x: x, np.array([]), workers=1
    ).shape == (0, 0)

    with pytest.raises(ValueError, match="one-dimensional"):
        parallel.finite_difference_jacobian(np.sum, np.ones((2, 2)))
    with pytest.raises(ValueError, match="method"):
        parallel.finite_difference_jacobian(np.sum, np.ones(2), method="bad")
    with pytest.raises(ValueError, match="finite and positive"):
        parallel.finite_difference_jacobian(np.sum, np.ones(2), rel_step=0.0)
    with pytest.raises(ValueError, match="output size changed"):
        parallel.finite_difference_jacobian(
            lambda x: x[:1] if x[0] > 0.0 else x,
            np.zeros(2),
            workers=1,
        )
    with pytest.raises(ValueError, match="equal length"):
        parallel.evaluate_problems(problems, [problems[0].x0])



class _Doubled:
    """Picklable worker function that also reports the worker's core count."""

    def __call__(self, x):
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
        return np.append(2.0 * np.asarray(x), cores)


def _build_doubled():
    return _Doubled()


def _gpu_env(x):
    return os.environ.get("CUDA_VISIBLE_DEVICES")


def _build_gpu_env():
    return _gpu_env


def test_process_workers_pin_cores_and_match_serial_jacobian():
    """Spawned workers keep order, pin one core each and reproduce the Jacobian."""
    x = np.array([0.3, -0.7])
    with parallel.ProcessWorkers(_build_doubled, 2) as pool:
        rows = pool.map([x, 2 * x])
        jacobian = parallel.finite_difference_jacobian(None, x, pool=pool)
    np.testing.assert_array_equal(rows[1][:2], 4 * x)
    if hasattr(os, "sched_getaffinity"):
        assert [row[2] for row in rows] == [1.0, 1.0]
    np.testing.assert_allclose(jacobian[:2], 2 * np.eye(2), atol=1e-8)


def test_process_workers_deal_gpus_and_refuse_oversubscription(tmp_path):
    with parallel.ProcessWorkers(
        _build_gpu_env, gpus=[7], cache_dir=tmp_path
    ) as pool:
        assert pool.map([0, 1]) == ["7", "7"]
    with parallel.ProcessWorkers(
        _build_doubled, threads=parallel.available_cpus()
    ) as pool:
        assert pool.map([1.0])[0][0] == 2.0
    if hasattr(os, "sched_getaffinity"):
        with pytest.raises(ValueError, match="exceeds"):
            parallel.ProcessWorkers(_build_doubled, 10**6)


def test_worker_start_applies_its_slot_in_process(monkeypatch, tmp_path):
    """The spawned-side setup, run here because coverage cannot see the child."""
    import multiprocessing

    pinned = []
    monkeypatch.setattr(parallel.os, "sched_setaffinity",
                        lambda _pid, cores: pinned.append(cores), raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("VMEX_COMPILATION_CACHE_DIR", "")
    slots = multiprocessing.get_context("spawn").Value("i", 1)
    parallel._start_worker(_build_gpu_env, [[0], [5]], ["0", "3"], tmp_path, slots)
    assert pinned == [[5]] and slots.value == 2
    assert os.environ["VMEX_COMPILATION_CACHE_DIR"] == str(tmp_path)
    assert parallel._call_worker(None) == "3"


def test_solve_ensemble_flags_an_exhausted_member_instead_of_raising():
    """A member out of iterations comes back unconverged; the scan keeps going."""
    from vmex.core.errors import VmecConvergenceError

    inp = dataclasses.replace(_small("solovev"), niter_array=[20])
    (result,) = parallel.solve_ensemble([inp], workers=1, multigrid=False)
    assert not bool(result.converged) and 0 < int(result.iterations) <= 20
    with pytest.raises(VmecConvergenceError):
        parallel.solve_ensemble(
            [inp], workers=1, multigrid=False, raise_on_max_iterations=True)


def test_solve_ensemble_deals_members_to_devices(monkeypatch):
    """``devices`` assigns member k to devices[k % n] with one worker per device."""
    from vmex.core import multigrid

    calls = []
    monkeypatch.setattr(multigrid, "solve_multigrid", lambda inp, **kw: calls.append((inp, kw)) or inp)
    seen = {}
    monkeypatch.setattr(parallel, "map_ensemble", lambda fn, items, **kw: seen.update(kw) or [fn(i) for i in items])
    assert parallel.solve_ensemble(["a", "b", "c"], devices=["d0", "d1"], verbose=False) == ["a", "b", "c"]
    assert [kw["device"] for _, kw in calls] == ["d0", "d1", "d0"] and seen["workers"] == 2
    assert all(kw["verbose"] is False for _, kw in calls)
    with pytest.raises(ValueError, match="devices"):
        parallel.solve_ensemble(["a"], devices=["d0"], device="gpu")
    calls.clear()
    assert parallel.solve_ensemble(["a"], devices=[]) == ["a"] and "device" not in calls[0][1]


def test_solve_ensemble_spreads_over_local_gpus_and_gathers(monkeypatch):
    """Two or more local GPUs and a GPU-sized member: dealt over them, returned on the first.

    ``device=``, ``devices=`` and a JAX placement chosen by the user each keep the
    members where they are.
    """
    import dataclasses

    import jax

    from vmex.core import device as policy, multigrid

    home = jax.devices("cpu")[-1]
    gpus = [SimpleNamespace(platform="gpu", id=k) for k in range(2)]
    real = jax.local_devices
    monkeypatch.setattr(jax, "local_devices", lambda *a, backend=None, **k: gpus if backend == "gpu" else real(*a, **k))
    monkeypatch.setattr(policy, "_user_selected_placement", lambda: False)
    monkeypatch.setattr(policy, "recommended_device", lambda res, gpu=None: "gpu")
    assert parallel._spread_devices(_small("solovev"), True) == (gpus, gpus[0])

    @dataclasses.dataclass(frozen=True)
    class Result:
        state: Any
        iterations: int

    placed = []

    def solve(inp, device=None, **kw):
        placed.append(device)
        return Result(jax.numpy.ones(2), 3)

    monkeypatch.setattr(multigrid, "solve_multigrid", solve)
    monkeypatch.setattr(parallel, "_spread_devices", lambda inp, mg: (gpus, home))
    out = parallel.solve_ensemble([_small("solovev")] * 3, verbose=False)
    assert placed == [gpus[0], gpus[1], gpus[0]]
    assert all(r.state.devices() == {home} and r.iterations == 3 for r in out)
    placed.clear()
    parallel.solve_ensemble([_small("solovev")], device="cpu")
    assert placed == ["cpu"]
    monkeypatch.undo()
    monkeypatch.setattr(policy, "_user_selected_placement", lambda: True)
    monkeypatch.setattr(jax, "local_devices", lambda *a, backend=None, **k: gpus if backend == "gpu" else real(*a, **k))
    assert parallel._spread_devices(_small("solovev"), True) == (None, None)
