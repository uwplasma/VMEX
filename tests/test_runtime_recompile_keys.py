"""Lane recompile keys of :class:`vmex.core.solver.SolverRuntime`.

Pins the perf contract that host loop-driver configuration never keys a lane
recompile, with lower-only checks and a small compiled-loop regression:

- ``nstep`` (print cadence) and ``time_step0`` (initial DELT) are call
  arguments of ``_run_loop``/``_initial_carry``, NOT runtime fields — as
  static pytree meta they forced a full lane recompile for a changed print
  cadence or initial time step;
- ``ftol`` is a traced data scalar (read inside the trace only in exact
  comparisons), so two runtimes differing only in tolerance share one
  structural key and one lowering, bit-exactly.
"""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from vmex.core import solver
from vmex.core.input import VmecInput

DECK = Path(__file__).resolve().parents[1] / "examples" / "data" / "input.solovev"


@pytest.fixture
def _cpu_lane():
    """Pin the CPU: the block lane under test is the one CPU solves take.

    On a GPU a silent CLI solve takes the single-sync while lane instead.
    """
    import jax

    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        yield


def _small_runtime(ftol: float = 1e-10) -> solver.SolverRuntime:
    inp = VmecInput.from_file(str(DECK))
    resolution = solver.resolution_from_input(inp, ns=5)
    return solver.prepare_runtime(inp, resolution, ftol=ftol, max_iterations=6)


def test_loop_driver_scalars_are_not_runtime_fields() -> None:
    """nstep/time_step0 are host loop-driver config, not solver context."""
    names = {f.name for f in dataclasses.fields(solver.SolverRuntime)}
    assert "nstep" not in names
    assert "time_step0" not in names


def test_initial_delt_does_not_change_lane_structure() -> None:
    """Two initial carries differing only in DELT share one lane key.

    This pins structure, not placement: commitment and sharding can also
    distinguish JAX executables (tested with actual calls below).
    """
    rt = _small_runtime()
    state = solver._initial_state(rt.setup)
    carry_a = solver._initial_carry(state, rt, ijacob=0, time_step0=0.9)
    carry_b = solver._initial_carry(state, rt, ijacob=0, time_step0=0.45)
    key_a = solver._lane_signature("block", carry_a, rt)
    key_b = solver._lane_signature("block", carry_b, rt)
    assert key_a == key_b
    # ... and the DELT value itself still reaches the carry.
    assert float(carry_a.time_step) != float(carry_b.time_step)


def test_ftol_variants_share_one_structural_key_and_lowering() -> None:
    """Runtimes differing only in ftol lower to the identical program."""
    import jax

    rt_a = _small_runtime(1e-10)
    rt_b = _small_runtime(1e-8)
    assert float(rt_a.ftol) != float(rt_b.ftol)

    leaves_a, tree_a = jax.tree_util.tree_flatten(rt_a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(rt_b)
    assert tree_a == tree_b
    assert len(leaves_a) == len(leaves_b)

    state = solver._initial_state(rt_a.setup)
    carry_a = solver._initial_carry(state, rt_a, ijacob=0, time_step0=0.9)
    carry_b = solver._initial_carry(state, rt_b, ijacob=0, time_step0=0.9)
    key_a = solver._lane_signature("block", carry_a, rt_a)
    key_b = solver._lane_signature("block", carry_b, rt_b)
    assert key_a == key_b

    # Lower-only executable-identity pin: the ftol scalar is an ARGUMENT of
    # the lowered program, never a baked constant, so the lowered text is
    # byte-identical across tolerance variants at compatible placement.
    text_a = solver._block_lane.lower(carry_a, rt_a).as_text()
    text_b = solver._block_lane.lower(carry_b, rt_b).as_text()
    assert text_a == text_b
    assert not np.array_equal(float(rt_a.ftol), float(rt_b.ftol))


@pytest.mark.usefixtures("_cpu_lane")
def test_mixed_commitment_reuses_lane_without_donating_inputs():
    """Predictor/axis-retry placement must not create another executable."""
    import jax

    with jax.disable_jit(False):
        rt = _small_runtime(1.0)
        state = solver._initial_state(rt.setup)
        target = state.R_cos.sharding
        originals = [np.asarray(x).copy() for x in jax.tree.leaves((state, rt))]
        solver._block_lane.clear_cache()
        results = []
        counts = []
        for mixed in (False, True):
            seed = dataclasses.replace(
                state, R_cos=jax.device_put(state.R_cos, target)
            ) if mixed else state
            runtime = dataclasses.replace(
                rt, rcon0=jax.device_put(rt.rcon0, target)
            ) if mixed else rt
            result = solver._run_loop(
                seed, runtime, mode="cli", ijacob=0, verbose=False, emit=None,
                time_step0=0.9, nstep=200,
                initial_residuals=(
                    tuple(jax.device_put(np.asarray(1.0), target) for _ in range(3))
                    if mixed else None
                ),
            )
            jax.block_until_ready(result)
            results.append(result)
            counts.append(solver._block_lane._cache_size())
        assert counts == [1, 1]
        for x, y in zip(jax.tree.leaves(results[0]), jax.tree.leaves(results[1])):
            np.testing.assert_array_equal(x, y)
            assert x.sharding == target and y.sharding == target
        for expected, actual in zip(originals, jax.tree.leaves((state, rt))):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu  # also in the GPU smoke: the while lane there
def test_default_device_context_reuses_lane():
    """A committed solve inside and outside a default-device context shares one lane executable.

    The lane is the one the solve takes: the block lane on a CPU, the while lane on a GPU.
    """
    import jax

    with jax.disable_jit(False):
        rt = _small_runtime(1.0)
        state = solver._initial_state(rt.setup)
        device = next(iter(state.R_cos.devices()))
        lane = solver._while_lane if solver._on_gpu(state) else solver._block_lane
        lane.clear_cache()
        results, sizes = [], []
        for inside in (False, True):
            def run():
                return solver._run_loop(
                    state, rt, mode="cli", ijacob=0, verbose=False, emit=None,
                    time_step0=0.9, nstep=200,
                )
            if inside:
                with jax.default_device(device):
                    result = run()
            else:
                result = run()
            jax.block_until_ready(result)
            results.append(result)
            sizes.append(lane._cache_size())
        assert sizes == [1, 1]
        for x, y in zip(jax.tree.leaves(results[0]), jax.tree.leaves(results[1])):
            np.testing.assert_array_equal(x, y)


@pytest.mark.usefixtures("_cpu_lane")
def test_failed_prefetched_executable_falls_back_to_the_lane(monkeypatch):
    """A prefetched executable that rejects its arguments hands the rung to the jitted lane."""
    import jax

    def run():
        return solver._run_loop(
            state, rt, mode="cli", ijacob=0, verbose=False, emit=None,
            time_step0=0.9, nstep=200,
        )

    def rejecting(carry, runtime):
        raise TypeError("argument drift")

    compiled = rejecting

    class Prefetched(dict):
        def get(self, key, default=None):
            return compiled

    with jax.disable_jit(False):
        rt = _small_runtime(1.0)
        state = solver._initial_state(rt.setup)
        expected = run()
        monkeypatch.setattr(solver, "_LANE_EXECUTABLES", Prefetched())
        fallback = run()

        def donated(carry, runtime):
            jax.tree.leaves(carry)[0].delete()
            raise RuntimeError("backend execution failed")

        import pytest
        compiled = donated
        with pytest.raises(RuntimeError, match="backend execution failed"):
            run()
    for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(fallback)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.usefixtures("_cpu_lane")
def test_mixed_named_sharding_is_not_normalized(monkeypatch):
    """A single-device state must not overwrite another leaf's named layout."""
    import jax

    rt = _small_runtime(1.0)
    state = solver._initial_state(rt.setup)
    target = next(iter(state.R_cos.devices()))
    named = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray([target]), ("device",)),
        jax.sharding.PartitionSpec(),
    )
    rt = dataclasses.replace(rt, rcon0=jax.device_put(rt.rcon0, named))
    seen, lookups = [], []

    def lane(carry, runtime):
        seen.append(runtime.rcon0.sharding)
        return dataclasses.replace(
            carry, done=len(seen) == 3, iteration=len(seen), ier=11)

    def executable(*args):
        lookups.append(1)
        return lane

    monkeypatch.setattr(solver, "_block_lane", lane)
    monkeypatch.setattr(solver, "_LANE_EXECUTABLES", {})
    for cached in (True, False):
        seen.clear()
        lookups.clear()
        if cached:
            monkeypatch.setattr(lane, "executable", executable, raising=False)
        else:
            monkeypatch.delattr(lane, "executable")
        solver._run_loop(
            state, rt, mode="cli", ijacob=0, verbose=False, emit=None,
            time_step0=0.9, nstep=200,
        )
        assert seen == [named] * 3
        assert lookups == ([1] if cached else [])


@pytest.mark.usefixtures("_cpu_lane")
def test_lane_lowering_out_of_memory_is_raised(monkeypatch) -> None:
    """Out of memory while lowering the lane is raised, not retried on demand."""
    def lane(carry, runtime):
        raise AssertionError("the on-demand lane must not run")

    def executable(*args):
        raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")

    lane.executable = executable
    monkeypatch.setattr(solver, "_block_lane", lane)
    monkeypatch.setattr(solver, "_LANE_EXECUTABLES", {})
    rt = _small_runtime(1.0)
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        solver._run_loop(
            solver._initial_state(rt.setup), rt, mode="cli", ijacob=0,
            verbose=False, emit=None, time_step0=0.9, nstep=200,
        )


def test_silent_cpu_solve_keeps_block_lane(monkeypatch) -> None:
    """The single-sync while lane is GPU-only: CPU solves stay on blocks."""
    calls = []
    monkeypatch.setattr(solver, "_while_lane", lambda *a: calls.append(1))
    result = solver.solve(
        VmecInput.from_file(str(DECK)), ftol=1e-8)
    assert not calls and result.iterations > 0


def test_silent_gpu_solve_takes_while_lane_with_identical_iterates(monkeypatch) -> None:
    """On a GPU backend silent solves use the while lane; iterates match blocks."""
    inp = VmecInput.from_file(str(DECK))
    block = solver.solve(inp, ftol=1e-8)
    monkeypatch.setattr(solver, "_on_gpu", lambda tree: True)
    calls = []
    real = solver._while_lane
    monkeypatch.setattr(solver, "_while_lane", lambda *a: calls.append(1) or real(*a))
    loop = solver.solve(inp, ftol=1e-8)
    assert calls
    assert int(loop.iterations) == int(block.iterations)
    np.testing.assert_allclose(float(loop.wb), float(block.wb), rtol=1e-12)


def test_default_device_context_reuses_the_while_lane():
    """The while lane (GPU silent solves, ``mode="jit"``) compiles once in and out of a device context."""
    import jax

    with jax.disable_jit(False):
        rt = _small_runtime(1.0)
        state = solver._initial_state(rt.setup)
        device = next(iter(state.R_cos.devices()))
        solver._while_lane.clear_cache()
        sizes = []
        for inside in (False, True):
            with jax.default_device(device) if inside else contextlib.nullcontext():
                jax.block_until_ready(solver._run_loop(
                    state, rt, mode="jit", ijacob=0, verbose=False, emit=None,
                    time_step0=0.9, nstep=200))
            sizes.append(solver._while_lane._cache_size())
        assert sizes == [1, 1]


def test_restart_trips_keep_the_iteration_history():
    """A large first time step forces Jacobian and growth restarts (evolve.f).  The restart
    iterations, the final residual and state match the reference run, the CLI lane (blocks
    of 10, printing every 7) equals the while lane, and a run stopped on a restart
    iteration reproduces the prefix of the longer run."""
    import numpy as np

    inp = VmecInput.from_file(str(DECK))
    resolution = solver.resolution_from_input(inp, ns=7)

    def run(mode, n, emit=None):
        rt = solver.prepare_runtime(inp, resolution, ftol=1e-30, max_iterations=n)
        carry = solver._run_loop(solver._initial_state(rt.setup), rt, mode=mode, ijacob=0,
                                 verbose=emit is not None, emit=emit, time_step0=3.0, nstep=7)
        return carry, np.asarray(carry.trajectory)[:int(carry.iteration)]

    full, rows = run("jit", 60)
    delt = rows[:, 10]
    assert (np.flatnonzero(delt[1:] < 0.999 * delt[:-1]) + 2).tolist() == [3, 5, 7, 9, 12, 15, 19, 25, 40]
    np.testing.assert_allclose(rows[-1, 1], 0.009765918361847108, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(full.state.R_cos)[-2, 1], 0.6591307158755599, rtol=1e-9)
    printed = []
    cli, cli_rows = run("cli", 60, emit=lambda *a, **k: printed.append(a))
    assert printed and int(cli.ijacob) == int(full.ijacob) == 8
    np.testing.assert_array_equal(cli_rows, rows)
    calls = []          # a host stop hook is not consulted on a block that ends mid-restart
    token = solver.STOP_HOOK.set(lambda c: (calls.append(int(c.iteration)), len(calls) == 2)[1])
    try:
        stopped, stopped_rows = run("cli", 60)
    finally:
        solver.STOP_HOOK.reset(token)
    assert calls == [8, 24] and not bool(stopped.pending)       # the block in between ends mid-restart
    np.testing.assert_array_equal(stopped_rows[:23], rows[:23])
    for stop in (25, 40):
        short, short_rows = run("jit", stop)
        assert int(short.iteration) == stop
        np.testing.assert_array_equal(short_rows, rows[:stop])
