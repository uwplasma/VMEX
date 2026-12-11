"""Startup-latency contracts of the staged fixed-point refinement.

Pins the two perf behaviors behind the QA_optimization startup fixes (the
``tests/test_runtime_recompile_keys.py`` idiom — lower-only and counter-based,
no repeated full solves):

- ``_refine_step_core`` is one reusable per-config executable: every per-trial
  quantity (iterate, residual, parameters, frozen anchor, dof mask) is a
  program ARGUMENT, never a baked closure constant, so consecutive optimizer
  trial boundaries share one compiled program.  The previous host-eager step
  re-linearized ``F`` per call and handed ``solvax.gcrot`` a fresh closure, so
  the ``lax.while_loop`` it staged missed the compile cache on every trial —
  one measured ``jit(while)`` recompile per optimizer evaluation;
- the problem-factory seed preflight (``refine=False``) never pays for the
  Newton anchor: refinement runs on the first derivative evaluation instead,
  which memo-hits the preflight's solve, so the work moves behind the
  ``compile_value_and_gradient`` heartbeat without being duplicated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vmex.core import implicit as im
from vmex.core.errors import VmecError
from vmex.core.input import VmecInput

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


@contextlib.contextmanager
def _compiled_names():
    """Collect the names of the programs XLA compiles inside the block.

    The record covers the block alone. Warm caches from earlier tests in the
    worker, an evicted dispatch-cache entry, or a ``jax.clear_caches()``
    outside the block cannot change it.
    """
    names: list[str] = []

    class _Recorder(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Compiling "):
                name = message.split()[1]
                names.append(name.removeprefix("jit(").removesuffix(")"))

    logger, handler = logging.getLogger("jax"), _Recorder(logging.WARNING)
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    try:
        with jax.log_compiles(True):
            yield names
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


def _small_solovev_setup():
    """Smallest meaningful analytic equilibrium (one fast forward solve)."""
    inp = VmecInput.from_file(str(DATA / "input.solovev"))
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000)
    return inp, cfg, im.params_from_input(inp)


def test_refine_step_lowering_is_shared_across_trial_points() -> None:
    """Two trial iterates lower to one identical refinement program.

    The lowered text is what the compile cache keys on (one cfg, fixed
    avals), so byte-identical lowerings ARE executable reuse: the second and
    every later optimizer trial run the already-compiled refinement step
    instead of restaging a fresh ``while_loop`` closure.
    """
    _, cfg, p0 = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, state, mask)
    z0 = P(state)
    fz0 = F(z0, p0)

    # A nearby trial: different values, same structure — exactly what a
    # line-search hands the refinement on consecutive evaluations.
    z1 = jax.tree.map(lambda a: a * (1.0 + 1.0e-6), z0)
    p1 = dataclasses.replace(p0, rbc=p0.rbc * (1.0 + 1.0e-6))
    fz1 = F(z1, p1)

    text_a = im._refine_step_core.lower(z0, fz0, p0, state, mask, cfg=cfg).as_text()
    text_b = im._refine_step_core.lower(z1, fz1, p1, state, mask, cfg=cfg).as_text()
    assert text_a == text_b
    # ... while the trial values genuinely differ.
    assert not np.array_equal(np.asarray(z0.R_cos), np.asarray(z1.R_cos))


def test_preflight_skips_refinement_and_first_derivative_pays_it_once() -> None:
    """``refine=False`` returns the raw solver state without the anchor.

    The subsequent default (``refine=True``) call at the same parameters
    memo-hits the solve and runs the refinement exactly once, so deferring
    the anchor out of problem construction conserves total work.
    """
    _, cfg, p0 = _small_solovev_setup()
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), p0)

    calls = {"refine": 0, "solve": 0}
    original_refine = im._refine_fixed_point
    original_solve = im._host_solve

    def counting_refine(*args, **kwargs):
        calls["refine"] += 1
        return original_refine(*args, **kwargs)

    def counting_solve(*args, **kwargs):
        calls["solve"] += 1
        return original_solve(*args, **kwargs)

    im._refine_fixed_point = counting_refine
    im._host_solve = counting_solve
    try:
        raw_state, _ = im._host_solve_and_mask(cfg, params_np, refine=False)
        assert calls == {"refine": 0, "solve": 1}
        hit = im._LAST_SOLVE.get(cfg)
        assert hit is not None
        for raw_leaf, solver_leaf in zip(
            jax.tree.leaves(raw_state), jax.tree.leaves(hit[1].state)
        ):
            np.testing.assert_array_equal(
                np.asarray(raw_leaf), np.asarray(solver_leaf))

        refined_state, _ = im._host_solve_and_mask(cfg, params_np)
        # Memo-hit solve (the counted host call returns the stored result
        # without iterating) and exactly one refinement.
        assert calls == {"refine": 1, "solve": 2}
        stats = im._SOLVE_STATS.get(cfg)
        assert stats is not None and stats["solves"] == 1
        assert stats["refinements"] >= 1 and stats["refinement_seconds"] > 0.0
        assert stats["refinement_krylov_iterations"] >= stats["refinement_steps"] >= 1
    finally:
        im._refine_fixed_point = original_refine
        im._host_solve = original_solve

    # The refined anchor is the memoized one later derivative lanes read.
    memo = im._LAST_REFINED.get(cfg)
    assert memo is not None
    for refined_leaf, memo_leaf in zip(
        jax.tree.leaves(refined_state), jax.tree.leaves(memo[1])
    ):
        np.testing.assert_array_equal(
            np.asarray(refined_leaf), np.asarray(memo_leaf))


def test_adjoint_counters_cover_eager_and_staged_gradients() -> None:
    """Host-eager adjoints are counted; a compiled adjoint makes them unknown."""
    _, cfg, p0 = _small_solovev_setup()

    def volume(params):
        return im.plasma_volume(im.solve_implicit(params, cfg),
                                im.runtime_from_params(params, cfg))

    im._SOLVE_STATS.pop(cfg, None)
    try:
        jax.grad(volume)(p0)
        stats = im._SOLVE_STATS[cfg]
        assert stats["adjoints"] == 1 and stats["adjoint_seconds"] > 0.0
        assert stats["adjoint_krylov_iterations"] == 0  # the exact block adjoint
        jax.jit(jax.grad(volume))(p0)
        assert stats["adjoints"] is None
        assert stats["adjoint_krylov_iterations"] is None
        assert stats["adjoint_seconds"] is None
    finally:
        im._SOLVE_STATS.pop(cfg, None)


def test_rejected_trial_charges_solve_time_but_counts_no_solve(monkeypatch) -> None:
    """A failed trial solve adds host seconds, not a solve or its iterations."""
    _, cfg, p0 = _small_solovev_setup()
    trial = dataclasses.replace(p0, rbc=p0.rbc * (1.0 + 1.0e-3))
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), trial)

    def fail(*_args, **_kwargs):
        raise VmecError(message="synthetic failed trial")

    monkeypatch.setattr(im, "solve", fail)
    monkeypatch.setattr(im, "solve_multigrid", fail)
    im._SOLVE_STATS.pop(cfg, None)
    try:
        status = im._host_solve_and_mask_status(cfg, params_np)[2]
        stats = im._SOLVE_STATS[cfg]
        assert int(status) == 1
        assert (stats["solves"], stats["iterations"]) == (0, 0)
        assert stats["solve_seconds"] > 0.0
    finally:
        im._SOLVE_STATS.pop(cfg, None)
        im._LAST_STATUS_ERROR.pop(cfg, None)


def test_step_without_krylov_progress_ends_refinement(monkeypatch) -> None:
    """A step whose solve kept fewer than three digits and did not lower ``|F|`` stops.

    Two trials run compiled on the shared small config, the second from the
    first one's returned state, as the next optimizer evaluation does. Every
    step runs the real staged executable; its host wrapper only reports the
    step as non-improving (the iterate moves, ``|F|`` does not fall). With
    ``_REFINE_MIN_PROGRESS`` at zero every solve counts as fewer than three
    digits, so the first trial stops after one step; at its default the small
    deck's solves converge and the second trial keeps the whole non-monotone
    budget. The branch is decided on the host, so the second trial compiles
    nothing, and neither trial moves the host state.
    """
    _, cfg, p0 = _small_solovev_setup()
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), p0)
    state, mask = jax.tree.map(
        jnp.asarray, im._host_solve_and_mask(cfg, params_np, refine=False))
    # The Krylov steps' stopping rule; the block Newton phase that runs before
    # them has its own tests below.
    monkeypatch.setattr(im, "_REFINE_BLOCK_MAX_STEPS", 0)
    real_step, default = im._refine_step, im._REFINE_MIN_PROGRESS

    def without_progress(config, params, frozen, dof_mask, z, fz):
        z_new, _, _, linear = real_step(config, params, frozen, dof_mask, z, fz)
        return z_new, fz, im._tree_norm(fz), linear

    monkeypatch.setattr(im, "_refine_step", without_progress)
    real_residual, residual_calls = im._preconditioned_residual_lane, []

    def counted_residual(*args, **kwargs):
        residual_calls.append(1)
        return real_residual(*args, **kwargs)

    monkeypatch.setattr(im, "_preconditioned_residual_lane", counted_residual)
    lanes = ("_refine_step_core", "_preconditioned_residual_lane")
    steps = lambda: im._SOLVE_STATS.get(cfg, {}).get("refinement_steps", 0)  # noqa: E731
    start = steps()
    monkeypatch.setattr(im, "_REFINE_MIN_PROGRESS", 0.0)
    refined = im._refined_state(cfg, p0, state, mask)
    # Both staged programs ran: the step counter counts _refine_step_core calls.
    assert steps() - start == 1
    assert residual_calls
    monkeypatch.setattr(im, "_REFINE_MIN_PROGRESS", default)
    # Counted inside this window only, so warm or cleared caches left by
    # other tests in the worker cannot change the result.
    with _compiled_names() as compiled:
        again = im._refined_state(cfg, p0, refined, mask)
    assert steps() - start == 1 + im._REFINE_MAX_STEPS
    assert [name for name in compiled if name in lanes] == []
    for result in (refined, again):
        for result_leaf, state_leaf in zip(jax.tree.leaves(result), jax.tree.leaves(state)):
            np.testing.assert_array_equal(np.asarray(result_leaf), np.asarray(state_leaf))


def _host_state(cfg, p0):
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), p0)
    return jax.tree.map(
        jnp.asarray, im._host_solve_and_mask(cfg, params_np, refine=False))


def test_block_finish_reaches_the_krylov_anchor_with_one_factorization(monkeypatch) -> None:
    """The block Newton finish certifies at or below the Krylov anchor, cheaper.

    Both arms start from the descent's stopping point on the shared small
    deck. The Krylov arm is today's refinement (no block steps); the default
    arm takes Newton steps through one raw block factorization first.
    """
    inp, _, p0 = _small_solovev_setup()
    # A tolerance below one step's reach, so the single pass must miss it.
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000, refine_tol=1.0e-15)
    state, mask = _host_state(cfg, p0)
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, state, mask)

    def certificate(value):
        return float(im._tree_norm(F(P(value), p0)))

    def counted(**patch):
        keys = ("refinement_krylov_iterations", "refinement_factorizations",
                "block_factorizations")
        stats = im._SOLVE_STATS.setdefault(cfg, dict.fromkeys(im._COUNTERS, 0))
        before = {key: stats[key] for key in keys}
        with monkeypatch.context() as m:
            for name, value in patch.items():
                m.setattr(im, name, value)
            refined = im._refined_state(cfg, p0, state, mask)
        return refined, {key: stats[key] - before[key] for key in keys}

    assert certificate(state) > cfg.refine_tol  # the descent stops short of the root
    krylov, krylov_work = counted(_REFINE_BLOCK_MAX_STEPS=0)
    block, block_work = counted()

    assert certificate(krylov) <= cfg.refine_tol
    # Both arms land on the double-precision roundoff floor (a few 1e-16 on this
    # deck); below refine_tol their order is summation-order noise, so the
    # block arm is held to the same certificate, not to the Krylov bits.
    assert certificate(block) <= cfg.refine_tol
    assert krylov_work["refinement_factorizations"] == 0
    assert block_work["refinement_factorizations"] == 1
    assert block_work["block_factorizations"] == 1  # every host factorization is counted
    assert krylov_work["block_factorizations"] == 0
    assert block_work["refinement_krylov_iterations"] < krylov_work["refinement_krylov_iterations"]
    moved = im._tree_norm(jax.tree.map(jnp.subtract, block, krylov))
    assert float(moved) <= 1.0e-8 * float(im._tree_norm(krylov))


def test_block_finish_lowering_is_shared_across_trial_points() -> None:
    """The block factorization and step lower identically at two trial points."""
    _, cfg, p0 = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    P = im._dof_projector(cfg, mask)
    z0 = P(state)
    z1 = jax.tree.map(lambda a: a * (1.0 + 1.0e-6), z0)
    p1 = dataclasses.replace(p0, rbc=p0.rbc * (1.0 + 1.0e-6))
    factor_a = im._refine_block_factor_core.lower(z0, p0, state, mask, cfg=cfg).as_text()
    factor_b = im._refine_block_factor_core.lower(z1, p1, state, mask, cfg=cfg).as_text()
    assert factor_a == factor_b
    previous = bool(jax.config.jax_disable_jit)
    jax.config.update("jax_disable_jit", False)
    try:
        factors = im._refine_block_factor_core(z0, p0, state, mask, cfg)[:3]
    finally:
        jax.config.update("jax_disable_jit", previous)
    step_a = im._refine_block_step_core.lower(z0, p0, state, mask, factors, cfg=cfg).as_text()
    step_b = im._refine_block_step_core.lower(z1, p1, state, mask, factors, cfg=cfg).as_text()
    assert step_a == step_b


def test_block_finish_without_progress_replays_the_krylov_anchor(monkeypatch) -> None:
    """A block phase that lowers nothing returns the Krylov refinement bit for bit."""
    _, cfg, p0 = _small_solovev_setup()
    state, mask = _host_state(cfg, p0)
    real_block_step = im._refine_block_step

    def without_progress(config, params, frozen, dof_mask, z, factors):
        _, _, _, linear = real_block_step(config, params, frozen, dof_mask, z, factors)
        fz = im.residual_fn(config, frozen, dof_mask)(z, params)
        return z, fz, im._tree_norm(fz), linear

    with monkeypatch.context() as m:
        m.setattr(im, "_REFINE_BLOCK_MAX_STEPS", 0)
        krylov = im._refined_state(cfg, p0, state, mask)
    monkeypatch.setattr(im, "_refine_block_step", without_progress)
    replayed = im._refined_state(cfg, p0, state, mask)
    for replayed_leaf, krylov_leaf in zip(jax.tree.leaves(replayed), jax.tree.leaves(krylov)):
        np.testing.assert_array_equal(np.asarray(replayed_leaf), np.asarray(krylov_leaf))


def test_refinement_restarts_from_its_best_iterate(monkeypatch) -> None:
    """A pass that lowers |F| but misses refine_tol is restarted from its best iterate.

    With one step per phase a single pass cannot certify the small deck.  A
    restart is kept only when it certifies; otherwise the result is the
    one-pass result bit for bit, and without restarts it always is.
    """
    inp, _, p0 = _small_solovev_setup()
    # A tolerance below one step's reach, so the single pass must miss it.
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000, refine_tol=1.0e-15)
    state, mask = _host_state(cfg, p0)
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, state, mask)

    def residual(tree):
        return float(im._tree_norm(F(P(tree), p0)))

    monkeypatch.setattr(im, "_REFINE_BLOCK_MAX_STEPS", 1)
    monkeypatch.setattr(im, "_REFINE_MAX_STEPS", 1)
    with monkeypatch.context() as m:
        m.setattr(im, "_REFINE_RESTARTS", 0)
        one_pass = im._refined_state(cfg, p0, state, mask)
        m.setattr(im, "_REFINE_RESTARTS", 0)
        again = im._refined_state(cfg, p0, state, mask)
    restarted = im._refined_state(cfg, p0, state, mask)
    for a, b in zip(jax.tree.leaves(one_pass), jax.tree.leaves(again)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    host, single, multi = residual(state), residual(one_pass), residual(restarted)
    assert single < host
    assert single > float(cfg.refine_tol), "fixture no longer exercises a missed pass"
    if multi <= float(cfg.refine_tol):
        assert multi < single
    else:
        for a, b in zip(jax.tree.leaves(one_pass), jax.tree.leaves(restarted)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_uncertified_restart_is_discarded(monkeypatch) -> None:
    """Restarts that lower |F| without certifying leave the one-pass state.

    A far line-search trial (the single-stage example's first step) refined
    from |F| ~ 2e7 to 3e4 through restarts; that uncertified state became
    the next trials' warm start and stalled L-BFGS-B after one iteration.
    """
    class Config:
        refine_tol = 0.1

    monkeypatch.setattr(im, "_dof_projector", lambda *_: lambda value: value)
    monkeypatch.setattr(im, "residual_fn", lambda *_: lambda z, _params: z)
    monkeypatch.setattr(im, "_REFINE_MAX_STEPS", 1)
    monkeypatch.setattr(im, "_REFINE_BLOCK_MAX_STEPS", 0)
    monkeypatch.setattr(im, "_REFINE_RESTARTS", 2)

    def step(_config, _params, _frozen, _dof_mask, z, fz):
        z_new = z - shrink
        return z_new, z_new, jnp.linalg.norm(z_new), jnp.asarray(0.0)

    monkeypatch.setattr(im, "_refine_step", step)
    state, params = jnp.asarray([10.0]), jnp.asarray([0.0])
    shrink = 1.0  # 10 -> 9 -> 8 -> 7: every restart gains, none certifies
    np.testing.assert_array_equal(
        im._refined_state(Config(), params, state, state), [9.0])
    shrink = 4.0  # 10 -> 6 -> 2 -> -2: still uncertified
    np.testing.assert_array_equal(
        im._refined_state(Config(), params, state, state), [6.0])
    shrink = 5.0  # 10 -> 5 -> 0: the first restart certifies and is kept
    np.testing.assert_array_equal(
        im._refined_state(Config(), params, state, state), [0.0])


def test_block_stall_far_from_root_skips_krylov_and_rejects_the_trial(monkeypatch) -> None:
    """A block phase ending far above refine_tol returns the state and status 3."""
    inp, _, p0 = _small_solovev_setup()
    # Unreachable, so no cached or earlier-converged state certifies either.
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000, refine_tol=1.0e-30)
    state, mask = _host_state(cfg, p0)

    def without_progress(config, params, frozen, dof_mask, z, factors):
        fz = im.residual_fn(config, frozen, dof_mask)(z, params)
        return z, fz, im._tree_norm(fz), 1.0

    monkeypatch.setattr(im, "_refine_block_step", without_progress)
    monkeypatch.setattr(im, "_REFINE_FAR_STALL", 0.0)  # any stall is now "far"

    def no_krylov(*args, **kwargs):
        raise AssertionError("Krylov fallback ran after a far block stall")

    monkeypatch.setattr(im, "_refine_step", no_krylov)
    refined = im._refined_state(cfg, p0, state, mask)
    for a, b in zip(jax.tree.leaves(refined), jax.tree.leaves(state)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    status = im._host_solve_and_mask_status(
        cfg, jax.tree.map(np.asarray, p0))[2]
    assert int(status) == 3 and im._LAST_REFINED[cfg][2]




def _resume_setup(monkeypatch):
    """A converged solve whose block finish is made to miss at the host state."""
    inp, _, p0 = _small_solovev_setup()
    cfg = im.make_config(inp, ftol=1.0e-8, max_iterations=1000)
    # Equal configs share one object, hence one refinement memo.
    for memo in (im._LAST_REFINED, im._LAST_REFINEMENT_CORRECTION, im._LAST_SOLVE):
        memo.pop(cfg, None)
    host = im._host_solve(cfg, p0)
    state, mask = _host_state(cfg, p0)
    real_step, real_krylov = im._refine_block_step, im._refine_step
    krylov_steps = []

    def missing(config, params, frozen, dof_mask, z, factors):
        out = real_step(config, params, frozen, dof_mask, z, factors)
        if np.array_equal(np.asarray(frozen.R_cos), np.asarray(host.state.R_cos)):
            fz = im.residual_fn(config, frozen, dof_mask)(z, params)
            return z, fz, im._tree_norm(fz), out[3]
        return out

    def counted(*args):
        krylov_steps.append(1)
        return real_krylov(*args)

    monkeypatch.setattr(im, "_refine_block_step", missing)
    monkeypatch.setattr(im, "_refine_step", counted)
    return cfg, p0, state, mask, krylov_steps


def _certificate(cfg, p0, state, mask):
    return im._anchor_residual(cfg, p0, state, mask)


def test_missed_block_finish_resumes_the_solve_instead_of_the_krylov_replay(monkeypatch) -> None:
    """A converged solve the block finish cannot certify is resumed to a tighter ftol."""
    cfg, p0, state, mask, krylov_steps = _resume_setup(monkeypatch)
    assert _certificate(cfg, p0, state, mask) > cfg.refine_tol
    refined = im._refine_fixed_point(cfg, p0, state, mask)
    assert _certificate(cfg, p0, refined, mask) <= cfg.refine_tol
    assert not krylov_steps


def test_failed_resume_replays_the_krylov_refinement(monkeypatch) -> None:
    """An unconverged, failing or no better resume falls back to the Krylov replay."""
    class Unconverged:
        converged = False

    def raises(*args, **kwargs):
        raise VmecError("no")

    for resume in (lambda *a, **k: Unconverged(), raises, "host"):
        with monkeypatch.context() as m:
            cfg, p0, state, mask, krylov_steps = _resume_setup(m)
            if resume == "host":
                same = types.SimpleNamespace(converged=True, state=state)
                resume = lambda *a, **k: same  # noqa: E731
            m.setattr(im, "solve", resume)
            refined = im._refine_fixed_point(cfg, p0, state, mask)
            assert krylov_steps
            assert _certificate(cfg, p0, refined, mask) <= cfg.refine_tol


def test_resume_that_the_block_finish_cannot_certify_is_kept(monkeypatch) -> None:
    """A resumed state closer to the root is the anchor even when it is not certified."""
    cfg, p0, state, mask, krylov_steps = _resume_setup(monkeypatch)

    def never(config, params, frozen, dof_mask, z, factors):
        fz = im.residual_fn(config, frozen, dof_mask)(z, params)
        return z, fz, im._tree_norm(fz), jnp.asarray(0.0)

    monkeypatch.setattr(im, "_refine_block_step", never)
    refined = im._refine_fixed_point(cfg, p0, state, mask)
    assert not krylov_steps
    assert _certificate(cfg, p0, refined, mask) < _certificate(cfg, p0, state, mask)


def test_block_only_refinement_skips_the_krylov_replay(monkeypatch) -> None:
    """``krylov=False`` ends a missed block finish at the start state."""
    cfg, p0, state, mask, krylov_steps = _resume_setup(monkeypatch)
    refined = im._refined_state(cfg, p0, state, mask, krylov=False)
    assert not krylov_steps
    for a, b in zip(jax.tree.leaves(refined), jax.tree.leaves(state)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_resume_budget_has_a_floor_for_hot_restarted_solves(monkeypatch) -> None:
    """A hot-restarted solve of few iterations still gets a resume that can finish."""
    cfg, p0, state, mask, _ = _resume_setup(monkeypatch)
    budgets = []

    def fake(*args, max_iterations, **kwargs):
        budgets.append(max_iterations)
        return types.SimpleNamespace(converged=False)

    monkeypatch.setattr(im, "solve", fake)
    for iterations in (25, 10 * im._REFINE_RESUME_MIN_ITERATIONS):
        assert im._resumed_refinement(cfg, p0, state, mask, iterations) is None
    assert budgets == [min(cfg.max_iterations, im._REFINE_RESUME_MIN_ITERATIONS), cfg.max_iterations]


def test_a_carried_correction_from_another_device_seeds_the_refinement() -> None:
    """The memoized correction is placed beside the state, not where it was computed."""
    import pytest

    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("needs two devices")
    _, cfg, p0 = _small_solovev_setup()
    state, mask = _host_state(cfg, p0)
    state = jax.device_put(state, devices[0])
    mask = jax.device_put(mask, devices[0])
    im._LAST_REFINED.pop(cfg, None)
    im._LAST_REFINEMENT_CORRECTION[cfg] = jax.device_put(
        jax.tree.map(jnp.zeros_like, state), devices[1])
    refined = im._refine_fixed_point(cfg, p0, state, mask)
    assert all(leaf.devices() == {devices[0]} for leaf in jax.tree.leaves(refined))


def test_force_evaluation_accepts_a_state_from_another_device() -> None:
    """A host-solved state is evaluated beside the runtime, not mixed with it."""
    import pytest
    from vmex.core import solver

    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("needs two devices")
    inp, _, _ = _small_solovev_setup()
    runtime = solver.prepare_runtime(inp)
    state = jax.device_put(solver._initial_state(runtime.setup), devices[1])
    _, residuals, _ = solver.evaluate_forces(state, runtime)
    assert np.isfinite(float(residuals.fsqr))


def test_anchor_that_misses_refine_tol_gives_nan_tangents(monkeypatch) -> None:
    """A state whose anchor ends above ``refine_tol`` has no certified derivative.

    The implicit function theorem gives ``dx/dp`` only at a root of the
    frozen residual (:attr:`ImplicitConfig.refine_tol`); the config docstring
    measures a 4.2e-3 relative gradient error at an unrefined state.  With
    every refinement budget at zero the anchor stays at the host solve
    (``ftol`` 1e-10, so ``|F|`` far above 1e-10): the status lane must report
    the miss (3), the solve statistics must carry the anchor residual, and
    both the reverse and the forward tangents must be NaN rather than finite.
    """
    for name in ("_REFINE_BLOCK_MAX_STEPS", "_REFINE_MAX_STEPS", "_REFINE_RESTARTS"):
        monkeypatch.setattr(im, name, 0)
    inp, _, p0 = _small_solovev_setup()
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=999)  # own memo entries
    im._SOLVE_STATS.pop(cfg, None)

    def volume(params):
        return im.plasma_volume(im.solve_implicit(params, cfg),
                                im.runtime_from_params(params, cfg))

    try:
        gradient = jax.grad(volume)(p0)
        assert all(np.all(np.isnan(np.asarray(leaf))) for leaf in jax.tree.leaves(gradient))
        assert im._SOLVE_STATS[cfg]["anchor_residual"] > cfg.refine_tol
        status = im.solve_implicit_status(p0, cfg)[1]
        assert int(status) == 3
        state, mask = im.solve_implicit_with_aux(p0, cfg)
        direction = jax.tree.map(lambda a: jnp.ones_like(a)[None], p0)
        tangent, _ = im.implicit_state_tangent_multi_rhs(p0, cfg, state, mask, direction)
        assert all(np.all(np.isnan(np.asarray(leaf))) for leaf in jax.tree.leaves(tangent))
        cotangent = jax.tree.map(lambda a: jnp.ones_like(a)[None], state)
        pulled = im.implicit_state_pullback_multi_rhs(p0, cfg, state, mask, cotangent)
        assert all(np.all(np.isnan(np.asarray(leaf))) for leaf in jax.tree.leaves(pulled))
    finally:
        im._SOLVE_STATS.pop(cfg, None)


def test_refused_start_names_the_anchor_residual(monkeypatch) -> None:
    """An optimizer start whose anchor misses ``refine_tol`` is refused by name.

    Same zeroed refinement budgets as above: the solve converges, the anchor
    stays above ``refine_tol``, and the error states both numbers.
    """
    from vmex.core import optimize as opt
    from vmex.core.errors import VmecConvergenceError

    for name in ("_REFINE_BLOCK_MAX_STEPS", "_REFINE_MAX_STEPS", "_REFINE_RESTARTS"):
        monkeypatch.setattr(im, name, 0)
    inp, _, _ = _small_solovev_setup()
    problem = opt.VmecProblem.from_tuples(inp, [(opt.aspect_ratio, 3.0, 1.0)], max_mode=1)
    with pytest.raises(VmecConvergenceError, match=r"\|F\| = .* above refine_tol"):
        problem.value_and_grad(problem.x0)


def test_certified_anchor_gradient_is_the_plain_adjoint(monkeypatch) -> None:
    """On a certified quasi-axisymmetric state the gate changes the gradient by nothing.

    ``nfp2_QA`` at mpol = ntor = 3, ns 15, ``ftol`` 1e-12: the anchor lands
    below ``refine_tol``, so the gradient through :func:`solve_implicit`
    equals the one with the gate switched off to 1e-14 relative (the plan's
    gate; the gate selects the value, it adds no arithmetic).
    """
    inp = VmecInput.from_file(str(DATA / "input.nfp2_QA")).change_resolution(mpol=3, ntor=3)
    inp = dataclasses.replace(inp, ns_array=np.asarray([15]),
                              ftol_array=np.asarray([1.0e-12]), niter_array=np.asarray([4000]))
    cfg = im.make_config(inp, ftol=1.0e-12, max_iterations=4000)
    p0 = im.params_from_input(inp)

    def objective(params):
        state = im.solve_implicit(params, cfg)
        rt = im.runtime_from_params(params, cfg)
        return im.mhd_energy(state, rt)[0] + im.iota_edge(state, rt)

    gated = jax.grad(objective)(p0)
    assert im._SOLVE_STATS[cfg]["anchor_residual"] <= cfg.refine_tol
    monkeypatch.setattr(im, "_anchor_certified", lambda *_args: None)
    plain = jax.grad(objective)(p0)
    got, want = (np.concatenate([np.ravel(a) for a in jax.tree.leaves(g)]) for g in (gated, plain))
    assert np.all(np.isfinite(got))
    assert np.linalg.norm(got - want) <= 1e-14 * np.linalg.norm(want)


def test_infinite_refine_tol_skips_the_certificate(monkeypatch) -> None:
    """``refine_tol = numpy.inf`` keeps the behaviour from before the check.

    Same forced-miss deck as above: with refinement off there is no anchor to
    certify, so the gradient stays finite and equals the ungated adjoint
    (``_nan_unless`` replaced by the identity), exactly.
    """
    for name in ("_REFINE_BLOCK_MAX_STEPS", "_REFINE_MAX_STEPS", "_REFINE_RESTARTS"):
        monkeypatch.setattr(im, name, 0)
    inp, _, p0 = _small_solovev_setup()
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=998, refine_tol=np.inf)
    assert im._anchor_certified(cfg, p0, *im.solve_implicit_with_aux(p0, cfg)) is None

    def volume(params):
        return im.plasma_volume(im.solve_implicit(params, cfg),
                                im.runtime_from_params(params, cfg))

    gated = np.concatenate([np.ravel(a) for a in jax.tree.leaves(jax.grad(volume)(p0))])
    monkeypatch.setattr(im, "_nan_unless", lambda _certified, tree: tree)
    plain = np.concatenate([np.ravel(a) for a in jax.tree.leaves(jax.grad(volume)(p0))])
    assert np.all(np.isfinite(gated))
    np.testing.assert_array_equal(gated, plain)


@pytest.mark.parametrize("lasym", [False, True])
def test_jacobian_reuses_the_bands_the_refinement_factored(monkeypatch, lasym) -> None:
    """The refinement factors at ``P(z)`` and the Jacobian asks at the raw state.

    The two differ by the frozen m=1 (anti)symmetric parts, which are not a
    move of the iterate, so the Jacobian must reuse the refinement's bands.
    """
    inp = VmecInput.from_file(str(DATA / "input.nfp4_QH_finite_beta"))
    inp = inp.change_resolution(mpol=3, ntor=2, ntheta=12, nzeta=8)
    inp = dataclasses.replace(inp, lasym=lasym, ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]),
                              niter_array=np.asarray([100]))
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=100)
    mask = im._fixed_boundary_dof_mask(cfg)
    rng = np.random.default_rng(0)
    state = im.SpectralState(**{name: rng.standard_normal(mask.R_cos.shape)
                                for name in im._STATE_FIELDS})
    monkeypatch.setattr(im, "_refine_block_factor_core", lambda *args: ("bands",))
    monkeypatch.setattr(im, "_probe_responses", lambda cfg, arguments: None)
    params = im.params_from_input(inp)
    im._block_bands(cfg, params, state, mask, im._dof_projector(cfg, mask)(state))
    assert im._block_bands(cfg, params, state, mask) == ("bands",)
    assert im._SOLVE_STATS[cfg]["block_bands_reused"] == 1
