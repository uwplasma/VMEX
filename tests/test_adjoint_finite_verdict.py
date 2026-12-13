"""An adjoint solve is accepted only when its residual, tolerance and solution are finite."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vmex.core import implicit as im
from vmex.core.errors import AdjointSolveError
from vmex.core.input import VmecInput

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
INF, NAN = np.inf, np.nan


def _verdicts(passed, residual, tolerance, solution):
    """The verdict eagerly and under jit; they must agree."""
    eager = bool(im._finite_verdict(jnp.asarray(passed), jnp.asarray(residual),
                                    jnp.asarray(tolerance), jnp.asarray(solution)))
    staged = bool(jax.jit(im._finite_verdict)(jnp.asarray(passed), jnp.asarray(residual),
                                              jnp.asarray(tolerance), jnp.asarray(solution)))
    assert eager == staged
    return eager


def test_finite_verdicts_are_unchanged_just_below_and_above_the_threshold():
    tolerance = 1.0e-6
    for residual in (np.nextafter(tolerance, 0.0), tolerance, np.nextafter(tolerance, 1.0), 0.0):
        for converged in (False, True):
            passed = bool(converged or residual <= tolerance)
            assert _verdicts(passed, residual, tolerance, np.ones(3)) == passed


@pytest.mark.parametrize("residual, tolerance, solution", [
    (INF, INF, np.ones(3)),          # inf <= inf
    (1.0, INF, np.ones(3)),          # an overflowed tolerance passes any finite residual
    (NAN, 1.0, np.ones(3)),
    (1.0, NAN, np.ones(3)),
    (0.0, 1.0, np.array([1.0, INF, 0.0])),
    (0.0, 1.0, np.array([1.0, NAN, 0.0])),
])
@pytest.mark.parametrize("converged", [False, True])
def test_a_non_finite_value_is_never_accepted(residual, tolerance, solution, converged):
    assert not _verdicts(converged or residual <= tolerance, residual, tolerance, solution)


def test_a_huge_multiplier_overflows_the_block_floor_and_is_rejected():
    """A finite multiplier large enough to overflow ``|J|^T |mu|`` makes the round-off floor infinite."""
    bands = jnp.full((4, 2, 2), 10.0)
    system = SimpleNamespace(lower=bands, diagonal=bands, upper=bands, pack=lambda tree: tree)
    mu = jnp.full((4, 2), 1.0e307)
    floor = im._residual_roundoff(system, mu)
    assert np.isinf(float(floor)) and np.all(np.isfinite(np.asarray(mu)))
    tolerance = jnp.maximum(1.0e-10, floor)
    assert bool(1.0 <= tolerance)  # what the bare comparison accepted
    assert not _verdicts(True, 1.0, tolerance, mu)


@pytest.fixture(scope="module")
def solovev():
    inp = VmecInput.from_file(str(DATA / "input.solovev"))
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
        ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]), niter_array=np.asarray([1000]))
    return im.make_config(inp, ftol=1.0e-10, max_iterations=1000), im.params_from_input(inp)


@pytest.mark.parametrize("converged, residual, x, b", [
    (False, 1.0, np.ones(3), 1.0e308),             # ||b|| overflows: 10 * tol * ||b|| is infinite
    (True, 0.0, np.array([INF, 0.0, 0.0]), 1.0),   # converged, finite tolerance, infinite solution
    (True, NAN, np.ones(3), 1.0),                  # converged, finite tolerance, NaN residual
])
def test_krylov_acceptance_rejects_non_finite_values_eagerly_and_staged(solovev, converged, residual, x, b):
    cfg, _ = solovev
    b_flat = jnp.full(3, b)
    sol = SimpleNamespace(converged=jnp.asarray(converged), residual_norm=jnp.asarray(residual),
                          x=jnp.asarray(x), iterations=jnp.asarray(5))
    with pytest.raises(AdjointSolveError):
        im._checked_adjoint_x(sol, b_flat, cfg)
    staged = jax.jit(lambda c, r, x, b: im._checked_adjoint_x(
        SimpleNamespace(converged=c, residual_norm=r, x=x, iterations=jnp.asarray(5)), b, cfg))(
        sol.converged, sol.residual_norm, sol.x, b_flat)
    assert np.all(np.isnan(np.asarray(staged)))
    report = im._linear_response_report(sol, b_flat, cfg)
    assert not bool(report.converged)


def test_report_rows_keep_independent_verdicts(solovev):
    """One overflowing row of a batched report leaves every other row's verdict as it was."""
    cfg, _ = solovev
    converged = jnp.asarray([False, False, True])
    residual = jnp.asarray([1.0e-12, 1.0, 0.0])
    x = jnp.asarray([[1.0, 2.0], [1.0, 2.0], [INF, 0.0]])
    rhs = jnp.asarray([[1.0, 1.0], [1.0e308, 1.0e308], [1.0, 1.0]])

    def row(c, r, xi, b):
        sol = SimpleNamespace(converged=c, residual_norm=r, x=xi, iterations=jnp.asarray(3))
        return im._linear_response_report(sol, b, cfg)

    report = jax.vmap(row)(converged, residual, x, rhs)
    assert np.asarray(report.converged).tolist() == [True, False, False]


def test_an_overflowing_block_solve_falls_back_eagerly_and_is_nan_when_staged(monkeypatch, solovev):
    """The block multiplier overflows: eagerly GCROT gives the gradient, staged the gradient is NaN."""
    cfg, p0 = solovev

    def volume(p):
        return im.plasma_volume(im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg))

    exact = np.concatenate([np.ravel(a) for a in jax.tree.leaves(jax.grad(volume)(p0))])
    real_apply = im._raw_block_apply
    monkeypatch.setattr(im, "_raw_block_apply",
                        lambda system, rhs, **kw: jax.tree.map(lambda a: a * 1.0e307,
                                                               real_apply(system, rhs, **kw)))
    calls, real_gcrot = [], im._adjoint_gcrot_core
    monkeypatch.setattr(im, "_adjoint_gcrot_core", lambda *a: calls.append(1) or real_gcrot(*a))
    im._adjoint_block_core.clear_cache()  # retrace the block core with the overflowing apply
    try:
        eager = np.concatenate([np.ravel(a) for a in jax.tree.leaves(jax.grad(volume)(p0))])
        assert calls == [1]
        np.testing.assert_allclose(eager, exact, rtol=1e-7, atol=1e-9 * np.abs(exact).max())
        staged = np.concatenate([np.ravel(a) for a in jax.tree.leaves(jax.jit(jax.grad(volume))(p0))])
        # every entry the multiplier reaches is NaN; entries the residual does not depend on stay 0
        assert np.all(np.isnan(staged[exact != 0.0])) and not np.any(np.isfinite(staged) & (staged != 0.0))
    finally:
        im._adjoint_block_core.clear_cache()  # no later test may reuse the patched program
