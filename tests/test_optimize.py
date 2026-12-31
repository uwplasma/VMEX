"""Regression and smoke tests for ``vmex.core.optimize``: QS ratio residual
conventions on golden wouts (QH is ``(helicity_m, helicity_n) = (1, -1)``
with ``helicity_n`` in units of nfp); scalar targets vs the wout engine at
1e-8 and vs golden VMEC2000 at solver-drift tolerances; QI residual pins;
boundary dof packing, ESS scaling, and least-squares smokes on solovev.
The converged solovev state is cached between runs; golden wout fixtures
resolve through ``conftest.resolve_golden_dir``.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("netCDF4")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

from vmex.core.input import VmecInput  # noqa: E402
from vmex.core.errors import AdjointSolveError  # noqa: E402
from vmex.core.problem import Evaluation, FunctionProblem  # noqa: E402
from vmex.core.wout import read_wout  # noqa: E402
from vmex.core import optimize as opt  # noqa: E402
from vmex.core import qi  # noqa: E402

from tests.conftest import resolve_golden_dir, result_cache  # noqa: E402

GOLDEN_DIR = resolve_golden_dir()
DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"

SURFACES = [0.25, 0.5, 0.75, 1.0]


def _golden_wout(case: str):
    if GOLDEN_DIR is None:
        pytest.skip("golden VMEC2000 fixtures unavailable (offline?)")
    path = GOLDEN_DIR / case / f"wout_{case}.nc"
    if not path.exists():
        pytest.skip(f"missing golden file {path}")
    return read_wout(path)


# ---------------------------------------------------------------------------
# Converged solovev equilibrium, cached between runs
# ---------------------------------------------------------------------------

_STATE_FIELDS = ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin")


@pytest.fixture(scope="module")
def solovev_eq() -> opt.Equilibrium:
    """Converged solovev equilibrium (core multigrid solver), cached between runs."""
    from vmex.core.solver import SpectralState, prepare_runtime, resolution_from_input

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    cache = result_cache("optimize") / "solovev_state.npz"
    if cache.exists():
        data = np.load(cache)
        state = SpectralState(**{k: jax.numpy.asarray(data[k]) for k in _STATE_FIELDS})
        result = SimpleNamespace(
            fsqr=float(data["fsqr"]), fsqz=float(data["fsqz"]), fsql=float(data["fsql"]),
            iterations=int(data["iterations"]), converged=bool(data["converged"]))
        ns = int(np.shape(state.R_cos)[0])
        runtime = prepare_runtime(inp, resolution_from_input(inp, ns=ns))
        return opt.Equilibrium(inp=inp, state=state, runtime=runtime, result=result)
    eq = opt.solve_equilibrium(inp)
    assert eq.result.converged
    np.savez(cache,
             **{k: np.asarray(getattr(eq.state, k)) for k in _STATE_FIELDS},
             fsqr=eq.result.fsqr, fsqz=eq.result.fsqz, fsql=eq.result.fsql,
             iterations=eq.result.iterations, converged=eq.result.converged)
    return eq


# ---------------------------------------------------------------------------
# QS ratio residual: conventions and sanity on golden wout files
# ---------------------------------------------------------------------------
# helicity_n in units of nfp, the simsopt convention (nn = helicity_n * nfp):
# QA (1, 0); QH (1, -1); QP would be (0, 1).


def test_qs_solovev_axisymmetric_sanity():
    """An axisymmetric equilibrium is exactly QA: the (1, 0) residual ~ 0."""
    w = _golden_wout("solovev")
    qa = float(opt.QuasisymmetryRatioResidual(SURFACES, 1, 0).total(w))
    qh = float(opt.QuasisymmetryRatioResidual(SURFACES, 1, -1).total(w))
    assert qa < 1e-9                      # zero up to wout round-trip noise
    assert qa < 1e-8 * qh                 # and negligible vs a wrong helicity


def test_equilibrium_clear_solution_aliases(solovev_eq):
    """Beginner-facing names expose the same immutable solver objects."""
    assert solovev_eq.solution is solovev_eq.state
    assert solovev_eq.solver_context is solovev_eq.runtime


def test_qs_helicity_sign_convention_qh():
    """nfp4_QH minimizes the (1, -1) helicity residual — pins the sign.

    ``helicity_n`` multiplies ``nfp`` internally, so the usual "QH:
    (m, n) = (1, -nfp)" in physical mode numbers is ``helicity_n = -1`` here.
    """
    w = _golden_wout("nfp4_QH_warm_start")
    totals = {hn: float(opt.QuasisymmetryRatioResidual(SURFACES, 1, hn).total(w))
              for hn in (-1, 0, 1)}
    assert totals[-1] < totals[1]
    assert totals[-1] < totals[0]


def test_qs_residual_from_converged_state(solovev_eq):
    """QS residual through wout_from_state on a converged core state."""
    w = solovev_eq.wout
    obj = opt.QuasisymmetryRatioResidual(SURFACES, 1, 0)
    ours = obj.compute(w)
    assert np.all(np.isfinite(np.asarray(ours["residuals1d"])))
    assert float(ours["total"]) < 1e-9    # axisymmetric => QA-symmetric
    # Equilibrium objects are accepted directly (least_squares term entry).
    np.testing.assert_allclose(np.asarray(obj.J(solovev_eq)),
                               np.asarray(ours["residuals1d"]), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Scalar targets
# ---------------------------------------------------------------------------


def test_scalar_targets_match_own_wout(solovev_eq):
    """(state, runtime) scalars == the wout engine of the same state (1e-8)."""
    eq, w = solovev_eq, solovev_eq.wout
    np.testing.assert_allclose(float(opt.aspect_ratio(eq.state, eq.runtime)),
                               float(w.aspect), rtol=1e-8)
    np.testing.assert_allclose(float(opt.volume(eq.state, eq.runtime)),
                               float(w.volume_p), rtol=1e-8)
    np.testing.assert_allclose(float(opt.mean_iota(eq.state, eq.runtime)),
                               float(np.mean(np.asarray(w.iotas)[1:])), rtol=1e-8)
    np.testing.assert_allclose(float(opt.min_abs_iota(eq.state, eq.runtime)),
                               float(np.min(np.abs(np.asarray(w.iotas)[1:]))),
                               rtol=1e-8)
    np.testing.assert_allclose(float(opt.edge_iota(eq.state, eq.runtime)),
                               float(np.asarray(w.iotaf)[-1]), rtol=1e-8)
    # magnetic well against the same endpoint-extrapolation formula on wout vp
    vp = np.abs(np.asarray(w.vp, dtype=float))[1:]
    v0 = 1.5 * vp[0] - 0.5 * vp[1]
    v1 = 1.5 * vp[-1] - 0.5 * vp[-2]
    np.testing.assert_allclose(float(opt.magnetic_well(eq.state, eq.runtime)),
                               (v0 - v1) / v0, rtol=1e-8)
    mirror = float(opt.mirror_ratio(eq.state, eq.runtime))
    assert 0.0 < mirror < 1.0


def test_boundary_elongation_is_traceable_and_grid_converged(solovev_eq):
    """Equivalent-ellipse elongation is physical, resolved, and JAX-ready."""
    eq = solovev_eq
    coarse = np.asarray(
        opt.elongation_profile(eq.state, eq.runtime, ntheta=32, nphi=16)
    )
    fine = np.asarray(
        opt.elongation_profile(eq.state, eq.runtime, ntheta=64, nphi=32)
    )
    assert np.all(np.isfinite(coarse)) and np.all(coarse >= 1.0)
    np.testing.assert_allclose(np.max(coarse), 1.5602656925818226, rtol=1e-7)
    np.testing.assert_allclose(np.max(coarse), np.max(fine), rtol=1e-7)
    np.testing.assert_allclose(float(opt.max_elongation(eq.state, eq.runtime)),
                               np.max(coarse), rtol=1e-7)

    gradient = np.asarray(jax.grad(
        lambda z_sin: opt.max_elongation(
            dataclasses.replace(eq.state, Z_sin=z_sin), eq.runtime
        )
    )(eq.state.Z_sin))
    assert np.all(np.isfinite(gradient))
    assert np.max(np.abs(gradient)) > 0.0



def test_hard_extrema_match_jnp_and_pick_the_first_tie():
    """The gathered extrema equal ``jnp.max``/``jnp.min`` where the extremum is distinct.

    On a 3-D boundary the elongation profile has a distinct maximum: value
    (bitwise), JVP and VJP agree with ``jnp.max``. At an exact tie the
    derivative is the first tied element's, where ``jnp.max`` averages.
    """
    from vmex.core import solver
    from vmex.core.statephysics import _hard_max, _hard_min

    inp = VmecInput.from_file(str(DATA_DIR / "input.nfp2_QA_finite_beta"))
    runtime = solver.prepare_runtime(inp)
    state = solver._initial_state(runtime.setup)
    rng = np.random.default_rng(1)
    direction = jax.tree.map(lambda a: jnp.asarray(1e-3 * rng.standard_normal(a.shape)), state)
    for gathered, reference in ((_hard_max, jnp.max), (_hard_min, jnp.min)):
        def ours(x):
            return gathered(opt.elongation_profile(x, runtime))

        def theirs(x):
            return reference(opt.elongation_profile(x, runtime))

        assert float(ours(state)) == float(theirs(state))
        np.testing.assert_allclose(jax.jvp(ours, (state,), (direction,))[1],
                                   jax.jvp(theirs, (state,), (direction,))[1], rtol=1e-13)
        for a, b in zip(jax.tree.leaves(jax.grad(ours)(state)), jax.tree.leaves(jax.grad(theirs)(state))):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
    tied = jnp.asarray([1.0, 3.0, 3.0])
    np.testing.assert_array_equal(jax.grad(_hard_max)(tied), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(jax.grad(_hard_min)(-tied), [0.0, 1.0, 0.0])
    rows = jnp.asarray([[2.0, 1.0], [0.0, 5.0]])
    np.testing.assert_array_equal(_hard_max(rows, axis=1), jnp.max(rows, axis=1))
    np.testing.assert_array_equal(_hard_min(rows, axis=1), jnp.min(rows, axis=1))


def test_min_boundary_curvature_radius_matches_dense_geometry(solovev_eq):
    """The smallest boundary curvature radius agrees with a dense independent curve."""
    eq = solovev_eq
    inp = eq.inp
    theta = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    m = np.arange(inp.rbc.shape[1])
    R = np.cos(np.outer(theta, m)) @ inp.rbc[inp.ntor]
    Z = np.sin(np.outer(theta, m)) @ inp.zbs[inp.ntor]
    h = theta[1]
    R1, Z1 = ((np.roll(f, -1) - np.roll(f, 1)) / (2 * h) for f in (R, Z))
    R2, Z2 = ((np.roll(f, -1) - 2 * f + np.roll(f, 1)) / h**2 for f in (R, Z))
    dense = np.min((R1**2 + Z1**2)**1.5 / np.abs(R1 * Z2 - Z1 * R2))
    radius = opt.min_boundary_curvature_radius(eq.state, eq.runtime)
    np.testing.assert_allclose(float(radius), dense, rtol=1e-3)  # sampled minimum
    gradient = jax.grad(lambda z_sin: opt.min_boundary_curvature_radius(
        dataclasses.replace(eq.state, Z_sin=z_sin), eq.runtime))(eq.state.Z_sin)
    assert np.all(np.isfinite(np.asarray(gradient))) and np.max(np.abs(np.asarray(gradient))) > 0.0

def test_solve_equilibrium_forwards_verbose(monkeypatch, solovev_eq):
    """The public final-solve helper exposes the VMEC iteration table flag."""
    captured = {}
    result = SimpleNamespace(
        state=solovev_eq.state,
        fsqr=solovev_eq.result.fsqr,
        fsqz=solovev_eq.result.fsqz,
        fsql=solovev_eq.result.fsql,
        iterations=solovev_eq.result.iterations,
        converged=solovev_eq.result.converged,
        # solve_equilibrium prefers the polished state when one exists, so
        # the stub must carry the real result's polished_state=None default.
        polished_state=None,
    )

    def fake_solve_multigrid(inp, **kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(opt, "solve_multigrid", fake_solve_multigrid)
    solved = opt.solve_equilibrium(
        solovev_eq.inp,
        initial_state=solovev_eq.state,
        raise_on_max_iterations=True,
        verbose=True,
        forward_ftol=2.0e-11,
        forward_max_iterations=4321,
    )
    assert solved.state is solovev_eq.state
    assert captured["initial_state"] is solovev_eq.state
    assert captured["raise_on_max_iterations"] is True
    assert captured["verbose"] is True
    assert captured["polish_force_balance"] is False
    assert solved.inp.ftol_array[-1] == 2.0e-11
    assert solved.inp.niter_array[-1] == 4321
    with pytest.raises(ValueError, match="cannot both"):
        opt.solve_equilibrium(
            solovev_eq.inp, forward_ftol=1.0e-10, ftol_array=[1.0e-8]
        )


def test_min_abs_iota_floors_the_profile_not_its_average(solovev_eq):
    """The floor metric reads the profile minimum and ignores the iota sign.

    The distinction is the physical point: a mean target is satisfiable while
    an interior surface sits near zero transform, which is what a
    current-carried finite-beta profile does.  ``solovev`` has a prescribed
    flat ``iota = 1``, so the two agree there and the separation is checked on
    a synthetic profile threaded through the same reducer.
    """
    eq = solovev_eq
    iotas = np.abs(np.asarray(eq.wout.iotas)[1:])
    assert float(opt.min_abs_iota(eq.state, eq.runtime)) == pytest.approx(
        float(iotas.min()), rel=1e-10)
    assert (float(opt.soft_min_abs_iota(eq.state, eq.runtime))
            >= float(iotas.min()) - 1.0e-12)
    assert float(opt.max_abs_iota(eq.state, eq.runtime)) == pytest.approx(
        float(iotas.max()), rel=1e-10)

    # Reducer separation on a profile with a genuine interior minimum, and on
    # its negation: a magnitude floor must not see the transform sign.
    for profile in (jnp.asarray([0.9, 0.5, 0.2, 0.6, 0.8]),
                    jnp.asarray([-0.9, -0.5, -0.2, -0.6, -0.8])):
        magnitude = jnp.abs(profile)
        hard = jnp.min(magnitude)
        soft = jnp.sum(magnitude * jax.nn.softmax(-magnitude / 0.02))
        assert float(hard) == pytest.approx(0.2)
        assert float(jnp.mean(magnitude)) > float(hard)  # mean would not floor
        assert float(hard) <= float(soft) <= float(jnp.max(magnitude))
        assert float(soft) == pytest.approx(0.2, abs=2.0e-2)

    # tau carries the units of iota; a non-positive width has no softmin.
    with pytest.raises(ValueError, match="tau must be positive"):
        opt.soft_min_abs_iota(eq.state, eq.runtime, tau=0.0)


def test_min_abs_iota_gradient_is_finite_and_matches_fd(solovev_eq):
    """``min_abs_iota`` is traceable and its state derivative matches FD."""
    eq = solovev_eq
    tangent = jax.tree.map(jnp.zeros_like, eq.state)
    tangent = dataclasses.replace(
        tangent, R_cos=tangent.R_cos.at[-1, 0].set(1.0))
    value, jvp = jax.jvp(lambda s: opt.min_abs_iota(s, eq.runtime),
                         (eq.state,), (tangent,))
    assert np.isfinite(float(value)) and np.isfinite(float(jvp))
    h = 1.0e-6
    plus = jax.tree.map(lambda a, t: a + h * t, eq.state, tangent)
    minus = jax.tree.map(lambda a, t: a - h * t, eq.state, tangent)
    fd = (opt.min_abs_iota(plus, eq.runtime)
          - opt.min_abs_iota(minus, eq.runtime)) / (2.0 * h)
    np.testing.assert_allclose(float(jvp), float(fd), rtol=2e-5, atol=1e-10)


def test_band_is_zero_inside_and_the_distance_outside(solovev_eq):
    eq = solovev_eq
    ratio = np.asarray(opt.edge_jacobian_ratio(eq.state, eq.runtime))
    assert ratio.shape == (3,) and np.all((ratio > 0) & (ratio <= 1))
    weight = 4.0
    rows = lambda target: np.asarray(opt.residuals_from_tuples(  # noqa: E731
        eq.state, eq.runtime, [(opt.edge_jacobian_ratio, target, weight)]))
    assert np.all(rows(opt.between(0.0, 1.0)) == 0.0)
    assert np.all(rows(opt.at_most(1.5)) == 0.0)
    below = jnp.maximum(1.5 - ratio, 0.0)
    np.testing.assert_array_equal(rows(opt.at_least(1.5)), 2.0 * np.asarray(below))
    np.testing.assert_allclose(rows(opt.at_least(1.5)), 2.0 * (1.5 - ratio), rtol=1e-12)
    np.testing.assert_array_equal(rows(opt.at_most(0.5)),
                                  2.0 * np.maximum(ratio - 0.5, 0.0))
    np.testing.assert_array_equal(rows(opt.between(0.4, 0.6)),
                                  2.0 * (np.maximum(0.4 - ratio, 0.0) + np.maximum(ratio - 0.6, 0.0)))
    assert float(opt.axis_excursion(eq.state, eq.runtime)) == pytest.approx(0.0, abs=1e-12)


def test_band_edge_values_bounds_and_gradients():
    """Degenerate and infinite bounds, NaN, array broadcasting, ties, jit and vmap."""
    x = jnp.asarray([-1.0, 0.0, 0.5, 2.0])
    np.testing.assert_array_equal(opt.between(0.5, 0.5)(x), jnp.abs(x - 0.5))
    with pytest.raises(ValueError, match="lower <= upper"):
        opt.between(2.0, 1.0)
    with pytest.raises(ValueError, match="lower <= upper"):
        opt.between(np.array([0.0, 3.0]), np.array([1.0, 2.0]))
    inf = np.inf
    for band in (opt.at_least(-inf), opt.at_most(inf), opt.between(-inf, inf)):
        assert np.all(np.asarray(band(x)) == 0.0)
    assert np.all(np.isposinf(np.asarray(opt.at_least(inf)(x))))
    assert np.all(np.isposinf(np.asarray(opt.at_most(-inf)(x))))
    # NaN is a failed evaluation, not a satisfied limit.
    for band in (opt.at_least(0.0), opt.at_most(0.0), opt.between(0.0, 1.0)):
        assert np.isnan(float(band(jnp.nan)))
    # Per-element bounds and broadcasting against vector, scalar and column values.
    np.testing.assert_array_equal(
        opt.between(jnp.asarray([0.0, 1.0]), jnp.asarray([0.5, 1.5]))(jnp.asarray([1.0, 0.0])),
        [0.5, 1.0])
    np.testing.assert_array_equal(opt.at_least(jnp.asarray([1.0, 2.0]))(0.0), [1.0, 2.0])
    assert opt.at_most(1.0)(jnp.zeros((3, 1))).shape == (3, 1)
    assert opt.at_least(jnp.zeros(3))(jnp.zeros((2, 3))).shape == (2, 3)
    assert float(opt.at_most(1.0)(0.5)) == 0.0

    # On the bound the value is 0 and the derivative is finite and equals the
    # excess-function convention jnp.maximum(value - bound, 0) (JAX gives 1/2).
    for band, ref in ((opt.at_most(0.5), lambda v: jnp.maximum(v - 0.5, 0.0)),
                      (opt.at_least(0.5), lambda v: jnp.maximum(0.5 - v, 0.0))):
        value, slope = jax.value_and_grad(band)(0.5)
        assert float(value) == 0.0 and np.isfinite(float(slope))
        assert float(slope) == float(jax.grad(ref)(0.5))
        assert float(jax.jvp(band, (0.5,), (1.0,))[1]) == float(slope)
        assert float(jax.grad(band)(0.7)) in (0.0, 1.0, -1.0)

    # A Band is a pytree: it crosses jit and vmap, bounds as arguments.
    jitted = jax.jit(lambda band, v: band(v))
    np.testing.assert_array_equal(jitted(opt.at_most(1.0), x), np.maximum(np.asarray(x) - 1.0, 0.0))
    rows = jax.vmap(lambda band: band(1.0))(opt.at_least(jnp.asarray([0.0, 1.5, 3.0])))
    np.testing.assert_array_equal(rows, [0.0, 0.5, 2.0])
    assert jax.tree_util.tree_leaves(opt.at_most(2.0)) == [2.0]


def test_band_target_in_every_residual_lane(solovev_eq):
    """Weights of 0, per-row weights, one-argument callables, minimize and staged lanes."""
    eq = solovev_eq
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    aspect = float(opt.aspect_ratio(eq.state, eq.runtime))
    zero = opt.residuals_from_tuples(eq.state, eq.runtime, [(opt.aspect_ratio, opt.at_most(1.0), 0.0)])
    assert float(zero[0]) == 0.0
    edge = [(opt.edge_jacobian_ratio, opt.at_least(1.5), np.array([1.0, 4.0, 0.0]))]
    ratio = np.asarray(opt.edge_jacobian_ratio(eq.state, eq.runtime))
    np.testing.assert_array_equal(
        np.asarray(opt.residuals_from_tuples(eq.state, eq.runtime, edge, weight_semantics="residual")),
        np.array([1.0, 4.0, 0.0]) * (1.5 - ratio))
    with pytest.raises(ValueError, match="non-negative"):
        opt.residuals_from_tuples(eq.state, eq.runtime, [(opt.aspect_ratio, opt.at_most(1.0), -1.0)])

    def excess(state, runtime):
        return jnp.maximum(opt.aspect_ratio(state, runtime) - 3.0, 0.0)

    assert aspect > 3.0
    kw = dict(max_mode=1, max_nfev=2)
    # One-argument Equilibrium callable in the finite-difference lane, two stages.
    ref = opt.least_squares([(excess, 0.0, 100.0)], inp, **kw)
    got = opt.least_squares([(lambda e: opt.aspect_ratio(e.state, e.runtime), opt.at_most(3.0), 100.0)],
                            inp, **kw)
    np.testing.assert_array_equal(got.x, ref.x)
    staged = opt.least_squares([(opt.aspect_ratio, opt.at_most(3.0), 100.0)], inp, max_mode=[1, 1], max_nfev=1)
    staged_ref = opt.least_squares([(excess, 0.0, 100.0)], inp, max_mode=[1, 1], max_nfev=1)
    np.testing.assert_array_equal(staged.x, staged_ref.x)
    # Scalarized minimize in the implicit lane.
    x0 = opt.pack_boundary(inp, 1)
    bounds = list(zip(x0 - 0.5, x0 + 0.5))
    minimized = opt.minimize([(excess, 0.0, 100.0)], inp, max_mode=1, bounds=bounds, options={"maxiter": 1})
    banded = opt.minimize([(opt.aspect_ratio, opt.at_most(3.0), 100.0)], inp, max_mode=1,
                          bounds=bounds, options={"maxiter": 1})
    np.testing.assert_array_equal(banded.x, minimized.x)
    # Different bounds in one process give different problems (cache key).
    first = opt.least_squares([(opt.aspect_ratio, opt.at_most(3.0), 100.0)], inp, jac="implicit", **kw)
    second = opt.least_squares([(opt.aspect_ratio, opt.at_most(9.0), 100.0)], inp, jac="implicit", **kw)
    assert not np.array_equal(first.x, second.x)  # the loose limit holds, so x stays at the seed
    # A NaN metric is a failed term, never a satisfied one.
    nan_rows = opt.residuals_from_tuples(eq.state, eq.runtime,
                                         [(lambda s, r: jnp.nan * s.R_cos.sum(), opt.at_most(0.0), 1.0)])
    assert np.all(np.isnan(np.asarray(nan_rows)))


def test_removed_hinge_raises_attribute_error():
    with pytest.raises(AttributeError):
        opt.Hinge  # noqa: B018


def test_stability_terms_match_the_stability_residuals(solovev_eq):
    """The two tuples reproduce the PHIEDGE-scaled hinge rows of the stability residuals."""
    eq = solovev_eq
    state, rt = eq.state, eq.runtime
    dmerc = np.asarray(opt.d_merc_state(state, rt))[2:-1]
    inp = SimpleNamespace(phiedge=1.7, ns_array=[dmerc.size + 3], aphi=[1.0])
    margin = 2.0 * float(np.abs(1.7**2 * dmerc).max())
    terms = opt.stability_terms(inp, margin=margin, weight=9.0, from_s=0.3, edge_factor=3.0)
    s = np.linspace(0.0, 1.0, dmerc.size + 3)[2:-1]
    weights = np.where(s >= 0.3, 9.0 * (1.0 + 2.0 * s**4), 0.0)
    reference = [
        1.7**2 * opt.mercier_stability_residual(state, rt, margin=margin / 1.7**2, smoothing=1e-12),
        1.7**2 * opt.glasser_stability_residual(state, rt, margin=margin / 1.7**2, smoothing=1e-12)]
    for (fun, band, weight), expected in zip(terms, reference):
        np.testing.assert_array_equal(weight, weights)
        rows = np.sqrt(weight) * np.asarray(band(fun(state, rt)))
        np.testing.assert_allclose(rows, np.sqrt(weights) * np.asarray(expected), atol=1e-10)
        assert np.any(rows > 0.0)


@pytest.mark.parametrize("jac", [None, "implicit"])
def test_band_target_matches_a_hand_written_one_sided_term(jac):
    """A band target takes the same optimizer steps as the equivalent excess function.

    Aspect starts near 3.12; the limit 3.0 binds, so the band row is active.
    A second limit that already holds must leave the result unchanged (the jit
    cache keys on the bounds, so a different limit must not reuse the first).
    """
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")

    def excess(state, runtime):
        return jnp.maximum(opt.aspect_ratio(state, runtime) - 3.0, 0.0)

    kw = dict(max_mode=1, jac=jac, max_nfev=2)
    ref = opt.least_squares([(excess, 0.0, 100.0)], inp, **kw)
    got = opt.least_squares([(opt.aspect_ratio, opt.at_most(3.0), 100.0)], inp, **kw)
    np.testing.assert_array_equal(got.x, ref.x)
    assert float(got.cost) == float(ref.cost)
    loose = opt.least_squares([(opt.aspect_ratio, opt.at_most(9.0), 100.0)], inp, **kw)
    assert float(loose.cost) == 0.0


def test_scalar_targets_vs_golden(solovev_eq):
    """Scalars vs golden VMEC2000 wout values: the golden run is an
    independently converged state (ftol 1e-14), so tolerances carry solver
    drift; the iota of this ncurr=0 deck is prescribed (constant 1), hence exact."""
    eq = solovev_eq
    gold = _golden_wout("solovev")
    np.testing.assert_allclose(float(opt.aspect_ratio(eq.state, eq.runtime)),
                               float(gold.aspect), rtol=1e-6)
    np.testing.assert_allclose(float(opt.volume(eq.state, eq.runtime)),
                               float(gold.volume_p), rtol=1e-6)
    np.testing.assert_allclose(float(opt.volume_average_beta(eq.state, eq.runtime)),
                               float(eq.wout.betatotal), rtol=5e-12)
    np.testing.assert_allclose(float(opt.mean_iota(eq.state, eq.runtime)), 1.0,
                               rtol=1e-10)
    np.testing.assert_allclose(float(opt.edge_iota(eq.state, eq.runtime)), 1.0,
                               rtol=1e-10)
    np.testing.assert_allclose(
        float(opt.mean_iota(eq.state, eq.runtime)),
        float(np.mean(np.asarray(gold.iotas)[1:])), rtol=1e-8)


def test_scalar_regression_pins(solovev_eq):
    """Regression pins (converged input.solovev, ns=11; recorded 2026-07-09,
    jax 0.x x64 CPU, deck ftol 1e-14 — loose rtol absorbs BLAS variation)."""
    eq = solovev_eq
    np.testing.assert_allclose(float(opt.aspect_ratio(eq.state, eq.runtime)),
                               3.117998343734321, rtol=1e-6)
    np.testing.assert_allclose(float(opt.mirror_ratio(eq.state, eq.runtime)),
                               0.23876209809674176, rtol=1e-5)
    np.testing.assert_allclose(float(opt.magnetic_well(eq.state, eq.runtime)),
                               -0.05903842888376773, rtol=1e-4)


def test_d_merc(solovev_eq):
    """DMerc objective: identity to the wout engine (golden-validated in
    test_wout_golden.py) plus a golden A/B on interior surfaces (near
    axis/edge carry the usual Mercier noise). Compare the middle surface
    directly to the VMEC2000 reference."""
    eq = solovev_eq
    dm = np.asarray(opt.d_merc(eq))
    assert np.all(np.isfinite(dm))
    np.testing.assert_array_equal(dm, np.asarray(eq.wout.DMerc))
    gold = np.asarray(_golden_wout("solovev").DMerc)
    np.testing.assert_allclose(dm[5], gold[5], rtol=1e-4)
    scale = float(np.max(np.abs(gold[2:-1])))
    np.testing.assert_allclose(dm[2:-1], gold[2:-1],
                               rtol=5e-2, atol=1e-3 * scale)
    # wout-like objects work too (objective usable without a solve)
    np.testing.assert_array_equal(np.asarray(opt.d_merc(_golden_wout("solovev"))), gold)


def test_l_grad_b(solovev_eq):
    """LgradB objective: finiteness, jit parity, grid convergence, pins
    (recorded 2026-07-09, x64 CPU: golden nfp4_QH 0.3238956855163282 m,
    cached solovev 2.2782393147008424 m ~ minor-radius scale)."""
    gqh = _golden_wout("nfp4_QH_warm_start")
    val = float(opt.l_grad_b(gqh))
    assert np.isfinite(val) and 0.0 < val < 100.0
    np.testing.assert_allclose(val, 0.3238956855163282, rtol=1e-8)
    np.testing.assert_allclose(float(opt.l_grad_b(solovev_eq)),
                               2.2782393147008424, rtol=1e-5)
    # jit-clean and equal to eager
    jitted = float(jax.jit(lambda: opt.l_grad_b(gqh))())
    np.testing.assert_allclose(jitted, val, rtol=1e-12)
    # angular-grid refinement changes the hard minimum only mildly
    fine = float(opt.l_grad_b(gqh, ntheta=48, nphi=48))
    np.testing.assert_allclose(fine, val, rtol=5e-2)


def test_l_grad_b_rejects_asymmetric_wout() -> None:
    """The symmetric diagnostic must not silently omit LASYM partners."""
    with pytest.raises(NotImplementedError, match="lasym = False"):
        opt.l_grad_b(SimpleNamespace(lasym=True))


# ---------------------------------------------------------------------------
# QI residual
# ---------------------------------------------------------------------------

QI_KW = dict(nphi=61, nalpha=13, n_bounce=21, include_bounce_endpoints=True,
             softness=2.0e-2, width_weight=1.0, branch_width_weight=0.5,
             branch_width_softness=2.0e-2, profile_weight=0.1,
             shuffle_profile_weight=1.0, shuffle_profile_softness=2.0e-2)


def test_qi_residual_golden_pin():
    """Regression pin: QI residual on the golden nfp4_QH wout (surfaces 0.5, 1.0, mboz = nboz = 10)."""
    pytest.importorskip("booz_xform_jax")
    w = _golden_wout("nfp4_QH_warm_start")
    booz = opt.boozer_modes_from_wout(w, surfaces=[0.5, 1.0], mboz=10, nboz=10)
    ours = opt.quasi_isodynamic_residual(
        bmnc_b=booz["bmnc_b"], xm_b=booz["xm_b"], xn_b=booz["xn_b"],
        iota_b=booz["iota_b"], nfp=booz["nfp"], **QI_KW)
    res = np.asarray(ours["residuals1d"])
    assert np.all(np.isfinite(res))
    np.testing.assert_allclose(float(ours["total"]), 0.1075230265, rtol=1e-6)


def test_qi_regression_pin_and_jit():
    """QI residual on the golden li383_low_res wout: pin, finiteness, jit parity.

    Pin recorded 2026-09-13 (x64 CPU, JAX 0.9.2 and 0.11.1 agree; surfaces
    (0.5, 1.0), mboz=nboz=8) -> total = 0.357984; rtol 1e-3 as before. The
    golden VMEC2000 wout needs no solve and no /tmp state cache. The former
    solovev pin sat on an argmin tie: an axisymmetric |B| has equal minima
    along each field line, so rounding picked the well and the total flipped
    between 0.13626 and 0.13500. The guard below keeps the pinned wells
    unique; smooth wells remove the argmin altogether."""
    pytest.importorskip("booz_xform_jax")
    w = _golden_wout("li383_low_res")
    booz = opt.boozer_modes_from_wout(w, surfaces=[0.5, 1.0], mboz=8, nboz=8)
    out = opt.quasi_isodynamic_residual(
        bmnc_b=booz["bmnc_b"], xm_b=booz["xm_b"], xn_b=booz["xn_b"],
        iota_b=booz["iota_b"], nfp=booz["nfp"], **QI_KW)
    res = np.asarray(out["residuals1d"])
    total = float(out["total"])
    assert np.all(np.isfinite(res))
    # The residual's two argmins read normalized |B| (range 1) per field line
    # over the periodic and the endpoint-inclusive samples.
    grid = qi._qi_grid(
        booz["bmnc_b"], booz["xm_b"], booz["xn_b"], booz["iota_b"], nfp=booz["nfp"],
        weights=None, phimin=0.0,
        **{k: QI_KW[k] for k in ("nphi", "nalpha", "n_bounce",
                                 "include_bounce_endpoints", "softness")})
    bnorm = np.swapaxes(np.asarray(grid[6]), 1, 2)
    for samples in (bnorm[..., :-1], bnorm):
        ordered = np.sort(samples, axis=-1)
        assert np.min(ordered[..., 1] - ordered[..., 0]) > 1.0e-6, "tied well minimum"
    np.testing.assert_allclose(total, 0.35798447568604536, rtol=1e-3)

    total_jit = jax.jit(
        lambda bm: opt.quasi_isodynamic_residual(
            bmnc_b=bm, xm_b=booz["xm_b"], xn_b=booz["xn_b"],
            iota_b=booz["iota_b"], nfp=booz["nfp"], **QI_KW)["total"])(booz["bmnc_b"])
    np.testing.assert_allclose(float(total_jit), total, rtol=1e-12)
    # the wout-level convenience wrapper agrees (same booz configuration)
    total_wrap = float(opt.quasi_isodynamic_residual_from_wout(
        w, surfaces=[0.5, 1.0], mboz=8, nboz=8, **QI_KW)["total"])
    np.testing.assert_allclose(total_wrap, total, rtol=1e-12)


# ---------------------------------------------------------------------------
# Boundary dofs + least-squares driver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deck", ["solovev", "li383_low_res"])
def test_boundary_pack_roundtrip(deck):
    """VmecInput -> dofs -> VmecInput is the identity (and dofs survive edits)."""
    inp = VmecInput.from_file(DATA_DIR / f"input.{deck}")
    for max_mode in (1, 2):
        x = opt.pack_boundary(inp, max_mode)
        assert x.size == len(opt.boundary_dof_names(inp, max_mode))
        assert opt.unpack_boundary(inp, x, max_mode) == inp
        x2 = x + 1e-3 * (1.0 + np.arange(x.size))
        inp2 = opt.unpack_boundary(inp, x2, max_mode)
        np.testing.assert_array_equal(opt.pack_boundary(inp2, max_mode), x2)
        assert inp2 != inp
    # RBC(0,0) (major radius) is not a dof
    assert "RBC(0,0)" not in opt.boundary_dof_names(inp, 2)

    # It can be released explicitly without adding the null ZBS(0,0) mode.
    names = opt.boundary_dof_names(inp, 2, vary_major_radius=True)
    x = opt.pack_boundary(inp, 2, vary_major_radius=True)
    assert names[-1] == "RBC(0,0)" and "ZBS(0,0)" not in names
    x[-1] *= 1.1
    changed = opt.unpack_boundary(inp, x, 2, vary_major_radius=True)
    assert changed.rbc[changed.ntor, 0] == pytest.approx(x[-1])
    arrays = opt.boundary_arrays_from_x(inp, x, 2, vary_major_radius=True)
    np.testing.assert_allclose(np.asarray(arrays[0]), changed.rbc)
    np.testing.assert_allclose(np.asarray(arrays[1]), changed.zbs)
    with pytest.raises(ValueError, match="boundary dofs"):
        opt.boundary_arrays_from_x(inp, x[:-1], 2, vary_major_radius=True)
    with pytest.raises(ValueError, match="expected"):
        opt.unpack_boundary(inp, x[:-1], 2, vary_major_radius=True)

    asymmetric = dataclasses.replace(inp, lasym=True)
    asymmetric_x = opt.pack_boundary(asymmetric, 1)
    asymmetric_arrays = opt.boundary_arrays_from_x(asymmetric, asymmetric_x, 1)
    assert len(asymmetric_arrays) == 4
    assert opt.unpack_boundary(asymmetric, asymmetric_x, 1) == asymmetric


def test_ess_scale():
    """ESS trust-region scaling: exp(-alpha*level), normalized at level 1."""
    inp = VmecInput.from_file(DATA_DIR / "input.li383_low_res")
    names = opt.boundary_dof_names(inp, 2)
    scale = opt._ess_scale(inp, 2, 1.2)
    assert scale.shape == (len(names),)
    lut = dict(zip(names, scale))
    np.testing.assert_allclose(lut["RBC(0,1)"], 1.0)             # level 1
    np.testing.assert_allclose(lut["RBC(2,2)"], np.exp(-1.2))    # level 2
    assert np.all(scale <= 1.0 + 1e-12)
    assert opt._ess_scale(inp, 2, 0.0, vary_major_radius=True).shape == (
        len(names) + 1,)


def test_least_squares_smoke(solovev_eq):
    """2-iteration FD least squares on solovev (aspect target only) improves.

    max_mode=1 on this axisymmetric deck gives 2 dofs (RBC(0,1), ZBS(0,1));
    the initial aspect is ~3.118, the target 4.0, and a handful of
    finite-difference trust-region steps must strictly reduce the cost.
    """
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    aspect0 = float(opt.aspect_ratio(solovev_eq.state, solovev_eq.runtime))
    cost0 = 0.5 * (aspect0 - 4.0) ** 2
    res = opt.least_squares([(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=1,
                            max_nfev=4, diff_step=1e-4)
    assert res.cost < cost0
    assert isinstance(res.input, VmecInput)
    assert res.equilibrium is not None  # last trial solve (not necessarily res.x)
    best = opt.solve_equilibrium(res.input)
    aspect1 = float(opt.aspect_ratio(best.state, best.runtime))
    assert abs(aspect1 - 4.0) < abs(aspect0 - 4.0)
    # the optimized input reproduces the reported dofs
    np.testing.assert_array_equal(opt.pack_boundary(res.input, 1), res.x)


def test_least_squares_implicit_smoke(solovev_eq):
    """3-iteration jac='implicit' least squares on solovev improves the cost.

    Same aspect-only objective as the finite-difference smoke above, but the
    Jacobian comes from the Phase-6 implicit-gradient path
    (``vmex.core.implicit``): one hot-restarted forward solve per trial
    boundary plus one linearized-KKT solve for all dofs — gradient cost
    ~O(1 equilibrium solve) independent of the dof count.
    """
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    aspect0 = float(opt.aspect_ratio(solovev_eq.state, solovev_eq.runtime))
    cost0 = 0.5 * (aspect0 - 4.0) ** 2
    res = opt.least_squares([(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=1,
                            jac="implicit", max_nfev=3)
    assert res.cost < cost0
    best = opt.solve_equilibrium(res.input)
    aspect1 = float(opt.aspect_ratio(best.state, best.runtime))
    assert abs(aspect1 - 4.0) < abs(aspect0 - 4.0)


def test_minimize_scalarized_implicit_smoke(solovev_eq):
    """L-BFGS-B lowers the same cost with a finite reverse gradient."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    x0 = opt.pack_boundary(inp, 1)
    cost0 = 0.5 * (float(opt.aspect_ratio(
        solovev_eq.state, solovev_eq.runtime)) - 4.0) ** 2
    bounds = list(zip(x0 - 0.5, x0 + 0.5))
    res = opt.minimize(
        [(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=1,
        bounds=bounds, options={"maxiter": 1})
    assert res.cost < cost0
    assert np.isfinite(res.optimality)
    assert np.all(np.isfinite(res.jac))
    assert np.all(res.x >= x0 - 0.5) and np.all(res.x <= x0 + 0.5)
    assert isinstance(res.input, VmecInput)


def test_least_squares_forwards_the_jacobian_certificate_knobs(monkeypatch):
    """``jacobian_adjoint_tol`` and ``jacobian_adjoint_maxiter`` reach the solver config, per stage."""
    from vmex.core import implicit as imp

    seen = []
    make_config = imp.make_config
    monkeypatch.setattr(imp, "make_config", lambda *a, **k: seen.append(k) or make_config(*a, **k))
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    opt.least_squares([(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=(1, 1), jac="implicit",
                      jacobian_adjoint_tol=3e-5, jacobian_adjoint_maxiter=7, max_nfev=1)
    assert len(seen) == 2
    assert all(k["jacobian_adjoint_tol"] == 3e-5 and k["jacobian_adjoint_maxiter"] == 7 for k in seen)


def test_minimize_max_mode_schedule():
    """A ``max_mode`` schedule chains scalar stages through ``result.input``."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    res = opt.minimize([(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=(1, 1),
                       options={"maxiter": 1})
    assert len(res.stage_results) == 2 and res.stage_results[-1] is res
    np.testing.assert_array_equal(opt.pack_boundary(res.input, 1), res.x)
    with pytest.raises(ValueError, match="x0 cannot be combined"):
        opt.minimize([(opt.aspect_ratio, 4.0, 1.0)], inp, max_mode=(1, 2), x0=res.x)


def test_scipy_bfgs_scalar_lane_completes_and_descends():
    """SciPy BFGS and L-BFGS-B complete on the public scalar lane and descend.

    Objective-term problems assemble ``value_and_grad`` from the same
    certified residual/Jacobian lane as least squares (value ``0.5 r.r``,
    gradient ``J^T r``), and uncertified trials get the smooth
    objective-scale wall pair — so Wolfe line searches see consistent
    value/slope data at every trial and terminate instead of collapsing on
    stale gradients or 1e12-scale cliffs (the QI BFGS stall).  Measured on
    this 2-dof problem: BFGS 3.89e-01 -> 1.55e-06 in 3 iterations (6
    evaluations), L-BFGS-B -> 3.64e-05 in 2; bounds carry ample margin.
    """
    import scipy.optimize

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")

    def elongation_excess(state, runtime):
        return jax.numpy.maximum(opt.max_elongation(state, runtime) - 8.0, 0.0)

    problem = opt.VmecProblem.from_tuples(
        inp,
        [(opt.aspect_ratio, 4.0, 1.0), (elongation_excess, 0.0, 1.0)],
        max_mode=1,
        use_ess=True,
    )
    value0, gradient0 = problem.value_and_grad(problem.x0)
    residual0, jacobian0 = problem.residual_and_jac(problem.x0)
    np.testing.assert_allclose(
        value0, 0.5 * float(residual0 @ residual0), rtol=1e-12)
    np.testing.assert_allclose(gradient0, jacobian0.T @ residual0, rtol=1e-12)

    bfgs = scipy.optimize.minimize(
        problem.fun, problem.x0, jac=problem.grad, method="BFGS",
        options={"maxiter": 3})
    assert bfgs.nit >= 2
    assert np.all(np.isfinite(bfgs.jac))
    assert float(bfgs.fun) < 1.0e-3 < value0

    lbfgsb = scipy.optimize.minimize(
        problem.fun, problem.x0, jac=problem.grad, method="L-BFGS-B",
        options={"maxiter": 2, "maxls": 8})
    assert float(lbfgsb.fun) < 1.0e-2 < value0

    # Same-budget least-squares reference on the identical problem object.
    reference = scipy.optimize.least_squares(
        problem.residual, problem.x0, jac=problem.residual_jac,
        x_scale=problem.scales, max_nfev=int(bfgs.nfev))
    assert float(reference.cost) < value0

    # Malformed decision vectors stay on the finite wall instead of raising.
    bad_value, bad_gradient = problem.value_and_grad(
        np.zeros(problem.x0.size + 1))
    assert bad_value == 1.0e12
    np.testing.assert_array_equal(bad_gradient, np.zeros_like(problem.x0))


@pytest.mark.parametrize("case", ["li383_low_res", "up_down_asymmetric_tokamak"])
def test_equilibrium_from_x_is_the_state_the_objective_read(case, monkeypatch):
    """Materialization preserves the objective state and reports its force residuals."""
    from vmex.core import implicit as im, solver
    from vmex.core.statephysics import mean_iota

    inp = VmecInput.from_file(DATA_DIR / f"input.{case}")
    if inp.lasym:
        inp = dataclasses.replace(inp, ns_array=np.array([11]),
            ftol_array=np.array([1e-12]), niter_array=np.array([4000]))
    problem = opt.make_problem(
        inp, objective_terms=[(opt.mean_iota, 0.0, 1.0)], max_mode=1)
    cfg = problem.metadata["config"]
    calls = []
    def evaluate(state, runtime):
        calls.append(state)
        return solver.evaluate_forces(state, runtime)
    monkeypatch.setattr(opt, "evaluate_forces", evaluate)
    before = problem.equilibrium_from_x(problem.x0)
    assert len(calls) == 1
    objective = float(np.asarray(problem.residual(problem.x0))[0])
    assert len(calls) == 1
    after = problem.equilibrium_from_x(problem.x0)
    assert len(calls) == 2
    names = ("fsqr", "fsqz", "fsql")
    for eq in (before, after):
        assert eq.state is im._LAST_REFINED[cfg][1]
        _, residuals, _ = solver.evaluate_forces(eq.state, eq.runtime)
        reported = [getattr(eq.result, name) for name in names]
        np.testing.assert_allclose(reported, [float(getattr(residuals, name)) for name in names],
                                   rtol=1e-12, atol=0.0)
        np.testing.assert_array_equal(reported, [getattr(eq.wout, name) for name in names])
        np.testing.assert_allclose(
            float(mean_iota(eq.state, eq.runtime)), objective, rtol=1e-12)
        np.testing.assert_allclose(
            float(np.mean(np.asarray(eq.wout.iotas)[1:])), objective, rtol=1e-12)
    for a, b in zip(jax.tree.leaves(before.state), jax.tree.leaves(after.state)):
        np.testing.assert_array_equal(a, b)
    # One restart evaluation; the loose stopping threshold prevents an update.
    restarted = solver.solve(before.inp, before.runtime.resolution, initial_state=before.state,
        ftol=1.0, max_iterations=1, mode="jit", device=None, use_fft=False)
    assert restarted.iterations == 1
    np.testing.assert_allclose([getattr(before.result, name) for name in names],
        [getattr(restarted, name) for name in names], rtol=1e-10, atol=1e-24)

    # A missing refined state remains uncertified.
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(im._LAST_REFINED, cfg)
        patch.setattr(im, "_host_solve_and_mask_status", lambda *args: None)
        with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
            problem.equilibrium_from_x(problem.x0)


def test_from_loss_honors_bound_scalar_method_literally():
    """The ``loss=`` lane uses a bound scalar objective method exactly as passed.

    ``QuasisymmetryRatioResidual.total_state`` is bound to an owner that also
    exposes the vector ``residuals_state``; the scalar lane used to swap in
    those rows through the objective-tuple substitution, which surfaced as a
    confusing ``jax.lax.cond`` branch-shape error (``float64[N]`` vs
    ``float64[]``) at the first ``fun`` evaluation.  The loss must be honored
    literally, and vector or non-traceable losses must be rejected with
    actionable errors before any optimizer sees them.
    """
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    qs = opt.QuasisymmetryRatioResidual(SURFACES, 1, -1)

    problem = opt.VmecProblem.from_loss(inp, qs.total_state, max_mode=1)
    value = float(problem.fun(problem.x0))
    assert np.isfinite(value)
    eq = problem.equilibrium_from_x(problem.x0)
    expected = float(jax.device_get(qs.total_state(eq.state, eq.runtime)))
    # The materialized equilibrium is the refined fixed point the problem
    # evaluated, so the two agree to roundoff.
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-14)

    with pytest.raises(ValueError, match="must return a scalar"):
        opt.VmecProblem.from_loss(inp, qs.residuals_state, max_mode=1)
    with pytest.raises(ValueError, match=r"\(state, runtime\)"):
        opt.VmecProblem.from_loss(inp, qs.J, max_mode=1)


def test_certified_trial_guards_reject_stale_or_missing_memo(monkeypatch):
    """Reject uncertified derivatives and equilibria on both objective lanes."""
    import itertools

    from vmex.core import implicit as implicit_module

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )

    class _DropWrites(implicit_module._LAST_SOLVE.__class__):
        def __setitem__(self, key, value):  # simulate an evicted memo slot
            pass

    problem = opt.VmecProblem.from_tuples(
        inp, [(opt.aspect_ratio, 4.0, 1.0)], max_mode=1, use_ess=False,
    )
    holder = problem.metadata["holder"]
    rows0 = problem.residual(problem.x0)
    wall = max(10.0 * (0.5 * float(rows0 @ rows0)), 1.0)
    value0, gradient0 = problem.value_and_grad(problem.x0)
    assert np.isfinite(value0) and np.all(np.isfinite(gradient0))

    with monkeypatch.context() as m:
        m.setattr(implicit_module, "_LAST_SOLVE", _DropWrites())
        problem._vg_cache = None
        failed_before = holder["failed_trials"]
        value, gradient = problem.value_and_grad(problem.x0)
        assert np.isclose(value, wall, rtol=1e-12, atol=0.0)
        np.testing.assert_array_equal(gradient, np.zeros_like(problem.x0))
        assert holder["failed_trials"] == failed_before + 1
        problem._rj_cache = None
        jacobian = problem.residual_jac(problem.x0)
        assert np.all(np.isfinite(jacobian))
        assert holder["last_jac_key"] == FunctionProblem._key(problem.x0)
        with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
            problem.equilibrium_from_x(problem.x0)

    with monkeypatch.context() as m:
        nonce = itertools.count()
        m.setattr(
            implicit_module, "_params_key",
            lambda params: f"nonce-{next(nonce)}".encode(),
        )
        problem._vg_cache = None
        failed_before = holder["failed_trials"]
        value, gradient = problem.value_and_grad(problem.x0)
        assert np.isclose(value, wall, rtol=1e-12, atol=0.0)
        np.testing.assert_array_equal(gradient, np.zeros_like(problem.x0))
        assert holder["failed_trials"] == failed_before + 1
        with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
            problem.equilibrium_from_x(problem.x0)

    scalar = opt.VmecProblem.from_loss(
        inp,
        lambda state, runtime: 0.5 * (opt.aspect_ratio(state, runtime) - 4.0) ** 2,
        max_mode=1,
        use_ess=False,
    )
    sholder = scalar.metadata["holder"]
    svalue0 = float(scalar.fun(scalar.x0))
    swall = max(10.0 * abs(svalue0), 1.0)
    with monkeypatch.context() as m:
        m.setattr(implicit_module, "_LAST_SOLVE", _DropWrites())
        scalar._vg_cache = None
        failed_before = sholder["failed_trials"]
        value, gradient = scalar.value_and_grad(scalar.x0)
        assert np.isclose(value, swall, rtol=1e-12, atol=0.0)
        np.testing.assert_array_equal(gradient, np.zeros_like(scalar.x0))
        assert sholder["failed_trials"] == failed_before + 1
        with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
            scalar.equilibrium_from_x(scalar.x0)

    for lane in (problem, scalar):
        lane.equilibrium_from_x(lane.x0)
        cfg = lane.metadata["config"]
        key, result = implicit_module._LAST_SOLVE[cfg]
        for fsq in (np.inf, (cfg.max_fsq_ratio + 1) * cfg.ftol):
            with monkeypatch.context() as m:
                failed = dataclasses.replace(result, converged=False, fsqr=fsq, fsqz=0., fsql=0.)
                m.setitem(implicit_module._LAST_SOLVE, cfg, (key, failed))
                with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
                    lane.equilibrium_from_x(lane.x0)
        with monkeypatch.context() as m:
            usable = dataclasses.replace(result, converged=False, fsqr=cfg.ftol, fsqz=0., fsql=0.)
            m.setitem(implicit_module._LAST_SOLVE, cfg, (key, usable))
            assert not lane.equilibrium_from_x(lane.x0).result.converged
        with monkeypatch.context() as m:
            m.setitem(implicit_module._LAST_REFINED, cfg,
                      (*implicit_module._LAST_REFINED[cfg][:2], True))
            with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
                lane.equilibrium_from_x(lane.x0)

    # Malformed fun input: finite wall, no solve.
    assert scalar.fun(np.zeros(scalar.x0.size + 1)) == 1.0e12


def test_least_squares_implicit_jac_chunking(solovev_eq):
    """The R17.1 chunked implicit Jacobian matches the unchunked one:
    ``jac_chunk_size`` only changes how the per-dof columns are batched
    (:func:`solvax.chunk_map`), so the Jacobian at the initial boundary must
    be identical.  ``max_nfev=1`` keeps it cheap; solovev has 2 dofs so
    ``jac_chunk_size=1`` is a real 2-chunk pass."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    obj = [(opt.aspect_ratio, 4.0, 1.0)]
    # explicit None pins the unchunked reference (default is "auto")
    ref = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                            jac_chunk_size=None, max_nfev=1)
    assert ref.jac.shape[1] == 2  # RBC(0,1), ZBS(0,1)
    for chunk in (1, 2, "auto"):
        got = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                                jac_chunk_size=chunk, max_nfev=1)
        assert got.jac.shape == ref.jac.shape
        np.testing.assert_allclose(got.jac, ref.jac, rtol=1e-8, atol=1e-10,
                                   err_msg=f"chunk={chunk!r}")


def test_auto_jac_chunk_stays_bounded_with_large_device(monkeypatch):
    """A reported accelerator budget must not turn ``auto`` into one vmap."""
    monkeypatch.setattr(opt, "auto_chunk_size", lambda dim: dim)
    assert opt._auto_jac_chunk(120) == 10
    assert opt._auto_jac_chunk(8) == 2
    assert opt._auto_jac_chunk(48) == 6
    assert opt._auto_jac_chunk(53) == 8  # do not serialize a prime-size batch


def test_jacobian_certificate_retains_the_worst_residual_evidence():
    """A failed column carries enough evidence for the typed public error."""
    report = SimpleNamespace(
        iterations=jnp.array([3, 5]), converged=jnp.array([True, False]),
        residual_norm=jnp.array([1.0e-8, 2.0e-3]),
        tolerance=jnp.array([1.0e-6, 1.0e-4]),
    )
    np.testing.assert_allclose(
        opt._linear_response_summary(report), [5, 1, 2.0e-3, 1.0e-4, 8, 2]
    )


def test_jacobian_layout_checks_active_paths_and_preserves_user_errors():
    """Reverse-only rules can be nested, unused, or broken in their own code."""
    @jax.custom_vjp
    def identity(x):
        return x

    identity.defvjp(lambda x: (x, None), lambda _, g: (g,))

    def conditional(p, z):
        return [p, jax.lax.cond(p > 0, jnp.sin, identity, z)]

    def inactive(p, z):
        return [p, z + jax.lax.stop_gradient(identity(z))]

    shared = jax.jit(jnp.sin)
    assert opt._jacobian_layout(lambda p, z: [shared(p), shared(z)], 1., 2., "auto") == ([1, 1], False)
    assert opt._jacobian_layout(conditional, 1., 2., "auto") == ([1, 1], True)
    assert opt._jacobian_layout(inactive, 1., 2., "auto") == ([1, 1], False)

    def broken(x):
        raise TypeError("objective bug")

    @jax.custom_vjp
    def invalid(x):
        return x

    invalid.defvjp(broken, lambda _, g: (g,))
    with pytest.raises(TypeError, match="objective bug"):
        opt._jacobian_layout(lambda p, z: [p, invalid(z)], 1., 2., "auto")


def test_auto_jacobian_takes_the_reverse_adjoint_for_a_reverse_only_row(monkeypatch, capsys):
    """Auto selects reverse for a custom VJP, forced forward methods explain the limitation."""
    from vmex.core import errors

    @jax.custom_vjp
    def reverse_only(value):
        return value

    reverse_only.defvjp(lambda value: (value, None), lambda _, g: (g,))
    inp = VmecInput.from_file(DATA_DIR / "input.solovev").change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(inp, ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]),
                              niter_array=np.asarray([1000]))
    reverse_only = jax.jit(reverse_only)
    terms = [(lambda state, rt: reverse_only(opt.aspect_ratio(state, rt)), 4.0, 1.0),
             (opt.volume_average_beta, 0.01, 10.0)]
    reference = opt.VmecProblem.from_tuples(inp, [(opt.aspect_ratio, 4.0, 1.0), terms[1]], max_mode=2,
                                            implicit_jacobian_method="reverse_adjoint", use_ess=False)
    monkeypatch.setattr(errors, "_NOTICED", set())
    calls = []
    original = opt._problem_jit

    def observe(key, slot, build):
        fn = original(key, slot, build)
        if slot != "gradient_reverse":
            return fn

        def record(*args):
            calls.append(slot)
            return fn(*args)

        return record

    monkeypatch.setattr(opt, "_problem_jit", observe)
    auto = opt.VmecProblem.from_tuples(inp, terms, max_mode=2, use_ess=False)
    jac = reference.residual_jac(reference.x0)
    _, host_gradient = auto.value_and_grad(auto.x0)
    assert calls == ["gradient_reverse"]
    np.testing.assert_allclose(host_gradient, jac.T @ auto.residual(auto.x0), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(auto.residual_jac(auto.x0), jac, rtol=1e-10, atol=1e-14)
    assert "reverse-mode derivative (jax.custom_vjp)" in capsys.readouterr().out
    x = auto.x0
    np.testing.assert_allclose(jax.jit(auto.jax_residual_jac)(x), jac, rtol=1e-10, atol=1e-14)
    _, gradient = jax.jit(auto.jax_value_and_grad)(x)
    np.testing.assert_allclose(gradient, jac.T @ auto.residual(x), rtol=1e-9, atol=1e-12)
    for method in ("block_tridiagonal", "forward_gmres"):
        forced = opt.VmecProblem.from_tuples(inp, terms, max_mode=2, implicit_jacobian_method=method, use_ess=False)
        with pytest.raises(TypeError, match=f"implicit_jacobian_method='{method}' differentiates every row"):
            forced.residual_jac(forced.x0)
        with pytest.raises(TypeError, match=f"implicit_jacobian_method='{method}' differentiates every row"):
            jax.jit(forced.jax_residual_jac).lower(x)

    # psi_edge is independent of these boundary dofs. The actual column
    # builder differentiates the full parameter tree, including zero tangents.
    def fixed(state, rt):
        return reverse_only(rt.setup.psi_edge) + opt.aspect_ratio(state, rt)

    profile = opt.VmecProblem.from_tuples(inp, [(fixed, 4.0, 1.0), terms[1]], max_mode=2, use_ess=False)
    jax.jit(profile.jax_residual_jac).lower(x)

    def inactive(state, rt):
        value = opt.aspect_ratio(state, rt)
        return value + reverse_only(jax.lax.stop_gradient(value))

    forward = opt.VmecProblem.from_tuples(inp, [(inactive, 4.0, 1.0), terms[1]], max_mode=2,
                                          implicit_jacobian_method="block_tridiagonal", use_ess=False)
    np.testing.assert_allclose(forward.residual_jac(x), jac, rtol=1e-7, atol=1e-10)

    # Scalar auto already starts in reverse. A failed solve must retain
    # its certificate error rather than retrying an impossible forward JVP.
    original_jit = opt._problem_jit

    def fail_reverse(key, slot, build):
        if slot == "jac_reverse":
            return lambda *_: jnp.full((1, len(x)), jnp.nan)
        if slot == "jac_gmres":
            return lambda *_: pytest.fail("forward retry on a reverse-only row")
        return original_jit(key, slot, build)

    monkeypatch.setattr(opt, "_problem_jit", fail_reverse)
    scalar = opt.VmecProblem.from_tuples(inp, terms[:1], max_mode=2, use_ess=False)
    with pytest.raises(AdjointSolveError, match="reverse Jacobian"):
        scalar.residual_jac(scalar.x0)


def test_uncertified_jacobian_falls_back_or_raises_with_evidence(monkeypatch, capsys):
    """Automatic lanes retry reverse with a notice; forced lanes fail with the certificate and no notice."""
    from vmex.core import errors

    monkeypatch.setattr(errors, "_NOTICED", set())
    candidate = np.zeros((2, 3))
    reverse = np.ones_like(candidate)
    missed = jnp.asarray([5.0, 1.0, 2.0e-3, 1.0e-4])
    calls = []

    def reverse_candidate():
        calls.append(True)
        return reverse

    got, used_reverse = opt._select_host_jacobian(
        candidate, missed, jac_solver="auto",
        reverse_candidate=reverse_candidate,
    )
    np.testing.assert_array_equal(got, reverse)
    assert used_reverse and len(calls) == 1
    assert "1 implicit-Jacobian columns missed tolerance 0.0001" in capsys.readouterr().out

    monkeypatch.setattr(errors, "_NOTICED", set())
    for method in ("block", "gmres"):
        with pytest.raises(AdjointSolveError) as caught:
            opt._select_host_jacobian(
                candidate, missed, jac_solver=method,
                reverse_candidate=reverse_candidate,
            )
        assert caught.value.iterations == 5
        assert caught.value.residual_norm == 2.0e-3
        assert caught.value.tolerance == 1.0e-4
    assert len(calls) == 1
    assert "reverse adjoint" not in capsys.readouterr().out

    certified = missed.at[1].set(0.0)
    got, used_reverse = opt._select_host_jacobian(
        candidate, certified, jac_solver="block",
        reverse_candidate=reverse_candidate,
    )
    np.testing.assert_array_equal(got, candidate)
    assert not used_reverse and len(calls) == 1

    def reverse_failure():
        raise RuntimeError("reverse failed")

    with pytest.raises(RuntimeError, match="reverse failed"):
        opt._select_host_jacobian(
            candidate, missed, jac_solver="auto",
            reverse_candidate=reverse_failure,
        )
    with pytest.raises(FloatingPointError, match="invalid.*certificate"):
        opt._select_host_jacobian(
            candidate, jnp.asarray([1.0, jnp.nan]), jac_solver="auto",
            reverse_candidate=reverse_candidate,
        )

    jax_fallback = jax.jit(
        lambda matrix, summary: opt._select_jax_jacobian(
            matrix, summary, lambda: jnp.ones((2, 3))
        )
    )
    np.testing.assert_array_equal(jax_fallback(candidate, missed), reverse)
    np.testing.assert_array_equal(jax_fallback(candidate, certified), candidate)
    np.testing.assert_array_equal(
        jax_fallback(
            candidate, jnp.asarray([1.0, jnp.nan, 0.0, 1.0])), reverse
    )

    nonfinite = np.full_like(candidate, np.nan)
    got, used_reverse = opt._select_host_jacobian(
        nonfinite, certified, jac_solver="auto",
        reverse_candidate=reverse_candidate,
    )
    np.testing.assert_array_equal(got, reverse)
    assert used_reverse
    with pytest.raises(AdjointSolveError, match="non-finite"):
        opt._select_host_jacobian(
            nonfinite, certified, jac_solver="block",
            reverse_candidate=reverse_candidate,
        )
    np.testing.assert_array_equal(
        jax_fallback(nonfinite, certified), reverse
    )


def test_least_squares_implicit_jac_solver_block(monkeypatch):
    """The R25.2 block-tridiagonal Jacobian (``jac_solver="block"``: colored
    jvp probes, one :func:`solvax.block_thomas_factor`, GMRES-certified
    columns) must agree with the per-dof GMRES path to the solver tolerance
    (``adjoint_tol = 1e-6``)."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(
        mpol=3, ntor=0, ntheta=12, nzeta=4,
    )
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )
    obj = [(opt.aspect_ratio, 4.0, 1.0)]

    def elongation_excess(state, runtime):
        return jax.numpy.maximum(
            opt.max_elongation(state, runtime) - 8.0, 0.0
        )

    ref = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                            jac_solver="gmres", max_nfev=1)
    # The compiled Jacobian takes the host-solved state as an argument: an
    # in-graph pure_callback makes JAX skip the persistent cache.
    jac_calls = []
    problem_jit = opt._problem_jit

    def spy_problem_jit(key, slot, build):
        fn = problem_jit(key, slot, build)
        return (lambda *a: jac_calls.append((fn, a)) or fn(*a)) if slot == "jac" else fn

    monkeypatch.setattr(opt, "_problem_jit", spy_problem_jit)
    # The public problem uses cost weights: weight=4 scales residuals and
    # their Jacobian by sqrt(4)=2.  It exposes the same block engine the
    # compatibility driver used to keep private.
    problem = opt.VmecProblem.from_tuples(
        inp,
        [(opt.aspect_ratio, 4.0, 4.0), (elongation_excess, 0.0, 1.0)],
        max_mode=1,
        implicit_jacobian_method="block_tridiagonal",
        use_ess=False,
    )
    residual, weighted_jac = problem.residual_and_jac(problem.x0)
    monkeypatch.undo()
    jac_jit, jac_args = jac_calls[0]
    assert "callback" not in jac_jit.lower(*jac_args).as_text()

    # A zero-step warm prediction must reproduce the Jacobian's refined
    # equilibrium, including the correction to the solver's iterate.
    from vmex.core import implicit as implicit_module

    predicted = []
    host_solve_status = implicit_module._host_solve_and_mask_status

    def record_prediction(cfg, params):
        predicted.append(implicit_module._PERTURB_SEED[cfg])
        return host_solve_status(cfg, params)

    with monkeypatch.context() as patch:
        patch.setattr(implicit_module, "_host_solve_and_mask_status", record_prediction)
        np.testing.assert_array_equal(problem.residual(problem.x0), residual)
    seed, = predicted
    for predicted_field, refined_field in zip(jax.tree.leaves(seed), jax.tree.leaves(jac_args[1]), strict=True):
        np.testing.assert_allclose(predicted_field, refined_field, rtol=0.0, atol=2e-15)
    compiled = problem.compile_residual_and_jacobian(progress=False)
    got_jac = weighted_jac[0] / 2.0
    reverse = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                                jac_solver="reverse", max_nfev=1)
    reverse_problem = opt.VmecProblem.from_tuples(
        inp,
        obj,
        max_mode=1,
        implicit_jacobian_method="reverse_adjoint",
        use_ess=False,
    )
    assert np.all(np.isfinite(np.asarray(
        reverse_problem.jax_residual_jac(reverse_problem.x0)
    )))
    assert got_jac.shape == ref.jac[0].shape
    np.testing.assert_allclose(residual[0] / 2.0, ref.fun[0], rtol=1e-12)
    np.testing.assert_allclose(got_jac, ref.jac[0], rtol=1e-6, atol=1e-8)
    assert residual[1] == 0.0
    assert np.all(np.isfinite(weighted_jac[1]))
    np.testing.assert_allclose(reverse.jac, ref.jac, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(problem.grad(problem.x0),
                               weighted_jac.T @ residual, rtol=1e-6)
    jax_value, jax_gradient = problem.jax_value_and_grad(jax.numpy.asarray(problem.x0))
    np.testing.assert_allclose(jax_value, 0.5 * residual @ residual, rtol=1e-10)
    np.testing.assert_allclose(jax_gradient, weighted_jac.T @ residual, rtol=1e-6)
    graph_value, graph_gradient = jax.value_and_grad(problem.jax_fun)(
        jax.numpy.asarray(problem.x0)
    )
    np.testing.assert_allclose(problem.jax_fun(problem.x0), jax_value, rtol=1e-12)
    np.testing.assert_allclose(graph_value, jax_value, rtol=1e-12)
    np.testing.assert_allclose(graph_gradient, jax_gradient, rtol=1e-12)
    gmres_problem = opt.VmecProblem.from_tuples(
        inp,
        [(opt.aspect_ratio, 4.0, 4.0), (elongation_excess, 0.0, 1.0)],
        max_mode=1,
        implicit_jacobian_method="forward_gmres",
        use_ess=False,
    )
    np.testing.assert_allclose(
        jax.grad(gmres_problem.jax_fun)(jax.numpy.asarray(problem.x0)),
        jax_gradient, rtol=1e-6,
    )
    # Concrete calls reuse the host lane; the traced program (a user's
    # jax.jit) must still agree with it.
    with jax.disable_jit(False):
        traced_value, traced_gradient = jax.jit(problem.jax_value_and_grad)(
            jax.numpy.asarray(problem.x0)
        )
    np.testing.assert_allclose(traced_value, jax_value, rtol=1e-10)
    np.testing.assert_allclose(traced_gradient, jax_gradient, rtol=1e-10)
    assert np.all(np.isfinite(np.asarray(problem.jax_residual_jac(problem.x0))))
    assert problem.input_from_x(problem.x0) == inp
    np.testing.assert_array_equal(problem.x_from_input(inp), problem.x0)
    # The exact seed solve is already cached. Materializing it must not launch
    # a redundant JAX graph (important for field-only GPU workflows).
    def unexpected_device_execution(_value):
        raise AssertionError("cached equilibrium triggered device execution")

    with monkeypatch.context() as patch:
        patch.setattr(opt.jax, "device_get", unexpected_device_execution)
        accepted = problem.equilibrium_from_x(problem.x0)
    assert accepted.inp == inp
    assert accepted.result.converged
    with pytest.raises(RuntimeError, match="usable VMEC equilibrium"):
        problem.equilibrium_from_x(np.full_like(problem.x0, np.nan))
    np.testing.assert_allclose(problem.residual_jac(problem.x0), weighted_jac)
    with pytest.raises(ValueError, match="ntheta"):
        opt.elongation_profile(
            accepted.state, accepted.runtime, ntheta=3, nphi=1
        )
    asymmetric_runtime = dataclasses.replace(
        accepted.runtime,
        setup=dataclasses.replace(accepted.runtime.setup, lasym=True),
    )
    asymmetric_elongation = opt.elongation_profile(
        accepted.state, asymmetric_runtime, ntheta=4, nphi=1
    )
    assert np.all(np.isfinite(asymmetric_elongation))
    assert problem.metadata["derivative_method"] == "implicit"
    assert "converged equilibrium" in problem.metadata["derivative_description"]
    assert problem.metadata["weight_semantics"] == "cost"
    assert problem.metadata["implicit_jacobian_method"] == "block_tridiagonal"
    assert problem.metadata["jacobian_batch_size"] == "auto"
    assert problem.metadata["input_resolution"] == {
        "mpol": inp.mpol,
        "ntor": inp.ntor,
        "ntheta": inp.ntheta,
        "nzeta": inp.nzeta,
    }
    np.testing.assert_array_equal(compiled.residual, residual)
    np.testing.assert_array_equal(compiled.jacobian, weighted_jac)
    assert (
        problem.metadata["implicit_jacobian_description"]
        == "block-tridiagonal equilibrium response"
    )
    assert (
        problem.metadata["weight_description"]
        == "weight multiplies squared cost"
    )

    config = problem.metadata["config"]
    # Cold trial/retry kernels must compile on the optimizer's host thread,
    # outside a running GPU callback. Cached derivative callbacks are fine.
    import threading

    solve_threads = []
    real_host_solve = implicit_module._host_solve

    def record_uncached_solve(cfg, params):
        hit = implicit_module._LAST_SOLVE.get(cfg)
        if hit is None or hit[0] != implicit_module._params_key(params):
            solve_threads.append(threading.get_ident())
        return real_host_solve(cfg, params)

    with monkeypatch.context() as patch:
        patch.setattr(implicit_module, "_host_solve", record_uncached_solve)
        trial = problem.x0.copy()
        trial[0] += 2.0e-5
        direct_jacobian = problem.residual_jac(trial)
        np.testing.assert_allclose(
            direct_jacobian, problem.jax_residual_jac(trial), rtol=1e-6, atol=1e-8)
    assert solve_threads == [threading.get_ident()]
    # A rejected equilibrium gets the exact derivative of its smooth penalty
    # residual, never a Jacobian cached for a different physical point.
    rejected_trial = problem.x0.copy()
    rejected_trial[0] += 1.0e-5
    real_device_get = opt.jax.device_get

    def retain_rejected_status(value):
        host = real_device_get(value)
        implicit_module._LAST_STATUS_ERROR[config] = ValueError("rejected boundary")
        return host

    implicit_module._LAST_STATUS_ERROR[config] = ValueError("rejected boundary")
    with monkeypatch.context() as patch:
        patch.setattr(opt.jax, "device_get", retain_rejected_status)
        problem._rj_cache = None
        rejected_jacobian = problem.residual_jac(rejected_trial)
    assert rejected_jacobian.shape == weighted_jac.shape
    assert np.all(np.isfinite(rejected_jacobian))
    assert np.linalg.norm(rejected_jacobian) > 0.0
    implicit_module._LAST_STATUS_ERROR.pop(config, None)

    # Reverse failure is typed and fail-closed. The automatic-fallback flag is
    # recorded when the policy helper selects a certified reverse candidate.
    def nonfinite_reverse(value):
        host = real_device_get(value)
        if np.shape(host) == reverse.jac.shape:
            return np.full(reverse.jac.shape, np.nan)
        return host

    with monkeypatch.context() as patch:
        patch.setattr(opt.jax, "device_get", nonfinite_reverse)
        reverse_problem._rj_cache = None
        with pytest.raises(AdjointSolveError, match="reverse Jacobian"):
            reverse_problem.residual_jac(reverse_problem.x0)

    fallback_before = problem.metadata["holder"]["derivative_fallbacks"]

    def select_reverse(candidate, summary, *, jac_solver, reverse_candidate):
        del summary, jac_solver, reverse_candidate
        return candidate, True

    with monkeypatch.context() as patch:
        patch.setattr(opt, "_select_host_jacobian", select_reverse)
        problem._rj_cache = None
        problem.metadata["holder"]["last_jac_key"] = None  # or the held derivative is reused
        np.testing.assert_allclose(problem.residual_jac(problem.x0), weighted_jac)
    assert problem.metadata["holder"]["derivative_fallbacks"] == fallback_before + 1
    fallback_after_policy = problem.metadata["holder"]["derivative_fallbacks"]

    # If the block graph itself fails, the independent column solve is still
    # certified before it is returned.
    failed_once = {"done": False}

    def fail_block_once(value):
        host = real_device_get(value)
        if not failed_once["done"] and np.shape(host) == weighted_jac.shape:
            failed_once["done"] = True
            raise RuntimeError("synthetic block failure")
        return host

    monkeypatch.setattr(opt.jax, "device_get", fail_block_once)
    problem._rj_cache = None
    failed_before = problem.metadata["holder"]["failed_trials"]
    problem.metadata["holder"]["last_jac_key"] = None  # or the held derivative is reused
    np.testing.assert_allclose(problem.residual_jac(problem.x0), weighted_jac)
    assert problem.metadata["holder"]["derivative_fallbacks"] == fallback_after_policy + 1
    assert failed_once["done"] and problem.metadata["holder"]["failed_trials"] == failed_before
    monkeypatch.setattr(opt.jax, "device_get", real_device_get)

    holder, attempts = problem.metadata["holder"], []

    def counts():
        return holder["failed_trials"], holder["derivative_fallbacks"]

    def reject_both(value):
        host = real_device_get(value)
        if np.shape(host) == weighted_jac.shape:
            attempts.append(1)
            raise RuntimeError("synthetic derivative failure")
        return host

    # The derivative held for this point is returned: nothing is differentiated.
    monkeypatch.setattr(opt.jax, "device_get", reject_both)
    before = counts()
    np.testing.assert_allclose(problem.residual_jac(problem.x0), weighted_jac)
    assert not attempts and counts() == before

    # A forced block lane fails closed. Automatic method changes are reserved
    # for jac_solver="auto", and its own error is raised before any retry.
    poisoned = {"done": False}

    def nonfinite_primary(value):
        host = real_device_get(value)
        if not poisoned["done"] and np.shape(host) == weighted_jac.shape:
            poisoned["done"] = True
            return np.full(weighted_jac.shape, np.nan)
        return host

    monkeypatch.setattr(opt.jax, "device_get", nonfinite_primary)
    holder["last_jac_key"] = None
    with pytest.raises(AdjointSolveError, match="non-finite"):
        problem.residual_jac(problem.x0)
    assert counts() == before

    # With nothing held, a failed derivative raises: here, and at a new point,
    # whose value is never paired with the Jacobian of another one.
    monkeypatch.setattr(opt.jax, "device_get", reject_both)
    with pytest.raises(RuntimeError, match="synthetic derivative failure"):
        problem.residual_jac(problem.x0)
    assert len(attempts) == 2 and counts() == (before[0] + 1, before[1])
    trial = problem.x0.copy()
    trial[0] += 1.0e-5
    problem._vg_cache = None
    with pytest.raises(RuntimeError, match="synthetic derivative failure"):
        problem.value_and_grad(trial)
    assert holder["last_jac_key"] != FunctionProblem._key(trial)
    assert len(attempts) == 4 and counts() == (before[0] + 2, before[1])
    with pytest.raises(RuntimeError, match="synthetic derivative failure"):
        problem.residual_jac(trial)
    assert len(attempts) == 6 and counts() == (before[0] + 3, before[1])

    def reject_with_nonfinite(value):
        host = real_device_get(value)
        if np.shape(host) == weighted_jac.shape:
            return np.full(weighted_jac.shape, np.nan)
        return host

    monkeypatch.setattr(opt.jax, "device_get", reject_with_nonfinite)
    before = counts()
    with pytest.raises(AdjointSolveError, match="non-finite"):
        problem.residual_jac(problem.x0)
    assert counts() == before

    monkeypatch.setattr(opt.jax, "device_get", real_device_get)
    problem.metadata["holder"]["lin"] = None
    failed_before = problem.metadata["holder"]["failed_trials"]

    def reject_residual(_value):
        raise RuntimeError("synthetic residual failure")

    monkeypatch.setattr(opt.jax, "device_get", reject_residual)
    assert np.all(problem.residual(problem.x0) == 1.0e6)
    assert problem.metadata["holder"]["failed_trials"] == failed_before + 1
    monkeypatch.setattr(opt.jax, "device_get", real_device_get)

    evaluation = problem.evaluate(problem.x0)
    assert evaluation.success
    assert evaluation.diagnostics["solve_stats"]["solves"] >= 1
    counters = evaluation.diagnostics["solve_stats"]
    assert counters["jacobian_columns"] >= counters["jacobians"] >= 1
    assert counters["jacobian_seconds"] > 0.0 and counters["solve_seconds"] > 0.0
    assert counters["refinements"] >= 1
    record = opt.OptimizationMonitor(problem, stream=None).record(
        problem.x0, cost=0.0, terms={})
    assert record.counters == counters
    assert record.rejected_trials == problem.metadata["holder"]["failed_trials"]
    scalar = opt.VmecProblem.from_loss(
        inp,
        lambda state, runtime: 0.5 * (opt.aspect_ratio(state, runtime) - 4.0) ** 2,
        max_mode=1,
        use_ess=False,
    )
    value, gradient = scalar.value_and_grad(scalar.x0)
    assert np.isfinite(value) and np.all(np.isfinite(gradient))
    assert np.isfinite(scalar.fun(scalar.x0))
    assert scalar.fun(np.full_like(scalar.x0, np.nan)) == 1.0e12
    assert np.isfinite(float(scalar.jax_fun(scalar.x0)))
    assert scalar.equilibrium_from_x(scalar.x0).result.converged
    solve_threads.clear()
    with monkeypatch.context() as patch:
        patch.setattr(implicit_module, "_host_solve", record_uncached_solve)
        trial = scalar.x0.copy()
        trial[0] += 2.0e-5
        np.testing.assert_allclose(scalar.fun(trial), scalar.jax_fun(trial), rtol=1e-10)
    assert solve_threads == [threading.get_ident()]

    holder = scalar.metadata["holder"]
    real_device_get = opt.jax.device_get

    def fail_device_get(_value):
        raise RuntimeError("synthetic transfer failure")

    # A failed evaluation returns the smooth trial-wall PAIR — a value
    # anchored at ten seed costs (never below 1.0) and its exact gradient
    # (zero at the reference point) — so scalar line searches always see
    # consistent value/slope data commensurate with the objective scale,
    # never a stale gradient from a different point.
    wall = max(10.0 * value, 1.0)
    monkeypatch.setattr(opt.jax, "device_get", fail_device_get)
    scalar._vg_cache = None
    failed_value, failed_gradient = scalar.value_and_grad(scalar.x0)
    np.testing.assert_allclose(failed_value, wall, rtol=1e-14)  # jitted seed cost
    np.testing.assert_array_equal(failed_gradient, np.zeros_like(scalar.x0))
    assert scalar.fun(scalar.x0) == failed_value
    holder["scalar_certified"] = False
    scalar._vg_cache = None
    with pytest.raises(RuntimeError, match="synthetic transfer failure"):
        scalar.value_and_grad(scalar.x0)
    with pytest.raises(RuntimeError, match="synthetic transfer failure"):
        scalar.fun(scalar.x0)

    def nan_device_get(value):
        return np.full_like(np.asarray(value), np.nan)

    monkeypatch.setattr(opt.jax, "device_get", nan_device_get)
    scalar._vg_cache = None
    with pytest.raises(FloatingPointError, match="non-finite initial"):
        scalar.value_and_grad(scalar.x0)
    holder["scalar_certified"] = True
    scalar._vg_cache = None
    failed_value, failed_gradient = scalar.value_and_grad(scalar.x0)
    np.testing.assert_allclose(failed_value, wall, rtol=1e-14)  # jitted seed cost
    np.testing.assert_array_equal(failed_gradient, np.zeros_like(scalar.x0))
    monkeypatch.setattr(opt.jax, "device_get", real_device_get)

    with pytest.raises(AttributeError, match="residuals"):
        scalar.residual(scalar.x0)
    implicit_module._LAST_STATUS_ERROR[config] = ValueError("rejected boundary")

    def rejected_equilibrium(_x):
        raise RuntimeError("no converged equilibrium for this point")

    monkeypatch.setattr(problem, "_equilibrium_from_x", rejected_equilibrium)
    monkeypatch.setattr(
        FunctionProblem,
        "evaluate",
        lambda self, x, derivatives=True: Evaluation(x=np.asarray(x)),
    )
    failed = problem.evaluate(problem.x0)
    assert failed.status == "failed_solve"
    assert failed.message == "rejected boundary"
    assert failed.diagnostics["exception_type"] == "ValueError"
    implicit_module._LAST_STATUS_ERROR.pop(config, None)
    with pytest.raises(ValueError, match="jac_solver"):
        opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                          jac_solver="svd", max_nfev=1)


def test_reverse_lane_factors_once_per_point(monkeypatch):
    """Reverse rows and gradients reuse one raw block factorization.

    Mapping the implicit rule's pullback over residual rows factors the raw
    block Jacobian once per row batch: XLA does not hoist it out of the map.
    The reverse lane factors once per point and must still equal the
    row-by-row pullback of the residual.  Its scalar gradient, and the block
    lane's certificate fallback, pull back ``r`` once.
    """
    from vmex.core import implicit as implicit_module

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )

    def radial_profile(state, runtime):
        del runtime
        return state.R_cos[1:, 1]

    terms = [(opt.aspect_ratio, 4.0, 1.0), (radial_profile, 0.0, 1.0)]
    factorizations = []
    real_system = implicit_module._raw_block_system

    def counted_system(*args, **kwargs):
        system = real_system(*args, **kwargs)
        jax.debug.callback(lambda: factorizations.append(1))
        return system

    monkeypatch.setattr(implicit_module, "_raw_block_system", counted_system)
    with jax.disable_jit(False):
        problem = opt.VmecProblem.from_tuples(
            inp, terms, max_mode=1,
            implicit_jacobian_method="reverse_adjoint",
            jacobian_batch_size=1, use_ess=False,
        )
        x = jnp.asarray(problem.x0)
        # Solve and refine at x first: the refinement's Newton finish factors
        # the raw block Jacobian too, and its memo serves the calls counted below.
        problem.residual(problem.x0)
        factorizations.clear()
        jacobian = np.asarray(problem.jax_residual_jac(x))
        assert jacobian.shape[0] > 1
        assert len(factorizations) == 1

        rows, pullback = jax.vjp(problem.jax_residual, x)
        reference = np.stack([
            np.asarray(pullback(row)[0]) for row in jnp.eye(rows.size)
        ])
        np.testing.assert_allclose(jacobian, reference, rtol=1e-9, atol=1e-12)
        expected = reference.T @ np.asarray(rows)

        factorizations.clear()
        value, gradient = problem.jax_value_and_grad(x)
        assert len(factorizations) == 1
        np.testing.assert_allclose(value, 0.5 * float(rows @ rows), rtol=1e-12)
        np.testing.assert_allclose(gradient, expected, rtol=1e-9, atol=1e-12)
        _, traced = jax.jit(problem.jax_value_and_grad)(x)
        np.testing.assert_allclose(traced, expected, rtol=1e-9, atol=1e-12)

        block = opt.VmecProblem.from_tuples(
            inp, terms, max_mode=1,
            implicit_jacobian_method="block_tridiagonal", use_ess=False,
        )
        monkeypatch.setattr(
            opt, "_select_jax_jacobian",
            lambda candidate, summary, reverse_candidate: reverse_candidate(),
        )
        _, fallback = jax.jit(block.jax_value_and_grad)(x)
        np.testing.assert_allclose(fallback, expected, rtol=1e-9, atol=1e-12)


def test_public_problem_factory_validation():
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    term = [(opt.aspect_ratio, 4.0, 1.0)]
    with pytest.raises(ValueError, match="exactly one"):
        opt.make_problem(inp)
    with pytest.raises(ValueError, match="exactly one"):
        opt.make_problem(inp, objective_terms=term, loss=opt.aspect_ratio)
    finite_difference = opt.make_problem(
        inp,
        objective_terms=term,
        derivative_method="finite_difference",
        workers=1,
        forward_ftol=2.0e-10,
        forward_max_iterations=765,
    )
    assert finite_difference.dof_names == tuple(opt.boundary_dof_names(inp, 1))
    assert finite_difference.metadata["derivative_method"] == "finite_difference"
    assert "equilibrium re-solves" in finite_difference.metadata[
        "derivative_description"
    ]
    assert finite_difference.metadata["forward_ftol"] == 2.0e-10
    assert finite_difference.metadata["forward_max_iterations"] == 765
    controlled = finite_difference.input_from_x(finite_difference.x0)
    assert controlled.ftol_array[-1] == 2.0e-10
    assert controlled.niter_array[-1] == 765
    rbc, zbs = finite_difference.boundary_from_x(finite_difference.x0)
    np.testing.assert_allclose(np.asarray(rbc), controlled.rbc)
    np.testing.assert_allclose(np.asarray(zbs), controlled.zbs)
    with pytest.raises(ValueError, match="non-negative"):
        opt.make_problem(
            inp, objective_terms=[(opt.aspect_ratio, 4.0, -1.0)], max_mode=1
        )
    np.testing.assert_allclose(
        opt._least_squares_weight(np.array([1.0, 4.0]), "cost"), [1.0, 2.0])
    with pytest.raises(ValueError, match="scalar or 1-D"):
        opt._least_squares_weight(np.ones((2, 2)), "cost")
    common = dict(max_mode=1, x0=None, solve_kwargs={})
    with pytest.raises(ValueError, match="weight_semantics"):
        opt._least_squares_implicit(
            term, inp, weight_semantics="unknown", **common
        )
    with pytest.raises(ValueError, match="implicit_jacobian_method"):
        opt.make_problem(
            inp,
            objective_terms=term,
            implicit_jacobian_method="block",
        )
    with pytest.raises(ValueError, match="jacobian_batch_size"):
        opt.make_problem(inp, objective_terms=term, jacobian_batch_size=0)
    with pytest.raises(ValueError, match="max_fsq_ratio"):
        opt.make_problem(inp, objective_terms=term, max_fsq_ratio=0.0)
    with pytest.raises(ValueError, match="refine_tol"):
        opt.make_problem(inp, objective_terms=term, refine_tol=np.nan)
    with pytest.raises(ValueError, match="forward_ftol"):
        opt.make_problem(inp, objective_terms=term, forward_ftol=0.0)
    with pytest.raises(ValueError, match="forward_max_iterations"):
        opt.make_problem(inp, objective_terms=term, forward_max_iterations=0)
    with pytest.raises(ValueError, match="forward_ftol and ftol_array"):
        opt.solve_equilibrium(inp, forward_ftol=1.0e-10, ftol_array=[1.0e-10])
    with pytest.raises(ValueError, match="forward_max_iterations and niter_array"):
        opt.solve_equilibrium(
            inp, forward_max_iterations=100, niter_array=[100])
    with pytest.raises(FloatingPointError, match="initial point"):
        opt.make_problem(
            inp,
            objective_terms=[(lambda _state, _runtime: jax.numpy.nan, 0.0, 1.0)],
            max_mode=1,
        )
    with pytest.raises(ValueError, match="not both"):
        opt._least_squares_implicit(
            term, inp, scalar_objective=opt.aspect_ratio, **common
        )


def test_least_squares_implicit_warm_start_modes(solovev_eq):
    """R25.4 perturbation warm start reaches the same optimum as plain hot
    restart: ``warm_start`` only changes each trial's initial guess, never
    the fixed point, so the optimizer walks the same trust-region path;
    ``solve_stats`` exposes the effort totals the R25.4 benchmark compares."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    obj = [(opt.aspect_ratio, 4.0, 1.0)]
    ref = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                            warm_start="state", max_nfev=3)
    got = opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                            warm_start="perturbation", max_nfev=3)
    np.testing.assert_allclose(got.cost, ref.cost, rtol=1e-10)
    np.testing.assert_allclose(got.x, ref.x, rtol=1e-8, atol=1e-12)
    for res in (ref, got):
        assert res.solve_stats is not None
        assert res.solve_stats["solves"] >= res.nfev
        assert res.solve_stats["iterations"] > 0
    with pytest.raises(ValueError, match="warm_start"):
        opt.least_squares(obj, inp, max_mode=1, jac="implicit",
                          warm_start="broyden", max_nfev=1)


def test_least_squares_max_mode_schedule():
    """Staged max_mode continuation: two ultra-short stages chain through
    result.input; the second starts from — and does not regress — the
    first stage's boundary."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    res = opt.least_squares([(opt.aspect_ratio, 4.0, 1.0)], inp,
                            max_mode=(1, 1), max_nfev=2, diff_step=1e-4,
                            use_ess=True)
    assert len(res.stage_results) == 2
    assert res.stage_results[-1] is res
    assert res.cost <= res.stage_results[0].cost + 1e-12
    np.testing.assert_array_equal(opt.pack_boundary(res.input, 1), res.x)


def test_equilibrium_exterior_field_sizes_its_source_grid(monkeypatch):
    """The equilibrium factory must use the geometry rule, not a fixed 32 x 32.

    ``VmecExtender.from_wout``/``from_state`` size the virtual-casing source
    grid from the boundary's aspect ratio and the requested digits; this
    factory and ``VmecProblem.exterior_field`` are the only other ways to build
    an exterior field, and both used to hard-code 32 and drop
    ``accuracy_check``.  Nothing here evaluates a field: the surface data and
    the extender are stubbed, so the test costs one cached solovev solve.
    """
    from vmex.core import extender as ext
    from vmex.core import virtual_casing as vc

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    problem = opt.VmecProblem.from_input(inp, max_mode=1)
    equilibrium = problem.equilibrium_from_x(problem.x0)

    recorded: dict = {}
    monkeypatch.setattr(vc, "surface_field_data_from_state",
                        lambda *args, **kwargs: recorded.update(kwargs))
    monkeypatch.setattr(
        ext.VmecExtender, "from_parameterized_surface_data",
        classmethod(lambda cls, surface_data, parameters, **kwargs: (
            surface_data(parameters), kwargs)))

    _, forwarded = equilibrium.exterior_field(digits=4, accuracy_check="raise")
    chosen = ext._source_nphi_for_digits(inp, 4)
    assert recorded["nphi"] == recorded["ntheta"] == chosen
    assert forwarded["accuracy_check"] == "raise"

    # An explicit grid still wins, and a different digits moves the default.
    equilibrium.exterior_field(digits=4, nphi=16, ntheta=8)
    assert (recorded["nphi"], recorded["ntheta"]) == (16, 8)
    equilibrium.exterior_field(digits=12)
    assert recorded["nphi"] >= chosen

    # The vacuum branch returns before any virtual casing, but still after the
    # grid is sized, so the rule cannot be skipped by that route either.
    vacuum = equilibrium.exterior_field(
        plasma="vacuum", external_field=lambda xyz: xyz)
    assert vacuum.plasma_field is None and not vacuum.uses_virtual_casing


def test_equilibrium_wout_is_cached(solovev_eq):
    """Equilibrium.wout is computed once and reused (cached_property)."""
    assert solovev_eq.wout is solovev_eq.wout
    assert dataclasses.is_dataclass(solovev_eq.wout)


def test_max_fsq_ratio_default_is_strict_on_every_entry_point():
    """A trial that is not a root must not be differentiated by default.

    The implicit adjoint assumes ``F = 0``; at ``1e6`` the library accepted a
    residual of 1e-6 against a 1e-12 deck, and the finite-beta single stage
    walked to a design with no converged equilibrium at ns = 31, 51 or 101
    (#361).  Every public entry point carries the same bar.
    """
    import inspect

    from vmex.core import implicit as im
    from vmex.core import optimize as optimize_module

    defaults = {
        name: inspect.signature(fn).parameters["max_fsq_ratio"].default
        for name, fn in inspect.getmembers(optimize_module, inspect.isfunction)
        if "max_fsq_ratio" in inspect.signature(fn).parameters
    }
    assert defaults, "no entry point exposes max_fsq_ratio"
    # The implicit config builder and the dataclass it returns carry the same
    # bar, so a status solve on a default config certifies nothing looser.
    defaults["implicit.make_config"] = inspect.signature(
        im.make_config).parameters["max_fsq_ratio"].default
    defaults["implicit.ImplicitConfig"] = im.ImplicitConfig.__dataclass_fields__[
        "max_fsq_ratio"].default
    assert set(defaults.values()) == {1.0e2}, defaults



def _ladder_input():
    """A small three-dimensional deck a two-rung max_mode ladder fits on."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=2, ntheta=10, nzeta=8)
    return dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )


def test_subproblem_stage_matches_a_problem_built_at_that_max_mode():
    """One problem built at the ladder's largest ``max_mode``, sub-setted per
    stage, must be indistinguishable from the per-stage rebuild it replaces --
    same free variables, same scaling, same residual and same Jacobian -- and
    it must hold every higher harmonic of the actual VMEC boundary fixed."""
    inp = _ladder_input()
    terms = [(opt.aspect_ratio, 4.0, 1.0)]
    built_at_2 = opt.VmecProblem.from_tuples(
        inp, terms, max_mode=2, use_ess=True, ess_alpha=1.2, progress=False)
    built_at_1 = opt.VmecProblem.from_tuples(
        inp, terms, max_mode=1, use_ess=True, ess_alpha=1.2, progress=False)
    stage = built_at_2.subproblem(max_mode=1)

    assert tuple(stage.dof_names) == tuple(built_at_1.dof_names)
    np.testing.assert_array_equal(stage.x0, built_at_1.x0)
    np.testing.assert_array_equal(stage.scales, built_at_1.scales)
    # A stage is a contiguous-in-order subset, never a reshuffle.
    assert np.all(np.diff(stage.free_indices) > 0)
    assert stage.metadata["max_mode"] == 1
    assert stage.metadata["holder"] is built_at_2.metadata["holder"]

    probe = built_at_1.x0 + 0.01 * built_at_1.scales
    residual, jacobian = stage.residual_and_jac(probe)
    reference_residual, reference_jacobian = built_at_1.residual_and_jac(probe)
    assert jacobian.shape == reference_jacobian.shape
    np.testing.assert_allclose(residual, reference_residual, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jacobian, reference_jacobian, rtol=1e-9, atol=1e-11)

    # The leak test.  Move every free variable, then compare the whole
    # INDATA boundary -- not the decision vector, which cannot show a leak --
    # against the deck the parent problem starts from.  Exactly the stage's
    # own harmonics may differ; a frozen one moving is a design changed
    # silently, which no convergence check would catch.
    moved_deck = stage.input_from_x(probe)
    base_deck = built_at_2.input_from_x(built_at_2.x0)
    moved = set()
    for family, new, old in (("RBC", moved_deck.rbc, base_deck.rbc),
                             ("ZBS", moved_deck.zbs, base_deck.zbs)):
        for row, column in np.argwhere(np.asarray(new) != np.asarray(old)):
            moved.add(f"{family}({int(row) - int(inp.ntor)},{int(column)})")
    assert moved == set(stage.dof_names)

    full = stage.embed(probe)
    np.testing.assert_array_equal(full[stage.frozen_indices], stage.frozen_values)
    with pytest.raises(ValueError, match="exceeds"):
        built_at_2.subproblem(max_mode=3)
    with pytest.raises(TypeError, match="exactly one"):
        built_at_2.subproblem([0], max_mode=1)


def test_subproblem_ladder_compiles_once():
    """The point of the sub-problem: a second ladder rung adds no compilation.

    A rebuilt stage is a jit cache miss by construction -- the decision vector
    changes length -- even though ``MINIMUM_MPOL``-style ladders keep every
    array shape inside the solve identical from rung to rung.
    """
    import logging

    class _Compiles(logging.Handler):
        def __init__(self):
            super().__init__()
            self.count = 0

        def emit(self, record):
            # Single-primitive eager ops (jit(multiply), jit(squeeze), ...)
            # compile once per process on first use; whether an earlier test
            # on the same xdist worker already paid them is order-dependent.
            name = re.match(r"Compiling jit\((\w+)\)", record.getMessage())
            # Private jnp helpers (jit(_where), jit(_power)) are the same.
            op = name[1].lstrip("_") if name else ""
            self.count += bool(name) and not (
                hasattr(jax.numpy, op) or hasattr(jax.lax, op))

    inp = _ladder_input()
    terms = [(opt.aspect_ratio, 4.0, 1.0)]
    problem = opt.VmecProblem.from_tuples(
        inp, terms, max_mode=2, use_ess=True, ess_alpha=1.2, progress=False)

    counter = _Compiles()
    logger = logging.getLogger("jax")
    previous_level, previous_flag = logger.level, jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(counter)
    logger.setLevel(logging.WARNING)
    try:
        first = problem.subproblem(max_mode=1)
        first.residual_and_jac(first.x0)
        compiles_after_first_rung = counter.count
        second = problem.subproblem(max_mode=2, x=first.embed(first.x0))
        second.residual_and_jac(second.x0 + 1.0e-4 * second.scales)
        compiles_after_second_rung = counter.count
    finally:
        logger.removeHandler(counter)
        logger.setLevel(previous_level)
        jax.config.update("jax_log_compiles", previous_flag)

    assert compiles_after_second_rung == compiles_after_first_rung, (
        "the second ladder rung recompiled: "
        f"{compiles_after_second_rung - compiles_after_first_rung} programs")


def test_eager_state_objective_gradient_compiles_once():
    """An un-jitted value_and_grad over a state objective reuses its programs.

    With the status branch as a ``lax.cond``, every eager call traced and
    compiled the branch again, because each call's state and linearization
    data entered it as new constants (7-15 s of XLA per call on this 5-surface
    deck). A concrete status now takes its branch in Python, and the jitted
    gradient, where the status is abstract, is unchanged.
    """
    import jax.monitoring

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
        ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]))
    problem = opt.VmecProblem.from_tuples(
        inp, [(opt.aspect_ratio, 4.0, 1.0)], max_mode=1, use_ess=False)

    def objective(x):
        return problem.jax_objective_from_state(
            x, lambda state, runtime: jnp.atleast_1d(opt.aspect_ratio(state, runtime)),
            n_extra_terms=1)

    eager = jax.value_and_grad(objective, has_aux=True)
    points = [jnp.asarray(problem.x0) * (1.0 + 1.0e-3 * k) for k in range(3)]
    eager(points[0])
    eager(points[1])
    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda name, duration, **_: compiles.append(name)
        if name.endswith("backend_compile_duration") else None)
    (value, _), gradient = eager(points[2])
    assert compiles == [], f"an eager repeat compiled {len(compiles)} programs"
    (value_jit, _), gradient_jit = jax.jit(eager)(points[2])
    np.testing.assert_allclose(float(value), float(value_jit), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(gradient), np.asarray(gradient_jit),
                               rtol=1.0e-8, atol=1.0e-12)


def test_host_state_runtime_is_the_unanchored_forward_solve(monkeypatch):
    """Figures read a plain forward solve; only the adjoint lane anchors it."""
    from vmex.core import implicit as imp

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
        ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]))
    problem = opt.VmecProblem.from_tuples(
        inp, [(opt.aspect_ratio, 4.0, 1.0)], max_mode=1, use_ess=False)
    reference = opt.solve_equilibrium(problem.input_from_x(problem.x0)).solution

    def no_anchor(*args, **kwargs):
        raise AssertionError("a figure must not pay for the derivative anchor")

    monkeypatch.setattr(imp, "_refine_fixed_point", no_anchor)
    # A cold forward solve: an earlier test on an equal config leaves a hot
    # restart that converges to a different point within ftol.
    for cache in (imp._LAST_SOLVE, imp._HOT_CACHE, imp._PERTURB_SEED):
        cache.clear()
    state, runtime = problem.metadata["host_state_runtime"](problem.x0)
    assert type(runtime).__name__ == "SolverRuntime"
    for field in ("R_cos", "Z_sin", "L_sin"):
        np.testing.assert_allclose(
            np.asarray(getattr(state, field)), np.asarray(getattr(reference, field)),
            rtol=0.0, atol=1.0e-9)


def test_uncertified_seed_is_refused_not_scored_as_the_penalty():
    from types import SimpleNamespace

    from vmex.core.errors import VmecConvergenceError

    def memo(converged, fsq):
        return (None, SimpleNamespace(converged=converged, fsqr=fsq, fsqz=0.0, fsql=0.0))

    opt._require_certified_seed(None, 1e-12, 100.0)
    opt._require_certified_seed(memo(True, 1.0), 1e-12, 100.0)
    opt._require_certified_seed(memo(False, 5e-11), 1e-12, 100.0)
    with pytest.raises(VmecConvergenceError, match="seed equilibrium did not converge"):
        opt._require_certified_seed(memo(False, 1e-6), 1e-12, 100.0)


def test_budget_exhausted_warm_seed_falls_through_to_cold(monkeypatch):
    """A warm seed that only runs out of iterations must not end the ladder."""
    from types import SimpleNamespace

    from vmex.core import implicit as im

    calls = []

    def fake_solve(_inp, _resolution, *, initial_state, **_kwargs):
        calls.append(initial_state)
        warm = initial_state is not None
        return SimpleNamespace(converged=not warm, fsqr=1e-6 if warm else 1e-13,
                               fsqz=0.0, fsql=0.0, iterations=10, state=None,
                               fsq_history=np.full((10, 6), 1e-6))

    monkeypatch.setattr(im, "solve", fake_solve)
    monkeypatch.setattr(im, "input_with_params", lambda inp, params: inp)
    class Config(SimpleNamespace):  # weak-referenceable, like ImplicitConfig
        __hash__ = object.__hash__

    cfg = Config(inp=None, hot_restart=True, multigrid=False, resolution=None,
                 ftol=1e-12, max_iterations=10, mode=None, lconm1=True)
    im._HOT_CACHE[cfg] = "warm"
    result = im._host_solve(cfg, {"leaf": np.zeros(1)})
    assert calls == ["warm", None] and result.converged
    # Two budget-limited warm rungs agree: the cold rung is skipped.
    calls.clear()
    im._LAST_SOLVE.pop(cfg, None)
    im._HOT_CACHE[cfg], im._PERTURB_SEED[cfg] = "warm", "perturb"
    assert not im._host_solve(cfg, {"leaf": np.ones(1)}).converged
    assert calls == ["perturb", "warm"]
    assert im._SOLVE_STATS[cfg]["abandoned_rungs"] == 1


def test_warm_seed_skips_the_coarse_multigrid_rungs(monkeypatch):
    """A warm seed at ns = 51 starts the trial at the ns = 51 rung, not at ns = 9."""
    from types import SimpleNamespace

    from vmex.core import implicit as im

    ladders = []

    def fake_multigrid(_inp, *, ns_array, ftol_array, initial_state, niter_array=None,
                       **_kwargs):
        niter = None if niter_array is None else list(niter_array)
        ladders.append((list(ns_array), list(ftol_array), niter))
        return SimpleNamespace(converged=True, fsqr=1e-13, fsqz=0.0, fsql=0.0,
                               iterations=10, state=initial_state)

    monkeypatch.setattr(im, "solve_multigrid", fake_multigrid)
    inp = SimpleNamespace(ns_array=[9, 25, 51], ftol_array=[1e-8, 1e-10, 1e-11],
                          niter_array=[500, 1000, 4000])
    monkeypatch.setattr(im, "input_with_params", lambda _inp, params: inp)

    class Config(SimpleNamespace):  # weak-referenceable, like ImplicitConfig
        __hash__ = object.__hash__

    cfg = Config(inp=inp, hot_restart=True, multigrid=True, ftol=1e-13, mode=None,
                 lconm1=True)
    im._host_solve(cfg, {"leaf": np.zeros(1)})
    assert ladders[-1][:2] == ([9, 25, 51], [1e-8, 1e-10, 1e-13])
    im._HOT_CACHE[cfg] = SimpleNamespace(R_cos=np.zeros((51, 4)))
    im._host_solve(cfg, {"leaf": np.ones(1)})
    assert ladders[-1] == ([51], [1e-13], [4000])
    im._HOT_CACHE[cfg] = SimpleNamespace(R_cos=np.zeros((25, 4)))
    im._host_solve(cfg, {"leaf": np.full(1, 2.0)})
    assert ladders[-1] == ([25, 51], [1e-10, 1e-13], [1000, 4000])


def test_rung_probe_abandons_a_rung_that_retraces_an_exhausted_one():
    from types import SimpleNamespace

    from vmex.core import implicit as im

    reference = np.logspace(-2, -8, 100)  # best fsq of an exhausted rung
    stop = im._rung_probe(reference)

    def carry(iteration, fsq):
        trajectory = np.zeros((100, 11))
        trajectory[:, 1] = fsq
        return SimpleNamespace(iteration=iteration, trajectory=trajectory)

    assert not stop(carry(19, reference))  # before the probe point
    assert stop(carry(20, reference))  # retraces the exhausted rung
    assert not stop(carry(20, reference / 100.0))  # clearly ahead: keep going
def test_report_targets_prints_one_verdict_line(capsys, monkeypatch):
    from types import SimpleNamespace

    eq = SimpleNamespace(solution=None, solver_context=None)
    assert opt.report_targets(eq, extra=[("QS", 1e-3, 1e-2, "max")])
    assert not opt.report_targets(eq, extra=[("beta", 0.02, 0.025, "min")])
    for name, value in (("aspect_ratio", 6.5), ("min_abs_iota", 0.4),
                        ("magnetic_well", 0.02), ("mirror_ratio", 0.2),
                        ("max_elongation", 5.0)):
        monkeypatch.setattr(opt, name, lambda state, rt, value=value: value)
    assert not opt.report_targets(eq, aspect=6.0, iota_floor=0.42, well_floor=0.01,
                                  mirror_limit=0.21, elongation_limit=8.0)
    out = capsys.readouterr().out.splitlines()
    assert out == ["Targets met.", "Targets NOT met: beta 0.02 below 0.025.",
                   "Targets NOT met: aspect 6.5 above 6.3; min |iota| 0.4 below 0.42."]


def test_qi_residual_is_continuous_with_a_soft_minimum():
    """The grid argmin makes the constructed-QI residual jump; the softmin does not.

    A sine harmonic slides the well minimum along the field line.  With the
    grid argmin the total jumps by ~2e-4, 200x its median step, each time the
    minimum crosses a grid cell or a branch crossing reaches the period end;
    with ``argmin_softness`` the largest step is ~10x the median, the
    curvature of a continuous function sampled at 2.5e-3.
    """
    xm, xn = np.array([0, 0, 1]), np.array([0, 2, 2])

    def total(t, softness):
        return float(opt.quasi_isodynamic_residual(
            bmnc_b=np.array([[1.0, 0.15, 0.04]]), bmns_b=np.array([[0.0, 0.15 * t, 0.0]]),
            xm_b=xm, xn_b=xn, iota_b=np.array([0.6]), nfp=2, nphi=31, nalpha=5,
            n_bounce=9, argmin_softness=softness)["total"])

    ts = np.linspace(0.0, 0.3, 121)
    hard = np.abs(np.diff([total(t, 0.0) for t in ts]))
    soft = np.abs(np.diff([total(t, 1.0e-2) for t in ts]))
    assert hard.max() > 50.0 * np.median(hard)
    assert soft.max() < 15.0 * np.median(soft)


def test_restart_source_prefers_the_equilibrium_state():
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    eq = opt.Equilibrium(inp=inp, state="state", runtime=None, result=None)
    eq.__dict__["wout"] = "wout"  # cached_property slot: no wout is built
    assert opt._restart_source(eq, inp) == "state"
    assert opt._restart_source(eq, inp.change_resolution(mpol=inp.mpol + 1, ntor=inp.ntor)) == "wout"
    assert opt._restart_source("path", inp) == "path"


def test_l_grad_b_excess_rows_and_weighted_well(solovev_eq):
    state, runtime = solovev_eq.state, solovev_eq.runtime
    minimum = float(opt.l_grad_b_state(state, runtime))
    assert not np.any(opt.l_grad_b_excess_state(state, runtime, target=.5*minimum))
    rows = opt.l_grad_b_excess_state(state, runtime, target=2*minimum)
    assert rows.size == 24*24 and float(rows.max()) == pytest.approx(1.0, rel=1e-12)
    same = opt.weighted_magnetic_well(state, runtime, inner=jnp.ones_like, outer=jnp.ones_like)
    assert float(same) == 0.0
    vp = np.abs(np.asarray(solovev_eq.wout.vp))[1:]
    s = (np.arange(vp.size) + .5)/vp.size
    well = opt.weighted_magnetic_well(state, runtime, inner=lambda x: 1 - x, outer=lambda x: x)
    assert float(well) == pytest.approx(np.sum((1 - 2*s)*vp)/np.sum(vp), rel=1e-6)


def test_min_boundary_curvature_radius_gradient_is_finite_at_an_inflection(monkeypatch):
    """A boundary point with zero curvature has infinite radius and no NaN gradient."""
    from vmex.core import statephysics

    def sections(*_args):
        one, zero = jax.numpy.ones(8), jax.numpy.zeros(8)
        return None, None, None, one, zero, zero, zero  # straight everywhere: cross = 0

    monkeypatch.setattr(statephysics, "_boundary_sections", sections)
    rt = SimpleNamespace(resolution=SimpleNamespace(mpol=2, ntor=0))
    assert jax.numpy.isinf(statephysics.min_boundary_curvature_radius(None, rt))

    def half(x):  # one finite-curvature point beside the straight ones
        d2z = jax.numpy.zeros(8).at[0].set(x)
        return None, None, None, jax.numpy.ones(8), jax.numpy.zeros(8), jax.numpy.zeros(8), d2z

    monkeypatch.setattr(statephysics, "_boundary_sections", lambda *a: half(a[0]))
    gradient = jax.grad(lambda x: statephysics.min_boundary_curvature_radius(x, rt))(2.0)
    assert np.isfinite(float(gradient))


def test_stability_terms_include_the_surface_at_the_cutoff():
    """A cutoff equal to a surface keeps it: 111/120 and 10/30, neither exact in binary."""
    for ns, cutoff, first in [(121, 0.925, 111), (121, 0.925 + 1e-9, 112), (31, 1 / 3, 10)]:
        inp = SimpleNamespace(phiedge=1.0, ns_array=[ns], aphi=[1.0])
        for _, _, weights in opt.stability_terms(inp, from_s=cutoff):
            np.testing.assert_array_equal(np.flatnonzero(weights) + 2, np.arange(first, ns - 1))


@pytest.mark.parametrize("from_s, edge_factor", [(0.0, 1.0), (1.0, 5.0), (0.5, 1.0)])
def test_stability_terms_weight_profile(solovev_eq, from_s, edge_factor):
    """from_s = 0 weights every interior surface, from_s = 1 none; edge_factor = 1 is flat."""
    n = int(np.shape(opt.d_merc_state(solovev_eq.state, solovev_eq.runtime))[0])
    inp = SimpleNamespace(phiedge=1.0, ns_array=np.array([5, n]), aphi=[1.0])
    terms = opt.stability_terms(inp, margin=0.1, weight=2.0, from_s=from_s, edge_factor=edge_factor)
    weights = terms[0][2]
    assert weights.shape == (n - 3,) and terms[1][2] is weights
    s = np.linspace(0.0, 1.0, n)[2:-1]
    assert np.all(weights[s < from_s] == 0.0)
    if from_s == 1.0:
        assert np.count_nonzero(weights) == 0
    if edge_factor == 1.0:
        assert np.all(weights[s >= from_s] == 2.0)
    assert terms[0][1] == opt.at_least(0.1) and terms[1][1] == opt.at_most(-0.1)
    rows = [np.asarray(f(solovev_eq.state, solovev_eq.runtime)) for f, _, _ in terms]
    assert all(r.shape == weights.shape and np.all(np.isfinite(r)) for r in rows)


def test_stability_terms_on_an_asymmetric_state():
    inp = dataclasses.replace(VmecInput.from_file(DATA_DIR / "input.solovev"), lasym=True)
    eq = opt.solve_equilibrium(inp)
    (merc, band, weights), (res, band_r, _) = opt.stability_terms(inp, margin=0.0, weight=1.0)
    rows = np.sqrt(weights) * np.asarray(band(merc(eq.state, eq.runtime)))
    assert rows.shape == weights.shape and np.all(np.isfinite(rows))
    assert np.all(np.isfinite(np.asarray(band_r(res(eq.state, eq.runtime)))))


def test_least_squares_jacobian_rejects_a_trial_whose_anchor_misses(monkeypatch):
    """A trial whose fixed-point anchor ends above ``refine_tol`` is a failed trial.

    Its residual rows are the penalty rows (status 3), so its Jacobian must be
    their exact Jacobian, the identical rows of ``failure_jacobian``, not an
    implicit Jacobian taken at a point that is not a root (plan step V2c).
    The refinement budgets are set to zero after construction, so the trial
    keeps the host state, whose ``|F|`` at ``ftol`` 1e-10 is far above 1e-10.
    """
    from vmex.core import implicit as im

    inp = _ladder_input()
    terms = [(opt.aspect_ratio, 4.0, 1.0), (opt.mean_iota, 0.3, 1.0)]
    problem = opt.VmecProblem.from_tuples(inp, terms, max_mode=1, progress=False)
    # The ladder test can leave this exact trial already refined on the same worker.
    cfg = problem.metadata["config"]
    for memo in (im._LAST_SOLVE, im._LAST_REFINED, im._HOT_CACHE, im._PERTURB_SEED, im._LAST_REFINEMENT_CORRECTION):
        memo.pop(cfg, None)
    for name in ("_REFINE_BLOCK_MAX_STEPS", "_REFINE_MAX_STEPS", "_REFINE_RESTARTS"):
        monkeypatch.setattr(im, name, 0)
    trial = problem.x0 + 0.01 * problem.scales
    problem.residual(trial)
    jacobian = np.asarray(problem.residual_jac(trial))
    assert np.all(np.isfinite(jacobian))
    np.testing.assert_array_equal(jacobian, np.broadcast_to(jacobian[0], jacobian.shape))


def test_radial_targets_do_not_depend_on_the_mesh():
    """``APHI`` moves the mesh and not the equilibrium, so the wells and ``V''`` agree."""
    from vmex.core import plotting

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = dataclasses.replace(
        inp, pres_scale=3.0e4, ai=np.r_[1.0, -0.4, np.asarray(inp.ai)[2:]], ns_array=np.array([33]),
        ftol_array=np.array([1e-12]), niter_array=np.array([6000]))
    uniform, stretched = (opt.solve_equilibrium(dataclasses.replace(inp, aphi=np.array(aphi)))
                          for aphi in ([1.0], [0.5, 0.5]))

    def targets(eq):
        s, vpp = plotting._volume_second_derivative(eq.wout)
        return (float(opt.magnetic_well(eq.state, eq.runtime)),
                float(opt.weighted_magnetic_well(eq.state, eq.runtime, inner=lambda s: 1 - s, outer=lambda s: s)),
                float(np.interp(0.5, s, vpp)))

    np.testing.assert_allclose(targets(stretched), targets(uniform), rtol=0.02)
