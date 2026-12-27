"""Validation gates for the differentiable ideal-ballooning objective
(R26h.h1), on bundled axisymmetric decks: a zero-pressure tokamak is
ballooning-STABLE everywhere (the drive term vanishes); Solovev at
reactor-grade beta is UNSTABLE; the shaped finite-beta deck's growth-rate
sign agrees with the Mercier expectation from the wout engine; and the
smooth-max objective is AD-transparent (``jax.grad`` vs FD, finite state
gradient).
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import vmex as vj
from vmex.core import optimize as opt
from vmex.core import stability as stab
from vmex.core.input import VmecInput

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
FAST = dict(npoints=81, nturns=3.0)


@pytest.fixture(scope="module")
def highbeta_eq():
    """Solovev deck at pres_scale = 3e4 (few-percent beta): ballooning-unstable."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    eq = opt.solve_equilibrium(dataclasses.replace(inp, pres_scale=3.0e4))
    assert eq.result.converged
    return eq


@pytest.fixture(scope="module")
def finite_beta_3d_eq():
    """Small finite-beta, current-constrained stellarator equilibrium."""
    eq = opt.solve_equilibrium(VmecInput.from_file(DATA_DIR / "input.li383_low_res"))
    assert eq.result.converged
    return eq


def _lasym_finite_beta_input():
    inp = VmecInput.from_file(DATA_DIR / "input.up_down_asymmetric_tokamak")
    return dataclasses.replace(
        inp,
        ns_array=np.array([13]),
        ftol_array=np.array([1e-10]),
        niter_array=np.array([5000]),
        am=np.array([1.0, -1.0]),
        pres_scale=5000.0,
    )


@pytest.fixture(scope="module")
def lasym_finite_beta_eq():
    """Converged finite-pressure up-down-asymmetric tokamak."""
    eq = opt.solve_equilibrium(_lasym_finite_beta_input())
    assert eq.result.converged
    return eq


def test_zero_pressure_case_is_ballooning_stable(circular_tokamak_eq):
    lam = np.asarray(stab.ballooning_lambda(circular_tokamak_eq.state, circular_tokamak_eq.runtime, **FAST))
    assert lam.shape == (3, 8, 1)  # default surfaces x alphas x zeta0s
    assert np.all(np.isfinite(lam))
    assert np.all(lam < 0.0)


def test_high_pressure_case_is_ballooning_unstable(highbeta_eq):
    lam = np.asarray(stab.ballooning_lambda(highbeta_eq.state, highbeta_eq.runtime, **FAST))
    assert np.all(np.isfinite(lam))
    assert np.max(lam) > 0.0
    # Axisymmetry: every field line is equivalent up to the angular
    # discretization (different alphas sample the trig sums at different
    # points), so the per-surface spread over lines is truncation-level.
    spread = np.max(lam, axis=(1, 2)) - np.min(lam, axis=(1, 2))
    assert np.all(spread < 1e-2 * np.max(np.abs(lam)))


def test_growth_rate_sign_agrees_with_mercier(shaped_tokamak_eq):
    """Mercier-stable finite-beta deck is also ballooning-stable (sign gate)."""
    dmerc = np.asarray(opt.d_merc(shaped_tokamak_eq))
    assert np.all(dmerc[2:-1] > 0.0)  # interior Mercier-stable at this beta
    lam_max = float(stab.ballooning_growth_rate(
        shaped_tokamak_eq.state, shaped_tokamak_eq.runtime, reduction="max", **FAST))
    assert lam_max < 0.0


def test_traceable_dmerc_matches_wout_and_has_state_jvp(shaped_tokamak_eq):
    """Pure-JAX Mercier profile retains wout parity and a finite tangent."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    expected = np.asarray(opt.d_merc(shaped_tokamak_eq))
    actual = np.asarray(jax.jit(stab.d_merc_state)(state, rt))
    np.testing.assert_allclose(actual[2:-1], expected[2:-1], rtol=1e-8,
                               atol=1e-13)

    tangent = jax.tree.map(jnp.zeros_like, state)
    tangent = dataclasses.replace(tangent, R_cos=jnp.ones_like(state.R_cos))
    _, dmerc_tangent = jax.jvp(lambda st: stab.d_merc_state(st, rt),
                               (state,), (tangent,))
    interior = np.asarray(dmerc_tangent)[2:-1]
    assert np.all(np.isfinite(interior))
    assert np.any(interior != 0.0)

    def total_dmerc(pressure_scale):
        setup = dataclasses.replace(rt.setup, mass=rt.setup.mass * pressure_scale)
        return jnp.sum(stab.d_merc_state(
            state, dataclasses.replace(rt, setup=setup))[2:-1])

    pressure_grad = jax.grad(total_dmerc)(1.0)
    assert np.isfinite(float(pressure_grad))
    assert float(pressure_grad) != 0.0
    h = 1e-3
    pressure_fd = (total_dmerc(1.0 + h) - total_dmerc(1.0 - h)) / (2.0 * h)
    np.testing.assert_allclose(pressure_grad, pressure_fd, rtol=1e-7)


@pytest.mark.full
@pytest.mark.parametrize("deck, ns, mpol, ntor, mode, row", [
    ("input.shaped_tokamak_pressure", 25, 5, 0, (0, 1), 12),
    ("input.nfp2_QA_finite_beta", 11, 4, 3, (1, 1), 5),
])
def test_dmerc_gradient_through_the_equilibrium_matches_finite_differences(deck, ns, mpol, ntor, mode, row):
    """d(DMerc at s = 0.5)/d(RBC(n,m)) against re-solved equilibria.

    The other derivative checks of DMerc hold the state fixed. Here the boundary moves and the
    equilibrium is solved again, so the state's response to the boundary is part of the result.
    """
    from vmex.core import implicit as im

    inp = VmecInput.from_file(DATA_DIR / deck)
    inp = dataclasses.replace(inp, ns_array=np.array([ns]), ftol_array=np.array([1e-14]),
                              niter_array=np.array([6000]))
    inp = inp.change_resolution(mpol=mpol, ntor=ntor, ntheta=2 * mpol + 6, nzeta=4 * ntor or 1)
    cfg = im.make_config(inp, ftol=1e-14, max_iterations=6000)

    def dmerc(p):
        return stab.d_merc_state(im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg))[row]

    p0 = im.params_from_input(inp)
    index = (int(inp.ntor) + mode[0], mode[1])
    grad = float(jax.grad(dmerc)(p0).rbc[index])
    step = 1e-4 * abs(float(p0.rbc[index]))
    plus, minus = (float(dmerc(dataclasses.replace(p0, rbc=p0.rbc.at[index].add(sign * step))))
                   for sign in (1.0, -1.0))
    fd = (plus - minus) / (2.0 * step)
    assert np.isfinite([grad, plus, minus, step, fd]).all()  # assert_allclose accepts equal NaN and inf
    assert step > 0.0 and fd != 0.0
    np.testing.assert_allclose(grad, fd, rtol=1e-5)


def test_vacuum_qa_current_and_mercier_match_vmec2000():
    """Compare the resolved interior of a current-free, nonaxisymmetric input.

    Run VMEC2000 on this input and read jdotb and DMerc at wout rows
    [2:-1]. The reference includes the finite-grid parallel current, so
    the test checks output parity without assuming continuum stability.
    """
    seed = VmecInput.from_file(DATA_DIR / "input.LandremanPaul2021_QA_lowres")
    inp = dataclasses.replace(
        seed.change_resolution(mpol=4, ntor=4, ntheta=14, nzeta=12),
        ns_array=np.array([11]), ftol_array=np.array([1e-12]), niter_array=np.array([4000]),
    )
    eq = opt.solve_equilibrium(inp)
    assert eq.result.converged
    current = [0.528432, -0.769428, 0.818984, -0.485725, 1.121943, -0.318654, 1.232824, -0.615097]
    mercier = [-2.62847816, -0.60891298, -0.31601746, -0.22988976,
               -0.19258114, -0.16750611, -0.14642228, -0.12855655]
    for values in (eq.wout.jdotb[2:-1], stab.jdotb_residual(eq.state, eq.runtime)):
        np.testing.assert_allclose(values, current, rtol=0, atol=1e-4)
    for values in (eq.wout.DMerc, stab.d_merc_state(eq.state, eq.runtime)):
        np.testing.assert_allclose(values[2:-1], mercier, rtol=0, atol=1e-6)


def test_traceable_jdotb_and_glasser_profiles(shaped_tokamak_eq):
    """J.B matches WOUT and D_R follows the published GGJ relation."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    dmerc, jdotb, bdotb, shear, h_glasser = jax.jit(
        stab._mercier_profiles_state
    )(state, rt)
    np.testing.assert_allclose(
        np.asarray(jdotb),
        np.asarray(shaped_tokamak_eq.wout.jdotb),
        rtol=1e-8,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        stab.jdotb_residual(state, rt),
        np.asarray(jdotb)[2:-1],
        rtol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(bdotb),
        np.asarray(shaped_tokamak_eq.wout.bdotb),
        rtol=1e-8,
        atol=1e-12,
    )

    actual = stab.glasser_d_r_state(state, rt)
    denominator = jnp.where(shear != 0.0, shear**2, 1.0)
    expected = -dmerc + (h_glasser - 0.5 * shear**2) ** 2 / denominator
    expected = jnp.where(shear != 0.0, expected, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
    assert np.all(np.isfinite(np.asarray(actual)))

    tangent = jax.tree.map(jnp.zeros_like, state)
    tangent = dataclasses.replace(
        tangent, R_cos=jnp.ones_like(state.R_cos)
    )
    _, (jdotb_tangent, d_r_tangent) = jax.jvp(
        lambda st: (
            stab.jdotb_state(st, rt),
            stab.glasser_d_r_state(st, rt, shear_epsilon=1.0e-8),
        ),
        (state,),
        (tangent,),
    )
    for profile in (jdotb_tangent, d_r_tangent):
        interior = np.asarray(profile)[2:-1]
        assert np.all(np.isfinite(interior))
        assert np.any(interior != 0.0)


def test_trial_pressure_proxy_recovers_the_prescribed_pressure(shaped_tokamak_eq):
    """At the equilibrium beta/profile, replacing explicit p' is an identity."""
    state, rt, wout = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime, shaped_tokamak_eq.wout
    pressure = np.asarray(wout.pres, dtype=float)
    shape = pressure[1:] / np.max(np.abs(pressure[1:]))
    trial_dmerc, trial_dr = jax.jit(
        lambda st: (
            stab.trial_pressure_d_merc_state(
                st, rt, beta=wout.betatotal, pressure_shape=shape),
            stab.trial_pressure_glasser_d_r_state(
                st, rt, beta=wout.betatotal, pressure_shape=shape,
                shear_epsilon=1.0e-8),
        )
    )(state)
    np.testing.assert_allclose(
        trial_dmerc[2:-1], stab.d_merc_state(state, rt)[2:-1], rtol=2e-12, atol=1e-10)
    np.testing.assert_allclose(
        trial_dr[2:-1],
        stab.glasser_d_r_state(state, rt, shear_epsilon=1.0e-8)[2:-1],
        rtol=2e-12, atol=1e-10)

    residuals = stab.trial_pressure_mercier_stability_residual(
        state, rt, beta=0.01)
    glasser = stab.trial_pressure_glasser_stability_residual(
        state, rt, beta=0.01)
    assert residuals.shape == glasser.shape == (wout.ns - 3,)
    assert np.all(np.isfinite(np.asarray(residuals)))
    assert np.all(np.isfinite(np.asarray(glasser)))
    full_shape = np.r_[0.0, shape]
    np.testing.assert_allclose(
        stab.trial_pressure_d_merc_state(
            state, rt, beta=wout.betatotal, pressure_shape=full_shape),
        trial_dmerc, rtol=2e-12, atol=1e-10)
    callable_profile = stab.trial_pressure_d_merc_state(
        state, rt, beta=0.01, pressure_shape=lambda s: 1.0 - s)
    assert np.all(np.isfinite(np.asarray(callable_profile)))
    with pytest.raises(ValueError, match="pressure_shape"):
        stab.trial_pressure_d_merc_state(state, rt, pressure_shape=np.ones(2))
    with pytest.raises(ValueError, match="shear_epsilon"):
        stab.trial_pressure_glasser_d_r_state(
            state, rt, shear_epsilon=-1.0)
    with pytest.raises(ValueError, match="smoothing"):
        stab.trial_pressure_mercier_stability_residual(
            state, rt, smoothing=0.0)
    with pytest.raises(ValueError, match="smoothing"):
        stab.trial_pressure_glasser_stability_residual(
            state, rt, smoothing=0.0)


def test_glasser_profiles_match_independent_dcon_reference():
    """Normalized D_I and D_R retain the independent DCON comparison."""
    eq = opt.solve_equilibrium(
        VmecInput.from_file(DATA_DIR / "input.shaped_tokamak_pressure")
    )
    shear = np.asarray(stab.mercier_shear_state(eq.state, eq.runtime))
    shear2 = np.where(shear != 0.0, shear**2, 1.0)
    d_i = -np.asarray(stab.d_merc_state(eq.state, eq.runtime)) / shear2
    d_r = np.asarray(stab.glasser_d_r_state(eq.state, eq.runtime)) / shear2
    use = (np.asarray(eq.wout.chi) / eq.wout.chi[-1] >= 0.1) & (shear != 0.0)
    sample = np.flatnonzero(use)[[0, 11, 22, 33, 44]]
    np.testing.assert_allclose(
        d_i[sample], [-0.2512125, -0.2520461, -0.2521, -0.2521, -0.252],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        d_r[sample], [-0.00246688, -0.00337077, -0.00351137,
                      -0.00358343, -0.003687],
        atol=1e-4,
    )


def test_mercier_data_is_zero_on_a_radially_degenerate_grid():
    """Mercier needs radial second derivatives: ns < 3 has none to report.

    ``mercier.f`` differences the half mesh twice, so a two-surface grid
    carries no interior surface at all.  The traceable reconstruction returns
    an all-zero profile set instead of differencing off the end of the array.
    """
    from types import SimpleNamespace

    runtime = SimpleNamespace(
        setup=SimpleNamespace(s_full=np.linspace(0.0, 1.0, 2)))
    profiles = stab._mercier_data_state(object(), runtime)
    assert len(profiles) == 12
    terms = stab._mercier_data_state(object(), runtime, components=True)
    assert len(terms) == 4 and all(np.array_equal(t, np.zeros(2)) for t in terms)
    assert all(np.asarray(p).shape == (2,) and not np.any(np.asarray(p))
               for p in profiles)


def test_mercier_stability_residual_is_smooth_interior_hinge(shaped_tokamak_eq):
    """The optimizer residual excludes noisy surfaces and follows its formula."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    profile = stab.d_merc_state(state, rt)
    margin, smoothing = 2.0e-6, 3.0e-6
    actual = jax.jit(
        lambda st: stab.mercier_stability_residual(
            st, rt, margin=margin, smoothing=smoothing
        )
    )(state)
    expected = smoothing * jax.nn.softplus((margin - profile[2:-1]) / smoothing)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-16)
    assert actual.shape == (profile.size - 3,)
    default = stab.mercier_stability_residual(state, rt)
    assert jnp.min(profile[2:-1]) > 6.0e-6
    assert jnp.max(default) < 2.0e-9
    with pytest.raises(ValueError, match="smoothing must be positive"):
        stab.mercier_stability_residual(state, rt, smoothing=0.0)


def test_glasser_stability_residual_is_smooth_upper_bound(shaped_tokamak_eq):
    """The D_R objective penalizes positive values on validated surfaces."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    margin, smoothing, shear_epsilon = 2.0e-6, 3.0e-6, 1.0e-8
    profile = stab.glasser_d_r_state(
        state, rt, shear_epsilon=shear_epsilon
    )
    actual = jax.jit(
        lambda st: stab.glasser_stability_residual(
            st,
            rt,
            margin=margin,
            smoothing=smoothing,
            shear_epsilon=shear_epsilon,
        )
    )(state)
    expected = smoothing * jax.nn.softplus(
        (profile[2:-1] + margin) / smoothing
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-16)
    np.testing.assert_array_equal(
        stab.glasser_stability_residual(state, rt),
        stab.glasser_stability_residual(
            state, rt, shear_epsilon=1.0e-8
        ),
    )
    with pytest.raises(ValueError, match="smoothing must be positive"):
        stab.glasser_stability_residual(state, rt, smoothing=0.0)
    with pytest.raises(ValueError, match="shear_epsilon must be non-negative"):
        stab.glasser_d_r_state(state, rt, shear_epsilon=-1.0)


def test_least_squares_accepts_implicit_stability_terms():
    """Profile scalarization matches the Gauss--Newton cost and gradient."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    terms = [(opt.mercier_stability_residual, 0.0, 1.0),
             (opt.glasser_stability_residual, 0.0, 1.0),
             (opt.jdotb_residual, 0.0, 1.0e-6)]
    result = opt.least_squares(
        terms,
        inp,
        max_mode=1,
        jac="implicit",
        max_nfev=1,
    )
    assert result.nfev == 1
    assert np.isfinite(result.cost)
    assert np.all(np.isfinite(result.jac))
    x0 = opt.pack_boundary(inp, 1)
    scalar = opt.minimize(
        terms, inp, max_mode=1, bounds=list(zip(x0, x0)))
    np.testing.assert_allclose(scalar.cost, result.cost, rtol=1e-12)
    np.testing.assert_allclose(
        scalar.jac, result.jac.T @ result.fun, rtol=2e-5, atol=1e-8)


@pytest.mark.full
def test_implicit_glasser_optimization_improves_margin_with_constraints():
    """A sheared campaign reduces D_R while enforcing ideal prerequisites."""
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = dataclasses.replace(inp, ai=np.asarray([1.0, 0.1]))
    seed = opt.solve_equilibrium(inp)
    aspect0 = float(opt.aspect_ratio(seed.state, seed.runtime))
    qa = opt.QuasisymmetryRatioResidual([0.25, 0.5, 0.75], 1, 0)

    def glasser(state, runtime):
        return stab.glasser_stability_residual(
            state,
            runtime,
            smoothing=1.0e-6,
            shear_epsilon=1.0e-8,
        )

    def metrics(eq):
        dmerc = np.asarray(
            stab.d_merc_state(eq.state, eq.runtime)
        )[2:-1]
        shear = np.asarray(
            stab.mercier_shear_state(eq.state, eq.runtime)
        )[2:-1]
        profile = np.asarray(stab.glasser_d_r_state(
            eq.state, eq.runtime, shear_epsilon=1.0e-8
        ))[2:-1]
        glasser_violation = np.asarray(glasser(eq.state, eq.runtime))
        qa_norm = np.linalg.norm(np.asarray(
            qa.residuals_state(eq.state, eq.runtime)))
        return (
            float(np.min(dmerc)),
            float(np.min(np.abs(shear))),
            float(np.max(profile)),
            float(np.linalg.norm(glasser_violation)),
            qa_norm,
        )

    dmerc0, shear0, d_r0, glasser0, qa0 = metrics(seed)
    result = opt.least_squares(
        [(opt.aspect_ratio, aspect0, 100.0),
         (qa, 0.0, 1.0e5),
         (opt.mercier_stability_residual, 0.0, 1.0e5),
         (glasser, 0.0, 1.0e5)],
        inp,
        max_mode=2,
        jac="implicit",
        max_nfev=6,
    )
    best = opt.solve_equilibrium(result.input)
    dmerc1, shear1, d_r1, glasser1, qa1 = metrics(best)
    aspect1 = float(opt.aspect_ratio(best.state, best.runtime))

    assert dmerc0 > 0.0 and dmerc1 > 0.0
    assert min(shear0, shear1) > 100.0e-8
    assert d_r1 < d_r0
    assert glasser1 < 0.5 * glasser0
    assert abs(aspect1 - aspect0) < 5.0e-3
    assert qa1 <= 1.05 * qa0


def test_mercier_unstable_surfaces_are_ballooning_unstable_on_long_lines(finite_beta_3d_eq):
    """Mercier is the long-line limit of the ballooning criterion (Dewar and Glasser 1983).

    Where ``D_Merc < 0`` the largest ballooning eigenvalue on an unbounded
    line is non-negative.  On li383 at ns = 16 the surfaces s = 0.867 and
    0.933 are clearly Mercier-unstable and ballooning-unstable on any line
    length.  The marginal surface s = 0.2 (``D_Merc = -1.5e-2``) has a slowly
    decaying mode; there the finite line and the radial stencil decide the
    sign, so it is only required to approach zero.
    """
    eq = finite_beta_3d_eq
    dmerc = np.asarray(stab.d_merc_state(eq.state, eq.runtime))
    rows = [j for j in range(3, dmerc.size - 1) if dmerc[j] < 0.0]
    assert {13, 14} <= set(rows)
    lam = np.asarray(stab.ballooning_lambda(
        eq.state, eq.runtime, s_indices=rows, alphas=np.linspace(0.0, np.pi, 5),
        nturns=48.0, npoints=64 * 48 + 1)).max(axis=(1, 2))
    clear = np.isin(rows, [13, 14])
    assert np.all(lam[clear] > 0.0)
    assert np.all(lam[~clear] > -1e-5)


def test_traceable_dmerc_matches_wout_in_3d(finite_beta_3d_eq):
    """The traceable current reconstruction retains toroidal-mode parity."""
    eq = finite_beta_3d_eq
    actual = np.asarray(stab.d_merc_state(eq.state, eq.runtime))
    expected = np.asarray(opt.d_merc(eq))
    scale = np.max(np.abs(expected[2:-1]))
    np.testing.assert_allclose(actual[2:-1], expected[2:-1], rtol=1e-10,
                               atol=1e-13 * scale)
    np.testing.assert_allclose(
        stab.jdotb_state(eq.state, eq.runtime),
        eq.wout.jdotb,
        rtol=1e-10,
        atol=1e-6,
    )
    _, _, bdotb, _, _ = stab._mercier_profiles_state(
        eq.state, eq.runtime
    )
    np.testing.assert_allclose(
        bdotb,
        eq.wout.bdotb,
        rtol=1e-10,
        atol=1e-12,
    )


def test_lasym_jdotb_profile_and_derivative(lasym_finite_beta_eq):
    """The LASYM current profile retains WOUT parity and a finite JVP."""
    eq = lasym_finite_beta_eq
    _, jdotb, bdotb, _, _ = jax.jit(
        stab._mercier_profiles_state
    )(eq.state, eq.runtime)
    np.testing.assert_allclose(jdotb, eq.wout.jdotb, rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(bdotb, eq.wout.bdotb, rtol=1e-10, atol=1e-12)
    vmec2000 = np.array([
        -6616939.15535494, -5857538.49901135, -5122081.61798096,
        -4407383.21220917, -3718146.82840926, -3061781.04575250,
        -2445074.81564557, -1869459.08846507, -1317836.93988867,
        -658744.51123515,
    ])
    # 1.5e-3 per-element against this 2e-3 gate, so the margin is only 1.3x;
    # the worst point is the outermost interior surface, where |<J.B>| is an
    # order of magnitude below the profile maximum.  Scale-relative is 1.5e-4.
    np.testing.assert_allclose(
        np.asarray(jdotb)[2:-1], vmec2000, rtol=2e-3
    )

    tangent = jax.tree.map(jnp.zeros_like, eq.state)
    tangent = dataclasses.replace(
        tangent,
        R_sin=jnp.ones_like(eq.state.R_sin),
        Z_cos=jnp.ones_like(eq.state.Z_cos),
    )
    _, profile = jax.jvp(
        lambda state: stab.jdotb_state(state, eq.runtime),
        (eq.state,),
        (tangent,),
    )
    interior = np.asarray(profile)[2:-1]
    assert np.all(np.isfinite(interior))
    assert np.any(interior != 0.0)


def test_lasym_dmerc_matches_wout_and_vmec2000(lasym_finite_beta_eq):
    """LASYM DMerc: wout-engine identity plus the live VMEC2000 anchor.

    The pinned profile is xvmec2000 output for this exact deck: 6.3e-4
    per-element relative against the 2e-3 gate, 1.6e-4 scale-relative.
    mercier.f integrates full-theta-grid real-space fields with the uniform
    lasym ``wint`` and its jxbforce.f inputs carry both parity channels, so
    VMEC2000 anchors the asymmetric lane.
    """
    eq = lasym_finite_beta_eq
    actual = np.asarray(jax.jit(stab.d_merc_state)(eq.state, eq.runtime))
    np.testing.assert_allclose(
        actual, np.asarray(eq.wout.DMerc), rtol=1e-10, atol=1e-13)
    np.testing.assert_array_equal(np.asarray(opt.d_merc(eq)),
                                  np.asarray(eq.wout.DMerc))
    vmec2000_dmerc = np.array([
        9.57976316e-04, 1.09389270e-03, 1.26863525e-03, 1.44998604e-03,
        1.63397433e-03, 1.83848056e-03, 2.10415041e-03, 2.51043409e-03,
        3.23990131e-03, 5.05740718e-03,
    ])
    np.testing.assert_allclose(actual[2:-1], vmec2000_dmerc, rtol=2e-3)
    np.testing.assert_array_equal(np.sign(actual[2:-1]),
                                  np.sign(vmec2000_dmerc))

    tangent = jax.tree.map(jnp.zeros_like, eq.state)
    tangent = dataclasses.replace(
        tangent,
        R_sin=jnp.ones_like(eq.state.R_sin),
        Z_cos=jnp.ones_like(eq.state.Z_cos),
    )
    _, dmerc_tangent = jax.jvp(
        lambda st: stab.d_merc_state(st, eq.runtime), (eq.state,), (tangent,))
    interior = np.asarray(dmerc_tangent)[2:-1]
    assert np.all(np.isfinite(interior))
    assert np.any(interior != 0.0)


def test_lasym_glasser_identity_residuals_and_reconstruction(
    lasym_finite_beta_eq,
):
    """LASYM D_R: exact GGJ identity, smooth residuals, NumPy reference.

    No external lasym D_R oracle exists (the DCON comparison is
    symmetric-only): the validation is internal consistency on top of the
    VMEC2000-anchored DMerc — the published relation must hold exactly, the
    optimizer residuals must stay finite/smooth, and the independent
    plotting-lane reconstruction of the mercier.f integrals from the wout
    tables (both parities) must pass its stored-DMerc self-check.
    """
    eq = lasym_finite_beta_eq
    state, rt = eq.state, eq.runtime
    dmerc, _, _, shear, h_glasser = stab._mercier_profiles_state(state, rt)
    actual = stab.glasser_d_r_state(state, rt)
    denominator = jnp.where(shear != 0.0, shear**2, 1.0)
    expected = -dmerc + (h_glasser - 0.5 * shear**2) ** 2 / denominator
    expected = jnp.where(shear != 0.0, expected, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
    assert np.all(np.isfinite(np.asarray(actual)))

    for residual in (stab.mercier_stability_residual,
                     stab.glasser_stability_residual):
        values = np.asarray(residual(state, rt))
        assert values.shape == (np.asarray(dmerc).size - 3,)
        assert np.all(np.isfinite(values))

    pytest.importorskip("matplotlib")
    from vmex.core import plotting

    info = plotting._glasser_d_r_from_wout(eq.wout)
    assert info["valid"], info["note"]
    assert float(info["mismatch"]) < 1.0e-2
    d_r_recon = np.asarray(info["d_r"], dtype=float)
    # D_R is a near-cancelling difference of DMerc-scale integrals, so the
    # wout-table reconstruction class is relative to the DMerc scale
    # (measured 1.1e-2 of it on this deck).
    scale = float(np.max(np.abs(np.asarray(dmerc)[2:-1])))
    assert np.max(np.abs(d_r_recon[2:-1] - np.asarray(actual)[2:-1])) < 2.0e-2 * scale


@pytest.mark.full
def test_lasym_jdotb_has_implicit_jacobian():
    result = opt.least_squares(
        [(opt.jdotb_residual, 0.0, 1e-6)],
        _lasym_finite_beta_input(),
        max_mode=1,
        jac="implicit",
        max_nfev=1,
    )
    assert result.nfev == 1
    assert np.all(np.isfinite(result.jac))


def test_reductions_hard_and_smooth_max(highbeta_eq):
    lam = np.asarray(stab.ballooning_lambda(highbeta_eq.state, highbeta_eq.runtime,
                                            **FAST)).ravel()
    hard = float(stab.ballooning_growth_rate(highbeta_eq.state, highbeta_eq.runtime,
                                             reduction="max", **FAST))
    assert hard == pytest.approx(np.max(lam), rel=1e-12)
    temperature = 0.01
    soft = float(stab.ballooning_growth_rate(highbeta_eq.state, highbeta_eq.runtime,
                                             reduction="softmax", temperature=temperature, **FAST))
    assert np.max(lam) <= soft <= np.max(lam) + temperature * np.log(lam.size) + 1e-12
    with pytest.raises(ValueError):
        stab.ballooning_growth_rate(highbeta_eq.state, highbeta_eq.runtime,
                                    reduction="bogus", **FAST)


def test_grad_wrt_pressure_scale_matches_finite_differences(highbeta_eq):
    """AD through the traceable lane (frozen state, rescaled pressure profile)."""
    state, rt = highbeta_eq.state, highbeta_eq.runtime

    def growth(scale):
        setup = dataclasses.replace(rt.setup, mass=rt.setup.mass * scale)
        return stab.ballooning_growth_rate(state, dataclasses.replace(rt, setup=setup),
                                           reduction="softmax", temperature=0.01, **FAST)

    value, grad = jax.value_and_grad(growth)(1.0)
    assert np.isfinite(float(value)) and np.isfinite(float(grad))
    assert float(grad) > 0.0  # more pressure -> more ballooning-unstable
    eps = 1e-4
    fd = (growth(1.0 + eps) - growth(1.0 - eps)) / (2.0 * eps)
    assert float(grad) == pytest.approx(float(fd), rel=1e-6)


def test_ballooning_residual_worst_line_row(highbeta_eq):
    """``worst_weight`` appends one row: the weight times the largest other row."""
    state, rt = highbeta_eq.state, highbeta_eq.runtime
    lines = dict(surfaces=[0.5, 0.8], **FAST)
    plain = np.asarray(stab.ballooning_residual(state, rt, threshold=-1.0e-4, **lines))
    assert plain.max() > 0.0
    weighted = np.asarray(stab.ballooning_residual(
        state, rt, threshold=-1.0e-4, worst_weight=10.0, **lines))
    assert weighted.shape == (plain.size + 1,)
    np.testing.assert_allclose(weighted[:-1], plain)
    assert weighted[-1] == pytest.approx(10.0 * plain.max())

    # The new row alone carries a gradient, and stays finite when every line is stable.
    for threshold, nonzero in ((-1.0e-4, True), (1.0, False)):
        grad = jax.grad(lambda st: stab.ballooning_residual(
            st, rt, threshold=threshold, worst_weight=10.0, **lines)[-1])(state)
        leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(grad)]
        assert all(np.all(np.isfinite(leaf)) for leaf in leaves)
        assert any(np.any(leaf != 0.0) for leaf in leaves) == nonzero


def test_grad_wrt_state_is_finite(highbeta_eq):
    """The state gradient the implicit-gradient lane composes with is finite."""
    rt = highbeta_eq.runtime
    grad = jax.grad(lambda st: stab.ballooning_growth_rate(st, rt, **FAST))(highbeta_eq.state)
    leaves = jax.tree.leaves(grad)
    assert leaves
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)
    assert any(np.any(np.asarray(leaf) != 0.0) for leaf in leaves)


def _s_alpha_lambda(alpha, shear=1.0, nturns=40):
    """Largest eigenvalue of the Connor-Hastie-Taylor s-alpha ballooning equation.

    ``d/dθ[(1 + Λ²) F'] + α (cos θ + Λ sin θ) F = λ (1 + Λ²) F`` with
    ``Λ = s θ - α sin θ``, solved by the stencil and Richardson step of
    :func:`ballooning_lambda`.  The marginal points do not depend on the inertia.
    """
    theta = jnp.linspace(-np.pi * nturns, np.pi * nturns, 128 * nturns + 1)
    shear_term = shear * theta - alpha * jnp.sin(theta)
    g = 1.0 + shear_term ** 2
    c = alpha * (jnp.cos(theta) + shear_term * jnp.sin(theta))
    return stab._richardson_eigenvalue(g, c, g, theta[1] - theta[0])


def test_s_alpha_stability_boundaries_match_a_shooting_code():
    """First and second stability boundaries of the s-alpha model at s = 1.

    Reference: shooting-code values 0.608 and 2.605 in Table 2 of Bierwage and
    Chen, Commun. Comput. Phys. 4, 457 (2008).  The second boundary is
    converged here at 2.6041.  The first one has a marginal mode that decays
    slowly along the line, so a finite domain moves it up: 0.628, 0.618, 0.613
    and 0.611 at 5, 10, 20 and 40 poloidal turns.  The derivative in alpha is
    the Hellmann-Feynman one of the optimization objectives.
    """
    from scipy.optimize import brentq

    first = brentq(lambda a: float(_s_alpha_lambda(a)), 0.3, 1.2, xtol=1e-6)
    second = brentq(lambda a: float(_s_alpha_lambda(a)), 1.5, 4.0, xtol=1e-6)
    assert first == pytest.approx(0.608, rel=1e-2) and first > 0.608
    assert second == pytest.approx(2.605, rel=2e-3)
    grad = float(jax.grad(_s_alpha_lambda)(0.8))
    fd = (float(_s_alpha_lambda(0.8 + 1e-5)) - float(_s_alpha_lambda(0.8 - 1e-5))) / 2e-5
    assert grad == pytest.approx(fd, rel=1e-6)


def test_ballooning_run_plots_the_objective_and_its_eigenfunction(highbeta_eq, tmp_path):
    """``vmex --stability``'s ballooning figure shows :func:`ballooning_lambda` itself, and the
    eigenfunction drawn solves the discretized equation of that line."""
    from vmex.core.ballooning_run import run_ballooning

    state, rt = highbeta_eq.state, highbeta_eq.runtime
    surfaces = (0.3, 0.5, 0.7)
    out = run_ballooning(state, rt, tmp_path / "case_ballooning", scan=True, surfaces=surfaces,
                         emit=lambda *a: None, **FAST)
    lam = np.asarray(stab.ballooning_lambda(state, rt, surfaces=surfaces, alphas=out["alpha"], **FAST))
    np.testing.assert_array_equal(out["lambda_max"], lam.max(axis=(1, 2)))
    assert out["lambda_max"].max() > 0.0 and out["scan_lambda"].shape == (33, 1)
    eta, X, raw = stab.ballooning_eigenfunction(state, rt, surface=out["s_top"], alpha=out["alpha_top"], **FAST)
    plain = stab.ballooning_lambda(state, rt, surfaces=[out["s_top"]], alphas=[out["alpha_top"]],
                                   richardson=False, **FAST)
    assert raw == pytest.approx(float(plain.ravel()[0]), rel=1e-10)
    assert X[0] == X[-1] == 0.0 and X.max() == 1.0 and np.array_equal(eta, out["eta"])
    with np.load(tmp_path / "case_ballooning.npz") as saved:
        np.testing.assert_array_equal(saved["lambda"], out["lambda_"])
        assert {"s", "alpha", "lambda_max", "eta", "X", "scan_alpha", "scan_zeta0"} <= set(saved)
    assert (tmp_path / "case_ballooning.png").stat().st_size > 0


def test_ballooning_on_a_stretched_mesh_matches_the_uniform_one():
    """``APHI`` moves the mesh and not the equilibrium, so ``λ`` at a given flux must not change.

    The mesh position ``x`` lies at the flux ``s = (x + x²)/2``; the runtime is an argument of the
    compiled function, so its profiles are traced as they are in an optimization.
    """
    inp = dataclasses.replace(
        VmecInput.from_file(DATA_DIR / "input.solovev"), pres_scale=3.0e4, ns_array=np.array([33]),
        ftol_array=np.array([1e-12]), niter_array=np.array([6000]))
    uniform, stretched = (opt.solve_equilibrium(dataclasses.replace(inp, aphi=np.array(aphi)))
                          for aphi in ([1.0], [0.5, 0.5]))
    assert uniform.result.converged and stretched.result.converged

    def lam(eq, **lines):
        return jax.jit(lambda state, rt: stab.ballooning_lambda(state, rt, alphas=[0.0], **lines))(
            eq.state, eq.runtime)

    for order, rtol in ((4, 0.02), ("spline", 3e-3)):
        lines = dict(surfaces=(0.375, 0.6, 0.85), radial_order=order)
        np.testing.assert_allclose(lam(stretched, **lines), lam(uniform, **lines), rtol=rtol)
    # Row 16 of 33 is x = 1/2, whose flux is 3/8.
    np.testing.assert_allclose(lam(stretched, s_indices=[16]), lam(stretched, surfaces=[0.375]), rtol=1e-9)

    # The deck's own pressure is linear in flux, the default shape of the trial pressure.
    state, rt = stretched.state, stretched.runtime
    np.testing.assert_allclose(
        stab.trial_pressure_d_merc_state(state, rt, beta=stretched.wout.betatotal)[2:-1],
        stab.d_merc_state(state, rt)[2:-1], rtol=1e-10)


def test_surface_index_validation(highbeta_eq):
    with pytest.raises(ValueError, match="out of range"):
        stab.ballooning_lambda(highbeta_eq.state, highbeta_eq.runtime, s_indices=(1,))
    ns = int(np.shape(highbeta_eq.state.R_cos)[0])
    with pytest.raises(ValueError, match="out of range"):
        stab.ballooning_lambda(highbeta_eq.state, highbeta_eq.runtime, s_indices=(ns - 1,))


def test_lasym_mercier_decomposition_matches_vmec2000(lasym_finite_beta_eq):
    """Every LASYM Mercier term against xvmec2000, pressure-driven one included.

    ``DMerc`` alone can agree while its parts cancel, so pin the four terms of
    the ``mercier.f`` sum (``Dshear``/``Dcurr``/``Dwell``/``Dgeod``)
    separately.  ``DWell`` needs pressure: the shipped deck has ``AM = 0`` and
    the fixture raises it to ``am = [1, -1]``, ``pres_scale = 5000``, which is
    the state these numbers come from.  Reference: STELLOPT
    ``v6.5.0-42-g9177f58``, same deck, converged to ``fsqr`` 4.59e-11.
    """
    eq = lasym_finite_beta_eq
    vmec2000 = {
        "DWell": np.array([
            -2.22718998e-05, -1.51031785e-05, -1.16397303e-05,
            -9.21471107e-06, -6.80857520e-06, -3.67996680e-06,
            1.08919314e-06, 8.99038455e-06, 2.26388466e-05,
            4.57963823e-05,
        ]),
        "DShear": np.array([
            2.93402778e-03, 2.93402778e-03, 2.93402778e-03,
            2.93402778e-03, 2.93402778e-03, 2.93402778e-03,
            2.93402778e-03, 2.93402778e-03, 2.93402778e-03,
            2.93402778e-03,
        ]),
        "DCurr": np.array([
            -8.60603463e-04, -9.78895020e-04, -9.95338687e-04,
            -9.53790255e-04, -8.73352958e-04, -7.51384654e-04,
            -5.59906561e-04, -2.25290780e-04, 4.55938293e-04,
            2.45104164e-03,
        ]),
        "DGeod": np.array([
            -1.09317610e-03, -8.46136880e-04, -6.58414111e-04,
            -5.21036775e-04, -4.19891910e-04, -3.40482600e-04,
            -2.71060005e-04, -2.07293295e-04, -1.72703606e-04,
            -3.73458619e-04,
        ]),
    }
    # Measured per element: DWell 1.5e-7, DShear 7.6e-10 (the floor is the
    # nine significant figures pinned above, not a disagreement), DCurr
    # 2.2e-3, DGeod 3.2e-3.  The two current terms are the loosest.
    tolerance = {"DWell": 1e-6, "DShear": 1e-8, "DCurr": 5e-3, "DGeod": 5e-3}
    for name, reference in vmec2000.items():
        actual = np.asarray(getattr(eq.wout, name), dtype=float)[2:-1]
        np.testing.assert_allclose(actual, reference, rtol=tolerance[name],
                                   err_msg=f"{name} against xvmec2000")
    # The pressure term must actually be exercised, not incidentally zero.
    assert np.max(np.abs(vmec2000["DWell"])) > 1e-6


def test_lasym_mercier_current_tables_are_exercised():
    """The LASYM branch of the Mercier current tables, cheaply.

    ``_mercier_current_tables`` splits on symmetry, and the asymmetric side
    reads the jxbforce.f analysis weights off the shared trig tables.  Small
    enough (ns=9, mpol=4, axisymmetric) to sit in a pull-request lane while
    still solving a real asymmetric equilibrium.
    """
    inp = dataclasses.replace(
        _lasym_finite_beta_input(),
        ns_array=np.array([9]), ftol_array=np.array([1e-9]),
        niter_array=np.array([2000]),
    ).change_resolution(mpol=4, ntor=0, ntheta=16, nzeta=1)
    eq = opt.solve_equilibrium(inp, verbose=False)
    assert bool(eq.runtime.setup.lasym)
    d_merc = np.asarray(jax.jit(stab.d_merc_state)(eq.state, eq.runtime))
    assert np.all(np.isfinite(d_merc))
    np.testing.assert_allclose(d_merc, np.asarray(eq.wout.DMerc),
                               rtol=1e-10, atol=1e-13)
    # A degenerate profile would pass the checks above and cover nothing.
    assert np.max(np.abs(d_merc[2:-1])) > 1e-6


# ---------------------------------------------------------------------------
# LASYM field-line geometry (Phase 34.1)
# ---------------------------------------------------------------------------


def test_lasym_zero_sine_spectra_reproduce_the_symmetric_lane(highbeta_eq):
    """The hard gate: the asymmetric branch with zero sine spectra is a no-op.

    Drives ``_surface_lambda`` through the ``lasym`` path with identically
    zero ``rmns``/``zmnc``/``lmnc`` and requires the eigenvalues to be
    unchanged bit for bit — the same trick that exposed the frozen
    delta-rotation defect, and the only way to prove the extra spectral sums
    were added and not substituted.
    """
    ctx = stab._ballooning_context(highbeta_eq.state, highbeta_eq.runtime)
    assert ctx["lasym"] is False and ctx["rmns"] is None
    lasym_ctx = dict(
        ctx, lasym=True,
        rmns=jnp.zeros_like(ctx["rmnc"]), zmnc=jnp.zeros_like(ctx["zmns"]),
        lmnc=jnp.zeros_like(ctx["lmns"]),
    )
    alphas = jnp.asarray(np.linspace(0.0, np.pi, 4))
    zeta0s = jnp.asarray([0.0])
    for j in (4, 8):
        symmetric = np.asarray(stab._surface_lambda(ctx, j / (ctx["ns"] - 1), alphas, zeta0s, 81, 3.0, 4, True))
        asymmetric = np.asarray(stab._surface_lambda(lasym_ctx, j / (ctx["ns"] - 1), alphas, zeta0s, 81, 3.0, 4, True))
        assert np.max(np.abs(symmetric)) > 1e-3   # not a degenerate comparison
        np.testing.assert_array_equal(asymmetric, symmetric)


def test_lasym_solve_of_a_symmetric_deck_matches_the_symmetric_lane():
    """End-to-end: the same deck run with LASYM = T lands on the same growth rates.

    Exercises the whole asymmetric machinery — full-theta trig tables, the
    sine-parity spectra through the PEST inversion and the field-line
    geometry — on an equilibrium whose sine content converges to round-off.
    """
    deck = VmecInput.from_file(DATA_DIR / "input.circular_tokamak")
    symmetric = opt.solve_equilibrium(deck, verbose=False)
    asymmetric = opt.solve_equilibrium(dataclasses.replace(deck, lasym=True),
                                       verbose=False)
    assert symmetric.result.converged and asymmetric.result.converged
    assert bool(asymmetric.runtime.setup.lasym)
    # The asymmetric solve really did drive its sine spectra to nothing.
    scale = float(jnp.max(jnp.abs(asymmetric.state.R_cos)))
    assert float(jnp.max(jnp.abs(asymmetric.state.R_sin))) < 1e-12 * scale

    lines = dict(alphas=np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False), **FAST)
    expected = np.asarray(stab.ballooning_lambda(symmetric.state, symmetric.runtime, **lines))
    actual = np.asarray(stab.ballooning_lambda(asymmetric.state, asymmetric.runtime, **lines))
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_lasym_ballooning_is_finite_and_agrees_with_mercier(lasym_finite_beta_eq):
    """Real asymmetric physics: stable deck, stable sign, asymmetry visible."""
    eq = lasym_finite_beta_eq
    lam = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, **FAST))
    assert lam.shape == (3, 8, 1)
    assert np.all(np.isfinite(lam))
    assert np.all(lam < 0.0)
    assert np.all(np.asarray(eq.wout.DMerc)[2:-1] > 0.0)   # Mercier agrees
    # Up-down asymmetry makes field lines at different alpha inequivalent.  On
    # the axisymmetric symmetric decks that spread is truncation-level (see
    # test_high_pressure_case_is_ballooning_unstable); here it is physical, so
    # a lane that silently symmetrized would show a far smaller spread.
    spread = np.max(lam, axis=(1, 2)) - np.min(lam, axis=(1, 2))
    assert np.all(spread > 1e-2 * np.abs(np.max(lam, axis=(1, 2))))


def test_lasym_breaks_the_alpha_parity(lasym_finite_beta_eq, shaped_tokamak_eq):
    """``λ(-α, -ζ0) = λ(α, ζ0)`` is a stellarator-symmetry identity only.

    This is why the default field lines span ``[0, 2π)`` for an asymmetric
    state, and why COBRAVMEC disables its half-domain shortcut there
    (``get_ballooning_grate.f:180``).
    """
    def parity_violation(eq):
        line = dict(s_indices=[6], zeta0s=[0.0], **FAST)
        plus = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, alphas=[0.7], **line))
        minus = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, alphas=[-0.7], **line))
        return float(np.max(np.abs(plus - minus)) / np.max(np.abs(plus)))

    assert parity_violation(shaped_tokamak_eq) < 1e-10          # symmetric: identity holds
    assert parity_violation(lasym_finite_beta_eq) > 1e-4  # asymmetric: it does not

    ctx = stab._ballooning_context(lasym_finite_beta_eq.state,
                                   lasym_finite_beta_eq.runtime)
    assert ctx["lasym"] is True and ctx["rmns"] is not None


def test_lasym_growth_rate_gradient_matches_finite_differences(lasym_finite_beta_eq):
    """AD through the asymmetric lane, against a central difference."""
    state, rt = lasym_finite_beta_eq.state, lasym_finite_beta_eq.runtime

    def growth(scale):
        setup = dataclasses.replace(rt.setup, mass=rt.setup.mass * scale)
        return stab.ballooning_growth_rate(state, dataclasses.replace(rt, setup=setup),
                                           reduction="softmax", temperature=0.01, **FAST)

    value, grad = jax.value_and_grad(growth)(1.0)
    step = 1e-4
    fd = float(growth(1.0 + step) - growth(1.0 - step)) / (2.0 * step)
    assert np.isfinite(float(value))
    assert float(grad) == pytest.approx(fd, rel=2e-4)
    assert abs(float(grad)) > 0.0


def test_every_field_line_lane_reaches_an_asymmetric_state(lasym_finite_beta_eq):
    """Ballooning and turbulence run on a lasym equilibrium.

    Both share one parity-complete field-line geometry, and each has
    its own asymmetric evidence rather than a guard: ballooning through the
    zero-sine and LASYM-of-a-symmetric-deck gates above, turbulence against
    simsopt's ``vmec_fieldlines`` on an asymmetric deck.  Nothing here should raise, and nothing
    should come back non-finite.
    """
    from vmex.core import turbulence
    eq = lasym_finite_beta_eq
    lam = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, **FAST))
    assert np.all(np.isfinite(lam))
    geom = turbulence.gk_fieldline_geometry(eq.state, eq.runtime, ntheta=16)
    assert np.all(np.isfinite(np.asarray(geom["bmag"])))
    assert float(np.min(np.asarray(geom["bmag"]))) > 0.0


# ---------------------------------------------------------------------------
# External oracle: COBRAVMEC (Phase 34.3)
# ---------------------------------------------------------------------------

_XCOBRA = shutil.which("xcobravmec")


def _cobra_growth_rates(wout_path: Path, rows, *, k_w: int, alpha_deg: float):
    """Run COBRAVMEC on a vmex-written wout; return its signed growth rates.

    The nine-record ``in_cobra`` file is ``cobra.f:104-116``.  ``l_geom_input =
    l_tokamak_input = F`` selects the ``(alpha_st, zeta_k)`` branch, whose
    field-line label ``alpha = theta + lambda - iota zeta``
    (``obtain_field_line.f:31``) is exactly the one vmex uses; both angles are
    in degrees (``summodosd.f:52``).  A nonzero ``alpha_st`` keeps COBRA on its
    full domain (``tsymm = 1``), matching vmex's.
    """
    tag = wout_path.stem.removeprefix("wout_")
    directory = wout_path.parent
    (directory / f"in_cobra.{tag}").write_text(
        f"{tag}\n{k_w} 1\nF F\n1\n0.0\n1\n{alpha_deg}\n{len(rows)}\n"
        + " ".join(str(j + 1) for j in rows) + "\n")     # COBRA rows are 1-based
    subprocess.run([_XCOBRA, f"in_cobra.{tag}"], cwd=directory, check=True,
                   capture_output=True, timeout=600)
    records = (directory / f"cobra_grate.{tag}").read_text().splitlines()
    grate = np.array([float(line.split()[2]) for line in records[1:1 + len(rows)]])
    assert not np.any(grate == 100.0), "COBRAVMEC failure sentinel"
    return grate


def _cobra_to_lambda(eq, grate):
    """COBRAVMEC's signed growth rates as vmex ``lambda``.

    COBRA's third column is ``+sqrt(-eigf)`` when unstable and
    ``-sqrt(eigf)`` when stable (``get_ballooning_grate.f:313``), so
    ``sign(grate) grate**2`` is its eigenvalue in COBRA's normalization
    ``gamma**2 mu0 rho R0**2 / B0**2``, with ``R0 = (rmax_surf + rmin_surf)/2``
    and ``B0`` from ``betaxis`` and the axis pressure (``order_input.f:88,103``).
    vmex normalizes to ``a_N`` and ``B_N``, so the two differ by
    ``(a_N B0 / (R0 B_N))**2``; the density and COBRA's ``amin`` cancel.
    Nothing here is fitted.
    """
    ctx = stab._ballooning_context(eq.state, eq.runtime)
    r0 = 0.5 * (float(eq.wout.rmax_surf) + float(eq.wout.rmin_surf))
    hpres = 4.0e-7 * np.pi * np.asarray(eq.wout.pres)
    b0 = np.sqrt((2.0 / float(eq.wout.betaxis)) * (1.5 * hpres[1] - 0.5 * hpres[2]))
    factor = (float(ctx["L_ref"]) * b0 / (r0 * float(ctx["B_ref"]))) ** 2
    grate = np.asarray(grate, dtype=float)
    return np.sign(grate) * grate ** 2 * factor


# Solovev at pres_scale = 3e4, ns = 49, rows 10, 17, 24, 31, 38 (s = 0.2 to
# 0.8), alpha = 60 deg, k_w = 4: COBRAVMEC's signed growth rates on the vmex
# wout, frozen so the fast lane checks the field-line geometry without it.
_SOLOVEV_ROWS = (10, 17, 24, 31, 38)
_SOLOVEV_COBRA = (0.24767194, 0.34315804, 0.41843238, 0.48231624, 0.5383625)


def _solovev_cobra_case():
    inp = dataclasses.replace(
        VmecInput.from_file(DATA_DIR / "input.solovev"), pres_scale=3.0e4,
        ns_array=np.array([49]), ftol_array=np.array([1e-13]),
        niter_array=np.array([10000]))
    eq = opt.solve_equilibrium(inp, verbose=False)
    assert eq.result.converged
    # COBRA's half-width is pi(2 k_w - 1)/(2 nfp iota) in zeta, i.e. this many
    # poloidal turns for vmex, whose domain is in theta*.
    line = dict(s_indices=list(_SOLOVEV_ROWS), alphas=[np.deg2rad(60.0)], zeta0s=[0.0],
                npoints=769, nturns=7 / (2 * int(eq.wout.nfp)), radial_order=2)
    return eq, line


def test_ballooning_matches_frozen_cobravmec_on_solovev():
    """Fast-lane anchor for the geometry coefficients and the normalization.

    The innermost row carries COBRA's near-axis radial differencing (2.9e-2
    here, 6.9e-3 at ns = 99); the others agree within 2.9e-3, 3.7e-5, 5.4e-4
    and 5.2e-4.  A factor-two error
    in ``g``, ``c`` or ``f``, or in ``a_N`` or ``B_N``, fails this test.
    """
    eq, line = _solovev_cobra_case()
    lam = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, **line)).ravel()
    expected = _cobra_to_lambda(eq, _SOLOVEV_COBRA)
    np.testing.assert_allclose(lam[1:], expected[1:], rtol=3e-3)
    np.testing.assert_allclose(lam[0], expected[0], rtol=6e-2)


@pytest.mark.full  # external binary; solves at ns = 49
@pytest.mark.skipif(_XCOBRA is None, reason="xcobravmec not on PATH")
def test_ballooning_matches_cobravmec(tmp_path):
    """Live COBRAVMEC on the Solovev wout: it reproduces the frozen rates, and vmex agrees.

    The vmex --stability figure plots the array compared here.
    """
    eq, line = _solovev_cobra_case()
    wout_path = Path(vj.write_wout(str(tmp_path / "wout_sol.nc"), eq.wout))
    grate = _cobra_growth_rates(wout_path, list(_SOLOVEV_ROWS), k_w=4, alpha_deg=60.0)
    np.testing.assert_allclose(grate, _SOLOVEV_COBRA, rtol=1e-6)
    expected = _cobra_to_lambda(eq, grate)
    assert np.all(expected > 0.0)                          # the deck is unstable
    lam = np.asarray(stab.ballooning_lambda(eq.state, eq.runtime, **line)).ravel()
    np.testing.assert_allclose(lam[1:], expected[1:], rtol=3e-3)
    np.testing.assert_allclose(lam[0], expected[0], rtol=6e-2)

    from vmex.core.ballooning_run import run_ballooning

    grid = {key: line[key] for key in ("npoints", "nturns", "radial_order")}
    out = run_ballooning(eq.state, eq.runtime, tmp_path / "sol_ballooning",
                         surfaces=[j / 48 for j in _SOLOVEV_ROWS], alphas=line["alphas"],
                         emit=lambda *a: None, **grid)
    np.testing.assert_allclose(out["lambda_max"], lam, rtol=1e-12)


@pytest.mark.full  # DSHAPE to ns = 201 and the NFP 4 QI at ns = 51
def test_ballooning_matches_frozen_cobravmec_on_the_stability_decks():
    """The two ``vmex --stability`` decks against COBRAVMEC on a matched domain.

    COBRAVMEC ran on vmex wouts of ``input.DSHAPE_iota_axis_098`` (ns = 201,
    ``k_w`` = 4) and ``input.nfp4_QI_finite_beta`` (ns = 51, ``k_w`` = 16),
    ``zeta_k`` = 0; vmex uses COBRA's domain, ``(2 k_w - 1)/(2 nfp)`` turns,
    and its three-point radial difference.  The DSHAPE rows are the unstable
    band (s = 0.2) and the stable core (s = 0.5); on the QI the alpha = 0
    line crosses marginal between s = 0.24 and 0.30 in both codes, and
    s = 0.74 is the peak of the alpha = 90 deg line.
    """
    cases = {
        "input.DSHAPE_iota_axis_098": (4, 701, {(40, 90.0): (6.97844e-2, 2e-2), (100, 90.0): (-2.23906e-1, 3e-3)}),
        "input.nfp4_QI_finite_beta": (16, 775, {(12, 0.0): (-3.71954e-2, None), (15, 0.0): (4.02432e-2, None),
                                                (37, 90.0): (3.88122e-1, 1e-2)}),
    }
    for deck, (k_w, npoints, rows) in cases.items():
        eq = opt.solve_equilibrium(VmecInput.from_file(DATA_DIR / deck), verbose=False)
        assert eq.result.converged
        nturns = (2 * k_w - 1) / (2 * int(eq.wout.nfp))
        for (row, alpha), (grate, rtol) in rows.items():
            lam = float(stab.ballooning_lambda(eq.state, eq.runtime, s_indices=[row], alphas=[np.deg2rad(alpha)],
                                               npoints=npoints, nturns=nturns, radial_order=2)[0, 0, 0])
            expected = float(_cobra_to_lambda(eq, [grate])[0])
            assert np.sign(lam) == np.sign(expected), (deck, row, alpha)
            if rtol is not None:
                assert lam == pytest.approx(expected, rel=rtol), (deck, row, alpha)


@pytest.mark.full  # one ns = 71 finite-beta solve
def test_ballooning_matches_frozen_cobravmec_on_3d_qa_seed():
    """Three-dimensional anchor: the ballooning example's seed against COBRAVMEC.

    ``input.nfp2_QA_finite_beta`` at ns = 71.  COBRAVMEC (STELLOPT build) on
    the vmex wout, ``k_w`` = 8, ``zeta_k`` = 0, returned the signed growth
    rates below on 2026-10-15 (``k_w`` = 4 agrees to 3e-4 on the alpha = 0
    rows, so its domain is converged); the conversion of
    :func:`_cobra_to_lambda` (factor 3.2030e-2 on this wout)
    turns them into lambda.  COBRA differentiates radially with three-point
    differences, so the parity runs at ``radial_order=2`` and agrees within
    1.7 %.  The default fourth-order stencil reads 2-6 % higher, and that is
    the more accurate number: extrapolating the three-point result from
    stencils hs and 2 hs to hs -> 0 reproduces it to 0.3 %.  Frozen here so
    the gate runs without the binary.
    """
    inp = dataclasses.replace(
        VmecInput.from_file(DATA_DIR / "input.nfp2_QA_finite_beta"),
        ns_array=np.array([71]), ftol_array=np.array([1e-14]),
        niter_array=np.array([20000]))
    eq = opt.solve_equilibrium(inp, verbose=False)
    assert eq.result.converged
    cobra = {(59, 0.0): 0.406020, (63, 0.0): 0.623218, (66, 0.0): 0.526767,
             (59, 45.0): 0.108173}
    for (row, alpha), grate in cobra.items():
        line = dict(s_indices=[row], alphas=[np.deg2rad(alpha)], npoints=1281, nturns=5.0)
        second = float(stab.ballooning_lambda(eq.state, eq.runtime, radial_order=2, **line)[0, 0, 0])
        fourth = float(stab.ballooning_lambda(eq.state, eq.runtime, **line)[0, 0, 0])
        assert second == pytest.approx(_cobra_to_lambda(eq, [grate])[0], rel=2e-2)
        assert 1.0 < fourth / second < 1.07
    # alpha = pi/2 on row 59 is stable in both (COBRAVMEC: -3.6e-2).
    assert float(stab.ballooning_lambda(
        eq.state, eq.runtime, s_indices=[59], alphas=[0.5 * np.pi])[0, 0, 0]) < 0.0


def test_ballooning_numerics_converge_faster(highbeta_eq):
    """Richardson in the field-line step and exact-s radial evaluation.

    The three-point eigenvalue error is O(h^2) and the extrapolation from a
    grid and its every-other-point subgrid is O(h^4) (COBRA does the same,
    Sanchez et al. 2000): on this deck the raw error falls 4.0x per halving
    and the extrapolated one 16x, so at 321 points it is 50x smaller.
    A surface given by ``s`` equals the same surface given by its index.
    """
    state, rt = highbeta_eq.state, highbeta_eq.runtime
    line = dict(s_indices=[6], alphas=[0.0], nturns=3.0)
    ref = float(stab.ballooning_lambda(state, rt, npoints=1281, **line)[0, 0, 0])
    rich = float(stab.ballooning_lambda(state, rt, npoints=161, **line)[0, 0, 0])
    fine = float(stab.ballooning_lambda(state, rt, npoints=321, **line)[0, 0, 0])
    raw = float(stab.ballooning_lambda(state, rt, npoints=321, richardson=False, **line)[0, 0, 0])
    assert abs(fine - ref) < 0.1 * abs(raw - ref)
    assert abs(rich - ref) > 8.0 * abs(fine - ref)
    ns = int(rt.setup.s_full.shape[0])
    by_s = stab.ballooning_lambda(state, rt, surfaces=[6 / (ns - 1)], alphas=[0.0],
                                  npoints=161, nturns=3.0)
    assert float(by_s[0, 0, 0]) == pytest.approx(rich, rel=1e-10)
    rows = stab.ballooning_residual(state, rt, threshold=0.5 * rich, **line, npoints=161)
    assert float(rows[0]) == pytest.approx(0.5 * rich, rel=1e-10)
    with pytest.raises(ValueError, match="odd"):
        stab.ballooning_lambda(state, rt, npoints=160, **line)


@pytest.mark.parametrize('n', [2, 4, 31])
def test_selected_tridiagonal_value_and_nonuniform_derivatives(n):
    """Independent dense HF oracle includes both coefficient directions."""
    rng = np.random.default_rng(927+n)
    d, e = jnp.asarray(rng.normal(size=n)), jnp.asarray(rng.normal(size=n-1))
    dd, de = jnp.asarray(rng.normal(size=n)), jnp.asarray(rng.normal(size=n-1))
    values, vectors = np.linalg.eigh(np.diag(d)+np.diag(e,1)+np.diag(e,-1))
    u = vectors[:, -1]
    expected = np.sum(u*u*dd)+2*np.sum(u[:-1]*u[1:]*de)
    fun = stab._selected_tridiagonal_value
    value, tangent = jax.jit(lambda d,e: jax.jvp(fun,(d,e),(dd,de)))(d,e)
    np.testing.assert_allclose(value, values[-1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tangent, expected, rtol=1e-10, atol=1e-12)
    grad_d, grad_e = jax.jit(jax.grad(fun,argnums=(0,1)))(d,e)
    np.testing.assert_allclose(grad_d, u*u, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(grad_e, 2*u[:-1]*u[1:], rtol=1e-10, atol=1e-12)
    for step in [1e-3, 1e-4, 1e-5]:
        fd = (fun(d+step*dd,e+step*de)-fun(d-step*dd,e-step*de))/(2*step)
        np.testing.assert_allclose(fd,expected,rtol=1e-5,atol=1e-7)


def test_selected_ballooning_stencil_batch_and_limits():
    """Exact constant-coefficient sine spectrum, batch and scaling contracts."""
    h = .125
    g=jnp.ones((2,33))*jnp.array([.7,1.3])[:,None]
    f=jnp.ones_like(g)*1.1
    c=jnp.zeros_like(g)
    exact=-4*g[:,0]/f[:,0]/h**2*jnp.sin(jnp.pi/64)**2
    selected = stab._max_eigenvalue_tridiag
    actual=jax.jit(selected)(g,c,f,h)
    np.testing.assert_allclose(actual,exact,rtol=1e-11)
    np.testing.assert_allclose(selected(7*g,7*c,7*f,h),actual,rtol=1e-11)
    np.testing.assert_allclose(jax.vmap(selected,in_axes=(0,0,0,None))(g,c,f,h),actual,rtol=1e-11)


def test_selected_reducible_and_cluster_derivative_status():
    """A repeated maximum takes the mean derivative of its tied roots, as jnp.max does for tied lines."""
    fun=stab._selected_tridiagonal_value
    d=jnp.array([1.,3.,2.,3.]);e=jnp.zeros(3)
    np.testing.assert_allclose(fun(d,e),3.,atol=1e-13)
    np.testing.assert_allclose(jax.jvp(fun,(d,e),(jnp.arange(4.),jnp.ones(3)))[1],2.,rtol=1e-12)
    np.testing.assert_allclose(jax.grad(fun)(d,e),[0.,.5,0.,.5],atol=1e-12)
    d=jnp.array([1.,3.,2.,2.5])
    np.testing.assert_allclose(jax.grad(fun)(d,e),[0.,1.,0.,0.],atol=1e-11)


@pytest.mark.parametrize("scale", [1e-150, 1., 1e150])
def test_selected_extreme_scale_and_negative_off_diagonal(scale):
    d=jnp.array([1.,2.,3.,4.])*scale
    e=jnp.array([-.2,-.3,-.4])*scale
    dd=jnp.array([.2,-.7,.1,.5])*scale
    value,tangent=jax.jvp(stab._selected_tridiagonal_value,(d,e),(dd,jnp.zeros_like(e)))
    w,u=np.linalg.eigh(np.diag(d/scale)+np.diag(e/scale,1)+np.diag(e/scale,-1))
    np.testing.assert_allclose(value/scale,w[-1],rtol=1e-12)
    np.testing.assert_allclose(tangent/scale,np.sum(u[:,-1]**2*dd/scale),rtol=1e-10)


def test_selected_resolved_and_unresolved_small_gap():
    """Diagonal matrices have exact vectors (zero residual), so a 1e-8 gap resolves; below 64 eps is a tie.

    With roundoff-level residuals the resolution width is near 1e-8 of the
    largest entry instead, as the two-well test shows.
    """
    e=jnp.zeros(3)
    for gap,expected in [(1e-8,3.),(1e-15,2.5)]:
        d=jnp.array([1.,2.,3.,3.+gap])
        tangent=jax.jvp(stab._selected_tridiagonal_value,(d,e),(jnp.arange(4.),e))[1]
        np.testing.assert_allclose(tangent,expected,rtol=1e-10)


def test_selected_rejects_nested_derivatives():
    d=jnp.array([1.,2.,3.,4.]);e=jnp.array([.2,.3,.4])
    with pytest.raises(NotImplementedError,match="first derivatives"):
        jax.hessian(lambda d:stab._selected_tridiagonal_value(d,e))(d)


def _clarke_interval(d, e, dd, de, width):
    """Range of the projected tangent over the eigenvectors within ``width`` of the top."""
    a=np.diag(d)+np.diag(e,1)+np.diag(e,-1)
    da=np.diag(dd)+np.diag(de,1)+np.diag(de,-1)
    w,v=np.linalg.eigh(a)
    u=v[:,w>=w[-1]-width]
    mu=np.linalg.eigvalsh(u.T@da@u)
    return mu[0],mu[-1]


@pytest.mark.parametrize('n', [4, 32, 128])
@pytest.mark.parametrize('coupling_eps', [0., .25, 1., 4.])
def test_selected_near_threshold_gap_qualifies_vector(n, coupling_eps):
    """Below the resolution of the vector the derivative lies in the Clarke interval of the cluster."""
    eps=np.finfo(float).eps
    d=np.ones(n);d[-1]+=260*eps
    e=np.zeros(n-1);e[-1]=coupling_eps*eps
    de=np.zeros(n-1);de[-1]=1.
    value,tangent=jax.jit(lambda d,e:jax.jvp(
        stab._selected_tridiagonal_value,(d,e),
        (jnp.zeros_like(d),jnp.asarray(de))))(jnp.asarray(d),jnp.asarray(e))
    np.testing.assert_allclose(value,1.+260*eps,atol=8*eps,rtol=0.)
    # Four or more tied roots fill the Ritz block: NaN, never a start-dependent value.
    assert np.isfinite(tangent) == (n == 4)
    if np.isfinite(tangent):
        lo,hi=_clarke_interval(d,e,np.zeros(n),de,1e-6)
        assert lo-1e-12 <= float(tangent) <= hi+1e-12


def test_selected_two_well_cluster_is_finite_in_reverse_mode():
    """Two wells split only by tunnelling: the stable-line case that made gradients NaN.

    Each well is the ballooning stencil of a localized drive; the coupling
    between them is exponentially small, so the top two roots differ by far
    less than the vector resolution.  The derivative is the cluster mean,
    inside the Clarke interval, and a maximum taken with a dominant line
    keeps the dominant line's exact gradient (zero on the tied line).
    """
    n,h=201,.05
    x=np.linspace(-5,5,n)

    def well(centre):
        return np.exp(-((x-centre)/.5)**2)
    c=100*(well(-3)+well(3))
    g=np.ones(n)   # f = 1, so the stencil is already symmetric
    gh=.5*(g[1:]+g[:-1])/h**2
    d=(c[1:-1]-gh[1:]-gh[:-1]);e=gh[1:-1]
    w=np.linalg.eigvalsh(np.diag(d)+np.diag(e,1)+np.diag(e,-1))
    assert w[-1]-w[-2] < 1e-12*abs(w[-1]) and w[-2]-w[-3] > 1e-2
    rng=np.random.default_rng(5)
    dd,de=rng.normal(size=d.size),rng.normal(size=e.size)
    tangent=jax.jvp(stab._selected_tridiagonal_value,(jnp.asarray(d),jnp.asarray(e)),
                    (jnp.asarray(dd),jnp.asarray(de)))[1]
    lo,hi=_clarke_interval(d,e,dd,de,1e-9*abs(w[-1]))
    assert lo-1e-9 <= float(tangent) <= hi+1e-9
    dominant=150*well(0)[1:-1]-gh[1:]-gh[:-1]   # one deeper well: an isolated top root
    def top(dc,ec,dt,et):
        return jnp.maximum(stab._selected_tridiagonal_value(dc,ec),stab._selected_tridiagonal_value(dt,et))
    grads=jax.grad(top,argnums=(0,1,2,3))(*(jnp.asarray(a) for a in (d,e,dominant,e)))
    assert all(bool(jnp.all(jnp.isfinite(gr))) for gr in grads)
    np.testing.assert_array_equal(grads[0],0.)
    _,v=np.linalg.eigh(np.diag(dominant)+np.diag(e,1)+np.diag(e,-1))
    np.testing.assert_allclose(grads[2],v[:,-1]**2,atol=1e-10)


def test_line_without_a_derivative_does_not_spoil_the_others():
    """Four tied roots have a NaN derivative; it must not reach an objective that doesn't depend on that line."""
    tied, e = jnp.array([1., 1., 1., 1., 0.]), jnp.zeros(4)
    single = jnp.array([1., 3., 2., 0., 1.])   # a larger, isolated root
    lines = jax.vmap(stab._selected_tridiagonal_value)
    assert np.isnan(jax.grad(stab._selected_tridiagonal_value)(tied, e)).all()

    def largest(d):
        return jnp.max(lines(d, jnp.stack([e, e])))
    for grad in (jax.grad(largest), jax.jit(jax.grad(largest))):
        np.testing.assert_allclose(grad(jnp.stack([tied, single])), [np.zeros(5), [0., 1., 0., 0., 0.]], atol=1e-12)
    # an objective that does use the line still reports it
    assert np.isnan(jax.grad(lambda d: jnp.sum(lines(d, jnp.stack([e, e]))))(jnp.stack([tied, single]))[0]).all()


@pytest.mark.parametrize("grad", [jax.grad, jax.jacfwd])
def test_growth_rate_ignores_only_lines_without_weight(monkeypatch, grad):
    tied, single, e = jnp.array([1., 1., 1., 1., 0.]), jnp.array([1., 3., 2., 0., 1.]), jnp.zeros(4)
    monkeypatch.setattr(stab, "ballooning_lambda", lambda scale, rt: jax.vmap(stab._selected_tridiagonal_value)(
        scale * jnp.stack([tied, single]), jnp.stack([e, e])))
    np.testing.assert_allclose(grad(lambda scale: stab.ballooning_growth_rate(scale, None))(1.0), 3., rtol=1e-12)
    soft = lambda scale, t: stab.ballooning_growth_rate(scale, None, reduction="softmax", temperature=t)  # noqa: E731
    np.testing.assert_allclose(soft(1.0, 0.01), 3., rtol=1e-14)
    np.testing.assert_allclose(grad(soft)(1.0, 0.01), 3., rtol=1e-12)
    np.testing.assert_allclose(soft(1.0, 1.0), np.log(np.e + np.e**3), rtol=1e-14)
    assert np.isnan(grad(soft)(1.0, 1.0))   # the tied line has weight 0.12


@pytest.mark.parametrize("jacobian", [jax.jacrev, jax.jacfwd])
def test_clipped_line_without_a_derivative_leaves_the_rows_finite(monkeypatch, jacobian):
    """A stable line is clipped to zero, so its NaN derivative must not enter the residual rows."""
    tied, single, e = jnp.array([1., 1., 1., 1., 0.]), jnp.array([1., 3., 2., 0., 1.]), jnp.zeros(4)
    monkeypatch.setattr(stab, "ballooning_lambda", lambda scale, rt: jax.vmap(stab._selected_tridiagonal_value)(
        scale * jnp.stack([tied, single]), jnp.stack([e, e])))
    rows = lambda scale: stab.ballooning_residual(scale, None, threshold=2.0, worst_weight=2.0)  # noqa: E731
    np.testing.assert_allclose(rows(1.0), [0., 1., 2.], atol=1e-12)
    np.testing.assert_allclose(jacobian(rows)(1.0), [0., 3., 6.], atol=1e-12)
    # not clipped: the line's own row has no derivative, the worst-line row does
    rows = lambda scale: stab.ballooning_residual(scale, None, threshold=0.5, worst_weight=2.0)  # noqa: E731
    np.testing.assert_allclose(jacobian(rows)(1.0), [np.nan, 3., 6.], atol=1e-12)


def test_rule_for_unknown_derivatives():
    """NaN marks an unknown derivative, but a zero tangent or cotangent stays zero, also under jit and vmap."""
    f = stab._nan_unless_p.bind
    good, x = jnp.array([True, True, False, False]), jnp.array([2., 0., 3., 0.])
    expected = [2., 0., np.nan, 0.]
    rows = lambda x: jax.vmap(f)(good, x)  # noqa: E731
    transposed = lambda ct: jax.linear_transpose(rows, x)(ct)[0]  # noqa: E731
    for call in (lambda x: f(good, x), rows, transposed):
        np.testing.assert_array_equal(call(x), expected)
        np.testing.assert_array_equal(jax.jit(call)(x), expected)
    # one flag for a batch of tangents, and a batch along the last axis
    np.testing.assert_array_equal(jax.vmap(f, (None, 0))(jnp.array(False), x), [np.nan, 0., np.nan, 0.])
    np.testing.assert_array_equal(jax.vmap(f, (None, 1))(good[1:3], jnp.array([[1., 2.], [0., 4.]])), [[1., 0.], [2., np.nan]])


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit])
def test_forward_and_reverse_derivatives_of_lines_agree(wrap):
    """``<w, J v>`` equals ``<J^T w, v>`` over a batch of lines, with and without one that has no derivative."""
    rng = np.random.default_rng(3)
    d, e = jnp.asarray(rng.normal(size=(3, 6))), jnp.asarray(rng.normal(size=(3, 5)))
    dd, de, w = jnp.asarray(rng.normal(size=(3, 6))), jnp.asarray(rng.normal(size=(3, 5))), jnp.asarray(rng.normal(size=3))
    lines = jax.vmap(stab._selected_tridiagonal_value)

    def both(d, e, dd, de, w):
        forward = jnp.vdot(w, jax.jvp(lines, (d, e), (dd, de))[1])
        gd, ge = jax.vjp(lines, d, e)[1](w)
        return forward, jnp.vdot(gd, dd) + jnp.vdot(ge, de)
    forward, reverse = wrap(both)(d, e, dd, de, w)
    np.testing.assert_allclose(forward, reverse, rtol=1e-12)
    d, e = d.at[1].set(jnp.array([1., 1., 1., 1., 0., 0.])), e.at[1].set(0.)
    assert np.isnan(wrap(both)(d, e, dd, de, w)).all()
    # neither moved nor weighted: finite, and still equal
    forward, reverse = wrap(both)(d, e, dd.at[1].set(0.), de.at[1].set(0.), w.at[1].set(0.))
    np.testing.assert_allclose(forward, reverse, rtol=1e-12)


def test_softmax_value_keeps_the_small_weights(monkeypatch):
    """Weights below machine epsilon are left out of the derivative only; together they still count in the value."""
    lam = jnp.array([0.] + 239 * [-37.])
    monkeypatch.setattr(stab, "ballooning_lambda", lambda scale, rt: scale * lam)
    soft = lambda scale: stab.ballooning_growth_rate(scale, None, reduction="softmax", temperature=1.0)  # noqa: E731
    assert soft(1.0) == jax.scipy.special.logsumexp(lam) > 1e-14
    assert jax.grad(soft)(1.0) == 0.


@pytest.mark.parametrize("position", [0, 1, 2])
def test_nan_growth_rate_is_not_taken_for_a_stable_line(monkeypatch, position):
    """A NaN growth rate, from a failed equilibrium for example, has to reach every objective."""
    lam = jnp.array([-1.0, 0.5, 0.2]).at[position].set(jnp.nan)
    monkeypatch.setattr(stab, "ballooning_lambda", lambda state, rt: lam)
    assert jnp.argmax(lam) == position
    rows = stab.ballooning_residual(None, None, worst_weight=2.0)
    np.testing.assert_array_equal(np.isnan(rows), [*(np.arange(3) == position), True])
    for reduction in ("max", "softmax"):
        assert np.isnan(stab.ballooning_growth_rate(None, None, reduction=reduction))


@pytest.mark.full  # ns = 21 stellarator solve, adjoint and four re-solves per case
@pytest.mark.parametrize("lines", [
    pytest.param({}, id="default"),
    pytest.param(dict(radial_order="spline", surfaces=(0.375, 0.625, 0.875)), id="spline-midpoints"),
])
def test_ballooning_gradient_through_the_equilibrium_matches_finite_differences(lines):
    """d(sum of squared ballooning residuals)/d(RBC(0,1), pres_scale) through the solve.

    Compare the defaults and splines midway between full-mesh nodes on a
    reduced finite-beta QA stellarator. Several of its stable
    lines carry a near-degenerate top pair, which is where a NaN vector
    derivative used to stop the adjoint solve.
    """
    from vmex.core import implicit as im

    inp = VmecInput.from_file(DATA_DIR / "input.nfp2_QA_finite_beta")
    inp = dataclasses.replace(inp, ns_array=np.array([21]), ftol_array=np.array([1e-14]),
                              niter_array=np.array([6000]))
    inp = inp.change_resolution(mpol=4, ntor=3, ntheta=14, nzeta=12)
    cfg = im.make_config(inp, ftol=1e-14, max_iterations=6000)

    def objective(p):
        r = stab.ballooning_residual(im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg), **lines)
        return jnp.sum(r * r)

    p0 = im.params_from_input(inp)
    grad = jax.grad(objective)(p0)
    rbc = np.array(p0.rbc, dtype=float)
    index = (int(inp.ntor), 1)
    assert abs(float(grad.rbc[index])) > 0 and abs(float(grad.pres_scale)) > 0
    step = 1e-4 * abs(rbc[index])
    shifted = []
    for sign in (1.0, -1.0):
        trial = rbc.copy()
        trial[index] += sign * step
        shifted.append(float(objective(dataclasses.replace(p0, rbc=jnp.asarray(trial)))))
    np.testing.assert_allclose(float(grad.rbc[index]), (shifted[0] - shifted[1]) / (2 * step), rtol=1e-5)
    step = 1e-4 * float(p0.pres_scale)
    shifted = [float(objective(dataclasses.replace(p0, pres_scale=p0.pres_scale + sign * step)))
               for sign in (1.0, -1.0)]
    np.testing.assert_allclose(float(grad.pres_scale), (shifted[0] - shifted[1]) / (2 * step), rtol=1e-5)


def test_lambda_tables_close_the_m0_axis_row_like_the_wout(finite_beta_3d_eq):
    """The live field-line tables carry the m = 0 lambda axis closure.

    A radial stencil that reaches the axis (``radial_order = 4`` at
    ``s_index = 2``, or any surface at small ``ns``) reads row 0 of the
    full-mesh lambda tables.  The live tables equal the tables rebuilt from
    the same state's wout on every row except the m = 1 axis entries, where
    the live table keeps the physical zero and the wout inverse keeps the
    ``wrout.f`` substitution ``f(1) = f(2)``.
    """
    from vmex.core.turbulence import _wout_ballooning_context

    eq = finite_beta_3d_eq
    live = np.asarray(stab._ballooning_context(eq.state, eq.runtime)["lmns"])
    from_wout = np.asarray(_wout_ballooning_context(eq.wout)["lmns"])
    m = np.asarray(eq.wout.xm, dtype=int)
    scale = np.abs(from_wout).max()
    np.testing.assert_allclose(live[1:], from_wout[1:], rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(live[0, m != 1], from_wout[0, m != 1], rtol=0, atol=1e-12 * scale)
    assert np.abs(from_wout[0, m == 0]).max() > 0.1 * scale  # the closure is exercised


@pytest.mark.parametrize("fixture", ["finite_beta_3d_eq", "lasym_finite_beta_eq"])
def test_ballooning_spline_uses_wout_half_mesh(request, fixture):
    eq = request.getfixturevalue(fixture)
    ctx = stab._ballooning_context(eq.state, eq.runtime)
    ns = int(ctx["ns"])
    for i in (1, ns // 2, ns - 1):
        s = (i - 0.5) / (ns - 1)
        tabs = stab._surface_tables(ctx, None, s=s, order="spline")
        np.testing.assert_allclose(tabs["ltab"][0], eq.wout.lmns[i], atol=1e-12)
        if ctx["lasym"]:
            np.testing.assert_allclose(tabs["ltab_cos"][0], eq.wout.lmnc[i], atol=1e-12)


def test_ballooning_spline_crosses_stencil_switches(finite_beta_3d_eq):
    eq = finite_beta_3d_eq
    ctx = stab._ballooning_context(eq.state, eq.runtime)
    # Both the geometry and the staggered profile stencils change at these cuts.
    cuts = (np.array([2.5, 3.0]) / (int(ctx["ns"]) - 1))[:, None]
    surfaces = (cuts + [-1e-10, 1e-10]).ravel()
    line = dict(alphas=[0.0], radial_order="spline", richardson=False, **FAST)
    values = stab.ballooning_lambda(eq.state, eq.runtime, surfaces=surfaces, **line)
    np.testing.assert_allclose(values[::2], values[1::2], rtol=1e-6, atol=1e-8)
    _, _, lam = stab.ballooning_eigenfunction(eq.state, eq.runtime, surface=surfaces[0],
                                              radial_order="spline", **FAST)
    np.testing.assert_allclose(lam, values[0, 0, 0], atol=1e-10)

    def objective(scale):
        scaled = dataclasses.replace(eq.state, **{name: scale * getattr(eq.state, name)})
        return stab.ballooning_lambda(scaled, eq.runtime, surfaces=[surfaces[0]], **line).sum()

    h = 1e-5
    for name in ("L_sin", "Z_sin"):
        fd = (objective(1 + h) - objective(1 - h)) / (2 * h)
        assert abs(fd) > 1e-8
        np.testing.assert_allclose(jax.grad(objective)(1.0), fd, rtol=1e-4, atol=1e-8)


def test_ballooning_spline_needs_four_half_mesh_samples():
    with pytest.raises(ValueError, match="needs ns >= 5"):
        stab._surface_coefficients({"ns": 4}, 0.5, jnp.zeros(1), jnp.zeros(1), 81, 3., "spline")


def test_ballooning_geometry_spline_curvature_at_knots_and_ends():
    # R = rho^4 has R_ss / 2 = 1, including between the axis and the first
    # mesh point. Cubic interpolation in rho fails even at interior knots.
    nodes = np.linspace(0., 1., 9)
    ctx = dict(ns=9, aphi=(1.,), m=jnp.array([0.]), rmnc=jnp.asarray(nodes[:, None] ** 2))
    for s in (0.001, 0.25 - 1e-6, 0.25, 0.25 + 1e-6, 0.999):
        tab = stab._spline_geometry(ctx, [("rtab", "rmnc")], s)["rtab"]
        np.testing.assert_allclose(tab[:, 0], [s**2, 2*s, 1.], atol=1e-10)
