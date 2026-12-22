"""Validation gates for the traceable omnigenity/QI objective (R26h.h2).

- **Transform parity**: the traceable Boozer ``|B|`` spectrum
  (:func:`vmex.core.omnigenity.boozer_spectrum_state`) matches the host
  booz_xform_jax route (:func:`vmex.core.qi.boozer_modes_from_wout`)
  mode-by-mode on a converged 3D deck.
- **Physics**: the residual is exactly zero on an analytic QI (pure-QP)
  ``|B|`` and large on a QA-like ``|B|``; on solved decks the bundled QI
  configuration (``input.nfp1_QI``) scores far below a circular tokamak.
- **Consistency**: the deck ordering agrees with the wout-engine QI total
  (:func:`vmex.core.qi.quasi_isodynamic_residual_from_wout`).
- **Differentiability**: ``jax.grad`` w.r.t. the state is finite and nonzero,
  and the residual composes through ``least_squares(..., jac="implicit")``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from vmex.core import omnigenity as omn
from vmex.core import optimize as opt
from vmex.core.input import VmecInput

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
SURFACES = (0.25, 0.5, 0.75)
FAST = dict(mboz=10, nboz=10, nphi=61, nalpha=13, n_levels=8)


@pytest.fixture(scope="module")
def qi_eq():
    """Converged bundled QI configuration (nfp=1, mpol=ntor=6)."""
    eq = opt.solve_equilibrium(VmecInput.from_file(DATA_DIR / "input.nfp1_QI"))
    assert eq.result.converged
    return eq


@pytest.fixture(scope="module")
def qa_eq():
    """Landreman-Paul QA (low res): quasi-axisymmetric, i.e. not QI."""
    return opt.solve_equilibrium(
        VmecInput.from_file(DATA_DIR / "input.LandremanPaul2021_QA_lowres"))


@pytest.fixture(scope="module")
def lasym_eq():
    """Small genuinely 3-D LASYM equilibrium for spectrum/derivative gates."""
    inp = VmecInput.from_file(DATA_DIR / "input.basic_non_stellsym_simsopt")
    inp = dataclasses.replace(
        inp, ns_array=np.array([11]), ftol_array=np.array([1e-12]),
        niter_array=np.array([4000]))
    eq = opt.solve_equilibrium(inp)
    assert eq.result.converged
    return eq


# ---------------------------------------------------------------------------
# Traceable Boozer transform parity vs booz_xform_jax
# ---------------------------------------------------------------------------


def test_traced_rows_follow_wout_flux_and_its_tangent():
    from vmex.core.postprocess import normalized_flux_nodes

    x = jnp.linspace(0., 1., 35)
    mid = (x[1:] + x[:-1])/2
    targets = jnp.array([.75, .25, .5, .25])

    def select(a):
        setup = SimpleNamespace(phips=jnp.r_[0., -(1 + 2*a*mid)], phipf=-(1 + 2*a*x))
        return omn._nearest_half_mesh_rows(setup, targets)

    selected, rows, edge = jax.jit(select)(1.)
    np.testing.assert_array_equal(rows, [28, 13, 22, 13])
    _, half = normalized_flux_nodes(-(x+x**2), -(1+2*x))
    np.testing.assert_allclose(selected, half[rows-1], atol=1e-14, rtol=0)
    assert float(edge) == pytest.approx(-2.)
    tangent = jax.jit(jax.jacfwd(lambda a: select(a)[0]))(1.)
    np.testing.assert_allclose(tangent, (mid[rows-1]**2-mid[rows-1])/4, atol=1e-14)
    reverse = jax.grad(lambda a: select(a)[0].sum())(1.)
    np.testing.assert_allclose(reverse, tangent.sum(), atol=1e-14)
    step = 1e-5
    fd = (select(1. + step)[0] - select(1. - step)[0]) / (2 * step)
    np.testing.assert_allclose(tangent, fd, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="increasing flux"):
        select(-2.)
    assert np.isnan(jax.jit(select)(-2.)[2])


@pytest.mark.parametrize("sign", [-1, 1])
def test_traced_rows_match_cubic_wout_midpoint_sum(sign):
    from vmex.core.postprocess import normalized_flux_nodes, toroidal_flux_profile

    x = np.linspace(0., 1., 17)
    mid = (x[1:] + x[:-1]) / 2
    setup = SimpleNamespace(phips=np.r_[0., sign * (1 + 3 * mid**2)],
                            phipf=sign * (1 + 3 * x**2))
    phi = toroidal_flux_profile(phips=setup.phips, signgs=-1)
    _, half = normalized_flux_nodes(phi, -2 * np.pi * setup.phipf)
    targets = np.array([0., .25, .5, .75, 1.])
    expected = np.argmin(abs(targets[:, None] - half), axis=1)
    selected, rows, edge = omn._nearest_half_mesh_rows(setup, targets)
    np.testing.assert_array_equal(rows, expected + 1)
    assert abs(float(edge) - 2 * sign) > 1e-4
    np.testing.assert_allclose(selected * edge, -half[expected] * phi[-1] / (2 * np.pi),
                               rtol=0, atol=1e-14)


def test_uniform_flux_ties_survive_sequential_summation(monkeypatch):
    n = 200
    targets = np.arange(1, n) / n

    def rows(p, offset=0.):
        setup = SimpleNamespace(phips=p.at[0].set(0.), phipf=p + offset)
        return omn._nearest_half_mesh_rows(setup, targets)[1]

    p = jnp.full(n + 1, -6.297123)
    expected = np.arange(1, n)
    np.testing.assert_array_equal(rows(p), expected)
    np.testing.assert_array_equal(jax.jit(rows)(p), expected)
    # Exercise sequential rounding even on backends with a tree reduction.
    monkeypatch.setattr(jax.numpy, "cumsum", lambda a: jnp.asarray(np.cumsum(np.asarray(a))))
    np.testing.assert_array_equal(rows(p), expected)
    np.testing.assert_array_equal(rows(p, np.spacing(-6.297123)), expected)


def test_packed_rows_and_slope_guards_under_jit():
    from vmex.core.postprocess import normalized_flux_nodes

    x = np.linspace(0., 1., 101)
    mid = (x[1:] + x[:-1]) / 2
    phips = np.r_[0., 4 * mid**3]
    slope = 4 * x**3
    _, half = normalized_flux_nodes(np.cumsum(phips) / mid.size, slope)

    def select(d):
        setup = SimpleNamespace(phips=phips, phipf=d)
        return omn._nearest_half_mesh_rows(setup, half)

    evaluate = jax.jit(select)
    labels, rows, edge = evaluate(slope)
    np.testing.assert_array_equal(rows, np.arange(1, x.size))
    np.testing.assert_allclose(labels, half, rtol=1e-14, atol=0)
    assert np.isfinite(edge)
    for factor in (-1., 0.5, 2., 2*np.pi):
        with pytest.raises(ValueError):
            select(slope * factor)
        assert np.isnan(evaluate(slope * factor)[2])


def test_edge_packed_rows_with_indistinguishable_cells():
    x = np.linspace(0., 1., 101)
    mid = (x[1:] + x[:-1]) / 2
    phips = np.r_[0., 10 * (1 - mid)**9]
    targets = np.array([0.25, 0.5, 0.75])

    @jax.jit
    def select(d):
        return omn._nearest_half_mesh_rows(SimpleNamespace(phips=phips, phipf=d), targets)

    labels, rows, edge = select(10 * (1 - x)**9)
    exact = 1 - (1 - mid)**10
    expected = np.argmin(np.abs(exact[:, None] - targets), axis=0)
    np.testing.assert_array_equal(rows, expected + 1)
    np.testing.assert_allclose(labels, exact[expected], atol=5e-4)
    assert np.isfinite(edge)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_packed_prefix_roundoff_preserves_edge_but_rejects_reversed_increment(sign):
    x = np.linspace(0., 1., 401)
    mid = (x[:-1] + x[1:]) / 2
    phips = np.r_[0., sign * 10 * (1 - mid)**9]

    def select(p):
        setup = SimpleNamespace(phips=p, phipf=sign * 10 * (1 - x)**9)
        return omn._nearest_half_mesh_rows(setup, [0.5, 1.])

    compiled = jax.jit(select)
    for evaluate in (select, compiled):
        labels, rows, edge = evaluate(phips)
        assert np.isfinite(edge) and np.sign(edge) == sign
        assert labels[1] <= 1 and labels[1] == pytest.approx(1., abs=1e-14)
        assert rows[1] == mid.size
        assert rows[0] == 1 + np.argmin(np.abs(1 - (1 - mid)**10 - 0.5))

    phips[-1] = -sign * 1e-11
    assert np.isfinite(compiled(phips)[2])
    phips[-1] = -sign * 1e-5
    with pytest.raises(ValueError, match="increasing flux"):
        select(phips)
    assert np.isnan(compiled(phips)[2])


def test_nearly_uniform_ties_match_file_and_state():
    from vmex.core.postprocess import nearest_flux_rows, normalized_flux_nodes

    n = 198
    slopes = 1 + np.random.default_rng(123).normal(size=n+1) * 1e-12
    targets = np.arange(1, n) / n
    _, half = normalized_flux_nodes(np.r_[0., np.cumsum(slopes[1:])/n], slopes)
    setup = SimpleNamespace(phips=slopes, phipf=slopes)
    _, rows, _ = omn._nearest_half_mesh_rows(setup, targets)
    np.testing.assert_array_equal(rows, np.arange(1, n))
    np.testing.assert_array_equal(rows, 1 + nearest_flux_rows(half, targets))


def test_half_mesh_midpoint_tie_selects_lower_surface(monkeypatch):
    """Surface snapping is stable when decimal input lies at a midpoint."""
    setup = SimpleNamespace(lasym=False, s_full=np.linspace(0., 1., 31),
                            phips=np.ones(31), phipf=np.ones(31))
    selected, rows, _ = omn._nearest_half_mesh_rows(setup, [0.1])
    assert rows.tolist() == [3]
    assert selected[0] == pytest.approx(1.0 / 12.0)
    with pytest.raises(ValueError, match="surfaces must be non-empty"):
        omn._nearest_half_mesh_rows(setup, [])

    class TablesReached(RuntimeError):
        pass

    def stop_at_tables(_state, _runtime, selected_rows):
        assert np.asarray(selected_rows).tolist() == [3]
        raise TablesReached

    monkeypatch.setattr(omn, "_spectrum_tables", stop_at_tables)
    runtime = SimpleNamespace(
        setup=setup,
        resolution=SimpleNamespace(nfp=2),
    )
    with pytest.raises(TablesReached):
        omn.boozer_spectrum_state(object(), runtime, surfaces=[0.1])


@pytest.mark.full
def test_boozer_spectrum_matches_booz_xform(qi_eq):
    pytest.importorskip("booz_xform_jax")
    # 0.53 is not equidistant between half surfaces (0.5 is a snapping tie).
    trace = omn.boozer_spectrum_state(qi_eq.state, qi_eq.runtime, surfaces=[0.53],
                                  mboz=10, nboz=10, oversample=2)
    host = opt.boozer_modes_from_wout(qi_eq, surfaces=[0.53], mboz=10, nboz=10)
    assert float(trace["iota_b"][0]) == pytest.approx(float(host["iota_b"][0]), rel=1e-8)
    assert float(trace["s_b"][0]) == pytest.approx(float(host["s_b"][0]), abs=1e-12)
    from vmex.core.postprocess import normalized_flux_nodes
    _, half = normalized_flux_nodes(qi_eq.wout.phi, qi_eq.wout.phipf)
    row = 1 + int(np.argmin(abs(half - 0.53)))
    assert float(trace["psi_b"][0]) == pytest.approx(
        float(qi_eq.runtime.setup.psi_half[row]))
    assert float(trace["psi_edge"]) == pytest.approx(
        float(qi_eq.runtime.setup.psi_edge))
    assert float(trace["G_b"][0]) == pytest.approx(float(qi_eq.wout.bvco[row]), rel=1e-8)
    assert float(trace["I_b"][0]) == pytest.approx(float(qi_eq.wout.buco[row]), rel=1e-8)
    lookup = {(int(m), int(n)): float(v) for m, n, v in
              zip(host["xm_b"], host["xn_b"], np.asarray(host["bmnc_b"])[0])}
    bt = np.asarray(trace["bmnc_b"])[0]
    b00 = abs(lookup[(0, 0)])
    checked = 0
    for j, (m, n) in enumerate(zip(np.asarray(trace["xm_b"], dtype=int),
                                   np.asarray(trace["xn_b"], dtype=int))):
        bw = lookup.get((m, n))
        if bw is None:
            continue
        # Both routes now run the same booz_xform_jax kernel, so the only
        # difference left is the table construction (state-native half mesh
        # vs the wout file's finite-difference averages).  Measured floor on
        # this deck: 1.7e-6 * b00 absolute, 2.0e-5 relative on dominant
        # modes; the gates keep ~10x margin.
        assert abs(bt[j] - bw) < 2e-5 * b00, (m, n)
        if abs(bw) > 1e-2 * b00:  # dominant modes additionally match tightly
            assert bt[j] == pytest.approx(bw, rel=3e-4), (m, n)
        checked += 1
    assert checked >= 50  # the comparison actually covered the spectrum


@pytest.mark.full
def test_lasym_boozer_spectra_and_qi_derivative(lasym_eq):
    """LASYM cosine/sine spectra retain host parity and an FD-checked JVP."""
    host = opt.boozer_modes_from_wout(
        lasym_eq, surfaces=[0.53], mboz=6, nboz=6)
    # Matched quadrature: the host runs booz_xform on its own unrefined
    # 2*(2*mboz+1) x 2*(2*nboz+1) grid, so compare at oversample=1.  With the
    # full Nyquist projection in boozer_input_tables the two routes agree to a
    # measured 1.06e-5 (bmnc_b) / 1.03e-4 (bmns_b) relative L2; the tolerances
    # below keep ~10x margin.
    trace = omn.boozer_spectrum_state(
        lasym_eq.state, lasym_eq.runtime, surfaces=[0.53], mboz=6, nboz=6,
        oversample=1)
    for name, tolerance in (("bmnc_b", 1.1e-4), ("bmns_b", 1.1e-3)):
        actual, expected = np.asarray(trace[name]), np.asarray(host[name])
        error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        assert error < tolerance

    qi = omn.QIResidual(
        (0.3, 0.7), mboz=6, nboz=6, nphi=31, nalpha=7, n_levels=5)
    tangent = jax.tree.map(jnp.zeros_like, lasym_eq.state)
    tangent = dataclasses.replace(
        tangent, R_sin=tangent.R_sin.at[5, 1].set(1.0))
    # Keep the state fixed here to isolate the LASYM objective graph; the
    # implicit parameter map is independently boundary-FD checked.
    _, ad = jax.jvp(
        lambda state: qi.total_state(state, lasym_eq.runtime),
        (lasym_eq.state,), (tangent,))
    h = 1.0e-6
    plus = jax.tree.map(lambda value, direction: value + h * direction,
                        lasym_eq.state, tangent)
    minus = jax.tree.map(lambda value, direction: value - h * direction,
                         lasym_eq.state, tangent)
    fd = (qi.total_state(plus, lasym_eq.runtime)
          - qi.total_state(minus, lasym_eq.runtime)) / (2.0 * h)
    assert float(ad) == pytest.approx(float(fd), rel=2e-4, abs=1e-8)


# ---------------------------------------------------------------------------
# Physics: analytic limits + solved decks
# ---------------------------------------------------------------------------


def _analytic_residual(bmnc, modes, nfp, iota=0.412):
    xm = np.asarray([m for (m, _) in modes], dtype=float)
    xn = np.asarray([n for (_, n) in modes], dtype=float)
    return omn.omnigenity_residual(
        bmnc_b=np.asarray([bmnc], dtype=float), xm_b=xm, xn_b=xn,
        iota_b=[iota], nfp=nfp, nphi=61, nalpha=13, n_levels=8)


def test_residual_zero_on_analytic_qi_field():
    """B = 1 + 0.1 cos(nfp * zeta_B) is exactly omnigenous with M=0, N=1."""
    out = _analytic_residual([1.0, 0.1], [(0, 0), (0, 3)], nfp=3)
    assert float(out["total"]) < 1e-24

    # QA-like field on the same grid: contours close toroidally, not
    # poloidally -- the (M=0, N=1) omnigenity distance must be large.
    out_qa = _analytic_residual([1.0, 0.1], [(0, 0), (1, 0)], nfp=3)
    assert float(out_qa["total"]) > 1e-3


def test_qi_deck_far_below_circular_tokamak(qi_eq, circular_tokamak_eq):
    qi = omn.QIResidual(SURFACES, **FAST)
    total_qi = float(qi.total(qi_eq))
    total_tok = float(qi.total(circular_tokamak_eq))
    assert np.isfinite(total_qi) and np.isfinite(total_tok)
    assert total_tok > 1e-2                      # tokamak: badly non-QI
    assert total_qi < total_tok / 20.0           # QI deck: far below


@pytest.mark.full
def test_ordering_matches_wout_engine(qi_eq, circular_tokamak_eq, qa_eq):
    """Deck ordering agrees with the host booz_xform QI residual."""
    pytest.importorskip("booz_xform_jax")
    qi = omn.QIResidual(SURFACES, **FAST)
    eqs = {"qi": qi_eq, "tok": circular_tokamak_eq, "qa": qa_eq}
    mine = {k: float(qi.total(eq)) for k, eq in eqs.items()}
    wout = {k: float(opt.quasi_isodynamic_residual_from_wout(
        eq, surfaces=list(SURFACES))["total"]) for k, eq in eqs.items()}
    assert sorted(mine, key=mine.get) == sorted(wout, key=wout.get)
    assert min(mine, key=mine.get) == "qi"


# ---------------------------------------------------------------------------
# Differentiability + implicit-lane composability
# ---------------------------------------------------------------------------


def test_grad_wrt_state_is_finite_and_nonzero(qi_eq):
    """The state gradient the implicit-gradient lane composes with."""
    qi = omn.QIResidual(SURFACES, **FAST)
    grad = jax.grad(lambda st: qi.total_state(st, qi_eq.runtime))(qi_eq.state)
    leaves = jax.tree.leaves(grad)
    assert leaves
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)
    assert any(np.any(np.asarray(leaf) != 0.0) for leaf in leaves)
    r = np.asarray(qi.residuals_state(qi_eq.state, qi_eq.runtime))
    assert float(np.sum(r * r)) == pytest.approx(float(qi.total(qi_eq)), rel=1e-12)


def test_surface_chunked_boozer_matches_unchunked_value_and_gradient(qi_eq):
    """More than eight surfaces run in checkpointed blocks; results do not move."""
    surfaces = np.linspace(0.1, 0.9, 9)

    def total(st, rows):
        booz = omn.boozer_spectrum_state(st, qi_eq.runtime, surfaces=rows, mboz=6, nboz=6)
        return jnp.sum(booz["bmnc_b"] ** 2)

    def split(st):
        return total(st, surfaces[:5]) + total(st, surfaces[5:])

    chunked, unchunked = (jax.value_and_grad(f)(qi_eq.state) for f in (
        lambda st: total(st, surfaces), split))
    assert float(chunked[0]) == pytest.approx(float(unchunked[0]), rel=1e-13)
    for a, b in zip(jax.tree.leaves(chunked[1]), jax.tree.leaves(unchunked[1])):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11 * float(np.max(np.abs(b))))


@pytest.mark.full
def test_least_squares_implicit_composes():
    """Full QI boundary gradient is finite and agrees in both AD directions."""
    # Optimized nfp 2 QI deck (finite rotational transform): its fixed-point
    # anchor certifies at the default refine_tol, unlike a zero-iota seed.
    inp = VmecInput.from_file(DATA_DIR / "input.nfp2_QI")
    qi = omn.QIResidual((0.3, 0.7), mboz=8, nboz=8, nphi=41, nalpha=9, n_levels=6)
    problem = opt.VmecProblem.from_tuples(
        inp,
        [(qi, 0.0, 1.0), (opt.aspect_ratio, 6.0, 1.0)],
        max_mode=1,
    )
    value, gradient = problem.value_and_grad(problem.x0)
    residual, jacobian = problem.residual_and_jac(problem.x0)
    assert np.isfinite(value)
    assert np.all(np.isfinite(gradient))
    assert np.all(np.isfinite(jacobian))
    np.testing.assert_allclose(value, 0.5 * residual @ residual, rtol=1e-12)
    gradient_from_jacobian = jacobian.T @ residual
    relative_error = np.linalg.norm(gradient - gradient_from_jacobian) / max(
        np.linalg.norm(gradient_from_jacobian), 1.0
    )
    assert relative_error < 5e-3


def test_expanded_edge_polynomial_matches_file_under_jit():
    from numpy.polynomial import polynomial as poly
    from vmex.core.postprocess import normalized_flux_nodes

    x = np.linspace(0., 1., 101)
    mid = (x[:-1] + x[1:]) / 2
    d = -poly.polyder(poly.polypow([1., -1.], 20))
    p = np.r_[0., poly.polyval(mid, d)]
    slope = poly.polyval(x, d)
    assert np.min(p) < 0
    _, half = normalized_flux_nodes(np.cumsum(p) / mid.size, slope)
    targets = np.array([.25, .5, .75, 1.])
    select = jax.jit(lambda v: omn._nearest_half_mesh_rows(
        SimpleNamespace(phips=v, phipf=slope), targets))
    labels, rows, edge = select(p)
    expected = np.argmin(np.abs(half[:, None] - targets[:3]), axis=0)
    np.testing.assert_array_equal(rows, np.r_[expected + 1, mid.size])
    np.testing.assert_allclose(labels, half[rows - 1], atol=1e-14, rtol=0)
    assert np.isfinite(edge)
