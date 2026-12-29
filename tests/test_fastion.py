"""Boozer-form fast-ion proxies: adapter contract and the gradient through the implicit solve."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

# A module-level importorskip would leave this manifest-owned module with no
# collected tests; without neo-jax every test collects and skips instead.
try:
    from neo_jax.fastion import FastIonBudget
except ImportError:
    FastIonBudget = None
pytestmark = pytest.mark.skipif(
    FastIonBudget is None, reason='needs neo-jax with neo_jax.fastion (pip install "vmex[neoclassical]")')

from vmex.core import fastion  # noqa: E402
from vmex.core import implicit as im  # noqa: E402
from vmex.core import optimize as opt  # noqa: E402
from vmex.core.input import VmecInput  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
FAST = FastIonBudget and FastIonBudget(
    n_lines=8, n_transits=2, nodes_per_period=16, n_panel=16, n_level=24, n_well=24, n_dense=48)


@pytest.fixture(scope="module")
def li383():
    eq = opt.solve_equilibrium(VmecInput.from_file(DATA / "input.li383_low_res"))
    assert eq.result.converged
    return eq


def test_adapter_values_ordering_and_bounds(li383):
    """Tokamak: both proxies vanish; 3D: 0 <= Gamma_alpha <= f_trapped, Gamma_c > 0."""
    tok = opt.solve_equilibrium(VmecInput.from_file(DATA / "input.circular_tokamak"))
    out = fastion.fast_ion_from_state(tok.state, tok.runtime, (0.5,), budget=FAST)
    assert float(out["gamma_c"][0]) < 1e-6 and float(out["gamma_alpha"][0]) < 1e-6
    out = fastion.fast_ion_from_state(li383.state, li383.runtime, (0.4, 0.6), budget=FAST)
    assert np.all(np.asarray(out["gamma_c"]) > 1e-3)
    assert np.all(np.asarray(out["gamma_alpha"]) <= np.asarray(out["f_trapped"]) + 1e-9)


@pytest.mark.full  # several minutes and 5 to 7 GB at peak: too large for a shared PR runner
@pytest.mark.parametrize("proxy, tolerance", [("gamma_c", 0.01), ("gamma_alpha", 0.05)])
def test_gradient_through_the_solve_matches_converged_finite_differences(proxy, tolerance):
    """Reverse mode vs central differences of the re-solved value on nfp4_QH_warm_start (ns = 31, iota -1.05).

    Default budget, s = 0.48, ``rbc[ntor + 1, 1]``. With the legacy two-cut rule
    and step 3e-6, measured: Gamma_c AD 0.69424 against FD 0.69282
    (0.2 %); larger steps leave the local slope (0.7034 at 1e-5, 0.8333 at 3e-5) because the value has bumps of
    about 5e-4 relative over coefficient changes of 3e-5 (docs/explanation/confinement.rst).
    Gamma_alpha: AD -4.2691 against FD -4.3977 (2.9 %) and -4.9074 at 1e-5.
    """
    inp = VmecInput.from_file(DATA / "input.nfp4_QH_warm_start")
    params = im.params_from_input(inp, device=None)
    # On the all-extrema rule the 3e-6 secant spans a change in the local
    # slope. Keep the same error bounds and check the smaller neighbourhood.
    index = (int(inp.ntor) + 1, 1)
    step = 1e-7 if FastIonBudget().n_split is None else 3e-6

    def objective(p):
        sol = im.run(inp, p, ns=31, ftol=1e-14, max_iterations=20000, adjoint_tol=1e-13, device=None)
        return fastion.fast_ion_from_state(sol.state, sol.runtime, (0.5,), budget=FastIonBudget())[proxy][0]

    ad = float(np.asarray(jax.grad(objective)(params).rbc)[index])
    v = [float(objective(dataclasses.replace(params, rbc=jnp.asarray(params.rbc).at[index].add(s * step))))
         for s in (-1.0, 1.0)]
    assert abs(ad / ((v[1] - v[0]) / (2 * step)) - 1) < tolerance


def test_class_contract_and_validation(li383):
    term = fastion.GammaC([0.4, 0.6], weights=[1.0, 4.0], budget=FAST)
    rows = np.asarray(term(li383))
    assert rows.shape == (2,) and np.all(rows > 0)
    assert float(term.total(li383)) == pytest.approx(rows @ rows)
    assert fastion.GammaAlpha([0.5], budget=FAST).key == "gamma_alpha"
    with pytest.raises(ValueError, match="increasing"):
        fastion.GammaC([0.7, 0.3])
    with pytest.raises(ValueError, match="weights"):
        fastion.GammaC([0.3, 0.7], weights=[1.0])
    with pytest.raises(ValueError, match="strictly inside"):
        fastion._rows(np.linspace(0, 1, 10), [0.0])
    with pytest.raises(ValueError, match="strictly inside"):
        fastion._rows(np.linspace(0, 1, 10), [np.nan])
    with pytest.raises(ValueError, match="5 half-mesh rows"):
        fastion._rows((np.arange(4) + 0.5) / 4, [0.5])
    assert [int(r[2]) for r in fastion._rows((np.arange(30) + 0.5) / 30, [1e-3, 0.999])] == [2, 27]


def test_a_surface_halfway_between_two_rows_takes_the_lower_one_on_both_routes():
    """``s = k / (ns - 1)`` is halfway between rows ``k - 1`` and ``k``; rounding must not choose."""
    from vmex.core.postprocess import flux_nodes, normalized_flux_nodes

    expected = {(31, 0.5): 14, (31, 0.6): 17}  # rows at 0.4833 and 0.5833
    expected |= {(ns, k / (ns - 1)): min(max(k - 1, 2), ns - 4) for ns in range(11, 202) for k in range(1, ns - 1)}
    for (ns, s), row in expected.items():
        state = flux_nodes((1.0,), ns)[1]
        wout = normalized_flux_nodes(np.linspace(0.0, 1.0, ns), np.ones(ns))[1]
        assert [int(fastion._rows(half, [s])[0][2]) for half in (state, wout)] == [row, row], (ns, s)


def test_guards_reject_non_finite_data_and_lines_that_miss_the_surface(li383):
    """Concrete data only: non-finite tables, a NaN kernel result and iota ~ 0 raise instead of returning numbers.

    The nfp 2 seed (circular torus with 1e-5 helical terms, no current) has iota ~ 1e-10: each field line stays
    near one poloidal angle and its trapped fraction is 0.013 against 0.36 for the surface (Velasco eq. 24).
    """
    from neo_jax import booz_xform_to_boozerdata_jax

    from vmex.core.neoclassical import _half_mesh, _state_boozer

    s_half = _half_mesh(li383.runtime)
    rows = fastion._rows(s_half, [0.5])[0]
    booz = _state_boozer(li383.state, li383.runtime, s_half[rows], 12, 9)
    data = booz_xform_to_boozerdata_jax(booz, mode_first=False, mode_indices=np.arange(len(booz["ixm_b"])))
    with pytest.raises(ValueError, match="non-finite Boozer tables"):
        fastion._proxies(dataclasses.replace(data, bmnc=np.full(np.shape(data.bmnc), np.nan)), FAST, 0.5)
    with pytest.raises(ValueError, match="max_wells"):
        fastion._proxies(data, dataclasses.replace(FAST, max_wells=1), 0.5)
    # A 10% (m, n) = (0, 4 nfp) ripple puts about four wells in each field period, twice the default slots:
    # unsized slots are raised to the field, and the values are those of a budget sized by hand.
    bmnc = np.array(data.bmnc)
    bmnc[:, (np.asarray(data.ixm) == 0) & (np.asarray(data.ixn) == 4 * data.nfp)] = 0.1 * bmnc[:, :1]
    rippled = dataclasses.replace(data, bmnc=bmnc)
    np.testing.assert_allclose(fastion._proxies(rippled, FAST, 0.5),
                               fastion._proxies(rippled, dataclasses.replace(FAST, max_wells=64), 0.5), rtol=1e-12)
    seed = opt.solve_equilibrium(VmecInput.from_file(DATA / "input.nfp2_QA"))
    with pytest.raises(ValueError, match="do not sample the surface"):
        fastion.fast_ion_from_state(seed.state, seed.runtime, (0.5,), budget=FAST)


def test_first_gradient_of_gamma_alpha_warns_once_and_is_unchanged(monkeypatch):
    """Values and Gamma_c stay silent; forward and reverse mode warn, also under jit, once per process."""
    monkeypatch.setattr(fastion.GammaC, "compute_state",
                        lambda self, state, rt: {"gamma_c": state**2, "gamma_alpha": state**3})
    x = jnp.array([0.4, 0.6])
    alpha, gamma_c = (cls([0.4, 0.6], weights=[1.0, 4.0]) for cls in (fastion.GammaAlpha, fastion.GammaC))
    monkeypatch.setattr(fastion, "_gamma_alpha_gradient_warned", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(jax.jit(alpha.residuals_state)(x, None), [0.064, 2 * 0.216])
        jax.grad(gamma_c.total_state)(x, None)
    expected = np.array([6 * 0.4**5, 4 * 6 * 0.6**5])
    routes = (lambda: jax.grad(alpha.total_state)(x, None),
              lambda: jax.jit(jax.grad(alpha.total_state))(x, None),
              lambda: jax.grad(jax.jit(alpha.total_state))(x, None),
              lambda: 2 * alpha.residuals_state(x, None) @ jax.jacfwd(alpha.residuals_state)(x, None))
    for route in routes:
        monkeypatch.setattr(fastion, "_gamma_alpha_gradient_warned", False)
        with pytest.warns(RuntimeWarning, match="Gamma_alpha: no setting is known to resolve this gradient") as seen:
            np.testing.assert_allclose(route(), expected)
        assert len(seen) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_allclose(route(), expected)


def test_drift_alignment_adapter(li383, monkeypatch):
    """Exercise the optional entry point even on CI with neo-jax 1.3.2."""
    import neo_jax.fastion as kernels

    assert opt.DriftAlignment is fastion.DriftAlignment
    for bad in [0., -.1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="floor"):
            fastion.DriftAlignment(floor=bad)
    term = opt.DriftAlignment([.5], floor=.01, budget=FAST, weights=[4.])
    if hasattr(kernels, "drift_alignment"):
        actual = term.compute_state(li383.state, li383.runtime)
        assert 0. < float(actual["drift_alignment"][0]) < float(actual["f_trapped"][0]) < 1.

    def stand_in(data, floor, budget, *, return_trapped):
        # The adapter sizes both capacities on concrete data before tracing.
        assert dataclasses.replace(budget, max_wells=None, max_critical=None) == FAST
        assert return_trapped
        return jnp.asarray([floor]), jnp.asarray([.5])

    # The compiled function captures the imported kernel and the static floor.
    fastion._kernel.cache_clear()
    try:
        monkeypatch.delattr(kernels, "drift_alignment", raising=False)
        with pytest.raises(ImportError, match="neo_jax.fastion.drift_alignment"):
            term(li383)
        monkeypatch.setattr(kernels, "drift_alignment", stand_in, raising=False)
        np.testing.assert_allclose(term(li383), [.02])
        other = opt.DriftAlignment([.5], floor=.03, budget=FAST)
        np.testing.assert_allclose(other(li383), [.03])
    finally:
        fastion._kernel.cache_clear()
