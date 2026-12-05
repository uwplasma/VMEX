"""Boozer-form fast-ion proxies: adapter contract and the derivative through the implicit solve."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

pytest.importorskip("neo_jax.fastion")

from neo_jax.fastion import FastIonBudget  # noqa: E402

from vmex.core import fastion  # noqa: E402
from vmex.core import implicit as im  # noqa: E402
from vmex.core import optimize as opt  # noqa: E402
from vmex.core.input import VmecInput  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
FAST = FastIonBudget(n_lines=8, n_transits=2, nodes_per_period=16, n_panel=16, n_level=24, n_well=24, n_dense=48)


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


def test_tangent_through_the_solve_matches_converged_finite_differences():
    """Forward mode vs central differences of the re-solved values on nfp4_QH_warm_start (ns = 31, iota -1.05).

    ``FAST`` budget, s = 0.48, ``rbc[ntor + 1, 1]``, step 3e-6.  The state tangent is the implicit-function
    response (``implicit_state_tangent_multi_rhs``) and one ``jax.jvp`` carries it through both proxies; reverse
    mode gives the same derivative to nine digits.  Measured: Gamma_c 0.85726 against 0.85229 (0.6 %; 0.85267 at
    1e-6), Gamma_alpha 3.8595 against 3.6854 (4.7 %; 3.6856 at 1e-6).  Larger steps leave the local slope (Gamma_c
    0.7344 at 1e-5): the value has bumps at that scale (docs/explanation/confinement.rst).  36 s and 3.3 GB at peak.
    """
    inp = VmecInput.from_file(DATA / "input.nfp4_QH_warm_start")
    cfg = im.make_config(inp, ns=31, ftol=1e-14, max_iterations=20000, adjoint_tol=1e-13)
    params = im.params_from_input(inp)
    zero = jax.tree.map(jnp.zeros_like, params)
    direction = dataclasses.replace(zero, rbc=zero.rbc.at[int(inp.ntor) + 1, 1].set(1.0))
    step = 3e-6

    def proxies(state, p):
        out = fastion.fast_ion_from_state(state, im.runtime_from_params(p, cfg), (0.5,), budget=FAST)
        return jnp.stack([out["gamma_c"][0], out["gamma_alpha"][0]])

    state, mask = im.solve_implicit_with_aux(params, cfg)
    dz, report = im.implicit_state_tangent_multi_rhs(params, cfg, state, mask, jax.tree.map(lambda x: x[None], direction))
    assert np.all(np.asarray(report.converged))
    ad = np.asarray(jax.jvp(proxies, (state, params), (jax.tree.map(lambda x: x[0], dz), direction))[1])
    v = [np.asarray(proxies(im.solve_implicit(p, cfg), p)) for p in
         (jax.tree.map(lambda a, b, s=sign: a + s * step * b, params, direction) for sign in (-1.0, 1.0))]
    np.testing.assert_array_less(np.abs(ad / ((v[1] - v[0]) / (2 * step)) - 1), [0.01, 0.05])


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
