"""``wout_tables_from_state``: traceable wout tables vs the solver's wout, and their gradient."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from vmex.core import implicit as im  # noqa: E402
from vmex.core.input import VmecInput  # noqa: E402
from vmex.core.optimize import solve_equilibrium  # noqa: E402
from vmex.core.solver import prepare_runtime, resolution_from_input  # noqa: E402
from vmex.core.statephysics import wout_tables_from_state  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
TABLES = ("rmnc", "zmns", "bmnc", "gmnc", "bsupumnc", "bsupvmnc",
          "bsubumnc", "bsubvmnc", "bsubsmns")
# Same code path as the wout (nyquist.symmetric_wout_tables): measured <= 4.1e-16
# relative to each table's max (x64 CPU).
RTOL = 1e-12


def _qa_input() -> VmecInput:
    inp = VmecInput.from_file(DATA / "input.minimal_seed_nfp2")
    rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
    rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -0.05, 0.05
    am = np.zeros(21)
    am[:2] = 1e3, -1e3  # finite pressure: B_s, B_u and B_v all nonzero
    return dataclasses.replace(
        inp, rbc=rbc, zbs=zbs, am=am, delt=0.5, ns_array=np.array([9]),
        ftol_array=np.array([1e-14]),
    ).change_resolution(mpol=3, ntor=2, ntheta=12, nzeta=10)


@pytest.fixture(scope="module")
def qa():
    inp = _qa_input()
    return inp, solve_equilibrium(inp)


def test_tables_equal_the_wout_of_the_same_state(qa):
    _, eq = qa
    tables, wout = wout_tables_from_state(eq.state, eq.runtime), eq.wout
    jitted = jax.jit(lambda s: wout_tables_from_state(s, eq.runtime)["bsubsmns"])(eq.state)
    ref = np.asarray(tables["bsubsmns"])
    assert np.abs(np.asarray(jitted) - ref).max() <= RTOL * np.abs(ref).max()
    for name in TABLES:
        got, ref = np.asarray(tables[name]), np.asarray(getattr(wout, name))
        assert got.shape == ref.shape, name
        assert np.abs(ref).max() > 0.0, name
        assert np.abs(got - ref).max() <= RTOL * np.abs(ref).max(), name
    for name in ("xm", "xn", "xm_nyq", "xn_nyq"):
        np.testing.assert_array_equal(tables[name], np.asarray(getattr(wout, name)))
    # The jxbforce band limit is part of the tables: no m >= mpol in bsubu/bsubv.
    high = np.asarray(wout.xm_nyq) >= qa[0].mpol
    for name in ("bsubumnc", "bsubvmnc"):
        tab = np.asarray(tables[name])
        assert high.any() and np.abs(tab[:, high]).max() <= 1e-14 * np.abs(tab).max(), name


def test_gradient_matches_frozen_path_fd(qa):
    """``jax.grad`` of a scalar reading every table == frozen-path central FD.

    Measured relative difference 3.9e-9 (x64 CPU) at h = 1e-5 along RBC(1,1).
    """
    inp, eq = qa
    cfg = im.make_config(inp, ftol=1e-14, max_iterations=4000)
    p0 = im.params_from_input(inp)
    ntor = int(inp.ntor)
    ref = wout_tables_from_state(eq.state, eq.runtime)
    rng = np.random.default_rng(0)
    # Fixed weights scaled so that each table contributes O(1).
    weights = {k: rng.standard_normal(np.shape(ref[k])) / float(np.abs(ref[k]).max())
               for k in TABLES}

    def metric(state, rt):
        t = wout_tables_from_state(state, rt)
        return sum(jnp.sum(w * t[k]) for k, w in weights.items())

    ad = float(np.asarray(jax.grad(
        lambda p: metric(im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg)))(p0).rbc)[ntor + 1, 1])
    zero = jax.tree.map(jnp.zeros_like, p0)
    tangent = dataclasses.replace(zero, rbc=zero.rbc.at[ntor + 1, 1].set(1.0))
    fd, info = im.frozen_path_directional_fd(p0, cfg, metric, tangent, h=1e-5)
    assert max(info["newton_res"]) < 1e-8
    assert abs(ad) > 0.0
    assert abs(ad / fd - 1.0) <= 1e-6


def test_lasym_runtime_is_rejected():
    inp = VmecInput.from_file(DATA / "input.solovev")
    inp = dataclasses.replace(inp, lasym=True, rbs=np.zeros_like(inp.rbc), zbc=np.zeros_like(inp.zbs))
    rt = prepare_runtime(inp, resolution_from_input(inp, ns=5))
    with pytest.raises(NotImplementedError, match="lasym = False only"):
        wout_tables_from_state(None, rt)


def test_equif_zero_lambda_scale_is_regular(qa):
    """The unscaled reconstruction remains finite when the force scales to zero."""
    from vmex.core.nyquist import apply_bsubv_equif_correction, bsubv_lambda_full_mesh
    from vmex.core.statephysics import _equif_bsubv, _field_chain

    _, eq = qa
    rt = eq.runtime
    geo, jac, metrics, fields, _ = _field_chain(eq.state, rt)

    def corrected(scale):
        f = dataclasses.replace(fields, lamscale=scale)
        return _equif_bsubv(geo, jac, metrics, f, rt)

    def reference(scale):
        f = dataclasses.replace(fields, lamscale=scale)
        full = bsubv_lambda_full_mesh(
            geometry=geo, jacobian=jac, metrics=metrics, fields=f,
            s=rt.setup.s_full, phipf=rt.setup.phipf,
        )
        return apply_bsubv_equif_correction(bsubv=f.bsubv, bsubv_e=full, trig=rt.trig)

    value, tangent = jax.jvp(corrected, (0.0,), (1.0,))
    np.testing.assert_allclose(value, reference(0.0), atol=1e-12, rtol=1e-12)
    h = 1e-3
    fd = (reference(h) - reference(-h)) / (2 * h)
    assert np.linalg.norm(fd) > 0
    np.testing.assert_allclose(tangent, fd, rtol=1e-7, atol=1e-10)
    grad = jax.grad(lambda scale: jnp.vdot(corrected(scale), tangent))(0.0)
    np.testing.assert_allclose(grad, np.vdot(fd, fd), rtol=1e-7)


def test_mercier_terms_match_output(qa):
    """Check the four separately assembled diagnostics on interior surfaces."""
    from vmex.core.stability import _mercier_data_state

    _, eq = qa
    terms = _mercier_data_state(eq.state, eq.runtime, components=True)
    assert len(terms) == 4
    for term, name in zip(terms, ("DShear", "DCurr", "DWell", "DGeod")):
        np.testing.assert_allclose(
            term[2:-1], getattr(eq.wout, name)[2:-1], atol=1e-10, rtol=1e-9
        )
    np.testing.assert_allclose(sum(terms)[2:-1], eq.wout.DMerc[2:-1], atol=1e-10, rtol=1e-9)
