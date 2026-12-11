"""Tests for ``vmex.core.preconditioner_2d``: the exact Hessian-vector
product vs a dense ``jax.jacfwd`` reference on a tiny real state (R10.2
"block assembly vs dense"); the SOLVAX-GMRES Newton solve vs
``jnp.linalg.solve`` on a synthetic operator; and the ``full``-marked stiff
solve asserting the 2D preconditioner reaches the SAME equilibrium in
FEWER iterations (the R20 showcase claim).
"""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from vmex.core.fourier import Resolution
from vmex.core.input import VmecInput
from vmex.core import solver as solver_module
from vmex.core.preconditioner_2d import (
    Prec2DConfig, block_hessian_factors, flat_operator, newton_direction,
)
from vmex.core.solver import (
    SpectralState, _initial_state, _preconditioned_force_signed, _resolve_prec2d,
    evaluate_forces, prepare_runtime, resolution_from_input, solve,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"

_ALL = ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin")


def _tiny_reduced_map(case: str = "circular_tokamak", ns: int = 6):
    """Build a tiny 1D-preconditioned force map over the evolved channels.

    Returns ``(g_reduced, x0, gc)``: the reduced force map (dict of the
    non-trivial symmetric channels -> dict), the linearization point ``x0``,
    and the ``gc`` that :func:`evaluate_forces` produced at that point (so the
    reduced map's primal is exactly the solver's force — a consistency anchor).
    """
    inp = VmecInput.from_file(str(DATA_DIR / f"input.{case}"))
    r0 = resolution_from_input(inp)
    res = Resolution(mpol=r0.mpol, ntor=r0.ntor, ntheta=r0.ntheta, nzeta=r0.nzeta,
                     nfp=r0.nfp, lasym=r0.lasym, ns=ns)
    rt = prepare_runtime(inp, res)
    state = _initial_state(rt.setup)
    gc, _res, diag = evaluate_forces(state, rt)
    cache = diag.cache
    channels = _ALL if rt.setup.lasym else ("R_cos", "Z_sin", "L_sin")
    inactive = tuple(c for c in _ALL if c not in channels)
    it = jnp.asarray(30)
    fsqz_prev = jnp.asarray(1.0e-8)

    def to_full(reduced: dict) -> SpectralState:
        full = dict(reduced)
        for c in inactive:
            full[c] = getattr(state, c) * 0.0
        return SpectralState(**{c: full[c] for c in _ALL})

    def g_reduced(reduced: dict) -> dict:
        gc_full = _preconditioned_force_signed(
            to_full(reduced), cache, rt, iteration=it, fsqz_previous=fsqz_prev)
        return {c: getattr(gc_full, c) for c in channels}

    x0 = {c: getattr(state, c) for c in channels}
    return g_reduced, x0, gc


def test_reduced_map_reproduces_solver_force():
    """The frozen-cache force map's primal equals the solver's ``gc`` to round-off.

    Both are jitted with different fusion, so the sums agree to the last bits only.
    """
    g_reduced, x0, gc = _tiny_reduced_map()
    g0 = g_reduced(x0)
    for c in g0:
        np.testing.assert_allclose(
            np.asarray(g0[c]), np.asarray(getattr(gc, c)), rtol=1e-13, atol=0,
            err_msg=f"channel {c}",
        )


def test_hvp_matches_dense():
    """Exact HVP (``jvp``) equals the dense Jacobian (``jacfwd``) at ``x0``."""
    g_reduced, x0, _gc = _tiny_reduced_map()
    matvec, unravel, n = flat_operator(g_reduced, x0)
    x0_flat, _ = ravel_pytree(x0)

    def g_flat(v):
        return ravel_pytree(g_reduced(unravel(v)))[0]

    jacobian = jax.jacfwd(g_flat)(x0_flat)
    rng = np.random.default_rng(1)
    for _ in range(3):
        v = jnp.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(
            np.asarray(matvec(v)), np.asarray(jacobian @ v), rtol=1e-9, atol=1e-10,
        )


def test_newton_direction_solves_dense_system():
    """GMRES Newton solve recovers ``A^{-1} b`` on a synthetic linear map."""
    rng = np.random.default_rng(0)
    n = 12
    a = rng.standard_normal((n, n)) + n * np.eye(n)  # diagonally dominant
    b = rng.standard_normal(n)
    a_j = jnp.asarray(a)
    force_map = lambda d: {"x": a_j @ d["x"]}  # noqa: E731
    x0 = {"x": jnp.zeros(n)}
    rhs = {"x": jnp.asarray(b)}
    cfg = Prec2DConfig(threshold=1.0, gmres_restart=n, gmres_max_restarts=4,
                       gmres_rtol=1e-12)
    delta, sol = newton_direction(force_map, x0, rhs, cfg)
    ref = np.linalg.solve(a, b)
    assert bool(sol.converged)
    np.testing.assert_allclose(np.asarray(delta["x"]), ref, rtol=1e-6, atol=1e-8)


def test_prec2d_config_is_hashable():
    """The config is pytree *meta* (static): it must hash for executable reuse."""
    cfg = Prec2DConfig(threshold=1e-6)
    assert hash(cfg) == hash(Prec2DConfig(threshold=1e-6))
    assert hash(cfg) != hash(Prec2DConfig(threshold=1e-7))


def test_precon_type_runs_vmec_krylov_names_on_gmres() -> None:
    """NONE/DEFAULT are 1-D; VMEC2000's other Krylov names warn and use GMRES."""
    assert _resolve_prec2d(
        VmecInput(precon_type="NONE"), None, None, None
    ) is None
    assert _resolve_prec2d(
        VmecInput(precon_type="DEFAULT"), None, None, None
    ) is None
    assert isinstance(
        _resolve_prec2d(VmecInput(precon_type="GMRES"), None, None, None),
        Prec2DConfig,
    )
    assert _resolve_prec2d(VmecInput(precon_type="GMRES"), None, None, None, finest=False) is None
    for name in ("CG", "GMRESR", "TFQMR"):
        with pytest.warns(RuntimeWarning, match=f"PRECON_TYPE={name}"):
            config = _resolve_prec2d(VmecInput(precon_type=name), None, None, None)
        assert config == _resolve_prec2d(
            VmecInput(precon_type="GMRES"), None, None, None
        )
    with pytest.raises(NotImplementedError, match="BICGSTAB"):
        _resolve_prec2d(VmecInput(precon_type="BICGSTAB"), None, None, None)


def test_precon_none_keeps_vmec2000_radial_preconditioner(monkeypatch) -> None:
    """PRECON_TYPE=NONE disables 2-D blocks, never scalfor/faclam."""
    inp = replace(
        VmecInput.from_file(str(DATA_DIR / "input.circular_tokamak")),
        precon_type="NONE",
        raxis_c=np.asarray([6.0]),
    )
    resolution = resolution_from_input(inp, ns=7)
    runtime = prepare_runtime(inp, resolution)
    state = _initial_state(runtime.setup)
    original = solver_module.apply_radial_preconditioner
    calls = 0

    def tracked(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(solver_module, "apply_radial_preconditioner", tracked)
    _gc, _residuals, diagnostics = evaluate_forces(state, runtime)
    assert calls == 1
    assert bool(diagnostics.health.pipeline.radial_preconditioner_safe)
    assert runtime.prec2d is None


@pytest.mark.full
def test_2d_fewer_iterations_same_equilibrium():
    """2D preconditioner: same equilibrium as 1D, strictly fewer iterations.

    Stiff high-aspect axisymmetric tokamak (``circular_tokamak_aspect_100``) at
    a moderate ``ns``.  The 2D Newton step must converge to the same ``wb`` /
    geometry as the 1D radial preconditioner while taking materially fewer
    iterations (the R20 showcase evidence).
    """
    inp = VmecInput.from_file(str(DATA_DIR / "input.circular_tokamak_aspect_100"))
    r0 = resolution_from_input(inp)
    res = Resolution(mpol=r0.mpol, ntor=r0.ntor, ntheta=r0.ntheta, nzeta=r0.nzeta,
                     nfp=r0.nfp, lasym=r0.lasym, ns=51)

    r1 = solve(inp, res, mode="jit", ftol=1e-11, max_iterations=20000)
    cfg = Prec2DConfig(threshold=1e-6, gmres_restart=60, gmres_max_restarts=3,
                       gmres_rtol=3e-3)
    r2 = solve(inp, res, mode="jit", ftol=1e-11, max_iterations=20000, prec2d=cfg)

    assert r1.converged and r2.converged
    # Same equilibrium.  wb (a stationary energy functional) is the tight
    # parity witness — it matches to ~1e-10 here; the raw geometry coordinates
    # are only pinned to the ftol-limited state scatter (~1e-6), so the
    # mode-by-mode check uses that looser, convergence-limited tolerance.
    assert abs(r1.wb - r2.wb) / abs(r1.wb) < 1e-8
    scale = float(np.max(np.abs(r1.rmnc)))
    np.testing.assert_allclose(r2.rmnc, r1.rmnc, rtol=1e-4, atol=1e-5 * scale)
    np.testing.assert_allclose(r2.zmns, r1.zmns, rtol=1e-4, atol=1e-5 * scale)
    # fewer iterations (comfortable margin; measured ~5x on this case)
    assert r2.iterations < 0.75 * r1.iterations


# STELLOPT benchmark tokamak ``input.belt20`` (finite beta, CURTOR 1.58 MA)
# with MPOL lowered from 14 to 8 and PRECON_TYPE = 'GMRES' (the deck asks for
# VMEC2000's 'CG', which solves the same preconditioned step).
_BELT20_MPOL8 = """&INDATA
 PRECON_TYPE = 'GMRES'
 PREC2D_THRESHOLD = 1.E-10
 DELT = 1.1, NS_ARRAY = 16 31 61, MPOL = 8, TCON0 = 1,
 FTOL_ARRAY = 2*1.E-6, 1.E-20, NITER = 20000, NSTEP = 200, NVACSKIP = 12,
 NFP = 1, NCURR = 0, GAMMA = 0.0,
 AI = 2.354498895432447, -9.907517672615517, 42.86570171033211,
      -122.8693254810872, 188.6838680668763, -143.1773314731515,
      42.19838185779675,
 AM = 0.2762993401771816E7, -1.398637555311701E7, 6.435929178901299E7,
      -19.13351221515564E7, 30.46522063279099E7, -23.99696824024823E7,
      7.363942466650127E7,
 RAXIS = 3.0, ZAXIS = 0.0,
 RBC(0,0) = 3.000   ZBS(0,0) = 0.000
 RBC(0,1) = 0.465   ZBS(0,1) = 0.600
 RBC(0,3) = -0.0158 ZBS(0,3) = 0.177
 RBC(0,5) = 0.000   ZBS(0,5) =-0.0197
 CURTOR = 1.582E+06, PHIEDGE = -1.3534E+01,
/
"""


def test_newton_phase_reaches_ftol_in_few_steps(tmp_path) -> None:
    """Once switched on, the GMRES path converges like a Newton method.

    VMEC2000 finishes ``belt20`` about 60 iterations after its block
    preconditioner switches on.  The first Newton step can raise fsq above
    PREC2D_THRESHOLD, and GMRES(40) stagnates on the Jacobian's spread
    spectrum.  With the threshold re-tested every iteration and 40-vector
    cycles this rung takes 38 iterations after switch-on and the full deck
    stalls near fsq = 1e-14; with the latched gate and the block-Hessian
    preconditioner it takes three.
    """
    from vmex.core.multigrid import solve_multigrid

    deck = tmp_path / "input.belt20_mpol8"
    deck.write_text(_BELT20_MPOL8)
    inp = VmecInput.from_file(str(deck))
    result = solve_multigrid(
        inp, ns_array=[16, 31], ftol_array=[1e-6, 1e-20],
        niter_array=[20000, 4000], raise_on_max_iterations=False,
    )
    assert result.converged
    history = np.asarray(result.fsq_history)[: result.iterations]
    total = history[:, :3].sum(axis=1)
    switch_on = int(np.argmax((total < 1e-10) & (np.arange(len(total)) >= 9)))
    assert 0 < switch_on
    assert result.iterations - switch_on <= 8


def test_block_hessian_preconditions_the_newton_solve() -> None:
    """The three-colour block assembly of ``precon2d.f`` recovers the Jacobian.

    The scaled force couples radial neighbours only, so solving with the
    assembled bands inverts the exact Jacobian and preconditioned GMRES
    needs a few iterations, whatever the conditioning of the Jacobian.
    """
    inp = VmecInput.from_file(str(DATA_DIR / "input.circular_tokamak"))
    r0 = resolution_from_input(inp)
    rt = prepare_runtime(inp, replace(r0, ns=6))
    state = _initial_state(rt.setup)
    _gc, _res, diag = evaluate_forces(state, rt)
    force, x0, lam = solver_module._newton_force(
        rt, state, diag.cache, jnp.asarray(30), jnp.asarray(1e-8))
    cfg = Prec2DConfig(threshold=1.0, gmres_rtol=1e-10)

    @functools.partial(jax.jit, static_argnums=1)
    def iterations(x0, preconditioned):
        f0, jvp = jax.linearize(force, x0)
        factors = block_hessian_factors(jvp, x0.shape, lam) if preconditioned else None
        return newton_direction(force, x0, -f0, cfg, factors=factors)[1]

    sol = iterations(x0, True)
    assert bool(sol.converged) and int(sol.iterations) <= 5
    assert not bool(iterations(x0, False).converged)  # 60 plain GMRES iterations
