"""AGNI's eigenvalue derivative and the AGNI stability optimization example.

On a small finite-beta QI case, the derivative of an eigenvalue with AGNI's represented physical space held fixed
equals the derivative with the whitened vector held fixed plus the moving-basis term ``-2 (U'y)^T r``. The
example's smoke pass lowers its cost and its largest growth rate, and at its seed the Jacobian it gives the
optimizer matches a central difference of its residuals; a spectrum cut through the unstable modes stops the run.
Everything skips without agnimhd.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from jax.flatten_util import ravel_pytree

try:
    import agnimhd as ag
    import agnimhd.assemble as asm
except ImportError:  # optional dependency (Python >= 3.12): collect the tests, skip them
    ag = None

import vmex as vj
from vmex import optimize as opt
from vmex.core.agni import make_agni_map
from vmex.core.solver import prepare_runtime, resolution_from_input

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(ag is None, reason="needs agnimhd (pip install 'vmex[stability]')")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "optimization" / "QI_optimization_agni_stability.py"


def _run_example(tmp_path, monkeypatch, **inputs):
    """Run the example's smoke pass in ``tmp_path`` with some inputs replaced; return its namespace."""
    monkeypatch.setenv("VMEX_EXAMPLES_CI", "1")
    monkeypatch.chdir(tmp_path)
    source = EXAMPLE.read_text()
    for name, value in inputs.items():
        source, count = re.subn(rf"^{name} = .*$", f"{name} = {value}", source, flags=re.MULTILINE)
        assert count == 1, name
    namespace = {"__file__": str(EXAMPLE), "__name__": "__main__"}
    exec(compile(source, str(EXAMPLE), "exec"), namespace)
    return namespace


def test_live_minus_frozen_is_the_moving_basis_term():
    """d(gamma^2) with the physical trial space fixed = with the whitened vector fixed + -2 (U'y)^T r."""
    inp = vj.VmecInput.from_file(ROOT / "examples" / "data" / "input.nfp4_QI_finite_beta")
    inp = replace(inp.change_resolution(mpol=5, ntor=5, ntheta=16, nzeta=14), ns_array=np.array([31]),
                  ftol_array=np.array([1e-14]), niter_array=np.array([20000]))
    problem = opt.VmecProblem.from_tuples(inp, [(opt.aspect_ratio, 0.0, 1.0)], max_mode=1, use_ess=False)
    eq = problem.equilibrium_from_x(problem.x0)  # the held m = 1 route
    s, rt = eq.solution, eq.solver_context
    basis = ag.Basis(6, 24, 20, radial="lobatto", mpol=4, ntor=2, restrict=True,
                     automorphism={"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0})
    nodes, diffmat = basis.nodes_and_diffmat(int(inp.nfp), 0)
    agni_map = make_agni_map(prepare_runtime(inp, resolution_from_input(inp)), nodes, inp=inp, force_balance=True)

    def parts(state):
        op = asm.matfree_operator(agni_map((state, rt)), diffmat, ag.AssemblyConfig())
        return op, asm.represented_shells(op, diffmat)

    def matvec(state, y):
        op, shells = parts(state)
        return shells.reduce_vector(op["Ax"](shells.expand_vector(y)))

    op0, shells0 = parts(s)
    unit = jnp.zeros(int(shells0.r), asm.operator_dtype(ag.AssemblyConfig(), diffmat))
    H = np.asarray(jax.jit(jax.vmap(lambda k: matvec(s, unit.at[k].set(1))))(jnp.arange(int(shells0.r))))
    lam, Y = scipy.linalg.eigh(0.5 * (H + H.T), subset_by_index=[0, 0])
    y = jnp.asarray(Y[:, 0])
    x = shells0.expand_vector(y)
    r = op0["Ax"](x) - lam[0] * x  # residual of the restricted pair in the full space: not zero
    live = jax.grad(lambda q: -jnp.vdot(y, matvec(q, y)).real)(s)
    frozen = jax.grad(lambda q: -jnp.vdot(x, parts(q)[0]["Ax"](x)).real)(s)
    term = jax.grad(lambda q: -2.0 * jnp.vdot(r, parts(q)[1].expand_vector(y)).real)(s)
    d = jax.random.normal(jax.random.PRNGKey(0), ravel_pytree(s)[0].shape)
    live, frozen, term = (float(ravel_pytree(g)[0] @ d) for g in (live, frozen, term))
    assert -lam[0] > 1e-6 and float(jnp.linalg.norm(r)) > 1e-3 * abs(lam[0])  # unstable, restriction active
    assert abs(term) > 1e-3 * abs(live)
    assert abs(live - frozen - term) <= 1e-8 * abs(term)


def test_example_smoke_pass_lowers_the_growth_rate_with_a_checked_jacobian(tmp_path, monkeypatch):
    run = _run_example(tmp_path, monkeypatch)
    problem, x0 = run["problem"], np.asarray(run["problem"].x0, float)
    residual = np.asarray(problem.residual(x0))
    gradient = np.asarray(problem.residual_jac(x0)).T @ residual
    direction, h = gradient / np.linalg.norm(gradient), 1e-5
    cost = [0.5 * np.sum(np.asarray(problem.residual(x0 + sign * h * direction)) ** 2) for sign in (1, -1)]
    assert gradient @ direction == pytest.approx((cost[0] - cost[1]) / (2 * h), rel=1e-4)
    assert run["result"].cost < 0.5 * residual @ residual
    assert run["seed"]["unstable modes"] >= 1 and run["final"]["max gamma^2"] < 0.5 * run["seed"]["max gamma^2"]
    assert (tmp_path / "input.QI_agni_stability_optimized").exists()


def test_example_stops_when_the_unstable_modes_are_cut_off(tmp_path, monkeypatch):
    """The smoke seed has two unstable modes: with one row the truncated cost would not be smooth."""
    with pytest.raises(SystemExit, match="raise N_MODES"):
        _run_example(tmp_path, monkeypatch, N_MODES=1)
