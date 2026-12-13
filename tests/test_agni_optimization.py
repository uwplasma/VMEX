"""AGNI's eigenvalue derivatives and the guards of the AGNI optimization example.

On a small finite-beta QI case, the derivative of an eigenvalue with AGNI's represented physical space held fixed
equals the derivative with the whitened vector held fixed plus the moving-basis term ``-2 (U'y)^T r``. The
example's own functions keep an inactive eigenvalue past the active ones (a cut through an active pair makes the
truncated ``F2`` non-smooth) and stop on non-finite data; its smoke pass checks its gradient against a central
difference and lowers its objective at every iteration, and a start with no active mode ends cleanly.
Everything skips without agnimhd.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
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


def _run_example(tmp_path, source):
    env = dict(os.environ, VMEX_EXAMPLES_CI="1", JAX_ENABLE_X64="1")
    script = tmp_path / EXAMPLE.name
    script.write_text(source.replace("__file__", repr(str(EXAMPLE))))
    return subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def example():
    """The example's inputs and its two guard functions, without running it."""
    source, namespace = EXAMPLE.read_text(), {"__file__": str(EXAMPLE)}
    exec(source.split("# End of input parameters.")[0], namespace)
    exec("def lowest_eigenpairs" + source.split("def lowest_eigenpairs")[1].split("def evaluate")[0], namespace)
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


def test_f2_keeps_an_inactive_eigenvalue_past_a_cut_pair(example):
    """15 modes at 3e-4 and a pair at 2e-4 +- q: cutting at 16 makes F2's one-sided slopes in q opposite."""
    def F2(q):
        g2 = np.r_[np.full(15, 3e-4), 2e-4 + q, 2e-4 - q, -np.linspace(1e-6, 1e-3, 40)]
        lam = example["lowest_eigenpairs"](np.diag(-g2))[0]
        return np.sum(np.maximum(-lam - example["TAU"], 0) ** 2), -lam[-1]

    h = 1e-9
    assert (F2(h)[0] - F2(0)[0]) / h == pytest.approx((F2(0)[0] - F2(-h)[0]) / h, abs=1e-8)
    assert F2(0)[1] < 0.5 * example["TAU"]  # the last retained eigenvalue is inactive
    with pytest.raises(RuntimeError, match="no inactive eigenvalue"):
        example["lowest_eigenpairs"](-np.eye(20))


def test_non_finite_points_are_rejected(example):
    valid = {"valid": jnp.array(True), "chart_margin": 0.2, "root_residual": jnp.zeros(3)}
    with pytest.raises(FloatingPointError, match="non-finite"):
        example["require_finite"](np.array([[1.0, np.nan], [np.nan, 1.0]]), valid)
    with pytest.raises(FloatingPointError, match="not certified"):
        example["require_finite"](np.eye(2), dict(valid, valid=jnp.array(False)))


def test_example_smoke_pass_checks_its_gradient_and_lowers_the_objective(tmp_path):
    run = _run_example(tmp_path, EXAMPLE.read_text())
    assert run.returncode == 0, run.stderr[-3000:]
    assert float(re.search(r"relative difference (\S+)", run.stdout).group(1)) < 1e-4, run.stdout[-3000:]
    J = [float(v) for v in re.findall(r"^accepted: J (\S+),", run.stdout, re.MULTILINE)]
    assert len(J) == 3 and 1.0 > J[0] > J[1] > J[2], run.stdout[-3000:]
    assert (tmp_path / "input.QI_agni_stability").exists()


def test_example_ends_cleanly_when_nothing_is_active(tmp_path):
    """Under the curl B current the smoke basis has no mode above TAU at the start: diagnostics only."""
    run = _run_example(tmp_path, EXAMPLE.read_text().replace("FORCE_BALANCE = True", "FORCE_BALANCE = False"))
    assert run.returncode == 0, run.stderr[-3000:]
    assert "0 active" in run.stdout and "nothing to optimize" in run.stdout
    assert not (tmp_path / "input.QI_agni_stability").exists()
