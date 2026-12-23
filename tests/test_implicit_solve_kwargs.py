"""Regression tests for implicit-lane forward-solver controls."""

from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

from vmex.core import optimize as opt
from vmex.core.input import VmecInput


DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
def test_implicit_least_squares_honors_multigrid_solve_kwargs():
    """Implicit and FD lanes must see the same requested radial ladder.

    Before the regression fix, ``jac=None`` honored these controls while
    ``jac='implicit'`` silently used the deck's ``NS_ARRAY``/``FTOL_ARRAY``/
    ``NITER_ARRAY``.  The resulting Jacobians were compared at different
    equilibria and had different residual-row shapes.
    """
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )
    qh = opt.QuasisymmetryRatioResidual([0.5], 1, -1)
    strict = {
        "ns_array": [7],
        "ftol_array": [1.0e-11],
        "niter_array": [1200],
        "device": "cpu",
    }

    def run(solve_kwargs):
        return opt.least_squares(
            [(qh, 0.0, 1.0), (opt.aspect_ratio, 4.0, 1.0)],
            inp,
            max_mode=1,
            jac="implicit",
            hot_restart=True,
            warm_start=None,
            solve_kwargs=solve_kwargs,
            max_nfev=1,
        )

    got = run(strict)
    alternate = run({
        "ns_array": [5],
        "ftol_array": [1.0e-6],
        "niter_array": [1000],
        "device": "cpu",
    })
    # The two requested ladders must produce finite, observable residuals.
    # This covers both the implicit callback and its hot-restart path without
    # asserting how the input object stores the controls internally.
    assert np.all(np.isfinite(got.fun))
    assert np.all(np.isfinite(alternate.fun))
    # Before the fix, both calls silently used the deck's [5], 1e-10, 1000
    # ladder and produced the same implicit residual.
    assert not np.isclose(
        np.linalg.norm(np.asarray(alternate.fun, dtype=float)),
        np.linalg.norm(np.asarray(got.fun, dtype=float)),
        rtol=1.0e-7,
        atol=1.0e-10,
    )


def test_implicit_problem_passes_host_roots_to_terms():
    """A term with ``roots`` gets them from the host, as an argument of the jitted rows."""

    class Doubled:
        """Toy ambipolar term: the aspect ratio times its 'root' 2 (3 without roots)."""

        ambipolar = True
        calls = 0

        def roots(self, state, runtime):
            del state, runtime
            Doubled.calls += 1
            return (np.asarray([2.0]),)

        def residuals_state(self, state, runtime, roots=None):
            factor = 3.0 if roots is None else roots[0][0]
            return factor * opt.aspect_ratio(state, runtime)

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(inp, ns_array=np.asarray([5]),
                              ftol_array=np.asarray([1.0e-10]), niter_array=np.asarray([1000]))
    problem = opt.VmecProblem.from_tuples(
        inp, [(Doubled().residuals_state, 0.0, 1.0), (opt.aspect_ratio, 0.0, 1.0)],
        max_mode=1, device="cpu")
    rows = problem.residual(problem.x0)
    jac = problem.residual_jac(problem.x0)
    np.testing.assert_allclose(rows[0], 2.0 * rows[1], rtol=1e-10)
    np.testing.assert_allclose(jac[0], 2.0 * jac[1], rtol=1e-8, atol=1e-12)
    assert Doubled.calls >= 1


class _AxisRoot:
    """Toy ambipolar term: the 'root' is the magnetic axis radius of the state, so the row
    (axis radius minus root) vanishes exactly when the two come from the same state."""

    ambipolar = True

    def __init__(self):
        self.calls, self.fail, self.once = 0, False, False

    def roots(self, state, runtime):
        self.calls += 1
        if self.fail or self.once:
            self.once = False
            raise RuntimeError("root search failed")
        return (np.atleast_1d(np.asarray(state.R_cos[0, 0])),)

    def residuals_state(self, state, runtime, roots=None):
        return state.R_cos[0, 0] - (0.0 if roots is None else roots[0][0])


def _axis_root_problem(rows=2, target=0.0):
    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(inp, ns_array=np.asarray([5]),
                              ftol_array=np.asarray([1.0e-8]), niter_array=np.asarray([1000]))
    term = _AxisRoot()
    terms = [(term.residuals_state, target, 1.0), (opt.aspect_ratio, 0.0, 1.0)]
    return term, opt.VmecProblem.from_tuples(inp, terms[:rows], max_mode=1, device="cpu")


def test_host_roots_belong_to_the_state_of_the_rows():
    """The seed preflight solves unrefined: its roots must not serve the refined state at the same x."""
    term, problem = _axis_root_problem()
    rows = problem.residual(problem.x0)
    np.testing.assert_allclose(rows[0], 0.0, atol=1.0e-12)
    calls = term.calls
    np.testing.assert_array_equal(problem.residual(problem.x0), rows)
    problem.residual_jac(problem.x0)
    assert term.calls == calls  # same x and state: the roots are reused


def test_failed_root_search_leaves_no_roots_behind():
    """After a failed search at B, a second call at B searches again instead of reusing the roots of A."""
    term, problem = _axis_root_problem()
    problem.residual(problem.x0)
    x = problem.x0 + 1.0e-2 * np.eye(problem.x0.size)[0]
    term.fail = True
    assert np.all(problem.residual(x) >= 1.0e6)  # penalised
    assert np.all(problem.residual(x) >= 1.0e6)  # penalised again, not evaluated with the roots of A
    calls = term.calls
    with pytest.raises(RuntimeError, match="root search failed"):
        problem.residual_jac(x)
    assert term.calls > calls
    term.fail = False
    np.testing.assert_allclose(problem.residual(x)[0], 0.0, atol=1.0e-12)


@pytest.mark.parametrize("rows", [1, 2])  # one row takes the reverse adjoint, two the forward columns
def test_no_derivative_while_the_root_search_fails(rows):
    """A, B, then a failing search back at A: no older Jacobian, a matching value and gradient, then recovery."""
    term, problem = _axis_root_problem(rows, target=-1.0)  # root row is 1: a nonzero gradient
    step = 1.0e-2 * np.eye(problem.x0.size)[0]
    a, b = problem.x0 + step, problem.x0 + 2.0 * step
    value_a, grad_a = problem.value_and_grad(a)
    problem.value_and_grad(b)  # moves the one-entry value cache off A
    r_a, J_a = problem.residual(a), problem.residual_jac(a)  # the last Jacobian is A's again
    problem.residual(b)  # and the roots are B's

    term.fail = True
    assert np.all(problem.residual(a) >= 1.0e6)
    with pytest.raises(RuntimeError, match="root search failed"):
        problem.residual_jac(a)
    value, grad = problem.value_and_grad(a)  # the failed-solve pair: its slope is that of its own value
    h = 1.0e-3 * step
    slope = (problem.value_and_grad(a + h)[0] - problem.value_and_grad(a - h)[0]) / 2.0
    np.testing.assert_allclose(grad @ h, slope, rtol=1.0e-5)
    assert problem.fun(a) == value
    with pytest.raises(RuntimeError, match="starting point"):
        problem.value_and_grad(problem.x0)  # zero wall gradient there would read as converged

    term.fail = False
    calls = term.calls
    value, grad = problem.value_and_grad(a)
    assert term.calls > calls  # searched again, nothing held over
    np.testing.assert_allclose(value, value_a, rtol=1.0e-9)
    np.testing.assert_allclose(grad, grad_a, rtol=1.0e-7)
    np.testing.assert_allclose(problem.residual(a), r_a, rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(problem.residual_jac(a), J_a, rtol=1.0e-7)


def _evaluation(e, *names):
    return {name: np.asarray(getattr(e, attr)) for name, attr in names}


_VALUE, _GRAD = ("value", "value"), ("grad", "gradient")
_ROWS, _JAC = ("rows", "residual"), ("jac", "jacobian")


def _scalar(value, grad):
    return {"value": np.asarray(value), "grad": np.asarray(grad)}


# entry point: (call, what it gives while the root search fails, what it gives when the search fails only once)
_ENTRIES = {
    "fun": (lambda p, x: {"value": p.fun(x)}, "wall", "wall"),
    "J": (lambda p, x: {"value": p.J(x)}, "wall", "wall"),
    "grad": (lambda p, x: {"grad": p.grad(x)}, "wall", "wall"),
    "dJ": (lambda p, x: {"grad": p.dJ(x)}, "wall", "wall"),
    "value_and_grad": (lambda p, x: _scalar(*p.value_and_grad(x)), "wall", "wall"),
    "fun_and_grad": (lambda p, x: _scalar(*p.fun_and_grad(x)), "wall", "wall"),
    "compile_value_and_gradient": (lambda p, x: _evaluation(
        p.compile_value_and_gradient(x, progress=False), _VALUE, _GRAD), "wall", "wall"),
    "jax_value_and_grad": (lambda p, x: _scalar(*p.jax_value_and_grad(x)), "wall", "wall"),
    "grad of jax_fun": (lambda p, x: _scalar(*jax.value_and_grad(p.jax_fun)(jax.numpy.asarray(x))), "wall", "wall"),
    "residual": (lambda p, x: {"rows": p.residual(x)}, "penalty", "penalty"),
    "evaluate without derivatives": (lambda p, x: _evaluation(
        p.evaluate(x, derivatives=False), _VALUE, _ROWS), "penalty", "penalty"),
    "residual_jac": (lambda p, x: {"jac": p.residual_jac(x)}, "raises", "good"),  # it searches again by itself
    "residual_and_jac": (lambda p, x: dict(zip(("rows", "jac"), p.residual_and_jac(x))), "raises", "raises"),
    "compile_residual_and_jacobian": (lambda p, x: _evaluation(
        p.compile_residual_and_jacobian(x, progress=False), _ROWS, _JAC), "raises", "raises"),
    "evaluate": (lambda p, x: _evaluation(p.evaluate(x), _VALUE, _GRAD, _ROWS, _JAC), "raises", "raises"),
}


@pytest.fixture(scope="module")
def root_table():
    """One stand-in problem and its subproblem view, with what A gives while the search works and while it fails."""
    term, problem = _axis_root_problem(2, target=-1.0)
    step = 1.0e-2 * np.eye(problem.x0.size)[0]
    a, b = problem.x0 + step, problem.x0 + 2.0 * step
    value, grad = problem.value_and_grad(a)
    good = {"value": value, "grad": grad, "rows": problem.residual(a), "jac": problem.residual_jac(a)}
    problem.residual(b)
    term.fail = True
    wall = _scalar(*problem.value_and_grad(a))
    term.fail = False
    assert wall["value"] != value and not np.allclose(wall["grad"], grad)
    rows = np.full(2, 1.0e6)
    outcomes = {"good": good, "wall": wall, "penalty": {"rows": rows, "value": 0.5 * rows @ rows}}
    return term, (problem, problem.subproblem(active=problem.names)), a, b, outcomes


@pytest.mark.parametrize("entry", _ENTRIES)
def test_every_entry_point_follows_the_root_search(root_table, entry):
    """Success, failure, recovery, one single failure and the starting point, on the problem and on a view."""
    term, problems, a, b, outcomes = root_table
    call, failing, single = _ENTRIES[entry]

    def check(problem, x, outcome):
        if outcome == "raises":
            with pytest.raises(RuntimeError, match="root search failed"):
                call(problem, x)
            return
        for name, got in call(problem, x).items():
            np.testing.assert_allclose(got, outcomes[outcome][name], rtol=1.0e-7, atol=1.0e-9, err_msg=name)

    for problem in problems:
        term.fail = term.once = False
        check(problem, a, "good")
        problem.residual(b)  # the roots are B's: the next call at A searches again
        term.fail = True
        check(problem, a, failing)
        term.fail = False
        check(problem, a, "good")  # nothing held over from the failure
        problem.residual(b)
        term.once = True
        check(problem, a, single)
        assert not term.once
        check(problem, a, "good")
        problem.residual(b)
        term.fail = True
        with pytest.raises(RuntimeError, match="starting point"):
            call(problem, problem.x0)  # every entry point refuses a failed start
        term.fail = False


def test_probe_workers_split_the_jacobian_columns_without_changing_them(monkeypatch):
    """Column chunks run on threads return the single-program Jacobian."""
    import concurrent.futures

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(inp, ns_array=np.asarray([5]),
                              ftol_array=np.asarray([1.0e-10]), niter_array=np.asarray([1000]))
    pools = []

    class Pool(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, workers):
            pools.append(workers)
            super().__init__(workers)

    monkeypatch.setattr(opt, "concurrent", types.SimpleNamespace(
        futures=types.SimpleNamespace(ThreadPoolExecutor=Pool)))
    jacobians = {}
    for workers in (1, 2):
        problem = opt.VmecProblem.from_tuples(
            inp, [(opt.aspect_ratio, 0.0, 1.0), (opt.mean_iota, 0.0, 1.0)], max_mode=1,
            device="cpu", jacobian_batch_size=1, probe_workers=workers)
        assert problem.x0.size >= 2
        jacobians[workers] = problem.residual_jac(problem.x0)
    assert pools == ([2] if problem.x0.size % 2 == 0 else [])
    np.testing.assert_allclose(jacobians[2], jacobians[1], rtol=1e-10, atol=1e-12)


class _ScaledByRoot:
    """Toy ambipolar term with a constant root of 4: its derivative is wrong by that factor without the root."""

    ambipolar = True

    def roots(self, state, runtime):
        return (np.array([4.0]),)

    def residuals_state(self, state, runtime, roots=None):
        return state.R_cos[0, 0] * (1.0 if roots is None else roots[0][0])


@pytest.mark.parametrize("method", ["auto", "reverse_adjoint", "fallback"])
def test_reverse_derivatives_use_the_host_roots(method, monkeypatch):
    """The reverse adjoint (one row, on request, or as fallback) agrees with the forward columns and differences."""
    from vmex.core import optimize as core

    inp = VmecInput.from_file(DATA_DIR / "input.solovev")
    inp = inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    inp = dataclasses.replace(inp, ns_array=np.asarray([5]),
                              ftol_array=np.asarray([1.0e-8]), niter_array=np.asarray([1000]))
    terms = [(_ScaledByRoot().residuals_state, 0.0, 1.0), (opt.aspect_ratio, 0.0, 1.0)]
    terms = terms[:2 if method == "fallback" else 1]  # the fallback needs the forward lane first: two rows

    def build(method):
        return opt.VmecProblem.from_tuples(inp, terms, max_mode=1, device="cpu",
                                           implicit_jacobian_method=method)

    forward = build("block_tridiagonal")
    x = forward.x0 + 1.0e-2 * np.eye(forward.x0.size)[0]
    expected, rows = forward.residual_jac(x), forward.residual(x)
    central = np.stack([(forward.residual(x + h) - forward.residual(x - h)) / 2.0e-4
                        for h in 1.0e-4 * np.eye(x.size)], axis=1)
    np.testing.assert_allclose(expected, central, rtol=1.0e-4, atol=1.0e-8)

    problem = build("auto" if method == "fallback" else method)
    if method == "reverse_adjoint":
        # Preflight cached the seed solve, but no residual has populated the host state yet.
        seed_jac = problem.residual_jac(problem.x0)
        np.testing.assert_allclose(seed_jac, forward.residual_jac(forward.x0), rtol=1.0e-7, atol=1.0e-10)
    used = []
    if method == "fallback":  # the forward lane hands over to the reverse Jacobian
        def hand_over(jac, summary, *, jac_solver, reverse_candidate):
            used.append(True)
            return reverse_candidate(), True

        monkeypatch.setattr(core, "_select_host_jacobian", hand_over)
    np.testing.assert_allclose(problem.residual_jac(x), expected, rtol=1.0e-7, atol=1.0e-10)
    assert bool(used) == (method == "fallback")
    value, gradient = problem.value_and_grad(x)
    np.testing.assert_allclose(value, 0.5 * rows @ rows, rtol=1.0e-9)
    np.testing.assert_allclose(gradient, expected.T @ rows, rtol=1.0e-7)
