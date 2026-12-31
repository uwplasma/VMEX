"""Free boundary from the three plasma-vacuum interface conditions (:mod:`vmex.core.freeboundary_three_terms`).

Fast: the configuration, the input checks, the solver options and the net current.  One small vacuum case checks the
rows' implicit Jacobian against central differences, that the fit lowers the interface residuals, and the design
gradient of :class:`~vmex.core.freeboundary_three_terms_design.ThreeTermsDesign` against central differences of
re-solved roots at a large and a small coil step.  The search itself runs on a two-variable cost.  ``full``: Landreman-Paul QA in vacuum against NESTOR at the same
interior resolution, and at 0.5% beta with its fitted coils, scored on a grid finer than the fit's.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from essos.coils import Coils  # noqa: E402
from essos.fields import BiotSavart  # noqa: E402

import vmex as vj  # noqa: E402
from vmex import optimize as opt  # noqa: E402
from vmex.core import freeboundary_three_terms as ftt  # noqa: E402
from vmex.core import virtual_casing as vc  # noqa: E402
from vmex.core.errors import VmecConvergenceError  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def _deck(name, mpol, ns, ntor=None):
    """A bundled deck as a free-boundary boundary of ``mpol`` x ``ntor`` modes (the interior is two finer)."""
    ntor = mpol if ntor is None else ntor
    inp = vj.VmecInput.from_file(DATA / name).change_resolution(mpol=mpol, ntor=ntor, ntheta=2 * (mpol + 2) + 6,
                                                                nzeta=16)
    return replace(inp, lfreeb=True, mgrid_file="essos_coils(direct)", ns_array=np.array([ns]),
                   niter_array=np.array([5000]), ftol_array=np.array([1e-10]), delt=0.5)


def _coil_field(name):
    """A bundled ESSOS coil set's Biot-Savart field."""
    return BiotSavart(Coils.from_json(str(DATA / name)))


def _small_vacuum():
    """LP QA in vacuum with the boundary modes m <= 1, |n| <= 1 (interior 4 x 3), ns 7."""
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 2, 7, ntor=1), phiedge=-0.025, curtor=0.0,
                  am=np.zeros(21))
    return inp, _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")


def _report(inp, eq, field, grid=96):
    """The interface residuals of an equilibrium on a ``grid x grid`` interface."""
    data = vc.surface_field_data_from_state(inp, eq.solution, runtime=eq.solver_context, nphi=grid, ntheta=grid)
    return vc.PlasmaVacuumInterface.from_surface_data(data).report(field)


# ---------------------------------------------------------------------------
# configuration, inputs and solver options
# ---------------------------------------------------------------------------


def test_config_checks_its_settings():
    for bad, match in ((dict(grid=2), "grid"), (dict(max_steps=0), "max_steps")):
        with pytest.raises(ValueError, match=match):
            vj.ThreeTermsConfig(**bad)
    assert vj.ThreeTermsConfig() == vj.ThreeTermsConfig(grid=48, max_steps=100)


def test_edge_pressure_and_asymmetric_decks_are_refused():
    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    with pytest.raises(NotImplementedError, match="lasym"):
        ftt.solve_free_boundary_three_terms(replace(inp, lasym=True), external_field=lambda xyz: xyz)
    edge = replace(inp, pmass_type="power_series", am=np.array([1.0e3, -0.5e3] + [0.0] * 19))
    with pytest.raises(ValueError, match="edge pressure"):
        ftt.solve_free_boundary_three_terms(edge, external_field=lambda xyz: xyz)


def test_options_the_fit_does_not_have_are_refused(monkeypatch):
    """Position control, as an argument or in the deck, and the arguments the fit takes from the deck raise in both
    free-boundary solvers and in the fit itself.  ``position_control=False`` turns the deck's off."""
    from vmex.core import freeboundary

    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    held, options = replace(inp, lposition_control=True), dict(external_field=lambda xyz: xyz, three_terms=True)
    with pytest.raises(NotImplementedError, match="position control"):
        ftt.solve_free_boundary_three_terms(held, external_field=lambda xyz: xyz)
    for solve in (freeboundary.solve_free_boundary, vj.solve_free_boundary_multigrid):
        with pytest.raises(NotImplementedError, match="position control"):
            solve(inp, position_control=vj.PositionControl(), **options)
        with pytest.raises(NotImplementedError, match="position control"):
            solve(held, **options)
        with pytest.raises(NotImplementedError, match="gamma and tcon0 from the deck"):
            solve(inp, gamma=0.0, tcon0=0.5, **options)

    def first_solve(deck):
        raise InterruptedError

    monkeypatch.setattr("vmex.core.optimize.solve_equilibrium", first_solve)
    for solve in (freeboundary.solve_free_boundary, vj.solve_free_boundary_multigrid):
        with pytest.raises(InterruptedError):  # past every check
            solve(held, position_control=False, **options)


def test_interior_and_boundary_modes():
    """The interior is two modes finer in ``mpol`` and ``ntor``; the boundary unknowns are every mode of the deck,
    the pair ``(mpol - 1, ntor)``, which ``make_problem`` takes as ``max_mode``."""
    from vmex.core.optimize import _dof_modes

    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11, ntor=2)
    interior = ftt.interior_input(inp)
    assert (interior.mpol, interior.ntor) == (inp.mpol + 2, inp.ntor + 2)
    coarse = ftt.interior_input(replace(inp, ntheta=8, nzeta=6))
    assert (coarse.ntheta, coarse.nzeta) == (2 * coarse.mpol + 6, 2 * coarse.ntor + 4)
    automatic = ftt.interior_input(replace(inp, ntheta=0, nzeta=0))
    assert (automatic.ntheta, automatic.nzeta) == (0, 0)
    pair = (inp.mpol - 1, inp.ntor)
    assert _dof_modes(interior, pair) == _dof_modes(inp, pair) == _dof_modes(inp, 9)
    assert max(abs(n) for _, n in _dof_modes(interior, (2, 1))) == 1
    np.testing.assert_array_equal(opt.pack_boundary(interior, pair, vary_major_radius=True),
                                  opt.pack_boundary(inp, pair, vary_major_radius=True))


def test_solver_option_follows_the_deck(tmp_path):
    """``three_terms=``: an explicit configuration wins, ``True`` is the defaults, ``None`` follows the deck's
    ``LTHREE_TERMS`` and ``False`` disables it; the key round-trips through an INDATA file, and the NESTOR implicit
    differentiation refuses such a deck."""
    from vmex.core.freeboundary_implicit import make_free_boundary_config

    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    config = vj.ThreeTermsConfig(grid=16)
    assert ftt.resolve_three_terms(config, inp) is config
    assert ftt.resolve_three_terms(True, inp) == vj.ThreeTermsConfig()
    assert ftt.resolve_three_terms(None, inp) is None
    deck = replace(inp, lthree_terms=True)
    assert ftt.resolve_three_terms(None, deck) == vj.ThreeTermsConfig() and ftt.resolve_three_terms(False, deck) is None
    assert vj.VmecInput.from_file(deck.to_indata(tmp_path / "input.three")).lthree_terms
    assert not vj.VmecInput.from_file(inp.to_indata(tmp_path / "input.nestor")).lthree_terms
    with pytest.raises(NotImplementedError, match="LTHREE_TERMS"):
        make_free_boundary_config(deck, external_field=None)
    with pytest.raises(NotImplementedError, match="LTHREE_TERMS"):
        vj.solve_phiedge(deck, None, 1.0)


def test_single_grid_solve_dispatches_to_the_three_term_fit(monkeypatch):
    """``solve_free_boundary(three_terms=...)`` fits on its one grid, passes on whether an unconverged fit raises, and
    refuses an ``initial_state``."""
    from vmex.core import freeboundary, solver

    seen = {}

    def fake(inp, config, **kwargs):
        seen.update(config=config, **kwargs)
        return "result"

    monkeypatch.setattr(ftt, "_on_ladder", fake)
    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    resolution = solver.resolution_from_input(inp, ns=9)
    assert freeboundary.solve_free_boundary(inp, resolution=resolution, external_field="field", three_terms=True,
                                            ftol=1e-9, max_iterations=77) == "result"
    assert (seen["ns_array"], seen["ftol_array"], seen["niter_array"]) == ([9], [1e-9], [77])
    assert seen["raise_unconverged"] is True
    freeboundary.solve_free_boundary(inp, external_field="field", three_terms=True, error_on_no_convergence=False)
    assert (seen["ns_array"], seen["ftol_array"], seen["niter_array"]) == ([11], [1e-10], [5000])
    assert seen["raise_unconverged"] is False
    with pytest.raises(NotImplementedError, match="deck boundary"):
        freeboundary.solve_free_boundary(inp, external_field="field", three_terms=True, initial_state=object())


def test_a_fit_at_its_step_limit_raises():
    """A real fit that runs out of steps before its root is refused by the solver."""
    inp, field = _small_vacuum()
    with pytest.raises(VmecConvergenceError, match="did not converge in 1 steps"):
        vj.solve_free_boundary(inp, external_field=field, three_terms=vj.ThreeTermsConfig(grid=12, max_steps=1))


def test_an_mgrid_table_is_read_tricubically(monkeypatch):
    """Virtual casing samples the field between the table's planes, so the fit never reads one trilinearly."""
    table = np.zeros((1, 4, 4, 4))
    field = vj.MgridField(br=table, bp=table, bz=table, extcur=np.ones(1), rmin=0.5, rmax=1.5, zmin=-0.5, zmax=0.5,
                          nfp=2)
    seen = []

    def fake(inp, field_from_parameters, config, **kwargs):
        seen.append(field_from_parameters(None))
        raise InterruptedError

    monkeypatch.setattr(ftt, "InterfaceFit", fake)
    with pytest.raises(InterruptedError):
        ftt.solve_free_boundary_three_terms(_deck("input.LandremanPaul2021_QA_lowres", 3, 11), external_field=field)
    assert (field.order, seen[0].order) == (1, 3)


# ---------------------------------------------------------------------------
# the search, on the rows r(b) = (b_0, bend b_1^2 - height, floor), by default (b_0, b_1^2 - 1, 0.1): minima at
# b = (0, +-1), a saddle at (0, 0)
# ---------------------------------------------------------------------------


class _TwoVariableFit(ftt.InterfaceFit):
    """:meth:`InterfaceFit.root` on two variables."""

    def __init__(self, max_steps=100, bend=1.0, height=1.0, floor=0.1):
        self.config, self.scales, self.measured = vj.ThreeTermsConfig(max_steps=max_steps), np.ones(2), []
        self.bend, self.height, self.floor = bend, height, floor

    def cost(self, b, x):
        return self.linearize(b, x).cost

    def linearize(self, b, x):
        r = np.array([b[0], self.bend * b[1]**2 - self.height, self.floor])
        J = np.array([[1.0, 0.0], [0.0, 2.0 * self.bend * b[1]], [0.0, 0.0]])
        return SimpleNamespace(b=np.array(b), r=r, J=J, cost=0.5 * float(r @ r), gradient=J.T @ r)

    def measure_curvature(self, point, x):
        self.measured.append(point.b)
        return np.diag([0.0, 2.0 * self.bend * point.r[1]])

    def retract(self, b, p):
        return b + p


def test_search_ends_at_a_minimum_and_leaves_a_saddle():
    """From a far start, from the saddle, from next to it, where the Newton step is tiny, and along the line where the
    gradient leads to it; with the exact curvature of the start and without."""
    for start in ([0.5, 3.0], [0.0, 0.0], [0.0, 1e-7], [0.3, 0.0]):
        for measured in (False, True):
            fit = _TwoVariableFit()
            S = fit.measure_curvature(fit.linearize(start, None), None) if measured else 0.0
            root = fit.root(np.array(start), None, S)
            assert root.converged, (start, measured)
            np.testing.assert_allclose(np.abs(root.point.b), [0.0, 1.0], atol=1e-9)
            np.testing.assert_allclose(root.S, 0.0, atol=1e-4)
    assert not _TwoVariableFit(max_steps=2).root(np.array([0.5, 3.0]), None).converged


def test_search_converges_where_the_rows_vanish():
    """At an irrational root the rows end at their rounding, and the cost at the square of it."""
    for start in ([0.5, 3.0], [0.0, 1e-3], [0.0, np.sqrt(2.0)]):
        root = _TwoVariableFit(height=2.0, floor=0.0).root(np.array(start), None)
        assert root.converged and root.point.cost < 1e-28, start
        np.testing.assert_allclose(np.abs(root.point.b), [0.0, np.sqrt(2.0)], atol=1e-12)


def test_search_learns_the_noise_of_the_cost():
    """No trial's cost is low enough here, as if the rows were noisier than ``ROW_NOISE``.  A step this short can only
    fail by noise, so the gradient takes over and the search still ends at the minimum."""
    fit = _TwoVariableFit()
    fit.cost = lambda b, x: fit.linearize(b, x).cost + 1e-11
    root = fit.root(np.array([1e-6, 1.0]), None)
    assert root.converged and root.nfev < 10
    np.testing.assert_allclose(root.point.b, [0.0, 1.0], atol=1e-10)


def test_search_forgets_the_last_step_when_the_curvature_is_measured_again():
    """The slope is ``b_1`` up to 1.9e-5 and twice as steep beyond.  The first Newton step, 1.45e-5, ends at 9.5e-6,
    where the curvature is measured again.  The next step is more than half as long and below ``S_RANGE``, but it goes
    to the minimum: only two steps with the same curvature show the gradient's noise."""
    fit, bend = _TwoVariableFit(), 1.9e-5

    def linearize(b, x):  # rows so large that their noise hides every step
        slope = np.array([b[0], b[1] + max(b[1] - bend, 0.0)])
        return SimpleNamespace(b=np.array(b), r=np.array([1e3]), J=np.zeros((1, 2)), cost=5e5, gradient=slope)

    def measure_curvature(point, x):
        fit.measured.append(point.b[1])
        return np.diag([1.0, 2.0 if point.b[1] > bend else 1.0])

    fit.linearize, fit.measure_curvature = linearize, measure_curvature
    root = fit.root(np.array([0.0, 2.4e-5]), None)
    assert root.converged
    np.testing.assert_allclose(fit.measured, [2.4e-5, 9.5e-6], rtol=1e-9)
    np.testing.assert_allclose(root.point.b, 0.0, atol=1e-15)


def test_search_gives_up_without_a_minimum():
    """The rows do not depend on ``b_1``: the curvature is 0 there, and the search ends after the other direction
    without dividing by it."""
    for start in ([0.5, 3.0], [0.0, 0.0]):
        with np.errstate(divide="raise", invalid="raise"):
            root = _TwoVariableFit(bend=0.0).root(np.array(start), None)
        assert not root.converged and "not a minimum" in root.stop and root.njev <= 5
        np.testing.assert_allclose(root.point.b, [0.0, start[1]], atol=1e-12)


def test_trust_region_step_is_the_minimizer():
    """No step in the region has a lower model than the one returned, whose decrease is that model's and positive, for
    positive, zero and negative curvatures, with and without a gradient along the lowest."""
    rng = np.random.default_rng(0)
    others = rng.standard_normal((3, 4000))
    others *= rng.random(4000) ** (1.0 / 3.0) / np.linalg.norm(others, axis=0)
    for lowest in (1.0, 1e-9, 0.0, -1e-9, -2.0):
        for slope in (1.0, 1e-14, 0.0):
            curvature, gradient, radius = np.array([lowest, 2.0, 30.0]), np.array([slope, 0.3, -0.1]), 0.05
            c, decrease = ftt._trust_region_step(curvature, gradient, radius)
            model = lambda c: gradient @ c + 0.5 * curvature @ c**2  # noqa: E731
            assert np.linalg.norm(c) <= radius * (1.0 + 1e-9) and decrease > 0.0
            assert decrease == pytest.approx(-model(c), rel=1e-9)
            assert model(c) <= model(radius * others).min() + 1e-15, (lowest, slope)
    c, decrease = ftt._trust_region_step(np.array([-2.0, 1.0]), np.zeros(2), 0.1)
    assert abs(c[0]) == pytest.approx(0.1) and decrease == pytest.approx(0.01)


def test_search_stops_when_every_step_fails():
    """No boundary but the start has an equilibrium: the region shrinks to nothing, long before ``max_steps``, and the
    failures cost no curvature."""
    fit = _TwoVariableFit()
    fit.cost = lambda b, x: np.inf
    root = fit.root(np.array([0.0, 0.5]), None)
    assert not root.converged and "no step" in root.stop
    assert root.nfev < 50 and root.njev == 1 and not fit.measured


# ---------------------------------------------------------------------------
# the rows' pieces
# ---------------------------------------------------------------------------


def test_net_current():
    """``G`` of a purely toroidal 1/R field is its ``R B_phi`` around any axis loop, to rounding with the exact
    tangent."""
    class Toroidal:
        def b_cyl(self, r, phi, z):
            return 0.0 * r, 0.7 / r, 0.0 * z

    wout = SimpleNamespace(raxis_cc=np.array([1.0, 0.1]), zaxis_cs=np.array([0.0, -0.05]), nfp=2)
    assert float(ftt._net_current(Toroidal(), *ftt._axis_loop(wout))) == pytest.approx(0.7, rel=1e-12)


# ---------------------------------------------------------------------------
# a small vacuum case
# ---------------------------------------------------------------------------


def test_curvature_products_are_exact_and_take_the_memory_of_one_direction():
    """The curvature of the explicit rows matches central differences of their gradient, and its peak memory does not
    grow with the number of directions."""
    inp, field = _small_vacuum()
    fit, x = ftt.InterfaceFit(inp, lambda _: field, vj.ThreeTermsConfig(grid=12)), jnp.zeros(0)
    q = fit.data(fit.x0)
    r = fit.rows(q, x)
    rng = np.random.default_rng(0)
    Q = jnp.asarray(rng.standard_normal((q.size, 8))) * jnp.abs(q).max() * 1e-3
    h = 1e-3
    products = [(fit._grad_q(q + h * dq, x, r) - fit._grad_q(q - h * dq, x, r)) / (2.0 * h) for dq in Q.T]
    expected = np.asarray(Q.T @ jnp.stack(products, axis=1))
    np.testing.assert_allclose(fit._row_curvature(q, Q, x, r), expected, atol=1e-5 * np.abs(expected).max(), rtol=0.0)

    def memory(directions):
        return fit._row_curvature.lower(q, Q[:, :directions], x, r).compile().memory_analysis().temp_size_in_bytes

    assert memory(8) < 1.5 * memory(1)


def test_small_vacuum_rows_jacobian_and_fit():
    """The rows' implicit Jacobian matches central differences of the rows through full equilibrium solves; the fit
    lowers B.n and the sheet current of the deck's own equilibrium, at the interior's resolution with the deck's
    boundary modes only."""
    inp, field = _small_vacuum()
    config, x = vj.ThreeTermsConfig(grid=12), jnp.zeros(0)
    fit = ftt.InterfaceFit(inp, lambda _: field, config)
    b = fit.x0
    J = fit.linearize(b, x).J
    rows = lambda b: np.asarray(fit.rows(fit.data(b), x))  # noqa: E731
    for j, h in ((0, 1e-5), (b.size - 1, 1e-6)):
        e = np.zeros_like(b)
        e[j] = h
        fd = (rows(b + e) - rows(b - e)) / (2.0 * h)
        # the columns are certified to jacobian_adjoint_tol = 1e-4, the trials solved to ftol 1e-10
        error = np.linalg.norm(J[:, j] - fd) / np.linalg.norm(fd)
        assert error <= 1e-3, (j, error)

    # a boundary without an equilibrium has no data, and its cost is never the lower one
    flat = b.copy()
    flat[-4:] = 0.0  # every ZBS
    assert fit.data(flat) is None and fit.cost(flat, x) == np.inf and np.isfinite(fit.cost(b, x))
    with pytest.raises(VmecConvergenceError, match="no converged"):
        fit.linearize(flat, x)

    deck = fit.deck
    start = _report(deck, opt.solve_equilibrium(deck), field)
    result = ftt.solve_free_boundary_three_terms(inp, config, external_field=field)
    end = _report(result.input, result.equilibrium, field)
    assert end.normal < start.normal and end.sheet_current < start.sheet_current
    assert (result.input.mpol, result.input.ntor) == (inp.mpol + 2, inp.ntor + 2)
    m, n = np.meshgrid(np.arange(result.input.mpol), np.arange(-result.input.ntor, result.input.ntor + 1))
    outside = (m > inp.mpol - 1) | (np.abs(n) > inp.ntor)
    assert not np.any(np.asarray(result.input.rbc)[outside]) and not np.any(np.asarray(result.input.zbs)[outside])


def test_plasma_field_columns_match_one_tangent_at_a_time():
    """The plasma field's derivative along many tangents in one pass, which the fit's Jacobian takes, is that of
    :func:`~vmex.core.virtual_casing.plasma_field_on_boundary` along each."""
    inp, _ = _small_vacuum()
    eq = opt.solve_equilibrium(ftt.interior_input(replace(inp, lfreeb=False, mgrid_file="NONE")))
    surface = vc.surface_field_data_from_state(eq.inp, eq.state, runtime=eq.runtime, nphi=8, ntheta=8)
    precision = vc.plan_vc_precision(surface, digits=4, quad_nt=4 * 8 * int(inp.nfp), quad_np=2 * 8)
    point = jnp.asarray(surface.gamma), jnp.asarray(surface.B_total)
    rng = np.random.default_rng(0)  # eight tangents: the package takes up to six one at a time
    tangents = tuple(jnp.asarray(rng.standard_normal((8,) + p.shape)) * 1e-2 for p in point)

    def field(gamma, B_total):
        return vc.plasma_field_on_boundary(replace(surface, gamma=gamma, B_total=B_total), digits=4,
                                           precision=precision)

    each = jax.jit(lambda t: jax.lax.map(lambda t: jax.jvp(field, point, t)[1], t))(tangents)
    together = vc.plasma_field_columns(*point, *tangents, nfp=int(inp.nfp), digits=4, precision=precision)
    np.testing.assert_allclose(together, each, rtol=0.0, atol=1e-9 * float(jnp.max(jnp.abs(each))))


@pytest.fixture(scope="module")
def coil_design():
    """A design on the small vacuum case, along one direction of the coil currents and shapes."""
    from vmex.core.freeboundary_three_terms_design import ThreeTermsDesign

    inp, _ = _small_vacuum()
    coils = Coils.from_json(str(DATA / "ESSOS_biot_savart_LandremanPaulQA.json"))
    dofs = jnp.concatenate([jnp.asarray(coils.dofs_curves).ravel(), jnp.asarray(coils.dofs_currents)])
    rng = np.random.default_rng(0)
    direction = rng.standard_normal(dofs.size) * np.abs(np.asarray(dofs)) * 1e-2

    def field_from_parameters(t):
        return BiotSavart(coils.with_dofs(dofs + t[0] * jnp.asarray(direction)))

    def objective(state, runtime, t):
        return opt.aspect_ratio(state, runtime) + 10.0 * opt.mean_iota(state, runtime)

    return ThreeTermsDesign(inp, field_from_parameters, objective, vj.ThreeTermsConfig(grid=12))


def test_small_vacuum_design_gradient(coil_design, monkeypatch):
    """The design gradient at the gauge-free root matches central differences of the objective at re-solved roots, at a
    small coil step too, where the cost barely changes.  A repeated point is served from the cache, unless ``start``
    was set elsewhere, whose fit then starts without the last root's curvature."""
    design = coil_design
    _, gradient = design.value_and_grad(np.zeros(1))
    assert design.best.result.converged
    start = design.start.copy()

    def value(t):  # every root from the same start
        design.start = start
        return design.value_and_grad(np.array([t]))[0]

    for h in (1e-3, 1e-2):
        plus, minus = value(h), value(-h)
        assert gradient[0] == pytest.approx((plus - minus) / (2.0 * h), rel=1e-4), h

    x, fits = np.array([-h]), []
    root = design.fit.root(design.start, jnp.asarray(x))
    monkeypatch.setattr(design.fit, "root", lambda b, x, S, **kwargs: fits.append((b.copy(), S)) or root)
    assert design.value_and_grad(x)[0] == minus and not fits
    design.start = design.fit.x0.copy()
    assert design.value_and_grad(x)[0] == pytest.approx(minus, rel=1e-6)
    (b, S), = fits
    assert np.array_equal(b, design.fit.x0) and np.all(S == 0.0)


def test_failed_coil_trials_get_the_penalty(coil_design, monkeypatch):
    """A coil fit that runs out of steps raises on the first trial.  Later, it, an equilibrium without a certified
    derivative and a gradient that is not finite warn and get the penalty that rises from the best root, above every
    value so far, and none is cached or replaces the best trial.  Any other error, such as the GPU running out of
    memory, is raised.  The objective here is larger than the penalty's own height."""
    from vmex.core.freeboundary_three_terms_design import PENALTY

    design, h = coil_design, 1e-2
    config, short, base = design.fit.config, replace(design.fit.config, max_steps=1), design._objective

    def scaled(b, x):
        (value, status), gradient = base(b, x)
        return (300.0 * value, status), jax.tree.map(lambda g: 300.0 * g, gradient)

    monkeypatch.setattr(design, "_objective", scaled)
    design.start, design.best, design._last, design._highest = design.fit.x0.copy(), None, None, -np.inf
    monkeypatch.setattr(design.fit, "config", short)
    assert not design.fit.root(design.start, jnp.zeros(1)).converged  # a real fit at its limit
    with pytest.raises(VmecConvergenceError, match="did not converge in 1 steps"):
        design.value_and_grad(np.zeros(1))

    monkeypatch.setattr(design.fit, "config", config)
    value, _ = design.value_and_grad(np.zeros(1))
    best, root = design.best, design.start
    assert best.result.converged and best.value == value > PENALTY

    def assert_penalty():
        with pytest.warns(RuntimeWarning, match="coil trial failed"):
            penalty, slope = design.value_and_grad(np.array([h]))
        assert penalty > value
        assert (penalty, slope[0]) == pytest.approx((value + PENALTY * (1.0 + h**2), 2.0 * PENALTY * h))
        assert design.best is best

    design.start = design.fit.x0.copy()  # far enough from the root for one step to fall short
    monkeypatch.setattr(design.fit, "config", short)
    assert_penalty()
    monkeypatch.setattr(design.fit, "config", config)
    design.start = root

    def uncertified(b, x):
        (value, _), gradient = scaled(b, x)
        return (value, jnp.int32(1)), gradient

    def out_of_memory(*args):
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate")

    for name, failure in (("_objective", uncertified), ("_pullback", lambda *args: jnp.full(1, jnp.nan))):
        with monkeypatch.context() as patch:
            patch.setattr(design, name, failure)
            assert_penalty()
    with monkeypatch.context() as patch:
        patch.setattr(design, "_pullback", out_of_memory)
        with pytest.raises(RuntimeError, match="Out of memory"):
            design.value_and_grad(np.array([h]))
    trial, gradient = design.value_and_grad(np.array([h]))
    assert trial == pytest.approx(value, rel=1e-3) and np.all(np.isfinite(gradient))
    assert design.best.value == min(value, trial)


# ---------------------------------------------------------------------------
# full: the free boundary itself
# ---------------------------------------------------------------------------


def _nestor(inp, field):
    """NESTOR's free boundary of ``inp`` as a fixed-boundary deck at the interior's resolution, and its
    equilibrium."""
    free = vj.solve_free_boundary_multigrid(inp, external_field=field)
    lcfs = vj.VmecInput.from_wout(vj.wout_from_result(inp, free))
    deck = ftt.interior_input(replace(inp, lfreeb=False, rbc=lcfs.rbc, zbs=lcfs.zbs, raxis_c=lcfs.raxis_c,
                                      zaxis_s=lcfs.zaxis_s))
    return deck, opt.solve_equilibrium(deck)


def _lcfs_distance(w, w0, nphi=5, ntheta=361):
    """Largest distance from ``w``'s last closed surface to ``w0``'s over a few toroidal planes, in metres."""
    theta, fine, worst = np.linspace(0, 2 * np.pi, ntheta), np.linspace(0, 2 * np.pi, 20 * ntheta), 0.0
    for phi in np.linspace(0, np.pi / int(w.nfp), nphi):
        def rz(x, theta):
            angle = np.outer(theta, np.asarray(x.xm)) - np.asarray(x.xn) * phi
            return np.cos(angle) @ np.asarray(x.rmnc)[-1], np.sin(angle) @ np.asarray(x.zmns)[-1]
        (R, Z), (R0, Z0) = rz(w, theta), rz(w0, fine)
        worst = max(worst, float(np.max(np.min(np.hypot(R[:, None] - R0[None], Z[:, None] - Z0[None]), axis=1))))
    return worst


@pytest.mark.full
def test_vacuum_free_boundary_agrees_with_nestor():
    """In vacuum the free boundary is a flux surface of the coil field alone, so both methods find it.

    NESTOR runs at the deck's resolution (boundary and interior 4 x 4; at 6 x 6 it stops short of ftol 1e-10 within
    30000 iterations here), and its boundary, which has the fit's modes, is re-solved at the interior's resolution
    (6 x 6), so both are scored on one interior and on a 96 x 96 interface, twice the fit's grid.  From the deck and
    from NESTOR's boundary alike the fit ends with B.n and the sheet current below NESTOR's, within 5 mm of NESTOR's
    boundary and with the same rotational transform on axis and at the edge to 3e-3.
    """
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 4, 25), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")
    nestor_deck, nestor = _nestor(inp, field)
    before = _report(nestor_deck, nestor, field)
    # outside the plasma the toroidal circulation is the coils' alone: the edge R B_phi is the axis loop's G
    G_coil = float(ftt._net_current(field, *ftt._axis_loop(nestor.wout)))
    np.testing.assert_allclose(abs(G_coil), abs(float(nestor.wout.rbtor)), rtol=1e-3)
    for start in (None, nestor_deck):
        fit = ftt.solve_free_boundary_three_terms(inp, external_field=field, initial_boundary=start)
        after = _report(fit.input, fit.equilibrium, field)
        assert fit.converged and after.normal < before.normal and after.sheet_current < before.sheet_current
        assert _lcfs_distance(fit.equilibrium.wout, nestor.wout) < 5e-3
        np.testing.assert_allclose(np.asarray(fit.equilibrium.wout.iotaf)[[0, -1]],
                                   np.asarray(nestor.wout.iotaf)[[0, -1]], atol=3e-3)


@pytest.mark.full
def test_solver_option_writes_a_wout_at_the_interior_resolution():
    """``three_terms=`` of the multigrid solver returns the fitted boundary's equilibrium, whose wout has the
    interior's modes, and lowers B.n and the sheet current of the deck's own equilibrium."""
    inp, field = _small_vacuum()
    interior = replace(ftt.interior_input(inp), lfreeb=False)
    design = _report(interior, opt.solve_equilibrium(interior), field)
    result = vj.solve_free_boundary_multigrid(inp, external_field=field,
                                              three_terms=vj.ThreeTermsConfig(grid=12))
    fit = result.three_terms
    assert result.vacuum is None and result.converged == fit.converged
    wout = vj.wout_from_result(inp, result)
    assert (int(wout.mpol), int(wout.ntor)) == (inp.mpol + 2, inp.ntor + 2)
    assert fit.residuals.normal < design.normal and fit.residuals.sheet_current < design.sheet_current


@pytest.mark.full
def test_finite_beta_free_boundary_lowers_every_residual():
    """LP QA at 0.5% beta with its fitted coils: every residual, scored on a 96 x 96 interface, falls below a
    quarter of the design's, and the sheet current below 1.5e-3."""
    inp = _deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 4, 25)
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json")
    interior = replace(ftt.interior_input(inp), lfreeb=False)
    design = _report(interior, opt.solve_equilibrium(interior), field)
    fit = ftt.solve_free_boundary_three_terms(inp, external_field=field)
    after = _report(fit.input, fit.equilibrium, field)
    assert fit.converged
    for name in ("normal", "pressure", "sheet_current"):
        assert getattr(after, name) < 0.25 * getattr(design, name), name
    assert after.sheet_current < 1.5e-3
