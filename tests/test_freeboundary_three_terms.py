"""Free boundary from the three plasma-vacuum interface conditions (:mod:`vmex.core.freeboundary_three_terms`).

Fast: the configuration, the input checks, the solver options, the normal subspace and the net current.  One small
vacuum case checks the rows' implicit Jacobian against central differences, that the fit lowers the interface
residuals, and the design gradient of :class:`~vmex.core.freeboundary_three_terms_design.ThreeTermsDesign` against
central differences of re-solved roots.  ``full``: Landreman-Paul QA in vacuum against NESTOR at the same interior
resolution, and at 0.5% beta with its fitted coils, scored on a grid finer than the fit's.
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
    for bad, match in ((dict(grid=2), "grid"), (dict(max_nfev=0), "max_nfev"), (dict(ftol=0.0), "positive")):
        with pytest.raises(ValueError, match=match):
            vj.ThreeTermsConfig(**bad)
    assert vj.ThreeTermsConfig() == vj.ThreeTermsConfig(grid=48, ftol=1e-4, max_nfev=60)


def test_edge_pressure_and_asymmetric_decks_are_refused():
    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    with pytest.raises(NotImplementedError, match="lasym"):
        ftt.solve_free_boundary_three_terms(replace(inp, lasym=True), external_field=lambda xyz: xyz)
    edge = replace(inp, pmass_type="power_series", am=np.array([1.0e3, -0.5e3] + [0.0] * 19))
    with pytest.raises(ValueError, match="edge pressure"):
        ftt.solve_free_boundary_three_terms(edge, external_field=lambda xyz: xyz)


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


def test_single_grid_solve_dispatches_to_the_three_term_fit(monkeypatch):
    """``solve_free_boundary(three_terms=...)`` fits on its one grid, raises on a fit that did not converge, and
    refuses an ``initial_state``."""
    from vmex.core import freeboundary, solver

    seen = {}

    def fake(inp, config, **kwargs):
        seen.update(config=config, **kwargs)
        return SimpleNamespace(converged=seen.get("converged", True), three_terms=SimpleNamespace(message="m"))

    monkeypatch.setattr(ftt, "_on_ladder", fake)
    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    resolution = solver.resolution_from_input(inp, ns=9)
    assert freeboundary.solve_free_boundary(inp, resolution=resolution, external_field="field", three_terms=True,
                                            ftol=1e-9, max_iterations=77).converged
    assert (seen["ns_array"], seen["ftol_array"], seen["niter_array"]) == ([9], [1e-9], [77])
    freeboundary.solve_free_boundary(inp, external_field="field", three_terms=True)
    assert (seen["ns_array"], seen["ftol_array"], seen["niter_array"]) == ([11], [1e-10], [5000])
    seen["converged"] = False
    with pytest.raises(VmecConvergenceError, match="three-term free boundary did not converge"):
        freeboundary.solve_free_boundary(inp, resolution=resolution, external_field="field", three_terms=True)
    with pytest.raises(NotImplementedError, match="deck boundary"):
        freeboundary.solve_free_boundary(inp, external_field="field", three_terms=True, initial_state=object())


# ---------------------------------------------------------------------------
# the rows' pieces
# ---------------------------------------------------------------------------


def _circle_deck():
    """A circular torus (R0 = 1, a = 0.3) as a boundary of the modes m <= 2, |n| <= 2."""
    inp = vj.VmecInput.from_file(DATA / "input.LandremanPaul2021_QA_lowres").change_resolution(mpol=3, ntor=2)
    rbc, zbs = np.zeros_like(inp.rbc), np.zeros_like(inp.zbs)
    rbc[2, 0], rbc[2, 1], zbs[2, 1] = 1.0, 0.3, 0.3
    return replace(inp, rbc=rbc, zbs=zbs)


def test_normal_basis_and_net_current():
    """On a circular torus a first-order relabelling (``theta -> theta + e sin theta``) moves no point off the surface
    and is outside the normal subspace, a change of the minor radius is inside it, and every kept direction has a
    normal share of at least ``NORMAL_SHARE``.  ``G`` of a purely toroidal 1/R field is its ``R B_phi`` around any
    axis loop, to rounding with the exact tangent."""
    inp, mode = _circle_deck(), (2, 2)
    pack = lambda deck: opt.pack_boundary(deck, mode, vary_major_radius=True)  # noqa: E731
    b, scales = pack(inp), opt._ess_scale(inp, mode, 1.2, vary_major_radius=True)

    def change(entries):  # the coordinates of a boundary change {(n, m): (dRBC, dZBS)}
        rbc, zbs = np.array(inp.rbc), np.array(inp.zbs)
        for (n, m), (dr, dz) in entries.items():
            rbc[n + inp.ntor, m] += dr
            zbs[n + inp.ntor, m] += dz
        return pack(replace(inp, rbc=rbc, zbs=zbs)) - b

    # theta -> theta + e sin theta: dR = -0.3 e sin^2 theta, dZ = 0.3 e sin theta cos theta, along the circle
    relabel = change({(0, 0): (-0.15, 0.0), (0, 2): (0.15, 0.15)})
    radius = change({(0, 1): (1.0, 1.0)})  # dR = cos theta, dZ = sin theta, along the normal
    T = ftt.normal_basis(inp, b, mode, scales)
    A, B = ftt._displacement_metrics(inp, b, mode)
    shares = np.sqrt(np.einsum("ik,ij,jk->k", T, A, T) / np.einsum("ik,ij,jk->k", T, B, T))
    assert np.all(shares >= ftt.NORMAL_SHARE - 1e-12) and 0 < T.shape[1] < b.size
    assert abs(relabel @ A @ relabel) < 1e-12 * (relabel @ B @ relabel)
    assert np.max(np.abs(relabel @ B @ T)) < 1e-10 * np.sqrt(relabel @ B @ relabel) * np.max(np.abs(T))
    coefficients = np.linalg.lstsq(T, radius, rcond=None)[0]
    assert np.linalg.norm(T @ coefficients - radius) < 1e-10 * np.linalg.norm(radius)

    class Toroidal:
        def b_cyl(self, r, phi, z):
            return 0.0 * r, 0.7 / r, 0.0 * z

    wout = SimpleNamespace(raxis_cc=np.array([1.0, 0.1]), zaxis_cs=np.array([0.0, -0.05]), nfp=2)
    assert float(ftt._net_current(Toroidal(), *ftt._axis_loop(wout))) == pytest.approx(0.7, rel=1e-12)


# ---------------------------------------------------------------------------
# a small vacuum case
# ---------------------------------------------------------------------------


def test_small_vacuum_stage_timing():
    """Timing preserves the root bit for bit and separates the initial cost from SciPy evaluations."""
    inp, field = _small_vacuum()
    x = jnp.zeros(0)

    def solve(timing):
        config = vj.ThreeTermsConfig(grid=12, max_nfev=8, timing=timing)
        model = ftt.InterfaceFit(inp, lambda _: field, config)
        fit = model.root(model.x0, x)
        return fit.x, model.result(fit, x)

    b, plain = solve(False)
    timed_b, timed = solve(True)
    assert b.tobytes() == timed_b.tobytes() and plain.cost.hex() == timed.cost.hex()
    assert (plain.nfev, plain.njev) == (timed.nfev, timed.njev)
    assert not plain.stage_counts and not plain.stage_seconds
    counts = timed.stage_counts
    assert counts["residuals"] == timed.nfev
    assert counts["jacobians"] == counts["data_jacobian"] == timed.njev
    assert counts["data"] == 1 + timed.nfev + timed.njev
    assert counts["probes"] == 2 * b.size * counts["fresh_S"] > 0
    assert counts["equilibria"] >= counts["probes"]
    for stage in ("equilibria", "data", "data_jacobian", "rows", "jacobians", "fresh_S", "pullback", "probes"):
        assert 0 < timed.stage_seconds[stage] <= timed.stage_seconds["total"]


def test_small_vacuum_rows_jacobian_and_fit():
    """The rows' implicit Jacobian matches central differences of the rows through full equilibrium solves; the fit
    lowers B.n and the sheet current of the deck's own equilibrium, at the interior's resolution with the deck's
    boundary modes only."""
    inp, field = _small_vacuum()
    config, x = vj.ThreeTermsConfig(grid=12, max_nfev=8), jnp.zeros(0)
    fit = ftt.InterfaceFit(inp, lambda _: field, config)
    b = fit.x0
    J = fit.jacobian(b, x)
    for j, h in ((0, 1e-5), (b.size - 1, 1e-6)):
        e = np.zeros_like(b)
        e[j] = h
        fd = (fit.residuals(b + e, x) - fit.residuals(b - e, x)) / (2.0 * h)
        # the columns are certified to jacobian_adjoint_tol = 1e-4, the trials solved to ftol 1e-10
        error = np.linalg.norm(J[:, j] - fd) / np.linalg.norm(fd)
        assert error <= 1e-3, (j, error)

    deck = fit.deck
    start = _report(deck, opt.solve_equilibrium(deck), field)
    result = ftt.solve_free_boundary_three_terms(inp, config, external_field=field)
    end = _report(result.input, result.equilibrium, field)
    assert end.normal < start.normal and end.sheet_current < start.sheet_current
    assert (result.input.mpol, result.input.ntor) == (inp.mpol + 2, inp.ntor + 2)
    m, n = np.meshgrid(np.arange(result.input.mpol), np.arange(-result.input.ntor, result.input.ntor + 1))
    outside = (m > inp.mpol - 1) | (np.abs(n) > inp.ntor)
    assert not np.any(np.asarray(result.input.rbc)[outside]) and not np.any(np.asarray(result.input.zbs)[outside])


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

    return ThreeTermsDesign(inp, field_from_parameters, np.zeros(1), objective, vj.ThreeTermsConfig(grid=12))


def test_small_vacuum_design_gradient(coil_design, monkeypatch):
    """The design gradient at the gauge-free root matches central differences of the objective at re-solved roots,
    and a repeated point is served from the cache."""
    design = coil_design
    _, gradient = design.value_and_grad(np.zeros(1))
    assert design.last.converged
    start = design.start.copy()

    def value(t):  # each root from the same start: a root is placed only to the rows' noise floor
        design.start = start
        return design.value_and_grad(np.array([t]))[0]

    h = 1e-2
    plus, minus = value(h), value(-h)
    assert gradient[0] == pytest.approx((plus - minus) / (2.0 * h), rel=1e-5)

    monkeypatch.setattr(design.fit, "root", None)  # a repeated point needs no fit
    assert design.value_and_grad(np.array([-h]))[0] == minus


def test_failed_coil_trials_get_the_wall(coil_design, monkeypatch):
    """A coil fit that runs out of Newton steps raises on the first trial.  Later, it and a gradient that is not
    finite get the wall rising from the last root, and neither is cached or moves that root."""
    from vmex.core.freeboundary_three_terms_design import WALL

    design, h, steps = coil_design, 1e-2, ftt.NEWTON_STEPS
    design.start, design.last, design._cache = design.fit.x0.copy(), None, None
    monkeypatch.setattr(ftt, "NEWTON_STEPS", 1)
    assert not design.fit.root(design.start, jnp.zeros(1)).converged  # a real fit at its limit
    with pytest.raises(VmecConvergenceError, match="did not converge in 1 Newton steps"):
        design.value_and_grad(np.zeros(1))

    monkeypatch.setattr(ftt, "NEWTON_STEPS", steps)
    value, _ = design.value_and_grad(np.zeros(1))
    last, root = design.last, design.start
    assert last.converged and value < WALL

    def assert_wall():
        wall, slope = design.value_and_grad(np.array([h]))
        assert (wall, slope[0]) == pytest.approx((WALL * (1.0 + h**2), 2.0 * WALL * h))
        assert design.last is last

    design.start = design.fit.x0.copy()  # far enough from the root for one step to fall short
    monkeypatch.setattr(ftt, "NEWTON_STEPS", 1)
    assert_wall()
    monkeypatch.setattr(ftt, "NEWTON_STEPS", steps)
    design.start = root
    with monkeypatch.context() as patch:
        patch.setattr(design, "_pullback", lambda *args: jnp.full(1, jnp.nan))
        assert_wall()
    value, gradient = design.value_and_grad(np.array([h]))
    assert value < WALL and np.all(np.isfinite(gradient)) and design.last is not last


# ---------------------------------------------------------------------------
# full: the free boundary itself
# ---------------------------------------------------------------------------


def _nestor(inp, field):
    """NESTOR's free boundary of ``inp`` as a fixed-boundary deck at the interior's resolution, and its
    equilibrium."""
    free = vj.solve_free_boundary_multigrid(inp, external_field=field)
    wout = vj.wout_from_result(inp, free)
    rbc, zbs = np.zeros_like(inp.rbc), np.zeros_like(inp.zbs)
    for m, n, r, z in zip(np.asarray(wout.xm, int), np.asarray(wout.xn, int) // int(wout.nfp),
                          np.asarray(wout.rmnc)[-1], np.asarray(wout.zmns)[-1]):
        rbc[n + inp.ntor, m], zbs[n + inp.ntor, m] = r, z
    axis = dict(raxis_c=np.asarray(wout.raxis_cc)[:inp.ntor + 1], zaxis_s=np.asarray(wout.zaxis_cs)[:inp.ntor + 1])
    deck = ftt.interior_input(replace(inp, rbc=rbc, zbs=zbs, lfreeb=False, **axis))
    return deck, opt.solve_equilibrium(deck)


def _lcfs_distance(w, w0, nphi=5, ntheta=361):
    """Largest distance from ``w``'s last closed surface to ``w0``'s over a few toroidal planes, in metres."""
    theta, worst = np.linspace(0, 2 * np.pi, ntheta), 0.0
    for phi in np.linspace(0, np.pi / int(w.nfp), nphi):
        def rz(x):
            angle = np.outer(theta, np.asarray(x.xm)) - np.asarray(x.xn) * phi
            return np.cos(angle) @ np.asarray(x.rmnc)[-1], np.sin(angle) @ np.asarray(x.zmns)[-1]
        (R, Z), (R0, Z0) = rz(w), rz(w0)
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
    """``three_terms=`` of the multigrid solver returns the fitted boundary's equilibrium, whose wout is built from
    ``result.three_terms.input``, and lowers B.n and the sheet current of the deck's own equilibrium."""
    inp, field = _small_vacuum()
    interior = replace(ftt.interior_input(inp), lfreeb=False)
    design = _report(interior, opt.solve_equilibrium(interior), field)
    result = vj.solve_free_boundary_multigrid(inp, external_field=field,
                                              three_terms=vj.ThreeTermsConfig(grid=12, max_nfev=20))
    fit = result.three_terms
    assert result.vacuum is None and result.converged == fit.converged
    wout = vj.wout_from_result(fit.input, result)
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
