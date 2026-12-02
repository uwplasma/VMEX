"""Single-stage orchestration contracts without optional solvers or field codes."""
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from vmex.core import single_stage as ss

_REAL_RESAMPLE_COILS = ss._resample_coils


@dataclass
class Deck:
    nfp: int = 4
    phiedge: float = .23
    pres_scale: float = 30000.
    pmass_type: str = "power_series"
    pcurr_type: str = "power_series"
    curtor: float = 17.
    ncurr: int = 1
    lasym: bool = False
    lfreeb: bool = False
    mgrid_file: str = "NONE"
    ntheta: int = 0
    nzeta: int = 0
    delt: float = 1.
    rbc: object = field(default_factory=lambda: np.ones((3, 2)))
    zbs: object = field(default_factory=lambda: np.zeros((3, 2)))
    am: object = field(default_factory=lambda: np.array([1., -1.]))
    ac: object = field(default_factory=lambda: np.array([0., 1.]))
    ns_array: object = field(default_factory=lambda: np.array([17]))
    ftol_array: object = field(default_factory=lambda: np.array([1e-9]))
    niter_array: object = field(default_factory=lambda: np.array([1000]))

    def to_indata(self, filename):
        Path(filename).write_text("saved input")


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """Replace numerical boundaries, retaining real orchestration and distances."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ss, "jnp", np)
    events = []
    monkeypatch.setattr(ss.jax, "clear_caches", lambda: events.append("clear caches"))
    monkeypatch.setattr(ss.gc, "collect", lambda: None)
    monkeypatch.setattr(ss, "_resample_coils", lambda coils, n_segments: coils)

    class Coils:
        dofs_curves = np.array([1., 2., 3.])
        dofs_currents = np.array([4., 5.])
        gamma = np.array([[[0., 0., .5], [1., 0., .5]],
                          [[0., 1., .5], [1., 1., .5]]])
        curvature = np.array([[2., 3.], [4., 5.]])

        def with_dofs(self, dofs):
            result = Coils()
            result.updated_dofs = np.asarray(dofs)
            return result

        def to_json(self, path):
            Path(path).write_text("saved coils")

        def to_vtk(self, path):
            events.append(("coil vtk", path, self))

    class Surface:
        gamma = np.array([[[0., 0., 0.], [1., 0., 0.]]])

        def to_vtk(self, path, **kwargs):
            events.append(("surface vtk", path, kwargs["field"].coils))

        @classmethod
        def from_wout_file(cls, path, **kwargs):
            events.append(("held surface", path, kwargs))
            result = cls()
            result.gamma = result.gamma + [0., 0., .01]
            return result

    def make_surface(rbc, zbs, nfp, **kwargs):
        events.append(("surface", np.asarray(rbc), np.asarray(zbs), nfp, kwargs))
        return Surface()

    modules = {name: ModuleType(name) for name in ("essos", "essos.fields", "essos.surfaces")}
    modules["essos.fields"].BiotSavart = lambda coils: NS(coils=coils)
    modules["essos.surfaces"].SurfaceRZFourier = Surface
    modules["essos.surfaces"].surfacerzfourier_from_boundary = make_surface
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    deck, seed, fine = Deck(), NS(solution="seed state"), NS(
        solution="fine state", solver_context="fine context", state="fine state",
        runtime="fine context", result=NS(converged=True), wout=NS(nfp=4))
    problem = NS(x0=np.array([.1, .2]), scales=np.array([1., 2.]))
    problem.input_from_x = lambda x: deck
    problem.equilibrium_from_x = lambda x: seed
    problem.boundary_from_x = lambda x: (np.asarray(x), -np.asarray(x))
    final_coils = Coils()
    monitor = NS(save=lambda path: events.append(("history", path)),
                 plot=lambda path, **kw: events.append(("history plot", path, kw)),
                 movie_surface_coils=lambda path, *a, **kw: events.append(("movie", path, a, kw)))
    joint = NS(problem=problem, x0=np.arange(5.), scales=np.full(5, .1), n_boundary=2,
               coils=Coils(), vc_digits=3, nphi=17, ntheta=16, monitor=monitor,
               objects_from_x=lambda x: events.append(("objects", np.asarray(x).copy()))
               or (Surface(), final_coils))
    monkeypatch.setattr(ss.vc, "surface_field_data_from_state",
                        lambda *a, **kw: events.append(("field data", a, kw)) or "data")
    monkeypatch.setattr(ss.vc, "plan_vc_precision", lambda *a, **kw: "precision")
    monkeypatch.setattr(ss, "total_normal_field", lambda *a, **kw: (
        np.array([[.01, .02]]), np.array([[.25, .75]]), np.array([[.03, .04]])))
    for name, value in (("min_abs_iota", .45), ("aspect_ratio", 6.), ("volume_average_beta", .005)):
        monkeypatch.setattr(ss.opt, name, lambda *a, value=value: value)
    return NS(events=events, Coils=Coils, Surface=Surface, deck=deck, seed=seed,
              fine=fine, joint=joint, final_coils=final_coils)


@pytest.mark.parametrize("outcome", ["converged", "not converged", "no vacuum", "early rung", "vmec error"])
def test_verification_preserves_physics_and_independently_checks_the_held_boundary(harness, monkeypatch, outcome):
    h = harness
    solves = []

    def fixed(inp, **kwargs):
        solves.append(("fixed", inp, kwargs))
        return h.fine

    def free(inp, **kwargs):
        solves.append(("free", inp, kwargs))
        if outcome == "vmec error":
            raise ss.VmecError("independent free solve failed")
        return NS(converged=np.array([True, outcome != "not converged"]),
                  state=NS(R_cos=np.zeros((16 if outcome == "early rung" else 41, 2))),
                  fsqr=1e-13, fsqz=2e-13, fsql=3e-13, iterations=14,
                  vacuum=None if outcome == "no vacuum" else NS(delbsq=.001))

    monkeypatch.setattr(ss.opt, "solve_equilibrium", fixed)
    monkeypatch.setattr(ss.vj, "solve_free_boundary_multigrid", free)
    monkeypatch.setattr(ss.vj, "wout_from_state", lambda **kw: NS(
        aspect=6.1, betatotal=.0049, iotas=np.array([0., -.44, -.46])))
    monkeypatch.setattr(ss.vj, "write_wout", lambda path, wout: path)
    equilibrium, surface, metrics, held = ss.verify_design(
        h.joint, np.ones(5), prefix="test", ns=31, ftol=1e-11,
        free_ns=(16, 41), free_ftol=1e-10, verbose=False)
    assert equilibrium is h.fine
    assert isinstance(surface, h.Surface)
    assert [row[0] for row in solves] == ["fixed", "free"]
    for _, inp, _ in solves:
        assert (inp.phiedge, inp.pres_scale, inp.curtor, inp.ncurr) == (.23, 30000., 17., 1)
        np.testing.assert_array_equal(inp.am, h.deck.am)
        np.testing.assert_array_equal(inp.ac, h.deck.ac)
    np.testing.assert_array_equal(solves[0][1].ns_array, [31])
    assert solves[0][2] == {"initial_state": "seed state", "verbose": False}
    np.testing.assert_array_equal(solves[1][1].ns_array, [16, 41])
    np.testing.assert_array_equal(solves[1][1].ftol_array, [1e-10, 1e-10])
    assert solves[1][1].lfreeb and solves[1][1].mgrid_file == "direct ESSOS field"
    assert (solves[1][1].ntheta, solves[1][1].nzeta, solves[1][1].delt) == (32, 32, .3)
    assert "initial_state" not in solves[1][2]  # A cold independent check.
    assert solves[1][2]["external_field"].coils is h.final_coils
    assert solves[1][2]["raise_on_max_iterations"] is False
    assert Path("input.test_optimized").is_file()
    assert Path("coils_test_optimized.json").is_file()
    objects = next(row[1] for row in h.events if isinstance(row, tuple) and row[0] == "objects")
    np.testing.assert_array_equal(objects, h.joint.x0 + h.joint.scales)
    assert metrics["B.n/B RMS"] == pytest.approx(np.sqrt(.25*.01**2 + .75*.02**2))
    assert metrics["coil-coil distance"] == pytest.approx(1.)
    assert metrics["coil-surface distance"] == pytest.approx(.5)
    assert held["converged"] == (outcome == "converged")
    assert held["metrics_provisional"] == (outcome != "converged")
    if outcome == "vmec error":
        assert held["error"] == "independent free solve failed"
        assert not any(event[0] == "held surface" for event in h.events if isinstance(event, tuple))
    else:
        assert held["sampled_boundary_distance_m"] == pytest.approx(.01)
        assert held["coil_surface_distance_m"] == pytest.approx(.49)
        assert held["min_abs_iota"] == pytest.approx(.44)
        assert held["delbsq"] == (None if outcome == "no vacuum" else .001)


@pytest.mark.parametrize("make_movie", [False, True])
def test_saved_artifacts_pair_initial_and_final_geometry_and_replay_the_monitor(harness, monkeypatch, make_movie, capsys):
    h = harness
    monkeypatch.setattr(ss.vj, "write_wout", lambda path, wout: h.events.append(("wout", path, wout)) or path)
    monkeypatch.setattr(ss.vj, "plot_optimization_objects", lambda *a: h.events.append(("geometry plot", a)))
    monkeypatch.setattr(ss.vj, "plot_wout", lambda *a: {"summary": "summary.png"})
    monkeypatch.setattr(ss, "coil_field", lambda coils: ("field", coils))
    surface = h.Surface()
    ss.save_outputs(h.joint, np.ones(5), h.fine, surface,
                    prefix="test", make_movie=make_movie, surface_color="B.n/B")
    vtk = [row for row in h.events if isinstance(row, tuple) and row[0] == "surface vtk"]
    assert [(row[1], row[2]) for row in vtk] == [
        ("surface_test_initial", h.joint.coils), ("surface_test_optimized", h.final_coils)]
    initial = next(row for row in h.events if isinstance(row, tuple) and row[0] == "surface")
    np.testing.assert_array_equal(initial[1], h.joint.problem.x0)
    np.testing.assert_array_equal(initial[2], -h.joint.problem.x0)
    options = next(row[1] for row in h.events if isinstance(row, tuple) and row[0] == "objects")
    np.testing.assert_array_equal(options, h.joint.x0 + h.joint.scales)
    geometry = next(row for row in h.events if isinstance(row, tuple) and row[0] == "geometry plot")[1]
    assert geometry[1][2] is h.joint.coils and geometry[2] == ("Optimized", surface, h.final_coils)
    assert ("history", "test_objectives.csv") in h.events
    assert any(row[:2] == ("wout", "wout_test_optimized.nc") for row in h.events if isinstance(row, tuple))
    movies = [row for row in h.events if isinstance(row, tuple) and row[0] == "movie"]
    assert bool(movies) == make_movie
    if make_movie:
        options = movies[0][3]
        assert options["plasma_problem"] is h.joint.problem
        assert options["surface_color"] == "B.n/B"
        assert options["external_field"]((surface, h.final_coils)) == ("field", h.final_coils)
        assert (options["nphi"], options["ntheta"]) == (17, 16)
    assert "Wrote summary.png" in capsys.readouterr().out


def test_initialization_freezes_one_seed_plan_and_preserves_currents(harness, monkeypatch):
    h = harness
    calls = []
    h.seed.solver_context = "seed context"
    # Execute the two objective closures without an adjoint or JAX compilation.
    monkeypatch.setattr(ss.jax, "jit", lambda function: function)
    monkeypatch.setattr(ss.jax, "value_and_grad", lambda function, **kw: (
        lambda u, *rest: (function(u, *rest), np.zeros_like(u))))
    monkeypatch.setattr(ss.opt, "OptimizationMonitor", lambda problem: "monitor")
    h.joint.problem.jax_objective_from_state = lambda x, limits, **kw: (
        calls.append((x.copy(), kw, limits("state", "context"))) or "plasma result")
    joint = ss.SingleStageProblem(h.joint.problem, h.joint.coils,
        lambda coils, surface: np.array([1., 2., 3., 4.]), nphi=17, ntheta=16,
        iota_floor=.4, aspect_limit=7., normal_field_limit=.03)
    np.testing.assert_array_equal(joint.x0, [.1, .2, 1., 2., 3.])
    np.testing.assert_allclose(joint.scales, [.02, .04, .05, .05, .05])
    assert joint.seed_equilibrium is h.seed and joint.monitor == "monitor"
    assert joint.nfp == 4 and joint.counts == {"trials": 0, "rejected": 0}
    data_calls = [row for row in h.events if isinstance(row, tuple) and row[0] == "field data"]
    assert len(data_calls) == 1 and data_calls[0][2]["runtime"] == "seed context"
    _, coils = joint.objects_from_x(joint.x0 + joint.scales)
    np.testing.assert_allclose(coils.updated_dofs, [1.05, 2.05, 3.05, 4., 5.])
    assert joint._plasma_vg(np.zeros(5), np.zeros(3))[0] == "plasma result"
    assert calls[0][1] == {"n_extra_terms": 3, "return_status": True}
    assert calls[0][2].tolist() == [0., 0., 0.]
    (cost, terms), _ = joint._coil_vg(np.zeros(5))
    assert cost == 10. and terms.tolist() == [1., 2., 3., 4.]


def test_physical_flux_uses_the_full_phi_zero_section_and_positive_cartesian_phi(harness, monkeypatch):
    inp = Deck(rbc=np.array([[.1, 0.], [1., .2], [.1, 0.]]),
               zbs=np.array([[0., 0.], [0., .2], [0., 0.]]))
    # Uniform +Y field: physical +phi flux is B*pi*a^2, regardless of center.
    monkeypatch.setattr(ss, "coil_field", lambda coils: lambda points: np.broadcast_to([0., 3., 0.], points.shape))
    assert ss.toroidal_flux(inp, None, nr=8, ntheta=64) == pytest.approx(3*np.pi*.2**2)
    inp.lasym = True
    with pytest.raises(ValueError, match="stellarator symmetry"):
        ss.toroidal_flux(inp, None)


def test_batched_coil_field_preserves_point_shape(harness, monkeypatch):
    monkeypatch.setattr(sys.modules["essos.fields"], "BiotSavart", lambda coils: NS(
        B=lambda point: np.asarray(point) + [0., 0., 1.]))
    monkeypatch.setattr(ss.jax, "vmap", lambda function: lambda points: np.stack([
        function(point) for point in points]))
    points = np.arange(12.).reshape(2, 2, 3)
    np.testing.assert_array_equal(ss.coil_field(harness.Coils())(points), points + [0., 0., 1.])


def test_total_normal_field_uses_equilibrium_strength_and_the_frozen_precision(monkeypatch):
    monkeypatch.setattr(ss, "jnp", np)
    data = NS(B_total=np.array([[[0., 0.]], [[0., 0.]], [[3., 4.]]]))
    field, weights, calls = object(), np.array([[.25, .75]]), []

    def residual(external_field):
        assert external_field is field
        return np.array([[.3, .8]])

    interface = NS(weights=weights, bnormal_residual=residual,
                   pressure_balance_residual=lambda external_field: np.array([[.9, 3.2]]))
    monkeypatch.setattr(ss, "coil_field", lambda coils: field)
    monkeypatch.setattr(ss.vc, "surface_field_data_from_state", lambda *a, **kw: data)
    monkeypatch.setattr(ss.vc, "PlasmaVacuumInterface", NS(from_surface_data=lambda *a, **kw: (
        calls.append(kw) or interface)))
    normal, actual_weights, jump = ss.total_normal_field(Deck(), "coils", "state", "context", 1, 2,
                                                      "caller precision", digits=5)
    np.testing.assert_allclose(normal, [[.1, .2]])
    np.testing.assert_allclose(jump, [[.1, .2]])
    assert actual_weights is weights
    assert calls == [{"digits": 5, "precision": "caller precision"}]


def test_common_current_scale_fits_external_target_with_area_weights():
    from vmex.core.single_stage import common_current_scale

    coil = jnp.asarray([[[1., 0.]], [[0., 2.]], [[0., 0.]]])
    plasma = jnp.asarray([[[.5, .3]], [[.2, -.4]], [[0., 0.]]])
    external = jnp.asarray([[[2., 0.]], [[0., 3.]], [[0., 0.]]])
    weights = jnp.asarray([[.8, .2]])
    total = external + plasma
    factor = float(common_current_scale(coil, total - plasma, weights))
    # Weighted optimum differs from both the unweighted and total-field fits.
    assert factor == pytest.approx(1.75)
    assert factor != pytest.approx(float(common_current_scale(coil, total, weights)))
    def loss(value):
        return float(jnp.sum(weights * jnp.sum((value * coil - external)**2, axis=0)))
    assert loss(factor) < loss(factor - .1)
    assert loss(factor) < loss(factor + .1)


def test_common_current_scale_selects_physical_orientation_and_rejects_no_field():
    from vmex.core.single_stage import common_current_scale

    target = jnp.asarray([[[1., 2.]], [[.3, .4]], [[.5, .6]]])
    weights = jnp.asarray([[.25, .75]])
    assert float(common_current_scale(-target / 3, target, weights)) == pytest.approx(-3.)
    assert not np.isfinite(float(common_current_scale(jnp.zeros_like(target), target, weights)))


def _geometry_objectives(monkeypatch):
    module = ModuleType("essos.objective_functions")
    module.loss_coil_separation = lambda *a, **kw: 2.
    module.loss_coil_surface_distance = lambda *a, **kw: 3.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # These tests concern geometric normalization, not AD or ESSOS integration.
    monkeypatch.setattr(ss.jax, "vmap", lambda function: lambda *xs: np.asarray([
        function(*row) for row in zip(*xs)]))


class _GeometryCoils:
    def __init__(self, gamma, lengths, curvature):
        self.gamma, self.length, self.curvature = map(np.asarray, (gamma, lengths, curvature))
        self.dofs_currents = np.ones(len(lengths))

    def __len__(self):
        return len(self.gamma)


@pytest.mark.parametrize("ncoils", [1, 2])
def test_normalized_geometry_costs_are_invariant_under_physical_scale_and_node_count(harness, monkeypatch, ncoils):
    _geometry_objectives(monkeypatch)
    gamma = harness.Coils.gamma[:ncoils]
    lengths, curvature = np.array([1., 2.])[:ncoils], harness.Coils.curvature[:ncoils]
    coils = _GeometryCoils(gamma, lengths, curvature)
    surface = harness.Surface()
    penalty = ss.CoilPenalty(1.5, 4., 1.5, .7, normalized=True)
    initial = penalty(coils, surface)
    assert np.all(initial >= 0)
    for scale in (.25, 3.):
        dense = _GeometryCoils(np.repeat(gamma * scale, 3, axis=1), lengths * scale,
                               np.repeat(curvature / scale, 3, axis=1))
        scaled_penalty = replace(penalty, length_target=1.5 * scale, curvature_limit=4. / scale,
                                 coil_distance=1.5 * scale, surface_distance=.7 * scale)
        np.testing.assert_allclose(scaled_penalty(dense, NS(gamma=surface.gamma * scale)), initial)
    if ncoils == 1:
        assert initial[2] == 0.  # No distinct coil pair exists.


def test_normalized_geometry_costs_are_smooth_power_means_of_the_worst_violations(monkeypatch):
    module = ModuleType("essos.objective_functions")
    module.loss_coil_separation = module.loss_coil_surface_distance = lambda *a, **kw: 0.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    t = jnp.linspace(0., 2 * jnp.pi, 8, endpoint=False)
    ring = jnp.stack((jnp.cos(t), jnp.sin(t), 0 * t), axis=-1)
    penalty = ss.CoilPenalty(10., 1., .1, .1, normalized=True, curvature_weight=1., distance_weight=1., surface_weight=1.)
    surface = NS(gamma=jnp.asarray([[[5., 5., 5.]]]))

    def costs(scale, curvature, shift=3.):
        class Coils(NS):
            def __len__(self):
                return 2

        return penalty(Coils(gamma=jnp.stack((scale * ring, scale * ring + shift)), length=jnp.ones(2),
                             curvature=jnp.stack((curvature, curvature)), dofs_currents=jnp.ones(2)), surface)

    quiet = jnp.zeros(8)
    assert float(jnp.sum(costs(1., quiet))) < 1e-9
    # One of eight nodes at twice the limit: the p = 8 power mean is 8**(-1/8) of the maximum.
    one_node = quiet.at[0].set(2.)
    np.testing.assert_allclose(costs(1., one_node)[1], .5 * 8**(-.25), rtol=1e-6)
    # No violation anywhere (and a coil gap violation next to it) still differentiates without NaN.
    gradient = jax.grad(lambda scale: jnp.sum(costs(scale, quiet, shift=.05)))(1.)
    assert np.isfinite(float(gradient))
    assert np.isfinite(float(jax.grad(lambda scale: jnp.sum(costs(scale, quiet)))(1.)))


def test_legacy_coil_self_costs_count_only_unique_coils(harness, monkeypatch):
    _geometry_objectives(monkeypatch)
    coils = _GeometryCoils(np.concatenate((harness.Coils.gamma, harness.Coils.gamma + 10)),
                           [1., 2., 100., 200.], [[2., 3.], [4., 5.], [100., 100.], [200., 200.]])
    coils.dofs_currents = np.ones(2)
    penalty = ss.CoilPenalty(1.5, 4., 1.5, .7)
    before = penalty(coils, harness.Surface())
    coils.length[2:] *= 100
    coils.curvature[2:] *= 100
    np.testing.assert_array_equal(penalty(coils, harness.Surface()), before)
    coils.length[0] = 3.
    assert penalty(coils, harness.Surface())[0] > before[0]


def test_dense_geometry_reconstruction_preserves_currents_symmetry_and_surface_partners(harness, monkeypatch):
    _geometry_objectives(monkeypatch)
    calls = []
    coils = _GeometryCoils(harness.Coils.gamma, [1., 2.], harness.Coils.curvature)
    coils.dofs_curves, coils.currents, coils.nfp, coils.stellsym = np.arange(6.), np.array([20., 30.]), 4, True
    coils.n_segments = 512
    surface = harness.Surface()
    surface.rc, surface.zs, surface.rs, surface.zc = [1.], [.2], [.03], [.04]
    surface.nfp, surface.mpol, surface.ntor = 4, 2, 2
    coils.copy = lambda: coils

    def dense_surface(*args, **kwargs):
        calls.append(("surface", args, kwargs))
        return surface

    monkeypatch.setattr(ss, "_resample_coils", _REAL_RESAMPLE_COILS)
    monkeypatch.setattr(sys.modules["essos.surfaces"], "SurfaceRZFourier", dense_surface)
    penalty = ss.CoilPenalty(1.5, 4., 1.5, .7, normalized=True,
                             geometry_segments=144, surface_grid=(68, 32))
    expected = replace(penalty, geometry_segments=None, surface_grid=None)(coils, surface)
    np.testing.assert_array_equal(penalty(coils, surface), expected)
    assert coils.n_segments == 512
    assert calls[0][2] == {"nphi": 68, "ntheta": 32, "close": False,
                            "range_torus": "full torus", "rs": [.03], "zc": [.04]}


def test_vacuum_normal_field_uses_exact_zero_plasma_field_without_virtual_casing(monkeypatch):
    inp = replace(Deck(), pres_scale=0., curtor=0., ac=np.zeros(2))
    data = NS(B_total=jnp.array([[[0., 0.]], [[0., 0.]], [[3., 4.]]]),
              normal=jnp.array([[[0., 0.]], [[0., 0.]], [[1., 1.]]]),
              area_vector=jnp.array([[[0., 0.]], [[0., 0.]], [[1., 3.]]]),
              gamma="points", phi="angles")
    monkeypatch.setattr(ss.vc, "surface_field_data_from_state", lambda *a, **kw: data)
    monkeypatch.setattr(ss, "coil_field", lambda coils: "field")
    monkeypatch.setattr(ss.vc, "external_B_cartesian", lambda *a: data.B_total * .1)
    monkeypatch.setattr(ss.vc.PlasmaVacuumInterface, "from_surface_data",
                        lambda *a, **kw: pytest.fail("vacuum needs no virtual casing"))
    normal, weights, jump = ss.total_normal_field(inp, "coils", "state", "context", 1, 2, None)
    np.testing.assert_allclose(normal, [[.1, .1]])
    np.testing.assert_allclose(jump, [[-.99, -.99]])
    np.testing.assert_allclose(weights, [[.25, .75]])
    assert ss._vacuum_input(inp)
    assert not ss._vacuum_input(replace(inp, curtor=1.))
    assert not ss._vacuum_input(replace(inp, ac=np.ones(2)))
    assert not ss._vacuum_input(replace(inp, ncurr=0))
    assert not ss._vacuum_input(replace(inp, pres_scale=1.))
    assert ss._vacuum_input(replace(inp, pres_scale=1., am=np.zeros(2)))
    assert not ss._vacuum_input(replace(inp, pres_scale=1., am=np.zeros(2), pmass_type="cubic_spline"))
    assert not ss._vacuum_input(replace(inp, pcurr_type="cubic_spline"))


def test_verification_checks_curvature_between_field_quadrature_nodes(harness, monkeypatch):
    h = harness
    grids = []
    dense = NS(gamma=h.final_coils.gamma, curvature=np.array([[8., 9.]]))
    monkeypatch.setattr(ss, "_resample_coils", lambda coils, nodes: grids.append(nodes) or dense)
    monkeypatch.setattr(ss.opt, "solve_equilibrium", lambda *a, **kw: h.fine)
    def free(*a, **kw):
        raise ss.VmecError("skip independent free solve in geometry contract")
    monkeypatch.setattr(ss.vj, "solve_free_boundary_multigrid", free)
    _, _, metrics, _ = ss.verify_design(h.joint, np.zeros(5), prefix="dense", geometry_segments=64, verbose=False)
    assert grids == [384]
    assert metrics["maximum curvature"] == 9.
    assert metrics["maximum curvature"] > h.final_coils.curvature.max()


@pytest.mark.parametrize(("existing", "requested", "expected"), [(48, 384, 384), (512, 64, 512)])
def test_geometry_resampling_preserves_the_original_and_its_metadata(existing, requested, expected):
    """Run the real helper, retaining all copied metadata and a finer user grid."""
    coils = NS(n_segments=existing, marker=object())
    coils.copy = lambda: NS(n_segments=coils.n_segments, marker=coils.marker)
    rebuilt = ss._resample_coils(coils, requested)
    assert rebuilt is not coils and rebuilt.marker is coils.marker
    assert rebuilt.n_segments == expected
    assert coils.n_segments == existing


@pytest.mark.parametrize(("existing", "requested", "expected"), [(48, 384, 384), (512, 64, 512)])
def test_geometry_resampling_preserves_scaled_essos_coils_and_ad(existing, requested, expected):
    """Physical geometry, current normalization, and differentiation survive copying."""
    essos = pytest.importorskip("essos.coils")
    coefficients = np.zeros((2, 3, 5))
    coefficients[:, 0, 0] = [1., 2.]
    coefficients[:, 0, 1] = [.3, .4]
    coefficients[:, 1, 2] = [.2, .25]
    coils = essos.Coils(essos.Curves(jnp.asarray(coefficients), existing, 4, True,
                                    scaling_factor=.2, scale_fixed=3.),
                        jnp.array([20., 30.]), currents_scale=5.)
    original_gamma = np.asarray(coils.gamma)
    rebuilt = ss._resample_coils(coils, requested)
    np.testing.assert_allclose(np.asarray(rebuilt.gamma)[:, ::expected // existing], original_gamma, atol=1e-13)
    np.testing.assert_array_equal(rebuilt.dofs_curves, coils.dofs_curves)
    np.testing.assert_array_equal(rebuilt.currents, coils.currents)
    assert rebuilt.currents_scale == coils.currents_scale
    assert (rebuilt.n_segments, rebuilt.nfp, rebuilt.stellsym) == (expected, 4, True)
    assert (rebuilt.curves.scaling_factor, rebuilt.curves.scale_fixed) == (.2, 3.)
    assert coils.n_segments == existing

    def objective(dofs, resample):
        trial = coils.with_dofs(dofs)
        trial = ss._resample_coils(trial, requested) if resample else trial
        return jnp.sum(trial.gamma[:, 0]**2) + 1e-6*jnp.sum(trial.currents**2)

    direct = ss.jax.value_and_grad(lambda dofs: objective(dofs, False))(coils.dofs)
    copied = ss.jax.value_and_grad(lambda dofs: objective(dofs, True))(coils.dofs)
    for actual, expected_value in zip(copied, direct):
        np.testing.assert_allclose(actual, expected_value, rtol=1e-12, atol=1e-12)


def test_multiplier_step_recovers_slacks_from_the_penalty_terms(harness, monkeypatch):
    h = harness
    h.seed.solver_context = "seed context"
    monkeypatch.setattr(ss.jax, "jit", lambda function: function)
    monkeypatch.setattr(ss.jax, "value_and_grad", lambda function, **kw: function)
    monkeypatch.setattr(ss.opt, "OptimizationMonitor", lambda problem: "monitor")
    h.joint.problem.jax_objective_from_state = lambda *a, **kw: None
    joint = ss.SingleStageProblem(h.joint.problem, h.joint.coils, lambda coils, surface: np.ones(4),
                                  nphi=17, ntheta=16, iota_floor=.4, aspect_limit=7.,
                                  normal_field_limit=.03, constraint_weight=2.)
    assert joint.constraint_names == ["min |iota|", "aspect", "B.n/B RMS"]
    joint.multipliers = np.array([0., 1., 0.])
    penalties = [np.array([.01, -.16, 0.]), None]

    def evaluate(u):
        joint._penalty = penalties.pop(0)

    joint.value_and_grad = evaluate
    values = joint.update_multipliers(np.zeros(5))
    assert values["min |iota|"] == pytest.approx(-.1)
    assert values["aspect"] == pytest.approx(.2)
    assert values["B.n/B RMS"] is None
    np.testing.assert_allclose(joint.multipliers, [.2, .6, 0.])
    with pytest.raises(ValueError, match="certified equilibrium"):
        joint.update_multipliers(np.zeros(5))
    with_jump = ss.SingleStageProblem(h.joint.problem, h.joint.coils, lambda coils, surface: np.ones(4),
                                      nphi=17, ntheta=16, iota_floor=.4, aspect_limit=7.,
                                      normal_field_limit=.03, jump_limit=.05)
    assert with_jump.constraint_names[-1] == "|B|^2 jump RMS" and with_jump.multipliers.size == 4


def test_constraint_penalty_enforces_the_jump_limit_and_the_multiplier_shift(harness, monkeypatch):
    h = harness
    h.seed.solver_context = "seed context"
    calls = []
    monkeypatch.setattr(ss.jax, "jit", lambda function: function)
    monkeypatch.setattr(ss.jax, "value_and_grad", lambda function, **kw: (
        lambda u, *rest: (function(u, *rest), np.zeros_like(u))))
    monkeypatch.setattr(ss.opt, "OptimizationMonitor", lambda problem: "monitor")
    h.joint.problem.jax_objective_from_state = lambda x, limits, **kw: (
        calls.append(limits("state", "context")) or "plasma result")
    joint = ss.SingleStageProblem(h.joint.problem, h.joint.coils, lambda coils, surface: np.ones(4),
                                  nphi=17, ntheta=16, iota_floor=.4, aspect_limit=7.,
                                  normal_field_limit=.03, jump_limit=.02, constraint_weight=2.)
    # The mocked jump RMS is about 0.035: a violation of the 0.02 limit by 0.75 of the limit.
    joint._plasma_vg(np.zeros(5), np.array([0., 0., 0., 1.]))
    jump_c = 1 - np.sqrt(.25 * .03**2 + .75 * .04**2) / .02
    assert calls[0][:3].tolist() == [0., 0., 0.] or calls[0][:3].tolist() == [0., 0., -.25]
    assert calls[0][3] == pytest.approx(.5 * 2 * (1 / 2 - jump_c)**2 - 1 / 4)


def test_report_without_beta_checks_only_vacuum_limits():
    metrics = {"min |iota|": 1.1, "aspect": 5.9, "B.n/B RMS": .005, "coil-surface distance": .2,
               "coil-coil distance": .1, "maximum curvature": 5., "verification solve converged": True}
    free = {"converged": True, "delbsq": .01, "sampled_boundary_distance_m": .01, "min_abs_iota": 1.1,
            "aspect": 5.9, "coil_surface_distance_m": .2}
    report = ss.design_target_report(
        metrics, free, iota_floor=1., aspect_limit=6., normal_field_limit=.01, clearance=.15,
        coil_distance=.08, curvature=7., delbsq_limit=.02, boundary_distance_limit=.02)
    assert report["met"] and not any("beta" in name for name in report["targets"])


def test_coils_around_boundary_offsets_the_cross_section_outward(monkeypatch):
    class Curves:
        def __init__(self, dofs, **kwargs):
            self.dofs, self.kwargs = np.asarray(dofs), kwargs

    modules = {"essos": ModuleType("essos"), "essos.coils": ModuleType("essos.coils")}
    modules["essos.coils"].Curves = Curves
    modules["essos.coils"].Coils = lambda curves, currents: NS(curves=curves, currents=currents)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    # R = 3 + cos(theta), Z = sin(theta) with the usual R(m, n) = rbc[n + ntor, m] layout.
    rbc, zbs = np.zeros((3, 2)), np.zeros((3, 2))
    rbc[1, 0], rbc[1, 1], zbs[1, 1] = 3., 1., 1.
    deck = NS(nfp=2, ntor=1, rbc=rbc, zbs=zbs)
    coils = ss.coils_around_boundary(deck, 2, 3, .5, n_segments=32, current=7.)
    assert coils.currents.tolist() == [7., 7.] and coils.curves.kwargs == {
        "n_segments": 32, "nfp": 2, "stellsym": True}
    dofs = coils.curves.dofs
    for i, phi in enumerate((np.arange(2) + .5) * 2 * np.pi / 8):
        # Circle of radius 1.5 about (3 cos phi, 3 sin phi, 0) in the R-Z plane.
        expected = np.zeros((3, 7))
        expected[0, 0], expected[0, 2] = 3 * np.cos(phi), 1.5 * np.cos(phi)
        expected[1, 0], expected[1, 2] = 3 * np.sin(phi), 1.5 * np.sin(phi)
        expected[2, 1] = 1.5
        np.testing.assert_allclose(dofs[i], expected, atol=1e-12)


def test_vacuum_coil_fit_drives_the_normal_field_down_and_scales_the_current(monkeypatch):
    class Coils:
        dofs_currents = np.array([2.])

        def __init__(self, shape):
            self.dofs_curves = shape

        def with_dofs(self, dofs):
            return Coils(dofs[:1])

    surfaces = ModuleType("essos.surfaces")
    surfaces.surfacerzfourier_from_boundary = lambda *a, **kw: "surface"
    monkeypatch.setitem(sys.modules, "essos", ModuleType("essos"))
    monkeypatch.setitem(sys.modules, "essos.surfaces", surfaces)
    ones = np.ones((2, 2))
    data = NS(area_vector=np.stack((ones, 0 * ones, 0 * ones)), B_total=np.stack((0 * ones, 0 * ones, ones)),
              normal=np.stack((ones, 0 * ones, 0 * ones)), gamma="gamma", phi="phi")
    monkeypatch.setattr(ss.vc, "surface_field_data_from_state", lambda *a, **kw: data)
    # The coil field (c, 0, 1) has a normal component c; the fit must remove it.
    monkeypatch.setattr(ss.vc, "external_B_cartesian", lambda field, gamma, phi: field)
    monkeypatch.setattr(ss, "coil_field", lambda coils: jnp.stack((
        coils.dofs_curves[0] * ones, 0 * ones, ones)))
    deck = NS(rbc=np.ones((1, 1)), zbs=np.ones((1, 1)), nfp=2)
    seed = NS(solution="state", solver_context="context")
    fitted = ss.fit_vacuum_coils(deck, seed, Coils(np.array([.5])), lambda coils, surface: np.zeros(4),
                                 nphi=2, ntheta=2, normal_field_limit=.01, maxiter=100, scale=.5)
    assert abs(float(fitted.dofs_curves[0])) < 1e-2
    assert float(fitted.dofs_currents[0]) == pytest.approx(2., rel=1e-3)
    # A field orthogonal to the boundary field has a zero least-squares current.
    monkeypatch.setattr(ss, "coil_field", lambda coils: np.stack((ones, 0 * ones, 0 * ones)))
    with pytest.raises(ValueError, match="nonzero coil current"):
        ss.fit_vacuum_coils(deck, seed, Coils(np.array([.5])), lambda coils, surface: np.zeros(4),
                            nphi=2, ntheta=2, normal_field_limit=.01, maxiter=3, scale=.5)


def test_free_boundary_check_can_use_more_modes_than_the_optimized_deck(harness, monkeypatch):
    h = harness
    seen = []
    monkeypatch.setattr(Deck, "change_resolution", lambda self, **kw: (seen.append(kw), self)[1], raising=False)
    monkeypatch.setattr(ss.opt, "solve_equilibrium", lambda inp, **kw: h.fine)
    monkeypatch.setattr(ss.vj, "solve_free_boundary_multigrid", lambda inp, **kw: (_ for _ in ()).throw(
        ss.VmecError("stop here")))
    *_, held = ss.verify_design(h.joint, np.ones(5), prefix="test", ns=31, free_mpol=8, verbose=False)
    assert seen == [{"mpol": 8, "ntor": 8, "ntheta": 32, "nzeta": 32}] and "error" in held


def test_total_normal_field_evaluates_external_B_once(monkeypatch):
    data = NS(B_total=jnp.array([[[0., 0.]], [[0., 0.]], [[3., 4.]]]))
    ext_calls = []
    ones = jnp.ones((3, 1, 2))

    def ext_B(ext):
        ext_calls.append(ext)
        return ones

    interface = NS(
        weights=jnp.array([[.25, .75]]),
        normal=jnp.array([[[0., 0.]], [[0., 0.]], [[1., 1.]]]),
        B_plasma=jnp.zeros((3, 1, 2)),
        Bn_plasma=jnp.zeros((1, 2)),
        Bin_mag2=jnp.array([[9., 16.]]),
        p_edge=0.0,
        external_B=ext_B,
    )
    monkeypatch.setattr(ss, "coil_field", lambda coils: "batched-field")
    monkeypatch.setattr(ss.vc, "surface_field_data_from_state", lambda *a, **kw: data)
    monkeypatch.setattr(ss.vc, "PlasmaVacuumInterface", NS(from_surface_data=lambda *a, **kw: interface))
    normal, weights, jump = ss.total_normal_field(Deck(), "coils", "state", "context", 1, 2, None)
    assert ext_calls == ["batched-field"]
    np.testing.assert_allclose(normal, [[1 / 3, 1 / 4]])
    np.testing.assert_allclose(jump, [[(3 - 9) / 9, (3 - 16) / 16]])
    assert weights is interface.weights
