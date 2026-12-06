"""Tests for mgrid I/O and differentiable interpolated magnetic fields.

- netCDF round-trip (read -> write -> read) equality on the bundled
  ``mgrid_cth_like_lasym_small.nc`` fixture,
- extcur-scaling linearity of the interpolated field,
- jit equivalence and grad of ``|B|^2`` w.r.t. extcur,
- cross-read consistency with ESSOS-generated mgrid data.
"""

from __future__ import annotations

import copy
import logging
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vmex.core.errors import MgridNotFoundError, VmecInputError, VmecNumericalError  # noqa: E402
from vmex.core import extender as ext  # noqa: E402
from vmex.core.extender import MagneticField, VmecExtender, VmecInteriorField  # noqa: E402
from vmex.core.mgrid import (  # noqa: E402
    MgridData,
    MgridField,
    deck_extcur,
    read_mgrid,
    tabulate_cartesian_field,
    write_mgrid,
)
from vmex.core.optimize import Equilibrium  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MGRID_PATH = REPO / "examples" / "data" / "mgrid_cth_like_lasym_small.nc"

assert MGRID_PATH.is_file(), f"missing fixture {MGRID_PATH}"


@pytest.fixture(scope="module")
def data() -> MgridData:
    return read_mgrid(MGRID_PATH)


def _random_points(data: MgridData, n: int = 200, seed: int = 1234):
    """Random strictly-in-domain cylindrical points, one full torus in phi."""

    rng = np.random.default_rng(seed)
    eps_r = 1e-6 * (data.rmax - data.rmin)
    eps_z = 1e-6 * (data.zmax - data.zmin)
    r = rng.uniform(data.rmin + eps_r, data.rmax - eps_r, size=n)
    z = rng.uniform(data.zmin + eps_z, data.zmax - eps_z, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return r, phi, z


def _linear_vacuum_field(points):
    """Curl-free, divergence-free field B = (2x, -2y, 1)."""
    points = jnp.asarray(points)
    return jnp.stack(
        (2.0 * points[:, 0], -2.0 * points[:, 1], jnp.ones(points.shape[0])),
        axis=-1,
    )


def test_magnetic_field_interface_and_vacuum_extender_are_exact():
    points = jnp.array([[1.8, 0.2, -0.1], [2.0, -0.3, 0.4]])
    expected_grad = jnp.broadcast_to(
        jnp.diag(jnp.array([2.0, -2.0, 0.0])), (2, 3, 3)
    )
    field = MagneticField(_linear_vacuum_field).set_points(points)

    np.testing.assert_allclose(field.B(), _linear_vacuum_field(points))
    np.testing.assert_allclose(field.gradB(), expected_grad)
    np.testing.assert_allclose(field.dB_by_dX(), expected_grad)
    np.testing.assert_allclose(field.AbsB(), field.absB()[:, None])
    expected_grad_absB = jnp.einsum(
        "...i,...ij->...j", field.B(), expected_grad
    ) / field.absB()[:, None]
    np.testing.assert_allclose(field.GradAbsB(), expected_grad_absB)

    vacuum_wout = type(
        "VacuumWout",
        (),
        {"betatotal": 0.0, "wp": 0.0, "ctor": 0.0, "mgrid_file": ""},
    )()
    extender = VmecExtender.from_wout(
        vacuum_wout, external_field=_linear_vacuum_field
    ).set_points(points)
    assert not extender.uses_virtual_casing
    np.testing.assert_allclose(extender.B(), field.B())
    np.testing.assert_allclose(extender.gradB(), expected_grad)

    general = MagneticField(
        lambda p: jnp.stack(
            (p[:, 0] + 2 * p[:, 1], 3 * p[:, 0] - p[:, 1], p[:, 2]),
            axis=-1,
        )
    )
    component_first = jnp.array([[1.0, 2.0, 0.0], [3.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    expected = jnp.broadcast_to(component_first, (len(points), 3, 3))
    np.testing.assert_allclose(general.gradB(points), expected)
    np.testing.assert_allclose(general.dB_by_dX(points), jnp.swapaxes(expected, -1, -2))


def test_parameter_pullback_cache_survives_a_traced_first_call():
    parameters = jnp.array([1.2, -0.7])
    points = jnp.array([[0.4, -0.2, 0.3], [0.8, 0.1, -0.5]])

    def parameterized_field(p, xyz):
        x, y, z = xyz.T
        return jnp.stack((p[0] * x**3 + p[1] * y, p[0] * z, p[1] * x * y), axis=-1)

    field = MagneticField(
        lambda xyz: parameterized_field(parameters, xyz), parameters=parameters,
        parameter_data_fn=lambda p: {"coefficients": p},
        B_from_data=lambda data, xyz: parameterized_field(data["coefficients"], xyz),
    ).set_points(points)
    cotangent = jnp.arange(6.0).reshape(2, 3)
    traced = jax.jit(field.B_vjp)(cotangent)
    expected = jax.vjp(lambda p: parameterized_field(p, points), parameters)[1](cotangent)[0]
    np.testing.assert_allclose(traced, expected, rtol=1e-13)
    np.testing.assert_allclose(field.B_vjp(cotangent), expected, rtol=1e-13)


def test_high_spatial_derivatives_and_parameter_vjps_are_exact():
    parameters = jnp.array([1.2, -0.7])
    points = jnp.array([[0.4, -0.2, 0.3], [0.8, 0.1, -0.5]])

    def parameterized_field(p, xyz):
        x, y, z = xyz.T
        return jnp.stack((p[0] * x**3 + p[1] * y,
                          p[0] * x * y**2 + p[1] * z**2,
                          p[0] * z + p[1] * x**2 * y), axis=-1)

    field = MagneticField(
        lambda xyz: parameterized_field(parameters, xyz),
        parameters=parameters, parameterized_B_fn=parameterized_field,
        dof_names=("p0", "p1")).set_points(points)
    with pytest.raises(ValueError, match="provided together"):
        MagneticField(
            lambda xyz: parameterized_field(parameters, xyz), parameters=parameters,
            parameter_data_fn=lambda p: p)
    with pytest.raises(ValueError, match="not both"):
        MagneticField(
            lambda xyz: parameterized_field(parameters, xyz), parameters=parameters,
            parameterized_B_fn=parameterized_field, parameter_data_fn=lambda p: p,
            B_from_data=parameterized_field)
    with pytest.raises(ValueError, match="dof_names must match"):
        MagneticField(
            lambda xyz: parameterized_field(parameters, xyz),
            parameters=parameters, parameterized_B_fn=parameterized_field,
            dof_names=("p0",))
    factored = MagneticField(
        lambda xyz: parameterized_field(parameters, xyz), parameters=parameters,
        parameter_data_fn=lambda p: {"coefficients": p},
        B_from_data=lambda data, xyz: parameterized_field(data["coefficients"], xyz),
        dof_names=("p0", "p1")).set_points(points)
    def point_field(point):
        return parameterized_field(parameters, point[None])[0]
    expected_second = jax.vmap(jax.jacfwd(jax.jacfwd(point_field)))(points)
    expected_third = jax.vmap(
        jax.jacfwd(jax.jacfwd(jax.jacfwd(point_field))))(points)
    np.testing.assert_allclose(field.gradgradB(), expected_second)
    np.testing.assert_allclose(field.gradgradgradB(), expected_third)

    quantities = [field.B(), field.gradB(), field.gradgradB(), field.gradgradgradB()]
    vjps = [field.B_vjp, field.gradB_vjp, field.gradgradB_vjp,
            field.gradgradgradB_vjp]
    for order, (value, method) in enumerate(zip(quantities, vjps)):
        cotangent = jnp.arange(value.size, dtype=value.dtype).reshape(value.shape) / value.size

        def quantity(p):
            def one_point(point):
                return parameterized_field(p, point[None])[0]
            function = one_point
            for _ in range(order):
                function = jax.jacfwd(function)
            return jax.vmap(function)(points)

        expected = jax.vjp(quantity, parameters)[1](cotangent)[0]
        np.testing.assert_allclose(method(cotangent), expected, rtol=2e-13, atol=2e-13)
        factored_method = (factored.B_vjp, factored.gradB_vjp,
                           factored.gradgradB_vjp, factored.gradgradgradB_vjp)[order]
        np.testing.assert_allclose(
            factored_method(cotangent), expected, rtol=2e-13, atol=2e-13)
    with pytest.raises(ValueError, match="cotangent has shape"):
        factored.B_vjp(jnp.ones((1, 3)))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        field.B_contravariant(jnp.ones(2))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        field.to_xyz(jnp.ones(2))

    # a shallow copy shares the pullback cache: its own points must not leak back
    cotangent = jnp.ones((2, 3, 3))
    first = factored.gradB_vjp(cotangent)
    other = copy.copy(factored).set_points(points[:1] + 0.3)
    other.gradB_vjp(jnp.ones((1, 3, 3)))
    np.testing.assert_allclose(factored.gradB_vjp(cotangent), first, rtol=0, atol=0)
    new_points = points[:1] + 0.15
    factored.set_points_xyz(new_points)
    new_value = factored.B()
    expected_new = jax.vjp(
        lambda p: parameterized_field(p, new_points), parameters
    )[1](jnp.ones_like(new_value))[0]
    np.testing.assert_allclose(
        factored.B_vjp(jnp.ones_like(new_value)), expected_new,
        rtol=2e-13, atol=2e-13)
    assert field.dof_names == ("p0", "p1")

    equilibrium = Equilibrium(
        inp=None, state=None, runtime=None, result=None,
        field_factory=lambda: field)
    final_equilibrium = equilibrium.set_points_xyz(points)
    values = [final_equilibrium.B(), final_equilibrium.gradB(),
              final_equilibrium.gradgradB(), final_equilibrium.gradgradgradB()]
    methods = [final_equilibrium.B_vjp, final_equilibrium.gradB_vjp,
               final_equilibrium.gradgradB_vjp,
               final_equilibrium.gradgradgradB_vjp]
    np.testing.assert_allclose(final_equilibrium.absB(), jnp.linalg.norm(values[0], axis=1))
    for value, method, expected_method in zip(values, methods, vjps):
        cotangent = jnp.ones_like(value)
        np.testing.assert_allclose(method(cotangent), expected_method(cotangent))


def test_spatial_derivatives_compile_once_per_order():
    """Nested ``jacfwd`` must run in one compiled kernel, giving the same values.

    Before the per-order cache the expanded third-derivative graph was
    dispatched primitive by primitive: over a thousand XLA compilations for a
    single point, which is what made the field examples exceed their budgets.
    """
    parameters = jnp.array([1.2, -0.7])
    points = jnp.array([[0.4, -0.2, 0.3]])

    def parameterized_field(p, xyz):
        x, y, z = xyz.T
        return jnp.stack((p[0] * x**3 + p[1] * y,
                          p[0] * x * y**2 + p[1] * z**2,
                          p[0] * z + p[1] * x**2 * y), axis=-1)

    def build():
        return MagneticField(
            lambda xyz: parameterized_field(parameters, xyz), parameters=parameters,
            parameter_data_fn=lambda p: {"coefficients": p},
            B_from_data=lambda data, xyz: parameterized_field(
                data["coefficients"], xyz)).set_points(points)

    eager = build()
    reference = [eager.gradB(), eager.gradgradB(), eager.gradgradgradB(),
                 eager.gradgradgradB_vjp(jnp.ones((1, 3, 3, 3, 3)))]

    compiled: list[str] = []

    class _Counter(logging.Handler):
        def emit(self, record):
            if "Finished XLA compilation of" in record.getMessage():
                compiled.append(record.getMessage())

    field = build()
    logger, handler, level = logging.getLogger("jax"), _Counter(), None
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    counts = []
    try:
        with jax.disable_jit(False):
            for _ in range(2):
                compiled.clear()
                with jax.log_compiles():
                    jitted = [field.gradB(), field.gradgradB(), field.gradgradgradB(),
                              field.gradgradgradB_vjp(jnp.ones((1, 3, 3, 3, 3)))]
                counts.append(len(compiled))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    for expected, got in zip(reference, jitted):
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    # A zero first count would mean the counted message was renamed upstream.
    assert 1 <= counts[0] <= 12, f"the derivative chain took {counts[0]} compilations"
    assert counts[1] == 0, f"repeating the calls recompiled {counts[1]} times"


def test_radial_parity_axis_row_is_extrapolated_not_copied():
    """An ``m > 0`` coefficient ``s**(m/2) (a + b s)`` is reproduced near the axis.

    Its regularized part ``a + b s`` is linear, so the interpolant must recover
    both the value and the s-slope in the first cell.  Copying the first
    surface into the axis row gave a zero slope there and an axis value off by
    ``b/(ns-1)``, independent of the evaluation radius.
    """
    ns = 9
    s_mesh = np.arange(ns)/(ns-1)
    modes = jnp.asarray([1.0, 2.0])
    a, b = np.asarray([0.7, -0.3]), np.asarray([0.4, 1.1])
    table = jnp.asarray(s_mesh[:, None]**(np.asarray(modes)/2)*(a+b*s_mesh[:, None]))
    for s in (1e-6, 0.03, 0.1):
        value, derivative = ext._radial_value_and_derivative(table, jnp.asarray(s), modes)
        powers = np.asarray(modes)/2
        exact = s**powers*(a+b*s)
        exact_derivative = powers*s**(powers-1)*(a+b*s)+s**powers*b
        np.testing.assert_allclose(np.asarray(value), exact, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(derivative), exact_derivative, rtol=1e-10)


@pytest.mark.parametrize("ns", [3, 4, 5, 17])
def test_extender_spline_moments_are_scipy_not_a_knot_second_derivatives(ns):
    """The radial table's moments are the knot second derivatives of SciPy's
    not-a-knot spline on the uniform s mesh, per column; below four nodes they
    are zero (the linear interpolant).  Round-off tolerance."""
    from scipy.interpolate import CubicSpline

    s = np.linspace(0.0, 1.0, ns)
    table = np.stack([np.exp(-3.0 * s), np.sin(5.0 * s) + s**3], axis=1)
    got = np.asarray(ext._spline_moments(jnp.asarray(table)))
    want = CubicSpline(s, table)(s, 2) if ns >= 4 else np.zeros_like(table)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-11 * np.max(np.abs(table)) * (ns - 1) ** 2)


def test_extender_helper_contracts_and_public_equilibrium_aliases():
    """Radial parity, seeded inversion, and the equilibrium field entry points.

    ``_radial_value_and_derivative`` regularizes ``rho**|m|`` spectra before
    interpolating; without modes it interpolates the table directly, with a C2
    cubic spline, so it reproduces a quadratic exactly where the piecewise
    linear interpolant it replaced did not.  The seeded interior inversion
    requires one flux seed per point,
    and near-surface continuation is only defined when the plasma current is
    represented (virtual casing).
    """
    coefficients = jnp.asarray([[0.0], [1.0], [4.0], [9.0]])
    s = jnp.asarray([0.25, 0.5])
    evaluate = lambda modes: jax.vmap(  # noqa: E731
        lambda value: ext._radial_value_and_derivative(
            coefficients, value, modes))(s)
    plain, derivative = evaluate(None)
    # The table is (3 s)^2 on a four-node mesh, which the spline reproduces to
    # round-off; np.interp on the same nodes gives 0.75 and 2.5.
    np.testing.assert_allclose(
        np.asarray(plain)[:, 0], (3.0 * np.asarray(s)) ** 2, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(derivative)[:, 0], 18.0 * np.asarray(s), rtol=1e-12)
    assert np.all(np.asarray(derivative) > 0.0)
    # m = 1 coefficients carry the sqrt(s) parity: the same table is no longer
    # linear in s once the radial power is restored.
    parity, _ = evaluate(jnp.asarray([1.0]))
    assert not np.allclose(np.asarray(parity), np.asarray(plain))

    with pytest.raises(ValueError, match="initial_flux and points"):
        ext._interior_coordinates_and_B(
            {}, jnp.zeros((2, 3)), newton_iterations=1,
            initial_flux=jnp.zeros((1, 3)))

    field = MagneticField(lambda xyz: jnp.zeros_like(xyz))
    with pytest.raises(RuntimeError, match="virtual-casing plasma field"):
        VmecExtender(field).with_graded_quadrature()

    # ``solution``/``solver_context`` are the public names of the solver-native
    # attributes, and a problem-supplied exterior factory wins over the default.
    state, runtime, sentinel = object(), object(), object()
    equilibrium = Equilibrium(
        inp=None, state=state, runtime=runtime, result=None,
        exterior_field_factory=lambda **kwargs: (sentinel, kwargs))
    assert equilibrium.solution is state and equilibrium.solver_context is runtime
    assert equilibrium.exterior_field(nphi=8) == (sentinel, {"nphi": 8})


def test_exterior_vjp_combines_plasma_and_external_dofs(monkeypatch):
    @dataclass(frozen=True)
    class SurfaceData:
        gamma: object
        B_total: object
        normal: object
        area_vector: object

    def surface_data(parameters):
        value = parameters[0] * jnp.ones((3, 2, 2))
        return SurfaceData(value, value, value, value)

    monkeypatch.setattr(
        VmecExtender, "from_surface_data", classmethod(
            lambda cls, data, external_field=None, **kwargs: cls(external_field)))
    field = VmecExtender.from_parameterized_surface_data(
        surface_data, jnp.array([2.0]), external_parameters=jnp.array([3.0]),
        external_field_from_parameters=lambda current:
            lambda xyz: current[0] * xyz,
        dof_names=("boundary",), external_dof_names=("coil current",))
    field.set_points_xyz([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(field.B(), [[3.0, 6.0, 9.0]])
    np.testing.assert_allclose(field.B_vjp(jnp.ones((1, 3))), [0.0, 6.0])
    assert field.dof_names == ("boundary", "coil current")

    with pytest.raises(ValueError, match="provided together"):
        VmecExtender.from_parameterized_surface_data(
            surface_data, jnp.array([2.0]), external_parameters=jnp.array([3.0]))
    with pytest.raises(ValueError, match="external_dof_names require"):
        VmecExtender.from_parameterized_surface_data(
            surface_data, jnp.array([2.0]), external_dof_names=("current",))
    with pytest.raises(ValueError, match="do not provide both"):
        VmecExtender.from_parameterized_surface_data(
            surface_data, jnp.array([2.0]), external_field=lambda xyz: xyz,
            external_parameters=jnp.array([3.0]),
            external_field_from_parameters=lambda current: lambda xyz: current[0] * xyz)
    with pytest.raises(ValueError, match="must match external_parameters"):
        VmecExtender.from_parameterized_surface_data(
            surface_data, jnp.array([2.0]), external_parameters=jnp.array([3.0]),
            external_field_from_parameters=lambda current: lambda xyz: current[0] * xyz,
            external_dof_names=("one", "two"))
    automatically_named = VmecExtender.from_parameterized_surface_data(
        surface_data, jnp.array([2.0]), external_parameters=jnp.array([3.0]),
        external_field_from_parameters=lambda current: lambda xyz: current[0] * xyz,
        dof_names=("boundary",))
    assert automatically_named.dof_names == ("boundary", "external[0]")


def test_interior_field_inverts_flux_coordinates_and_recovers_B():
    ns, major_radius, minor_radius = 7, 1.0, 0.3
    s_mesh = jnp.linspace(0.0, 1.0, ns)
    spectra = {
        "nfp": 1, "ns": ns,
        "xm": jnp.array([0.0, 1.0]), "xn": jnp.array([0.0, 0.0]),
        "xmn": jnp.array([0.0]), "xnn": jnp.array([0.0]),
        "rmnc": jnp.stack((jnp.full(ns, major_radius), minor_radius * jnp.sqrt(s_mesh)), axis=1),
        "zmns": jnp.stack((jnp.zeros(ns), minor_radius * jnp.sqrt(s_mesh)), axis=1),
        "rmns": None, "zmnc": None,
        "bsupu": jnp.zeros((ns, 1)), "bsupv": jnp.ones((ns, 1)),
        "bsupu_s": None, "bsupv_s": None, "lasym": False, "signgs": -1,
    }
    coordinates = jnp.array([[0.4, 0.7, 0.3], [0.8, 4.1, 1.2]])
    s, theta, phi = coordinates.T
    rho = jnp.sqrt(s)
    radius = major_radius + minor_radius * rho * jnp.cos(theta)
    points = jnp.stack((radius * jnp.cos(phi), radius * jnp.sin(phi),
                        minor_radius * rho * jnp.sin(theta)), axis=1)
    field = VmecInteriorField(spectra).set_points(points)

    got_coordinates = field.flux_coordinates()
    np.testing.assert_allclose(got_coordinates[:, 0], s, rtol=0, atol=2e-12)
    np.testing.assert_allclose(
        jnp.mod(got_coordinates[:, 1] - theta + jnp.pi, 2 * jnp.pi) - jnp.pi,
        0.0, rtol=0, atol=2e-12)
    expected_B = jnp.stack((-points[:, 1], points[:, 0], jnp.zeros(2)), axis=1)
    expected_grad = jnp.broadcast_to(
        jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        (2, 3, 3))
    np.testing.assert_allclose(field.B(), expected_B, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(field.gradB(), expected_grad, rtol=0, atol=2e-10)
    np.testing.assert_allclose(field.gradgradB(), 0.0, rtol=0, atol=2e-8)

    # Just inside, just outside, far outside and in the torus hole: exterior
    # points are NaN in s, theta, phi and B alike, never the clipped s = 1.05.
    edge = major_radius + minor_radius
    probe = jnp.array([[edge - 1e-6, 0, 0], [edge + 1e-6, 0, 0], [2.0, 0, 0], [0.5, 0, 0]])
    outside = np.isnan(np.asarray(field.flux_coordinates(probe)))
    np.testing.assert_array_equal(outside, np.isnan(np.asarray(field.B(probe))))
    np.testing.assert_array_equal(outside.all(axis=1), [False, True, True, True])

    axis_points = jnp.array([[major_radius, 0.0, 0.0]])
    field.set_points(axis_points)
    np.testing.assert_allclose(
        field.B(), [[0.0, major_radius, 0.0]], rtol=0, atol=4e-7)
    np.testing.assert_allclose(field.gradB(), expected_grad[:1], rtol=0, atol=2e-10)
    assert jnp.all(jnp.isfinite(field.gradgradB()))
    assert jnp.all(jnp.isfinite(field.gradgradgradB()))

    flux_field = VmecInteriorField(spectra).set_points_flux(coordinates)
    np.testing.assert_allclose(flux_field.get_points_cart(), points, rtol=0, atol=2e-14)
    np.testing.assert_allclose(flux_field.get_points_flux(), coordinates, rtol=0, atol=0)
    np.testing.assert_allclose(flux_field.B(), expected_B, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(flux_field.gradB(), expected_grad, rtol=0, atol=2e-10)
    tracing_field = flux_field.field_in_flux_coordinates()
    np.testing.assert_allclose(
        jax.vmap(tracing_field.B_contravariant)(coordinates),
        jnp.tile(jnp.array([0.0, 0.0, 1.0]), (2, 1)))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        tracing_field.B_contravariant(jnp.ones(2))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        tracing_field.to_xyz(jnp.ones(2))

    equilibrium = Equilibrium(
        inp=None, state=None, runtime=None, result=None,
        field_factory=lambda: flux_field)
    assert equilibrium.set_points(points) is equilibrium
    cylindrical = jnp.stack((jnp.hypot(points[:, 0], points[:, 1]), phi, points[:, 2]), axis=1)
    assert equilibrium.set_points_cyl(cylindrical) is equilibrium
    assert equilibrium.set_points_flux(coordinates) is equilibrium
    assert equilibrium.field_in_flux_coordinates().spectra is spectra
    np.testing.assert_allclose(
        jax.vmap(tracing_field.to_xyz)(coordinates), points, rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        tracing_field.to_xyz_batch(coordinates), points, rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        tracing_field.toroidal_angle_batch(coordinates), phi, rtol=0, atol=0)
    mapped_B = jax.vmap(
        lambda point: jax.jacfwd(tracing_field.to_xyz)(point)
        @ tracing_field.B_contravariant(point))(coordinates)
    np.testing.assert_allclose(mapped_B, expected_B, rtol=2e-12, atol=2e-12)

    # A non-axisymmetric contravariant mode exercises the same radial-parity
    # interpolation in Cartesian queries and the flux-coordinate tracer.
    shaped_spectra = dict(spectra, xmn=jnp.array([0.0, 1.0]),
        xnn=jnp.array([0.0, 0.0]), bsupu=jnp.zeros((ns, 2)),
        bsupv=jnp.stack((jnp.ones(ns), 0.2 * jnp.sqrt(s_mesh)), axis=1))
    shaped_field = VmecInteriorField(shaped_spectra).set_points(points)
    shaped_tracer = shaped_field.field_in_flux_coordinates()
    shaped_mapped_B = jax.vmap(lambda point: jax.jacfwd(shaped_tracer.to_xyz)(point)
        @ shaped_tracer.B_contravariant(point))(coordinates)
    np.testing.assert_allclose(shaped_mapped_B, shaped_field.B(), rtol=2e-11, atol=2e-11)

    # The derivative methods differentiate explicitly in flux coordinates at
    # the root; nesting jacfwd through the implicitly differentiated inversion
    # is the independent route to the same numbers.
    shaped_points = points + jnp.array([[0.01, -0.02, 0.015], [-0.02, 0.01, 0.01]])
    def shaped_B(point):
        return ext._interior_coordinates_and_B(
            shaped_spectra, point[None], newton_iterations=10)[1][0]
    nested = shaped_B
    with jax.disable_jit(False):
        for method in (shaped_field.gradB, shaped_field.gradgradB,
                       shaped_field.gradgradgradB):
            nested = jax.jacfwd(nested)
            expected_nested = jax.jit(jax.vmap(nested))(shaped_points)
            np.testing.assert_allclose(
                method(shaped_points), expected_nested, rtol=1e-10,
                atol=1e-10 * float(jnp.abs(expected_nested).max()))

        # Too few Newton steps must not pass for a field value; a point outside
        # the plasma is still a quiet NaN. The starting guess sweeps the forward
        # map, so an ellipse it lands on almost exactly; a bean-shaped section,
        # whose VMEC poloidal angle runs well away from the polar angle, is far
        # enough from any swept node that one step cannot close the residual.
        bean = dict(
            shaped_spectra,
            xm=jnp.array([0.0, 1.0, 2.0]), xn=jnp.zeros(3),
            rmnc=jnp.concatenate(
                (shaped_spectra["rmnc"],
                 (0.4 * minor_radius * s_mesh)[:, None]), axis=1),
            zmns=jnp.concatenate(
                (shaped_spectra["zmns"],
                 (-0.4 * minor_radius * s_mesh)[:, None]), axis=1))
        inside = ext._flux_coordinates_to_xyz(bean, coordinates)
        starved = VmecInteriorField(bean, newton_iterations=1)
        with pytest.raises(VmecNumericalError, match="did not converge at 2 of 2"):
            starved.B(inside)
        with pytest.raises(VmecNumericalError, match="newton_iterations=1"):
            starved.flux_coordinates(inside)
        assert jnp.all(jnp.isnan(jax.jit(starved.B)(inside)))  # traced: cannot raise
        # Two steps are enough, and the default is exact: the raise above is a
        # starved budget, not a boundary this code cannot invert.
        np.testing.assert_allclose(
            VmecInteriorField(bean, newton_iterations=2).flux_coordinates(inside),
            coordinates, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            VmecInteriorField(bean).flux_coordinates(inside), coordinates,
            rtol=0, atol=2e-12)
        outside = jnp.array([[major_radius + 1.5 * minor_radius, 0.0, 0.0]])
        assert jnp.all(jnp.isnan(shaped_field.B(outside)))

    # Known flux coordinates avoid a fragile generic inverse-map guess for
    # strongly shaped cross-sections while Cartesian derivatives stay fixed
    # at the mapped physical points.
    many_coordinates = jnp.stack((
        jnp.linspace(0.05, 0.95, 6),
        jnp.mod(jnp.arange(6) * 1.7, 2 * jnp.pi),
        jnp.mod(jnp.arange(6) * 0.31, 2 * jnp.pi)), axis=1)
    seeded = VmecInteriorField(shaped_spectra).set_points_flux(many_coordinates)
    seeded_tracer = seeded.field_in_flux_coordinates()
    direct_B = jax.vmap(lambda point: jax.jacfwd(seeded_tracer.to_xyz)(point)
        @ seeded_tracer.B_contravariant(point))(many_coordinates)
    np.testing.assert_allclose(seeded.B(), direct_B, rtol=3e-11, atol=3e-11)
    assert jnp.all(jnp.isfinite(seeded.gradB()))

    # Parameter VJPs use the same seeds but hold the mapped Cartesian points
    # fixed, matching the convention of B_vjp and its spatial derivatives.
    parameters = jnp.array([0.2])

    def spectra_of(p):
        return dict(shaped_spectra,
            rmnc=shaped_spectra["rmnc"].at[:, 0].add(p[0]))

    parameterized = VmecInteriorField(
        spectra_of(parameters), parameters=parameters,
        parameter_data_fn=spectra_of,
        B_from_data=lambda data, xyz: ext._interior_coordinates_and_B(
            data, xyz, newton_iterations=10)[1],
        dof_names=("R00",)).set_points_flux(coordinates)
    fixed_xyz = parameterized.get_points_cart()

    def seeded_B(p):
        return ext._interior_coordinates_and_B(
            spectra_of(p), fixed_xyz, newton_iterations=10,
            initial_flux=coordinates)[1]

    weight = jnp.ones_like(parameterized.B())
    expected_vjp = jax.grad(lambda p: jnp.vdot(seeded_B(p), weight))(parameters)
    np.testing.assert_allclose(
        parameterized.B_vjp(weight), expected_vjp, rtol=2e-10, atol=2e-10)
    with pytest.raises(ValueError, match="cotangent has shape"):
        parameterized.B_vjp(jnp.ones(weight.shape + (3,)))
def test_flux_coordinates_compile_once_and_repeat_for_free():
    """``flux_coordinates`` and its exterior-point check run as compiled kernels.

    Both used to run primitive by primitive: 468 compilations for three points
    here, and over a minute on the HSX wout (858 modes, 501 points, 88 of them
    outside the plasma).  Three kernels and a few element-wise bookkeeping ops
    remain.
    """
    ns, major_radius, minor_radius = 7, 1.0, 0.3
    s_mesh = jnp.linspace(0.0, 1.0, ns)
    spectra = {
        "nfp": 1, "ns": ns,
        "xm": jnp.array([0.0, 1.0]), "xn": jnp.array([0.0, 0.0]),
        "xmn": jnp.array([0.0]), "xnn": jnp.array([0.0]),
        "rmnc": jnp.stack((jnp.full(ns, major_radius), minor_radius * jnp.sqrt(s_mesh)), axis=1),
        "zmns": jnp.stack((jnp.zeros(ns), minor_radius * jnp.sqrt(s_mesh)), axis=1),
        "rmns": None, "zmnc": None,
        "bsupu": jnp.zeros((ns, 1)), "bsupv": jnp.ones((ns, 1)),
        "bsupu_s": None, "bsupv_s": None, "lasym": False, "signgs": -1,
    }
    # Two interior points and one far outside, which takes the loud-failure check.
    points = jnp.array([[1.1, 0.2, 0.05], [0.2, -0.85, -0.1], [2.0, 0.0, 0.0]])
    field = VmecInteriorField(spectra)

    compiled: list[str] = []

    class _Counter(logging.Handler):
        def emit(self, record):
            if "Finished XLA compilation of" in record.getMessage():
                compiled.append(record.getMessage())

    logger, handler = logging.getLogger("jax"), _Counter()
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    counts = []
    try:
        with jax.disable_jit(False):
            for _ in range(2):
                compiled.clear()
                with jax.log_compiles():
                    jitted = field.flux_coordinates(points)
                counts.append(len(compiled))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    # The eager reference runs last, or its primitives would warm the cache.
    eager = VmecInteriorField(spectra).flux_coordinates(points)
    np.testing.assert_allclose(jitted, eager, rtol=0, atol=1e-12)
    assert 1 <= counts[0] <= 24, f"flux_coordinates took {counts[0]} compilations"
    assert counts[1] == 0, f"repeating the call recompiled {counts[1]} times"


def test_interior_geometry_matches_the_wout_table():
    """The interior field and the wout must describe the same surfaces.

    ``_state_field_spectra`` and ``wout_from_state`` build ``rmnc``/``zmns``
    from the same state and must agree exactly; the interior field is the only
    consumer of the former, and it once carried an extra ``sqrt(s)`` on the
    odd-``m`` rows that pulled every interior surface towards the axis while
    leaving the boundary — and so every virtual-casing path — untouched.  The
    identity holds for any state, converged or not, so one iteration is enough.
    """
    from dataclasses import replace

    from vmex.core.input import VmecInput
    from vmex.core.multigrid import solve_multigrid
    from vmex.core.virtual_casing import _state_field_spectra
    from vmex.core.wout import wout_from_state

    deck = REPO / "examples" / "data" / "input.DSHAPE"
    inp = VmecInput.from_file(deck).change_resolution(mpol=4, ntor=0)
    inp = replace(inp, ns_array=np.array([9]), ftol_array=np.array([1e-20]),
                  niter_array=np.array([1]))
    result = solve_multigrid(inp, verbose=False, raise_on_max_iterations=False)

    spectra = _state_field_spectra(inp, result.state)
    wout = wout_from_state(
        inp=inp, state=result.state, fsqr=float(result.fsqr),
        fsqz=float(result.fsqz), fsql=float(result.fsql),
        niter=int(result.iterations), converged=False)

    xm, xn = np.asarray(spectra["xm"]), np.asarray(spectra["xn"])
    order = [int(np.where((np.asarray(wout.xm) == m)
                          & (np.asarray(wout.xn) == n))[0][0])
             for m, n in zip(xm, xn)]
    odd = xm % 2 == 1
    assert odd.any(), "deck has no odd-m modes, so it cannot see the defect"
    # Interior odd-m amplitudes must be non-trivial, or agreement is vacuous.
    interior_odd = np.abs(np.asarray(wout.rmnc)[1:-1][:, odd]).max()
    assert interior_odd > 1e-3, interior_odd

    np.testing.assert_array_equal(
        np.asarray(spectra["rmnc"]), np.asarray(wout.rmnc)[:, order])
    np.testing.assert_array_equal(
        np.asarray(spectra["zmns"]), np.asarray(wout.zmns)[:, order])


def test_magnetic_field_cylindrical_points_round_trip():
    field = MagneticField(_linear_vacuum_field)
    points = jnp.array([[1.8, 0.25, -0.1]])

    assert field.set_points_cyl(points) is field
    np.testing.assert_allclose(field.get_points_cyl(), points)
    np.testing.assert_allclose(
        field.B_cyl(), field.B_cyl(points), rtol=1.0e-14, atol=1.0e-14
    )
    xyz = jnp.array([[1.0, 2.0, 3.0]])
    assert field.set_points_xyz(xyz) is field
    np.testing.assert_allclose(field.get_points_cart(), xyz)
    np.testing.assert_allclose(field.B_contravariant(xyz[0]), field.B(xyz)[0])
    np.testing.assert_allclose(field.to_xyz(xyz[0]), xyz[0])


def test_field_api_validation_and_constructor_routing(monkeypatch, tmp_path):
    points = jnp.array([[2.0, 0.0, 0.1]])
    with pytest.raises(ValueError, match="shape"):
        MagneticField(_linear_vacuum_field).set_points([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="provided together"):
        MagneticField(_linear_vacuum_field, parameters=jnp.ones(1))
    with pytest.raises(RuntimeError, match="set_points"):
        MagneticField(_linear_vacuum_field).B()
    with pytest.raises(ValueError, match="field returned shape"):
        MagneticField(lambda xyz: xyz[:, :2]).B(points)
    with pytest.raises(RuntimeError, match="optimizable parameters"):
        MagneticField(_linear_vacuum_field).set_points(points).B_vjp(jnp.ones((1, 3)))

    expected = (points.shape + (3,), points.shape + (3, 3), points.shape + (3, 3, 3))
    supplied = MagneticField(
        _linear_vacuum_field,
        gradB_fn=lambda xyz: jnp.zeros(xyz.shape + (3,)),
        gradgradB_fn=lambda xyz: jnp.zeros(xyz.shape + (3, 3)),
        gradgradgradB_fn=lambda xyz: jnp.zeros(xyz.shape + (3, 3, 3)),
    )
    assert (supplied.gradB(points).shape, supplied.gradgradB(points).shape,
            supplied.gradgradgradB(points).shape) == expected
    # A NumPy-only B_fn cannot be traced; with an explicit derivative it is a
    # supported field, so B() must never wrap B_fn in jit (enabled here).
    numpy_only = MagneticField(
        lambda xyz: 2.0 * np.asarray(xyz),
        gradB_fn=lambda xyz: np.broadcast_to(2.0 * np.eye(3), xyz.shape + (3,)))
    with jax.disable_jit(False):
        np.testing.assert_allclose(numpy_only.B(points), 2.0 * points)
        np.testing.assert_allclose(numpy_only.gradB(points)[0], 2.0 * np.eye(3))
    for name, function in (
        ("gradient", lambda xyz: jnp.zeros(xyz.shape)),
        ("second", lambda xyz: jnp.zeros(xyz.shape + (3,))),
        ("third", lambda xyz: jnp.zeros(xyz.shape + (3, 3))),
    ):
        kwargs = {"gradB_fn": function} if name == "gradient" else {
            "gradgradB_fn" if name == "second" else "gradgradgradB_fn": function}
        method = {"gradient": "gradB", "second": "gradgradB",
                  "third": "gradgradgradB"}[name]
        with pytest.raises(ValueError, match=name):
            getattr(MagneticField(_linear_vacuum_field, **kwargs), method)(points)

    parameterized = MagneticField(
        _linear_vacuum_field, parameters=jnp.ones(1),
        parameterized_B_fn=lambda p, xyz: p[0] * _linear_vacuum_field(xyz),
    ).set_points(points)
    with pytest.raises(ValueError, match="cotangent"):
        parameterized.B_vjp(jnp.ones((2, 3)))

    field = MagneticField(_linear_vacuum_field).set_points(points)
    np.testing.assert_allclose(field.get_points_cart(), points)
    np.testing.assert_allclose(field.get_points_cyl(), [[2.0, 0.0, 0.1]])

    class CylindricalField:
        @staticmethod
        def b_cyl(r, phi, z):
            return r, 2.0 * phi, z

    assert VmecExtender(CylindricalField()).B(points).shape == points.shape
    with pytest.raises(ValueError, match="external field returned shape"):
        VmecExtender(lambda xyz: xyz[:, :2]).B(points)
    with pytest.raises(TypeError, match="external_field"):
        VmecExtender(object()).B(points)
    with pytest.raises(ValueError, match="at least one"):
        VmecExtender(None)
    with pytest.raises(ValueError, match="near_surface"):
        VmecExtender(_linear_vacuum_field, near_surface="taylor")

    class PlasmaField:
        """A plasma field without quadrature data: evaluated as given."""

        @staticmethod
        def B_plasma_xyz(xyz):
            return jnp.ones_like(xyz)

    direct_plasma = VmecExtender(None, PlasmaField())
    np.testing.assert_allclose(direct_plasma.B(points), 1.0)
    np.testing.assert_allclose(direct_plasma.gradB(points), 0.0)
    assert direct_plasma.uses_virtual_casing
    graded = direct_plasma.with_graded_quadrature(nodes=(16, 32))
    assert graded.near_surface == "graded" and graded.graded_nodes == (16, 32)
    assert direct_plasma.near_surface == "auto"
    np.testing.assert_allclose(graded.B(points), 1.0)  # no surface data to grade

    assert ext._has_plasma_sources(SimpleNamespace(
        betatotal=0.0, wp=0.0, ctor=0.0, presf=np.array([0.0, 1.0])))
    # Dimensional quantities are judged against this equilibrium's own field
    # scale. A vacuum wout carries a residual net current and axis noise in the
    # current-density spectra; an absolute floor called that a plasma source and
    # ran virtual casing on a vacuum equilibrium.
    vacuum = SimpleNamespace(betatotal=1.0e-30, wp=0.0, ctor=1.5e-10, rbtor=2.4,
                             b0=1.2, presf=np.zeros(4),
                             currumnc=np.full(4, 9.9e4))
    assert not ext._has_plasma_sources(vacuum)
    assert ext._has_plasma_sources(SimpleNamespace(
        betatotal=5.0e-3, wp=1.0, ctor=1.0e4, rbtor=2.4, b0=1.2,
        presf=np.full(4, 1.0e4)))
    # A net current large enough to matter is caught with beta still zero.
    assert ext._has_plasma_sources(
        SimpleNamespace(betatotal=0.0, wp=0.0, ctor=1.0e5, rbtor=2.4, b0=1.2))
    data = SimpleNamespace(nextcur=2, mgrid_mode="R", raw_coil_cur=[2.0, 4.0])
    captured = {}
    monkeypatch.setattr(ext, "read_mgrid", lambda path: data)
    def from_mgrid_data(cls, source, extcur):
        captured["extcur"] = extcur
        return _linear_vacuum_field
    monkeypatch.setattr(ext.MgridField, "from_mgrid_data", classmethod(from_mgrid_data))
    wout = SimpleNamespace(betatotal=0.0, wp=0.0, ctor=0.0,
                           mgrid_file="mgrid.nc", extcur=[10.0])
    mgrid_field = VmecExtender.from_wout(wout, base_dir=tmp_path)
    assert mgrid_field.B(points).shape == points.shape
    np.testing.assert_allclose(captured["extcur"], [10.0, 0.0])   # EXTCUR as is
    # A free-boundary wout written without its coil currents (nextcur = 0, as
    # solve_file writes one) used to extend with an identically zero coil field.
    for missing in ([0.0], [], [0.0, 0.0]):
        with pytest.raises(ValueError, match="no coil currents"):
            VmecExtender.from_wout(SimpleNamespace(
                betatotal=0.0, wp=0.0, ctor=0.0, mgrid_file="mgrid.nc",
                extcur=missing), base_dir=tmp_path)
    with pytest.raises(ValueError, match="plasma must"):
        VmecExtender.from_wout(wout, plasma="bad")
    with pytest.raises(ValueError, match="vacuum extension"):
        VmecExtender.from_wout(SimpleNamespace(
            betatotal=0.0, wp=0.0, ctor=0.0, mgrid_file=""))

    from vmex.core import virtual_casing as vc
    sentinel = object()
    spectra = {"marker": 1}
    monkeypatch.setattr(vc, "_state_field_spectra", lambda *a, **k: spectra)
    assert VmecInteriorField.from_state(object(), object()).spectra is spectra
    interior = VmecInteriorField.from_parameterized_state(
        object(), lambda p: (object(), object()), jnp.ones(1), dof_names=("p",))
    assert interior.spectra is spectra and interior.dof_names == ("p",)
    projections = []
    monkeypatch.setattr(vc, "surface_field_data_from_wout",
                        lambda *a, **k: projections.append(k["project_current"]) or "surface")
    monkeypatch.setattr(vc, "surface_field_data_from_state",
                        lambda *a, **k: projections.append(k["project_current"]) or "state")
    monkeypatch.setattr(VmecExtender, "from_surface_data", classmethod(
        lambda cls, surface, **kwargs: sentinel))
    finite = SimpleNamespace(betatotal=0.01, wp=0.0, ctor=0.0, mgrid_file="")
    assert VmecExtender.from_wout(finite, external_field=_linear_vacuum_field) is sentinel
    assert VmecExtender.from_state(object(), object()) is sentinel
    # the curl-free source projection is reachable from both classmethods, off by default
    VmecExtender.from_wout(finite, external_field=_linear_vacuum_field, project_current=True)
    VmecExtender.from_state(object(), object(), project_current=True)
    assert projections == [False, False, True, True]

    from vmex.core import wout as wout_module
    monkeypatch.setattr(wout_module, "read_wout", lambda path: wout)
    assert VmecExtender.from_file(
        tmp_path / "wout.nc", external_field=_linear_vacuum_field).B(points).shape == points.shape

    monkeypatch.setattr(VmecExtender, "from_state", classmethod(
        lambda cls, *args, **kwargs: ("state", kwargs.get("external_field"))))
    monkeypatch.setattr(VmecExtender, "from_wout", classmethod(
        lambda cls, *args, **kwargs: ("wout", kwargs.get("external_field"))))
    from vmex.core import freeboundary
    monkeypatch.setattr(freeboundary, "_external_field_from_input", lambda inp: "coils")
    equilibrium = SimpleNamespace(inp=SimpleNamespace(lfreeb=True), state=object(), wout=finite)
    assert VmecExtender.from_equilibrium(equilibrium) == ("state", "coils")
    with pytest.raises(ValueError, match="plasma must"):
        VmecExtender.from_equilibrium(equilibrium, plasma="bad")
    equilibrium.wout = wout
    assert VmecExtender.from_equilibrium(equilibrium, plasma="vacuum") == ("wout", "coils")

    fallback = Equilibrium(inp="input", state="state", runtime="runtime", result=None)
    interior_field = MagneticField(_linear_vacuum_field)
    monkeypatch.setattr(VmecInteriorField, "from_state", classmethod(
        lambda cls, inp, state, **kwargs: interior_field))
    monkeypatch.setattr(VmecExtender, "from_equilibrium", classmethod(
        lambda cls, equilibrium, **kwargs: (equilibrium, kwargs)))
    assert fallback.field is interior_field
    assert fallback.exterior_field(plasma="vacuum") == (fallback, {"plasma": "vacuum"})


def test_volume_average_beta_is_plasma_to_magnetic_energy_ratio(monkeypatch):
    from vmex.core import statephysics

    energies = SimpleNamespace(wp=1.0, wb=4.0)
    monkeypatch.setattr(
        statephysics, "_field_chain", lambda state, runtime: (None,) * 4 + (energies,))
    assert float(statephysics.volume_average_beta(None, None)) == pytest.approx(0.25)
    energies.wb = 0.0
    assert float(statephysics.volume_average_beta(None, None)) == 0.0


# ---------------------------------------------------------------------------
# Read + round-trip
# ---------------------------------------------------------------------------


def test_round_trip_read_write_read(data: MgridData, tmp_path: Path) -> None:
    out = tmp_path / "mgrid_roundtrip.nc"
    write_mgrid(out, data)
    back = read_mgrid(out)

    assert (back.ir, back.jz, back.kp) == (data.ir, data.jz, data.kp)
    assert (back.nfp, back.nextcur) == (data.nfp, data.nextcur)
    assert (back.rmin, back.rmax, back.zmin, back.zmax) == (
        data.rmin,
        data.rmax,
        data.zmin,
        data.zmax,
    )
    assert back.mgrid_mode == data.mgrid_mode
    assert back.coil_groups == data.coil_groups
    assert back.raw_coil_cur == data.raw_coil_cur
    np.testing.assert_array_equal(back.br, data.br)
    np.testing.assert_array_equal(back.bp, data.bp)
    np.testing.assert_array_equal(back.bz, data.bz)


def test_write_mgrid_has_no_numpy_deprecation(data: MgridData, tmp_path: Path) -> None:
    """netCDF4's internal NumPy-2.5 reshape warning stays locally isolated."""
    out = tmp_path / "mgrid_warning_free.nc"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        write_mgrid(out, data)
    assert out.is_file()


def test_missing_file_raises_mgrid_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_mgrid.nc"
    with pytest.raises(MgridNotFoundError):
        read_mgrid(missing)
    with pytest.raises(MgridNotFoundError):
        MgridField.from_file(missing)


# ---------------------------------------------------------------------------
# Interpolated field properties
# ---------------------------------------------------------------------------


def test_extcur_scaling_is_linear(data: MgridData) -> None:
    r, phi, z = _random_points(data, n=50, seed=7)
    base = 1.0 + np.arange(data.nextcur, dtype=float)
    f1 = MgridField.from_mgrid_data(data, extcur=base)
    f3 = MgridField.from_mgrid_data(data, extcur=3.0 * base)
    for a, b in zip(f1.b_cyl(r, phi, z), f3.b_cyl(r, phi, z)):
        np.testing.assert_allclose(3.0 * np.asarray(a), np.asarray(b), rtol=1e-13, atol=0.0)


def test_deck_extcur_multiplies_the_table_in_every_mgrid_mode(
        data: MgridData, tmp_path: Path) -> None:
    """A deck's field is ``sum_g EXTCUR[g] * B_g`` whatever ``mgrid_mode`` says.

    VMEC2000 reads ``raw_coil_cur`` and ``mgrid_mode`` but never uses them:
    ``read_mgrid_nc`` adds ``extcur(ig) * B_g`` for every group
    (``LIBSTELL mgrid_mod.f``, ``sum_bfield``).  Dividing ``EXTCUR`` by
    ``raw_coil_cur`` for mode-R files scaled a MAKEGRID raw table (``EXTCUR =
    1``, ``raw_coil_cur`` the coil current in A) down by that current.  The
    default with no deck stays the file's own field: ``raw_coil_cur`` times a
    mode-S table, one times a mode-R/N table.
    """
    from vmex.core.freeboundary import _external_field_from_input

    r, phi, z = _random_points(data, n=40, seed=11)
    table = MgridField.from_mgrid_data(data, extcur=np.ones(data.nextcur)).b_cyl(r, phi, z)
    raw = tuple(2.0e4 for _ in range(data.nextcur))
    for mode, factor in (("S", 2.0e4), ("R", 1.0), ("N", 1.0)):
        variant = replace(data, mgrid_mode=mode, raw_coil_cur=raw)
        default = MgridField.from_mgrid_data(variant).b_cyl(r, phi, z)
        path = tmp_path / f"mgrid_{mode}.nc"
        write_mgrid(path, variant)
        deck = SimpleNamespace(extcur=[-1.5] * data.nextcur, mgrid_file=str(path))
        solver = _external_field_from_input(deck).b_cyl(r, phi, z)
        for got, want, loaded in zip(default, table, solver):
            np.testing.assert_allclose(got, factor * np.asarray(want), rtol=1e-14, atol=0.0)
            np.testing.assert_allclose(loaded, -1.5 * np.asarray(want), rtol=1e-14, atol=0.0)
    cubic = MgridField.from_input(SimpleNamespace(extcur=None, mgrid_file="unused"), path, order=3)
    assert cubic.order == 3 and not np.any(cubic.extcur)


def test_deck_extcur_pads_missing_groups_and_rejects_dropped_currents(data: MgridData) -> None:
    """EXTCUR beyond the mgrid's coil groups is an error, not a silent drop.

    VMEC2000's ``read_mgrid`` reads ``extcur(ig)`` for the file's ``nextcur``
    groups only, so a deck written for a two-group mgrid runs on a one-group
    table with its second current ignored; VMEC++ rejects the length
    mismatch.  VMEX keeps the VMEC2000 padding (missing entries are zero,
    trailing zeros are harmless) and stops on a nonzero entry that has no
    group, which would change the field it was written for.
    """
    assert data.nextcur == 1
    np.testing.assert_array_equal(deck_extcur([-12.0], data), [-12.0])
    np.testing.assert_array_equal(deck_extcur([-12.0, 0.0, 0.0], data), [-12.0])
    np.testing.assert_array_equal(deck_extcur(None, data), [0.0])
    np.testing.assert_array_equal(deck_extcur([], data), [0.0])
    two = replace(data, nextcur=2, coil_groups=("a", "b"), raw_coil_cur=(1.0, 1.0),
                  br=np.repeat(data.br, 2, 0), bp=np.repeat(data.bp, 2, 0),
                  bz=np.repeat(data.bz, 2, 0))
    np.testing.assert_array_equal(deck_extcur([3.0], two), [3.0, 0.0])  # VMEC2000: group 2 off

    with pytest.raises(VmecInputError) as exc:
        deck_extcur([-12.0, -2.55], data)
    assert exc.value.ier_flag == 5
    assert "EXTCUR(2) = -2.55" in exc.value.hint and "1 coil group but" in exc.value.hint
    with pytest.raises(VmecInputError, match="ERROR READING INPUT"):
        deck_extcur([0.0, 0.0, 4.0], data)

    deck = SimpleNamespace(extcur=[-12.0, -2.55], mgrid_file=str(MGRID_PATH))
    with pytest.raises(VmecInputError, match="ERROR READING INPUT"):
        MgridField.from_input(deck)
    deck.extcur = [-12.0]
    np.testing.assert_array_equal(MgridField.from_input(deck).extcur, [-12.0])


def test_cli_plan_rejects_deck_extcur_the_mgrid_cannot_apply(tmp_path: Path) -> None:
    """``vmex <deck>`` stops before the solve, with the extra entry named."""
    from vmex.core.cli import _free_boundary_plan
    from vmex.core.input import VmecInput

    deck = REPO / "examples" / "data" / "input.cth_like_free_bdy_lasym_small"
    inp = VmecInput.from_file(deck)
    assert np.asarray(inp.extcur).size == 1  # the shipped deck is consistent
    plan = _free_boundary_plan(SimpleNamespace(coils=None), inp, deck, emit=lambda *a, **k: None)
    np.testing.assert_array_equal(plan.extcur, np.asarray(inp.extcur))

    bad = replace(inp, extcur=np.asarray([-12.0, -2.55]))
    with pytest.raises(VmecInputError) as exc:
        _free_boundary_plan(SimpleNamespace(coils=None), bad, deck, emit=lambda *a, **k: None)
    assert "EXTCUR(2) = -2.55" in exc.value.hint


def test_raw_current_table_reproduces_the_vmec2000_pairing(data: MgridData, tmp_path: Path) -> None:
    """MAKEGRID raw mode: table times the currents, ``EXTCUR = 1``.

    VMEC2000 (PARVMEC 9.0) on the full CTH-like deck gives the same wout for
    the bundled table at ``EXTCUR = 4700, 1000`` and for that table times the
    currents (``raw_coil_cur = 4700, 1000``, mode R) at ``EXTCUR = 1, 1``:
    volume 0.306998 m^3, beta 1.872e-3, iota edge 0.86486.  VMEX matches both to
    2e-5; before #591 it divided the second by the currents and diverged.
    """
    from vmex.core.cli import _mgrid_banner
    from vmex.core.freeboundary import _external_field_from_input

    cur = np.arange(1, data.nextcur + 1) * 4.7e3
    raw = replace(data, mgrid_mode="R", raw_coil_cur=tuple(cur),
                  br=data.br * cur[:, None, None, None], bp=data.bp * cur[:, None, None, None],
                  bz=data.bz * cur[:, None, None, None])
    write_mgrid(tmp_path / "raw.nc", raw)
    write_mgrid(tmp_path / "ref.nc", data)
    r, phi, z = _random_points(data, n=40, seed=5)
    ref = _external_field_from_input(SimpleNamespace(extcur=list(cur), mgrid_file=str(tmp_path / "ref.nc")))
    got = _external_field_from_input(SimpleNamespace(extcur=[1.0] * data.nextcur, mgrid_file=str(tmp_path / "raw.nc")))
    for a, b in zip(got.b_cyl(r, phi, z), ref.b_cyl(r, phi, z)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0.0)
    assert "applied twice" not in _mgrid_banner(tmp_path / "raw.nc", raw, np.ones(data.nextcur))
    assert "applied twice" in _mgrid_banner(tmp_path / "raw.nc", raw, cur)


def test_sum_groups_reads_the_same_field_into_one_group(
        data: MgridData, tmp_path: Path) -> None:
    """Summing the groups while reading gives the per-group field at 1/nextcur the size.

    On the 5.8 GB HSX mgrid (12 groups) this cut peak memory from 6.1 GB to
    0.63 GB and interpolation 17x.  A zero-current group is skipped, not read.
    """
    r, phi, z = _random_points(data, n=40, seed=5)
    two = replace(data, nextcur=3, coil_groups=("a", "b", "c"), raw_coil_cur=(2.0, -3.0, 5.0),
                  br=np.concatenate((data.br, 0.5 * data.br, data.br)),
                  bp=np.concatenate((data.bp, -data.bp, data.bp)),
                  bz=np.concatenate((data.bz, 2.0 * data.bz, data.bz)))
    for mode in ("S", "R"):
        path = tmp_path / f"mgrid_{mode}.nc"
        write_mgrid(path, replace(two, mgrid_mode=mode))
        for extcur in (None, [1.5, -0.25, 0.0]):
            summed = read_mgrid(path, sum_groups=True, extcur=extcur)
            assert (summed.nextcur, summed.mgrid_mode, summed.raw_coil_cur) == (1, "S", (1.0,))
            assert summed.br.shape == (1,) + data.br.shape[1:]
            got = MgridField.from_file(path, extcur, sum_groups=True).b_cyl(r, phi, z)
            want = MgridField.from_file(path, extcur).b_cyl(r, phi, z)
            for a, b in zip(got, want):
                np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-15)
    with pytest.raises(ValueError, match="only with sum_groups"):
        read_mgrid(path, extcur=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="does not match nextcur"):
        read_mgrid(path, sum_groups=True, extcur=[1.0])


def test_jit_equivalence(data: MgridData) -> None:
    r, phi, z = _random_points(data, n=100, seed=42)
    field = MgridField.from_mgrid_data(data)  # extcur defaults to raw currents

    @jax.jit
    def eval_field(f: MgridField, rr, pp, zz):
        return f.b_cyl(rr, pp, zz)

    eager = field.b_cyl(r, phi, z)
    jitted = eval_field(field, r, phi, z)
    for a, b in zip(eager, jitted):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-14, atol=0.0)


def test_grad_wrt_extcur_is_exact_for_a_field_linear_in_extcur(data: MgridData) -> None:
    """B = sum_k I_k B_k, so sum |B|^2 is quadratic in I and Euler's identity I . grad = 2 sum |B|^2 holds."""
    r, phi, z = _random_points(data, n=64, seed=3)
    field = MgridField.from_mgrid_data(data)

    def bsq_sum(extcur):
        f = MgridField.from_mgrid_data(data, extcur=extcur)
        br, bp, bz = f.b_cyl(r, phi, z)
        return jnp.sum(br**2 + bp**2 + bz**2)

    extcur = jnp.asarray(field.extcur)
    value, g = jax.value_and_grad(bsq_sum)(extcur)
    assert g.shape == (data.nextcur,) and float(value) > 0.0
    np.testing.assert_allclose(float(jnp.dot(g, extcur)), 2.0 * float(value), rtol=1e-12)


def test_tricubic_interpolation_is_third_order_and_continuously_differentiable() -> None:
    """``order=3`` converges at third order and its gradient has no cell-face jumps."""

    def field(points):
        x, y, z = np.asarray(points).T
        return np.stack((np.sin(2.0 * x) * np.cos(z), np.cos(y) * np.exp(0.5 * z),
                         np.sin(x + y) + z**2), axis=-1)

    def b_xyz(f, xyz):
        r, phi = jnp.hypot(xyz[..., 0], xyz[..., 1]), jnp.arctan2(xyz[..., 1], xyz[..., 0])
        br, bp, bz = f.b_cyl(r, phi, xyz[..., 2])
        return jnp.stack((br * jnp.cos(phi) - bp * jnp.sin(phi),
                          br * jnp.sin(phi) + bp * jnp.cos(phi), bz), axis=-1)

    rng = np.random.default_rng(0)
    r = rng.uniform(1.2, 1.8, 200)
    phi = rng.uniform(0.0, 2.0 * np.pi, 200)
    xyz = np.stack((r * np.cos(phi), r * np.sin(phi), rng.uniform(-0.3, 0.3, 200)), axis=-1)
    errors = {}
    for n in (17, 33):
        data = tabulate_cartesian_field(field, rmin=1.0, rmax=2.0, zmin=-0.5, zmax=0.5,
                                        ir=n, jz=n, kp=2 * (n - 1), nfp=1)
        for order in (1, 3):
            f = MgridField.from_mgrid_data(data, extcur=[1.0], order=order)
            errors[n, order] = np.abs(np.asarray(b_xyz(f, jnp.asarray(xyz))) - field(xyz)).max()
    assert errors[33, 3] < 0.05 * errors[33, 1], errors
    assert errors[17, 3] / errors[33, 3] > 6.0, errors  # third order; trilinear gives 4
    # Grid nodes are reproduced, and the jit/pytree path keeps the order.
    cubic = MgridField.from_mgrid_data(data, extcur=[1.0], order=3)
    node = jnp.array([[1.5, 0.0, 0.0]])
    np.testing.assert_allclose(b_xyz(cubic, node), field(node), rtol=0, atol=1e-13)
    np.testing.assert_allclose(jax.jit(b_xyz)(cubic, node), b_xyz(cubic, node), rtol=1e-14, atol=0)
    # d B / d R across the cell face at R = 1.5: continuous for order 3 only.
    face = jnp.array([1.5 * np.cos(0.05), 1.5 * np.sin(0.05), 0.07])  # R = 1.5 is a node
    jumps = {}
    for order in (1, 3):
        f = MgridField.from_mgrid_data(data, extcur=[1.0], order=order)
        radial = jax.grad(lambda x, f=f: b_xyz(f, x)[0])
        jumps[order] = float(jnp.abs(radial(face * (1 + 1e-9)) - radial(face * (1 - 1e-9))).max())
    assert jumps[3] < 1e-6 < jumps[1], jumps
    with pytest.raises(ValueError, match="order must be 1"):
        MgridField.from_mgrid_data(data, extcur=[1.0], order=2)


def test_tabulate_cartesian_callable_and_cylindrical_conversion() -> None:
    def field(points):
        p = np.asarray(points)
        return np.stack((2.0 + 0.1 * p[:, 0], -3.0 + 0.2 * p[:, 1], 4.0 + 0.3 * p[:, 2]), axis=-1)

    data = tabulate_cartesian_field(
        field,
        rmin=0.5,
        rmax=1.5,
        zmin=-0.4,
        zmax=0.4,
        ir=5,
        jz=4,
        kp=12,
        nfp=2,
    )
    sampled = MgridField.from_mgrid_data(data, extcur=[1.7])
    # Test exact grid points: no interpolation error obscures the Cartesian
    # -> cylindrical convention.
    phi = np.arange(data.kp) * 2.0 * np.pi / (data.nfp * data.kp)
    r = np.full_like(phi, 1.0)
    z = np.zeros_like(phi)
    xyz = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=-1)
    direct = 1.7 * field(xyz)
    br, bp, bz = (np.asarray(v) for v in sampled.b_cyl(r, phi, z))
    np.testing.assert_allclose(br, direct[:, 0] * np.cos(phi) + direct[:, 1] * np.sin(phi))
    np.testing.assert_allclose(bp, -direct[:, 0] * np.sin(phi) + direct[:, 1] * np.cos(phi))
    np.testing.assert_allclose(bz, direct[:, 2])


def test_parameterized_cartesian_tabulation_retains_control_derivatives() -> None:
    def field(parameters, points):
        return parameters[0] * jnp.stack(
            (points[:, 0], -points[:, 1], jnp.ones(points.shape[0])), axis=1)

    def diagnostic(parameters):
        sampled = MgridField.from_parameterized_cartesian_field(
            field, parameters, rmin=0.5, rmax=1.5, zmin=-0.4, zmax=0.4,
            ir=4, jz=3, kp=8, nfp=2)
        br, bp, bz = sampled.b_cyl(
            jnp.asarray([1.0]), jnp.asarray([0.0]), jnp.asarray([0.0]))
        return br[0] + 2.0 * bp[0] + 3.0 * bz[0]

    parameters = jnp.asarray([1.7])
    np.testing.assert_allclose(diagnostic(parameters), 4.0 * parameters[0])
    np.testing.assert_allclose(jax.grad(diagnostic)(parameters), jnp.asarray([4.0]))
    np.testing.assert_allclose(
        jax.jit(jax.grad(diagnostic))(parameters), jnp.asarray([4.0]))

    # A silently degenerate grid would tabulate a field VMEC cannot use.
    bounds = dict(rmin=0.5, rmax=1.5, zmin=-0.4, zmax=0.4, ir=4, jz=3, kp=8, nfp=2)
    with pytest.raises(ValueError, match="ir and jz must be"):
        MgridField.from_parameterized_cartesian_field(
            field, parameters, **{**bounds, "jz": 1})
    with pytest.raises(ValueError, match="rmax>rmin"):
        MgridField.from_parameterized_cartesian_field(
            field, parameters, **{**bounds, "rmax": 0.5})
    with pytest.raises(ValueError, match="expected"):
        MgridField.from_parameterized_cartesian_field(
            lambda p, points: jnp.zeros((points.shape[0], 2)), parameters, **bounds)


def test_tabulate_simsopt_set_points_protocol() -> None:
    class FakeSimsoptField:
        def set_points(self, points):
            self.points = np.asarray(points)

        def B(self):
            return np.column_stack(
                (self.points[:, 0] * 0 + 1.0, self.points[:, 1] * 0 + 2.0, self.points[:, 2] * 0 + 3.0)
            )

    data = tabulate_cartesian_field(
        FakeSimsoptField(),
        rmin=0.4,
        rmax=1.0,
        zmin=-0.2,
        zmax=0.2,
        ir=3,
        jz=3,
        kp=5,
        nfp=1,
    )
    assert data.br.shape == (1, 5, 3, 3)
    assert np.all(np.isfinite(data.br))
    assert np.all(np.isfinite(data.bp))
    np.testing.assert_allclose(data.bz, 3.0)


def test_tabulate_actual_essos_biot_savart() -> None:
    pytest.importorskip("essos")
    from essos.coils import Coils, Curves
    from essos.fields import BiotSavart

    dofs = np.zeros((2, 3, 3))
    for i, phi0 in enumerate((0.2, 0.8)):
        dofs[i, 0, 0], dofs[i, 0, 2] = 0.8 * np.cos(phi0), 0.25 * np.cos(phi0)
        dofs[i, 1, 0], dofs[i, 1, 2] = 0.8 * np.sin(phi0), 0.25 * np.sin(phi0)
        dofs[i, 2, 1] = 0.25
    bs = BiotSavart(Coils(Curves(jnp.asarray(dofs), 32, 1, False), jnp.asarray([1.0e5, -0.7e5])))
    data = tabulate_cartesian_field(
        bs,
        rmin=0.25,
        rmax=0.55,
        zmin=-0.15,
        zmax=0.15,
        ir=3,
        jz=3,
        kp=4,
        nfp=1,
    )
    assert np.all(np.isfinite(data.br))
    # At table nodes, cylindrical components must reconstruct ESSOS' direct
    # Cartesian field to roundoff.
    k, j, i = 1, 1, 1
    phi = k * 2.0 * np.pi / data.kp
    r = np.linspace(data.rmin, data.rmax, data.ir)[i]
    z = np.linspace(data.zmin, data.zmax, data.jz)[j]
    direct = np.asarray(bs.B(jnp.asarray([r * np.cos(phi), r * np.sin(phi), z])))
    reconstructed = np.asarray(
        [
            data.br[0, k, j, i] * np.cos(phi) - data.bp[0, k, j, i] * np.sin(phi),
            data.br[0, k, j, i] * np.sin(phi) + data.bp[0, k, j, i] * np.cos(phi),
            data.bz[0, k, j, i],
        ]
    )
    np.testing.assert_allclose(reconstructed, direct, rtol=1e-13, atol=1e-15)


# ---------------------------------------------------------------------------
# ESSOS cross-read
# ---------------------------------------------------------------------------


def test_essos_reads_same_grid_and_fields(data: MgridData) -> None:
    essos_mgrid = pytest.importorskip(
        "essos.mgrid", reason="requires ESSOS feature/mgrid-from-coils"
    )
    eg = essos_mgrid.MGrid.from_file(MGRID_PATH)

    # ESSOS naming: nr/nz/nphi == ir/jz/kp; same extents and nfp.
    assert (eg.nr, eg.nz, eg.nphi, eg.nfp) == (data.ir, data.jz, data.kp, data.nfp)
    assert (eg.rmin, eg.rmax, eg.zmin, eg.zmax) == (
        data.rmin,
        data.rmax,
        data.zmin,
        data.zmax,
    )
    assert eg.n_ext_cur == data.nextcur
    assert eg.mode == data.mgrid_mode
    np.testing.assert_array_equal(np.asarray(eg.raw_coil_current), np.asarray(data.raw_coil_cur))
    # ESSOS strips via _unpack (whitespace only) — same convention as ours.
    assert tuple(eg.coil_names) == data.coil_groups

    # Per-group field tables: ESSOS stores a list of (nphi, nz, nr) arrays,
    # ours is stacked (nextcur, kp, jz, ir) — identical per-group content.
    for i in range(data.nextcur):
        np.testing.assert_array_equal(np.asarray(eg.br_arr[i]), data.br[i])
        np.testing.assert_array_equal(np.asarray(eg.bp_arr[i]), data.bp[i])
        np.testing.assert_array_equal(np.asarray(eg.bz_arr[i]), data.bz[i])


def test_essos_reads_our_written_file(data: MgridData, tmp_path: Path) -> None:
    essos_mgrid = pytest.importorskip(
        "essos.mgrid", reason="requires ESSOS feature/mgrid-from-coils"
    )
    out = tmp_path / "mgrid_for_essos.nc"
    write_mgrid(out, data)
    eg = essos_mgrid.MGrid.from_file(out)
    assert (eg.nr, eg.nz, eg.nphi, eg.nfp) == (data.ir, data.jz, data.kp, data.nfp)
    assert eg.n_ext_cur == data.nextcur
    for i in range(data.nextcur):
        np.testing.assert_array_equal(np.asarray(eg.br_arr[i]), data.br[i])
        np.testing.assert_array_equal(np.asarray(eg.bp_arr[i]), data.bp[i])
        np.testing.assert_array_equal(np.asarray(eg.bz_arr[i]), data.bz[i])


def _essos_lp_qa_coils():
    """The bundled Landreman-Paul QA coil set, loaded through released ESSOS."""
    coils_mod = pytest.importorskip("essos.coils")
    pytest.importorskip("essos.fields")
    path = REPO / "examples" / "data" / "ESSOS_biot_savart_LandremanPaulQA.json"
    return coils_mod.Coils.from_json(str(path))


def test_from_coils_defaults_bracket_the_coil_set() -> None:
    coils = _essos_lp_qa_coils()
    field = MgridField.from_coils(coils, ir=8, jz=8, kp=4)

    gamma = np.asarray(coils.gamma).reshape(-1, 3)
    radius, height = np.hypot(gamma[:, 0], gamma[:, 1]), gamma[:, 2]
    assert field.nfp == int(coils.nfp)
    # Bounding box grown by the 10% default margin, with R kept positive.
    assert 0.0 < field.rmin < radius.min() and field.rmax > radius.max()
    assert field.zmin < height.min() and field.zmax > height.max()
    assert np.all(np.isfinite(np.asarray(field.br)))


def test_from_coils_passes_the_interpolation_order() -> None:
    """A coil set tabulated for tracing needs the C1 tricubic interpolant."""
    coils = _essos_lp_qa_coils()
    from essos.fields import BiotSavart

    bounds = dict(rmin=0.6, rmax=1.4, zmin=-0.3, zmax=0.3, ir=32, jz=24, kp=24)
    linear = MgridField.from_coils(coils, **bounds)
    cubic = MgridField.from_coils(coils, **bounds, order=3)
    assert (linear.order, cubic.order) == (1, 3)
    np.testing.assert_array_equal(np.asarray(cubic.br), np.asarray(linear.br))
    rng = np.random.default_rng(0)
    r, phi, z = rng.uniform(0.8, 1.2, 64), rng.uniform(0, 2 * np.pi, 64), rng.uniform(-0.15, 0.15, 64)
    xyz = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    exact = np.asarray(jax.vmap(BiotSavart(coils).B)(jnp.asarray(xyz)))
    bz_exact = exact[:, 2]
    errors = [np.median(np.abs(np.asarray(field.b_cyl(jnp.asarray(r), jnp.asarray(phi), jnp.asarray(z))[2]) - bz_exact))
              for field in (linear, cubic)]
    assert errors[1] < 0.3 * errors[0]


def test_from_coils_batches_the_essos_single_point_biot_savart() -> None:
    """The vmapped ESSOS branch must agree with the pointwise protocol.

    ``essos.fields.BiotSavart.B`` takes one point, so the tabulator vmaps it
    in chunks rather than looping in Python.  A 4x4x2 grid is small enough to
    check the batched values against explicit per-point calls.
    """
    coils = _essos_lp_qa_coils()
    from essos.fields import BiotSavart

    bounds = dict(rmin=0.6, rmax=1.4, zmin=-0.3, zmax=0.3, ir=4, jz=4, kp=2)
    batched = MgridField.from_coils(coils, **bounds)
    biot_savart = BiotSavart(coils)

    phi = np.arange(bounds["kp"]) * (2.0 * np.pi / (int(coils.nfp) * bounds["kp"]))
    r = np.linspace(bounds["rmin"], bounds["rmax"], bounds["ir"])
    z = np.linspace(bounds["zmin"], bounds["zmax"], bounds["jz"])
    pp, zz, rr = np.meshgrid(phi, z, r, indexing="ij")
    pointwise = np.stack([
        np.asarray(biot_savart.B(jnp.asarray(point)), dtype=float)
        for point in np.stack(
            (rr * np.cos(pp), rr * np.sin(pp), zz), axis=-1).reshape(-1, 3)
    ]).reshape(pp.shape + (3,))
    bx, by, bz = np.moveaxis(pointwise, -1, 0)
    np.testing.assert_allclose(
        np.asarray(batched.br[0]), bx * np.cos(pp) + by * np.sin(pp), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(batched.bp[0]), -bx * np.sin(pp) + by * np.cos(pp), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(batched.bz[0]), bz, rtol=1e-12)

    # Same field object through the generic adapter: same table, since the
    # ESSOS branch of ``_cartesian_field_values`` is what both paths take.
    generic = MgridField.from_cartesian_field(
        biot_savart, nfp=int(coils.nfp), **bounds)
    np.testing.assert_array_equal(np.asarray(generic.br), np.asarray(batched.br))


def test_external_field_accepts_essos_coils_and_fields():
    pytest.importorskip("essos")
    import jax
    from essos.coils import Coils
    from essos.fields import BiotSavart

    coils = Coils.from_json(str(Path(__file__).parents[1] / "examples" / "data" / "ESSOS_biot_savart_LandremanPaulQA.json"))
    points = jnp.array([[1.0, 0.1, 0.05], [0.9, -0.2, 0.0]])
    expected = jax.vmap(BiotSavart(coils).B)(points)
    for source in (coils, BiotSavart(coils)):
        np.testing.assert_allclose(ext._field_cartesian(source, points), expected, rtol=1e-12)
