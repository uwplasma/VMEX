"""Independent tests for the high-order toroidal strong-force oracle."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vmex.core import strong_force
from vmex.core.fourier import Resolution
from vmex.core.boozer_tables import high_order_boozer_input_tables
from vmex.core.input import VmecInput
from vmex.core.omnigenity import boozer_spectrum_high_order
from vmex.core.profiles import MU0
from vmex.core.profiles import iota as input_iota, pressure as input_pressure
from vmex.core.polish import (
    evaluate_tensorized_strong_force,
    evaluate_variational_fields,
    make_native_gauge_plan,
    make_variational_plan,
    minimum_signed_jacobian,
    native_tangential_gauge_matrix,
    native_physical_force_residual,
    native_tangential_gauge_residual,
    native_coordinate_scales,
)
from vmex.core.polish import (
    make_native_correction_layout,
)
from vmex.core.radial_basis import BSplineBasis
from vmex.core.solver import _initial_state, prepare_runtime, resolution_from_input
from vmex.core.strong_force import (
    FORCE_ERROR_MEASURE_LABELS,
    HighOrderEquilibriumState,
    append_high_order_state_modes,
    certify_strong_force,
    evaluate_high_order_fields,
    evaluate_high_order_surface,
    evaluate_magnetic_pressure_gradient,
    evaluate_strong_force,
    force_error_measures,
    high_order_state_from_wout,
    insert_high_order_state_knots,
    lift_high_order_state,
    plot_strong_force_report,
)
from vmex.core.wout import wout_from_state
from vmex.core.virtual_casing import surface_field_data_from_high_order

jax.config.update("jax_enable_x64", True)


def _constant_toroidal_field_state(*, degree: int = 5, desc_orientation: bool = False) -> HighOrderEquilibriumState:
    """Concentric circular surfaces carrying constant toroidal field B=-e_phi."""

    basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 5), degree=degree)
    m = np.asarray([0, 1])
    n = np.asarray([0, 0])
    zeros = np.zeros((2, basis.size))
    r_cos = zeros.copy()
    z_sin = zeros.copy()
    r_cos[0] = 10.0
    r_cos[1] = 1.0
    z_sign = -1.0 if desc_orientation else 1.0
    z_sin[1] = z_sign
    # sqrt(g) is negative for this (rho, theta, zeta) parameterization.  A
    # constant phipf=1/2 gives B=-e_phi when a=1.
    phipf = np.full((basis.size,), 0.5)
    profile_zero = np.zeros((basis.size,))
    return HighOrderEquilibriumState(
        radial_basis=basis,
        m=m,
        n=n,
        nfp=1,
        R_cos=jnp.asarray(r_cos),
        R_sin=jnp.asarray(zeros),
        Z_cos=jnp.asarray(zeros),
        Z_sin=jnp.asarray(z_sin),
        L_cos=jnp.asarray(zeros),
        L_sin=jnp.asarray(zeros),
        phipf=jnp.asarray(phipf),
        chipf=jnp.asarray(profile_zero),
        pressure=jnp.asarray(profile_zero),
        jacobian_sign=1 if desc_orientation else -1,
        boundary_R_cos=jnp.asarray([10.0, 1.0]),
        boundary_R_sin=jnp.asarray([0.0, 0.0]),
        boundary_Z_cos=jnp.asarray([0.0, 0.0]),
        boundary_Z_sin=jnp.asarray([0.0, z_sign]),
    )


def test_constant_toroidal_field_matches_analytic_current_and_force():
    state = _constant_toroidal_field_state()
    rho = jnp.asarray([0.03, 0.2, 0.7, 0.95])
    theta = jnp.asarray([0.1, 1.2, 2.4, 5.2])
    zeta = jnp.asarray([0.4, 1.1, 3.0, 5.7])
    result = evaluate_strong_force(state, rho, theta, zeta)

    radius = 10.0 + rho * jnp.cos(theta)
    e_phi = jnp.stack((-jnp.sin(zeta), jnp.cos(zeta), jnp.zeros_like(zeta)), axis=-1)
    e_R = jnp.stack((jnp.cos(zeta), jnp.sin(zeta), jnp.zeros_like(zeta)), axis=-1)
    expected_B = -e_phi
    expected_J = -jnp.asarray([0.0, 0.0, 1.0]) / (MU0 * radius[:, None])
    expected_force = -e_R / (MU0 * radius[:, None])

    np.testing.assert_allclose(result.B, expected_B, rtol=2e-12, atol=2e-12)
    # Nested second derivatives leave sub-pico-T/m Cartesian cancellation
    # noise in components whose analytic value is zero.
    # atol: rounding of the ~8e4 A/m^2 current (de Boor point evaluation).
    np.testing.assert_allclose(result.J, expected_J, rtol=2e-11, atol=5e-7)
    # atol: the analytic zero is J x B with |J| ~ 8e4, so 1e-6 is 1e-11 of it.
    np.testing.assert_allclose(result.force, expected_force, rtol=2e-11, atol=1e-6)
    assert np.all(np.isfinite(result.force_rho))
    assert np.all(np.isfinite(result.force_helical))


def test_native_field_view_matches_analytic_geometry_and_force_view():
    state = _constant_toroidal_field_state()
    rho = jnp.asarray([0.2, 0.7])
    theta = jnp.asarray([0.4, 2.1])
    zeta = jnp.asarray([0.3, 1.7])
    native = evaluate_high_order_fields(state, rho, theta, zeta)
    force = evaluate_strong_force(state, rho, theta, zeta)

    radius = 10.0 + rho * jnp.cos(theta)
    expected_position = jnp.stack(
        (radius * jnp.cos(zeta), radius * jnp.sin(zeta), rho * jnp.sin(theta)),
        axis=-1,
    )
    np.testing.assert_allclose(native.position, expected_position, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(native.B, force.B, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(native.sqrt_g, force.sqrt_g, rtol=2e-13, atol=2e-13)
    assert native.dposition_drho.shape == native.position.shape
    assert native.dposition_dtheta.shape == native.position.shape
    assert native.dposition_dphi.shape == native.position.shape


def test_native_state_knot_insertion_preserves_fields_and_force():
    """Exact h-refinement transfers the native state without a WOUT refit."""

    state = _constant_toroidal_field_state(degree=3)
    nodes = jnp.asarray(state.radial_basis.collocation_nodes)
    shape = state.radial_basis.fit(1.0 - 0.3 * nodes + 0.1 * nodes**2)
    state = replace(
        state,
        chipf=0.2 * shape,
        pressure=1.0e4 * shape,
        L_sin=state.L_sin.at[1].set(0.02 * shape),
    )
    midpoints = 0.5 * (state.radial_basis.breakpoints[:-1] + state.radial_basis.breakpoints[1:])
    refined = insert_high_order_state_knots(state, midpoints)
    assert refined.radial_basis.size == state.radial_basis.size + midpoints.size
    rho = jnp.asarray([0.013, 0.17, 0.49, 0.83, 0.997])
    theta = jnp.asarray([0.2, 1.1, 2.7, 4.3, 5.8])
    zeta = jnp.asarray([0.1, 0.4, 1.7, 3.2, 5.4])
    coarse_fields = evaluate_high_order_fields(state, rho, theta, zeta)
    fine_fields = evaluate_high_order_fields(refined, rho, theta, zeta)
    for name in (
        "position",
        "dposition_drho",
        "dposition_dtheta",
        "dposition_dphi",
        "sqrt_g",
        "B",
        "pressure",
    ):
        np.testing.assert_allclose(
            getattr(fine_fields, name),
            getattr(coarse_fields, name),
            rtol=3.0e-12,
            atol=3.0e-12,
        )
    coarse_force = evaluate_strong_force(state, rho, theta, zeta)
    fine_force = evaluate_strong_force(refined, rho, theta, zeta)
    np.testing.assert_allclose(fine_force.force, coarse_force.force, rtol=2.0e-10, atol=2.0e-5)
    with pytest.raises(ValueError, match="finite and unique"):
        insert_high_order_state_knots(state, [0.3, 0.3])


def test_native_mode_padding_preserves_fields_and_force():
    """Zero-padded angular enrichment embeds the same physical state exactly."""

    state = _constant_toroidal_field_state(degree=3)
    enriched = append_high_order_state_modes(state, [2, 3], [0, -1])
    np.testing.assert_array_equal(enriched.m, [0, 1, 2, 3])
    np.testing.assert_array_equal(enriched.n, [0, 0, 0, -1])
    for name in (
        "R_cos",
        "R_sin",
        "Z_cos",
        "Z_sin",
        "L_cos",
        "L_sin",
    ):
        np.testing.assert_array_equal(np.asarray(getattr(enriched, name))[-2:], 0.0)
    rho = jnp.asarray([0.11, 0.53, 0.91])
    theta = jnp.asarray([0.3, 2.1, 5.4])
    zeta = jnp.asarray([0.2, 1.7, 4.8])
    original = evaluate_strong_force(state, rho, theta, zeta)
    padded = evaluate_strong_force(enriched, rho, theta, zeta)
    # Exact in real arithmetic; the longer mode sums only reorder the rounding.
    np.testing.assert_allclose(padded.force, original.force, rtol=0.0,
                               atol=1.0e-12 * float(np.max(np.abs(original.force))))
    with pytest.raises(ValueError, match="duplicate existing"):
        append_high_order_state_modes(state, [1], [0])
    with pytest.raises(ValueError, match="unique"):
        append_high_order_state_modes(state, [2, 2], [0, 0])


def test_axisymmetric_fields_are_invariant_to_field_period_coordinates():
    """Changing only zeta=nfp*phi cannot change an axisymmetric equilibrium."""
    base = _constant_toroidal_field_state()
    current = jnp.full_like(base.chipf, 0.2)
    one_period = replace(base, chipf=current, nfp=1)
    three_periods = replace(base, chipf=current, nfp=3)
    rho = jnp.asarray([0.2, 0.7])
    theta = jnp.asarray([0.4, 2.1])
    phi = jnp.asarray([0.3, 1.7])

    one = evaluate_strong_force(one_period, rho, theta, phi)
    three = evaluate_strong_force(three_periods, rho, theta, 3.0 * phi)
    np.testing.assert_allclose(three.B, one.B, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(three.J, one.J, rtol=3e-12, atol=3e-7)
    np.testing.assert_allclose(three.force, one.force, rtol=3e-12, atol=3e-7)

    for state in (one_period, three_periods):
        tables = high_order_boozer_input_tables(state, 0.7, ntheta=12, nzeta=8)
        native = evaluate_high_order_fields(state, 0.7, 0.4, state.nfp * 0.3)
        physical_iota = state.nfp * native.B_contravariant[1] / native.B_contravariant[2]
        np.testing.assert_allclose(tables["iota"], physical_iota, rtol=3e-13)
        assert float(tables["iota"]) == pytest.approx(0.4, rel=3e-13)


def test_high_order_surface_handoff_is_analytic_and_tangent():
    native = evaluate_high_order_surface(
        _constant_toroidal_field_state(),
        nphi=8,
        ntheta=10,
    )
    surface = surface_field_data_from_high_order(
        _constant_toroidal_field_state(),
        nphi=8,
        ntheta=10,
    )
    assert native.gamma.shape == (8, 10, 3)
    assert surface.gamma.shape == (3, 8, 10)
    np.testing.assert_allclose(
        native.gamma,
        jnp.moveaxis(surface.gamma, 0, -1),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        jnp.linalg.norm(surface.normal, axis=0),
        1.0,
        rtol=2e-13,
        atol=2e-13,
    )
    normal_field = jnp.sum(surface.B_total * surface.normal, axis=0)
    assert float(jnp.max(jnp.abs(normal_field))) < 2.0e-13
    assert native.nphi == 8
    assert native.ntheta == 10
    assert surface.source_convention == "vmex_high_order"


def test_high_order_surface_composes_with_essos_objective():
    essos_surfaces = pytest.importorskip("essos.surfaces")
    squared_flux = getattr(essos_surfaces, "SquaredFlux", None)
    if squared_flux is None:
        pytest.skip("SquaredFlux is not part of released ESSOS (0.17)")

    @jax.tree_util.register_pytree_node_class
    class PositionDependentField:
        def B(self, point):
            return jnp.asarray([point[0], 0.0, 1.0])

        def tree_flatten(self):
            return (), None

        @classmethod
        def tree_unflatten(cls, _metadata, _children):
            return cls()

    state = _constant_toroidal_field_state()

    def objective(delta):
        candidate = replace(
            state,
            R_cos=state.R_cos.at[0].add(delta),
        )
        surface = evaluate_high_order_surface(candidate, nphi=8, ntheta=10)
        return squared_flux(
            surface,
            PositionDependentField(),
            definition="local",
        )

    derivative = jax.grad(objective)(0.0)
    step = 1.0e-5
    finite_difference = (objective(step) - objective(-step)) / (2.0 * step)
    np.testing.assert_allclose(derivative, finite_difference, rtol=2e-7, atol=2e-9)


def test_high_order_boozer_handoff_is_exact_and_differentiable():
    state = _constant_toroidal_field_state()
    tables = high_order_boozer_input_tables(
        state,
        0.7,
        ntheta=12,
        nzeta=8,
    )
    np.testing.assert_allclose(tables["bmnc"][0], 1.0, rtol=2e-13, atol=2e-13)
    assert float(jnp.max(jnp.abs(tables["bmnc"][1:]))) < 1.0e-13

    def objective(scale):
        candidate = replace(state, phipf=scale * state.phipf)
        boozer = boozer_spectrum_high_order(
            candidate,
            surfaces=[0.49],
            mboz=4,
            nboz=2,
            ntheta=12,
            nzeta=8,
        )
        zero = np.flatnonzero((boozer["xm_b"] == 0) & (boozer["xn_b"] == 0))[0]
        return boozer["bmnc_b"][0, zero]

    derivative = jax.grad(objective)(1.0)
    step = 1.0e-5
    finite_difference = (objective(1.0 + step) - objective(1.0 - step)) / (2.0 * step)
    np.testing.assert_allclose(objective(1.0), 1.0, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(derivative, finite_difference, rtol=2e-9, atol=2e-11)


def test_independent_oracle_agrees_with_desc_pointwise_current_and_force():
    oracle_path = Path(__file__).parent / "data" / "desc_strong_force_circular.json"
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    nodes = np.asarray(oracle["nodes"])
    result = evaluate_strong_force(
        _constant_toroidal_field_state(desc_orientation=True),
        jnp.asarray(nodes[:, 0]),
        jnp.asarray(nodes[:, 1]),
        jnp.asarray(nodes[:, 2]),
    )
    e_R = np.stack(
        (np.cos(nodes[:, 2]), np.sin(nodes[:, 2]), np.zeros(nodes.shape[0])),
        axis=-1,
    )
    e_phi = np.stack(
        (-np.sin(nodes[:, 2]), np.cos(nodes[:, 2]), np.zeros(nodes.shape[0])),
        axis=-1,
    )

    def cylindrical(vectors):
        vectors = np.asarray(vectors)
        return np.stack(
            (
                np.sum(vectors * e_R, axis=-1),
                np.sum(vectors * e_phi, axis=-1),
                vectors[:, 2],
            ),
            axis=-1,
        )

    np.testing.assert_allclose(result.sqrt_g, oracle["sqrt_g"], rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(cylindrical(result.B), oracle["B"], rtol=3e-13, atol=3e-13)
    # Radial/azimuthal current and the orthogonal force components vanish
    # analytically in this case and are cancellations of nested coordinate
    # derivatives. Bound their cross-device roundoff against the corresponding
    # nonzero physical scale rather than with CPU-specific absolute thresholds
    # (Linux x64 reaches about 2.2e-8 here, 2.6e-13 of the scale; an A100 5.9e-8, 7.0e-13).
    oracle_J = np.asarray(oracle["J"])
    current_roundoff = float(1.0e-12 * np.max(np.abs(oracle_J)))
    oracle_force = np.asarray(oracle["F"])
    force_roundoff = float(1.0e-12 * np.max(np.abs(oracle_force)))
    np.testing.assert_allclose(cylindrical(result.J), oracle_J, rtol=3e-10, atol=current_roundoff)
    np.testing.assert_allclose(cylindrical(result.force), oracle_force, rtol=3e-10, atol=force_roundoff)
    np.testing.assert_allclose(result.force_rho, oracle["F_rho"], rtol=3e-10, atol=force_roundoff)
    np.testing.assert_allclose(result.force_helical, oracle["F_helical"], rtol=3e-10, atol=force_roundoff)


def test_point_evaluation_is_jittable_and_finite_near_axis():
    state = _constant_toroidal_field_state(degree=7)
    evaluate = jax.jit(lambda rho, theta, zeta: evaluate_strong_force(state, rho, theta, zeta).force)
    result = evaluate(
        jnp.asarray([1.0e-4, 1.0e-3, 1.0e-2]),
        jnp.asarray([0.2, 1.3, 4.1]),
        jnp.asarray([0.5, 2.0, 5.0]),
    )
    assert np.all(np.isfinite(result))
    assert float(jnp.max(jnp.linalg.norm(result, axis=-1))) < 9.0e4


def test_point_force_jvp_with_respect_to_high_order_coefficients():
    state = _constant_toroidal_field_state()
    tangent = jax.tree.map(jnp.zeros_like, state)
    tangent = replace(tangent, R_cos=tangent.R_cos.at[1, 0].set(1.0))

    def evaluate(candidate):
        return evaluate_strong_force(candidate, jnp.asarray(0.4), jnp.asarray(0.7), jnp.asarray(1.2)).force

    primal, derivative = jax.jit(lambda x, dx: jax.jvp(evaluate, (x,), (dx,)))(state, tangent)
    assert np.all(np.isfinite(primal))
    assert np.all(np.isfinite(derivative))
    assert float(jnp.linalg.norm(derivative)) > 0.0


def test_batched_point_sweep_matches_flat_vmap_values_and_gradients():
    """``lax.map`` batching must not change force values or derivatives.

    The sweep switched from one flat ``vmap`` to ``lax.map`` batches so the
    W7-X-scale certificate (2.5e5 points at ``mnmax = 200``) stops
    allocating tens of GB at once.  Per-point results are independent, so
    a small forced batch must reproduce the flat path exactly, primal and
    reverse-mode alike (37 points against batch 8 exercises the remainder
    chunk).
    """

    from vmex.core import strong_force as sf

    state = _constant_toroidal_field_state()
    generator = np.random.default_rng(7)
    count = 37
    rho = jnp.asarray(generator.uniform(0.05, 0.95, count))
    theta = jnp.asarray(generator.uniform(0.0, 2.0 * np.pi, count))
    zeta = jnp.asarray(generator.uniform(0.0, 2.0 * np.pi, count))
    weights = jnp.asarray(generator.normal(size=(count, 3)))
    probe = jnp.zeros_like(state.R_cos).at[1, 1].set(1.0)

    def objective(delta):
        perturbed = replace(state, R_cos=state.R_cos + delta * probe)
        samples = sf.evaluate_strong_force(perturbed, rho, theta, zeta)
        return jnp.sum(samples.force * weights)

    flat_samples = sf.evaluate_strong_force(state, rho, theta, zeta)
    flat_value, flat_grad = jax.value_and_grad(objective)(0.0)

    def batched(target):
        _, _, _, values = sf._point_sweep(sf._point_force, target, rho, theta, zeta, batch_size=8)
        return values

    batched_force = batched(state)[3]
    batched_value, batched_grad = jax.value_and_grad(
        lambda delta: jnp.sum(batched(replace(state, R_cos=state.R_cos + delta * probe))[3] * weights))(0.0)
    assert sf._sweep_batch(state, rho, theta, zeta) == 0

    # Batching changes the fusion XLA picks, so the two sweeps agree to
    # round-off of each field's own scale, not element by element: the
    # current density is a curl of B built from nested derivatives, and its
    # near-zero entries in a vacuum field are pure cancellation (2e-12 of
    # max|J| on Apple silicon, and a different 2e-12 on the x86 runner).
    scale = float(np.max(np.abs(np.asarray(flat_samples.force))))
    np.testing.assert_allclose(np.asarray(batched_force), np.asarray(flat_samples.force),
                               rtol=1.0e-12, atol=1.0e-11 * max(scale, 1.0))
    np.testing.assert_allclose(batched_value, flat_value, rtol=1.0e-11)  # sums 1e-11-accurate points
    np.testing.assert_allclose(batched_grad, flat_grad, rtol=1.0e-11)
    assert float(np.abs(np.asarray(flat_grad))) > 0.0


def test_magnetic_pressure_gradient_uses_force_sweep_batching():
    """The certificate companion must match its former flat point sweep."""

    from vmex.core import strong_force as sf

    state = _graded_toroidal_field_state(degree=3)
    generator = np.random.default_rng(448)
    count = 19
    rho = jnp.asarray(generator.uniform(0.05, 0.95, count))
    theta = jnp.asarray(generator.uniform(0.0, 2.0 * np.pi, count))
    zeta = jnp.asarray(generator.uniform(0.0, 2.0 * np.pi, count))
    flat = sf.evaluate_magnetic_pressure_gradient(state, rho, theta, zeta)
    batched = sf._point_sweep(sf._point_magnetic_pressure_gradient, state, rho, theta, zeta,
                              batch_size=7)[3]
    np.testing.assert_allclose(batched, flat, rtol=2.0e-12, atol=2.0e-6)


def test_native_coordinate_scales_match_dense_reference_contraction():
    """Factored angular/radial moments preserve the physical column metric."""

    from vmex.core import polish as pv

    state = _constant_toroidal_field_state(degree=3)
    plan = make_variational_plan(state, radial_order=3, ntheta=9, nzeta=1)
    layout = make_native_correction_layout(state)
    actual = np.asarray(native_coordinate_scales(state, layout, plan))

    fields = evaluate_variational_fields(state, plan)
    _, _, lambda_theta, _ = pv._channel(state.L_cos, state.L_sin, plan)
    weights = np.asarray(
        np.broadcast_to(plan.quadrature_weights, plan.shape) * (state.jacobian_sign * np.asarray(fields.sqrt_g))
    ).reshape((plan.shape[0], -1))
    tangent_factor = (
        np.sum(np.asarray(fields.dposition_dtheta) ** 2, axis=-1)
        / (1.0 + np.asarray(lambda_theta).reshape(plan.shape)) ** 2
    ).reshape((plan.shape[0], -1))
    indices = np.asarray(layout.active_indices, dtype=int)
    block = layout.mnmax * layout.nbasis
    fields_index = indices // block
    remainder = indices % block
    modes = remainder // layout.nbasis
    basis_indices = remainder % layout.nbasis
    radial = np.asarray(plan.radial_value)[modes, :, basis_indices]
    cosine = np.asarray(plan.cosine)[modes]
    sine = np.asarray(plan.sine)[modes]
    angular = np.where((fields_index % 2)[:, None] == 0, cosine, sine)
    scalar_basis = radial[:, :, None] * angular[:, None, :]
    displacement = np.where((fields_index >= 4)[:, None, None], tangent_factor[None], 1.0)
    expected = 1.0 / np.sqrt(np.einsum("ij,kij,kij->k", weights, scalar_basis**2, displacement))
    np.testing.assert_allclose(actual, expected, rtol=3.0e-14, atol=3.0e-14)


def test_native_sparse_gauge_matrix_matches_dense_jacfwd():
    """Local support assembly preserves every original normalized gauge row."""

    state = _constant_toroidal_field_state(degree=3)
    plan = make_variational_plan(state, radial_order=3, ntheta=9, nzeta=1)
    layout = make_native_correction_layout(state)
    gauge = make_native_gauge_plan(state, plan)
    scale = native_coordinate_scales(state, layout, plan)
    zero = jnp.zeros((layout.size,), dtype=jnp.float64)
    dense = np.asarray(
        jax.jacfwd(lambda value: native_tangential_gauge_residual(state, layout.unpack(scale * value), gauge))(zero)
    )
    assembled = native_tangential_gauge_matrix(state, layout, gauge, scale).toarray()
    np.testing.assert_allclose(assembled, dense, rtol=2.0e-12, atol=2.0e-13)


def test_sweep_batch_holds_the_working_set_as_the_mode_table_grows():
    """The batch must fall with problem size, not stay a tuned constant.

    A fixed 4096-point batch was measured on the W7-X standard deck
    (``mnmax = 200``, 27 radial basis functions).  The same constant at a
    larger mode table would multiply the per-batch working set back up,
    which is the allocation that OOM-killed the user's run in the first
    place, so the batch is derived from the working set instead.  The
    W7-X-scale answer must still be the measured 4096, and every batch must
    hold the target working set.
    """

    from vmex.core import strong_force as sf

    def batch_for(modes: int, basis: int) -> int:
        # force_sweep_batch reads only the mode table and the basis size;
        # standing those in keeps the case list at resolutions no test
        # machine could afford to build a real state for.
        sized = SimpleNamespace(
            m=np.zeros(modes, dtype=int),
            radial_basis=SimpleNamespace(size=basis),
        )
        return sf.force_sweep_batch(sized, point_count=10**7)

    w7x = batch_for(200, 27)
    assert w7x == sf._FORCE_SWEEP_MAX_BATCH == 4096
    bigger = batch_for(528, 40)
    assert bigger < w7x
    for modes, basis in ((200, 27), (528, 40), (1200, 64)):
        working_set = batch_for(modes, basis) * sf._FORCE_POINT_BYTES_PER_MODE_BASIS * modes * basis
        assert working_set <= sf._FORCE_SWEEP_WORKING_SET_BYTES
    # Small grids stay on the flat sweep: optimization-loop gradients keep
    # the exact cost they had before batching existed.
    small = _constant_toroidal_field_state()
    assert sf.force_sweep_batch(small, point_count=64) == 0


def test_overintegrated_certificate_reports_dimensional_and_normalized_force():
    report = certify_strong_force(
        _constant_toroidal_field_state(),
        angular_multiplier=1,
        radial_order_increment=0,
    )
    assert float(report.absolute_l2) == pytest.approx(7.97e4, rel=0.02)
    assert float(report.absolute_linf) > float(report.absolute_l2)
    assert float(report.normalized_linf) == pytest.approx(2.0, rel=1e-10)
    assert float(report.minimum_signed_jacobian) > 9.0
    assert float(report.gauge_residual) == 0.0
    assert "JxB-grad(p)" in report.normalization
    assert "field-period" in report.coordinate_convention

    figure, axes = plot_strong_force_report({"analytic": report})
    assert len(axes) == 2
    assert "strong-force" in figure._suptitle.get_text()
    import matplotlib.pyplot as plt

    plt.close(figure)


def test_legacy_lift_preserves_axis_boundary_and_lambda_gauge():
    path = "examples/data/input.circular_tokamak"
    inp = VmecInput.from_file(path)
    base = resolution_from_input(inp)
    resolution = Resolution(
        mpol=base.mpol,
        ntor=base.ntor,
        ntheta=base.ntheta,
        nzeta=base.nzeta,
        nfp=base.nfp,
        lasym=base.lasym,
        ns=9,
    )
    runtime = prepare_runtime(inp, resolution)
    high_order = lift_high_order_state(_initial_state(runtime.setup), runtime, degree=5, max_spans=3)

    for coefficients, target in (
        (high_order.R_cos, high_order.boundary_R_cos),
        (high_order.R_sin, high_order.boundary_R_sin),
        (high_order.Z_cos, high_order.boundary_Z_cos),
        (high_order.Z_sin, high_order.boundary_Z_sin),
    ):
        edge = high_order.radial_basis.evaluate(coefficients, 1.0, axis=-1)
        np.testing.assert_allclose(edge, target, rtol=0.0, atol=2e-14)
    gauge = (high_order.m == 0) & (high_order.n == 0)
    assert np.max(np.abs(np.asarray(high_order.L_cos)[gauge])) == 0.0
    assert np.max(np.abs(np.asarray(high_order.L_sin)[gauge])) == 0.0
    assert np.all(np.isfinite(np.asarray(high_order.pressure)))

    legacy_state = _initial_state(runtime.setup)
    wout = wout_from_state(
        inp=inp,
        state=legacy_state,
        fsqr=1.0,
        fsqz=1.0,
        fsql=1.0,
        converged=False,
    )
    imported = high_order_state_from_wout(
        wout,
        inp=inp,
        radial_basis=high_order.radial_basis,
    )
    np.testing.assert_allclose(imported.boundary_R_cos, high_order.boundary_R_cos, rtol=0.0, atol=2e-13)


def test_wout_lambda_axis_closure_does_not_bias_the_continuous_lift():
    from vmex.core.polish import sample_high_order_state
    from vmex.core.restart import state_from_wout

    inp = replace(VmecInput.from_file("examples/data/input.circular_tokamak"), lasym=True)
    inp = inp.change_resolution(mpol=3, ntor=1, ntheta=12, nzeta=8)
    runtime = prepare_runtime(inp, replace(resolution_from_input(inp), ns=17))
    source = lift_high_order_state(_initial_state(runtime.setup), runtime,
                                   inp=inp, degree=3, max_spans=2)
    mode = int(np.flatnonzero((source.m == 0) & (source.n == 1))[0])
    nodes = jnp.asarray(source.radial_basis.collocation_nodes)
    q = source.radial_basis.fit(0.01 + 0.02 * nodes + 0.03 * nodes**2)
    source = replace(source, L_sin=source.L_sin.at[mode].set(q),
                     L_cos=source.L_cos.at[mode].set(-0.5 * q))
    sampled = sample_high_order_state(source, runtime)
    wout = wout_from_state(inp=inp, state=sampled, fsqr=1., fsqz=1., fsql=1., converged=False)
    imported = high_order_state_from_wout(wout, inp=inp, radial_basis=source.radial_basis)
    legacy = state_from_wout(wout, inp=inp)
    lift = strong_force.traced_lift(runtime, radial_basis=source.radial_basis)
    traced = jax.jit(lift)(legacy, runtime)
    gauge = (source.m == 0) & (source.n == 0)
    for actual in (imported, traced):
        for name in ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin"):
            np.testing.assert_allclose(getattr(actual, name), getattr(source, name), atol=2e-12)
        assert np.max(np.abs(np.asarray(actual.L_sin)[gauge])) == 0.
        assert np.max(np.abs(np.asarray(actual.L_cos)[gauge])) == 0.
    plan = make_variational_plan(source, radial_order=6, ntheta=12, nzeta=8)
    expected = evaluate_tensorized_strong_force(source, plan)
    actual = evaluate_tensorized_strong_force(imported, plan)
    np.testing.assert_allclose(actual.B, expected.B, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(actual.force, expected.force, rtol=2e-10, atol=2e-6)

    def scalar(step):
        moved = replace(legacy, L_sin=legacy.L_sin * (1. + step))
        fields = evaluate_tensorized_strong_force(lift(moved, runtime), plan)
        return jnp.mean(fields.force**2)

    h = 1e-5
    fd = (scalar(h) - scalar(-h)) / (2 * h)
    assert float(jax.grad(scalar)(0.)) == pytest.approx(float(fd), rel=2e-6)
    # Removing a synthetic axis observation must not invent an unobserved
    # spline coefficient when the interior data alone have insufficient rank.
    short = prepare_runtime(inp, replace(runtime.resolution, ns=5))
    for operation in (lambda: lift_high_order_state(_initial_state(short.setup), short,
                                                   radial_basis=source.radial_basis),
                      lambda: strong_force.traced_lift(short, radial_basis=source.radial_basis)):
        with pytest.raises(ValueError, match="underdetermined"):
            operation()


def test_wout_lift_evaluates_supplied_profiles_analytically():
    """Pressure and prescribed iota bypass lossy full/half-grid exports."""

    inp = VmecInput.from_file("examples/data/input.shaped_tokamak_pressure")
    base = resolution_from_input(inp)
    runtime = prepare_runtime(
        inp,
        Resolution(
            mpol=base.mpol,
            ntor=base.ntor,
            ntheta=base.ntheta,
            nzeta=base.nzeta,
            nfp=base.nfp,
            lasym=base.lasym,
            ns=11,
        ),
    )
    wout = wout_from_state(
        inp=inp,
        state=_initial_state(runtime.setup),
        fsqr=1.0,
        fsqz=1.0,
        fsql=1.0,
        converged=False,
    )
    state = high_order_state_from_wout(
        wout,
        inp=inp,
        degree=3,
    )
    nodes = np.linspace(0.013, 0.987, 20)
    actual_pressure = state.radial_basis.evaluate(state.pressure, nodes)
    expected_pressure = input_pressure(
        inp.pmass_type,
        inp.am,
        inp.am_aux_s,
        inp.am_aux_f,
        nodes,
        pres_scale=inp.pres_scale,
        bloat=inp.bloat,
        spres_ped=inp.spres_ped,
    )
    actual_iota = state.radial_basis.evaluate(state.chipf, nodes) / (state.radial_basis.evaluate(state.phipf, nodes))
    expected_iota = input_iota(
        inp.piota_type,
        inp.ai,
        inp.ai_aux_s,
        inp.ai_aux_f,
        nodes,
        bloat=inp.bloat,
    )
    np.testing.assert_allclose(actual_pressure, expected_pressure, rtol=2e-13, atol=2e-10)
    np.testing.assert_allclose(actual_iota, expected_iota, rtol=2e-13, atol=2e-14)

    with pytest.raises(NotImplementedError, match="GAMMA=0"):
        lift_high_order_state(
            _initial_state(runtime.setup),
            runtime,
            inp=replace(inp, gamma=5.0 / 3.0),
            degree=3,
        )


def test_legacy_lift_is_overdetermined_for_stable_second_derivatives():
    """The default must smooth first-order mesh noise, not interpolate it."""

    inp = VmecInput.from_file("examples/data/input.solovev").change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    resolution = replace(resolution_from_input(inp), ns=11)
    runtime = prepare_runtime(inp, resolution)
    lifted = lift_high_order_state(_initial_state(runtime.setup), runtime, degree=5)
    with pytest.raises(ValueError, match="radial lift is underdetermined"):
        lift_high_order_state(
            _initial_state(runtime.setup),
            runtime,
            radial_basis=BSplineBasis.clamped(np.linspace(0.0, 1.0, 7), degree=5),
            degree=5,
        )
    stable = certify_strong_force(lifted)
    assert lifted.radial_basis.size == 8
    assert lifted.radial_basis.size < resolution.ns
    assert float(stable.radial_refinement_difference) < 1.0e-8
    assert float(stable.minimum_signed_jacobian) > 0.0


@pytest.mark.parametrize("mode_m", [0, 1, 3])
def test_radial_lift_recovers_regular_polynomial_and_curvature(mode_m):
    """An independent regular mode fixes off-grid values and curvature."""
    basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 5), degree=3)
    s = np.linspace(0.0, 1.0, 21)
    samples = s ** (mode_m / 2) * (2.0 + 3.0 * s + s**2)
    diagnostics = {}
    coefficients = strong_force._constrained_spline_fit(
        basis,
        samples,
        s,
        mode_m=mode_m,
        fix_axis=mode_m == 0,
        fix_edge=True,
        diagnostics=diagnostics,
    )
    points = np.linspace(0.013, 0.987, 23)
    np.testing.assert_allclose(
        basis.evaluate(coefficients, points),
        2 + 3 * points + points**2,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        basis.evaluate(coefficients, points, derivative=2),
        2.0,
        rtol=1e-10,
        atol=1e-10,
    )
    assert float(basis.evaluate(coefficients, 1.0)) == samples[-1]
    assert diagnostics["rank"] == diagnostics["free_coefficients"]
    assert diagnostics["scaled_condition"] < 20.0
    assert diagnostics["weighted_amplitude_residual"] < 1.0e-14


def test_radial_lift_does_not_amplify_absolute_near_axis_noise():
    """A noisy high-m inner sample must not dominate the physical fit."""

    basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 5), degree=3)
    s = np.r_[1.0e-12, np.linspace(0.01, 1.0, 40)]
    rho = np.sqrt(s)
    exact_q = 2.0 + 0.5 * s - 0.25 * s**2
    samples = rho**3 * exact_q
    samples[0] += 1.0e-12  # tiny in physical amplitude, O(1e6) after / rho**3

    coefficients = strong_force._constrained_spline_fit(
        basis,
        samples,
        s,
        mode_m=3,
        fix_edge=True,
    )
    points = np.linspace(0.02, 0.98, 31)
    np.testing.assert_allclose(
        basis.evaluate(coefficients, points),
        2.0 + 0.5 * points - 0.25 * points**2,
        rtol=2.0e-10,
        atol=2.0e-10,
    )


def test_tensorized_variational_fields_match_independent_point_oracle():
    """The contraction kernel agrees with the pointwise AD implementation."""

    state = _constant_toroidal_field_state(degree=3)
    plan = make_variational_plan(state, radial_order=4, ntheta=9, nzeta=3)
    fast = evaluate_variational_fields(state, plan)
    rr, tt, zz = jnp.meshgrid(plan.rho, plan.theta, plan.zeta, indexing="ij")
    reference = evaluate_high_order_fields(state, rr, tt, zz)
    np.testing.assert_allclose(fast.position, reference.position, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(fast.sqrt_g, reference.sqrt_g, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(fast.B, reference.B, rtol=4e-13, atol=4e-13)
    np.testing.assert_allclose(fast.pressure, reference.pressure, rtol=2e-13, atol=2e-13)
    assert float(minimum_signed_jacobian(state, plan)) > 0.0


def test_tensorized_strong_force_matches_finite_pressure_point_oracle():
    """Analytic second-jet force tables reproduce every physical channel."""

    state = _constant_toroidal_field_state(degree=3)
    nodes = jnp.asarray(state.radial_basis.collocation_nodes)
    profile = state.radial_basis.fit(1.0 - nodes)
    state = replace(
        state,
        chipf=0.2 * profile,
        pressure=1.0e4 * profile,
        L_sin=state.L_sin.at[1].set(0.03 * profile),
    )
    plan = make_variational_plan(state, radial_order=3, ntheta=7, nzeta=3)
    fast = evaluate_tensorized_strong_force(state, plan)
    rr, tt, zz = jnp.meshgrid(plan.rho, plan.theta, plan.zeta, indexing="ij")
    oracle = evaluate_strong_force(state, rr, tt, zz)
    for name in (
        "sqrt_g",
        "B",
        "J",
        "force",
        "force_rho",
        "force_helical",
        "radial_force_density",
        "helical_force_density",
        "signed_radial_force_density",
        "signed_helical_force_density",
        "lorentz_norm",
        "grad_pressure_norm",
    ):
        np.testing.assert_allclose(
            getattr(fast, name),
            getattr(oracle, name),
            rtol=5.0e-11,
            atol=3.0e-6,
        )


def test_tensorized_force_jvp_and_vjp_match_point_oracle():
    """Coefficient derivative actions agree with independent nested AD."""

    state = _constant_toroidal_field_state(degree=3)
    plan = make_variational_plan(state, radial_order=2, ntheta=5, nzeta=1)
    direction = jnp.zeros_like(state.R_cos).at[0, 1].set(0.1).at[1, 2].set(-0.05)

    def candidate(step):
        return replace(state, R_cos=state.R_cos + step * direction)

    def fast(step):
        return evaluate_tensorized_strong_force(candidate(step), plan).force[0, 0, 0]

    def oracle(step):
        return evaluate_strong_force(candidate(step), plan.rho[0], plan.theta[0], plan.zeta[0]).force

    fast_value, fast_jvp = jax.jvp(fast, (0.0,), (1.0,))
    oracle_value, oracle_jvp = jax.jvp(oracle, (0.0,), (1.0,))
    np.testing.assert_allclose(fast_value, oracle_value, rtol=2e-11, atol=2e-6)
    np.testing.assert_allclose(fast_jvp, oracle_jvp, rtol=2e-11, atol=2e-5)
    weight = jnp.asarray([0.3, -0.2, 0.7])
    fast_vjp = jax.grad(lambda step: jnp.vdot(fast(step), weight))(0.0)
    oracle_vjp = jax.grad(lambda step: jnp.vdot(oracle(step), weight))(0.0)
    np.testing.assert_allclose(fast_vjp, oracle_vjp, rtol=2e-11, atol=2e-5)


def test_native_force_residual_uses_fixed_physical_scales():
    """Cartesian residual norm is the declared volume-weighted force norm."""

    state = _constant_toroidal_field_state(degree=3)
    plan = make_variational_plan(state, radial_order=4, ntheta=9, nzeta=3)
    layout = make_native_correction_layout(state)
    gauge = make_native_gauge_plan(state, plan)
    coordinate_scale = native_coordinate_scales(state, layout, plan)
    force_scale = jnp.asarray([2.0, 3.0, 4.0])
    volume_scale = 2.0 * np.pi**2 * 10.0
    residual = native_physical_force_residual(
        jnp.zeros((layout.size,)),
        state,
        layout,
        gauge,
        coordinate_scale,
        force_scale,
        volume_scale,
    )
    fields = evaluate_tensorized_strong_force(state, plan)
    volume_weights = plan.quadrature_weights * state.jacobian_sign * fields.sqrt_g
    expected_squared_norm = jnp.sum(volume_weights[..., None] * (fields.force / force_scale) ** 2) / volume_scale
    np.testing.assert_allclose(jnp.vdot(residual, residual), expected_squared_norm, rtol=2e-13, atol=2e-13)


def test_radial_lift_rejects_unfed_spans_despite_surplus_samples():
    """Sample count alone cannot detect unsupported interior coefficients."""
    basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 9), degree=3)
    s = np.r_[np.linspace(0.0, 0.1, 16), np.linspace(0.9, 1.0, 16)]
    assert s.size > basis.size
    with pytest.raises(ValueError, match="reduce spline spans/degree"):
        strong_force._constrained_spline_fit(
            basis,
            2 + s,
            s,
            fix_axis=True,
            fix_edge=True,
        )
    with pytest.raises(ValueError, match="unobserved coefficient"):
        strong_force._constrained_spline_fit(
            basis,
            2 + s,
            s,
            fix_axis=True,
            fix_edge=True,
            curvature_regularization=1.0,
        )


def test_radial_curvature_regularization_damps_mesh_noise():
    """Optional smoothing improves a noisy regular lift without changing rank."""

    basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 33), degree=3)
    s = np.linspace(0.0, 1.0, 51)
    exact = 2.0 + 0.5 * s - 0.25 * s**2
    samples = exact + 0.002 * np.random.default_rng(1).normal(size=s.shape)
    samples[-1] = exact[-1]
    raw = strong_force._constrained_spline_fit(basis, samples, s, fix_edge=True)
    smooth = strong_force._constrained_spline_fit(basis, samples, s, fix_edge=True, curvature_regularization=0.1)
    points = np.linspace(0.01, 0.99, 100)
    reference = 2.0 + 0.5 * points - 0.25 * points**2
    raw_error = np.sqrt(np.mean((basis.evaluate(raw, points) - reference) ** 2))
    smooth_error = np.sqrt(np.mean((basis.evaluate(smooth, points) - reference) ** 2))
    assert smooth_error < 0.7 * raw_error


@pytest.mark.parametrize("name", ["R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin"])
def test_state_rejects_malformed_fourier_tables(name):
    state = _constant_toroidal_field_state()
    values = state.__dict__.copy()
    values[name] = jnp.zeros((1, state.radial_basis.size))
    with pytest.raises(ValueError, match=name):
        HighOrderEquilibriumState(**values)


def test_state_rejects_periodic_radial_basis():
    state = _constant_toroidal_field_state()
    values = state.__dict__.copy()
    values["radial_basis"] = BSplineBasis.periodic_uniform(8, degree=5)
    with pytest.raises(ValueError, match="clamped radial basis"):
        HighOrderEquilibriumState(**values)


def test_state_validation_and_empty_plot_errors():
    state = _constant_toroidal_field_state()
    with pytest.raises(ValueError, match="nfp must be positive"):
        replace(state, nfp=0)
    with pytest.raises(ValueError, match="m and n"):
        replace(state, n=np.asarray([0]))
    with pytest.raises(ValueError, match="pressure"):
        replace(state, pressure=jnp.zeros((state.radial_basis.size - 1,)))
    with pytest.raises(ValueError, match="at least one"):
        plot_strong_force_report({})


def test_state_treedefs_match_across_fresh_equal_bases():
    """Two states over fresh equal-content bases share one jit pytree key.

    The basis rides in the state's pytree metadata; identity equality there
    recompiled the module-jitted evaluators on every polish call, since each
    call rebuilds the basis.
    """
    from vmex.core.radial_basis import BSplineBasis
    from vmex.core.strong_force import HighOrderEquilibriumState

    def build():
        basis = BSplineBasis.clamped(np.linspace(0.0, 1.0, 5))
        m = np.asarray([0, 1])
        table = jnp.zeros((2, basis.size))
        profile = jnp.zeros((basis.size,))
        return HighOrderEquilibriumState(
            radial_basis=basis,
            m=m,
            n=np.asarray([0, 0]),
            nfp=1,
            R_cos=table,
            R_sin=table,
            Z_cos=table,
            Z_sin=table,
            L_cos=table,
            L_sin=table,
            phipf=profile,
            chipf=profile,
            pressure=profile,
        )

    first = jax.tree_util.tree_structure(build())
    second = jax.tree_util.tree_structure(build())
    assert first == second


def test_angular_spectral_tail_measures_the_high_harmonics():
    """The tail is the power above two thirds of the resolvable harmonics.

    ``rfftn`` leaves the poloidal axis a full complex transform, so its rows
    run ``m = 0, 1, ..., ntheta/2, -ntheta/2, ..., -1``.  Cutting on the row
    index selects the lowest ``|m|`` negative frequencies instead: under that
    reading a pure ``m = 1`` field reported half its power as unresolved and a
    near-Nyquist field reported none.
    """
    from vmex.core.strong_force import _angular_spectral_tail

    ntheta, nzeta = 24, 20
    theta = np.arange(ntheta) * 2.0 * np.pi / ntheta
    zeta = np.arange(nzeta) * 2.0 * np.pi / nzeta

    def poloidal(m):
        return jnp.asarray(np.broadcast_to(np.cos(m * theta)[None, :, None], (3, ntheta, nzeta)))

    def toroidal(n):
        return jnp.asarray(np.broadcast_to(np.cos(n * zeta)[None, None, :], (3, ntheta, nzeta)))

    # resolved harmonics carry no tail; those at or above the cut are all tail
    assert float(_angular_spectral_tail(poloidal(1))) == pytest.approx(0.0, abs=1e-12)
    assert float(_angular_spectral_tail(poloidal(7))) == pytest.approx(0.0, abs=1e-12)
    assert float(_angular_spectral_tail(poloidal(8))) == pytest.approx(1.0, abs=1e-12)
    assert float(_angular_spectral_tail(toroidal(1))) == pytest.approx(0.0, abs=1e-12)
    assert float(_angular_spectral_tail(toroidal(9))) == pytest.approx(1.0, abs=1e-12)

    # a high-m, high-n corner harmonic is counted once, so the ratio is a
    # fraction: summing the two half-planes separately used to exceed one
    corner = jnp.asarray(
        np.broadcast_to((np.cos(10 * theta)[:, None] * np.cos(9 * zeta)[None, :])[None, :, :], (3, ntheta, nzeta))
    )
    assert float(_angular_spectral_tail(corner)) == pytest.approx(1.0, abs=1e-12)

    # a mixture lands strictly between the two, and the metric stays bounded
    mixed = poloidal(1) + poloidal(8)
    value = float(_angular_spectral_tail(mixed))
    assert 0.0 < value < 1.0


def test_nestedness_margin_is_scale_free_and_distinct_from_the_jacobian():
    """The two Jacobian fields answered the same question in the same units.

    ``nestedness_margin`` was literally ``jnp.min(signed_jacobian)``, the
    value ``minimum_signed_jacobian`` already carries, so the certificate
    published one number under two names. A margin has to be scale free to
    mean anything across devices: scaling a geometry by ``a`` scales every
    volume element by ``a**3``, which moves the minimum but not the fraction.
    """
    from vmex.core.strong_force import _nestedness_margin

    jacobian = jnp.asarray([2.0, 4.0, 6.0, 8.0])
    margin = float(_nestedness_margin(jacobian))
    assert margin == pytest.approx(2.0 / 5.0)
    assert margin != pytest.approx(float(jnp.min(jacobian)))

    # a uniformly scaled device reports the same margin
    for factor in (1.0e-3, 1.0e3):
        assert float(_nestedness_margin(factor * jacobian)) == pytest.approx(margin)

    # it crosses zero exactly where the Jacobian does
    assert float(_nestedness_margin(jnp.asarray([-1.0, 3.0]))) < 0.0
    assert float(_nestedness_margin(jnp.asarray([0.0, 3.0]))) == 0.0


def _certificate_baseline() -> dict:
    path = Path(__file__).parent / "data" / "strong_force_certificate_baseline.json"
    return json.loads(path.read_text())


def _solovev_initial_lift() -> HighOrderEquilibriumState:
    """The cheap, solve-free lifted state the committed baseline covers."""

    inp = VmecInput.from_file("examples/data/input.solovev").change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4)
    resolution = replace(resolution_from_input(inp), ns=11)
    runtime = prepare_runtime(inp, resolution)
    return lift_high_order_state(_initial_state(runtime.setup), runtime, degree=5)


#: Every ``StrongForceReport`` field that shipped before the volume-averaged
#: normalizations were added.  These are the numbers the README, the docs,
#: the committed benchmark artifacts and the polish acceptance thresholds all
#: quote, so nothing here may move.
_SHIPPED_CERTIFICATE_FIELDS = (
    "absolute_l2",
    "absolute_p99",
    "absolute_linf",
    "normalized_l2",
    "normalized_p99",
    "normalized_linf",
    "radial_l2",
    "helical_l2",
    "radial_normalized_l2",
    "helical_normalized_l2",
    "near_axis_l2",
    "bulk_l2",
    "edge_l2",
    "angular_spectral_tail",
    "radial_refinement_difference",
    "minimum_signed_jacobian",
    "nestedness_margin",
    "boundary_residual",
    "gauge_residual",
)
_SHIPPED_CERTIFICATE_ARRAYS = (
    "radial_nodes",
    "flux_surface_average",
    "flux_surface_normalized_l2",
)


@contextmanager
def _eager_lane():
    """Force the jit-disabled lane the committed baseline was measured on.

    jit changes these reductions in the last few ulps.
    """

    previous = bool(jax.config.jax_disable_jit)
    jax.config.update("jax_disable_jit", True)
    try:
        yield
    finally:
        jax.config.update("jax_disable_jit", previous)


def test_added_normalizations_cannot_reach_the_shipped_certificate_values():
    """The added work must be provably inert, not merely observed to be.

    Both additions are made visible at once: the magnetic-pressure-gradient
    evaluation is replaced by NaN, and the flux window is moved.  If either
    fed a shipped field, that field would turn NaN or move; instead every
    one of them is bit-identical to the default call, while the new
    normalizations go NaN as they should.  This is an exact same-process
    comparison, so unlike the committed baseline below it holds on every
    platform regardless of how XLA fuses.
    """

    state = _constant_toroidal_field_state()
    kwargs = {"angular_multiplier": 1, "radial_order_increment": 0}
    with _eager_lane():
        reference = certify_strong_force(state, **kwargs)
        with mock.patch.object(
            strong_force,
            "evaluate_magnetic_pressure_gradient",
            lambda *args, **_: jnp.full(jnp.shape(args[1]) + (3,), jnp.nan),
        ):
            perturbed = certify_strong_force(state, window=(0.25, 0.75), **kwargs)

    for name in _SHIPPED_CERTIFICATE_FIELDS:
        assert float(np.asarray(getattr(perturbed, name))).hex() == float(np.asarray(getattr(reference, name))).hex(), (
            name
        )
    for name in _SHIPPED_CERTIFICATE_ARRAYS:
        np.testing.assert_array_equal(
            np.asarray(getattr(perturbed, name)),
            np.asarray(getattr(reference, name)),
            err_msg=name,
        )
    assert np.isnan(float(perturbed.window_normalizations.magnetic_relative_force_error))
    assert not np.isnan(float(reference.window_normalizations.magnetic_relative_force_error))


@pytest.mark.parametrize("case", ["constant_toroidal_field", "solovev_initial_lift"])
def test_shipped_certificate_values_match_the_pre_change_baseline(case):
    """The published numbers still come out of this code unchanged.

    ``tests/data/strong_force_certificate_baseline.json`` records every
    shipped field as exact float64 hex, measured on the eager lane at the
    commit before the normalizations were added; both cases were bit-
    identical when the baseline was taken.  The comparison is asserted at
    ``rtol=1e-10`` rather than on the hex because XLA promises nothing about
    fusion across platforms or versions: the same values shift by ~2e-13
    between the eager and jitted lanes on one machine, and by 1e-12 to 4e-12
    between the Apple-silicon machine the baseline was regenerated on and the
    x86 CI runner (``near_axis_l2`` and ``absolute_p99`` on 2026-09-05), while
    any real change to these formulas moves them by far more than a part in
    1e10 -- #258's two redefinitions moved theirs by factors of 10 to 100.
    """

    baseline = _certificate_baseline()["cases"][case]
    with _eager_lane():
        if case == "constant_toroidal_field":
            report = certify_strong_force(
                _constant_toroidal_field_state(),
                angular_multiplier=1,
                radial_order_increment=0,
            )
        else:
            report = certify_strong_force(_solovev_initial_lift())

    for name in _SHIPPED_CERTIFICATE_FIELDS:
        value = float(np.asarray(getattr(report, name)))
        expected = float.fromhex(baseline[name])
        assert value == pytest.approx(expected, rel=1.0e-10, abs=1.0e-12), (
            f"{case}/{name} moved: {value.hex()} != baseline {baseline[name]}"
            " (taken at "
            f"{_certificate_baseline()['measured']['vmex_commit']}). If the"
            " certificate's arithmetic was changed on purpose, regenerate"
            " with python tools/make_strong_force_baseline.py and say so in"
            " the commit; otherwise this is the finding."
        )
    assert float(report.force_floor) == float.fromhex(baseline["force_floor"])
    for name, entry in baseline["arrays"].items():
        values = np.ascontiguousarray(np.asarray(getattr(report, name), dtype=np.float64))
        assert values.size == entry["size"], name
        # norms rather than a byte hash: ULP-level fusion differences between
        # Apple silicon and the x86 runners must not read as a moved number
        l2 = float(np.sqrt(np.sum(values * values)))
        linf = float(np.max(np.abs(values)))
        assert l2 == pytest.approx(float.fromhex(entry["l2"]), rel=1.0e-10, abs=1.0e-12), name
        assert linf == pytest.approx(float.fromhex(entry["linf"]), rel=1.0e-10, abs=1.0e-12), name


#: Toroidal-flux slope of :func:`_graded_toroidal_field_state`.
_FLUX_SLOPE = 0.4


def _graded_toroidal_field_state(*, degree: int = 5) -> HighOrderEquilibriumState:
    """``B = -(1 + c s) e_phi`` on the concentric circular surfaces above.

    With circular surfaces ``sqrt(g)`` is proportional to ``R``, so a
    constant ``phi'`` gives a field of constant magnitude and a magnetic
    pressure with no gradient at all.  Grading ``phi'`` linearly in ``s``
    keeps every geometric quantity analytic while giving ``B^2/2mu0`` a
    gradient the vacuum-safe normalization can divide by.  The pressure is
    still identically zero, so this is exactly the state on which ``eps_F``
    has nothing left to say.
    """

    state = _constant_toroidal_field_state(degree=degree)
    basis = state.radial_basis
    nodes = np.linspace(0.0, 1.0, basis.size)
    coefficients = basis.fit(0.5 * (1.0 + _FLUX_SLOPE * nodes), nodes=nodes)
    return replace(state, phipf=jnp.asarray(coefficients))


def test_magnetic_pressure_gradient_matches_the_analytic_graded_field():
    """``grad(B^2/2mu0)`` is known in closed form for the graded field.

    The certificate's vacuum-safe normalization divides by the volume
    average of this vector, so it needs its own analytic check rather than
    inheriting confidence from the force oracle.
    """

    state = _graded_toroidal_field_state()
    rho = jnp.asarray([0.15, 0.4, 0.85])
    theta = jnp.asarray([0.3, 2.2, 4.9])
    zeta = jnp.asarray([0.7, 2.9, 5.1])
    flux = rho * rho
    e_R = jnp.stack((jnp.cos(zeta), jnp.sin(zeta), jnp.zeros_like(zeta)), axis=-1)
    e_Z = jnp.stack((jnp.zeros_like(zeta), jnp.zeros_like(zeta), jnp.ones_like(zeta)), axis=-1)
    e_phi = jnp.stack((-jnp.sin(zeta), jnp.cos(zeta), jnp.zeros_like(zeta)), axis=-1)

    field = evaluate_strong_force(state, rho, theta, zeta).B
    np.testing.assert_allclose(
        field,
        -(1.0 + _FLUX_SLOPE * flux)[:, None] * e_phi,
        rtol=2e-12,
        atol=2e-12,
    )

    # B^2/2mu0 = (1 + c s)^2 / 2mu0 and grad(s) = 2 rho e_r on unit-minor
    # -radius circular surfaces, so the gradient is purely poloidal-radial.
    unit_radial = jnp.cos(theta)[:, None] * e_R + jnp.sin(theta)[:, None] * e_Z
    expected = (2.0 * rho * _FLUX_SLOPE * (1.0 + _FLUX_SLOPE * flux) / MU0)[:, None] * unit_radial
    gradient = evaluate_magnetic_pressure_gradient(state, rho, theta, zeta)
    np.testing.assert_allclose(gradient, expected, rtol=2e-12, atol=2e-6)


def test_certificate_saturates_in_vacuum_while_the_added_measures_do_not():
    """The disclosure the report carries has to be literally true.

    With ``grad(p) = 0`` the metric collapses to
    ``2|JxB|/(|JxB| + floor)``, which is 2 to machine precision wherever any
    current is left.  Here it reads exactly 2.0 in both the L2 and the Linf,
    while the state's force error is of the same order as its magnetic
    pressure gradient -- a real, large, *finite* error that ``eps_F`` cannot
    express.  The Panici ratio is undefined in vacuum and is reported as
    ``nan`` rather than as a floored stand-in.
    """

    report = certify_strong_force(_graded_toroidal_field_state())
    assert float(report.normalized_l2) == pytest.approx(2.0, rel=1e-12)
    assert float(report.normalized_linf) == pytest.approx(2.0, rel=1e-12)
    assert "bounded above by 2" in report.saturation
    assert "vacuum" in report.saturation

    for normalizations in (
        report.global_normalizations,
        report.window_normalizations,
    ):
        assert float(normalizations.volume_average_grad_pressure) == 0.0
        assert np.isnan(float(normalizations.relative_force_error))
        assert float(normalizations.volume_average_magnetic_pressure_gradient) > 0.0
        assert float(normalizations.volume_average_force) > 0.0
        ratio = float(normalizations.magnetic_relative_force_error)
        assert 0.5 < ratio < 2.0
        assert 0.5 < float(normalizations.magnetic_normalized_l2) < 2.0
        assert float(normalizations.magnetic_normalized_linf) > ratio


def test_window_normalizations_cover_the_stated_flux_window_only():
    """The window has to be a real restriction, and a stated one.

    A widened window must reproduce the whole-domain averages exactly, and a
    narrowed one must both drop nodes and move the averages; otherwise the
    reported ``s`` range would be decoration rather than the domain the
    number was taken over.
    """

    state = _solovev_initial_lift()
    report = certify_strong_force(state, window=(0.2, 0.9))
    window = report.window_normalizations
    whole = report.global_normalizations

    assert (window.s_min, window.s_max) == (0.2, 0.9)
    assert (whole.s_min, whole.s_max) == (0.0, 1.0)
    assert 0 < window.node_count < whole.node_count
    assert float(window.volume_average_force) != float(whole.volume_average_force)

    full = certify_strong_force(state, window=(0.0, 1.0)).window_normalizations
    assert full.node_count == whole.node_count
    for name in (
        "volume_average_force",
        "volume_average_grad_pressure",
        "volume_average_magnetic_pressure_gradient",
        "relative_force_error",
        "magnetic_relative_force_error",
        "magnetic_normalized_l2",
        "magnetic_normalized_linf",
    ):
        assert float(getattr(full, name)) == float(getattr(whole, name)), name


@pytest.mark.parametrize("window", [(0.5, 0.5), (-0.1, 0.9), (0.1, 1.5), (0.9, 0.1)])
def test_certificate_rejects_a_malformed_flux_window(window):
    with pytest.raises(ValueError, match="window must satisfy"):
        certify_strong_force(_constant_toroidal_field_state(), window=window)


def test_force_error_measures_expose_the_non_saturating_numbers():
    initial = certify_strong_force(_solovev_initial_lift())
    final = certify_strong_force(_solovev_initial_lift(), window=(0.2, 0.9))

    single = force_error_measures(initial)
    assert [label for label, _, _ in single] == list(FORCE_ERROR_MEASURE_LABELS)
    assert all(after is None for _, _, after in single)

    pair = force_error_measures(initial, final)
    assert [label for label, _, _ in pair] == list(FORCE_ERROR_MEASURE_LABELS)
    assert pair[0][1] == pytest.approx(float(initial.window_normalizations.volume_average_force))
    assert pair[0][2] == pytest.approx(float(final.window_normalizations.volume_average_force))
    # The region split is a whole-domain quantity and must not follow the
    # window, which is what makes it a split rather than a third average.
    assert pair[4][1] == pytest.approx(float(initial.near_axis_l2))
    assert pair[4][2] == pytest.approx(float(final.near_axis_l2))


def test_high_order_surface_reports_asymmetry_it_carries():
    """A state with asymmetric harmonics is not handed over as symmetric.

    ``surface_field_data_from_wout`` sets ``stellsym=(not lasym) and
    use_stellsym``; the high-order route took the caller's request verbatim,
    so an asymmetric polished state reached the exterior solver labelled
    symmetric, which folds the boundary onto a half period that does not
    describe it.
    """
    from vmex.core.virtual_casing import surface_field_data_from_high_order

    symmetric = _constant_toroidal_field_state()
    asymmetric = replace(symmetric, R_sin=jnp.asarray(symmetric.R_sin).at[0, 0].set(1.0e-3))

    kwargs = dict(nphi=8, ntheta=10)
    assert surface_field_data_from_high_order(symmetric, **kwargs).stellsym is True
    assert surface_field_data_from_high_order(asymmetric, **kwargs).stellsym is False
    # an explicit request for no symmetry is still honoured
    assert surface_field_data_from_high_order(symmetric, use_stellsym=False, **kwargs).stellsym is False


def _graded_mode_state(degree: int) -> HighOrderEquilibriumState:
    """Small m=0..3 state on strongly graded knots with a large constant background."""

    breaks = np.asarray([0.0, 1.0e-3, 4.0e-3, 0.02, 0.1, 0.35, 0.7, 1.0])
    basis = BSplineBasis.clamped(breaks, degree=degree)
    rng = np.random.default_rng(448)
    m = np.arange(4)
    base = _constant_toroidal_field_state(degree=degree)
    r_cos = 1.0e-3 * rng.standard_normal((4, basis.size))
    r_cos[0] += 6.0
    r_cos[1] += 1.0
    z_sin = 1.0e-3 * rng.standard_normal((4, basis.size))
    z_sin[1] += 1.0
    l_sin = 1.0e-3 * rng.standard_normal((4, basis.size))
    zeros = np.zeros((4, basis.size))
    return replace(
        base,
        radial_basis=basis,
        m=m,
        n=np.zeros(4, dtype=int),
        R_cos=jnp.asarray(r_cos),
        R_sin=jnp.asarray(zeros),
        Z_cos=jnp.asarray(zeros),
        Z_sin=jnp.asarray(z_sin),
        L_cos=jnp.asarray(zeros),
        L_sin=jnp.asarray(l_sin),
        phipf=jnp.full((basis.size,), 0.5),
        chipf=jnp.full((basis.size,), 0.2),
        pressure=jnp.asarray(1.0e3 * np.linspace(1.0, 0.0, basis.size)),
        boundary_R_cos=jnp.asarray([6.0, 1.0, 0.0, 0.0]),
        boundary_R_sin=jnp.zeros(4),
        boundary_Z_cos=jnp.zeros(4),
        boundary_Z_sin=jnp.asarray([0.0, 1.0, 0.0, 0.0]),
    )


@pytest.mark.parametrize("degree", [3, 5])
def test_coefficient_first_radial_jets_match_scipy_spline_derivatives(degree):
    """Coefficient differencing reproduces rho**m q(rho**2) and its rho jets."""

    from scipy.interpolate import BSpline

    from vmex.core.polish import _stable_radial_jets

    state = _graded_mode_state(degree)
    plan = make_variational_plan(state, radial_order=degree + 1, ntheta=7, nzeta=1)
    rho = np.asarray(plan.rho)
    value, first, second = (np.asarray(x) for x in _stable_radial_jets(state.R_cos, plan))
    knots = np.asarray(state.radial_basis.knots)
    for mode in range(4):
        spline = BSpline(knots, np.asarray(state.R_cos[mode]), degree)
        q, q_s, q_ss = spline(rho**2), spline.derivative(1)(rho**2), spline.derivative(2)(rho**2)
        expected = (
            rho**mode * q,
            mode * rho ** max(mode - 1, 0) * q * (mode > 0) + 2.0 * rho ** (mode + 1) * q_s,
            mode * (mode - 1) * rho ** max(mode - 2, 0) * q * (mode > 1)
            + (4 * mode + 2) * rho**mode * q_s
            + 4.0 * rho ** (mode + 2) * q_ss,
        )
        for actual, reference in zip((value, first, second), expected):
            scale = np.max(np.abs(reference)) + 1.0
            np.testing.assert_allclose(actual[:, mode], reference, rtol=0.0, atol=2.0e-12 * scale)
    # The assembled derivative tables describe the same spline.
    legacy = make_variational_plan(state, radial_order=degree + 1, ntheta=7, nzeta=1)
    for table, actual in zip(
        (legacy.radial_value, legacy.radial_derivative, legacy.radial_second_derivative),
        (value, first, second),
    ):
        reference = np.einsum("mb,mrb->rm", np.asarray(state.R_cos), np.asarray(table))
        np.testing.assert_allclose(actual, reference, rtol=0.0, atol=1.0e-9 * (np.max(np.abs(reference)) + 1.0))


def test_coefficient_first_jets_differentiate_constants_to_exact_zero():
    """A constant m=0 mode has bitwise-zero radial derivatives, unlike the tables."""

    from vmex.core.polish import _stable_radial_jets

    state = _graded_mode_state(3)
    plan = make_variational_plan(state, radial_order=4, ntheta=7, nzeta=1)
    constant = jnp.zeros_like(state.R_cos).at[0].set(6.123456789)
    value, first, second = _stable_radial_jets(constant, plan)
    assert np.all(np.asarray(first)[:, 0] == 0.0)
    assert np.all(np.asarray(second)[:, 0] == 0.0)
    np.testing.assert_allclose(np.asarray(value)[:, 0], 6.123456789, rtol=2.0e-16 * 8)


def test_coefficient_first_tables_reject_discontinuous_second_derivatives():
    from vmex.core.polish import _stable_radial_tables

    knots = np.asarray([0.0] * 4 + [0.5] * 3 + [1.0] * 4)
    fake = SimpleNamespace(knots=knots, degree=3)
    s = np.linspace(0.05, 0.95, 5)
    with pytest.raises(ValueError, match="multiplicity"):
        _stable_radial_tables(fake, s, np.sqrt(s), np.arange(2))
    with pytest.raises(ValueError, match="degree >= 2"):
        _stable_radial_tables(SimpleNamespace(knots=np.asarray([0.0, 0.0, 1.0, 1.0]), degree=1), s, np.sqrt(s), np.arange(1))


def test_stable_plan_pytree_round_trip_and_split_force_equivalence():
    """Split jets give the same force, JVP, VJP, and symmetric Hessian action."""

    state = _graded_mode_state(3)
    legacy = make_variational_plan(state, radial_order=4, ntheta=11, nzeta=1)
    stable = make_variational_plan(state, radial_order=4, ntheta=11, nzeta=1)
    leaves, treedef = jax.tree_util.tree_flatten(stable)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.spline_value is not None and rebuilt.axis_factors.shape == stable.axis_factors.shape
    layout = make_native_correction_layout(state)
    scale = native_coordinate_scales(state, layout, legacy)
    coordinates = jnp.asarray(np.random.default_rng(3).standard_normal(layout.size) * 1.0e-4)
    direction = jnp.asarray(np.random.default_rng(4).standard_normal(layout.size))
    other = jnp.asarray(np.random.default_rng(5).standard_normal(layout.size))

    def residual(plan):
        gauge = make_native_gauge_plan(state, plan)
        return lambda value: native_physical_force_residual(value, state, layout, gauge, scale, 1.0e3, 10.0)

    old, new = residual(legacy), residual(stable)
    np.testing.assert_allclose(new(coordinates), old(coordinates), rtol=0.0, atol=2.0e-9 * float(jnp.max(jnp.abs(old(coordinates)))))
    old_jvp = jax.jvp(old, (coordinates,), (direction,))[1]
    new_jvp = jax.jvp(new, (coordinates,), (direction,))[1]
    np.testing.assert_allclose(new_jvp, old_jvp, rtol=0.0, atol=2.0e-9 * float(jnp.max(jnp.abs(old_jvp))))
    weight = old(coordinates)
    np.testing.assert_allclose(
        jax.vjp(new, coordinates)[1](weight)[0],
        jax.vjp(old, coordinates)[1](weight)[0],
        rtol=2.0e-9,
        atol=1.0e-12,
    )
    gradient = jax.grad(lambda value: 0.5 * jnp.vdot(new(value), new(value)))
    hv = jax.jvp(gradient, (coordinates,), (direction,))[1]
    hw = jax.jvp(gradient, (coordinates,), (other,))[1]
    np.testing.assert_allclose(jnp.vdot(other, hv), jnp.vdot(direction, hw), rtol=1.0e-10)



def _native_chart(degree=3):
    from vmex.core import polish

    state = _graded_mode_state(degree)
    return polish, state, polish._chart(state, 1.0e3, 10.0)


def test_native_normal_system_matches_the_dense_gauss_newton_reference():
    """Span-local compressed assembly reproduces A^T A and A^T r exactly."""

    native, _, chart = _native_chart()
    coordinates = jnp.linspace(-2.0e-4, 3.0e-4, chart.layout.size)
    residual = np.asarray(chart.force(coordinates))
    dense = np.asarray(jax.jacfwd(chart.force)(coordinates))
    normal, gradient = native._normal_system(chart, coordinates, residual, 1.0e3, 10.0)
    scale = np.max(np.abs(dense.T @ dense))
    np.testing.assert_allclose(normal.toarray(), dense.T @ dense, rtol=0.0, atol=1.0e-12 * scale)
    np.testing.assert_allclose(gradient, dense.T @ residual, rtol=1.0e-10, atol=1.0e-14)


def test_native_projector_is_the_orthogonal_projector_onto_the_gauge_kernel():
    native, _, chart = _native_chart()
    constraint = chart.constraint.toarray()
    projector = native._Projector(chart.constraint)
    vector = np.random.default_rng(2).standard_normal(chart.layout.size)
    expected = vector - constraint.T @ np.linalg.solve(constraint @ constraint.T, constraint @ vector)
    np.testing.assert_allclose(projector(vector), expected, rtol=1.0e-10, atol=1.0e-12)


def test_native_polish_reduces_force_and_stays_feasible():
    """One refined chart plus the Newton step: monotone force, exact gauge."""

    native, state, chart = _native_chart(degree=5)
    initial = float(jnp.linalg.norm(chart.force(jnp.zeros(chart.layout.size))))
    config = native.PolishConfig(
        force_tolerance=1.0e-300, angular_padding=1, insert_count=2, max_refinements=1,
        steps_per_chart=2, max_newton_steps=1,
    )
    result = native.polish_native(state, force_scale=1.0e3, volume_scale=10.0, config=config)
    assert result.charts == 2 and result.gauss_newton_steps >= 1
    assert result.force_norm < initial
    assert np.isfinite(result.stationarity) and not result.converged
    assert int(np.max(np.asarray(result.state.m))) == int(np.max(np.asarray(state.m))) + 1
    assert result.state.radial_basis.size == state.radial_basis.size + 2
    assert float(minimum_signed_jacobian(result.state, make_variational_plan(result.state))) > 0.0


def test_native_polish_scope_and_physical_scales():
    from types import SimpleNamespace

    from vmex.core.polish import native_polish_supported, physical_scales

    base = dict(lasym=False, ntor=0, ncurr=0, gamma=0.0, lfreeb=False)
    assert native_polish_supported(SimpleNamespace(**base))
    for key, value in (("lasym", True), ("ntor", 1), ("ncurr", 1), ("gamma", 5 / 3), ("lfreeb", True)):
        assert not native_polish_supported(SimpleNamespace(**{**base, key: value}))
    # Constant toroidal field B = 1/R through circular surfaces (R0 = 10, a = 1):
    # V = 2 pi^2 R0 a^2, Aminor = a.
    force_scale, volume = physical_scales(_constant_toroidal_field_state(degree=3))
    np.testing.assert_allclose(volume, 2 * np.pi**2 * 10.0, rtol=1.0e-6)
    assert np.isfinite(force_scale) and force_scale > 0.0


@pytest.fixture(scope="module")
def qa_finite_beta():
    """Converged nfp=2 QA at about 2 % beta, with the runtime it was solved on."""
    import vmex as vj

    inp = VmecInput.from_file(Path(__file__).resolve().parents[1] / "examples" / "data" / "input.nfp2_QA_finite_beta")
    inp = replace(inp, ns_array=np.asarray([21]), ftol_array=np.asarray([1e-12]), niter_array=np.asarray([8000]))
    result = vj.solve_multigrid(inp, verbose=False)
    return inp, result.state, prepare_runtime(inp, resolution_from_input(inp, ns=21))


def test_traced_lift_reproduces_the_host_lift_geometry(qa_finite_beta):
    inp, state, runtime = qa_finite_beta
    host = strong_force.lift_high_order_state(state, runtime)
    traced = jax.jit(strong_force.traced_lift(runtime, radial_basis=host.radial_basis))(state, runtime)
    for name in ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin"):
        expected = np.asarray(getattr(host, name))
        np.testing.assert_allclose(np.asarray(getattr(traced, name)), expected, rtol=0.0,
                                   atol=1e-12 * max(1.0, np.abs(expected).max()))


def test_traced_lift_profiles_interpolate_the_input_pressure(qa_finite_beta):
    """Half-mesh samples are exact input values, so the fitted pressure and its
    slope follow the analytic profile up to the edge."""
    inp, state, runtime = qa_finite_beta
    lifted = strong_force.traced_lift(runtime)(state, runtime)
    s = jnp.linspace(0.05, 1.0, 20)
    exact = input_pressure(inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, s, pres_scale=inp.pres_scale)
    fitted = lifted.radial_basis.evaluate(lifted.pressure, s)
    np.testing.assert_allclose(np.asarray(fitted), np.asarray(exact), rtol=0, atol=1e-5 * float(exact[0]))
    slope = jax.vmap(jax.grad(lambda x: lifted.radial_basis.evaluate(lifted.pressure, x)))(jnp.asarray([0.5, 0.99]))
    exact_slope = jax.vmap(jax.grad(lambda x: input_pressure(
        inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, x, pres_scale=inp.pres_scale)))(jnp.asarray([0.5, 0.99]))
    np.testing.assert_allclose(np.asarray(slope), np.asarray(exact_slope), rtol=1e-3)


def test_traced_lift_differentiates_through_state_and_runtime(qa_finite_beta):
    """The lift is linear in the live arrays, so central differences are exact."""
    inp, state, runtime = qa_finite_beta
    lift = strong_force.traced_lift(runtime)

    def scalar(state, runtime):
        lifted = lift(state, runtime)
        return jnp.sum(lifted.R_cos ** 2) + jnp.sum(lifted.L_sin) + jnp.sum(lifted.pressure) * 1e-6 + jnp.sum(lifted.phipf)

    g_state, g_runtime = jax.grad(scalar, argnums=(0, 1), allow_int=True)(state, runtime)
    h = 1e-6
    moved = [replace(state, R_cos=state.R_cos * (1.0 + t)) for t in (h, -h)]
    fd = (scalar(moved[0], runtime) - scalar(moved[1], runtime)) / (2 * h)
    assert float(jnp.vdot(g_state.R_cos, state.R_cos)) == pytest.approx(float(fd), rel=1e-6)
    assert float(jnp.abs(g_runtime.setup.phips).max()) > 0.0  # profiles stay live
