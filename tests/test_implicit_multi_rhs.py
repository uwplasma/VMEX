"""Parity tests for the batched reverse-AD helpers (PR #24).

``solve_implicit_with_aux`` and ``implicit_state_pullback_multi_rhs`` add a
vectorized state-cotangent pullback for callers with several objectives sharing
one fixed point (it reuses the residual/projector/VJP setup once and batches the
adjoint solves).  These check it reproduces the scalar ``solve_implicit`` VJP
exactly, so the batched path is a pure efficiency win with identical gradients.
"""

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
import pytest

from vmex.core import implicit as im
from vmex.core.errors import AdjointSolveError
from vmex.core.input import VmecInput

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def _solovev_setup():
    inp = VmecInput.from_file(str(DATA / "input.solovev"))
    cfg = im.make_config(inp, ftol=1e-13, max_iterations=2000)
    p0 = im.params_from_input(inp)
    return inp, cfg, p0


def _small_solovev_setup():
    """Same analytic equilibrium on the smallest meaningful AD grid.

    Block assembly scales cubically with the modes per radial plane.  The
    forward/transpose/finite-difference identities tested below do not need
    the production-resolution Solovev deck, which remains covered by the
    full gradient and equilibrium parity lanes.
    """
    inp = VmecInput.from_file(str(DATA / "input.solovev"))
    inp = inp.change_resolution(
        mpol=3, ntor=0, ntheta=12, nzeta=4,
    )
    inp = dataclasses.replace(
        inp,
        ns_array=np.asarray([5]),
        ftol_array=np.asarray([1.0e-10]),
        niter_array=np.asarray([1000]),
    )
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000)
    return inp, cfg, im.params_from_input(inp)


def _tree_dot(left, right):
    return sum(
        jnp.vdot(a, b).real
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right))
    )


def _relative_difference(got, reference):
    difference = jax.tree.map(jnp.subtract, got, reference)
    return float(jnp.sqrt(_tree_dot(difference, difference) / _tree_dot(reference, reference)))


def _dense_raw_pullback(params, cfg, state, mask, gbar):
    """Parameter cotangent from a dense solve of the raw adjoint on range(P).

    Independent of the block factors: the raw residual's Jacobian is built
    densely, restricted to the projector's range through an eigenbasis (P is
    a symmetric idempotent), and solved directly.  Then ``-mu^T dF_raw/dp``
    plus the direct boundary term, as in the scalar rule.
    """
    frozen = jax.lax.stop_gradient(state)
    project = im._dof_projector(cfg, mask)
    edge = im._edge_mask(cfg)
    raw = im.residual_fn(cfg, frozen, mask, formulation="raw")
    z_star = project(state)
    flat_z, unravel = ravel_pytree(z_star)
    projector = np.asarray(jax.vmap(
        lambda e: ravel_pytree(project(unravel(e)))[0])(jnp.eye(flat_z.size)))
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (projector + projector.T))
    basis = eigenvectors[:, eigenvalues > 0.5]
    jacobian = np.asarray(jax.jacfwd(
        lambda v: ravel_pytree(raw(unravel(v), params))[0])(flat_z))
    rhs = np.asarray(ravel_pytree(project(gbar))[0])
    reduced = basis.T @ jacobian @ basis
    mu = unravel(jnp.asarray(basis @ np.linalg.solve(reduced.T, basis.T @ rhs)))
    implicit = jax.vjp(lambda prm: raw(z_star, prm), params)[1](
        jax.tree.map(jnp.negative, mu))[0]
    direct = jax.vjp(
        lambda prm: im._assemble(
            z_star, im.runtime_from_params(prm, cfg), frozen, project, edge),
        params)[1](gbar)[0]
    return jax.tree.map(jnp.add, implicit, direct)


def test_solve_implicit_with_aux_matches_solve_implicit():
    """The aux helper returns the same converged state as solve_implicit."""
    _, cfg, p0 = _solovev_setup()
    state_aux, mask = im.solve_implicit_with_aux(p0, cfg)
    state_ref = im.solve_implicit(p0, cfg)
    for a, b in zip(jax.tree.leaves(state_aux), jax.tree.leaves(state_ref)):
        assert np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12)
    # the mask is a 0/1 SpectralState of the same structure as the state
    assert jax.tree.structure(mask) == jax.tree.structure(state_ref)
    with pytest.raises(ValueError, match="solver"):
        im.implicit_state_pullback_multi_rhs(
            p0, cfg, state_aux, mask, state_aux, solver="dense"
        )


@pytest.mark.full
def test_multi_rhs_pullback_matches_scalar_vjp():
    """Batched pullbacks match the scalar solve_implicit VJP, formulation by formulation.

    The scalar rule and ``solver="block"`` both solve the raw-force adjoint
    with one block factorization, so they agree to round-off: this checks the
    batching.  The independent raw reference is the dense solve in
    ``test_block_response_forward_transpose_and_fd``.  The default
    ``solver="gcrot"`` solves the preconditioned adjoint, which differs from
    the raw one by the formulation difference where the anchor is not an exact
    root (at most 1.1e-3 on record, https://github.com/uwplasma/VMEX/blob/07a47279d5cea819bb23c5329fab7f14cced2456/benchmarks/adjoint_formulation_20260914.json).
    """
    _, cfg, p0 = _solovev_setup()
    x_star, mask = im.solve_implicit_with_aux(p0, cfg)

    # three distinct state cotangents (same pytree structure as x_star)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    gbars = [jax.tree.map(lambda a, k=k: jax.random.normal(k, a.shape, a.dtype), x_star)
             for k in keys]
    gbar_batch = jax.tree.map(lambda *a: jnp.stack(a), *gbars)

    g_block = im.implicit_state_pullback_multi_rhs(
        p0, cfg, x_star, mask, gbar_batch, solver="block")
    g_gcrot = im.implicit_state_pullback_multi_rhs(p0, cfg, x_star, mask, gbar_batch)

    # scalar reference: the actual solve_implicit custom-VJP, applied per cotangent
    _, pullback = jax.vjp(lambda p: im.solve_implicit(p, cfg), p0)
    for i, gbar in enumerate(gbars):
        g_scalar = pullback(gbar)[0]
        g_block_i = jax.tree.map(lambda a: a[i], g_block)
        for a, b in zip(jax.tree.leaves(g_scalar), jax.tree.leaves(g_block_i)):
            a = np.asarray(a); b = np.asarray(b)
            assert a.shape == b.shape
            if a.size == 0:  # parameter families this deck does not use
                continue
            scale = np.max(np.abs(a)) + 1e-30
            assert np.max(np.abs(a - b)) <= 1e-8 * scale, "block multi-rhs != scalar VJP"
        g_gcrot_i = jax.tree.map(lambda a: a[i], g_gcrot)
        assert _relative_difference(g_gcrot_i, g_scalar) < 1e-3

def test_block_response_forward_transpose_and_fd():
    """One factorization serves tangent and transpose responses accurately."""
    inp, cfg, p0 = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    zero = jax.tree.map(jnp.zeros_like, p0)
    tangents = (
        dataclasses.replace(
            zero, rbc=zero.rbc.at[inp.ntor, 1].set(1.0)
        ),
        dataclasses.replace(zero, pres_scale=jnp.ones_like(zero.pres_scale)),
    )
    tangent_batch = jax.tree.map(lambda *x: jnp.stack(x), *tangents)
    state_tangent, report = im.implicit_state_tangent_multi_rhs(
        p0, cfg, state, mask, tangent_batch,
        probe_chunk_size=4, response_chunk_size=2,
    )
    assert np.all(np.asarray(report.converged))
    assert np.all(
        np.asarray(report.residual_norm) <= np.asarray(report.tolerance)
    )

    keys = jax.random.split(jax.random.PRNGKey(4), 2)
    cotangents = jax.tree.map(
        lambda value: jnp.stack([
            jax.random.normal(key, value.shape, value.dtype) for key in keys
        ]),
        state,
    )
    pullback = im.implicit_state_pullback_multi_rhs(
        p0, cfg, state, mask, cotangents,
        solver="block", probe_chunk_size=4, response_chunk_size=2,
    )
    lhs = _tree_dot(state_tangent, cotangents)
    rhs = _tree_dot(tangent_batch, pullback)
    np.testing.assert_allclose(lhs, rhs, rtol=2e-8, atol=2e-10)

    # An independent reference in the block pullback's own raw formulation:
    # a dense solve on range(P).  The scalar rule shares the block factors.
    for i in range(2):
        reference = _dense_raw_pullback(
            p0, cfg, state, mask,
            jax.tree.map(lambda value: value[i], cotangents))
        for got, expected in zip(
            jax.tree.leaves(jax.tree.map(lambda value: value[i], pullback)),
            jax.tree.leaves(reference),
        ):
            np.testing.assert_allclose(got, expected, rtol=2e-8, atol=2e-10)

    # The default GCROT pullback solves the preconditioned adjoint.  Where the
    # anchor is not an exact root the formulations differ by O(|F|); the
    # largest difference on record is 1.1e-3, on the QI seed state
    # (https://github.com/uwplasma/VMEX/blob/07a47279d5cea819bb23c5329fab7f14cced2456/benchmarks/adjoint_formulation_20260914.json).
    preconditioned = im.implicit_state_pullback_multi_rhs(
        p0, cfg, state, mask, cotangents
    )
    assert _relative_difference(pullback, preconditioned) < 1e-3

    for i, (tangent, step) in enumerate(zip(tangents, (3e-5, 1e-4))):
        directional = jax.jvp(
            lambda x, p: im.aspect_ratio(x, im.runtime_from_params(p, cfg)),
            (state, p0),
            (jax.tree.map(lambda value: value[i], state_tangent), tangent),
        )[1]
        finite_difference, info = im.frozen_path_directional_fd(
            p0, cfg, im.aspect_ratio, tangent, h=step
        )
        assert max(info["newton_res"]) < 1e-8
        np.testing.assert_allclose(
            directional, finite_difference, rtol=2e-5, atol=2e-8
        )
def test_block_preconditioned_corrector_recovers_a_poor_direct_solve(monkeypatch):
    """A column the direct block solve misses is certified by the corrector.

    The corrector is GMRES on the raw operator, right-preconditioned by the
    same block factors, so a perturbed direct solve converges back to the
    reference in one preconditioned iteration instead of sending the optimizer Jacobian
    to the reverse lane (655 s instead of 27 s for 17,716 rows and 48
    columns on the stage that motivated block refinement).
    """
    inp, cfg, p0 = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    zero = jax.tree.map(jnp.zeros_like, p0)
    tangent_batch = jax.tree.map(lambda *x: jnp.stack(x), dataclasses.replace(
        zero, rbc=zero.rbc.at[inp.ntor, 1].set(1.0)), dataclasses.replace(
        zero, pres_scale=jnp.ones_like(zero.pres_scale)))

    def respond():
        return jax.jit(lambda: im._implicit_evolved_tangent_multi_rhs(
            p0, cfg, state, mask, tangent_batch,
            active_fields=im._active_state_fields(cfg), probe_chunk_size=4,
            response_chunk_size=2, certify_rtol=1e-8, certify_maxiter=1))()

    reference, report = respond()
    assert np.all(np.asarray(report.converged))
    direct = im._raw_block_solve
    monkeypatch.setattr(im, "_raw_block_solve", lambda *a, **k: (
        jax.tree.map(lambda value: 1.001 * value, direct(*a, **k)[0]), None))
    corrected, report = respond()
    assert np.all(np.asarray(report.converged))
    assert _relative_difference(corrected, reference) < 1e-7


def test_raw_block_probe_chunking_preserves_exact_factors():
    """Bounded VJP batches assemble the same local block Jacobian.

    ``probe_chunk_size`` bounds only the per-row reverse build, which a
    supplied ``runtime`` selects; the default colored build sizes its batches
    from ``_COLORED_PROBE_BUDGET`` (varied in the colored-versus-local test).
    """

    _, cfg, params = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(params, cfg)
    active = im._active_state_fields(cfg)
    runtime = im.runtime_from_params(params, cfg)
    scalar = im._raw_block_system(
        params, cfg, state, mask, active, probe_chunk_size=1, runtime=runtime
    )
    chunked = im._raw_block_system(
        params, cfg, state, mask, active, probe_chunk_size=4, runtime=runtime
    )
    for name in ("lower", "diagonal", "upper", "row_scale", "column_scale"):
        np.testing.assert_allclose(
            getattr(chunked, name), getattr(scalar, name), rtol=2e-13, atol=2e-13
        )
    with pytest.raises(ValueError, match="probe_chunk_size"):
        im._raw_block_system(
            params, cfg, state, mask, active, probe_chunk_size=0
        )


@pytest.mark.parametrize("deck,ns,ntor", [("solovev", 5, 0)] + [
    pytest.param(*case, marks=pytest.mark.full)  # ~40 s each
    for case in [("solovev", 3, 0),  # every surface its own color
                 ("li383_low_res", 6, 1), ("up_down_asymmetric_tokamak", 4, 0)]
])
def test_colored_bands_match_the_per_row_build(monkeypatch, deck, ns, ntor):
    """Three-colored forward probes give the per-row reverse blocks to round-off."""

    inp = VmecInput.from_file(str(DATA / f"input.{deck}"))
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=ntor, ntheta=12, nzeta=4 * ntor + 4),
        ns_array=np.asarray([ns]), ftol_array=np.asarray([1.0e-6]),
        niter_array=np.asarray([500]),
    )
    cfg = im.make_config(inp, ftol=1.0e-6, max_iterations=500)  # any state will do
    params = im.params_from_input(inp)
    state, mask = im.solve_implicit_with_aux(params, cfg)
    active = im._active_state_fields(cfg)
    per_row = im._raw_block_system(
        params, cfg, state, mask, active, probe_chunk_size=4,
        runtime=im.runtime_from_params(params, cfg),
    )
    monkeypatch.setattr(im, "_COLORED_PROBE_BUDGET", 1)  # several probe batches
    colored = im._raw_block_system(params, cfg, state, mask, active, probe_chunk_size=4)
    for name in ("lower", "diagonal", "upper", "row_scale", "column_scale"):
        scale = np.abs(np.asarray(getattr(per_row, name))).max()
        np.testing.assert_allclose(
            getattr(colored, name), getattr(per_row, name), rtol=0, atol=1e-12 * scale
        )


def _factor_arguments():
    _, cfg, params = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(params, cfg)
    return cfg, (im._dof_projector(cfg, mask)(state), params, state, mask)


@pytest.mark.parametrize("workers", [2, 3])
def test_probe_workers_give_the_single_program_bands(workers):
    """Probes run in pieces on threads assemble the bands one program computes, to round-off."""
    cfg, arguments = _factor_arguments()
    whole = im._refine_block_factor_core(*arguments, cfg)
    im.set_probe_workers(cfg, workers)
    pieces = im._probe_responses(cfg, arguments)
    assert len(pieces) == workers and len({piece.shape for piece in pieces}) == 1
    split = im._refine_block_factor_core(*arguments, cfg, pieces)
    for expected, found in zip(jax.tree.leaves(whole), jax.tree.leaves(split)):
        scale = max(np.abs(np.asarray(expected)).max(), 1.0)
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12 * scale)


def test_probe_workers_default_to_the_cpus_of_a_cpu_device_and_validate(monkeypatch):
    cfg, arguments = _factor_arguments()
    cfg = dataclasses.replace(cfg, device=jax.local_devices(backend="cpu")[0])  # also on a GPU host
    with pytest.raises(ValueError, match="probe_workers"):
        im.set_probe_workers(cfg, 0)
    im.set_probe_workers(cfg, 1)
    assert im._probe_responses(cfg, arguments) is None
    im.set_probe_workers(cfg, None)
    monkeypatch.setattr(im, "_traced", lambda: False)  # this suite may itself run under coverage
    monkeypatch.setattr(im, "available_cpus", lambda: 1)
    assert im._probe_responses(cfg, arguments) is None
    monkeypatch.setattr(im, "available_cpus", lambda: 64)
    assert len(im._probe_responses(cfg, arguments)) == im._MAX_PROBE_WORKERS
    accelerator = dataclasses.replace(cfg, device=types.SimpleNamespace(platform="gpu"))
    assert im._probe_responses(accelerator, arguments) is None
    monkeypatch.setattr(im, "_traced", lambda: True)  # coverage or a debugger: the probe threads would deadlock
    assert im.probe_workers(cfg) == 1


def test_traced_sees_a_trace_function():
    previous = sys.gettrace()
    sys.settrace(lambda *a: None)
    try:
        assert im._traced()
    finally:
        sys.settrace(previous)


def _jaxpr_array_sizes(jaxpr):
    """Element counts of every array an equation of ``jaxpr`` (nested too) produces."""
    sizes = []
    for eqn in jaxpr.eqns:
        sizes += [int(np.prod(v.aval.shape, dtype=np.int64)) for v in eqn.outvars
                  if hasattr(v.aval, "shape")]
        for value in eqn.params.values():
            for inner in value if isinstance(value, (list, tuple)) else [value]:
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    sizes += _jaxpr_array_sizes(inner)
    return sizes


@pytest.mark.parametrize("ns,block", [(24, 3), (13, 4)])
def test_colored_bands_recover_bands_without_a_quadratic_intermediate(ns, block):
    """The band extraction stays linear in the radial count.

    The colored build holds ``3 * block * ns * block`` responses.  Selecting
    each row's color before its surface once built an
    ``(ns, block, ns, block)`` array -- ``ns / 3`` times the responses, 30 GB
    per band for the ns = 65 integer 3-D deck -- so no equation of the traced
    build may exceed a small multiple of the responses, and the bands must
    still equal the operator's blocks exactly.
    """
    rng = np.random.default_rng(ns)
    lower, diagonal, upper = (jnp.asarray(rng.standard_normal((ns, block, block)))
                              for _ in range(3))
    lower, upper = lower.at[0].set(0.0), upper.at[-1].set(0.0)

    def operator(tangent):
        return im.block_tridiag_matvec(lower, diagonal, upper, tangent)

    identity = lambda value: value  # noqa: E731
    build = lambda: im._colored_bands(  # noqa: E731
        operator, identity, identity, identity, ns, block, jnp.float64, 5)
    got = build()
    for name, mine, theirs in zip(("lower", "diagonal", "upper"), got,
                                  (lower, diagonal, upper)):
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-14, err_msg=name)
    responses = 3 * block * ns * block
    assert max(_jaxpr_array_sizes(jax.make_jaxpr(build)().jaxpr)) <= 2 * responses


@pytest.mark.full
def test_block_pullback_rejects_unconverged_response(monkeypatch):
    """The opt-in transpose path cannot return an uncertified gradient.

    The direct block solve reaches round-off, and its acceptance is floored at
    the round-off level of the residual, so no ``adjoint_tol`` alone makes it
    miss.  Removing the floor leaves the unreachable tolerance of 1e-30.
    """
    monkeypatch.setattr(
        im, "_residual_roundoff", lambda system, mu: jnp.zeros(()))
    _, cfg, p0 = _solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    impossible = dataclasses.replace(
        cfg, adjoint_tol=1e-30, adjoint_maxiter=1, adjoint_restart=2
    )
    cotangent = jax.tree.map(lambda value: value[None], state)
    with pytest.raises(AdjointSolveError, match="block-tridiagonal adjoint"):
        im.implicit_state_pullback_multi_rhs(
            p0, impossible, state, mask, cotangent,
            solver="block", probe_chunk_size=4,
        )


@pytest.mark.full
def test_block_response_lasym_parity():
    """All six LASYM state families share the same forward/transpose engine."""
    inp0 = VmecInput.from_file(DATA / "input.basic_non_stellsym_simsopt")
    inp = dataclasses.replace(
        inp0,
        ns_array=np.asarray([11]),
        ftol_array=np.asarray([1e-12]),
        niter_array=np.asarray([4000]),
    )
    cfg = im.make_config(inp, ftol=1e-12, max_iterations=4000)
    params = im.params_from_input(inp)
    state, mask = im.solve_implicit_with_aux(params, cfg)
    assert im._active_state_fields(cfg) == im._STATE_FIELDS

    zero = jax.tree.map(jnp.zeros_like, params)
    tangent = dataclasses.replace(
        zero, rbs=zero.rbs.at[inp.ntor + 1, 1].set(1.0)
    )
    tangent_batch = jax.tree.map(lambda value: value[None], tangent)
    state_tangent, report = im.implicit_state_tangent_multi_rhs(
        params, cfg, state, mask, tangent_batch,
        probe_chunk_size=4, response_chunk_size=1,
    )
    assert bool(np.asarray(report.converged[0]))

    cotangent = jax.tree.map(
        lambda value: jnp.linspace(
            -0.2, 0.3, value.size, dtype=value.dtype
        ).reshape((1,) + value.shape),
        state,
    )
    block = im.implicit_state_pullback_multi_rhs(
        params, cfg, state, mask, cotangent, solver="block",
        probe_chunk_size=4, response_chunk_size=1,
    )
    reference = im.implicit_state_pullback_multi_rhs(
        params, cfg, state, mask, cotangent
    )
    np.testing.assert_allclose(
        _tree_dot(state_tangent, cotangent),
        _tree_dot(tangent_batch, block),
        rtol=2e-6, atol=2e-9,
    )
    for got, expected in zip(
        jax.tree.leaves(block), jax.tree.leaves(reference)
    ):
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-9)


def test_jacobian_certification_tolerance_is_separate_from_the_gradient_one():
    """Jacobian columns certify against their own, looser tolerance.

    The two tolerances feed different consumers: a scalar gradient goes to a
    quasi-Newton method that accumulates curvature from it, while a
    least-squares Jacobian only has to point a trust-region step.  Certifying
    columns to the gradient tolerance made the certifier, not the block
    factorization, the cost of an asymmetric Jacobian -- 542 iterations
    against 1e-6 where 1e-4 needs none, for a 3.2e-5 relative change.
    """
    inp = VmecInput.from_file(str(DATA / "input.solovev"))
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000,
                         adjoint_tol=1.0e-11, jacobian_adjoint_tol=1.0e-4)
    assert cfg.adjoint_tol == 1.0e-11
    assert cfg.jacobian_adjoint_tol == 1.0e-4
    default = im.make_config(inp, ftol=1.0e-10, max_iterations=1000)
    assert default.jacobian_adjoint_tol > default.adjoint_tol
    # The certifier corrects a direct block solve, so its budget is bounded
    # well below the reverse-adjoint one: past the point where the
    # factorization stops preconditioning, more cycles only buy wall time.
    assert default.jacobian_adjoint_maxiter < default.adjoint_maxiter


def test_raw_block_apply_requires_stored_factors():
    """Applying a stored block inverse without factors is a caller error.

    ``_raw_block_system(..., factor=False)`` builds the exact operators but
    keeps no factorization, so the precondition has to be stated rather than
    surfacing later as an attribute error deep inside the solve.
    """
    identity = lambda value: value  # noqa: E731
    system = im._RawBlockSystem(
        factors=None, pack=identity, unpack=identity, project=identity,
        operator=identity, operator_t=identity, band_operator=identity,
        band_operator_t=identity, lower=jnp.zeros((1, 1, 1)),
        diagonal=jnp.zeros((1, 1, 1)), upper=jnp.zeros((1, 1, 1)),
        row_scale=jnp.ones((1, 1)), column_scale=jnp.ones((1, 1)))
    with pytest.raises(ValueError, match="raw block factors"):
        im._raw_block_apply(system, jnp.zeros((1, 1)))


@pytest.mark.full
def test_auto_chunks_match_the_default_pullback():
    """Opt-in "auto" chunk sizes change scheduling only, never values.

    A full extra pullback solve: parity lane c3d sits within ~90 s of its
    45-minute budget, so this equivalence runs in the full tier while the
    cheap resolver/memory-model pins below stay on the fast path.
    """
    _, cfg, p0 = _small_solovev_setup()
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    keys = jax.random.split(jax.random.PRNGKey(4), 2)
    cotangents = jax.tree.map(
        lambda value: jnp.stack([
            jax.random.normal(key, value.shape, value.dtype) for key in keys
        ]),
        state,
    )
    reference = im.implicit_state_pullback_multi_rhs(
        p0, cfg, state, mask, cotangents
    )
    audited = im.implicit_state_pullback_multi_rhs(
        p0, cfg, state, mask, cotangents,
        probe_chunk_size="auto", response_chunk_size="auto",
    )
    for got, expected in zip(
        jax.tree.leaves(audited), jax.tree.leaves(reference)
    ):
        np.testing.assert_allclose(got, expected, rtol=2e-8, atol=2e-10)


def test_measured_chunk_size_follows_the_memory_budget(monkeypatch):
    """``"auto"`` = measured available memory over exact per-column bytes.

    The budget regime is solvax's "largest chunk that fits":
    ``memory_fraction * available // per_column_bytes`` clamped to
    ``[1, dim]``; without a measurement the square-root heuristic bounds
    the chunk instead of guessing a budget.
    """
    monkeypatch.setattr(im, "_measured_memory_bytes", lambda device=None: 1000)
    assert im.measured_chunk_size(64, 100) == 5  # 0.5 * 1000 // 100
    assert im.measured_chunk_size(3, 100) == 3  # clamped to dim
    assert im.measured_chunk_size(64, 10**9) == 1  # never below one column
    monkeypatch.setattr(im, "_measured_memory_bytes", lambda device=None: None)
    assert im.measured_chunk_size(64, 100) == 8  # ceil(sqrt(64)) fallback


def test_chunk_size_resolver_accepts_auto_and_rejects_other_strings():
    resolved = im._resolve_chunk_size(
        "auto", name="probe_chunk_size", dim=17, per_column_bytes=1 << 20)
    assert isinstance(resolved, int) and 1 <= resolved <= 17
    assert im._resolve_chunk_size(
        4, name="probe_chunk_size", dim=17, per_column_bytes=1) == 4
    with pytest.raises(ValueError, match="response_chunk_size"):
        im._resolve_chunk_size(
            "wide", name="response_chunk_size", dim=17, per_column_bytes=1)
    with pytest.raises(ValueError, match="probe_chunk_size"):
        im._resolve_chunk_size(
            0, name="probe_chunk_size", dim=17, per_column_bytes=1)


def test_tree_bytes_is_exact_from_shapes():
    tree = {"a": jnp.zeros((3, 4)), "b": np.zeros(5, dtype=np.float32)}
    assert im._tree_bytes(tree) == 3 * 4 * 8 + 5 * 4


def test_block_factor_backends_agree_and_auto_follows_the_platform(monkeypatch):
    """Thomas and cyclic reduction give the same certified responses.

    Eleven surfaces put the cutoff-8 reduction through one real level
    (``ns <= 8`` would be plain Thomas); ``"auto"`` is Thomas on the host
    and cyclic reduction when the placement device or default backend is a GPU.
    """
    inp = _small_solovev_setup()[0]
    inp = dataclasses.replace(inp, ns_array=np.asarray([11]))
    cfg = im.make_config(inp, ftol=1.0e-10, max_iterations=1000)
    p0 = im.params_from_input(inp)
    state, mask = im.solve_implicit_with_aux(p0, cfg)
    rhs = jax.tree.map(lambda v: jax.random.normal(
        jax.random.PRNGKey(4), (2, *v.shape), v.dtype), state)
    out = {}
    original = im._block_factor
    for method in ("thomas", "cyclic_reduction"):
        def factor(lower, diagonal, upper, _cfg, method=method):
            if method == "cyclic_reduction":
                return im.block_cyclic_reduction_factor(lower, diagonal, upper)
            return im.block_thomas_factor(lower, diagonal, upper, normalized=True)
        monkeypatch.setattr(im, "_block_factor", factor)
        c = cfg
        system = im._raw_block_system(
            p0, c, state, mask, im._active_state_fields(c), 4)
        assert hasattr(system.factors, "levels") == (method == "cyclic_reduction")
        out[method] = []
        for transpose in (False, True):
            solution, report = im._raw_block_solve(
                system, rhs, c, transpose=transpose)
            assert np.all(np.asarray(report.converged))
            out[method].append(solution)
    for got, reference in zip(out["cyclic_reduction"], out["thomas"]):
        assert _relative_difference(got, reference) < 1e-10

    monkeypatch.setattr(im, "_block_factor", original)
    monkeypatch.setattr(im, "block_thomas_factor", lambda *_a, **_k: "thomas")
    monkeypatch.setattr(im, "block_cyclic_reduction_factor", lambda *_a, **_k: "cyclic")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert original(None, None, None, dataclasses.replace(cfg, device=None)) == "cyclic"
    for device in ("gpu", "cuda", "rocm", types.SimpleNamespace(platform="gpu")):
        assert original(None, None, None, dataclasses.replace(cfg, device=device)) == "cyclic"
    assert original(None, None, None, dataclasses.replace(cfg, device="cpu")) == "thomas"
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert original(None, None, None, dataclasses.replace(cfg, device=None)) == "thomas"
    with jax.default_device(jax.devices("cpu")[0]):
        assert original(None, None, None, dataclasses.replace(cfg, device=None)) == "thomas"
