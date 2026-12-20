"""Shared state-physics primitives of the derived-quantity/objective modules.

One home for the small private helpers that :mod:`~vmex.core.optimize`,
:mod:`~vmex.core.implicit`, :mod:`~vmex.core.bootstrap`,
:mod:`~vmex.core.stability` and :mod:`~vmex.core.omnigenity` all need:

- :func:`_field_chain`, geometry -> Jacobian -> metric -> fields -> energies
  of a core ``(SpectralState, SolverRuntime)`` pair, the evaluation chain
  behind every solver-native scalar target;
- :func:`_iotas_half` / :func:`_iotas_half_from_fields`, the ``ncurr``-aware
  half-mesh rotational transform (``add_fluxes.f90`` conventions);
- the **canonical wout-parity scalar targets**:
  :func:`aspect_ratio` / :func:`volume` (``aspectratio.f`` boundary
  quadrature, equal to the wout ``aspect``/``volume_p`` scalars) and
  :func:`mean_iota` / :func:`edge_iota` (wout ``iotas``/``iotaf[-1]``
  conventions), re-exported unchanged by :mod:`~vmex.core.optimize`.
  :func:`elongation_profile` / :func:`max_elongation` evaluate the boundary
  cross-section elongation from the same physical edge coefficients;
  :mod:`~vmex.core.implicit` keeps its own ``aspect_ratio`` /
  ``plasma_volume`` variants (shoelace boundary area on a fresh grid /
  ``sum(vp)``) because :class:`~vmex.core.implicit.ImplicitSolution`
  fields and the FD-cached gradient tables of ``tests/test_implicit_grad.py``
  pin those exact quadratures, the two families agree to quadrature
  resolution;
- the half-mesh radial sampling primitives :func:`_half_grid` /
  :func:`_interp_half_grid` and the wout-table utilities :func:`_as_1d` /
  :func:`_mode_matrix`;
- the ``L_grad_B`` primitives: :func:`_lgradb_grid`
  (the pointwise magnetic-gradient scale length from wout-convention
  coefficient tables, pure jnp, shared by the wout-lane and traceable
  objectives) and :func:`_lgradb_state_tables` (those tables rebuilt
  *traceably* from ``(state, runtime)``: physical ``rmnc/zmns`` from the
  spectral state and the ``wrout.f`` Nyquist analysis of ``B^u/B^v`` as jnp
  einsums over host-constant trig tables).

This module sits directly above :mod:`vmex.core.solver` in the import
graph; it must not import the objective modules.  ``optimize`` re-exports
these names for backward compatibility.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from .fields import surface_currents
from .fourier import Resolution, mode_table, trig_tables
from .residuals import m1_constrained_to_physical
from .solver import SolverRuntime, SpectralState, _field_chain_lane
from .transforms import physical_to_internal_scale

Array = Any


# ---------------------------------------------------------------------------
# Small array / wout-table utilities
# ---------------------------------------------------------------------------


def _hard_max(values: Array, axis: int | None = None) -> Array:
    """``jnp.max`` differentiated at the element it selects.

    The element is the stop-gradient ``argmax``, so no equality test between
    recomputed values locates it; at an exact tie it is the first tied
    element, and the derivative is that element's, one valid subgradient.
    Values equal ``jnp.max``'s bit for bit.
    """
    values = jnp.asarray(values)
    if axis is None:
        values, axis = values.ravel(), 0
    index = jnp.expand_dims(jnp.argmax(jax.lax.stop_gradient(values), axis=axis), axis)
    return jnp.squeeze(jnp.take_along_axis(values, index, axis=axis), axis)


def _hard_min(values: Array, axis: int | None = None) -> Array:
    """``jnp.min`` as ``-_hard_max(-values)``; see :func:`_hard_max`."""
    return -_hard_max(-jnp.asarray(values), axis)


def _as_1d(values, dtype=np.float64) -> jnp.ndarray:
    if hasattr(values, "shape") or np.isscalar(values):
        return jnp.atleast_1d(jnp.asarray(values, dtype=dtype))
    try:
        seq = list(values)  # type: ignore[arg-type]
    except TypeError:
        seq = [values]
    return jnp.asarray(np.asarray(seq, dtype=dtype))


def _half_grid(ns: int, dtype) -> jnp.ndarray:
    s_full = jnp.linspace(0.0, 1.0, ns, dtype=dtype)
    return 0.5 * (s_full[:-1] + s_full[1:])


def _interp_half_grid(samples: jnp.ndarray, surfaces: jnp.ndarray, s_half: jnp.ndarray) -> jnp.ndarray:
    """Linear interpolation of half-mesh radial samples onto ``surfaces``."""
    if int(s_half.shape[0]) == 1:
        return jnp.broadcast_to(samples[:1], (surfaces.shape[0],) + samples.shape[1:])
    idx_hi = jnp.clip(jnp.searchsorted(s_half, surfaces, side="left"), 1, s_half.shape[0] - 1)
    idx_lo = idx_hi - 1
    x0, x1 = s_half[idx_lo], s_half[idx_hi]
    denom = jnp.where(x1 != x0, x1 - x0, jnp.ones_like(x1))
    t = ((surfaces - x0) / denom).reshape((surfaces.shape[0],) + (1,) * (samples.ndim - 1))
    return samples[idx_lo] + t * (samples[idx_hi] - samples[idx_lo])


def _mode_matrix(wout, name: str, *, ns: int, mn: int, optional: bool = False) -> jnp.ndarray:
    """A ``(ns, mn)`` coefficient table from a wout-like object (either layout)."""
    value = getattr(wout, name, None)
    if value is None:
        if optional:
            return jnp.zeros((ns, mn), dtype=jnp.float64)
        raise AttributeError(f"wout-like object lacks required table {name!r}")
    arr = jnp.asarray(np.ascontiguousarray(np.asarray(value, dtype=np.float64)))
    if arr.shape == (ns, mn):
        return arr
    if arr.shape == (mn, ns):
        return arr.T
    raise ValueError(f"{name}: unexpected shape {arr.shape}, expected {(ns, mn)}")


# ---------------------------------------------------------------------------
# The state -> field-state evaluation chain and its derived profiles
# ---------------------------------------------------------------------------


def _full_surface_values(values: Array, *, lasym: bool) -> Array:
    """Drop the axis slot of a half-mesh array and restore the full poloidal surface.

    The solver's symmetric poloidal grid spans ``[0, pi]``; it is mirrored to
    the full circle with ``X(2 pi - theta, -zeta) = X(theta, zeta)``.  A
    ``lasym`` array already holds the full grid.  The axis row is dropped
    *before* any singular division (``0 * inf`` in reverse AD).
    """
    values = jnp.asarray(values)[1:]
    if lasym:
        return values
    ntheta2, nzeta = int(values.shape[1]), int(values.shape[2])
    ntheta1 = max(2 * (ntheta2 - 1), 1)
    i_full = np.arange(ntheta1)
    i_src = np.where(i_full < ntheta2, i_full, ntheta1 - i_full)
    k = np.arange(nzeta)
    k_src = np.where(
        i_full[:, None] < ntheta2, k[None, :],
        (nzeta - k[None, :]) % nzeta,
    )
    return values[:, np.broadcast_to(i_src[:, None], k_src.shape), k_src]


def _field_line_frame(pos_fn, lam_fn, modb_fn, q, *, iota, diota, phipf_j, phi_rel=0.0) -> dict:
    """Covariant frame and field at ``q = (t, theta, phi)`` on one flux surface.

    ``pos_fn``/``lam_fn``/``modb_fn`` are the per-surface closures of
    :func:`vmex.core.stability._surface_closures`.  Returns ``J`` (columns
    ``e_s, e_theta, e_phi``), its inverse ``dual`` (rows ``grad s, grad theta,
    grad phi``), ``sqrt_g``, ``lam_g = grad lambda``,
    ``B = phi'[(iota - lambda_phi) e_theta + (1 + lambda_theta) e_phi]/sqrt_g``,
    ``modB``, ``dB = grad_(s,theta,phi)|B|``, ``grad_modB``, ``b_sup_phi`` and
    ``grad_alpha`` for ``alpha = theta* - iota (phi - zeta0)`` with
    ``phi_rel = phi - zeta0`` carrying the secular shear term.  The
    ballooning, gyrokinetic and Gamma_c point tuples are built from it.
    """
    J = jax.jacfwd(pos_fn)(q)
    sqrt_g = jnp.linalg.det(J)
    dual = jnp.linalg.inv(J)
    lam_g = jax.grad(lam_fn)(q)
    iota_t = iota + diota * q[0]
    B = phipf_j * ((iota_t - lam_g[2]) * J[:, 1] + (1.0 + lam_g[1]) * J[:, 2]) / sqrt_g
    dB = jax.grad(modb_fn)(q)
    alpha_cov = (lam_g[0] - phi_rel * diota, 1.0 + lam_g[1], lam_g[2] - iota_t)
    return dict(
        J=J, dual=dual, sqrt_g=sqrt_g, lam_g=lam_g, B=B, modB=jnp.linalg.norm(B), dB=dB,
        grad_modB=dB[0] * dual[0] + dB[1] * dual[1] + dB[2] * dual[2],
        grad_alpha=alpha_cov[0] * dual[0] + alpha_cov[1] * dual[1] + alpha_cov[2] * dual[2],
        b_sup_phi=phipf_j * (1.0 + lam_g[1]) / sqrt_g,
    )


def _field_chain(state: SpectralState, rt: SolverRuntime):
    """Geometry -> Jacobian -> metric -> fields -> energies of a core state.

    Delegates to the module-level jitted :func:`vmex.core.solver.
    _field_chain_lane` (one XLA program instead of hundreds of eager
    dispatches); jit is AD-transparent, so traced/differentiated callers see
    the same chain.
    """
    return _field_chain_lane(state, rt)


def _equif_bsubv(geometry, jacobian, metrics, fields, rt):
    """Reconstruct half-mesh B_v from the edge inward, preserving each mean."""
    from .forces import _lambda_bsubv_full

    source = jnp.asarray(fields.bsubv)
    if source.shape[0] < 3:
        return source
    full = _lambda_bsubv_full(
        geometry=geometry, jacobian=jacobian, metrics=metrics, fields=fields,
        s=rt.setup.s_full, phipf=rt.setup.phipf,
    )

    def reconstruct(next_row, target):
        row = 2 * target - next_row
        return row, row

    _, half = jax.lax.scan(reconstruct, source[-1], full[1:-1], reverse=True)
    offset = jnp.einsum("sij,ij->s", source[1:-1] - half, rt.trig.wint)
    return source.at[1:-1].set(half + offset[:, None, None])


def _iotas_half_from_fields(setup, fields) -> jnp.ndarray:
    """Half-mesh iota from an already-evaluated field state (``add_fluxes.f90``).

    ``ncurr = 0``: the prescribed profile; ``ncurr = 1``: reconstructed from
    the current-constrained ``chips`` of the field state (differentiable),
    exactly as the solver/wout writer do.  Index 0 is the (zeroed) axis slot.
    """
    if int(setup.ncurr) != 1:
        return jnp.asarray(setup.iotas)
    phips = jnp.asarray(setup.phips)
    safe = jnp.where(phips != 0.0, phips, 1.0)
    return jnp.where(phips != 0.0, jnp.asarray(fields.chips) / safe, 0.0)


def _half_mesh_profiles(rt: SolverRuntime, fields):
    """Half-mesh ``(iota, G, I, phi_edge)`` with the axis slot dropped.

    ``iota`` follows ``add_fluxes.f``, the Boozer covariant averages ``G``/``I``
    (wout ``bvco``/``buco``) ``fbal.f``; ``phi_edge = phi(s=1)/(2 pi)`` carries
    the wout sign convention, while ``setup.phips`` gives the signed local derivative.
    """
    setup = rt.setup
    s = jnp.asarray(setup.s_full)
    cur = surface_currents(bsubu=fields.bsubu, bsubv=fields.bsubv,
                           trig=rt.trig, s=s, signgs=setup.signgs)
    phi_edge = float(setup.signgs) * jnp.asarray(setup.psi_edge)
    return (_iotas_half_from_fields(setup, fields)[1:],
            jnp.asarray(cur.bvco)[1:], jnp.asarray(cur.buco)[1:], phi_edge)


def _iotas_half(state: SpectralState, rt: SolverRuntime) -> jnp.ndarray:
    """Half-mesh rotational transform of a core state (``add_fluxes.f90``)."""
    setup = rt.setup
    if int(setup.ncurr) != 1:
        return jnp.asarray(setup.iotas)
    _, _, _, fields, _ = _field_chain(state, rt)
    return _iotas_half_from_fields(setup, fields)


# ---------------------------------------------------------------------------
# Canonical wout-parity scalar targets
# ---------------------------------------------------------------------------


def _aspect_scalars(state: SpectralState, rt: SolverRuntime):
    """``aspectratio.f`` scalars ``(Aminor_p, Rmajor_p, aspect, volume_p)``.

    Boundary-surface quadrature identical to the wout writer
    (:func:`vmex.core.postprocess.aspect_ratio_scalars`), kept in JAX.
    """
    geometry, _, _, _, _ = _field_chain(state, rt)
    sqrts_edge = jnp.asarray(rt.setup.sqrts)[-1]
    rb = jnp.asarray(geometry.R_even)[-1] + sqrts_edge * jnp.asarray(geometry.R_odd)[-1]
    zub = (jnp.asarray(geometry.dZ_dtheta_even)[-1]
           + sqrts_edge * jnp.asarray(geometry.dZ_dtheta_odd)[-1])
    wint = jnp.asarray(rt.trig.wint)
    t1 = rb * zub * wint
    volume_p = 2.0 * jnp.pi ** 2 * jnp.abs(jnp.sum(rb * t1))
    area = 2.0 * jnp.pi * jnp.abs(jnp.sum(t1))
    area_safe = jnp.where(area != 0.0, area, 1.0)
    aminor = jnp.sqrt(area_safe / jnp.pi)
    rmajor = volume_p / (2.0 * jnp.pi * area_safe)
    return aminor, rmajor, rmajor / aminor, volume_p


def aspect_ratio(state: SpectralState, rt: SolverRuntime) -> Array:
    """VMEC aspect ratio ``Rmajor_p / Aminor_p`` (``aspectratio.f`` convention).

    ``Aminor_p = sqrt(<cross-section area> / pi)``, ``Rmajor_p =
    volume_p / (2 pi <area>)`` from the boundary surface quadrature; equals
    the wout ``aspect`` scalar of the same state.  This is the canonical
    (wout-parity) implementation, re-exported as
    ``vmex.core.optimize.aspect_ratio``;
    :func:`vmex.core.implicit.aspect_ratio` is the implicit module's
    shoelace-quadrature variant of the same scalar (see there).
    """
    return _aspect_scalars(state, rt)[2]


def volume(state: SpectralState, rt: SolverRuntime) -> Array:
    """Plasma volume ``volume_p`` [m^3] (wout convention, boundary quadrature).

    Canonical (wout-parity) implementation, re-exported as
    ``vmex.core.optimize.volume``;
    :func:`vmex.core.implicit.plasma_volume` is the implicit module's
    ``sum(vp)`` variant of the same scalar (see there).
    """
    return _aspect_scalars(state, rt)[3]


def volume_average_beta(state: SpectralState, rt: SolverRuntime) -> Array:
    """Volume-averaged plasma beta, equal to the wout ``betatotal`` scalar."""
    _, _, _, _, energies = _field_chain(state, rt)
    wb = jnp.asarray(energies.wb)
    return jnp.where(wb != 0.0, jnp.asarray(energies.wp) / wb, 0.0)


def _boundary_sections(state, rt, ntheta, nphi):
    """Edge ``R, Z`` and their first and second poloidal derivatives, shape ``(ntheta, nphi)``."""
    res = rt.resolution
    ntheta = max(4 * int(res.mpol), 32) if ntheta is None else int(ntheta)
    nphi = max(4 * int(res.ntor) + 1, 24) if nphi is None else int(nphi)
    if ntheta < 4 or nphi < 1:
        raise ValueError("ntheta must be at least 4 and nphi must be positive")

    R_cos, Z_sin, R_sin, Z_cos = m1_constrained_to_physical(
        state.R_cos,
        state.Z_sin,
        state.R_sin,
        state.Z_cos,
        modes=rt.modes,
        lthreed=bool(rt.setup.lthreed),
        lasym=bool(rt.setup.lasym),
        lconm1=bool(rt.setup.lconm1),
    )
    mode_scale = jnp.asarray(
        1.0 / physical_to_internal_scale(rt.modes, rt.trig)
    )
    rc = jnp.asarray(R_cos)[-1] * mode_scale
    zs = jnp.asarray(Z_sin)[-1] * mode_scale
    if bool(rt.setup.lasym):
        rs = jnp.asarray(R_sin)[-1] * mode_scale
        zc = jnp.asarray(Z_cos)[-1] * mode_scale
    else:
        # These fields are inactive work arrays in a symmetric solve.  Do not
        # let their undefined implicit tangents enter an otherwise symmetric
        # boundary objective through a formal ``0 * NaN`` product.
        rs = jnp.zeros_like(rc)
        zc = jnp.zeros_like(zs)

    theta = 2.0 * np.pi * np.arange(ntheta, dtype=float) / ntheta
    zeta = 2.0 * np.pi * np.arange(nphi, dtype=float) / (nphi * int(res.nfp))
    angle = (
        theta[:, None, None] * np.asarray(rt.modes.m)[None, None, :]
        - zeta[None, :, None]
        * (int(res.nfp) * np.asarray(rt.modes.n))[None, None, :]
    )
    cosine = jnp.asarray(np.cos(angle))
    sine = jnp.asarray(np.sin(angle))
    R = jnp.einsum("k,tpk->tp", rc, cosine) + jnp.einsum(
        "k,tpk->tp", rs, sine
    )
    Z = jnp.einsum("k,tpk->tp", zc, cosine) + jnp.einsum(
        "k,tpk->tp", zs, sine
    )
    poloidal_mode = jnp.asarray(np.asarray(rt.modes.m, dtype=float))
    dR_dtheta = jnp.einsum(
        "k,tpk->tp", -rc * poloidal_mode, sine
    ) + jnp.einsum("k,tpk->tp", rs * poloidal_mode, cosine)
    dZ_dtheta = jnp.einsum(
        "k,tpk->tp", -zc * poloidal_mode, sine
    ) + jnp.einsum("k,tpk->tp", zs * poloidal_mode, cosine)

    second = poloidal_mode**2
    d2R = -jnp.einsum("k,tpk->tp", rc * second, cosine) - jnp.einsum("k,tpk->tp", rs * second, sine)
    d2Z = -jnp.einsum("k,tpk->tp", zc * second, cosine) - jnp.einsum("k,tpk->tp", zs * second, sine)
    return ntheta, R, Z, dR_dtheta, dZ_dtheta, d2R, d2Z


def elongation_profile(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    ntheta: int | None = None,
    nphi: int | None = None,
) -> jnp.ndarray:
    """Boundary elongation at equally spaced toroidal cross-sections.

    Each constant-geometric-toroidal-angle cross-section is reconstructed
    from the physical edge Fourier coefficients.  Its area ``A`` and
    perimeter ``P`` define the equivalent ellipse, whose semi-axes are
    recovered with Ramanujan's perimeter approximation.  The returned ratio
    is ``a_major / a_minor`` at each toroidal sample, the same definition used
    by DESC's elongation objective.

    The default grids (at least 32 poloidal and 24 toroidal points per field
    period) resolve optimization modes through ``max_mode <= 5`` without
    adding user-facing sampling knobs to ordinary scripts.  Explicit positive
    ``ntheta`` and ``nphi`` values are available for convergence studies.
    The calculation is JAX-traceable and supports stellarator-asymmetric
    boundaries.
    """
    ntheta, R, Z, dR_dtheta, dZ_dtheta, _, _ = _boundary_sections(state, rt, ntheta, nphi)
    dtheta = 2.0 * np.pi / ntheta
    perimeter = dtheta * jnp.sum(
        jnp.sqrt(dR_dtheta**2 + dZ_dtheta**2), axis=0
    )
    area = 0.5 * dtheta * jnp.abs(
        jnp.sum(R * dZ_dtheta - Z * dR_dtheta, axis=0)
    )
    tiny = jnp.asarray(jnp.finfo(area.dtype).tiny, dtype=area.dtype)
    area = jnp.maximum(area, tiny)

    root = jnp.sqrt(8.0 * jnp.pi * area + perimeter**2)
    discriminant = (
        2.0 * jnp.sqrt(3.0) * perimeter * root
        - 40.0 * jnp.pi * area
        + 4.0 * perimeter**2
    )
    # The equivalent ellipse is directionally nonsmooth at a perfect circle:
    # the analytic discriminant is exactly zero there.  A round-off-sized
    # smooth absolute value keeps forward implicit tangents finite without
    # changing resolved elongations (the relative perturbation is O(sqrt(eps))).
    discriminant_scale = jnp.maximum(perimeter**2, tiny)
    regularization = (
        32.0 * jnp.finfo(area.dtype).eps * discriminant_scale
    )
    sqrt_discriminant = jnp.sqrt(
        jnp.sqrt(discriminant**2 + regularization**2)
    )
    semi_major = (
        jnp.sqrt(3.0)
        * (
            root
            + sqrt_discriminant
        )
        + 3.0 * perimeter
    ) / (12.0 * jnp.pi)
    semi_minor = area / (jnp.pi * jnp.maximum(semi_major, tiny))
    return semi_major / jnp.maximum(semi_minor, tiny)


def max_elongation(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    ntheta: int | None = None,
    nphi: int | None = None,
) -> Array:
    """Maximum boundary elongation over one field period.

    See :func:`elongation_profile`.  A hard maximum is deliberate: it matches
    the usual engineering constraint and is differentiable except when two
    sampled cross-sections tie exactly, where the derivative is one valid
    subgradient (:func:`_hard_max`).
    """
    return _hard_max(elongation_profile(state, rt, ntheta=ntheta, nphi=nphi))


def min_boundary_curvature_radius(state: SpectralState, rt: SolverRuntime) -> Array:
    """Smallest poloidal radius of curvature of the boundary cross-sections, in metres.

    Coils at a finite distance cannot hold a boundary tip much sharper than
    their distance; a floor on this radius keeps such tips out of a design.
    Sampled on at least 96 poloidal and 24 toroidal points per field period.
    At an exact tie the derivative is one valid subgradient (:func:`_hard_max`).
    """
    _, _, _, dR, dZ, d2R, d2Z = _boundary_sections(
        state, rt, max(16 * int(rt.resolution.mpol), 96), max(4 * int(rt.resolution.ntor) + 1, 24))
    cross = jnp.abs(dR * d2Z - dZ * d2R)
    flat = cross == 0.0  # an inflection or straight segment: infinite radius, zero gradient
    return _hard_min(jnp.where(flat, jnp.inf, (dR**2 + dZ**2) ** 1.5 / jnp.where(flat, 1.0, cross)))


def mean_iota(state: SpectralState, rt: SolverRuntime) -> Array:
    """Mean rotational transform over the half-mesh surfaces (axis excluded).

    ``mean(iotas[1:])``, i.e. the mean of the wout ``iotas`` profile.
    """
    iotas = _iotas_half(state, rt)
    return jnp.mean(iotas[1:])


def min_abs_iota(state: SpectralState, rt: SolverRuntime) -> Array:
    """Smallest ``|iota|`` over the half-mesh surfaces (axis excluded).

    The transform floor that matters for a stellarator is the profile
    minimum, not its average: a mean target is satisfiable while a shear
    reversal or a current-carried profile leaves an interior surface near
    zero transform.  The absolute value keeps the metric sign-free, since
    only the magnitude of the transform is physical here.  At an exact tie
    the derivative is one valid subgradient (:func:`_hard_max`).
    """
    iotas = _iotas_half(state, rt)
    return _hard_min(jnp.abs(iotas[1:]))


def max_abs_iota(state: SpectralState, rt: SolverRuntime) -> Array:
    """Largest ``|iota|`` over the half-mesh surfaces (axis excluded).

    A ceiling on it keeps the profile below a low-order rational, ``iota = 1``
    for pwO fields at three periods, whose resonance leaks fast ions.  At an
    exact tie the derivative is one valid subgradient (:func:`_hard_max`).
    """
    return _hard_max(jnp.abs(_iotas_half(state, rt)[1:]))


def soft_min_abs_iota(
    state: SpectralState, rt: SolverRuntime, *, tau: float = 0.02
) -> Array:
    """Smooth stand-in for :func:`min_abs_iota`.

    The hard minimum is differentiable except where two surfaces tie, which
    a least-squares step can sit on.  This variant weights the profile by
    ``softmax(-|iota| / tau)``, so it stays inside ``[min, max]`` and reduces
    to the minimum as ``tau -> 0``; ``tau`` carries the units of iota, so
    ``0.02`` resolves a minimum to a few percent.  The ``log-sum-exp`` softmin
    is deliberately avoided: it sits ``tau log(ns)`` *below* the true minimum,
    which turns a floor on a non-negative quantity into a negative number.
    """
    if not tau > 0.0:
        raise ValueError("tau must be positive")
    magnitude = jnp.abs(_iotas_half(state, rt)[1:])
    return jnp.sum(magnitude * jax.nn.softmax(-magnitude / tau))


def edge_jacobian_ratio(state: SpectralState, rt: SolverRuntime, *, cells: int = 3) -> Array:
    """Min/max Jacobian ratio over each of the outermost ``cells`` radial cells.

    A ratio near zero marks a cell pinched flat at one point. It passes on the
    optimizer's grid but changes sign when the boundary is re-solved on a finer
    one, so a floor of about 0.25 keeps the final solve well posed.

    On a stellarator-symmetric boundary the row extrema can tie between
    mirror points; the derivative is then one valid subgradient
    (:func:`_hard_max`), which differs from central differences along
    symmetry-breaking directions and agrees along symmetry-preserving ones.
    """
    tau = (_field_chain(state, rt)[1].tau * rt.setup.signgs)[-cells:].reshape(cells, -1)
    return _hard_min(tau, axis=1) / _hard_max(tau, axis=1)


def axis_excursion(state: SpectralState, rt: SolverRuntime) -> Array:
    """RMS size of the magnetic axis' nonaxisymmetric harmonics, in metres."""
    modes = rt.modes
    helical = (np.asarray(modes.m) == 0) & (np.asarray(modes.n) != 0)
    # The state stores modes with a sqrt(2) scaling that this undoes.
    return jnp.sqrt(2 * jnp.sum(state.R_cos[0, helical]**2 + state.Z_sin[0, helical]**2))


def edge_iota(state: SpectralState, rt: SolverRuntime) -> Array:
    """Rotational transform at the boundary (wout ``iotaf[-1]`` convention:
    linear extrapolation of the half mesh, ``1.5 iotas[-1] - 0.5 iotas[-2]``).

    Naming note: ``optimize.edge_iota`` and
    :func:`vmex.core.implicit.iota_edge` are the same physical scalar.
    The two agree for ``ncurr = 1`` (both reconstruct iota from the converged
    ``chips``); at ``ncurr = 0`` this wout-parity version extrapolates the
    prescribed half-mesh ``iotas`` while the implicit variant evaluates the
    prescribed full-mesh ``iotaf`` endpoint directly.  ``iota_edge`` is
    provided as an alias here (and ``edge_iota`` in ``implicit``) so either
    spelling works in either module.
    """
    iotas = _iotas_half(state, rt)
    return 1.5 * iotas[-1] - 0.5 * iotas[-2]


iota_edge = edge_iota   # naming-flip alias (see the edge_iota docstring)


# ---------------------------------------------------------------------------
# Magnetic-gradient scale length L_grad_B
# ---------------------------------------------------------------------------


def _lgradb_grid(
    *,
    xm: jnp.ndarray,
    xn: jnp.ndarray,
    xm_nyq: jnp.ndarray,
    xn_nyq: jnp.ndarray,
    rmnc: jnp.ndarray,
    zmns: jnp.ndarray,
    bsupumnc: jnp.ndarray,
    bsupvmnc: jnp.ndarray,
    ns: int,
    nfp: int,
    s_index: int = -1,
    ntheta: int = 24,
    nphi: int = 24,
) -> jnp.ndarray:
    """Pointwise ``L_grad_B`` on one half-mesh surface, from wout-convention tables.

    ``L_grad_B = |B| sqrt(2 / (grad B : grad B))`` with ``grad B : grad B``
    the squared Frobenius norm of the Cartesian field-gradient tensor.  Inputs
    are the wout-normalized coefficient tables: full-mesh ``rmnc/zmns`` on the
    main modes ``(xm, xn)`` and half-mesh ``bsupumnc/bsupvmnc`` on the Nyquist
    modes ``(xm_nyq, xn_nyq)`` (``xn`` conventions include the ``nfp``
    factor).  ``B^u``/``B^v`` are synthesized spectrally, the coordinate basis
    vectors and their derivatives spectrally from ``rmnc/zmns``, and radial
    derivatives use the native half/full-mesh finite differences (exact
    half-mesh derivative of the full-mesh ``R/Z``; central, one-sided at the
    edges. Differences of the half-mesh field).  Returns the
    ``(ntheta, nphi)`` array of ``L_grad_B`` values on a uniform
    ``(theta, phi)`` grid of the surface selected by ``s_index`` (indexing the
    ``ns``-long half-mesh arrays; default edge).  Pure jnp, shared by the
    wout-lane :func:`vmex.core.optimize.l_grad_b` and the traceable
    :func:`vmex.core.optimize.l_grad_b_state` (via
    :func:`_lgradb_state_tables`), which therefore agree to float round-off.
    Symmetric configurations only.  Public callers must reject ``lasym=True``
    rather than silently omitting the asymmetric Fourier partners.
    """
    ns = int(ns)
    j = max(1, min(int(s_index) % ns, ns - 1))
    hs = 1.0 / (ns - 1)

    theta = jnp.linspace(0.0, 2.0 * jnp.pi, int(ntheta), endpoint=False)
    phi = jnp.linspace(0.0, 2.0 * jnp.pi / int(nfp), int(nphi), endpoint=False)

    def tables(m, n):
        ang = (theta[:, None, None] * m[None, None, :]
               - phi[None, :, None] * n[None, None, :])
        return jnp.cos(ang), jnp.sin(ang)

    cosang, sinang = tables(xm, xn)

    def series(coeff, parity, second: bool = True):
        """Value + angular derivatives of a cos/sin(m theta - n phi) series."""
        base, alt = (cosang, sinang) if parity == "cos" else (sinang, cosang)
        s1 = -1.0 if parity == "cos" else 1.0
        val = jnp.einsum("m,tpm->tp", coeff, base)
        d_t = s1 * jnp.einsum("m,tpm,m->tp", coeff, alt, xm)
        d_p = -s1 * jnp.einsum("m,tpm,m->tp", coeff, alt, xn)
        if not second:
            return val, d_t, d_p, None, None, None
        d_tt = -jnp.einsum("m,tpm,m->tp", coeff, base, xm * xm)
        d_tp = jnp.einsum("m,tpm,m->tp", coeff, base, xm * xn)
        d_pp = -jnp.einsum("m,tpm,m->tp", coeff, base, xn * xn)
        return val, d_t, d_p, d_tt, d_tp, d_pp

    # Full-mesh R/Z -> half-mesh values + radial derivatives (exact on half mesh).
    R, Ru, Rv, Ruu, Ruv, Rvv = series(0.5 * (rmnc[j - 1] + rmnc[j]), "cos")
    Z, Zu, Zv, Zuu, Zuv, Zvv = series(0.5 * (zmns[j - 1] + zmns[j]), "sin")
    Rs, Rsu, Rsv, _, _, _ = series((rmnc[j] - rmnc[j - 1]) / hs, "cos", second=False)
    Zs, Zsu, Zsv, _, _, _ = series((zmns[j] - zmns[j - 1]) / hs, "sin", second=False)

    cphi, sphi = jnp.cos(phi)[None, :], jnp.sin(phi)[None, :]

    def cart(vR, vP, vZ):
        """Cylindrical (R, phi, Z) components -> Cartesian (x, y, z)."""
        return jnp.stack([vR * cphi - vP * sphi, vR * sphi + vP * cphi, vZ], axis=-1)

    zero = jnp.zeros_like(R)
    e_s, e_u, e_v = cart(Rs, zero, Zs), cart(Ru, zero, Zu), cart(Rv, R, Zv)
    # d(e_u)/du, d(e_u)/dv=d(e_v)/du, d(e_v)/dv, d(e_u)/ds, d(e_v)/ds
    deu_u = cart(Ruu, zero, Zuu)
    deu_v = cart(Ruv, Ru, Zuv)
    dev_v = cart(Rvv - R, 2.0 * Rv, Zvv)
    deu_s = cart(Rsu, zero, Zsu)
    dev_s = cart(Rsv, Rs, Zsv)

    # Half-mesh contravariant field (Nyquist modes) + radial derivative.
    cosn, sinn = tables(xm_nyq, xn_nyq)

    def nyq(coeff):
        return (jnp.einsum("m,tpm->tp", coeff, cosn),
                -jnp.einsum("m,tpm,m->tp", coeff, sinn, xm_nyq),
                jnp.einsum("m,tpm,m->tp", coeff, sinn, xn_nyq))

    bu, bu_t, bu_p = nyq(bsupumnc[j])
    bv, bv_t, bv_p = nyq(bsupvmnc[j])
    lo, hi = (j - 1, j + 1) if 1 < j < ns - 1 else ((j, j + 1) if j == 1 else (j - 1, j))
    span = hs * (hi - lo)
    bu_s, _, _ = nyq((bsupumnc[hi] - bsupumnc[lo]) / span)
    bv_s, _, _ = nyq((bsupvmnc[hi] - bsupvmnc[lo]) / span)

    B = bu[..., None] * e_u + bv[..., None] * e_v
    dB = jnp.stack([
        bu_s[..., None] * e_u + bv_s[..., None] * e_v
        + bu[..., None] * deu_s + bv[..., None] * dev_s,
        bu_t[..., None] * e_u + bv_t[..., None] * e_v
        + bu[..., None] * deu_u + bv[..., None] * deu_v,
        bu_p[..., None] * e_u + bv_p[..., None] * e_v
        + bu[..., None] * deu_v + bv[..., None] * dev_v,
    ], axis=-2)                                        # (t, p, coord, cart)

    basis = jnp.stack([e_s, e_u, e_v], axis=-2)
    g = jnp.einsum("...ic,...jc->...ij", basis, basis)
    ginv = jnp.linalg.inv(g)
    grad_sq = jnp.einsum("...ic,...ij,...jc->...", dB, ginv, dB)
    tiny = jnp.asarray(jnp.finfo(grad_sq.dtype).tiny, dtype=grad_sq.dtype)
    bmag = jnp.sqrt(jnp.maximum(jnp.sum(B * B, axis=-1), tiny))
    return bmag * jnp.sqrt(2.0 / jnp.maximum(grad_sq, tiny))


@functools.lru_cache(maxsize=None)
def _nyquist_trig(res: Resolution):
    """Nyquist-extended ``(trig, modes)`` of the wout engine for a resolution.

    ``mode_table(max(ntheta1/2, mpol-1) + 1, max(nzeta/2, ntor))`` and the
    trig tables built on it, as :func:`vmex.core.wout.wout_from_state` uses.
    """
    mnyq = max(res.ntheta1 // 2, res.mpol - 1)
    nnyq = max(res.nzeta // 2, res.ntor)
    return (trig_tables(dataclasses.replace(res, mpol=mnyq + 1, ntor=nnyq)),
            mode_table(mnyq + 1, nnyq))


@functools.lru_cache(maxsize=None)
def _nyquist_analysis_constants(res: Resolution):
    """Host-NumPy ``wrout.f`` Nyquist-analysis constants for a resolution.

    The wout engine analyzes the internal-grid fields on the Nyquist-extended
    trig tables (:func:`vmex.core.wout.wout_from_state`); this rebuilds
    the identical mode table and integration-weighted trig products.
    :func:`vmex.core.nyquist._wrout_theta_tables` /
    ``_wrout_zeta_tables`` / ``_wrout_dmult`` on
    ``mode_table(max(ntheta1/2, mpol-1) + 1, max(nzeta/2, ntor))``, as
    static NumPy constants so :func:`_wrout_cos_coeffs_state` can run the
    same analysis as traceable jnp einsums.  Cached per (hashable)
    :class:`~vmex.core.fourier.Resolution`.
    """
    from .nyquist import _wrout_dmult, _wrout_theta_tables, _wrout_zeta_tables

    trig_nyq, modes_nyq = _nyquist_trig(res)
    cosmui, sinmui = _wrout_theta_tables(trig_nyq)
    cosnv, sinnv = _wrout_zeta_tables(trig_nyq)
    m_idx = np.asarray(modes_nyq.m, dtype=int)
    n_idx = np.abs(np.asarray(modes_nyq.n, dtype=int))
    sgn = np.where(np.asarray(modes_nyq.n, dtype=int) < 0, -1.0, 1.0)
    dmult = _wrout_dmult(modes_nyq, trig_nyq)
    nt2 = int(trig_nyq.ntheta2)
    return modes_nyq, (cosmui, sinmui, cosnv, sinnv, m_idx, n_idx, sgn, dmult, nt2)


def _wrout_cos_coeffs_state(f: jnp.ndarray, consts) -> jnp.ndarray:
    """Traceable ``wrout.f`` Nyquist cosine analysis, shape ``(ns, mnmax_nyq)``.

    The jnp mirror of :func:`vmex.core.nyquist.wrout_cos_coeffs`
    (identical math, host-constant tables from
    :func:`_nyquist_analysis_constants`), so gradients flow through the
    analyzed internal-grid field ``f``.
    """
    cosmui, sinmui, cosnv, sinnv, m_idx, n_idx, sgn, dmult, nt2 = consts
    f = jnp.asarray(f)[:, :nt2, :]
    f_theta_cos = jnp.einsum("sik,im->smk", f, jnp.asarray(cosmui))
    f_theta_sin = jnp.einsum("sik,im->smk", f, jnp.asarray(sinmui))
    cos_zeta = jnp.einsum("smk,kn->smn", f_theta_cos, jnp.asarray(cosnv))
    sin_zeta = jnp.einsum("smk,kn->smn", f_theta_sin, jnp.asarray(sinnv))
    coeff = cos_zeta[:, m_idx, n_idx] + jnp.asarray(sgn)[None, :] * sin_zeta[:, m_idx, n_idx]
    return coeff * jnp.asarray(dmult)[None, :]


def _lgradb_state_tables(state: SpectralState, rt: SolverRuntime) -> dict:
    """Traceable wout-convention ``L_grad_B`` input tables from ``(state, rt)``.

    Rebuilds exactly the tables the wout engine feeds the wout-lane
    :func:`vmex.core.optimize.l_grad_b`, fully in jnp:

    - ``rmnc/zmns``: the m=1 constraint undone
      (:func:`~vmex.core.residuals.m1_constrained_to_physical`) and the
      internal ``mscale*nscale`` normalization multiplied back
      (``wout_from_state``'s ``mode_scale``);
    - ``bsupumnc/bsupvmnc``: the half-mesh contravariant field of
      :func:`_field_chain` pushed through the ``wrout.f`` Nyquist cosine
      analysis (:func:`_wrout_cos_coeffs_state`).  The (never-used) axis row
      is zeroed first so no axis-slot garbage can leak into reverse-mode AD.

    Returns the keyword dict for :func:`_lgradb_grid` (minus the sampling
    controls).  Symmetric configurations only (``lasym = False``).
    """
    setup = rt.setup
    if bool(setup.lasym):
        raise NotImplementedError(
            "l_grad_b_state supports lasym = False only")
    res = rt.resolution
    nfp = int(res.nfp)
    ns = int(np.shape(state.R_cos)[0])

    R_cos_p, Z_sin_p, _, _ = m1_constrained_to_physical(
        state.R_cos, state.Z_sin, state.R_sin, state.Z_cos,
        modes=rt.modes, lthreed=bool(setup.lthreed), lasym=bool(setup.lasym),
        lconm1=bool(setup.lconm1),
    )
    mode_scale = 1.0 / physical_to_internal_scale(rt.modes, rt.trig)
    rmnc = jnp.asarray(R_cos_p) * jnp.asarray(mode_scale)[None, :]
    zmns = jnp.asarray(Z_sin_p) * jnp.asarray(mode_scale)[None, :]

    _, _, _, fields, _ = _field_chain(state, rt)
    modes_nyq, consts = _nyquist_analysis_constants(res)
    bsupu = jnp.asarray(fields.bsupu).at[0].set(0.0)
    bsupv = jnp.asarray(fields.bsupv).at[0].set(0.0)
    bsupumnc = _wrout_cos_coeffs_state(bsupu, consts)
    bsupvmnc = _wrout_cos_coeffs_state(bsupv, consts)

    return dict(
        xm=jnp.asarray(np.asarray(rt.modes.m, dtype=float)),
        xn=jnp.asarray(np.asarray(rt.modes.n, dtype=float) * nfp),
        xm_nyq=jnp.asarray(np.asarray(modes_nyq.m, dtype=float)),
        xn_nyq=jnp.asarray(np.asarray(modes_nyq.n, dtype=float) * nfp),
        rmnc=rmnc, zmns=zmns, bsupumnc=bsupumnc, bsupvmnc=bsupvmnc,
        ns=ns, nfp=nfp,
    )


def wout_tables_from_state(state: SpectralState, rt: SolverRuntime) -> dict:
    """The wout Fourier tables of ``(state, rt)``, traceable (all in jnp).

    The differentiable counterpart of :func:`vmex.core.wout.wout_from_state`
    for the arrays a kinetic code (e.g. ESSOS ``Vmec.from_arrays``) reads, so
    gradients flow from the tables to the boundary through
    :func:`~vmex.core.implicit.solve_implicit`.  The Nyquist tables come from
    the same code as the wout (:func:`vmex.core.nyquist.symmetric_wout_tables`:
    ``bss.f`` ``bsubs`` with the ``wrout.f`` full-mesh average and edge
    extrapolation, the ``bcovar.f`` equilibrium reconstruction of ``bsubv``,
    the ``jxbforce.f`` band limit ``m <= mpol - 1``,
    ``|n| <= ntor`` on ``bsubu/bsubv``, the ``wrout.f`` Nyquist analysis), so
    every table equals the wout of the same state to round-off.

    Parameters
    ----------
    state : SpectralState
        Equilibrium state.  Stellarator-symmetric only: a ``lasym = True``
        runtime raises :class:`NotImplementedError` (the wout then also
        carries ``rmns``, ``zmnc``, ``bmns``, ... which are not built here).
    rt : SolverRuntime
        Runtime the state was solved with.

    Returns
    -------
    dict
        ``rmnc``, ``zmns`` on the ``(m, n)`` set and ``bmnc``, ``gmnc``,
        ``bsupumnc``, ``bsupvmnc``, ``bsubumnc``, ``bsubvmnc``, ``bsubsmns``
        on the Nyquist set, each ``(ns, mn)`` jnp arrays in wout units;
        ``xm``, ``xn``, ``xm_nyq``, ``xn_nyq`` (NumPy, ``xn`` including
        ``nfp``); and ``nfp``, ``ns``.  The Nyquist set is that of the
        runtime grid, which is the wout's except for a free-boundary
        ``ntor = 0`` run on a reduced toroidal grid, where the wout appends
        toroidal columns that are identically zero.
    """
    from .nyquist import symmetric_wout_tables
    from .setup import radial_grids

    if bool(rt.setup.lasym):
        raise NotImplementedError(
            "wout_tables_from_state supports lasym = False only; the "
            "asymmetric tables (rmns, zmnc, bmns, ...) are not built")
    out = _lgradb_state_tables(state, rt)
    geometry, jac, metrics, fields, _ = _field_chain(state, rt)
    res = rt.resolution
    trig_nyq, modes_nyq = _nyquist_trig(res)
    ns = int(np.shape(state.R_cos)[0])
    with jax.ensure_compile_time_eval():  # the wout's grid, concrete under jit
        s_full = np.asarray(radial_grids(ns).s_full, dtype=float)
    axis = (jnp.arange(ns) == 0)[:, None, None]

    def interior(f):  # the axis row never reaches a table; keep it out of AD
        return jnp.where(axis, 0.0, jnp.asarray(f))

    b2 = 2.0 * jnp.abs(fields.total_pressure - jnp.asarray(fields.pressure)[:, None, None])
    tables, _, _, _ = symmetric_wout_tables(
        geometry=geometry, jacobian=jac, sqrtg=interior(jac.sqrt_g),
        bmag=interior(jnp.sqrt(jnp.where(axis, 1.0, b2))),
        bsupu=interior(fields.bsupu), bsupv=interior(fields.bsupv),
        bsubu=interior(fields.bsubu), bsubv=interior(_equif_bsubv(geometry, jac, metrics, fields, rt)),
        trig=trig_nyq, s=s_full,
        nyq_modes=modes_nyq, mmax_force=max(int(res.mpol) - 1, 0),
        nmax_force=int(res.ntor))
    out.update(tables)
    nfp = float(res.nfp)
    out.update(xm=np.asarray(rt.modes.m, dtype=float), xn=np.asarray(rt.modes.n, dtype=float) * nfp,
               xm_nyq=np.asarray(modes_nyq.m, dtype=float), xn_nyq=np.asarray(modes_nyq.n, dtype=float) * nfp)
    return out
