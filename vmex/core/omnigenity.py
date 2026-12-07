"""Traceable omnigenity/QI objective.

A quasi-isodynamic (QI) omnigenity residual evaluated as a pure, traceable
function of a converged ``(SpectralState, SolverRuntime)`` pair, so it
composes with the implicit-gradient least-squares lane
(``vmex.core.optimize.least_squares(..., jac="implicit")``) exactly like
:class:`~vmex.core.optimize.QuasisymmetryRatioResidual` — no wout tables,
no host booz_xform round-trip.

Two pieces:

1. :func:`boozer_spectrum_state` — a *traceable* Boozer ``|B|`` transform.
   vmex owns only the equilibrium side: snapping requested surfaces to the
   half mesh and building wout-convention single-surface spectral tables
   from the live state (:func:`vmex.core.boozer_tables.boozer_input_tables`).
   The Boozer transform itself — generating potential, Boozer angles, and
   the angle-transform quadrature — executes in ``booz_xform_jax``'s
   jittable kernel (``booz_xform_jax.jax_api.booz_xform_jax_impl``) for
   symmetric and ``lasym`` states alike, so vmex carries no second
   implementation of the transform and the whole chain stays end-to-end
   differentiable.

2. :func:`omnigenity_residual` / :class:`QIResidual` — a smooth, lightweight
   surrogate for poloidally-closed-contour (``M = 0, N = 1``) omnigenity.
   It distills conditions used in the constructed-QI target of
   **Goodman et al., "Constructing precisely quasi-isodynamic magnetic
   fields", J. Plasma Phys. 89, 905890504 (2023), arXiv:2211.09829** into a
   level-set form: on each surface, ``|B|`` is sampled along
   Boozer field lines ``theta_B = alpha + iota * phi_B`` over one field
   period and the residual stacks, per surface,

   - **bounce-distance uniformity** (``well_weight``): for every trapping
     level ``B*``, the bounce distance ``delta(alpha, B*)`` between the two
     monotone branches of the magnetic well (smooth occupancy integrals of
     the running-maximum branch envelopes) minus its field-line average —
     the Cary–Shasharina omnigenity condition (Cary & Shasharina, PRL 78,
     674 (1997)) that Goodman's "shuffle" step enforces;
   - **extremum alignment** (``extremum_weight``): the per-field-line
     ``B_min``/``B_max`` minus their field-line averages — poloidal closure
     of the extremal ``|B|`` contours (Goodman's "align the maxima" step;
     also the flat-``B_max`` condition of Dudt et al., J. Plasma Phys. 90,
     905900120 (2024), arXiv:2305.08026);
   - **single-well monotonicity** (``squash_weight``): the pointwise distance
     between ``|B|`` and its monotone branch envelopes — Goodman's "squash"
     distance, penalizing side extrema (multiple wells per period).

   Each piece is an exact zero of an exactly QI field, every operation is
   smooth or piecewise-smooth (sigmoid occupancies, running maxima), and the
   full pipeline is jit/grad/jvp-transparent for the implicit lane.  The
   converse does not hold at finite sampling: this inexpensive surrogate can
   be driven low by a field that still has a large full squash-and-shuffle
   distance.  Use :class:`vmex.core.qi.ConstructedQIResidual` for production
   QI optimization and resolved reporting.

:func:`j_invariant_qi_maxj_residual_from_boozer` additionally provides the
constructed-well J-invariant QI/max-J surrogate, with a normalization kept
separate from the fixed-physical-pitch objectives.

Scope notes
-----------
- Symmetric and non-stellarator-symmetric (``lasym``) states are supported;
  the latter retain both cosine and sine Boozer ``|B|`` harmonics.
- Requested surfaces are snapped to the *nearest half-mesh surface* (the
  Boozer transform is a per-surface construction — same convention as
  :func:`vmex.core.qi.boozer_modes_from_wout`), not interpolated.
- The wout-engine analogue for cross-checks is
  :func:`vmex.core.qi.quasi_isodynamic_residual_from_wout`
  (host booz_xform_jax, finite-difference-only).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

import numpy as np

import jax
import jax.numpy as jnp

from .boozer_tables import boozer_input_tables, high_order_boozer_input_tables
from .solver import SolverRuntime, SpectralState
from .statephysics import _as_1d

__all__ = [
    "boozer_spectrum_high_order",
    "boozer_spectrum_state",
    "omnigenity_residual",
    "j_invariant_qi_maxj_residual_from_boozer",
    "QIResidual",
]

Array = Any


# ---------------------------------------------------------------------------
# Traceable Boozer |B| spectrum from a core state
# ---------------------------------------------------------------------------


def _nearest_half_mesh_rows(ns: int, surfaces) -> tuple[np.ndarray, np.ndarray]:
    """Return half-mesh coordinates and one-based nearest row indices.

    Exact midpoint ties select the lower-flux surface, matching booz_xform's
    ``s_in`` lookup independently of round-off in the two grid constructions.
    """
    s_half = (np.arange(ns - 1) + 0.5) / (ns - 1)
    requested = np.atleast_1d(
        np.asarray(list(np.ravel(surfaces)), dtype=float)
    )
    if requested.size == 0:
        raise ValueError("surfaces must be non-empty")
    rows = []
    for surface in requested:
        distance = np.abs(s_half - surface)
        tolerance = 8.0 * np.finfo(float).eps * max(1.0, abs(float(surface)))
        nearest = np.flatnonzero(distance <= distance.min() + tolerance)[0]
        rows.append(int(nearest) + 1)
    return s_half, np.asarray(rows, dtype=int)


def _refine_booz_grids(constants, grids, oversample, nfp):
    """booz_xform_jax constants/grids on an ``oversample``-times finer grid.

    ``prepare_booz_xform_constants`` pins the angle-transform quadrature at
    ``2*(2*mboz+1)`` by ``2*(2*nboz+1)`` points, but the transform reads the
    counts back off ``constants`` for its Fourier normalization, so an integer
    refinement of the flattened ``(theta, zeta)`` grid is a drop-in reduction
    of the ``cos(m theta_B - n zeta_B)`` aliasing.
    """
    factor = int(oversample)
    if factor == 1:
        return constants, grids
    ntheta = factor * int(constants.ntheta)
    nzeta = factor * int(constants.nzeta) if int(constants.nzeta) > 1 else 1
    nu2_b = ntheta // 2 + 1
    # booz_xform's stellarator-symmetric grid spans theta in [0, pi] only
    # (nu2_b rows, boundary rows half-weighted and the normalization read
    # from nu2_b); the asymmetric grid spans the full circle (ntheta rows).
    nu3_b = ntheta if bool(constants.asym) else nu2_b
    theta = 2.0 * np.pi * np.arange(nu3_b) / ntheta
    zeta = 2.0 * np.pi * np.arange(nzeta) / (nzeta * int(nfp))
    return (
        dataclasses.replace(constants, ntheta=ntheta, nzeta=nzeta,
                            nu2_b=nu2_b),
        dataclasses.replace(grids,
                            theta_grid=jnp.asarray(np.repeat(theta, nzeta)),
                            zeta_grid=jnp.asarray(np.tile(zeta, nu3_b))),
    )


_BOOZER_GEOMETRY = ("rmnc_b", "rmns_b", "zmnc_b", "zmns_b", "pmnc_b", "pmns_b",
                    "gmnc_b", "gmns_b")


def _boozer_kernel_state(state, rt, *, rows, s_half, mboz, nboz, oversample,
                         geometry=False):
    """State tables through booz_xform_jax's validated full transform.

    One code path for both parities: symmetric states pass only the cosine
    families (the kernel returns an all-zero ``bmns_b`` block), ``lasym``
    states add the independent sine families.
    """
    from booz_xform_jax.jax_api import (
        BoozerConfig,
        booz_xform_jax_impl,
        prepare_booz_xform_constants,
    )

    lasym = bool(rt.setup.lasym)
    # One traced pass over the rows: the field chain does not depend on the
    # row, so it is built once instead of once per surface.
    def row_tables(row):
        table = boozer_input_tables(state, rt, row)
        fields = {k: v for k, v in table.items() if k not in ("xm", "xn")}
        return fields, table["xm"], table["xn"]

    # xm, xn are static mode lists (identical for every row): out_axes=None.
    tables, xm, xn = jax.vmap(row_tables, out_axes=(0, None, None))(jnp.asarray(rows))
    stack = tables.__getitem__
    xm, xn = np.asarray(xm), np.asarray(xn)
    # An axisymmetric state (no toroidal input harmonics) has exactly no
    # n != 0 Boozer content -- the Boozer relabelling of an axisymmetric
    # field is axisymmetric -- so drop the toroidal band outright: tokamak
    # decks return no toroidal harmonics and skip the dead quadrature.
    if not np.any(xn):
        nboz = 0
    # booz_xform's convenience wrapper prepares shape constants with Python
    # integer conversions. Do that work at trace time, then call its fully
    # jittable kernel so the objectives remain differentiable under JVP.
    with jax.ensure_compile_time_eval():
        constants, grids = prepare_booz_xform_constants(
            nfp=int(rt.resolution.nfp), mboz=int(mboz), nboz=int(nboz),
            asym=lasym, xm=xm, xn=xn, xm_nyq=xm, xn_nyq=xn)
        constants, grids = _refine_booz_grids(
            constants, grids, oversample, rt.resolution.nfp)
        xm_b = np.asarray(grids.xm_b, dtype=float)
        xn_b = np.asarray(grids.xn_b, dtype=float)
    # Blocks of 8 surfaces bound memory by the block instead of the surface
    # count; with 8 or fewer surfaces this is the single unblocked batch.
    out = booz_xform_jax_impl(
        magnetic_only=not geometry,
        config=dataclasses.replace(BoozerConfig.from_env(
            mboz=int(mboz), nboz=int(nboz)), surface_chunk=8),
        rmnc=stack("rmnc"), zmns=stack("zmns"), lmns=stack("lmns"),
        bmnc=stack("bmnc"), bsubumnc=stack("bsubumnc"),
        bsubvmnc=stack("bsubvmnc"), iota=stack("iota"),
        xm=jnp.asarray(xm), xn=jnp.asarray(xn), xm_nyq=jnp.asarray(xm),
        xn_nyq=jnp.asarray(xn), constants=constants, grids=grids,
        **(dict(rmns=stack("rmns"), zmnc=stack("zmnc"), lmnc=stack("lmnc"),
                bmns=stack("bmns"), bsubumns=stack("bsubumns"),
                bsubvmns=stack("bsubvmns")) if lasym else {}),
    )
    setup = rt.setup
    extra = {key: out[key] for key in _BOOZER_GEOMETRY} if geometry else {}
    return extra | {
        "bmnc_b": out["bmnc_b"], "bmns_b": out["bmns_b"],
        "xm_b": xm_b, "xn_b": xn_b,
        "iota_b": stack("iota"), "G_b": stack("G"), "I_b": stack("I"),
        "nfp": int(rt.resolution.nfp),
        "s_b": jnp.asarray(s_half, dtype=jnp.asarray(setup.s_full).dtype)[rows - 1],
        "psi_b": jnp.asarray(setup.psi_half)[rows],
        "psi_edge": jnp.asarray(setup.psi_edge),
    }


def boozer_spectrum_high_order(
    state,
    *,
    surfaces,
    mboz: int = 16,
    nboz: int = 16,
    asym: bool = False,
    ntheta: int | None = None,
    nzeta: int | None = None,
) -> dict[str, Array]:
    """Boozer ``|B|`` spectrum of a continuous high-order state, traceable.

    The continuous-state counterpart of :func:`boozer_spectrum_state`.  Where
    that route reads the solver's discrete radial mesh and can only evaluate
    *half-mesh* surfaces, this one takes a
    :class:`~vmex.core.strong_force.HighOrderEquilibriumState` — the spline
    reconstruction produced by
    :func:`~vmex.core.strong_force.lift_high_order_state` or
    :func:`~vmex.core.strong_force.high_order_state_from_wout` — and evaluates
    *any* surface exactly, with no radial mesh, no interpolation, and no
    snapping.

    Per requested surface,
    :func:`~vmex.core.boozer_tables.high_order_boozer_input_tables` builds the
    wout-convention input tables at ``rho = sqrt(s)``: the geometry harmonics
    come straight from the spline coefficients, while ``|B|`` and the
    covariant field are Fourier-projected from the analytic field evaluator on
    a uniform ``(theta, zeta)`` grid.  ``booz_xform_jax``'s jittable kernel
    then performs the Boozer construction itself.  The whole chain is
    jit/grad-transparent — ``jax.grad`` through a returned ``bmnc_b`` entry
    back to the state's spline coefficients is exercised by the test suite.

    Parameters
    ----------
    state:
        Continuous reconstruction to transform.  Only its spectral tables,
        radial basis, ``m``/``n`` mode lists, ``nfp``, and ``phipf``/``chipf``
        are read.
    surfaces:
        Normalized toroidal flux values ``s = psi/psi_edge``, each in
        ``(0, 1]``; ``s = 0`` (the magnetic axis) and ``s > 1`` are rejected
        with :exc:`ValueError`.  Scalars are promoted to a one-element array.
        Values are used verbatim — unlike :func:`boozer_spectrum_state`, they
        are never snapped to a mesh.
    mboz, nboz:
        Poloidal and toroidal Boozer mode bounds.  They fix the output mode
        list ``(xm_b, xn_b)`` and, with it, booz_xform's angle-transform
        quadrature at ``2*(2*mboz+1)`` by ``2*(2*nboz+1)`` points.
    asym:
        Whether to run the transform's non-stellarator-symmetric branch.  The
        sine families are always handed to the kernel, but the kernel consumes
        them only when this is true; with the default ``False`` the returned
        ``bmns_b`` block is zero.  Set it for a state whose sine tables carry
        real content.
    ntheta, nzeta:
        Size of the uniform angular grid used to project ``|B|`` and the
        covariant field onto the Nyquist mode set — *not* the Boozer
        quadrature, which ``mboz``/``nboz`` set.  Both angles are in radians;
        ``theta`` spans ``[0, 2*pi)`` and ``zeta`` spans one field period.
        Defaults are ``max(12, 2*(max_m + 1))`` and ``max(8, 2*(max_n + 1))``
        from the state's own mode set; a grid too coarse to resolve that set
        raises.

    Returns
    -------
    A dict with ``bmnc_b`` and ``bmns_b`` of shape ``(nsurf, nmodes)`` in T,
    the mode lists ``xm_b``/``xn_b`` as ``numpy`` float arrays with ``xn_b``
    in physical units (already multiplied by ``nfp``), the per-surface
    ``iota_b``, the Boozer covariant coefficients ``G_b`` (``B_zeta``) and
    ``I_b`` (``B_theta``) in T m, the integer ``nfp``, and ``s_b`` — the
    requested ``surfaces`` themselves.  Note the difference from
    :func:`boozer_spectrum_state`: there is no ``psi_b``/``psi_edge`` here,
    and ``G_b``/``I_b`` are the transform's own ``bvco_b``/``buco_b`` rather
    than the input tables' values.

    ``bmnc_b``, ``bmns_b``, ``xm_b``, ``xn_b``, ``iota_b`` and ``nfp`` are
    exactly the inputs :func:`omnigenity_residual` expects.
    """

    from booz_xform_jax.jax_api import (
        booz_xform_jax_impl,
        prepare_booz_xform_constants,
    )

    surface_values = np.atleast_1d(np.asarray(surfaces, dtype=float))
    if np.any((surface_values <= 0.0) | (surface_values > 1.0)):
        raise ValueError("surfaces must satisfy 0 < s <= 1")
    from .strong_force import _carries_asymmetric_harmonics

    asym = bool(asym) or _carries_asymmetric_harmonics(state)
    tables = [
        high_order_boozer_input_tables(
            state,
            np.sqrt(surface),
            ntheta=ntheta,
            nzeta=nzeta,
        )
        for surface in surface_values
    ]
    first = tables[0]
    stack = lambda name: jnp.stack([table[name] for table in tables])  # noqa: E731
    constants, grids = prepare_booz_xform_constants(
        nfp=int(state.nfp),
        mboz=int(mboz),
        nboz=int(nboz),
        asym=asym,
        xm=first["xm"],
        xn=first["xn"],
        xm_nyq=first["xm_nyq"],
        xn_nyq=first["xn_nyq"],
    )
    out = booz_xform_jax_impl(
        magnetic_only=True,
        rmnc=stack("rmnc"),
        zmns=stack("zmns"),
        lmns=stack("lmns"),
        bmnc=stack("bmnc"),
        bsubumnc=stack("bsubumnc"),
        bsubvmnc=stack("bsubvmnc"),
        iota=stack("iota"),
        xm=jnp.asarray(first["xm"]),
        xn=jnp.asarray(first["xn"]),
        xm_nyq=jnp.asarray(first["xm_nyq"]),
        xn_nyq=jnp.asarray(first["xn_nyq"]),
        constants=constants,
        grids=grids,
        rmns=stack("rmns"),
        zmnc=stack("zmnc"),
        lmnc=stack("lmnc"),
        bmns=stack("bmns"),
        bsubumns=stack("bsubumns"),
        bsubvmns=stack("bsubvmns"),
    )
    return {
        "bmnc_b": out["bmnc_b"],
        "bmns_b": out["bmns_b"],
        "xm_b": np.asarray(grids.xm_b, dtype=float),
        "xn_b": np.asarray(grids.xn_b, dtype=float),
        "iota_b": stack("iota"),
        "G_b": out["bvco_b"],
        "I_b": out["buco_b"],
        "nfp": int(state.nfp),
        "s_b": jnp.asarray(surface_values),
    }


def boozer_spectrum_state(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    surfaces,
    mboz: int = 16,
    nboz: int = 16,
    oversample: int = 2,
    geometry: bool = False,
) -> dict[str, Array]:
    """Boozer ``|B|`` spectrum of selected surfaces, fully traceable.

    The jnp analogue of :func:`vmex.core.qi.boozer_modes_from_wout`
    evaluated without a wout file: vmex snaps the requested surfaces and
    builds the wout-convention single-surface spectral tables from the
    solver's internal state (:func:`vmex.core.boozer_tables
    .boozer_input_tables`), then ``booz_xform_jax``'s jittable kernel runs
    the Boozer construction itself — generating potential, Boozer angles,
    and the angle-transform quadrature — for symmetric and ``lasym`` states
    through the same code path.

    ``surfaces`` are normalized-flux values snapped to the nearest half-mesh
    surfaces (one Boozer construction per requested value, duplicates kept so
    outputs align with ``surfaces``).  ``oversample`` refines booz_xform's
    pinned ``(theta, zeta)`` quadrature grid by an integer factor before the
    angle transform, reducing the aliasing of ``cos(m theta_B - n zeta_B)``
    products.

    Returns ``{bmnc_b (nsurf, nmodes), bmns_b, xm_b, xn_b (physical),
    iota_b, G_b, I_b, nfp, s_b, psi_b, psi_edge}``; ``bmns_b`` is the
    all-zero cosine partner for symmetric states, and ``psi_b``/``psi_edge``
    are the signed toroidal flux divided by ``2*pi``.
    ``bmnc_b/xm_b/xn_b/iota_b/G_b/I_b/nfp`` are the inputs of
    :func:`omnigenity_residual` and of
    :func:`vmex.core.qi.quasi_isodynamic_residual`.

    ``geometry=True`` also returns the geometry of the same transform in
    booz_xform's ``boozmn`` names: ``rmnc_b``, ``rmns_b``, ``zmnc_b``,
    ``zmns_b``, ``pmnc_b``, ``pmns_b`` (``phi - zeta_B``) and the Jacobian
    ``gmnc_b``, ``gmns_b``. Downstream codes call this instead of stacking
    :func:`~vmex.core.boozer_tables.boozer_input_tables` themselves.
    """
    setup = rt.setup
    if int(oversample) < 1:
        raise ValueError("oversample must be >= 1")
    s = jnp.asarray(setup.s_full)
    ns = int(s.shape[0])
    if ns < 3:
        raise ValueError(f"boozer_spectrum_state needs ns >= 3, got ns = {ns}")

    # -- surface selection: nearest half-mesh rows (static, shape-only) -----
    s_half_np, rows = _nearest_half_mesh_rows(ns, surfaces)
    return _boozer_kernel_state(
        state, rt, rows=rows, s_half=s_half_np, mboz=mboz, nboz=nboz,
        oversample=oversample, geometry=geometry)


# ---------------------------------------------------------------------------
# Omnigenity residual on Boozer |B| harmonics
# ---------------------------------------------------------------------------


def omnigenity_residual(
    *,
    bmnc_b,
    bmns_b=None,
    xm_b,
    xn_b,
    iota_b,
    nfp: int,
    weights: Iterable[float] | None = None,
    nphi: int = 97,
    nalpha: int = 25,
    n_levels: int = 16,
    softness: float = 2.0e-2,
    well_weight: float = 1.0,
    extremum_weight: float = 1.0,
    squash_weight: float = 1.0,
) -> dict[str, Array]:
    """Smooth constructed-QI-target omnigenity residual (module docstring).

    ``|B|`` is synthesized from Boozer harmonics along field lines
    ``theta_B = alpha + iota * phi_B`` on ``nalpha`` labels over one field
    period (``nphi`` periodic points), normalized per surface to ``[0, 1]``
    by the surface extrema.  Each field line is split at its minimum into
    two monotone branch envelopes (periodic running maxima); the residual
    stacks the three Goodman-construction distances:

    - ``well``: bounce distance ``delta(alpha, B*) = d_left + d_right``
      (sigmoid occupancy integrals of the branch envelopes at ``n_levels``
      trapping levels, in field-period fraction units) minus its
      ``alpha``-average — Cary–Shasharina bounce-distance omnigenity;
    - ``extremum``: per-line min/max of ``|B|`` minus their
      ``alpha``-averages — poloidally closed extremal contours;
    - ``squash``: pointwise ``envelope - |B|`` monotonicity defect —
      one magnetic well per field period.

    All three vanish on an exactly QI field.

    Parameters
    ----------
    bmnc_b:
        Cosine Boozer ``|B|`` harmonics in T, shape ``(nsurf, nmodes)``,
        indexed by the ``(m, n)`` pairs of ``xm_b``/``xn_b``.  Promoted to
        float64.
    bmns_b:
        The sine partner, same shape.  ``None`` (the default) means a
        stellarator-symmetric field and is treated as zeros.
    xm_b, xn_b:
        Boozer poloidal and toroidal mode numbers, shape ``(nmodes,)``.
        ``xn_b`` is in physical units — already multiplied by ``nfp``, as
        :func:`boozer_spectrum_state` and
        :func:`boozer_spectrum_high_order` return it.
    iota_b:
        Rotational transform on each surface, shape ``(nsurf,)``,
        dimensionless.  It sets the field-line slope
        ``theta_B = alpha + iota * phi_B``.
    nfp:
        Number of field periods; fixes the sampled ``phi_B`` interval to one
        period, ``[0, 2*pi/nfp)``.
    weights:
        One weight per surface, length ``nsurf``.  Its square root multiplies
        every residual entry of that surface, so a weight enters the objective
        linearly.  Default: all ones.
    nphi:
        Periodic samples of ``phi_B`` across the field period (radians), at
        least 8.
    nalpha:
        Field-line labels ``alpha``, uniform on ``[0, 2*pi)`` (radians), at
        least 2.  The residual's field-line averages are means over this axis.
    n_levels:
        Trapping levels ``B*`` at which the bounce distance is measured,
        placed strictly inside the normalized ``[0, 1]`` range, at least 2.
    softness:
        Width of the sigmoid that replaces the sharp ``|B| < B*`` occupancy,
        in *normalized* ``|B|`` units (each surface is rescaled to ``[0, 1]``
        by its own extrema, so this is a fraction of the surface's ``|B|``
        span).  Floored at machine epsilon.
    well_weight, extremum_weight, squash_weight:
        Multipliers on the three residual blocks.  Setting one to zero keeps
        the block's entries in the vector but zeroes them.

    Returns
    -------
    A dict whose ``residuals1d`` is the flat least-squares vector (the three
    blocks concatenated, each divided by the square root of its own entry
    count so the blocks stay comparable) and whose ``total`` is
    ``sum(residuals1d**2)``.  The remaining keys are diagnostics on the
    sampling grid: ``bhat`` ``(nsurf, nalpha, nphi)``, the normalized ``|B|``;
    ``delta`` ``(nsurf, nalpha, n_levels)``, the bounce distance in
    field-period fractions; ``line_min``/``line_max`` ``(nsurf, nalpha)``;
    and the grids ``levels`` ``(n_levels,)``, ``phi`` ``(nphi,)``,
    ``alpha`` ``(nalpha,)``.
    """
    bmnc_b = jnp.asarray(bmnc_b, dtype=jnp.float64)
    bmns_b = (jnp.zeros_like(bmnc_b) if bmns_b is None
              else jnp.asarray(bmns_b, dtype=bmnc_b.dtype))
    xm_b = jnp.asarray(np.asarray(xm_b, dtype=float))
    xn_b = jnp.asarray(np.asarray(xn_b, dtype=float))
    iota_b = jnp.atleast_1d(jnp.asarray(iota_b, dtype=jnp.float64))
    if bmnc_b.ndim != 2:
        raise ValueError(f"bmnc_b must have shape (nsurf, nmodes), got {bmnc_b.shape}")
    if bmns_b.shape != bmnc_b.shape:
        raise ValueError("bmns_b must have the same shape as bmnc_b")
    if nphi < 8 or nalpha < 2 or n_levels < 2:
        raise ValueError("omnigenity residual needs nphi >= 8, nalpha >= 2, n_levels >= 2")
    nsurf = int(bmnc_b.shape[0])
    dtype = bmnc_b.dtype
    w_arr = jnp.ones((nsurf,), dtype=dtype) if weights is None else _as_1d(weights)
    if int(w_arr.shape[0]) != nsurf:
        raise ValueError("weights must have the same length as surfaces")
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    eps = jnp.maximum(jnp.asarray(float(softness), dtype=dtype),
                      jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype))

    # -- |B| along field lines over one field period (periodic phi grid) -----
    period = 2.0 * np.pi / float(nfp)
    phi = jnp.asarray(period * np.arange(nphi) / nphi, dtype=dtype)
    alpha = jnp.asarray(2.0 * np.pi * np.arange(nalpha) / nalpha, dtype=dtype)
    theta = alpha[None, :, None] + iota_b[:, None, None] * phi[None, None, :]
    angle = (theta[..., None] * xm_b - phi[None, None, :, None] * xn_b)
    b = (jnp.einsum("sapm,sm->sap", jnp.cos(angle), bmnc_b)
         + jnp.einsum("sapm,sm->sap", jnp.sin(angle), bmns_b))

    bmin = jnp.min(b, axis=(1, 2), keepdims=True)
    bmax = jnp.max(b, axis=(1, 2), keepdims=True)
    bhat = (b - bmin) / jnp.maximum(bmax - bmin, tiny)

    # -- monotone branch envelopes about the per-line minimum ----------------
    imin = jnp.argmin(bhat, axis=-1)                          # (nsurf, nalpha)
    nk = nphi // 2 + 1
    offs = jnp.arange(nk, dtype=jnp.int32)
    idx_l = jnp.mod(imin[:, :, None] - offs[None, None, :], nphi)
    idx_r = jnp.mod(imin[:, :, None] + offs[None, None, :], nphi)
    raw_l = jnp.take_along_axis(bhat, idx_l, axis=-1)         # (nsurf, nalpha, nk)
    raw_r = jnp.take_along_axis(bhat, idx_r, axis=-1)
    env_l = jax.lax.cummax(raw_l, axis=raw_l.ndim - 1)
    env_r = jax.lax.cummax(raw_r, axis=raw_r.ndim - 1)

    sqrt_w = jnp.sqrt(w_arr)[:, None, None]
    pieces: list[jnp.ndarray] = []

    # -- bounce-distance uniformity (Cary-Shasharina / Goodman "shuffle") ----
    levels = jnp.linspace(0.0, 1.0, int(n_levels) + 2, dtype=dtype)[1:-1]
    occ_l = jax.nn.sigmoid((levels[None, None, None, :] - env_l[..., None]) / eps)
    occ_r = jax.nn.sigmoid((levels[None, None, None, :] - env_r[..., None]) / eps)
    delta = (jnp.sum(occ_l, axis=2) + jnp.sum(occ_r, axis=2)) / float(nphi)
    well_res = (delta - jnp.mean(delta, axis=1, keepdims=True)) * sqrt_w * float(well_weight)
    pieces.append(jnp.ravel(well_res) / np.sqrt(float(nalpha * n_levels)))

    # -- extremum alignment (poloidally closed B_min / B_max contours) -------
    line_min = env_l[..., 0]                                  # = bhat at the minimum
    line_max = jnp.maximum(env_l[..., -1], env_r[..., -1])
    ext = jnp.stack([line_min, line_max], axis=-1)            # (nsurf, nalpha, 2)
    ext_res = (ext - jnp.mean(ext, axis=1, keepdims=True)) * sqrt_w * float(extremum_weight)
    pieces.append(jnp.ravel(ext_res) / np.sqrt(float(2 * nalpha)))

    # -- single-well monotonicity (Goodman "squash" distance) ----------------
    squash = jnp.concatenate([env_l - raw_l, (env_r - raw_r)[..., 1:]], axis=-1)
    squash_res = squash * sqrt_w * float(squash_weight)
    pieces.append(jnp.ravel(squash_res) / np.sqrt(float(nalpha * (2 * nk - 1))))

    residuals1d = jnp.concatenate(pieces)
    return {
        "residuals1d": residuals1d,
        "total": jnp.sum(residuals1d * residuals1d),
        "bhat": bhat,
        "delta": delta,
        "line_min": line_min,
        "line_max": line_max,
        "levels": levels,
        "phi": phi,
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Constructed-well J-invariant QI / max-J surrogate
# ---------------------------------------------------------------------------


def _soft_argmin(values, beta=50.0):
    """Differentiable index of the minimum of a 1-D array."""
    weights = jax.nn.softmax(-beta * values)
    return jnp.sum(jnp.arange(values.shape[0], dtype=values.dtype) * weights)


def _cummin(values):
    return jax.lax.associative_scan(jnp.minimum, values)


def _signed_sqrt(values, eps=1.0e-9):
    """``sign(x) sqrt(|x|)`` with a finite slope at zero."""
    return values / jnp.sqrt(jnp.sqrt(values * values + eps * eps) + eps)


def _positive_sqrt(values, eps=1.0e-10):
    """``sqrt(max(x, 0))`` with a finite slope at zero."""
    return jnp.sqrt(jnp.maximum(values, 0.0) + eps) - jnp.sqrt(eps)


def _clipped_sqrt(values):
    """Square root that is zero, with a zero derivative, where ``values <= 0``."""
    inactive = values <= 0.0
    return jnp.where(inactive, 0.0, jnp.sqrt(jnp.where(inactive, 1.0, values)))


def _smooth_abs_power(values, exponent, eps=1.0e-12):
    """``|x|**p`` with a finite derivative at zero."""
    return jnp.power(values * values + eps * eps, 0.5 * exponent)


def _periodic_angle_distance(a, b):
    """Shortest distance between two angles on the circle of length ``2 pi``."""
    delta = jnp.abs(a - b)
    return jnp.minimum(delta, 2.0 * jnp.pi - delta)


def _squash_branch(b_line, mask, indices, side):
    """Peak height and monotone (squashed) profile of one side of the well.

    The branch is flattened beyond its soft-selected peak and then replaced by
    its running minimum taken away from the well bottom (``side = -1`` for the
    left branch, ``+1`` for the right one).
    """
    weights = jax.nn.softmax(120.0 * (b_line - 10.0 * (1.0 - mask)))
    peak_value = jnp.sum(weights * b_line)
    peak_index = jnp.sum(weights * indices)
    flat = jax.nn.sigmoid(35.0 * side * (indices - peak_index))
    base = flat * peak_value + (1.0 - flat) * b_line
    squashed = _cummin(base) if side < 0 else jnp.flip(_cummin(jnp.flip(base)))
    return peak_value, squashed


def _smooth_goodman_well(b_line, phi):
    """Smooth squash-and-stretch surrogate of the Goodman constructed QI well.

    ``b_line`` is ``|B|`` along one field line normalized to ``[0, 1]``.
    """
    indices = jnp.arange(b_line.shape[0], dtype=b_line.dtype)
    i_min = _soft_argmin(b_line)
    mask_l = jax.nn.sigmoid(10.0 * (i_min - indices))
    mask_r = 1.0 - mask_l
    _, left = _squash_branch(b_line, mask_l, indices, -1)
    peak_r, right = _squash_branch(b_line, mask_r, indices, +1)

    b_min = jnp.interp(i_min, indices, b_line)
    phi_mid = jnp.interp(i_min, indices, phi)
    x_l = (phi - phi[0]) / (phi_mid - phi[0] + 1.0e-10)
    x_r = (phi - phi_mid) / (phi[-1] - phi_mid + 1.0e-10)
    shape_l = (jnp.cos(2.0 * jnp.pi * x_l) + 1.0) / 2.0
    shape_r = (jnp.cos(2.0 * jnp.pi * x_r) + 1.0) / 2.0
    stretch_l = jnp.where(x_l < 0.5, (1.0 - left) * shape_l**50.0, -b_min * shape_l**15.0)
    stretch_r = jnp.where(x_r < 0.5, -b_min * shape_r**15.0, (1.0 - peak_r) * shape_r**50.0)
    out = jnp.clip(mask_l * (left + stretch_l) + mask_r * (right + stretch_r), 0.0, 1.0)

    # Pin both field-period ends to the maximum.
    x = (phi - phi[0]) / (phi[-1] - phi[0] + 1.0e-10)
    end_l = jax.nn.sigmoid(120.0 * (0.015 - x))
    end_r = jax.nn.sigmoid(120.0 * (x - 0.985))
    ends = end_l + end_r - end_l * end_r
    return (1.0 - ends) * out + ends


def _branch_crossings(phi, b_line, level):
    """Smooth ``phi`` of the two ``B(phi) = level`` crossings around the well."""
    indices = jnp.arange(b_line.shape[0], dtype=b_line.dtype)
    i_min = _soft_argmin(b_line)
    mask_l = jax.nn.sigmoid(10.0 * (i_min - indices))
    scale = jnp.maximum(5.0e-3 * jnp.max(jnp.abs(b_line)), 1.0e-6)

    def invert(phi_b, b_b, mask):
        db = b_b[1:] - b_b[:-1]
        lo, hi = jnp.minimum(b_b[1:], b_b[:-1]), jnp.maximum(b_b[1:], b_b[:-1])
        # B rises away from the minimum on both oriented branches.
        valid = (mask[:-1] * mask[1:] * jax.nn.sigmoid(60.0 * db / scale)
                 * jax.nn.sigmoid(40.0 * (level - lo) / scale)
                 * jax.nn.sigmoid(40.0 * (hi - level) / scale)
                 * jnp.tanh(jnp.abs(db) / scale) ** 2 + 1.0e-14)
        t = jnp.clip((level - b_b[:-1]) / (db + 1.0e-12), 0.0, 1.0)
        return jnp.sum(valid * (phi_b[:-1] + t * (phi_b[1:] - phi_b[:-1]))) / jnp.sum(valid)

    phi_min = jnp.interp(i_min, indices, phi)
    phi_lo = invert(jnp.flip(phi), jnp.flip(b_line), jnp.flip(mask_l))
    phi_hi = invert(phi, b_line, 1.0 - mask_l)
    # Collapse onto the well bottom at level 0 and onto the period ends at level 1.
    low = jax.nn.sigmoid(250.0 * (0.01 - level))
    high = jax.nn.sigmoid(250.0 * (level - 0.99))
    phi_lo = (1.0 - high) * ((1.0 - low) * phi_lo + low * phi_min) + high * phi[0]
    phi_hi = (1.0 - high) * ((1.0 - low) * phi_hi + low * phi_min) + high * phi[-1]
    return phi_lo, phi_hi


def _compute_j_pair(phi, b_input, b_target, levels, gi, *, nphi_int=128):
    """Return ``(J_input, J_constructed)`` at the bounce ``levels`` ``|B| = B_j``."""
    b_min, b_max = jnp.min(b_target), jnp.max(b_target)
    scale = jnp.maximum(b_max - b_min, 1.0e-12)
    p1, p2 = jax.vmap(
        lambda level: _branch_crossings(phi, (b_target - b_min) / scale, level)
    )((levels - b_min) / scale)

    t = jnp.linspace(0.0, 1.0, int(nphi_int), dtype=b_target.dtype)
    grid = p1[:, None] + t[None, :] * (p2 - p1)[:, None]
    b_in = jnp.maximum(jnp.interp(grid, phi, b_input), 1.0e-9)
    b_con = jnp.interp(grid, phi, b_target)
    level = jnp.maximum(levels[:, None], 1.0e-9)
    jacobian = gi / b_in
    j_in = jnp.trapezoid(_signed_sqrt(1.0 - b_in / level) * jacobian, x=grid, axis=1)
    j_con = jnp.trapezoid(_positive_sqrt(1.0 - b_con / level) * jacobian, x=grid, axis=1)
    return j_in, j_con


def _boozer_field_lines(bmnc_b, xm_b, xn_b, iota_b, nfp, nphi, nalpha):
    """``|B|`` on ``(surface, alpha, phi)`` over one field period, and ``phi``, ``alpha``."""
    xm_b, xn_b = jnp.asarray(xm_b, dtype=float), jnp.asarray(xn_b, dtype=float)
    phi = jnp.linspace(0.0, 2.0 * jnp.pi / nfp, nphi, dtype=bmnc_b.dtype)
    alpha = jnp.linspace(0.0, 2.0 * jnp.pi, nalpha, endpoint=False, dtype=bmnc_b.dtype)
    theta = alpha[None, :, None] + iota_b[:, None, None] * phi[None, None, :]
    angle = theta[..., None] * xm_b - phi[None, None, :, None] * xn_b
    return phi, alpha, jnp.einsum("sapm,sm->sap", jnp.cos(angle), bmnc_b)


def j_invariant_qi_maxj_residual_from_boozer(
    *,
    bmnc_b,
    xm_b,
    xn_b,
    iota_b,
    gi_b,
    s_b,
    nfp: int,
    weights: Iterable[float] | None = None,
    nphi: int = 101,
    nalpha: int = 51,
    n_bounce: int = 66,
    p_j: float = 1.0,
    p_lambda: float = 1.0,
    nphi_int: int = 128,
    target_maxj: float = -0.06,
    qi_weight: float = 1.0,
    maxj_weight: float = 1.0,
    include_qi: bool = True,
    include_maxj: bool = True,
    maxj_pairing: str = "same_alpha",
    maxj_sigma_alpha: float | None = None,
) -> dict[str, Array]:
    """QI and max-J residual blocks from Boozer spectra, via constructed-well J.

    On every field line of every surface the bounce integral ``J(B_j)`` of the
    field is compared with that of its constructed QI well (a smooth Goodman
    squash-and-stretch of the same line).  The QI block measures the spread of
    ``J**p_j`` across field lines; the max-J block penalizes
    ``(J_hi - J_lo) / (ds * mean J) > target_maxj`` between adjacent surfaces,
    pairing field lines by ``maxj_pairing`` (``"same_alpha"``, ``"all_to_all"``
    or ``"soft_local"``).  Both blocks are exactly zero, with zero derivatives,
    when inactive.  The QI block raises signed input integrals to ``p_j``; use
    a nonnegative integer exponent if an input integral can be negative.

    Returns ``residuals1d`` (the weighted blocks), ``total`` (their squared
    norm) and per-surface diagnostics.
    """
    bmnc_b = jnp.asarray(bmnc_b, dtype=jnp.float64)
    iota_b = jnp.atleast_1d(jnp.asarray(iota_b, dtype=jnp.float64))
    gi_b = jnp.asarray(gi_b, dtype=jnp.float64)
    s_b = jnp.asarray(s_b, dtype=jnp.float64)
    nsurf = int(bmnc_b.shape[0])
    if nsurf == 0:
        raise ValueError("Boozer surfaces must be non-empty")
    if int(nphi) < 8 or int(nalpha) < 2 or int(n_bounce) < 2:
        raise ValueError("constructed-well J residual needs nphi >= 8, nalpha >= 2, n_bounce >= 2")
    if maxj_pairing not in {"all_to_all", "same_alpha", "soft_local"}:
        raise ValueError("maxj_pairing must be 'all_to_all', 'same_alpha', or 'soft_local'")
    if not (include_qi or include_maxj):
        raise ValueError("At least one of include_qi/include_maxj must be True.")
    w_arr = jnp.ones((nsurf,), dtype=jnp.float64) if weights is None else _as_1d(weights)
    if int(w_arr.shape[0]) != nsurf:
        raise ValueError("weights must have the same length as the Boozer surfaces")

    phi, alpha, b_lines = _boozer_field_lines(
        bmnc_b, xm_b, xn_b, iota_b, float(nfp), int(nphi), int(nalpha))
    levels = (jnp.arange(int(n_bounce), dtype=jnp.float64) / (int(n_bounce) - 1)) ** float(p_lambda)

    def j_pair(b_line, gi):
        b_min = jnp.min(b_line)
        scale = jnp.maximum(jnp.max(b_line) - b_min, 1.0e-10)
        well = _smooth_goodman_well((b_line - b_min) / scale, phi)
        return _compute_j_pair(phi, b_line, well * scale + b_min, levels * scale + b_min, gi,
                               nphi_int=int(nphi_int))

    ji, jc = jax.vmap(lambda b_surf, gi: jax.vmap(lambda b: j_pair(b, gi))(b_surf))(b_lines, gi_b)
    out = {"phi": phi, "alpha": alpha, "surfaces": s_b, "ji": ji, "jc": jc}
    blocks = []

    if include_qi:
        ji_p, jc_p = jnp.power(ji, float(p_j)), jnp.power(jc, float(p_j))
        sum_i, sum_c = jnp.sum(ji_p, axis=1), jnp.sum(jc_p, axis=1)
        pair_sum = (nalpha * (jnp.sum(ji_p**2, axis=1) + jnp.sum(jc_p**2, axis=1))
                    - 2.0 * sum_i * sum_c)
        mean_sq = (jnp.sum(sum_i + sum_c, axis=1) / (2.0 * n_bounce)) ** 2 + 1.0e-10
        qi_surface = _clipped_sqrt(jnp.sum(pair_sum, axis=1) / mean_sq)
        qi_block = float(qi_weight) * jnp.sqrt(w_arr) * qi_surface
        blocks.append(qi_block)
        out.update(qi_surface=qi_surface, qi_objective=jnp.sum(qi_block**2), ji_pow=ji_p, jc_pow=jc_p)
    else:
        out.update(qi_surface=jnp.zeros(nsurf), qi_objective=jnp.zeros(()), ji_pow=jnp.zeros(ji.shape),
                   jc_pow=jnp.zeros(jc.shape))

    npair = max(nsurf - 1, 0)
    if include_maxj and nsurf >= 2:
        jc_m = _smooth_abs_power(jc, float(p_j))
        ds = s_b[1:] - s_b[:-1]
        ds = jnp.where(jnp.abs(ds) > 0.0, ds, 1.0e-10)
        sigma = max(float(2.0 * np.pi / nalpha if maxj_sigma_alpha is None else maxj_sigma_alpha), 1.0e-8)
        if maxj_pairing == "all_to_all":
            pair_w = jnp.ones((nalpha, nalpha)) / nalpha
        elif maxj_pairing == "same_alpha":
            pair_w = jnp.eye(nalpha)
        else:
            dist = _periodic_angle_distance(alpha[:, None], alpha[None, :])
            pair_w = jax.nn.softmax(-(dist * dist) / (2.0 * sigma * sigma), axis=1)

        def pair_slope(hi, lo, step):
            """Slope of J between adjacent surfaces and its violation of the target."""
            if maxj_pairing == "soft_local":
                hi_p, lo_p = hi[:, :, None], jnp.swapaxes(lo, 0, 1)[None, :, :]
                slope = (hi_p - lo_p) / (step * (0.5 * (hi_p + lo_p) + 1.0e-10))
                over = jnp.maximum(0.0, slope - float(target_maxj))
                return (jnp.einsum("abl,al->ab", slope, pair_w),
                        _clipped_sqrt(jnp.einsum("abl,al->ab", over * over, pair_w)))
            lo_m = pair_w @ lo
            slope = (hi - lo_m) / (step * (0.5 * (hi + lo_m) + 1.0e-10))
            return slope, jnp.maximum(0.0, slope - float(target_maxj))

        slope, violation = jax.vmap(pair_slope)(jc_m[1:, :, 1:], jc_m[:-1, :, 1:], ds)
        maxj_surface = _clipped_sqrt(jnp.sum(violation**2, axis=(1, 2)))
        maxj_block = float(maxj_weight) * jnp.sqrt(0.5 * (w_arr[:-1] + w_arr[1:])) * maxj_surface
        blocks.append(maxj_block)
        out.update(maxj_surface=maxj_surface, maxj_objective=jnp.sum(maxj_block**2),
                   jc_pow_maxj=jc_m, maxj_slope=slope, maxj_pair_weights=pair_w)
    else:
        if include_maxj:
            blocks.append(jnp.zeros(0))
        out.update(maxj_surface=jnp.zeros(npair), maxj_objective=jnp.zeros(()), jc_pow_maxj=jnp.zeros(jc.shape),
                   maxj_slope=jnp.zeros((npair, 0, 0)), maxj_pair_weights=jnp.zeros((0, 0)))

    residuals = jnp.concatenate(blocks)
    out["residual_block_sizes"] = jnp.asarray([b.size for b in blocks], dtype=jnp.int32)
    return {"residuals1d": residuals, "total": jnp.sum(residuals**2), **out}


# ---------------------------------------------------------------------------
# Objective-term wrapper (QuasisymmetryRatioResidual-style interface)
# ---------------------------------------------------------------------------


class _ResidualTerm:
    """Least-squares objective-term contract shared by the residual classes.

    A subclass defines ``compute_state(state, rt)`` returning a dict with
    ``"residuals1d"`` and ``"total"``, or overrides :meth:`residuals_state`
    and :meth:`total_state`.  Boozer-spectrum terms set ``surfaces``,
    ``mboz``, ``nboz`` and ``oversample`` and transform with ``_boozer``.
    Used by :class:`QIResidual`, the maximum-J terms and ``GammaC``.
    """

    def _boozer(self, state, rt):
        return boozer_spectrum_state(state, rt, surfaces=self.surfaces, mboz=self.mboz,
                                     nboz=self.nboz, oversample=self.oversample)

    def residuals_state(self, state, rt):
        """Return the 1-D residual rows of ``compute_state``."""
        return self.compute_state(state, rt)["residuals1d"]

    def total_state(self, state, rt):
        """Return the scalar ``total`` of ``compute_state``."""
        return self.compute_state(state, rt)["total"]

    def J(self, eq):
        """Residual rows of a converged :class:`~vmex.core.optimize.Equilibrium`.

        Also reachable as ``__call__`` and ``residuals``.
        """
        return self.residuals_state(eq.state, eq.runtime)

    __call__ = J
    residuals = J

    def total(self, eq):
        """Scalar cost of a converged :class:`~vmex.core.optimize.Equilibrium`."""
        return self.total_state(eq.state, eq.runtime)


class QIResidual(_ResidualTerm):
    """Traceable smooth quasi-isodynamic surrogate (module docstring).

    Composition of :func:`boozer_spectrum_state` (traceable Boozer ``|B|``
    spectrum on the requested surfaces) and :func:`omnigenity_residual`
    (a smooth level-set surrogate for the Goodman construction).  The
    interface mirrors
    :class:`~vmex.core.optimize.QuasisymmetryRatioResidual`: the instance
    is a :func:`~vmex.core.optimize.least_squares` objective term for
    both gradient modes — ``jac=None`` calls :meth:`J` on the converged
    :class:`~vmex.core.optimize.Equilibrium`, ``jac="implicit"`` picks up
    the traceable :meth:`residuals_state` vector (full pointwise
    Gauss-Newton geometry, exact implicit gradients).  Use
    :class:`vmex.core.qi.ConstructedQIResidual` when the optimized quantity
    must be the full squash-and-shuffle distance.

    Parameters
    ----------
    surfaces:
        Normalized toroidal flux values ``s = psi/psi_edge`` to evaluate.
        Each is snapped to the nearest half-mesh surface by
        :func:`boozer_spectrum_state`; duplicates are kept.
    weights:
        One weight per surface (same length as ``surfaces``), or ``None`` for
        uniform weighting.  Validated at construction.
    mboz, nboz, oversample:
        Boozer resolution passed straight to :func:`boozer_spectrum_state`:
        the poloidal and toroidal mode bounds, and the integer refinement of
        booz_xform's pinned angle-transform quadrature.
    nphi, nalpha, n_levels, softness:
        Field-line sampling of :func:`omnigenity_residual` — points per field
        period, field-line labels, trapping levels, and the sigmoid width in
        normalized ``|B|`` units.
    well_weight, extremum_weight, squash_weight:
        Multipliers on the bounce-distance, extremum-alignment, and
        single-well blocks of that residual.

    Example::

        qi = QIResidual(np.linspace(0.25, 0.9, 4))
        result = least_squares([(qi, 0.0, 10.0), ...], inp, jac="implicit")
    """

    name = "qi"

    def __init__(
        self,
        surfaces,
        *,
        weights: Iterable[float] | None = None,
        mboz: int = 16,
        nboz: int = 16,
        oversample: int = 2,
        nphi: int = 97,
        nalpha: int = 25,
        n_levels: int = 16,
        softness: float = 2.0e-2,
        well_weight: float = 1.0,
        extremum_weight: float = 1.0,
        squash_weight: float = 1.0,
    ):
        self.surfaces = np.atleast_1d(np.asarray(surfaces, dtype=float))
        self.weights = None if weights is None else np.asarray(list(weights), dtype=float)
        if self.weights is not None and self.weights.shape[0] != self.surfaces.shape[0]:
            raise ValueError("weights must have the same length as surfaces")
        self.mboz = int(mboz)
        self.nboz = int(nboz)
        self.oversample = int(oversample)
        self.nphi = int(nphi)
        self.nalpha = int(nalpha)
        self.n_levels = int(n_levels)
        self.softness = float(softness)
        self.well_weight = float(well_weight)
        self.extremum_weight = float(extremum_weight)
        self.squash_weight = float(squash_weight)

    # -- traceable (state, runtime) evaluation --------------------------------

    def compute_state(self, state: SpectralState, rt: SolverRuntime) -> dict[str, Array]:
        """Full diagnostics dict (Boozer spectrum + residual pieces)."""
        booz = self._boozer(state, rt)
        out = omnigenity_residual(
            bmnc_b=booz["bmnc_b"], bmns_b=booz.get("bmns_b"),
            xm_b=booz["xm_b"], xn_b=booz["xn_b"],
            iota_b=booz["iota_b"], nfp=booz["nfp"], weights=self.weights,
            nphi=self.nphi, nalpha=self.nalpha, n_levels=self.n_levels,
            softness=self.softness, well_weight=self.well_weight,
            extremum_weight=self.extremum_weight, squash_weight=self.squash_weight)
        out.update(booz)
        return out
