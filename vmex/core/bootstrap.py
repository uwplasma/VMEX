"""Differentiable Redl (2021) bootstrap current.

Redl, Angioni, Belli & Sauter, Phys. Plasmas 28, 022502 (2021), eqs. 10-16
and 19-21, on the Sauter, Angioni & Lin-Liu, Phys. Plasmas 6, 2834 (1999)
collisionalities (eqs. 18b-18e); the self-consistent lane follows Landreman,
Buller & Drevlak, Phys. Plasmas 29, 082501 (2022).

- :func:`compute_trapped_fraction`, effective trapped fraction, epsilon and
  the flux-surface averages ``<B^2>``, ``<1/B>`` from ``|B|``/``sqrt(g)``.
  Differentiable rewrite of simsopt
  ``simsopt.mhd.bootstrap.compute_trapped_fraction`` (fixed-order
  Gauss-Legendre lambda quadrature instead of adaptive ``scipy.integrate.quad``;
  plain grid max/min instead of spline-refined extrema; double-where guard on
  the ``sqrt(1 - lambda B)`` near-singularity so reverse-mode AD stays finite).
- :func:`j_dot_B_redl`, the Redl et al., Phys. Plasmas 28, 022502 (2021)
  ``<J.B>`` formula (eqs. 10-16, 19-21 with the Sauter 18b-18e
  collisionalities), transcribed verbatim from simsopt ``j_dot_B_Redl``
  including its quasisymmetry isomorphism: ``iota -> iota - nfp*helicity_n``
  everywhere iota appears, with the prefactor ``G -> G + N*I``.
- :class:`KineticProfiles` / :func:`profile_value_and_dds`, polynomial
  ``ne/Te/Ti/Zeff`` profiles in ``s`` (lowest order first, simsopt
  ``ProfilePolynomial`` convention), value + analytic d/ds via Horner.
- :func:`redl_geometry_from_wout`, parity lane mirroring simsopt
  ``RedlGeomVmec.__call__`` (half-mesh interpolation of
  ``iotas/bvco/buco/gmnc/bmnc``, cosine synthesis of ``|B|``/``sqrt(g)``).
- :func:`redl_geometry_from_state`, traceable lane on
  ``(SpectralState, SolverRuntime)`` using the solver's half-mesh internal
  grid; iota/G/I from ``_iotas_half``/``surface_currents``.
- :func:`vmec_j_dot_B`, equilibrium
  ``<J.B>`` via the MHD identity (validated against the Zenodo
  ``convertSfincsToVmecCurrentProfile`` script and the wout ``jdotb``):

      <J.B>(s) = [<B^2> dI/ds + mu0 I dp/ds] / (2 pi psi_a),
      I(s) = signgs*(2 pi/mu0)*buco(s) [A],  psi_a = phi(1)/(2 pi) [Wb/rad]

  (``signgs`` matches VMEC's ``ctor = signgs*(2 pi/mu0)*buco(ns)``
  convention, so the identity reproduces the sign of the wout ``jdotb``).
- :class:`RedlBootstrapMismatch`, the paper/simsopt ``f_boot`` normalized
  residual comparing ``<J.B>_vmec`` against :func:`j_dot_B_redl`; same wout /
  traceable-state dual-lane shape as ``QuasisymmetryRatioResidual`` (composes
  with ``least_squares`` at ``jac=None`` and ``jac="implicit"``).
- :func:`self_consistent_bootstrap`, fixed-boundary Picard iteration
  ``AC/CURTOR <- current profile implied by the Redl <J.B>`` (the Zenodo
  script's "smooth method").

Units follow simsopt/the spec: ``ne`` [1/m^3], ``Te/Ti`` [eV], ``G/I/R``
[T*m], ``psi_edge`` [Wb/rad], output ``<J.B>`` [A*T/m^2].  The shared
half-mesh helpers (``_field_chain``/``_iotas_half``/
``_interp_half_grid``) live in :mod:`vmex.core.statephysics`; ``optimize``
re-exports them for backward compatibility.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from .input import VmecInput
from .omnigenity import _ResidualTerm
from .profiles import MU0
from .solver import SolverRuntime, SpectralState
from .statephysics import (
    _as_1d,
    _field_chain,
    _full_surface_values,
    _half_mesh_profiles,
    _interp_half_grid,
    _mode_matrix,
)
from .postprocess import normalized_flux_nodes
from .wout import read_wout

__all__ = [
    "ELEMENTARY_CHARGE",
    "KineticProfiles",
    "profile_value_and_dds",
    "compute_trapped_fraction",
    "trapped_fraction_from_state",
    "RedlGeometry",
    "redl_geometry_from_wout",
    "redl_geometry_from_state",
    "j_dot_B_redl",
    "BootstrapFiniteNuResidual",
    "vmec_j_dot_B",
    "RedlBootstrapMismatch",
    "BootstrapPicardResult",
    "self_consistent_bootstrap",
    "bootstrap_rms_mismatch",
    "kinetic_profiles_from_pressure",
    "dkx_bootstrap_current",
    "dkx_current_model",
]

Array = Any

#: CODATA elementary charge [C]; converts eV -> J in the <J.B> assembly.
ELEMENTARY_CHARGE = 1.602176634e-19

#: Gauss-Legendre order for the trapped-fraction lambda quadrature, shared by
#: every entry point so the geometry lanes and the objective agree by default.
N_LAMBDA = 64


# ===========================================================================
# Kinetic profiles (polynomials in s, simsopt ProfilePolynomial convention)
# ===========================================================================


def profile_value_and_dds(coeffs: Array, s: Array) -> tuple[Array, Array]:
    """Polynomial profile value and analytic d/ds at ``s`` (traceable).

    ``coeffs`` are polynomial coefficients in ``s``, lowest order first
    (simsopt ``ProfilePolynomial``): ``p(s) = sum_k coeffs[k] * s**k``.
    Evaluated with the paired Horner recurrence, so the derivative is exact
    and both outputs are differentiable in ``coeffs`` and ``s``.
    """
    coeffs = jnp.atleast_1d(jnp.asarray(coeffs))
    s = jnp.asarray(s)
    value = jnp.zeros_like(s)
    dds = jnp.zeros_like(s)
    for k in range(int(coeffs.shape[0]) - 1, -1, -1):
        dds = dds * s + value
        value = value * s + coeffs[k]
    return value, dds


@dataclass(frozen=True)
class KineticProfiles:
    """Prescribed kinetic profiles for the Redl formula (frozen pytree).

    Polynomial coefficients in ``s`` (lowest order first).  These are *not*
    VMEC inputs; they parameterize the bootstrap objective.
    Units: ``ne_coeffs`` [1/m^3], ``Te_coeffs``/``Ti_coeffs`` [eV],
    ``Zeff_coeffs`` dimensionless (default: constant 1, hydrogen).

    Example (paper profiles): ``ne = n0*(1 - s^5)``, ``Te = Ti = T0*(1 - s)``::

        KineticProfiles(ne_coeffs=4.13e20 * np.array([1, 0, 0, 0, 0, -1]),
                        Te_coeffs=12.0e3 * np.array([1, -1]),
                        Ti_coeffs=12.0e3 * np.array([1, -1]))
    """

    ne_coeffs: Array
    Te_coeffs: Array
    Ti_coeffs: Array
    Zeff_coeffs: Array = 1.0


jax.tree_util.register_dataclass(
    KineticProfiles,
    data_fields=["ne_coeffs", "Te_coeffs", "Ti_coeffs", "Zeff_coeffs"],
    meta_fields=[],
)


# ===========================================================================
# Trapped fraction (differentiable rewrite of simsopt compute_trapped_fraction)
# ===========================================================================


def compute_trapped_fraction(modB: Array, sqrtg: Array, *, n_lambda: int = N_LAMBDA):
    r"""Effective trapped fraction and flux-surface averages per surface.

    ``f_t = 1 - (3/4) <B^2> \int_0^{1/Bmax} lambda dlambda / <sqrt(1 - lambda B)>``
    with ``<.>`` the flux-surface average (weight ``|sqrt(g)|``; only ratios
    of averages enter, so the uniform Jacobian sign cancels).

    Args:
        modB: ``(nsurf, ntheta, nzeta)`` array of :math:`|B|` on a uniform
            angular grid (leading surface axis. Note simsopt uses trailing).
        sqrtg: same shape, the Jacobian :math:`\sqrt{g}` on the grid.
        n_lambda: fixed Gauss-Legendre order after the substitution
            :math:`y=\sqrt{1-\lambda B_{\max}}` (replaces simsopt's
            adaptive quadrature).

    Returns:
        ``(Bmin, Bmax, epsilon, fsa_B2, fsa_1overB, f_t)``, 1D arrays of
        length ``nsurf`` (same tuple as simsopt).  ``Bmin/Bmax`` are hard grid
        extrema: piecewise-smooth gradients, adequate for trust-region least
        squares (same stance as :func:`vmex.core.optimize.mirror_ratio`).
    """
    modB = jnp.asarray(modB)
    sqrtg = jnp.asarray(sqrtg)
    if modB.ndim != 3 or modB.shape != sqrtg.shape:
        raise ValueError("modB and sqrtg must both have shape (nsurf, ntheta, nzeta)")

    w = jnp.abs(sqrtg)
    Vp = jnp.mean(w, axis=(1, 2))
    fsa_B2 = jnp.mean(modB * modB * w, axis=(1, 2)) / Vp
    fsa_1overB = jnp.mean(w / modB, axis=(1, 2)) / Vp
    Bmax = jnp.max(modB, axis=(1, 2))
    Bmin = jnp.min(modB, axis=(1, 2))
    epsilon = (Bmax - Bmin) / (Bmax + Bmin)

    # Gauss-Legendre nodes/weights on [0, 1] (host constants, order is static).
    nodes, weights = np.polynomial.legendre.leggauss(int(n_lambda))
    x = jnp.asarray(0.5 * (nodes + 1.0), dtype=modB.dtype)      # (nl,) in (0, 1)
    wq = jnp.asarray(0.5 * weights, dtype=modB.dtype)

    y = x[None, :]
    lam = (1.0 - y * y) / Bmax[:, None]
    arg = 1.0 - lam[:, :, None, None] * modB[:, None, :, :]
    # Double-where guard: at the |B| = Bmax grid point arg -> 0 as
    # lambda -> 1/Bmax; d/dx sqrt(x) is infinite there, so reverse-mode AD
    # must never see sqrt evaluated at (or differentiated through) arg <= 0.
    positive = arg > 0.0
    safe = jnp.where(positive, arg, 1.0)
    root = jnp.where(positive, jnp.sqrt(safe), 0.0)
    fsa_root = (jnp.mean(root * w[:, None, :, :], axis=(2, 3))
                / Vp[:, None])
    integral = jnp.sum(
        wq[None, :] * 2.0 * y * lam / fsa_root, axis=1) / Bmax
    f_t = 1.0 - 0.75 * fsa_B2 * integral
    return Bmin, Bmax, epsilon, fsa_B2, fsa_1overB, f_t


# ===========================================================================
# Geometry container + the two lanes
# ===========================================================================


@dataclass(frozen=True)
class RedlGeometry:
    """Per-surface geometry inputs of the Redl formula (frozen pytree).

    All arrays are 1D over ``surfaces`` (values of normalized toroidal flux).
    ``G``/``I`` are the Boozer covariant averages (wout ``bvco``/``buco``,
    [T*m]); ``R = (G + iota*I) * <1/B>`` is the effective major radius for the
    Sauter collisionality; ``psi_edge = signgs*phi(s=1)/(2 pi)`` [Wb/rad] (wout sign
    convention).  ``nfp`` is static metadata.
    """

    surfaces: Array
    iota: Array
    G: Array
    I: Array  # noqa: E741 - Boozer I
    R: Array
    epsilon: Array
    f_t: Array
    fsa_B2: Array
    fsa_1overB: Array
    Bmin: Array
    Bmax: Array
    psi_edge: Array
    nfp: int = 1


jax.tree_util.register_dataclass(
    RedlGeometry,
    data_fields=["surfaces", "iota", "G", "I", "R", "epsilon", "f_t",
                 "fsa_B2", "fsa_1overB", "Bmin", "Bmax", "psi_edge"],
    meta_fields=["nfp"],
)


def _redl_geometry(surfaces, iota, G, I, modB, sqrtg, psi_edge, nfp, n_lambda) -> RedlGeometry:  # noqa: E741
    """:class:`RedlGeometry` of per-surface profiles and ``|B|``/``sqrt(g)`` grids."""
    Bmin, Bmax, epsilon, fsa_B2, fsa_1overB, f_t = compute_trapped_fraction(
        modB, sqrtg, n_lambda=n_lambda)
    return RedlGeometry(
        surfaces=surfaces, iota=iota, G=G, I=I, R=(G + iota * I) * fsa_1overB,
        epsilon=epsilon, f_t=f_t, fsa_B2=fsa_B2, fsa_1overB=fsa_1overB,
        Bmin=Bmin, Bmax=Bmax, psi_edge=psi_edge, nfp=nfp)


def redl_geometry_from_wout(
    wout,
    surfaces,
    *,
    ntheta: int = 64,
    nphi: int = 65,
    n_lambda: int = N_LAMBDA,
) -> RedlGeometry:
    """Redl geometry inputs from a wout dataset (simsopt ``RedlGeomVmec`` lane).

    ``wout`` may be a :class:`~vmex.core.wout.WoutData`, a path to a
    ``wout_*.nc`` file, or anything exposing a ``.wout`` attribute (e.g.
    :class:`~vmex.core.optimize.Equilibrium`).  Mirrors simsopt
    ``RedlGeomVmec.__call__``: linear interpolation of the half-mesh tables
    ``iotas/bvco/buco/gmnc/bmnc`` (axis slot dropped) onto ``surfaces``,
    cosine synthesis of ``|B|``/``sqrt(g)`` from the Nyquist mode tables on
    ``theta in [0, 2 pi)`` x ``phi in [0, 2 pi/nfp)`` grids, then
    :func:`compute_trapped_fraction`.  jnp throughout; this is the
    validation/finite-difference lane, not the implicit path.
    """
    if isinstance(wout, (str, Path)):
        wout = read_wout(wout)
    wout = getattr(wout, "wout", wout)
    lasym = bool(getattr(wout, "lasym", False))

    surfaces = _as_1d(surfaces)
    nfp = int(wout.nfp)
    iotas = _as_1d(np.asarray(wout.iotas, dtype=float))
    ns = int(iotas.shape[0])
    s_half = jnp.asarray(normalized_flux_nodes(wout.phi, wout.phipf)[1])

    def half(values):
        return _interp_half_grid(values[1:], surfaces, s_half)

    iota = half(iotas)
    G = half(_as_1d(np.asarray(wout.bvco, dtype=float)))
    I = half(_as_1d(np.asarray(wout.buco, dtype=float)))  # noqa: E741 - Boozer I

    xm = _as_1d(np.asarray(wout.xm_nyq, dtype=float))
    xn = _as_1d(np.asarray(wout.xn_nyq, dtype=float))
    mn = int(xm.shape[0])
    bmnc = half(_mode_matrix(wout, "bmnc", ns=ns, mn=mn))
    gmnc = half(_mode_matrix(wout, "gmnc", ns=ns, mn=mn))
    bmns = half(_mode_matrix(wout, "bmns", ns=ns, mn=mn)) if lasym else None
    gmns = half(_mode_matrix(wout, "gmns", ns=ns, mn=mn)) if lasym else None
    axis_modes = (surfaces == 0.0)[:, None] & (xm != 0.0)[None, :]
    bmnc, gmnc = jnp.where(axis_modes, 0.0, bmnc), jnp.where(
        axis_modes, 0.0, gmnc)
    if lasym:
        bmns, gmns = jnp.where(axis_modes, 0.0, bmns), jnp.where(
            axis_modes, 0.0, gmns)

    theta1d = jnp.linspace(0.0, 2.0 * jnp.pi, int(ntheta), endpoint=False)
    phi1d = jnp.linspace(0.0, 2.0 * jnp.pi / nfp, int(nphi), endpoint=False)
    angle = (theta1d[:, None, None] * xm[None, None, :]
             - phi1d[None, :, None] * xn[None, None, :])
    cosangle = jnp.cos(angle)
    modB = jnp.einsum("sm,tpm->stp", bmnc, cosangle)
    sqrtg = jnp.einsum("sm,tpm->stp", gmnc, cosangle)
    if lasym:
        sinangle = jnp.sin(angle)
        modB += jnp.einsum("sm,tpm->stp", bmns, sinangle)
        sqrtg += jnp.einsum("sm,tpm->stp", gmns, sinangle)

    psi_edge = wout.signgs * _as_1d(np.asarray(wout.phi, dtype=float))[-1] / (2.0 * jnp.pi)
    return _redl_geometry(surfaces, iota, G, I, modB, sqrtg, psi_edge, nfp, n_lambda)


class _HalfMeshFields(NamedTuple):
    """Traceable half-mesh (js = 1..ns-1) raw fields of one core state.

    ``bmag``/``w`` are ``(ns-1, ntheta1, nzeta)`` on the mirrored full theta
    circle; the per-surface arrays are 1D of length ``ns-1``.  ``p_int`` is
    the kinetic pressure in internal units (``mu0*Pa``); ``phi_edge`` is
    ``phi(s=1)/(2 pi)`` [Wb/rad] (WOUT convention, so the Redl
    ``psi_edge`` is ``signgs * phi_edge``).
    """

    s_half: Array
    bmag: Array
    w: Array
    iota: Array
    G: Array
    I: Array  # noqa: E741 - Boozer I
    p_int: Array
    phi_edge: Array
    signgs: float
    nfp: int


def _half_mesh_modb(total_pressure, pressure, *, lasym: bool) -> Array:
    """Half-mesh ``|B|`` on the full poloidal circle (``|B|^2 = 2 (p_tot - p)``, bcovar.f)."""
    b2 = 2.0 * (jnp.asarray(total_pressure) - jnp.asarray(pressure)[:, None, None])
    tiny = jnp.asarray(jnp.finfo(b2.dtype).tiny, dtype=b2.dtype)
    return _full_surface_values(jnp.sqrt(jnp.maximum(b2, tiny)), lasym=lasym)


def _trapped_fraction_from_fields(
    *,
    total_pressure,
    pressure,
    sqrt_g,
    s_full,
    surfaces,
    lasym: bool,
    n_lambda: int,
    serial_surfaces: bool = False,
    s_half=None,
):
    """Evaluate trapped-fraction quantities from an existing field pass."""
    modB = _half_mesh_modb(total_pressure, pressure, lasym=lasym)
    sqrtg = jnp.abs(_full_surface_values(sqrt_g, lasym=lasym))
    s_full = jnp.asarray(s_full)
    if s_half is None:
        s_half = 0.5 * (s_full[:-1] + s_full[1:])

    def interpolate(values):
        result = _interp_half_grid(values, surfaces, s_half)
        axis_samples = jnp.mean(values, axis=1, keepdims=True)
        axis = _interp_half_grid(
            axis_samples, jnp.zeros((1,), dtype=surfaces.dtype), s_half)[0]
        mask = (surfaces == 0.0).reshape(
            (surfaces.shape[0],) + (1,) * (values.ndim - 1))
        result = jnp.where(mask, axis, result)
        return result

    modB = interpolate(modB)
    sqrtg = interpolate(sqrtg)
    if serial_surfaces:
        result = jax.lax.map(
            lambda x: compute_trapped_fraction(
                x[0][None], x[1][None], n_lambda=n_lambda),
            (modB, sqrtg),
        )
        return tuple(x[:, 0] for x in result)
    return compute_trapped_fraction(modB, sqrtg, n_lambda=n_lambda)


@functools.partial(jax.jit, static_argnames=("lasym", "n_lambda"))
def _trapped_fraction_export_lane(
    *, total_pressure, pressure, sqrt_g, s_full, lasym: bool, n_lambda: int
):
    """WOUT-export trapped fraction f_t(s) on the full mesh, one XLA program.

    Module-level ``jax.jit``: eager, the interpolation + ``lax.map`` chain
    dispatches ~150 single-op XLA programs per export (~2 s of every cold
    CLI run that writes a WOUT file).  ``serial_surfaces=True`` keeps the
    per-surface pitch-angle grid out of memory at once, as before.
    """
    return _trapped_fraction_from_fields(
        total_pressure=total_pressure, pressure=pressure, sqrt_g=sqrt_g,
        s_full=s_full, surfaces=s_full, lasym=lasym, n_lambda=n_lambda,
        serial_surfaces=True,
    )[-1]


def _half_mesh_fields(state: SpectralState, rt: SolverRuntime) -> _HalfMeshFields:
    """One ``_field_chain`` pass -> the half-mesh inputs of both bootstrap lanes.

    ``|B|`` and ``sqrt(g)`` on the solver's half-mesh internal grid
    (``|B|^2 = 2 (total_pressure - pressure)``, bcovar.f) with the reduced
    ``[0, pi]`` theta grid mirrored to the full circle exactly as
    ``QuasisymmetryRatioResidual._pointwise_state`` does; the axis row
    ``js = 0`` is dropped *before* any singular division (0*inf AD note,
    optimize.py).  iota comes from ``_iotas_half`` (ncurr=1-aware), G/I from
    :func:`~vmex.core.fields.surface_currents` (``bvco``/``buco``).
    """
    setup = rt.setup
    nfp = int(rt.resolution.nfp)
    _, jacobian, _, fields, _ = _field_chain(state, rt)

    bmag = _half_mesh_modb(fields.total_pressure, fields.pressure,
                           lasym=bool(setup.lasym))
    w = jnp.abs(_full_surface_values(
        jacobian.sqrt_g, lasym=bool(setup.lasym)))

    iota_h, G_h, I_h, phi_edge = _half_mesh_profiles(rt, fields)
    p_int = jnp.asarray(fields.pressure)[1:]           # mu0*Pa, half mesh

    return _HalfMeshFields(
        s_half=jnp.asarray(setup.psi_half)[1:] / setup.psi_edge, bmag=bmag, w=w, iota=iota_h, G=G_h,
        I=I_h, p_int=p_int, phi_edge=phi_edge, signgs=float(setup.signgs),
        nfp=nfp)


def _geometry_from_half(hm: _HalfMeshFields, surfaces, *, n_lambda: int) -> RedlGeometry:
    """Interpolate half-mesh fields onto ``surfaces`` -> :class:`RedlGeometry`."""
    iota = _interp_half_grid(hm.iota, surfaces, hm.s_half)
    G = _interp_half_grid(hm.G, surfaces, hm.s_half)
    I = _interp_half_grid(hm.I, surfaces, hm.s_half)  # noqa: E741 - Boozer I
    modB = _interp_half_grid(hm.bmag, surfaces, hm.s_half)
    sqrtg = _interp_half_grid(hm.w, surfaces, hm.s_half)
    return _redl_geometry(surfaces, iota, G, I, modB, sqrtg,
                          hm.signgs * hm.phi_edge, hm.nfp, n_lambda)


def redl_geometry_from_state(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    surfaces=None,
    n_lambda: int = N_LAMBDA,
) -> RedlGeometry:
    """Redl geometry inputs as a traceable function of ``(state, runtime)``.

    ``|B|`` and ``sqrt(g)`` are taken on the solver's half-mesh internal grid
    (see :func:`_half_mesh_fields`); ``psi_edge = setup.psi_edge``.
    Per-surface scalars and the angular fields are linearly interpolated from
    the half mesh onto ``surfaces`` before :func:`compute_trapped_fraction`.

    Default ``surfaces``: ``linspace(0.05, 0.95, 16)``, interior only; do
    not sample ``s -> 1`` where ``Te, Ti -> 0`` blows up the collisionality.
    """
    if surfaces is None:
        surfaces = np.linspace(0.05, 0.95, 16)
    surfaces = _as_1d(surfaces)
    return _geometry_from_half(_half_mesh_fields(state, rt), surfaces,
                               n_lambda=n_lambda)


def trapped_fraction_from_state(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    surfaces=None,
    n_lambda: int = N_LAMBDA,
) -> Array:
    """Effective trapped fraction on requested normalized-flux surfaces.

    The default is VMEX's full radial mesh. The axis keeps only the regular
    poloidal ``m=0`` limit; the boundary uses linear half-mesh extrapolation.
    LASYM uses the full poloidal grid; symmetric runs restore it by parity.
    """
    s_half = None
    if surfaces is None:
        surfaces = jnp.asarray(rt.setup.s_full)
    else:
        s_half = jnp.asarray(rt.setup.psi_half)[1:] / rt.setup.psi_edge
    surfaces = _as_1d(surfaces)
    _, jacobian, _, fields, _ = _field_chain(state, rt)
    return _trapped_fraction_from_fields(
        total_pressure=fields.total_pressure,
        pressure=fields.pressure,
        sqrt_g=jacobian.sqrt_g,
        s_full=rt.setup.s_full,
        s_half=s_half,
        surfaces=surfaces,
        lasym=bool(rt.setup.lasym),
        n_lambda=n_lambda,
    )[-1]


# ===========================================================================
# Redl (2021) <J.B> formula (transcribed verbatim from simsopt j_dot_B_Redl)
# ===========================================================================


def j_dot_B_redl(
    profiles: KineticProfiles,
    geom: RedlGeometry,
    helicity_n: int,
) -> tuple[Array, dict[str, Array]]:
    """Bootstrap ``<J.B>`` [A*T/m^2] from the Redl (2021) formulae (pure jnp).

    Equation-by-equation transcription of simsopt ``j_dot_B_Redl`` (which
    generated the arXiv:2205.02914 results): Sauter eqs. (18b)-(18e) for the
    Coulomb logarithms and collisionalities, Redl eqs. (10)-(16) and
    (19)-(21) for ``L31/L32/L34/alpha``.  The quasisymmetry isomorphism is
    applied exactly as simsopt does: ``iota -> iota - N`` with
    ``N = nfp*helicity_n`` in the collisionality geometry factor and in the
    ``1/(psi_edge*(iota - N))`` prefactor; ``G`` (and the ``R`` provided by
    the geometry lanes) is used unshifted.

    ``helicity_n`` is 0 for quasi-axisymmetry, +/-1 for quasi-helical
    symmetry.  ``Te/Ti`` are clamped at 1 eV and ``ne`` at 1e17 1/m^3
    (belt-and-suspenders against sampling s -> 1 where the profiles vanish
    and the collisionality blows up).

    Returns ``(jdotB, details)`` with ``details`` a dict of every
    intermediate quantity (simsopt names).
    """
    s = jnp.asarray(geom.surfaces)
    ne_s, d_ne_d_s = profile_value_and_dds(profiles.ne_coeffs, s)
    Te_s, d_Te_d_s = profile_value_and_dds(profiles.Te_coeffs, s)
    Ti_s, d_Ti_d_s = profile_value_and_dds(profiles.Ti_coeffs, s)
    Zeff_s, d_Zeff_d_s = profile_value_and_dds(profiles.Zeff_coeffs, s)

    ne_s = jnp.maximum(ne_s, 1e17)
    Te_s = jnp.maximum(Te_s, 1.0)
    Ti_s = jnp.maximum(Ti_s, 1.0)
    ni_s = ne_s / Zeff_s
    d_ni_d_s = d_ne_d_s / Zeff_s - ne_s * d_Zeff_d_s / Zeff_s ** 2
    pe_s = ne_s * Te_s
    pi_s = ni_s * Ti_s

    # Sauter eqs. (18d)-(18e):
    ln_Lambda_e = 31.3 - jnp.log(jnp.sqrt(ne_s) / Te_s)
    ln_Lambda_ii = 30.0 - jnp.log(Zeff_s ** 3 * jnp.sqrt(ni_s) / (Ti_s ** 1.5))

    # Sauter eqs. (18b)-(18c) with the isomorphism substitution iota -> iota - N:
    helicity_N = int(geom.nfp) * int(helicity_n)
    iota_N = geom.iota - helicity_N
    geometry_factor = jnp.abs(geom.R / iota_N)
    nu_e = (geometry_factor * (6.921e-18) * ne_s * Zeff_s * ln_Lambda_e
            / (Te_s * Te_s * (geom.epsilon ** 1.5)))
    nu_i = (geometry_factor * (4.90e-18) * ni_s * (Zeff_s ** 4) * ln_Lambda_ii
            / (Ti_s * Ti_s * (geom.epsilon ** 1.5)))

    f_t = geom.f_t
    sqrt_nu_e = jnp.sqrt(nu_e)
    sqrt_nu_i = jnp.sqrt(nu_i)
    # AD-safe sqrt(Zeff - 1): Zeff = 1 exactly is the common case and
    # d/dx sqrt(x) is infinite at x = 0 (double-where guard).
    zm1 = Zeff_s - 1.0
    zm1_pos = zm1 > 0.0
    sqrt_zm1 = jnp.where(zm1_pos, jnp.sqrt(jnp.where(zm1_pos, zm1, 1.0)), 0.0)

    # Redl eq (11):
    X31 = f_t / (1 + (0.67 * (1 - 0.7 * f_t) * sqrt_nu_e) / (0.56 + 0.44 * Zeff_s)
                 + (0.52 + 0.086 * sqrt_nu_e) * (1 + 0.87 * f_t) * nu_e / (1 + 1.13 * sqrt_zm1))

    # Redl eq (10):
    Zfac = Zeff_s ** 1.2 - 0.71
    L31 = (1 + 0.15 / Zfac) * X31 \
        - 0.22 / Zfac * (X31 ** 2) \
        + 0.01 / Zfac * (X31 ** 3) \
        + 0.06 / Zfac * (X31 ** 4)

    # Redl eq (14):
    X32e = f_t / ((1 + 0.23 * (1 - 0.96 * f_t) * sqrt_nu_e / jnp.sqrt(Zeff_s)
                   + 0.13 * (1 - 0.38 * f_t) * nu_e / (Zeff_s * Zeff_s)
                   * (jnp.sqrt(1 + 2 * sqrt_zm1)
                      + f_t * f_t * jnp.sqrt((0.075 + 0.25 * zm1 ** 2) * nu_e))))

    # Redl eq (13):
    F32ee = (0.1 + 0.6 * Zeff_s) * (X32e - X32e ** 4) \
        / (Zeff_s * (0.77 + 0.63 * (1 + zm1 ** 1.1))) \
        + 0.7 / (1 + 0.2 * Zeff_s) * (X32e ** 2 - X32e ** 4 - 1.2 * (X32e ** 3 - X32e ** 4)) \
        + 1.3 / (1 + 0.5 * Zeff_s) * (X32e ** 4)

    # Redl eq (16):
    X32ei = f_t / (1 + 0.87 * (1 + 0.39 * f_t) * sqrt_nu_e / (1 + 2.95 * zm1 ** 2)
                   + 1.53 * (1 - 0.37 * f_t) * nu_e * (2 + 0.375 * zm1))

    # Redl eq (15):
    F32ei = -(0.4 + 1.93 * Zeff_s) / (Zeff_s * (0.8 + 0.6 * Zeff_s)) * (X32ei - X32ei ** 4) \
        + 5.5 / (1.5 + 2 * Zeff_s) * (X32ei ** 2 - X32ei ** 4 - 0.8 * (X32ei ** 3 - X32ei ** 4)) \
        - 1.3 / (1 + 0.5 * Zeff_s) * (X32ei ** 4)

    # Redl eq (12):
    L32 = F32ei + F32ee

    # Redl eq (19):
    L34 = L31

    # Redl eq (20):
    alpha0 = -(0.62 + 0.055 * zm1) * (1 - f_t) \
        / ((0.53 + 0.17 * zm1) * (1 - (0.31 - 0.065 * zm1) * f_t - 0.25 * f_t * f_t))
    # Redl eq (21):
    alpha = ((alpha0 + 0.7 * Zeff_s * jnp.sqrt(f_t * nu_i)) / (1 + 0.18 * sqrt_nu_i)
             - 0.002 * nu_i * nu_i * (f_t ** 6)) \
        / (1 + 0.004 * nu_i * nu_i * (f_t ** 6))

    # Factor of ELEMENTARY_CHARGE converts temperatures from eV to J:
    # Landreman 2022 (A1): the quasisymmetric prefactor is G + N*I, not G.
    pref = -(geom.G + helicity_N * geom.I) * ELEMENTARY_CHARGE / (geom.psi_edge * iota_N)
    # Redl eq (2) with separate gradients; ni=ne/Zeff assumes one ion species.
    dnds_term = pref * (Te_s * d_ne_d_s + Ti_s * d_ni_d_s) * L31
    dTeds_term = pref * pe_s * (L31 + L32) * (d_Te_d_s / Te_s)
    dTids_term = pref * pi_s * (L31 + L34 * alpha) * (d_Ti_d_s / Ti_s)
    jdotB = dnds_term + dTeds_term + dTids_term

    details = {
        "s": s, "ne_s": ne_s, "ni_s": ni_s, "Zeff_s": Zeff_s,
        "Te_s": Te_s, "Ti_s": Ti_s,
        "d_ne_d_s": d_ne_d_s, "d_Te_d_s": d_Te_d_s, "d_Ti_d_s": d_Ti_d_s,
        "ln_Lambda_e": ln_Lambda_e, "ln_Lambda_ii": ln_Lambda_ii,
        "nu_e_star": nu_e, "nu_i_star": nu_i,
        "X31": X31, "X32e": X32e, "X32ei": X32ei,
        "F32ee": F32ee, "F32ei": F32ei,
        "L31": L31, "L32": L32, "L34": L34,
        "alpha0": alpha0, "alpha": alpha,
        "dnds_term": dnds_term, "dTeds_term": dTeds_term,
        "dTids_term": dTids_term, "jdotB": jdotB,
    }
    return jdotB, details


def equivalent_ripple_spread(*, bmnc_b, xm_b, xn_b, iota_b, nfp, bmns_b=None,
                             ntheta: int = 32, nphi: int = 48):
    r"""Relative spread of the one-period ``int dl/B`` over field lines (Albert et al. 2024, eq. 85).

    Albert, Beidler, Kapper, Kasilov & Kernbichler (arXiv:2407.21599, Sec. 3.3):
    the leading ``nu_*^(-1/2)`` off-set of the bootstrap coefficient is absent only if
    the trapping domains are equivalent, i.e. ``d I_j(vartheta_0, eta_b)/d vartheta_0 = 0``
    with ``I_j ~ int dl/B`` between consecutive maxima (omnigeneity). In Boozer angles
    ``dl/B ~ (G + iota I) dphi/B^2``, so with maxima on the field-period boundary (pwO,
    QI) this is ``J(theta_0) = <B^-2>_phi`` along the line ``theta = theta_0 + iota phi``
    over one period. Returns ``sqrt(var(J)/mean(J)^2 + 1e-16)`` per surface,
    with a dimensionless smoothing floor of ``1e-8``: the floor for QI/pwO
    with poloidally closed contours and aligned period-boundary maxima, ``O(eps)`` otherwise.
    """
    m_b, k_b = jnp.asarray(xm_b), jnp.asarray(xn_b)
    iota = jnp.atleast_1d(jnp.asarray(iota_b))[:, None, None]
    th0 = 2 * jnp.pi * jnp.arange(ntheta) / ntheta
    ph = 2 * jnp.pi * jnp.arange(nphi) / (nphi * nfp)
    theta = th0[None, :, None] + iota * ph[None, None, :]          # (nsurf, ntheta, nphi)
    phase = (m_b * theta[..., None] - k_b * ph[None, None, :, None])
    B = jnp.einsum("sk,stpk->stp", jnp.asarray(bmnc_b), jnp.cos(phase))
    if bmns_b is not None:
        B = B + jnp.einsum("sk,stpk->stp", jnp.asarray(bmns_b), jnp.sin(phase))
    J = jnp.mean(B ** -2, axis=-1)
    return jnp.sqrt(jnp.var(J, axis=-1) / jnp.mean(J, axis=-1) ** 2 + 1e-16)


class BootstrapFiniteNuResidual(_ResidualTerm):
    """Rows ``sqrt(w_j) E_j`` with ``E`` from :func:`equivalent_ripple_spread`.

    Finite-collisionality bootstrap residual: ``E`` is the cross-field-line spread of the
    one-period ``int dl/B`` that Albert et al. (2024) show controls the leading
    ``nu_*^(-1/2)`` off-set. On 11 pwO/QI designs it ranks the DKX ``|I_bs|`` with
    Spearman 0.88, where the collisionless ratio ranks -0.30. Valid when maxima sit on the field-period
    boundary (pwO, QI); weights default to uniform. A diagnostic, not an objective: as a pwO
    objective term (weights 1e3 and 1e4, NFP 3) the optimized design's DKX ``<J.B>`` keeps one
    sign on every surface, so the net current does not fall.
    """

    name = "bootstrap_finite_nu"

    def __init__(self, surfaces, *, weights=None, mboz: int = 16, nboz: int = 16,
                 oversample: int = 2):
        self.surfaces = np.atleast_1d(np.asarray(surfaces, dtype=float))
        weights = np.ones_like(self.surfaces) if weights is None else np.asarray(weights, float)
        if weights.shape != self.surfaces.shape or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("weights must be nonnegative, one per surface, not all zero")
        self.weights = np.sqrt(weights / weights.sum())
        self.mboz, self.nboz, self.oversample = mboz, nboz, oversample

    def compute_state(self, state, rt):
        """Boozer spectrum, per-surface ``spread`` and the weighted rows."""
        booz = self._boozer(state, rt)
        spread = equivalent_ripple_spread(
            bmnc_b=booz["bmnc_b"], bmns_b=booz.get("bmns_b"), xm_b=booz["xm_b"],
            xn_b=booz["xn_b"], iota_b=booz["iota_b"], nfp=booz["nfp"])
        out = dict(booz, spread=spread, residuals1d=self.weights * spread)
        out["total"] = jnp.sum(out["residuals1d"] ** 2)
        return out


# ===========================================================================
# Traceable <J.B>_vmec — the MHD identity
# ===========================================================================


def _jv_from_half(hm: _HalfMeshFields, surfaces) -> Array:
    """``<J.B>_vmec`` at ``surfaces`` from half-mesh fields (see :func:`vmec_j_dot_B`)."""
    Vp = jnp.mean(hm.w, axis=(1, 2))
    fsa_B2 = jnp.mean(hm.bmag * hm.bmag * hm.w, axis=(1, 2)) / Vp
    s = hm.s_half
    delta = jnp.diff(s)
    valid = jnp.all(delta >= 0) & (s[-1] > s[0])
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ValueError("Current gradients require increasing flux with two distinct labels")

    def gradients(x, i, p):
        return jnp.gradient(i, x), jnp.gradient(p, x)

    def grouped():
        # Keep the last sample at each label. Pad to static size for JIT
        # and use a one-sided difference at the last real sample.
        group = jnp.cumsum(jnp.r_[0, delta > 0])
        last = jnp.maximum(group[-1], 1)
        idx = jnp.nonzero(jnp.r_[delta > 0, True], size=s.size, fill_value=s.size-1)[0]
        x = s[idx] + jnp.maximum(jnp.arange(s.size) - group[-1], 0)
        def derivative(y):
            y = y[idx]
            end = (y[last] - y[last-1]) / (x[last] - x[last-1])
            return jnp.where(group == last, end, jnp.gradient(y, x)[group])
        return derivative(hm.I), derivative(hm.p_int)

    di, dp = jax.lax.cond(jnp.all(delta > 0), lambda: gradients(s, hm.I, hm.p_int), grouped)
    jv_half = hm.signgs * (fsa_B2 * di + hm.I * dp) / (MU0 * hm.phi_edge)
    return _interp_half_grid(jv_half, surfaces, s) * jnp.where(valid, 1., jnp.nan)


def vmec_j_dot_B(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    surfaces=None,
) -> Array:
    """Traceable equilibrium ``<J.B>`` [A*T/m^2] via the MHD identity.

    For a VMEC equilibrium the flux-surface-averaged parallel current obeys
    (validated in the Zenodo
    ``convertSfincsToVmecCurrentProfile`` script against VMEC's own
    ``jdotb``)

        <J.B>(s) = [<B^2> dI/ds + mu0 I dp/ds] / (2 pi psi_a)

    with ``I(s) = signgs*(2 pi/mu0)*buco(s)`` [A] (VMEC's
    ``ctor = signgs*(2 pi/mu0)*buco(ns)`` sign convention), ``p`` in Pa and
    ``psi_a = phi(1)/(2 pi)`` [Wb/rad].  In core internal units
    (``fields.pressure`` is ``mu0*Pa``, ``buco`` [T*m]) this reduces to
    ``signgs*(<B^2> buco' + buco p_int') / (mu0 psi_a)``.  Radial derivatives
    are half-mesh central differences (one-sided at the ends), then the
    half-mesh profile is linearly interpolated onto ``surfaces`` (default:
    ``linspace(0.05, 0.95, 16)``, matching
    :func:`redl_geometry_from_state`).

    Derivatives use the last sample at each distinct half-mesh flux label.

    Agrees with the wout-engine ``jdotb`` (jxbforce.f) to a few 1e-4
    relative on the Zenodo finite-beta optima, no ``bsubs`` port needed.
    """
    if surfaces is None:
        surfaces = np.linspace(0.05, 0.95, 16)
    return _jv_from_half(_half_mesh_fields(state, rt), _as_1d(surfaces))



# ===========================================================================
# f_boot objective (simsopt VmecRedlBootstrapMismatch)
# ===========================================================================


class RedlBootstrapMismatch:
    """Normalized ``<J.B>_vmec`` vs ``<J.B>_Redl`` mismatch (paper ``f_boot``).

    Residual vector (simsopt ``VmecRedlBootstrapMismatch.residuals``
    verbatim)::

        R_j = (Jv(s_j) - Jr(s_j)) / sqrt(sum_k (Jv(s_k) + Jr(s_k))**2)

    over the geometry ``surfaces``, so ``sum(R**2)`` is the paper's

        f_boot = int ds [<J.B>_vmec - <J.B>_Redl]^2
                 / int ds [<J.B>_vmec + <J.B>_Redl]^2

    (bounded by 1; the denominator depends on the dofs, the simsopt/paper
    self-normalizing convention, kept as is).  Dual-lane shape mirroring
    :class:`~vmex.core.optimize.QuasisymmetryRatioResidual`:

    - :meth:`J`/:meth:`residuals` (wout lane, FD-only): ``Jr`` from
      :func:`redl_geometry_from_wout`, ``Jv`` from the wout ``jdotb``
      (jxbforce.f) interpolated onto ``surfaces``, simsopt parity.
    - :meth:`residuals_state` (traceable lane): one
      :func:`_half_mesh_fields` pass feeds both the Redl geometry and the
      MHD-identity ``Jv``, so the term composes with
      ``least_squares(jac="implicit")`` (profiles fixed, geometry traced).

    ``helicity_n`` is 0 for QA, -1/+1 for QH (units of ``nfp``, simsopt
    convention).  Default ``surfaces``: ``linspace(0.05, 0.95, 16)``
    (interior only, never sample ``s -> 1``).  Usage as
    an objective term (target 0; the normalization already scales it)::

        terms = [(qs.residuals_state, 0.0, 1.0),
                 (boot.residuals_state, 0.0, w_boot), ...]
    """

    name = "f_boot"

    def __init__(
        self,
        profiles: KineticProfiles,
        helicity_n: int,
        surfaces=None,
        *,
        ntheta: int = 64,
        nphi: int = 65,
        n_lambda: int = N_LAMBDA,
    ):
        self.profiles = profiles
        self.helicity_n = int(helicity_n)
        self.surfaces = np.atleast_1d(np.asarray(
            np.linspace(0.05, 0.95, 16) if surfaces is None else surfaces,
            dtype=float))
        self.ntheta = int(ntheta)
        self.nphi = int(nphi)
        self.n_lambda = int(n_lambda)

    @staticmethod
    def _residual_vector(jv: Array, jr: Array) -> jnp.ndarray:
        denom_sq = jnp.sum((jv + jr) ** 2)
        tiny = jnp.asarray(jnp.finfo(jnp.asarray(denom_sq).dtype).tiny)
        return (jv - jr) / jnp.sqrt(jnp.maximum(denom_sq, tiny))

    # -- wout-table evaluation (simsopt parity; FD lane) -----------------------

    def current_profiles(self, wout) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Return ``(s, <J.B>_VMEX, <J.B>_Redl)`` for reporting and plots."""
        wout = getattr(wout, "wout", wout)
        if isinstance(wout, (str, Path)):
            wout = read_wout(wout)
        surfaces = _as_1d(self.surfaces)
        geom = redl_geometry_from_wout(wout, surfaces, ntheta=self.ntheta,
                                       nphi=self.nphi, n_lambda=self.n_lambda)
        jr, _ = j_dot_B_redl(self.profiles, geom, self.helicity_n)
        s_full = jnp.asarray(normalized_flux_nodes(wout.phi, wout.phipf)[0])
        jv = jnp.interp(surfaces, s_full,
                        _as_1d(np.asarray(wout.jdotb, dtype=float)))
        return surfaces, jv, jr

    def residuals(self, wout) -> jnp.ndarray:
        """Residual vector from a wout-like object / path / ``Equilibrium``."""
        _surfaces, jv, jr = self.current_profiles(wout)
        return self._residual_vector(jv, jr)

    def profile(self, wout) -> jnp.ndarray:
        """Per-surface squared residuals (``sum = total``)."""
        r = self.residuals(wout)
        return r * r

    def total(self, wout) -> Array:
        """Scalar ``f_boot = sum(residuals**2)``."""
        r = self.residuals(wout)
        return jnp.sum(r * r)

    def J(self, eq) -> jnp.ndarray:
        """Objective-term entry point for :func:`~vmex.core.optimize.least_squares`."""
        return self.residuals(eq)

    __call__ = J  # the instance itself can be an objective term

    # -- traceable (state, runtime) evaluation --------------------------------

    def residuals_state(self, state: SpectralState, rt: SolverRuntime) -> jnp.ndarray:
        """Traceable residual vector (implicit lane; ``sum(r**2) = total_state``).

        Same ``R_j`` with ``Jr`` from :func:`redl_geometry_from_state` and
        ``Jv`` from :func:`vmec_j_dot_B`, one shared field-chain pass.
        Agrees with :meth:`residuals` at discretization level (solver
        internal grid + the identity ``Jv`` vs the 64x65 wout synthesis +
        jxbforce ``jdotb``).
        """
        surfaces = _as_1d(self.surfaces)
        hm = _half_mesh_fields(state, rt)
        geom = _geometry_from_half(hm, surfaces, n_lambda=self.n_lambda)
        jr, _ = j_dot_B_redl(self.profiles, geom, self.helicity_n)
        jv = _jv_from_half(hm, surfaces)
        return self._residual_vector(jv, jr)

    def profile_state(self, state: SpectralState, rt: SolverRuntime) -> Array:
        """Traceable per-surface squared residuals."""
        r = self.residuals_state(state, rt)
        return r * r

    def total_state(self, state: SpectralState, rt: SolverRuntime) -> Array:
        """Traceable scalar ``f_boot``."""
        r = self.residuals_state(state, rt)
        return jnp.sum(r * r)


# ===========================================================================
# Fixed-boundary Picard self-consistency loop (secondary lane)
# ===========================================================================


@dataclass(frozen=True)
class BootstrapPicardResult:
    """Outcome of :func:`self_consistent_bootstrap`.

    ``input`` is the deck used for ``equilibrium``, with its final
    ``AC``/``CURTOR``; refits use ``ncurr=1``, ``pcurr_type="power_series"``.
    ``equilibrium`` is the last solved
    :class:`~vmex.core.optimize.Equilibrium`; ``history`` is one dict per
    iteration (``curtor``, ``delta``, ``f_boot``).  ``delta`` is the
    self-consistency error ``max|I'_Redl - I'_applied| / max|I'_Redl|``
    between the Redl-implied and the currently applied current profile.
    """

    input: VmecInput
    equilibrium: Any
    converged: bool
    iterations: int
    history: tuple


def _picard_dds_matrix(ns: int, ds: float) -> np.ndarray:
    """4th-order d/ds collocation matrix on ``linspace(0, 1, ns)`` (host).

    Verbatim port of the finite-difference matrix of the Zenodo
    ``convertSfincsToVmecCurrentProfile`` script (centered 5-point interior
    stencil, one-sided 5-point rows at both boundaries); requires
    ``ns >= 5``.
    """
    dds = (np.diag(1.0 / (12 * ds) * np.ones(ns - 2), -2)
           - np.diag(2.0 / (3 * ds) * np.ones(ns - 1), -1)
           + np.diag(2.0 / (3 * ds) * np.ones(ns - 1), 1)
           - np.diag(1.0 / (12 * ds) * np.ones(ns - 2), 2))
    dds[0, :5] = np.array([-25.0 / 12, 4.0, -3.0, 4.0 / 3, -1.0 / 4]) / ds
    dds[1, :5] = np.array([-1.0 / 4, -5.0 / 6, 3.0 / 2, -1.0 / 2, 1.0 / 12]) / ds
    dds[-1, -5:] = np.array([1.0 / 4, -4.0 / 3, 3.0, -4.0, 25.0 / 12]) / ds
    dds[-2, -5:] = np.array([-1.0 / 12, 1.0 / 2, -3.0 / 2, 5.0 / 6, 1.0 / 4]) / ds
    return dds


def self_consistent_bootstrap(
    inp: VmecInput,
    profiles: KineticProfiles,
    helicity_n: int,
    *,
    n_iter: int = 10,
    tol: float = 1e-3,
    relax: float = 1.0,
    degree: int = 12,
    s_eval=None,
    solve_kwargs: dict | None = None,
    current_model=None,
    initial_state=None,
    verbose: bool = False,
) -> BootstrapPicardResult:
    """Fixed-boundary Picard iteration to a bootstrap-consistent current profile.

    The Zenodo ``convertSfincsToVmecCurrentProfile`` "smooth method" with
    the Redl ``<J.B>`` in place of SFINCS, the self-consistent iteration of
    Landreman, Buller & Drevlak (2022) (secondary lane).  Host-side loop (no
    AD through it):

    1. solve the equilibrium (hot-restarted from the previous iterate);
    2. ``Jr = j_dot_B_redl(profiles, redl_geometry_from_wout(...))`` on the
       interior ``s_eval`` grid (default ``linspace(0.02, 0.98, 49)``),
       pinned to 0 at ``s = 0, 1`` and interpolated onto the full mesh;
    3. invert the section-6.2 identity for the enclosed current: solve
       ``[<B^2> d/ds + mu0 dp/ds] I = 2 pi psi_a Jr`` with ``I(0) = 0``
       (dense collocation solve, :func:`_picard_dds_matrix`), then recompute
       the *smooth* ``dI/ds = (2 pi psi_a Jr - mu0 I dp/ds)/<B^2>``;
    4. under-relax ``I' <- (1 - relax) I'_prev + relax I'_new``, refit the
       VMEC ``AC`` power series (``numpy.polynomial.polyfit``, ascending.
       ``pcurr_type="power_series"`` parameterizes ``I'``) and set
       ``CURTOR = I(1)``;
    5. stop when ``delta = max|I'_new - I'_applied| / max|I'_new| <= tol``.

    ``relax = 1.0`` is the plain fixed point (paper expectation: <= 5
    iterations at beta <= 2.5%); use ``relax = 0.5`` when the current
    dominates iota (e.g. tokamaks / the beta = 5% QH), where the
    ``<J.B> ~ 1/iota ~ 1/I`` feedback makes the undamped map marginally
    stable.  ``degree`` is clipped to ``ns - 2``.  The first solve uses
    ``inp``'s own current settings (any ``pcurr_type``); every refit
    switches to ``ncurr=1`` + ``power_series``.

    ``current_model(equilibrium, s_eval, jr)`` replaces the Redl ``<J.B>``
    ``jr`` [A T/m^2] on ``s_eval`` in step 2, e.g. by a kinetic calculation
    on the solved equilibrium; the loop then converges to that current.
    ``initial_state`` hot-starts the first solve.
    """
    from . import optimize as opt

    solve_kwargs = dict(solve_kwargs or {})
    if n_iter < 1:
        raise ValueError("n_iter must be positive")
    if s_eval is None:
        s_eval = np.linspace(0.02, 0.98, 49)
    s_eval = np.atleast_1d(np.asarray(s_eval, dtype=float))
    relax = float(relax)
    if not 0.0 < relax <= 1.0:
        raise ValueError(f"relax must be in (0, 1], got {relax}")

    mismatch = RedlBootstrapMismatch(profiles, helicity_n,
                                     surfaces=np.clip(s_eval, 0.05, 0.95))
    history: list[dict] = []
    state = initial_state
    dIds_applied = None   # I'(s_full) currently driving the equilibrium
    eq = None
    converged = False

    for it in range(int(n_iter)):
        try:
            eq = opt.solve_equilibrium(inp, initial_state=state, **solve_kwargs)
        except Exception:
            if state is None:
                raise
            eq = opt.solve_equilibrium(inp, **solve_kwargs)  # cold fallback
        state = eq.state
        w = eq.wout
        ns = int(w.ns)
        if ns < 5:
            raise ValueError("self_consistent_bootstrap requires ns >= 5")
        s_full = np.linspace(0.0, 1.0, ns)
        ds = s_full[1] - s_full[0]
        s_half = normalized_flux_nodes(w.phi, w.phipf)[1]
        keep = np.r_[np.diff(s_half) > 0, True]
        s_half = s_half[keep]
        if s_half.size < 2:
            raise ValueError("Pressure gradients require two distinct half-mesh flux labels")

        geom = redl_geometry_from_wout(w, s_eval)
        jr, _ = j_dot_B_redl(profiles, geom, helicity_n)
        if current_model is not None:
            jr = current_model(eq, s_eval, jr)
        jr_full = np.interp(s_full, np.concatenate([[0.0], s_eval, [1.0]]),
                            np.concatenate([[0.0], np.asarray(jr), [0.0]]))
        fsa_B2_full = np.interp(s_full, s_eval, np.asarray(geom.fsa_B2))

        pres = np.asarray(w.pres, dtype=float)[1:]                # Pa, half mesh
        # The Picard matrix and AC fit use a uniform flux grid, unlike the VMEC mesh.
        dp_half = np.gradient(pres[keep], s_half)
        dpds = np.interp(s_full, s_half, dp_half)
        psi_a = float(np.asarray(w.phi)[-1]) / (2.0 * np.pi)

        dds = _picard_dds_matrix(ns, ds)
        matrix = (np.diag(fsa_B2_full) @ dds + np.diag(MU0 * dpds)) / (2 * np.pi * psi_a)
        matrix[0, :] = 0.0
        matrix[0, 0] = 1.0
        rhs = jr_full.copy()
        rhs[0] = 0.0
        I_solve = np.linalg.solve(matrix, rhs)
        dIds_new = (jr_full * 2 * np.pi * psi_a - MU0 * I_solve * dpds) / fsa_B2_full

        scale = max(float(np.max(np.abs(dIds_new))), np.finfo(float).tiny)
        delta = (np.inf if dIds_applied is None
                 else float(np.max(np.abs(dIds_new - dIds_applied))) / scale)
        f_boot = float(mismatch.total(w))
        history.append(dict(curtor=float(inp.curtor), delta=delta, f_boot=f_boot))
        if verbose:
            print(f"[self_consistent_bootstrap] it {it}: curtor={inp.curtor:.6e} "
                  f"delta={delta:.3e} f_boot={f_boot:.3e}", flush=True)
        if delta <= float(tol):
            converged = True
            break
        if it + 1 == int(n_iter):
            break  # Return the solved deck, not an unevaluated next iterate.

        dIds_use = (dIds_new if dIds_applied is None
                    else (1.0 - relax) * dIds_applied + relax * dIds_new)
        deg = int(min(int(degree), ns - 2))
        coeffs = np.polynomial.polynomial.polyfit(s_full, dIds_use, deg)
        ac = np.zeros(max(21, deg + 1))
        ac[:deg + 1] = coeffs
        curtor = float(np.trapezoid(dIds_use, s_full))
        inp = dataclasses.replace(inp, ncurr=1, pcurr_type="power_series",
                                  ac=ac, curtor=curtor)
        dIds_applied = dIds_use

    return BootstrapPicardResult(
        input=inp, equilibrium=eq, converged=converged,
        iterations=len(history), history=tuple(history))


#: Default drift-kinetic grid for :func:`dkx_bootstrap_current`.
DEFAULT_DKX_RESOLUTION: dict[str, int] = {
    "Ntheta": 13,
    "Nzeta": 31,
    "Nxi": 40,
    "Nx": 5,
    "NL": 4,
}


def bootstrap_rms_mismatch(j_vmex, j_model) -> float:
    """Relative RMS difference ``rms(j_vmex - j_model) / rms(j_model)``."""
    jv = np.asarray(j_vmex, dtype=float)
    jm = np.asarray(j_model, dtype=float)
    if jv.shape != jm.shape or jv.size == 0:
        raise ValueError("j_vmex and j_model must be non-empty arrays with the same shape")
    denom = float(np.mean(jm**2))
    if not (np.all(np.isfinite(jv)) and np.all(np.isfinite(jm)) and np.isfinite(denom) and denom > 0.0):
        raise RuntimeError("a current is zero or not finite")
    return float(np.sqrt(np.mean((jv - jm) ** 2) / denom))


def kinetic_profiles_from_pressure(inp: VmecInput, ne_coeffs) -> KineticProfiles:
    """Profiles with ``Te = Ti = p / (2 e ne)`` that reproduce the deck's pressure.

    ``ne_coeffs`` [m^-3] are polynomial coefficients in ``s``, lowest order
    first. The deck needs ``PMASS_TYPE = 'power_series'``, ``GAMMA = 0``,
    ``BLOAT = 1`` and ``SPRES_PED = 1``, and ``ne`` must divide its pressure
    polynomial. Any other deck raises ``ValueError``.
    """
    if (inp.pmass_type.strip().lower() != "power_series" or inp.gamma != 0.0
            or inp.bloat != 1.0 or inp.spres_ped < 1.0):
        raise ValueError("the deck's pressure is not a plain power series: pass KineticProfiles yourself")
    pressure = np.trim_zeros(inp.pres_scale * np.asarray(inp.am, dtype=float), "b")
    ne = np.trim_zeros(np.atleast_1d(np.asarray(ne_coeffs, dtype=float)), "b")
    if pressure.size == 0 or ne.size == 0:
        raise ValueError("the pressure and the density must not be zero")
    temperature, rest = np.polynomial.polynomial.polydiv(pressure, 2 * ELEMENTARY_CHARGE * ne)
    if np.max(np.abs(rest)) > 1e-10 * np.max(np.abs(pressure)):
        raise ValueError("the density does not divide the deck's pressure polynomial: choose other ne_coeffs")
    return KineticProfiles(ne, temperature, temperature)


def _validate_dkx_surfaces(surfaces, *, strictly_increasing: bool = False) -> np.ndarray:
    arr = np.asarray(surfaces, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("surfaces must be a non-empty 1-D sequence of interior flux labels in (0, 1)")
    if not np.all(np.isfinite(arr)) or np.any((arr <= 0.0) | (arr >= 1.0)):
        raise ValueError("surfaces must be finite values strictly inside (0, 1)")
    if strictly_increasing and np.any(np.diff(arr) <= 0.0):
        raise ValueError("surfaces must be strictly increasing for PCHIP interpolation")
    return arr


def _per_surface(value, count: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(count, float(arr), dtype=float)
    if arr.shape != (count,):
        raise ValueError(f"{name} must be a scalar or have length {count}, got shape {arr.shape}")
    return arr


def dkx_bootstrap_current(
    equilibrium,
    profiles: KineticProfiles,
    surfaces,
    *,
    resolution: dict[str, int] | None = None,
    mboz: int = 10,
    nboz: int | None = None,
    er_initial: Any = 0.0,
    er_tol: float = 0.05,
    prescribed_er: Any = None,
    collision_model: str = "fokker_planck",
    spectral_angles: bool = True,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(s, <j.B> [A T/m^2], E_r [kV/m])`` from DKX, one surface at a time.

    DKX solves on the half-mesh surface nearest to each requested one, and
    ``s`` holds the surfaces it used.

    ``collision_model`` is DKX's collision operator. The default
    ``"fokker_planck"`` is the full linearized Fokker-Planck operator, which
    conserves momentum and is DKX's choice for the bootstrap current.
    ``"pas+momentum_correction"`` is an approximation that needs
    ``prescribed_er``. ``"pas"`` is pitch-angle scattering alone: it does not
    conserve momentum and its current is biased, often far too large.

    Solves for the ambipolar ``E_r`` when ``prescribed_er is None`` (starting from
    ``er_initial``, scalar or per-surface), or evaluates at ``prescribed_er``.
    Requires the optional ``dkx`` extra (``pip install "vmex[neoclassical]"``).
    """
    s_arr = _validate_dkx_surfaces(surfaces)
    try:
        from dkx.bootstrap import KineticBootstrapMismatch
    except ImportError as error:
        raise ImportError(
            'dkx_bootstrap_current requires DKX: pip install "vmex[neoclassical]"'
        ) from error

    residuals = [float(getattr(equilibrium.wout, name)) for name in ("fsqr", "fsqz", "fsql")]
    ftol = float(np.ravel(equilibrium.inp.ftol_array)[-1])
    if not (
        equilibrium.result.converged
        and all(np.isfinite(x) and 0.0 <= x <= ftol for x in residuals)
    ):
        raise RuntimeError(f"the equilibrium did not reach its force tolerance: {residuals}")

    grid = dict(DEFAULT_DKX_RESOLUTION if resolution is None else resolution)
    boz_m = int(grid.pop("mboz", mboz))
    boz_n = boz_m if nboz is None else int(nboz)
    er_guess = _per_surface(er_initial, s_arr.size, "er_initial")
    er_fixed = None if prescribed_er is None else _per_surface(prescribed_er, s_arr.size, "prescribed_er")

    state, runtime = equilibrium.state, equilibrium.runtime
    minor_radius = float(equilibrium.wout.Aminor_p)
    used, currents, fields = [], [], []
    for i, s in enumerate(s_arr):
        field = (
            dict(ambipolar=True, er_initial=float(er_guess[i]), er_tol=float(er_tol))
            if er_fixed is None
            else dict(er_kV_per_m=float(er_fixed[i]))
        )
        kinetic = KineticBootstrapMismatch(
            profiles,
            (float(s),),
            resolution=grid,
            minor_radius=minor_radius,
            spectral_angles=bool(spectral_angles),
            mboz=boz_m,
            nboz=boz_n,
            collision_model=collision_model,
            **field,
        )
        roots = None
        if er_fixed is None:
            roots = kinetic.roots(state, runtime)
            if kinetic.unconverged:
                raise RuntimeError(f"no ambipolar E_r found at s = {float(s)}")
        s_row, _, j_row = kinetic.current_profiles(state, runtime, roots=roots)
        s_val, j_val = float(s_row[0]), float(j_row[0])
        er_val = float(roots[0][0]) if er_fixed is None else float(er_fixed[i])
        if verbose:
            print(f"  s = {s_val:.3f}: E_r {er_val:+.3f} kV/m, DKX <j.B> {j_val / 1e3:+.3f} kA T/m^2")
        if not np.isfinite([j_val, er_val]).all() or j_val == 0.0:
            raise RuntimeError(f"the DKX solve failed at s = {float(s)}")
        used.append(s_val)
        currents.append(j_val)
        fields.append(er_val)
    return np.asarray(used), np.asarray(currents), np.asarray(fields)


def dkx_current_model(
    profiles: KineticProfiles,
    surfaces,
    *,
    resolution: dict[str, int] | None = None,
    mboz: int = 10,
    nboz: int | None = None,
    er_initial: Any = 0.0,
    er_tol: float = 0.05,
    collision_model: str = "fokker_planck",
    spectral_angles: bool = True,
    verbose: bool = False,
):
    """Return a ``current_model`` callable for :func:`self_consistent_bootstrap`.

    Evaluates :func:`dkx_bootstrap_current` on ``surfaces`` and interpolates from
    the surfaces DKX used onto the Picard radial grid with a monotone cubic
    (PCHIP) pinned to 0 at ``s = 0`` and ``s = 1``. ``collision_model`` is the
    operator documented there, full Fokker-Planck by default.
    """
    from scipy.interpolate import PchipInterpolator

    s_arr = _validate_dkx_surfaces(surfaces, strictly_increasing=True)

    def _model(equilibrium, s_eval, _redl_jr):
        s_used, j_dkx, _ = dkx_bootstrap_current(
            equilibrium,
            profiles,
            s_arr,
            resolution=resolution,
            mboz=mboz,
            nboz=nboz,
            er_initial=er_initial,
            er_tol=er_tol,
            collision_model=collision_model,
            spectral_angles=spectral_angles,
            verbose=verbose,
        )
        if np.any(np.diff(s_used) <= 0.0):
            raise ValueError("two surfaces fall on the same half-mesh point: refine ns or spread them")
        return PchipInterpolator(np.r_[0.0, s_used, 1.0], np.r_[0.0, j_dkx, 0.0])(s_eval)

    return _model
