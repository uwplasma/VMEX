"""Turbulence-proxy optimization objectives via GKX.

Wires the gyrokinetic turbulence proxies of `GKX
<https://github.com/uwplasma/GKX>`_ (uwplasma; JAX-native Hermite-Laguerre
flux-tube solver; PyPI ``gkx``) to converged ``(SpectralState, SolverRuntime)`` pairs, in
two layers:

1. **Geometry adapter**, :func:`gk_fieldline_geometry` samples one field
   line of the converged interior solution and emits the flux-tube
   geometry contract of ``gkx.geometry.flux_tube_contract.flux_tube_geometry_from_mapping``
   (``bmag``, ``gradpar``, ``gds2/gds21/gds22``, ``gbdrift/gbdrift0``,
   ``cvdrift/cvdrift0``, ``bgrad``, …) in GX normalization, with GS2's
   magnetic drifts (see the scope notes) and the radial drift sign described
   below. The adapter uses the conventions of the
   ballooning objective in :mod:`vmex.core.stability`, whose spectral
   point-evaluation machinery is reused here, extended with the
   ``grad s``/``grad psi`` metric and drift projections.  Exact trig sums
   + JAX AD throughout: jit/grad-transparent, no gkx import.  The read-only
   :func:`gk_fieldline_geometry_from_wout` route evaluates the same contract
   from any compatible WOUT without reconstructing or re-solving a state.

2. **Objective wrappers**, thin two-positional ``(state, runtime)``
   callables around the proxies GKX itself promotes for VMEX-side
   optimization (its ``VMEXTransportObjectiveConfig`` kinds, docs
   ``stellarator_optimization.rst``), composing with
   :func:`vmex.core.optimize.least_squares`:

   - :func:`turbulent_growth_rate`, kind ``"growth"``: dominant linear
     ITG/TEM-branch growth rate ``gamma`` on the sampled flux tube.
     Traceable in both AD modes (``jac=None`` and ``jac="implicit"``).
   - :func:`quasilinear_flux_proxy`, kind ``"quasilinear_flux"``: the
     mixing-length quasilinear heat-flux proxy
     ``gamma * W_Q / k_perp_eff^2``.
   - :func:`turbulence_objective_vector`, the underlying ordered
     ``SOLVER_OBJECTIVE_NAMES`` vector
     (:data:`TURBULENCE_OBJECTIVE_NAMES`).

   Every wrapper differentiates in forward and reverse mode through GKX's
   implicit eigenpair rule (``gkx.objectives.eigen.dominant_eigenpair``):
   one dense ``eig`` and one bordered LU per Jacobian, and one operator JVP
   at the eigenvector per column, so they compose with ``jac="implicit"``.
   Traceability is validated in ``tests/test_turbulence.py``.

The heavy dependency is optional: only the objective wrappers import
``gkx`` (``pip install 'vmex[turbulence]'``; its ``solvax`` pin is satisfied API-wise by
the in-house solvax's ``gmres``/``tridiagonal_solve``/``chunked_jacfwd``).
The geometry adapter works without it.

Scope notes
-----------
- Symmetric and ``lasym`` states both, through the shared parity-complete
  field-line geometry (:func:`vmex.core.stability._surface_closures`).  Both
  are checked against simsopt's ``vmec_fieldlines``, which carries the same
  sine-parity families.
- ``|B|`` here is the exact spectral field of the equilibrium geometry, while
  ``vmec_fieldlines`` reads the wout ``bmnc`` Nyquist table.  Those differ by
  the ``|B|`` content above the Nyquist band -- on ``li383_low_res`` the top
  two ``m`` bands alone carry 0.34% of the table -- and the drifts take a
  radial derivative of it, so ``gbdrift``/``cvdrift`` sit ~3% apart while
  ``gradpar`` and the pressure term agree to 1e-3.  Neither is wrong; they are
  different quantities, and the parity test encodes exactly that split.
- Surfaces need ``iota != 0`` (field-line parameterization divides by iota).
- The flux tube covers one poloidal turn ``theta in [-pi, pi)`` (the solver
  z-grid convention of ``gkx.core_grid.build_spectral_grid``); the
  parallel boundary is handled by GKX's twist-shift machinery from
  the emitted ``q``/``s_hat``/``nfp``.
- The four drifts of the mapping are GS2's (and SIMSOPT's), twice what GKX's
  operator takes. :func:`flux_tube_geometry` halves them, and only there; a
  caller that passes the mapping to GKX itself has to do the same.
- The radial drifts use the GX sign with the same radial basis as
  ``gds21`` and signed ``psi = s * psi_edge``. This reverses both
  ``gbdrift0`` and ``cvdrift0`` relative to SIMSOPT 1.11.1
  ``vmec_fieldlines``. The radial terms vanish at zero radial wavenumber.
- The scalar metadata ``epsilon`` and ``R0`` carry GKX's meaning of those
  keys -- the meaning it applies when it writes run artifacts
  (``aminor = epsilon * R0``, ``a_ref``, ``rmaj``) and in its analytic model
  ``|B| = B0 / (1 + epsilon cos theta)``.  ``epsilon`` is the field-line
  ``|B|`` modulation depth ``(max|B| - min|B|) / (max|B| + min|B|)``
  (:func:`b_modulation_depth`): exactly that model's ``epsilon``, and the
  local inverse aspect ratio ``r / R0`` of a ``1/R`` tokamak field.  ``R0``
  is the wout ``Rmajor_p`` (``volume_p / (2 pi <area>)``, metres), not
  ``L_ref``.  :func:`vmex.mirror.gk_closed_fieldline_geometry` exports the
  same two definitions (there ``R0 = L_axis / (2 pi)``, the same volume
  identity), so the lanes never split on either key.  Neither enters GKX's
  solver.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .solver import SolverRuntime, SpectralState
from .statephysics import _field_line_frame, aspect_ratio
from .stability import (
    _ballooning_context, _pest_lambda, _surface_closures,
    _surface_tables, _theta_vmec_from_pest,
    _validate_surface_index,
)

__all__ = [
    "GK_GEOMETRY_FIELDS",
    "TURBULENCE_OBJECTIVE_NAMES",
    "gk_fieldline_geometry",
    "gk_fieldline_geometry_from_wout",
    "flux_tube_geometry",
    "b_modulation_depth",
    "turbulence_objective_vector",
    "turbulent_growth_rate",
    "quasilinear_flux_proxy",
]

Array = Any

#: Field-line array fields of the GKX flux-tube geometry contract
#: (``gkx.geometry.flux_tube_contract._ARRAY_FIELDS``).
GK_GEOMETRY_FIELDS = (
    "theta", "gradpar", "bmag", "bgrad", "gds2", "gds21", "gds22",
    "cvdrift", "gbdrift", "cvdrift0", "gbdrift0",
)

#: Ordered observables of :func:`turbulence_objective_vector`
#: (``gkx.objectives.core.SOLVER_OBJECTIVE_NAMES``).
TURBULENCE_OBJECTIVE_NAMES = (
    "gamma",
    "omega",
    "kperp_eff2",
    "linear_heat_flux_weight",
    "linear_particle_flux_weight",
    "mixing_length_heat_flux_proxy",
)


def _gkx():
    """Import GKX, or raise ImportError naming the install command.

    The geometry adapter :func:`gk_fieldline_geometry` works without it.
    """
    from .._compat import require_optional

    require_optional("gkx", "the turbulence objectives")
    import gkx

    return gkx


# ---------------------------------------------------------------------------
# Field-line point geometry (the ballooning set plus the grad-s
# projections the GK metric and drift arrays need)
# ---------------------------------------------------------------------------


def _make_gk_point_fn(m: Array, xn: Array, tabs: dict, iota: Array,
                      diota: Array, phipf_j: Array):
    """Point-evaluation closure for one flux surface (GK geometry set).

    Built on :func:`vmex.core.stability._surface_closures` and
    :func:`vmex.core.statephysics._field_line_frame`, so the sine-parity
    spectra of an asymmetric state reach this lane from one implementation.
    Returns at ``q = (t, theta, phi)`` with ``t = s - s_j`` (evaluated at
    ``t = 0``), and ``phi_rel = phi - zeta0`` carrying the secular shear term
    of ``grad alpha``, the tuple

    ``(|B|, B^phi, |grad alpha|^2, grad alpha . grad s, |grad s|^2,
    B x grad|B| . grad alpha, B x grad|B| . grad s, B . grad|B|)``.
    """
    pos_fn, lam_fn, _, modb_fn, _ = _surface_closures(
        m, xn, tabs, iota, diota, phipf_j)

    def point(q: Array, phi_rel: Array):
        f = _field_line_frame(pos_fn, lam_fn, modb_fn, q, iota=iota, diota=diota,
                              phipf_j=phipf_j, phi_rel=phi_rel)
        grad_alpha, grad_s = f["grad_alpha"], f["dual"][0]
        b_cross_gradb = jnp.cross(f["B"], f["grad_modB"])
        return (f["modB"], f["b_sup_phi"],
                grad_alpha @ grad_alpha, grad_alpha @ grad_s, grad_s @ grad_s,
                b_cross_gradb @ grad_alpha, b_cross_gradb @ grad_s,
                f["B"] @ f["grad_modB"])

    return point


def _resolve_surface(s_index, s, flux):
    """Bracket a physical flux on the interior rows of a possibly stretched mesh."""
    ns = len(flux)
    if s is None:
        if s_index is None:
            s_index = min(max(int(round(0.6 * (ns - 1))), 2), ns - 2)
        return _validate_surface_index(s_index, ns), None
    if s_index is not None:
        raise ValueError("pass s or s_index, not both")
    target = jnp.asarray(s, dtype=flux.dtype)
    tol = 8 * jnp.finfo(flux.dtype).eps
    valid = (target >= flux[2] - tol) & (target <= flux[-2] + tol)
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ValueError(f"s = {s} lies outside the interior surfaces of this ns = {ns} grid")
    j = jnp.clip(jnp.searchsorted(flux, target + tol, side="right") - 1, 2, ns - 2)
    # Take the right derivative at a knot, or the left at the last interior
    # row. With only one interior row the interpolant is constant.
    k = jnp.where(j == ns - 2, jnp.maximum(j - 1, 2), j + 1)
    delta = target - flux[j]
    # Snap roundoff to the indexed value without erasing its flux tangent.
    delta -= jax.lax.stop_gradient(jnp.where(jnp.abs(delta) <= tol, delta, 0.))
    weight = delta / jnp.where(k == j, 1., flux[k] - flux[j])
    return j, (k, jnp.where(valid, weight, jnp.nan))


def _surface(ctx: dict, j, bracket) -> dict:
    """Convert each local Taylor expansion to normalized flux before interpolation."""
    hs, iotas, pres = ctx["hs"], ctx["iotas"], ctx["pres"]
    slope = ctx["phipf"] / ctx["psi_edge"]

    def at(k):
        # For mesh coordinate x and flux s(x), f_ss = (f_xx - f_s s_xx) / s_x².
        # Row two of each table stores half the second derivative.
        d = slope[k]
        if not isinstance(d, jax.core.Tracer) and not float(d) > 0.:
            raise ValueError("Field-line geometry requires positive normalized flux slope")
        d = jnp.where(d > 0., d, jnp.nan)
        curvature = (slope[k + 1] - slope[k - 1]) / (2 * hs)

        def transform(tab):
            first = tab[1] / d
            return jnp.stack([tab[0], first, (tab[2] - 0.5 * first * curvature) / d**2])

        return {
            "tabs": jax.tree.map(transform, _surface_tables(ctx, k)),
            "iota": 0.5 * (iotas[k] + iotas[k + 1]),
            "diota": (iotas[k + 1] - iotas[k]) / (hs * d),
            "dpres": (pres[k + 1] - pres[k]) / (hs * d),
            "phipf": ctx["psi_edge"],
            "s": ctx["flux"][k],
        }

    surface = at(j)
    if bracket is None:
        return surface
    k, w = bracket
    other = at(k)
    return jax.tree.map(lambda a, b: (1.0 - w) * a + w * b, surface, other)


def _line_arrays(ctx: dict, surface: dict, alpha: float, zeta0: float, x: Array):
    """Raw point-geometry tuple along the field line at PEST angles ``alpha + x``."""
    tabs, iota = surface["tabs"], surface["iota"]
    point = _make_gk_point_fn(ctx["m"], ctx["xn"], tabs, iota,
                              surface["diota"], surface["phipf"])
    theta_star = alpha + x
    phi = zeta0 + x / iota                 # field line: theta* = alpha + iota (phi - zeta0)
    lmns0, lmnc0 = _pest_lambda(tabs)
    theta_v = _theta_vmec_from_pest(theta_star, phi, lmns0, ctx["m"], ctx["xn"], lmnc0)
    q = jnp.stack([jnp.zeros_like(theta_v), theta_v, phi], axis=-1)
    return jax.vmap(point)(q, phi - zeta0)


# ---------------------------------------------------------------------------
# Geometry adapter
# ---------------------------------------------------------------------------


def b_modulation_depth(bmag: Array) -> Array:
    """``(max|B| - min|B|) / (max|B| + min|B|)`` along a sampled field line.

    The ``epsilon`` of the flux-tube contract, shared by
    :func:`gk_fieldline_geometry` and
    :func:`vmex.mirror.gk_closed_fieldline_geometry`.  GKX's analytic
    geometry is ``|B| = B0 / (1 + epsilon cos theta)`` with ``epsilon`` the
    inverse aspect ratio, and GKX writes ``aminor = epsilon * R0`` into its
    run artifacts; this depth *is* that ``epsilon`` for that model and for any
    ``1/R`` field, and, unlike ``r / R0``, it exists on a straight mirror.
    The field-line mirror ratio is ``max|B| / min|B| = (1 + eps) / (1 - eps)``.
    Hard max/min, smooth almost everywhere (ties aside) -- the same depth
    :func:`vmex.core.optimize.mirror_ratio` takes over a whole surface.
    """
    bmax, bmin = jnp.max(bmag), jnp.min(bmag)
    return (bmax - bmin) / (bmax + bmin)


def _gk_fieldline_geometry_from_context(
    ctx: dict,
    *,
    nfp: int,
    s_index: int | None = None,
    s: float | None = None,
    alpha: float = 0.0,
    zeta0: float = 0.0,
    ntheta: int = 32,
    equal_arc: bool = True,
    arc_oversample: int = 4,
) -> dict:
    """Flux-tube geometry mapping from a normalized spectral context.

    Returns the in-memory geometry contract consumed by
    ``gkx.geometry.flux_tube_contract.flux_tube_geometry_from_mapping`` (keys
    :data:`GK_GEOMETRY_FIELDS` plus ``grho``/``jacobian`` and the scalar
    metadata ``q``, ``s_hat``, ``epsilon``, ``R0``, ``B0``, ``alpha``,
    ``nfp``), using GX normalization and radial drift sign.
    Here ``L_ref`` is the effective minor radius and
    ``B_ref = 2 |psi_edge| / L_ref^2`` (identical to
    :mod:`vmex.core.stability`).  ``epsilon`` is the field-line ``|B|``
    modulation depth (:func:`b_modulation_depth`) and ``R0`` the wout
    ``Rmajor_p`` in metres -- GKX's meaning of both keys (module notes).  A
    ``"vmex"`` sub-dict carries diagnostics used by the parity tests
    (``dp_drho``, ``gradpar_profile``, ``L_ref``/``B_ref``/``R_major``, the
    sampled PEST angles, …).  Pure jnp, traceable and differentiable
    w.r.t. ``(state, runtime)``; no gkx import.

    Parameters
    ----------
    s_index:
        Full-mesh surface index in ``[2, ns - 2]``; default near 60 % of the
        mesh interval, independent of the flux remap.
    s:
        Normalized toroidal flux of the tube, instead of ``s_index``: the
        surface data are interpolated linearly between the two bracketing
        full-mesh surfaces, so the tube keeps its physical radius when
        ``ns`` changes (optimization ladders, final re-solves).
    alpha, zeta0:
        Field-line label ``alpha = theta* - iota (phi - zeta0)`` and the
        toroidal angle of the tube center.
    ntheta:
        Parallel samples over one poloidal turn; the emitted ``theta`` is
        ``linspace(-pi, pi, ntheta, endpoint=False)``, exactly the
        GKX solver z grid.
    equal_arc:
        Resample the parallel coordinate so ``b . grad z`` is constant
        (``gradpar`` exactly uniform, GKX's validated contract).
        The coordinate map is built from an ``arc_oversample`` x finer
        quadrature of ``1/gradpar``; geometry values are exact spectral
        evaluations at the mapped points (only the map itself is
        interpolated).  ``equal_arc=False`` samples uniformly in the PEST
        angle instead (stability.py's grid; ``gradpar`` then varies along
        the line and downstream use relies on gkx's mean-``gradpar``
        reduction, as in its own VMEC bridge).
    """
    if int(ntheta) < 8:
        raise ValueError("ntheta must be >= 8")
    flux = ctx["flux"]
    increasing = jnp.all(jnp.diff(flux) > 0.)
    if not isinstance(increasing, jax.core.Tracer) and not bool(increasing):
        raise ValueError("Field-line geometry requires increasing normalized flux")
    j, bracket = _resolve_surface(s_index, s, flux)
    dtype = ctx["s"].dtype

    surface = _surface(ctx, j, bracket)
    s_j = jnp.where(increasing, surface["s"], jnp.nan)
    sqrt_s = jnp.sqrt(s_j)
    iota, diota, dpres = surface["iota"], surface["diota"], surface["dpres"]
    shat = -2.0 * s_j * diota / iota                # (r/q) dq/dr, r = L_ref sqrt(s)
    L_ref, B_ref, R_major = ctx["L_ref"], ctx["B_ref"], ctx["R_major"]
    psi_edge, sign_psi = ctx["psi_edge"], ctx["sign_psi"]
    alpha_c = jnp.asarray(alpha, dtype=dtype)
    zeta0_c = jnp.asarray(zeta0, dtype=dtype)

    def gradpar_of(modB: Array, b_sup_phi: Array) -> Array:
        return jnp.abs(L_ref * iota * b_sup_phi / modB)   # L_ref |b . grad theta*|

    theta = jnp.linspace(-jnp.pi, jnp.pi, int(ntheta), endpoint=False, dtype=dtype)
    if equal_arc:
        # Monotone map x(z) with b.grad z constant: z ~ cumulative int dx / gradpar(x).
        nfine = int(arc_oversample) * int(ntheta) + 1
        x_fine = jnp.linspace(-jnp.pi, jnp.pi, nfine, dtype=dtype)
        modB_f, b_sup_phi_f, *_ = _line_arrays(ctx, surface, alpha_c, zeta0_c, x_fine)
        w = 1.0 / gradpar_of(modB_f, b_sup_phi_f)
        dx = x_fine[1] - x_fine[0]
        cum = jnp.concatenate([jnp.zeros((1,), dtype=dtype),
                               jnp.cumsum(0.5 * (w[1:] + w[:-1]) * dx)])
        z_fine = -jnp.pi + 2.0 * jnp.pi * cum / cum[-1]
        x_eval = jnp.interp(theta, z_fine, x_fine)
        gradpar_value = 2.0 * jnp.pi / cum[-1]            # = b.grad z (constant)
    else:
        x_eval = theta
        gradpar_value = None

    (modB, b_sup_phi, gaa, gas, gss,
     bxgb_dot_ga, bxgb_dot_gs, b_dot_gradb) = _line_arrays(ctx, surface, alpha_c, zeta0_c, x_eval)

    bmag = modB / B_ref
    gradpar_profile = gradpar_of(modB, b_sup_phi)
    gradpar = (gradpar_value * jnp.ones_like(bmag) if equal_arc else gradpar_profile)
    gds2 = gaa * (L_ref * L_ref) * s_j
    gds21 = (psi_edge * gas) * shat / B_ref
    gds22 = (psi_edge * psi_edge * gss) * shat * shat / (L_ref * L_ref * B_ref * B_ref * s_j)
    gbdrift = (-2.0 * B_ref * L_ref * L_ref * sqrt_s * sign_psi
               * bxgb_dot_ga / (modB ** 3))
    gbdrift0 = -(psi_edge * bxgb_dot_gs) * 2.0 * shat * sign_psi / (modB ** 3 * sqrt_s)
    cvdrift = gbdrift - (2.0 * B_ref * L_ref * L_ref * sqrt_s * dpres
                         / (jnp.abs(psi_edge) * modB * modB))
    bgrad = L_ref * b_dot_gradb / (modB * modB)           # b . grad ln|B|, normalized
    grho = L_ref * jnp.sqrt(gss) / (2.0 * sqrt_s)         # |grad rho| L_ref, rho = sqrt(s)

    return {
        "theta": theta,
        "gradpar": gradpar,
        "bmag": bmag,
        "bgrad": bgrad,
        "gds2": gds2,
        "gds21": gds21,
        "gds22": gds22,
        "cvdrift": cvdrift,
        "gbdrift": gbdrift,
        "cvdrift0": gbdrift0,
        "gbdrift0": gbdrift0,
        "jacobian": 1.0 / (gradpar * bmag),
        "grho": grho,
        "q": 1.0 / jnp.abs(iota),
        "s_hat": shat,
        "epsilon": b_modulation_depth(bmag),
        "R0": R_major,
        "B0": B_ref,
        "alpha": alpha_c,
        "nfp": int(nfp),
        "vmex": {
            "surface_index": j,
            "s": s_j,
            "iota": iota,
            "d_iota_d_s": diota,
            "shat": shat,
            "dp_drho": 2.0 * sqrt_s * dpres / (B_ref * B_ref),
            "L_ref": L_ref,
            "B_ref": B_ref,
            "R_major": R_major,
            "psi_edge": psi_edge,
            "sign_psi": sign_psi,
            "theta_pest": alpha_c + x_eval,
            "gradpar_profile": gradpar_profile,
            "field_line_convention":
                "PEST theta* = alpha + iota (phi - zeta0); GX normalization; "
                "GX radial drift sign; internal signed psi_edge",
        },
    }


def gk_fieldline_geometry(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    s_index: int | None = None,
    s: float | None = None,
    alpha: float = 0.0,
    zeta0: float = 0.0,
    ntheta: int = 32,
    equal_arc: bool = True,
    arc_oversample: int = 4,
) -> dict:
    """Flux-tube geometry mapping of one field line of a converged state.

    This is the differentiable live-state route.  See
    :func:`gk_fieldline_geometry_from_wout` for read-only evaluation of an
    existing VMEC-compatible WOUT without reconstructing or solving an
    equilibrium.
    """
    ctx = _ballooning_context(state, rt)
    phi = jnp.cumsum(jnp.asarray(rt.setup.phips).at[0].set(0.))
    ctx["flux"] = phi / phi[-1]
    return _gk_fieldline_geometry_from_context(
        ctx,
        nfp=int(rt.resolution.nfp),
        s_index=s_index,
        s=s,
        alpha=alpha,
        zeta0=zeta0,
        ntheta=ntheta,
        equal_arc=equal_arc,
        arc_oversample=arc_oversample,
    )


def _wout_ballooning_context(wout: Any) -> dict:
    """Normalize a VMEC-compatible WOUT to the live-state spectral context."""
    from .postprocess import MU0, lambda_full_mesh_from_wout

    ns = int(wout.ns)
    if ns < 5:
        raise ValueError(f"field-line geometry needs ns >= 5, got ns = {ns}")
    s = np.linspace(0.0, 1.0, ns)
    hs = s[1] - s[0]
    m = np.asarray(wout.xm, dtype=int)
    signgs = int(wout.signgs)
    if signgs not in (-1, 1):
        raise ValueError(f"WOUT signgs must be -1 or 1, got {signgs}")
    phipf = np.asarray(wout.phipf, dtype=float) / (2.0 * np.pi * signgs)
    unit_flux = np.ones(ns, dtype=float)
    lmns = lambda_full_mesh_from_wout(
        lmns_half=wout.lmns,
        m_modes=m,
        s=s,
        phipf_internal=unit_flux,
        lamscale=1.0,
    )
    lmnc = None
    if bool(wout.lasym):
        lmnc = lambda_full_mesh_from_wout(
            lmns_half=wout.lmnc,
            m_modes=m,
            s=s,
            phipf_internal=unit_flux,
            lamscale=1.0,
        )
    L_ref = float(wout.Aminor_p)
    if not np.isfinite(L_ref) or L_ref <= 0.0:
        raise ValueError(f"WOUT Aminor_p must be finite and positive, got {L_ref}")
    R_major = float(wout.Rmajor_p)
    if not np.isfinite(R_major) or R_major <= 0.0:
        raise ValueError(f"WOUT Rmajor_p must be finite and positive, got {R_major}")
    psi_edge = float(np.asarray(wout.phi, dtype=float)[-1]) / (2.0 * np.pi * signgs)
    if not np.isfinite(psi_edge) or psi_edge == 0.0:
        raise ValueError(f"WOUT edge toroidal flux must be finite and nonzero, got {psi_edge}")
    return {
        "s": jnp.asarray(s),
        "flux": jnp.asarray(wout.phi) / wout.phi[-1],
        "hs": jnp.asarray(hs),
        "ns": ns,
        "m": jnp.asarray(m, dtype=float),
        "xn": jnp.asarray(np.asarray(wout.xn, dtype=float)),
        "rmnc": jnp.asarray(wout.rmnc),
        "zmns": jnp.asarray(wout.zmns),
        "lmns": jnp.asarray(lmns),
        "rmns": None if not bool(wout.lasym) else jnp.asarray(wout.rmns),
        "zmnc": None if not bool(wout.lasym) else jnp.asarray(wout.zmnc),
        "lmnc": None if lmnc is None else jnp.asarray(lmnc),
        "lasym": bool(wout.lasym),
        "iotas": jnp.asarray(wout.iotas),
        "pres": jnp.asarray(np.asarray(wout.pres, dtype=float) * MU0),
        "phipf": jnp.asarray(phipf),
        "psi_edge": jnp.asarray(psi_edge),
        "sign_psi": jnp.asarray(np.sign(psi_edge)),
        "L_ref": jnp.asarray(L_ref),
        "B_ref": jnp.asarray(2.0 * abs(psi_edge) / (L_ref * L_ref)),
        "R_major": jnp.asarray(R_major),
    }


def gk_fieldline_geometry_from_wout(
    wout: Any,
    *,
    s_index: int | None = None,
    s: float | None = None,
    alpha: float = 0.0,
    zeta0: float = 0.0,
    ntheta: int = 32,
    equal_arc: bool = True,
    arc_oversample: int = 4,
) -> dict:
    """Flux-tube mapping from a VMEC-compatible WOUT, without a solve.

    ``wout`` may be a :class:`~vmex.core.wout.WoutData` or a filesystem path
    accepted by :func:`vmex.read_wout`.  The returned mapping has the same
    keys, field-line policy, and spectral evaluation as
    :func:`gk_fieldline_geometry`. This route uses the saved ``phi[-1]``
    for both edge flux and reference field. For cubic and higher APHI
    profiles, quadrature can shift both scales relative to the live state.
    This read-only route does not reconstruct
    a solver state and does not re-converge the equilibrium.
    """
    from pathlib import Path

    from .wout import read_wout

    if isinstance(wout, (str, Path)):
        wout = read_wout(wout)
    return _gk_fieldline_geometry_from_context(
        _wout_ballooning_context(wout),
        nfp=int(wout.nfp),
        s_index=s_index,
        s=s,
        alpha=alpha,
        zeta0=zeta0,
        ntheta=ntheta,
        equal_arc=equal_arc,
        arc_oversample=arc_oversample,
    )


def flux_tube_geometry(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    validate: bool = False,
    **geometry_kwargs,
):
    """GKX ``FluxTubeGeometryData`` for one field line (needs gkx).

    Thin wrapper: :func:`gk_fieldline_geometry` with the four drifts halved, from
    GS2's convention to GKX's, ->
    ``gkx.geometry.flux_tube_contract.flux_tube_geometry_from_mapping``.  ``validate=True`` turns
    on gkx's host-side finite/constant-``gradpar`` checks (concrete
    arrays only, leave ``False`` under jit/grad tracing).
    """
    _gkx()
    from gkx.geometry.flux_tube_contract import flux_tube_geometry_from_mapping

    mapping = gk_fieldline_geometry(state, rt, **geometry_kwargs)
    for name in ("cvdrift", "gbdrift", "cvdrift0", "gbdrift0"):
        mapping[name] = 0.5 * mapping[name]
    return flux_tube_geometry_from_mapping(
        mapping,
        source_model="vmex:core.turbulence",
        validate_finite=bool(validate),
    )


# ---------------------------------------------------------------------------
# Objective wrappers (GKX proxies as (state, runtime) callables)
# ---------------------------------------------------------------------------

_GEOMETRY_KEYS = ("s_index", "s", "alpha", "zeta0", "ntheta", "equal_arc", "arc_oversample")


def _split_kwargs(kwargs: dict) -> tuple[dict, dict]:
    geometry = {k: kwargs.pop(k) for k in _GEOMETRY_KEYS if k in kwargs}
    return geometry, kwargs


def _linear_params(params_linear, r_over_lt, r_over_ln, aspect,
                   a_over_lt=None, a_over_ln=None, geometry=None):
    """GKX LinearParams: explicit object, or its collisionless
    optimization defaults with optionally overridden drive gradients
    (``R/L`` through ``r_over_*``, or GKX's own ``a/L`` through ``a_over_*``).

    The defaults' Hermite closure scales with ``kpar_scale``, which must be
    the tube's ``b . grad z`` (GKX's own default is 1.0 when it has no
    geometry).  On a large-aspect-ratio tube (``gradpar`` 0.035 on the QA
    seed) 1.0 overdamped the closure 30-fold and hid a resolved ITG mode
    (``gamma`` 0.19-0.29 at ``a/L_T = 3``) behind a marginal one (``2e-4``),
    so the defaults take ``kpar_scale`` from ``geometry`` when it is given.
    """
    drives = (r_over_lt, r_over_ln, a_over_lt, a_over_ln)
    if params_linear is not None:
        if any(d is not None for d in drives):
            raise ValueError("pass either params_linear or drive gradients, not both")
        return params_linear
    if (r_over_lt is not None and a_over_lt is not None) or (
            r_over_ln is not None and a_over_ln is not None):
        raise ValueError("pass each drive gradient as R/L or as a/L, not both")
    from gkx.objectives.core import _default_gradient_linear_params
    params = _default_gradient_linear_params()
    import dataclasses
    updates = {}
    if geometry is not None:
        updates["kpar_scale"] = geometry.gradpar_value
    if a_over_lt is not None:
        updates["tprim"] = a_over_lt
    if a_over_ln is not None:
        updates["fprim"] = a_over_ln
    # GKX's operator consumes a/L gradients -- its ``tprim``/``fprim``, the
    # TOML convention -- never R/L.  Its own defaults, ``tprim = 2.49`` and
    # ``fprim = 0.8``, are the Cyclone base case ``R/L_T = 6.9``,
    # ``R/L_n = 2.2`` divided by that case's ``R/a = 2.77``.  vmex's arguments
    # are R/L, so divide by *this* equilibrium's aspect ratio: matching R/L is
    # what carries the ITG drive across devices, and a/L is then a consequence
    # of the shape.  Setting the deprecated ``R_over_LTi``/``R_over_Ln``
    # instead, as this did, applied no normalization at all and made every
    # evaluation R/a times too strongly driven.
    if r_over_lt is not None:
        updates["tprim"] = r_over_lt / aspect
    if r_over_ln is not None:
        updates["fprim"] = r_over_ln / aspect
    return dataclasses.replace(params, **updates) if updates else params


def turbulence_objective_vector(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    selected_ky_index: int = 1,
    n_laguerre: int = 2,
    n_hermite: int = 3,
    nx: int = 1,
    ny: int = 4,
    lx: float = 6.0,
    ly: float = 12.0,
    params_linear=None,
    terms=None,
    r_over_lt: float | None = None,
    r_over_ln: float | None = None,
    a_over_lt: float | None = None,
    a_over_ln: float | None = None,
    **geometry_kwargs,
) -> jnp.ndarray:
    """Ordered GKX linear/quasilinear observable vector (traceable).

    Samples one flux tube (:func:`gk_fieldline_geometry` keyword arguments
    ``s``/``s_index``/``alpha``/``zeta0``/``ntheta``/``equal_arc`` pass through),
    builds GKX's spectral linear gyrokinetic operator on it at the
    ``selected_ky_index`` binormal wavenumber (``ky = 2 pi k / ly`` in
    ``rho_ref`` units), selects the maximum-growth eigenbranch, and returns
    :data:`TURBULENCE_OBJECTIVE_NAMES`
    (``gkx.objectives.core.solver_objective_vector_from_geometry``).

    The drive gradients live in GKX's ``LinearParams`` (``params_linear``;
    default: its collisionless optimization defaults ``a/L_n = 0.8``,
    ``a/L_Ti = 2.49``, the Cyclone-base ITG drive at that case's
    ``R/a = 2.77``).  ``r_over_lt``/``r_over_ln`` override them in ``R/L``,
    divided by this equilibrium's aspect ratio on the way in, since GKX's
    operator consumes ``a/L``; pass ``params_linear`` to supply ``a/L``
    directly, or ``a_over_lt``/``a_over_ln`` to set only the drive in
    ``a/L`` on top of the defaults.
    """
    geom = flux_tube_geometry(state, rt, **geometry_kwargs)
    from gkx.objectives.core import solver_objective_vector_from_geometry

    params = _linear_params(params_linear, r_over_lt, r_over_ln,
                            aspect_ratio(state, rt), a_over_lt, a_over_ln, geom)
    return solver_objective_vector_from_geometry(
        geom,
        selected_ky_index=int(selected_ky_index),
        n_laguerre=int(n_laguerre), n_hermite=int(n_hermite),
        nx=int(nx), ny=int(ny), lx=float(lx), ly=float(ly),
        params_linear=params,
        terms=terms,
    )


def turbulent_growth_rate(state: SpectralState, rt: SolverRuntime, **kwargs) -> jnp.ndarray:
    """Dominant linear gyrokinetic growth rate on one flux tube (traceable).

    GKX objective kind ``"growth"``: the largest real part of the
    eigenvalues of its spectral Hermite-Laguerre linear operator on the
    sampled flux tube, in ``v_th / L_ref`` units.  Positive = unstable.

    GKX's ``solver_growth_rate_from_geometry``: one dense ``eig`` of its
    operator, differentiated implicitly in both modes -- a Jacobian costs one
    bordered LU plus one operator JVP per column, never a materialized
    ``dA``.  Keyword arguments as :func:`turbulence_objective_vector` (minus
    the eigenvector-dependent pieces).  Two-positional ``(state, runtime)``
    -- drive it toward zero / negative in
    :func:`vmex.core.optimize.least_squares` with ``jac=None`` or
    ``jac="implicit"``.
    """
    geometry_kwargs, solver_kwargs = _split_kwargs(dict(kwargs))
    geom = flux_tube_geometry(state, rt, **geometry_kwargs)
    from gkx.objectives.core import solver_growth_rate_from_geometry

    params_linear = _linear_params(
        solver_kwargs.pop("params_linear", None),
        solver_kwargs.pop("r_over_lt", None), solver_kwargs.pop("r_over_ln", None),
        aspect_ratio(state, rt),
        solver_kwargs.pop("a_over_lt", None), solver_kwargs.pop("a_over_ln", None),
        geom)
    return solver_growth_rate_from_geometry(
        geom, params_linear=params_linear, **solver_kwargs)


def quasilinear_flux_proxy(state: SpectralState, rt: SolverRuntime, **kwargs) -> jnp.ndarray:
    """Mixing-length quasilinear heat-flux proxy (traceable).

    GKX objective kind ``"quasilinear_flux"``: ``gamma * W_Q /
    max(kperp_eff^2, 1e-12)`` with ``W_Q`` the dominant mode's normalized
    heat-flux weight, the mixing-length saturation rule of its quasilinear
    transport lane.  Eigenvector-weighted; GKX's implicit eigenpair rule
    differentiates it in both modes.  Keyword arguments as
    :func:`turbulence_objective_vector`.
    """
    vector = turbulence_objective_vector(state, rt, **kwargs)
    from gkx.objectives.core import solver_scalar_objective_from_vector

    return solver_scalar_objective_from_vector(vector, "quasilinear_flux")


