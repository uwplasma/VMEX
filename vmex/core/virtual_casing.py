"""Virtual-casing fields and residuals on a prescribed plasma interface.

This module complements, but does not differentiate, the NESTOR free-boundary
solve in :mod:`vmex.core.freeboundary`. For a boundary prescribed to VMEX, the
plasma-vacuum interface conditions are smooth coil and boundary objectives. At
that interface the total field is tangent,

    ``B_out . n = 0``,

and (finite beta) pressure balance holds,

    ``|B_in|^2 + 2 mu0 p = |B_out|^2``,

where ``B_out = B_coil + B_plasma`` is the external coil field plus the plasma's
*own* field, obtained through the **virtual-casing principle**.  Coil / ``extcur``
dofs -> ``B_ext`` -> boundary residual -> gradients, all in JAX, with no
NESTOR-adjoint.

Reuse, not re-implementation
----------------------------
The virtual-casing math is reused verbatim from ``uwplasma/virtual_casing_jax``
(:class:`~virtual_casing_jax.VirtualCasingExteriorField`,
:class:`~virtual_casing_jax.VmecSurfaceFieldData`, and the accurate on-surface
singular-quadrature integral ``VirtualCasingJAX.compute_internal_B``).  This
module only (a) adapts a converged/trial ``vmex`` boundary + total field into
the package's :class:`VmecSurfaceFieldData` and (b) wires the resulting plasma
field to an :class:`~vmex.core.mgrid.MgridField` or a plain ``xyz->B``
callable (e.g. an ESSOS ``essos.coils.Coils`` Biot-Savart field) to form the
differentiable residual.

Key structural fact that makes this cheap and well-posed: for a **fixed trial
boundary** the plasma's own field on that boundary does not depend on the coil
dofs, so it is precomputed **once** via the accurate on-surface virtual-casing
integral and frozen as a constant.  The residual is then a smooth JAX function of
the external-field dofs alone, an ``MgridField``'s ``extcur``, or the dofs of a
callable coil field (e.g. an ESSOS ``Coils``' Fourier dofs / currents), and
FD-validates to ~1e-9 (see ``tests/test_virtual_casing_physics.py``).

The full single-stage piece (letting the boundary *shape* dofs vary, so the
plasma field itself depends on them through a re-solve) is now supported:
:func:`surface_field_data_from_state` rebuilds the virtual-casing surface field
traceably from a live equilibrium state, so ``jax.grad`` threads through the
implicit adjoint (boundary) and virtual casing (coils) at once.  See
``examples/optimization/single_stage_optimization_finite_beta.py`` and the
section of ``docs/explanation/nestor-vacuum.rst``.

VMEX installs ``virtual_casing_jax``. Surface-data construction also works
from a source checkout without it. Virtual-casing solves require it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import jax
import jax.numpy as jnp

from .mgrid import MgridField

if TYPE_CHECKING:
    from virtual_casing_jax import VmecSurfaceFieldData


@dataclass(frozen=True)
class _StandInSurfaceFieldData:
    """Duck-typed stand-in when ``virtual_casing_jax`` is absent.

    The surface-data CONSTRUCTION (`surface_field_data_from_state` /
    `_from_wout`) is pure vmex numerics; only the virtual-casing
    SOLVER paths need the package.  Consumers
    that read ``gamma``/``B_total``/``normal``/... (e.g. the QI
    sheet-current builder) work identically with this container.
    """

    gamma: object
    B_total: object
    normal: object
    area_vector: object
    theta: object
    phi: object
    nfp: int
    stellsym: bool
    signgs: int
    source_convention: str


# ``virtual_casing_jax`` (uwplasma/virtual_casing_jax) is imported on
# first use, not here: importing it builds JAX arrays, which starts the JAX
# backends, and ``import vmex`` must leave device setup to the caller.
_VCJ_NAMES = ("ExteriorFieldConfig", "VirtualCasingExteriorField", "VmecSurfaceFieldData")
_VCJ: dict = {}


def _vcj() -> dict:
    """The ``virtual_casing_jax`` names VMEX uses, imported once on first call."""
    if not _VCJ:
        try:
            import virtual_casing_jax as package
        except ImportError as exc:  # pragma: no cover - exercised only when the dep is absent
            _VCJ.update(_HAVE_VCJ=False, _IMPORT_ERROR=exc, VmecSurfaceFieldData=_StandInSurfaceFieldData)
        else:
            _VCJ.update({name: getattr(package, name) for name in _VCJ_NAMES}, _HAVE_VCJ=True)
    return _VCJ


def __getattr__(name: str):
    if name in _VCJ_NAMES or name in ("_HAVE_VCJ", "_IMPORT_ERROR"):
        try:
            return _vcj()[name]
        except KeyError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Vacuum permeability [T m / A] (VMEC2000 ``mu0`` convention).
MU0 = 4.0e-7 * np.pi

__all__ = [
    "MU0",
    "VmecSurfaceFieldData",
    "surface_field_data_from_wout",
    "surface_field_data_from_state",
    "surface_field_data_from_high_order",
    "plasma_field_on_boundary",
    "PlasmaVacuumInterface",
    "FreeBoundaryDiffProblem",
    "external_B_cartesian",
    "offsurface_error_estimate",
    "graded_plasma_field",
]


def _require_vcj() -> None:
    from .._compat import require_optional

    require_optional("virtual-casing-jax", "the virtual-casing exterior field")
    if not _vcj()["_HAVE_VCJ"]:  # pragma: no cover - installed but not importable: show why
        raise _vcj()["_IMPORT_ERROR"]


# ---------------------------------------------------------------------------
# Boundary synthesis: converged/trial wout -> VmecSurfaceFieldData
# ---------------------------------------------------------------------------


def _mode_series(cmn, smn, xm, xn, theta, phi):
    """Value + (d/dtheta, d/dphi) of ``sum cmn cos(a) + smn sin(a)``, ``a = xm t - xn p``.

    Returns arrays of shape ``(nphi, ntheta)`` (SoA-friendly toroidal-major layout).
    Either ``cmn`` or ``smn`` may be ``None`` when that parity is absent
    (stellarator symmetry: ``R`` has no sine partner, ``Z``/``lambda`` no cosine).
    """

    if cmn is None and smn is None:
        raise ValueError("_mode_series needs at least one of cmn/smn")
    xm = jnp.asarray(xm)
    xn = jnp.asarray(xn)
    ang = theta[None, :, None] * xm[None, None, :] - phi[:, None, None] * xn[None, None, :]
    cos = jnp.cos(ang)
    sin = jnp.sin(ang)
    npt = (int(phi.shape[0]), int(theta.shape[0]))
    val = jnp.zeros(npt)
    d_t = jnp.zeros(npt)
    d_p = jnp.zeros(npt)
    if cmn is not None:
        cmn = jnp.asarray(cmn)
        val = val + jnp.einsum("ptm,m->pt", cos, cmn)
        d_t = d_t + jnp.einsum("ptm,m->pt", sin, -cmn * xm)
        d_p = d_p + jnp.einsum("ptm,m->pt", sin, cmn * xn)
    if smn is not None:
        smn = jnp.asarray(smn)
        val = val + jnp.einsum("ptm,m->pt", sin, smn)
        d_t = d_t + jnp.einsum("ptm,m->pt", cos, smn * xm)
        d_p = d_p + jnp.einsum("ptm,m->pt", cos, -smn * xn)
    return val, d_t, d_p


def _nyquist_synth(cmn, smn, xm, xn, theta, phi):
    """Value of a Nyquist (``xm_nyq``/``xn_nyq``) series, shape ``(nphi, ntheta)``."""

    xm = jnp.asarray(xm)
    xn = jnp.asarray(xn)
    ang = theta[None, :, None] * xm[None, None, :] - phi[:, None, None] * xn[None, None, :]
    val = jnp.einsum("ptm,m->pt", jnp.cos(ang), jnp.asarray(cmn))
    if smn is not None:
        val = val + jnp.einsum("ptm,m->pt", jnp.sin(ang), jnp.asarray(smn))
    return val


def _get(wout, name):
    v = getattr(wout, name, None)
    return None if v is None else jnp.asarray(np.asarray(v, dtype=float))


def surface_field_data_from_wout(
    wout,
    *,
    nphi: int = 32,
    ntheta: int = 32,
    s_index: int = -1,
    use_stellsym: bool = True,
    project_current: bool = False,
) -> "VmecSurfaceFieldData":
    """Build a :class:`~virtual_casing_jax.VmecSurfaceFieldData` from a wout.

    The wout may be a converged :class:`~vmex.core.wout.WoutData` (from
    :func:`~vmex.core.wout.read_wout` or
    :func:`~vmex.core.wout.wout_from_state`, i.e. a *trial* boundary too).
    The boundary (last full-mesh surface, ``s_index=-1``) is synthesised on a
    single field period ``theta in [0, 2pi)``, ``phi in [0, 2pi/nfp)``:

    - ``gamma`` = ``(R cos phi, R sin phi, Z)``,
    - ``B_total`` = ``B^theta e_theta + B^phi e_phi`` (Cartesian), with the
      half-mesh ``bsup{u,v}`` edge-extrapolated ``1.5 x[-1] - 0.5 x[-2]``,
    - ``normal`` / ``area_vector`` = ``e_theta x e_phi`` (oriented outward),

    all in the package's structure-of-arrays layout ``(3, nphi, ntheta)``.

    The construction is validated by ``|B_total . n| / |B|`` ~ 1e-16 on a
    converged equilibrium (the VMEC free-boundary condition), see the module test.

    Pure vmex numerics. Usable without ``virtual_casing_jax``.  ``wout`` is
    a :class:`~vmex.core.wout.WoutData` or a path to one.
    """
    from .wout import read_wout

    wout = wout if hasattr(wout, "nfp") else read_wout(wout)
    nfp = int(wout.nfp)
    lasym = bool(getattr(wout, "lasym", False))
    ns = int(wout.ns)
    j = int(s_index % ns)

    xm = _get(wout, "xm")
    xn = _get(wout, "xn")
    xmn = _get(wout, "xm_nyq")
    xnn = _get(wout, "xn_nyq")
    rmnc = _get(wout, "rmnc")
    zmns = _get(wout, "zmns")
    rmns = _get(wout, "rmns") if lasym else None
    zmnc = _get(wout, "zmnc") if lasym else None
    bsupu = _get(wout, "bsupumnc")
    bsupv = _get(wout, "bsupvmnc")
    bsupu_s = _get(wout, "bsupumns") if lasym else None
    bsupv_s = _get(wout, "bsupvmns") if lasym else None

    return _assemble_surface_field_data(
        nfp=nfp, ns=ns, j=j, xm=xm, xn=xn, xmn=xmn, xnn=xnn,
        rmnc=rmnc, zmns=zmns, rmns=rmns, zmnc=zmnc,
        bsupu=bsupu, bsupv=bsupv, bsupu_s=bsupu_s, bsupv_s=bsupv_s,
        lasym=lasym, use_stellsym=use_stellsym,
        signgs=int(getattr(wout, "signgs", -1)),
        nphi=nphi, ntheta=ntheta, source_convention="vmex_wout",
        project_current=bool(project_current),
    )


def _project_covariant_to_surface_gradient(b_theta, b_phi, nfp: int):
    """Keep the part of a covariant boundary pair that is a surface gradient.

    Virtual casing of tangential boundary data is the field of the sheet
    current ``K = n x B``.  Outside the surface that field is curl-free only if
    the sheet current is conserved, ``div_s K = 0``, i.e.

        ``d_theta B_phi - d_phi B_theta = mu0 sqrt(g) J^s = 0``,

    which VMEC's discrete ``J^s`` satisfies only to truncation.  The residual is
    not small in its effect: the exterior field it produces has
    ``|curl B| / |grad B|`` of order ``5e-3`` one minor radius out, rising to
    ``0.2`` near the boundary.  It is a property of the source data, invisible
    to any quadrature error estimate, and a higher-order edge extrapolation does
    not remove it.

    The true pair is a surface gradient, ``(B_theta, B_phi) = grad_s nu`` with
    ``nu = I theta + G phi + periodic``, so mode by mode the admissible pairs are
    those parallel to ``(k_theta, k_phi)``.  This takes the orthogonal projection
    onto that line, which cannot increase the source-data error in the same norm.

    Two families are left alone or dropped rather than projected.  The ``(0, 0)``
    mode is the net poloidal and toroidal current, which is not a gradient of a
    periodic function and is not removable, so it is kept exactly.  A Nyquist
    mode has no representable derivative on the grid -- its difference aliases to
    zero -- so it cannot belong to a surface gradient at all, and is dropped.

    ``b_theta`` and ``b_phi`` have shape ``(nphi, ntheta)`` with ``phi`` covering
    ONE field period, so the toroidal wavenumbers carry the ``nfp`` factor.
    Everything is ``jnp``, so this differentiates in the boundary like the rest
    of the assembly.
    """
    nphi, ntheta = b_theta.shape
    k_theta = jnp.fft.fftfreq(ntheta, 1.0 / ntheta)[None, :]
    k_phi = (jnp.fft.fftfreq(nphi, 1.0 / nphi) * float(nfp))[:, None]
    f_theta = jnp.fft.fft2(b_theta)
    f_phi = jnp.fft.fft2(b_phi)

    k_squared = k_theta**2 + k_phi**2
    weight = (k_theta * f_theta + k_phi * f_phi) / jnp.where(k_squared > 0.0, k_squared, 1.0)
    p_theta = k_theta * weight
    p_phi = k_phi * weight

    p_theta = p_theta.at[0, 0].set(f_theta[0, 0])
    p_phi = p_phi.at[0, 0].set(f_phi[0, 0])
    if ntheta % 2 == 0:
        p_theta = p_theta.at[:, ntheta // 2].set(0.0)
        p_phi = p_phi.at[:, ntheta // 2].set(0.0)
    if nphi % 2 == 0:
        p_theta = p_theta.at[nphi // 2, :].set(0.0)
        p_phi = p_phi.at[nphi // 2, :].set(0.0)
    return jnp.real(jnp.fft.ifft2(p_theta)), jnp.real(jnp.fft.ifft2(p_phi))


def _assemble_surface_field_data(
    *, nfp, ns, j, xm, xn, xmn, xnn, rmnc, zmns, rmns, zmnc,
    bsupu, bsupv, bsupu_s, bsupv_s, lasym, use_stellsym, signgs,
    nphi, ntheta, source_convention, project_current: bool = False,
) -> "VmecSurfaceFieldData":
    """Assemble a :class:`VmecSurfaceFieldData` from boundary Fourier spectra.

    Pure-``jnp`` body shared by :func:`surface_field_data_from_wout` (numpy
    spectra off a wout) and :func:`surface_field_data_from_state` (traceable
    spectra straight off a live equilibrium state).  All array inputs may be
    jax tracers, so the whole construction differentiates in the boundary.
    """
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, int(ntheta), endpoint=False)
    phi = jnp.linspace(0.0, 2.0 * jnp.pi / nfp, int(nphi), endpoint=False)

    # -- boundary geometry (full mesh) + theta/phi tangents --
    R, Ru, Rv = _mode_series(rmnc[j], None if rmns is None else rmns[j], xm, xn, theta, phi)
    Z, Zu, Zv = _mode_series(None if zmnc is None else zmnc[j], zmns[j], xm, xn, theta, phi)

    # radial derivative (only used to orient the normal outward)
    hs = 1.0 / (ns - 1)
    Rs, _, _ = _mode_series((rmnc[j] - rmnc[j - 1]) / hs,
                            None if rmns is None else (rmns[j] - rmns[j - 1]) / hs,
                            xm, xn, theta, phi)
    Zs, _, _ = _mode_series(None if zmnc is None else (zmnc[j] - zmnc[j - 1]) / hs,
                            (zmns[j] - zmns[j - 1]) / hs, xm, xn, theta, phi)

    cphi = jnp.cos(phi)[:, None]
    sphi = jnp.sin(phi)[:, None]

    def cart(vR, vP, vZ):
        return jnp.stack([vR * cphi - vP * sphi, vR * sphi + vP * cphi, vZ], axis=0)  # (3, nphi, ntheta)

    zero = jnp.zeros_like(R)
    gamma = cart(R, zero, Z)
    e_s = cart(Rs, zero, Zs)
    e_theta = cart(Ru, zero, Zu)
    e_phi = cart(Rv, R, Zv)

    # -- boundary total field (edge-extrapolated half-mesh contravariant B) --
    if j in (ns - 1, -1 % ns):
        bu_edge = 1.5 * bsupu[-1] - 0.5 * bsupu[-2]
        bv_edge = 1.5 * bsupv[-1] - 0.5 * bsupv[-2]
        bu_edge_s = None if bsupu_s is None else (1.5 * bsupu_s[-1] - 0.5 * bsupu_s[-2])
        bv_edge_s = None if bsupv_s is None else (1.5 * bsupv_s[-1] - 0.5 * bsupv_s[-2])
    else:  # interior full-mesh surface: half-mesh average
        bu_edge = 0.5 * (bsupu[j] + bsupu[j + 1])
        bv_edge = 0.5 * (bsupv[j] + bsupv[j + 1])
        bu_edge_s = None if bsupu_s is None else 0.5 * (bsupu_s[j] + bsupu_s[j + 1])
        bv_edge_s = None if bsupv_s is None else 0.5 * (bsupv_s[j] + bsupv_s[j + 1])

    bu = _nyquist_synth(bu_edge, bu_edge_s, xmn, xnn, theta, phi)
    bv = _nyquist_synth(bv_edge, bv_edge_s, xmn, xnn, theta, phi)

    if project_current:
        # go through the covariant pair, project, and come back: the metric is
        # exact here because the field is tangential by construction
        g_tt = jnp.sum(e_theta * e_theta, axis=0)
        g_tp = jnp.sum(e_theta * e_phi, axis=0)
        g_pp = jnp.sum(e_phi * e_phi, axis=0)
        b_theta, b_phi = _project_covariant_to_surface_gradient(
            bu * g_tt + bv * g_tp, bu * g_tp + bv * g_pp, nfp
        )
        determinant = g_tt * g_pp - g_tp * g_tp
        bu = (g_pp * b_theta - g_tp * b_phi) / determinant
        bv = (g_tt * b_phi - g_tp * b_theta) / determinant

    B_total = bu[None, :, :] * e_theta + bv[None, :, :] * e_phi

    # -- normal / area, oriented outward --
    area_vector = jnp.cross(e_theta, e_phi, axis=0)          # (3, nphi, ntheta)
    area_norm = jnp.linalg.norm(area_vector, axis=0)
    normal = area_vector / jnp.maximum(area_norm, 1e-300)
    mean_radial = jnp.mean(jnp.sum(e_s * normal, axis=0))
    flip = jnp.where(mean_radial < 0.0, -1.0, 1.0)
    normal = flip * normal
    area_vector = flip * area_vector

    return _vcj()["VmecSurfaceFieldData"](
        gamma=gamma,
        B_total=B_total,
        normal=normal,
        area_vector=area_vector,
        theta=theta,
        phi=phi,
        nfp=nfp,
        stellsym=(not lasym) and bool(use_stellsym),
        signgs=int(signgs),
        source_convention=source_convention,
    )


def _wrout_cos_coeffs_jax(f, modes, trig, sine=False):
    """Traceable clone of :func:`nyquist.wrout_cos_coeffs` (``sine``: ``wrout_sin_coeffs``).

    Identical wrout.f Nyquist analysis (``(ns, mnmax)`` coefficients), but
    with ``jnp`` einsums so the field ``f`` may be a jax tracer; the trig
    weight tables depend only on ``trig``/``modes`` and stay static numpy.
    """
    from .nyquist import _wrout_dmult, _wrout_theta_tables, _wrout_zeta_tables

    m = np.asarray(modes.m, dtype=int)
    n = np.asarray(modes.n, dtype=int)
    cosmui, sinmui = _wrout_theta_tables(trig)
    cosnv, sinnv = _wrout_zeta_tables(trig)
    fj = jnp.asarray(f)[:, : int(trig.ntheta2), :]
    if sine:
        cosmui, sinmui = sinmui, cosmui
    f_theta_cos = jnp.einsum("sik,im->smk", fj, jnp.asarray(cosmui))
    f_theta_sin = jnp.einsum("sik,im->smk", fj, jnp.asarray(sinmui))
    cos_zeta = jnp.einsum("smk,kn->smn", f_theta_cos, jnp.asarray(cosnv))
    sin_zeta = jnp.einsum("smk,kn->smn", f_theta_sin, jnp.asarray(sinnv))
    sgn = np.where(n < 0, -1.0, 1.0) * (-1.0 if sine else 1.0)
    coeff = cos_zeta[:, m, np.abs(n)] + sgn[None, :] * sin_zeta[:, m, np.abs(n)]
    return coeff * jnp.asarray(_wrout_dmult(modes, trig))[None, :]


def _state_field_spectra(inp, state, runtime=None):
    """Traceable geometry and contravariant-field spectra for a live state."""
    from .fields import magnetic_fields, metric_elements
    from .fourier import Resolution, mode_table, trig_tables
    from .geometry import (
        apply_lambda_axis_closure,
        apply_lambda_cos_axis_closure,
        half_mesh_jacobian,
        real_space_geometry,
    )
    from .nyquist import nyquist_limits, symoutput_split
    from .residuals import m1_constrained_to_physical
    from .setup import boundary_from_input, flux_profiles, radial_grids
    from .solver import resolution_from_input
    from .transforms import physical_to_internal_scale

    ns = int(np.shape(state.R_cos)[0])
    res = resolution_from_input(inp, ns=ns) if runtime is None else runtime.resolution
    mpol, ntor, nfp, lasym = int(res.mpol), int(res.ntor), int(res.nfp), bool(res.lasym)
    nzeta = int(res.nzeta)
    modes = mode_table(mpol, ntor)
    mnyq_grid = max(res.ntheta1 // 2, mpol - 1)
    nnyq_grid = max(nzeta // 2, ntor)
    trig = trig_tables(Resolution(mpol=mnyq_grid + 1, ntor=nnyq_grid,
                                  ntheta=int(res.ntheta), nzeta=nzeta,
                                  nfp=nfp, lasym=lasym, ns=ns))
    if runtime is None:
        grids = radial_grids(ns)
        boundary = boundary_from_input(inp, modes=modes, trig=trig, lconm1=True)
        signgs = int(boundary.signgs)
        prof = flux_profiles(
            inp, grids, r00=boundary.r00, signgs=signgs, lflip=boundary.lflip)
        gamma, ncurr, lflip = float(inp.gamma), int(inp.ncurr), bool(boundary.lflip)
    else:
        grids, signgs = runtime.setup, int(runtime.setup.signgs)
        prof = {name: getattr(runtime.setup, name) for name in
                ("phips", "phipf", "chips", "chipf", "mass", "icurv")}
        gamma, ncurr, lflip = float(runtime.gamma), int(runtime.setup.ncurr), bool(runtime.setup.lflip)

    R_cos_p, Z_sin_p, R_sin_p, Z_cos_p = m1_constrained_to_physical(
        state.R_cos, state.Z_sin, state.R_sin, state.Z_cos,
        modes=modes, lthreed=bool(res.lthreed), lasym=lasym, lconm1=True)
    lambda_sin = apply_lambda_axis_closure(state.L_sin, modes=modes, ntor=ntor)
    geometry = real_space_geometry(
        R_cos=R_cos_p, R_sin=R_sin_p, Z_cos=Z_cos_p, Z_sin=Z_sin_p,
        lambda_cos=apply_lambda_cos_axis_closure(state.L_cos, modes=modes), lambda_sin=lambda_sin,
        modes=modes, trig=trig, s=grids.s_full)
    jacobian = half_mesh_jacobian(geometry, s=grids.s_full)
    metrics = metric_elements(geometry, s=grids.s_full)
    fields = magnetic_fields(
        geometry=geometry, jacobian=jacobian, metrics=metrics, trig=trig,
        s=grids.s_full, phips=prof["phips"], phipf=prof["phipf"],
        chips=prof["chips"], signgs=signgs, gamma=gamma,
        mass=prof["mass"], ncurr=ncurr, enclosed_current=prof["icurv"])
    # Contravariant-B Nyquist cosine spectra (wrout.f analysis), computed
    # traceably in the field state.  nyquist.wout_field_tables materialises
    # everything to numpy; only the two B^u/B^v transforms are needed here, so
    # a jnp clone of wrout_cos_coeffs keeps the whole path differentiable.
    mnyq, nnyq = nyquist_limits(trig)
    nyq_modes = mode_table(max(mnyq, max(mpol - 1, 0)) + 1, max(nnyq, ntor))
    xm_nyq = jnp.asarray(nyq_modes.m, dtype=float)
    xn_nyq = jnp.asarray(nyq_modes.n, dtype=float) * float(nfp)
    def analysed(f):
        """Cosine table and, without stellarator symmetry, the sine table (wrout.f symoutput)."""
        if not lasym:
            return _wrout_cos_coeffs_jax(f, nyq_modes, trig), None
        even, odd = symoutput_split(f=jnp.asarray(f), trig=trig)
        return (_wrout_cos_coeffs_jax(even, nyq_modes, trig),
                _wrout_cos_coeffs_jax(odd, nyq_modes, trig, sine=True))

    bsupumnc, bsupumns = analysed(fields.bsupu)
    bsupvmnc, bsupvmns = analysed(fields.bsupv)

    # These are the wout geometry coefficients and must be built exactly as
    # wout_from_state builds them: m1_constrained_to_physical has already
    # returned physical amplitudes, so mode_scale is the only factor left.  An
    # extra sqrt(s) on the odd-m rows here shrank every interior surface
    # towards the axis, which left adjacent surfaces crossing on a shaped
    # boundary and put B at the wrong place.
    mode_scale = 1.0 / physical_to_internal_scale(modes, trig)
    rmnc = R_cos_p * mode_scale[None, :]
    zmns = Z_sin_p * mode_scale[None, :]
    rmns = R_sin_p * mode_scale[None, :] if lasym else None
    zmnc = Z_cos_p * mode_scale[None, :] if lasym else None
    xm = jnp.asarray(modes.m, dtype=float)
    xn = jnp.asarray(modes.n, dtype=float) * float(nfp)

    # The native field form (extender._contravariant_native) builds B from
    # these rather than from the fitted B^u/B^v tables: ``lmns`` carries VMEC's
    # internal ``lamscale`` factor and the same mode scaling as ``rmnc``, and
    # ``phipf``/``chipf`` are the internal flux derivatives. Preserve prescribed
    # iota on the full mesh; remapping its half-mesh samples shifts rational
    # surfaces. profil1d flips only half-mesh chips, so match that sign here.
    # In current mode, iota is determined by the effective half-mesh chips.
    from .extender import _half_to_full_profile

    lmns = lambda_sin * jnp.asarray(fields.lamscale) * mode_scale[None, :]
    return dict(
        nfp=nfp, ns=ns, xm=xm, xn=xn, xmn=xm_nyq, xnn=xn_nyq,
        rmnc=rmnc, zmns=zmns, rmns=rmns, zmnc=zmnc,
        bsupu=bsupumnc, bsupv=bsupvmnc, bsupu_s=bsupumns, bsupv_s=bsupvmns,
        lmns=lmns, lmnc=(apply_lambda_cos_axis_closure(state.L_cos, modes=modes)
                         * jnp.asarray(fields.lamscale) * mode_scale[None, :] if lasym else None),
        phipf=jnp.asarray(prof["phipf"]),
        chipf=(((-1.0 if lflip else 1.0) * jnp.asarray(prof["chipf"]))
               if ncurr == 0 else _half_to_full_profile(fields.chips)),
        lasym=lasym, signgs=signgs)


def surface_field_data_from_state(
    inp,
    state,
    *,
    runtime=None,
    nphi: int = 32,
    ntheta: int = 32,
    s_index: int = -1,
    use_stellsym: bool = True,
    project_current: bool = False,
) -> "VmecSurfaceFieldData":
    """Traceable :class:`VmecSurfaceFieldData` straight from a ``SpectralState``.

    Unlike :func:`surface_field_data_from_wout`, this rebuilds boundary
    geometry and contravariant-``B`` spectra without leaving the device.  Pass
    the matching ``runtime`` when profiles are differentiated so current and
    pressure parameters remain in the graph; ``LASYM`` states carry their sine
    partners.
    """
    # The live-state spectra also carry lambda and the flux derivatives, which
    # the interior field's native form needs and the surface assembly does not.
    spectra = {key: value for key, value in _state_field_spectra(inp, state, runtime).items()
               if key not in ("lmns", "lmnc", "phipf", "chipf")}
    return _assemble_surface_field_data(
        **spectra, j=int(s_index % spectra["ns"]), use_stellsym=use_stellsym,
        nphi=nphi, ntheta=ntheta, source_convention="vmex_state",
        project_current=bool(project_current))


def surface_field_data_from_high_order(
    state,
    *,
    nphi: int = 32,
    ntheta: int = 32,
    use_stellsym: bool = True,
) -> "VmecSurfaceFieldData":
    """Build virtual-casing surface data directly from a polished native state.

    Geometry tangents and the edge field come from the continuous high-order
    representation. No sampled wout tables or finite differences are used.

    ``use_stellsym`` is a request, not an assertion: a state carrying
    asymmetric harmonics is reported as asymmetric whatever the caller asks
    for, matching :func:`surface_field_data_from_wout`, whose ``stellsym`` is
    ``(not lasym) and use_stellsym``. Handing an asymmetric state to the
    exterior solver as symmetric would fold the boundary onto a half period
    that does not describe it. Under tracing the harmonics cannot be
    inspected, so the request is taken at face value.
    This is the third route to the same container, alongside
    :func:`surface_field_data_from_wout` (sampled tables) and
    :func:`surface_field_data_from_state` (live spectral state).  Here the
    boundary is evaluated at ``rho = 1`` of the continuous reconstruction, so
    the tangents ``e_theta`` and ``e_phi`` are analytic derivatives rather
    than differences of a Fourier table, and the edge field needs no
    half-mesh extrapolation.

    Parameters
    ----------
    state:
        A :class:`~vmex.core.strong_force.HighOrderEquilibriumState`, the
        axis-regular continuous reconstruction produced by the force-balance
        polishing lane, not a solver ``SpectralState``.  Its ``nfp`` sets the
        toroidal period and its ``jacobian_sign`` becomes ``signgs``.
    nphi, ntheta:
        Sample counts of the returned grid, over ``phi in [0, 2 pi / nfp)``
        (one field period, geometric toroidal angle) and
        ``theta in [0, 2 pi)``, both without the endpoint and both in
        radians.  They set the source resolution of the virtual-casing
        integral, so raising them costs quadrature time.
    use_stellsym:
        Recorded as the container's ``stellsym`` flag, which tells the
        virtual-casing solver it may fold the source integral over the
        half period.  Set it ``False`` for a non-stellarator-symmetric
        boundary.

    Returns
    -------
    A :class:`~virtual_casing_jax.VmecSurfaceFieldData` (the duck-typed
    stand-in when ``virtual_casing_jax`` is not installed. This function is
    pure VMEX numerics) holding, in the
    package's structure-of-arrays layout ``(3, nphi, ntheta)``: ``gamma``,
    the Cartesian boundary points ``(R cos phi, R sin phi, Z)`` in metres;
    ``B_total``, the total interior field on that boundary in tesla;
    ``normal``, the outward unit normal; and ``area_vector``,
    ``e_theta x e_phi`` in m^2 per radian^2, whose length is the area
    element.  Both are flipped together, by one shared sign, so that their
    mean projection onto the outward radial direction
    ``d(position) / d(rho)`` is positive.  ``theta`` and ``phi`` carry the
    two one-dimensional angle grids.
    """

    from .strong_force import _carries_asymmetric_harmonics, evaluate_high_order_surface

    surface = evaluate_high_order_surface(state, nphi=nphi, ntheta=ntheta)
    stellsym = bool(use_stellsym) and not _carries_asymmetric_harmonics(state)
    return _vcj()["VmecSurfaceFieldData"](
        gamma=jnp.moveaxis(surface.gamma, -1, 0),
        B_total=jnp.moveaxis(surface.B_total, -1, 0),
        normal=jnp.moveaxis(surface.unitnormal, -1, 0),
        area_vector=jnp.moveaxis(surface.normal, -1, 0),
        theta=surface.theta,
        phi=surface.phi,
        nfp=int(state.nfp),
        stellsym=stellsym,
        signgs=int(state.jacobian_sign),
        source_convention="vmex_high_order",
    )


# ---------------------------------------------------------------------------
# Plasma field on the boundary (accurate on-surface virtual casing)
# ---------------------------------------------------------------------------


def plan_vc_precision(
    surface_data: "VmecSurfaceFieldData",
    *,
    digits: int = 4,
    chunk_size: int | str = "auto",
    target_chunk_size: int | str = "auto",
    quad_nt: int | None = None,
    quad_np: int | None = None,
):
    """Select virtual-casing precision from a *concrete* surface, once.

    Returns a :class:`virtual_casing_jax.PrecisionPlan` (quadrature grid sizes +
    singular-patch indices).  Pass it to :func:`plasma_field_on_boundary` or
    :meth:`FreeBoundaryDiffProblem.from_surface_data` via ``precision=`` so the
    plasma field stays differentiable in the boundary geometry, the adaptive
    precision selection (which concretizes surface-derived values) then runs
    here, outside the traced region, on the current concrete boundary.
    """
    _require_vcj()
    cfg = _vcj()["ExteriorFieldConfig"](
        digits=int(digits),
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        dtype="float64",
    )
    field = _vcj()["VirtualCasingExteriorField"](surface_data, cfg)
    return field._vc.plan_precision(digits=int(digits), quad_nt=quad_nt, quad_np=quad_np)


def plasma_field_on_boundary(
    surface_data: "VmecSurfaceFieldData",
    *,
    digits: int = 4,
    chunk_size: int | str = "auto",
    target_chunk_size: int | str = "auto",
    quad_nt: int | None = None,
    quad_np: int | None = None,
    precision=None,
    virtual_casing_field=None,
) -> jax.Array:
    """Plasma's own Cartesian field on its boundary via on-surface virtual casing.

    Uses the accurate singular-quadrature on-surface integral
    ``VirtualCasingJAX.compute_internal_B`` (the same routine the package's parity
    tests exercise), which is well-behaved on the source surface, unlike the
    off-surface schedule, which is near-singular there.  Returns ``(3, nphi,
    ntheta)`` in the same layout as ``surface_data.B_total``.

    This is the ``internal`` virtual-casing branch (currents inside the LCFS =
    the plasma current), i.e. the SIMSOPT ``VirtualCasing.B_external_normal``
    convention: the coils must supply ``-B_plasma . n`` for ``B_out . n = 0``.
    """

    _require_vcj()
    field = virtual_casing_field
    if field is None:
        cfg = _vcj()["ExteriorFieldConfig"](
            digits=int(digits),
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
            dtype="float64",
        )
        field = _vcj()["VirtualCasingExteriorField"](surface_data, cfg)
    elif getattr(field, "surface_data", None) is not surface_data:
        raise ValueError("virtual_casing_field must be prepared from surface_data")
    kwargs: dict[str, Any] = dict(
        digits=int(digits),
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )
    if quad_nt is not None:
        kwargs["quad_nt"] = int(quad_nt)
    if quad_np is not None:
        kwargs["quad_np"] = int(quad_np)
    if precision is not None:
        kwargs["precision"] = precision
    return field.B_plasma_on_surface(**kwargs)


# ---------------------------------------------------------------------------
# Achieved accuracy of the direct off-surface schedule
# ---------------------------------------------------------------------------


def _apriori_error_estimate(field, xyz, order: int):
    """Order-aware a-priori estimate, for derivatives the two-level one cannot see.

    Each spatial derivative multiplies the trapezoid error by roughly the grid
    count, so a grid that gives six digits of ``B`` can give two of its
    curvature.  The a-posteriori estimate differences two levels of the FIELD
    and is blind to that; this one carries the order in its exponent.

    Host-side NumPy, like the grid sizing it shares a module with, so it cannot
    be traced.  A traced caller is told that here rather than meeting it as a
    tracer error from inside the estimate.
    """
    from virtual_casing_jax.error_estimate import (
        boundary_series_from_gamma,
        density_magnitude_from_surface,
        kst_error_estimate,
    )

    points = jnp.asarray(xyz)
    if isinstance(points, jax.core.Tracer):
        raise NotImplementedError(
            "B_error_estimate(order > 0) is host-side and cannot be traced. "
            "Use order=0, which is traceable, or size the grid outside the "
            "trace with virtual_casing_jax.plan_levels and pin the level."
        )
    surface = getattr(field, "surface_data", None)
    if surface is None:
        raise RuntimeError("the exterior field carries no surface data to estimate from")

    series = boundary_series_from_gamma(np.asarray(surface.gamma), int(surface.nfp))
    scale = float(np.sqrt(np.mean(np.sum(np.asarray(surface.B_total) ** 2, axis=0))))
    absolute = kst_error_estimate(
        series, np.asarray(points, dtype=float), field.schedule_levels[-1], order,
        density_magnitude_from_surface(surface))
    return jnp.asarray(absolute / scale)


def offsurface_error_estimate(field, xyz, B_plasma=None, *, order: int = 0) -> jax.Array:
    """Estimated relative error of the direct off-surface plasma field.

    Delegates to ``virtual_casing_jax``'s own achieved-error estimate, which
    also drives the schedule's level choice.  Per target it reports
    ``max(min(|U|, |1 + U|), (relative change between the last two levels) ** 2)``:
    ``U`` is the double-layer potential of a unit density, exactly 0 at a
    target outside the surface and -1 inside it, and halving the spacing
    squares the trapezoid error factor ``exp(-2 pi d / h)``, so the squared
    change extrapolates the finest level's error.  Differences are divided by
    the RMS of ``|B_total|`` on the surface, so the result is dimensionless
    and compares with ``10**-digits``.

    Valid on either side of the surface; a target closer than about two
    source-grid spacings reports a large error.  It certifies the field only:
    each spatial derivative taken through the same level loses roughly a
    factor of the grid count.  The function is traceable.

    Parameters
    ----------
    field:
        A ``virtual_casing_jax.VirtualCasingExteriorField`` using the jitted
        schedule and the internal branch (the VMEX construction).
    xyz:
        Cartesian target points, shape ``(n, 3)``, in metres.
    B_plasma:
        Accepted and ignored.  The estimate now comes back from the same call
        that produces the field, so there is nothing to avoid recomputing.
    order:
        Highest spatial derivative the caller intends to take.  ``0``, the
        default, is the a-posteriori estimate above and is traceable.  A higher
        order uses the a-priori estimate instead, since each derivative
        multiplies the quadrature error by roughly the grid count and the
        two-level difference cannot see that.  The a-priori estimate is
        host-side planning code and is **not traceable**.

    Returns
    -------
    Array of shape ``(n,)``, dimensionless.
    """
    _require_vcj()
    order = int(order)
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    if order > 0:
        return _apriori_error_estimate(field, xyz, order)
    if not bool(getattr(field.config, "use_jit_schedule", True)):
        raise NotImplementedError("the estimate reproduces the jitted schedule only")
    if getattr(field.config, "branch", "internal") != "internal":
        raise NotImplementedError("the estimate covers the internal branch only")
    return field.B_plasma_error_estimate(jnp.asarray(xyz))


def graded_plasma_field(surface_data, points, *, order: int = 0, nodes=None):
    """Internal-branch plasma field near the surface, by a target-graded rule.

    ``B`` and its derivatives up to ``order`` (<= 3), as a tuple of ``order +
    1`` arrays shaped like ``points`` with one more ``3`` axis per order, from
    ``virtual_casing_jax``'s graded rule (see
    ``VirtualCasingExteriorField.B_and_derivatives_accurate_xyz``) at every
    point, on either side of the surface and on it, where the outside limit is
    returned.  ``nodes`` are ``(poloidal, toroidal)`` counts over the full
    torus, default twice the finest schedule level and at least
    ``(256, 512)``.  Traceable and differentiable in
    the points and the surface data.
    """
    _require_vcj()
    field = _vcj()["VirtualCasingExteriorField"](surface_data, _vcj()["ExteriorFieldConfig"](graded_nodes=nodes))
    return field.B_and_derivatives_accurate_xyz(points, order=order, tol=-1.0)[0]


# ---------------------------------------------------------------------------
# External-field evaluation on the boundary (differentiable in the dofs)
# ---------------------------------------------------------------------------


def external_B_cartesian(
    external_field: Any,
    gamma: jax.Array,
    phi_grid: jax.Array | None = None,
) -> jax.Array:
    """Cartesian external field at boundary points ``gamma`` = ``(3, nphi, ntheta)``.

    Dispatches on the external-field type, staying differentiable in its dofs:

    - :class:`~vmex.core.mgrid.MgridField` -> trilinear mgrid (diff. in
      ``extcur``), or any field with the same ``b_cyl(r, phi, z)`` method,
      such as an ESSOS ``BiotSavart`` field,
    - a plain callable ``xyz(..., 3) -> B(..., 3)`` (e.g. an ESSOS ``Coils``
      Biot-Savart field, ``lambda pts: coils.B(pts)``; diff. in its own dofs).

    Returns ``(3, nphi, ntheta)``.
    """

    x, y, z = gamma[0], gamma[1], gamma[2]

    if isinstance(external_field, MgridField) or hasattr(external_field, "b_cyl"):
        r = jnp.sqrt(x * x + y * y)
        phi = jnp.arctan2(y, x) if phi_grid is None else phi_grid[:, None]
        Br, Bphi, Bz = external_field.b_cyl(r, phi, z)
        cphi, sphi = jnp.cos(phi), jnp.sin(phi)
        Bx = Br * cphi - Bphi * sphi
        By = Br * sphi + Bphi * cphi
        return jnp.stack([Bx, By, Bz], axis=0)

    if callable(external_field):
        pts = jnp.stack([x, y, z], axis=-1)
        B = jnp.asarray(external_field(pts))
        return jnp.moveaxis(B, -1, 0) if B.shape[-1] == 3 else B

    raise TypeError(
        f"external_field must have b_cyl (e.g. an MgridField) or be callable, got {type(external_field).__name__}"
    )


# ---------------------------------------------------------------------------
# Prescribed plasma-vacuum interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterfaceReport:
    """Area-weighted RMS of the three interface conditions, each relative to ``|B_in|``.

    ``normal`` is ``B_out . n``, ``pressure`` is ``(|B_out|^2 - |B_in|^2 - 2 mu0 p) / 2`` and
    ``sheet_current`` is ``|n x (B_out - B_in)| = mu0 |K|``; ``normal_max`` is the largest
    ``|B_out . n| / |B_in|`` on the grid.  All three vanish on a free boundary without a sheet
    current (Conlin et al. 2024, arXiv:2412.05680, Section 3, Eqs. 2-4).
    """

    normal: float
    pressure: float
    sheet_current: float
    normal_max: float

    @classmethod
    def from_rows(cls, rows: Any, weights: Any) -> "InterfaceReport":
        """The report of :meth:`PlasmaVacuumInterface.residual_rows` with area weights ``weights``."""

        rows, weights = np.asarray(rows), np.asarray(weights)

        def rms(value):
            return float(np.sqrt(np.sum(weights * value**2)))

        return cls(normal=rms(rows[0]), pressure=rms(rows[1]), sheet_current=rms(np.linalg.norm(rows[2:], axis=0)),
                   normal_max=float(np.max(np.abs(rows[0]))))


@dataclass(frozen=True)
class PlasmaVacuumInterface:
    """Differentiable virtual-casing residuals on one prescribed interface.

    Bundles the (constant, coil-dof-independent) boundary geometry and plasma
    field, precomputed once via virtual casing, with objective methods that are
    smooth JAX functions of an external field's dofs.  Build with
    :meth:`from_wout` (or :meth:`from_equilibrium`).

    Attributes
    ----------
    gamma, normal:
        Boundary position and outward unit normal, ``(3, nphi, ntheta)``.
    weights:
        Area-element weights (surface Jacobian), normalised to sum 1.
    phi_grid:
        Per-toroidal-plane physical angle ``(nphi,)`` (for the mgrid path).
    Bn_plasma:
        Plasma's own normal field ``B_plasma . n`` on the boundary ``(nphi,
        ntheta)``, constant w.r.t. the coil dofs.
    B_plasma:
        Plasma's own Cartesian field on the boundary ``(3, nphi, ntheta)``.
    Bin_mag2:
        ``|B_total|^2`` (internal side) on the boundary ``(nphi, ntheta)``.
    p_edge:
        Edge pressure [Pa] for the pressure-balance residual (0 at a true LCFS).
    B_in:
        Internal-side total field ``(3, nphi, ntheta)``, for the sheet current
        (``None`` on an interface built without it).
    """

    gamma: jax.Array
    normal: jax.Array
    weights: jax.Array
    phi_grid: jax.Array
    Bn_plasma: jax.Array
    B_plasma: jax.Array
    Bin_mag2: jax.Array
    p_edge: float
    nfp: int
    B_in: jax.Array | None = None

    # -- constructors ---------------------------------------------------------

    @classmethod
    def from_surface_data(
        cls,
        surface_data: "VmecSurfaceFieldData",
        *,
        p_edge: float = 0.0,
        digits: int = 4,
        chunk_size: int | str = "auto",
        target_chunk_size: int | str = "auto",
        quad_nt: int | None = None,
        quad_np: int | None = None,
        precision=None,
        virtual_casing_field=None,
    ) -> "PlasmaVacuumInterface":
        """Precompute the constants (virtual-casing plasma field) from surface data.

        Pass ``precision`` (from :func:`plan_vc_precision`, selected once from a
        concrete surface) when this runs inside a ``jax.grad`` over the boundary
        geometry, so the virtual-casing plasma field is differentiable in the
        surface rather than tripping the precision auto-selection's concretization.
        """

        _require_vcj()
        gamma = jnp.asarray(surface_data.gamma)
        normal = jnp.asarray(surface_data.normal)
        area = jnp.linalg.norm(jnp.asarray(surface_data.area_vector), axis=0)
        weights = area / jnp.sum(area)
        phi_grid = jnp.asarray(surface_data.phi)

        B_plasma = plasma_field_on_boundary(
            surface_data, digits=digits, chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
            quad_nt=quad_nt, quad_np=quad_np, precision=precision,
            virtual_casing_field=virtual_casing_field,
        )
        Bn_plasma = jnp.sum(B_plasma * normal, axis=0)
        B_in = jnp.asarray(surface_data.B_total)
        Bin_mag2 = jnp.sum(B_in**2, axis=0)
        return cls(
            gamma=gamma,
            normal=normal,
            weights=weights,
            phi_grid=phi_grid,
            Bn_plasma=Bn_plasma,
            B_plasma=B_plasma,
            Bin_mag2=Bin_mag2,
            p_edge=float(p_edge),
            nfp=int(surface_data.nfp),
            B_in=B_in,
        )

    @classmethod
    def from_wout(
        cls,
        wout,
        *,
        nphi: int = 32,
        ntheta: int = 32,
        s_index: int = -1,
        p_edge: float = 0.0,
        digits: int = 4,
        chunk_size: int | str = "auto",
        target_chunk_size: int | str = "auto",
        quad_nt: int | None = None,
        quad_np: int | None = None,
    ) -> "PlasmaVacuumInterface":
        """Build from a converged/trial wout (see :func:`surface_field_data_from_wout`)."""

        sd = surface_field_data_from_wout(wout, nphi=nphi, ntheta=ntheta, s_index=s_index)
        return cls.from_surface_data(
            sd, p_edge=p_edge, digits=digits, chunk_size=chunk_size,
            target_chunk_size=target_chunk_size, quad_nt=quad_nt, quad_np=quad_np,
        )

    @classmethod
    def from_equilibrium(cls, eq, **kwargs) -> "PlasmaVacuumInterface":
        """Build from an :class:`~vmex.core.optimize.Equilibrium` (uses ``eq.wout``)."""

        wout = eq.wout if hasattr(eq, "wout") else eq
        return cls.from_wout(wout, **kwargs)

    # -- field evaluation -----------------------------------------------------

    def external_B(self, external_field: Any) -> jax.Array:
        """External Cartesian field ``B_ext`` on the boundary, ``(3, nphi, ntheta)``."""

        return external_B_cartesian(external_field, self.gamma, self.phi_grid)

    def external_Bn(self, external_field: Any) -> jax.Array:
        """External normal field ``B_ext . n`` on the boundary, ``(nphi, ntheta)``."""

        return jnp.sum(self.external_B(external_field) * self.normal, axis=0)

    def total_B_out(self, external_field: Any) -> jax.Array:
        """Vacuum-side total field ``B_out = B_plasma + B_ext``, ``(3, nphi, ntheta)``."""

        return self.B_plasma + self.external_B(external_field)

    # -- residuals ------------------------------------------------------------

    def bnormal_residual(self, external_field: Any) -> jax.Array:
        """Free-boundary normal residual ``(B_plasma + B_ext) . n``, ``(nphi, ntheta)``.

        Zero for a self-consistent free-boundary equilibrium; equals
        ``B_ext . n - B_external_normal`` in the SIMSOPT stage-2 convention.
        """

        return self.Bn_plasma + self.external_Bn(external_field)

    def pressure_balance_residual(self, external_field: Any) -> jax.Array:
        """Pressure-balance residual ``|B_out|^2 - |B_in|^2 - 2 mu0 p``, ``(nphi, ntheta)``."""

        Bout2 = jnp.sum(self.total_B_out(external_field) ** 2, axis=0)
        return Bout2 - self.Bin_mag2 - 2.0 * MU0 * self.p_edge

    def sheet_current_residual(self, external_field: Any) -> jax.Array:
        """Tangential jump ``n x (B_out - B_in) = mu0 K``, ``(3, nphi, ntheta)``.

        Zero on a free boundary without a sheet current.  A NESTOR boundary
        satisfies the normal and pressure-balance conditions but not this one.
        """

        if self.B_in is None:
            raise ValueError("the sheet current needs B_in: build the interface with from_surface_data")
        return jnp.cross(self.normal, self.total_B_out(external_field) - self.B_in, axis=0)

    def residual_rows(self, external_field: Any) -> jax.Array:
        """The three conditions relative to ``|B_in|``, ``(5, nphi, ntheta)``.

        Rows: ``B_out . n``, the pressure-balance jump over ``2 |B_in|``, and
        the three Cartesian components of ``n x (B_out - B_in)``, each divided
        by ``|B_in|``.  Traceable in the external field.
        """

        scale = jnp.sqrt(self.Bin_mag2)
        normal = self.bnormal_residual(external_field) / scale
        pressure = self.pressure_balance_residual(external_field) / (2.0 * self.Bin_mag2)
        sheet = self.sheet_current_residual(external_field) / scale
        return jnp.concatenate([normal[None], pressure[None], sheet])

    def report(self, external_field: Any) -> InterfaceReport:
        """RMS of the three conditions relative to ``|B_in|`` (an :class:`InterfaceReport`)."""

        return InterfaceReport.from_rows(self.residual_rows(external_field), self.weights)

    # -- scalar objectives (weighted mean squares) ----------------------------

    def bnormal_objective(self, external_field: Any) -> jax.Array:
        """Area-weighted mean square of :meth:`bnormal_residual` (a scalar)."""

        r = self.bnormal_residual(external_field)
        return jnp.sum(self.weights * r * r)

    def pressure_balance_objective(self, external_field: Any) -> jax.Array:
        """Area-weighted mean square of :meth:`pressure_balance_residual` (a scalar)."""

        r = self.pressure_balance_residual(external_field)
        return jnp.sum(self.weights * r * r)

    def sheet_current_objective(self, external_field: Any) -> jax.Array:
        """Area-weighted mean square of :meth:`sheet_current_residual` (a scalar)."""

        r = self.sheet_current_residual(external_field)
        return jnp.sum(self.weights * jnp.sum(r * r, axis=0))

    def objective(self, external_field: Any, *, pressure_weight: float = 0.0) -> jax.Array:
        """Combined residual ``J_bn + pressure_weight * J_pressure`` (a scalar)."""

        j = self.bnormal_objective(external_field)
        if pressure_weight:
            j = j + float(pressure_weight) * self.pressure_balance_objective(external_field)
        return j


# Published before the prescribed-interface/free-boundary distinction was made
# explicit. Keep the old class name as an exact alias through the 0.x series.
FreeBoundaryDiffProblem = PlasmaVacuumInterface
