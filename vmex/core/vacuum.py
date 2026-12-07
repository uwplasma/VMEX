"""NESTOR vacuum solve (Merkel Green's-function method), pure JAX.

Computes the scalar magnetic potential on the plasma boundary from the
normal component of the external field, following P. Merkel
[J. Comp. Phys. 66, 83 (1986)] as implemented by VMEC2000's NESTOR
(``Sources/NESTOR_vacuum/{precal,surface,bextern,analyt,greenf,fourp,
fouri,scalpot,vacuum}.f``).

The math is ported from the legacy parity-proven implementation
(``vmex.solvers.free_boundary.jax_nestor_operator``, host table
builders (and ``...free_boundary.adjoint.vmec_nestor``) the JAX
assembly), cleaned into one module:

- :func:`vacuum_basis`, all geometry-independent tables (VMEC ``precal.f``:
  mode tables, weighted sin/cos projection bases, ``cmns`` analytic-integral
  coefficients, tan tables, per-period trig tables, ``fourp`` index maps).
  Host NumPy, cached per resolution.
- :func:`make_vacuum_solver`, jit-compiled closures over a basis:

  * ``full(boundary, bexni)``: the complete NESTOR update
    (``ivacskip == 0``): non-singular Green-function source/kernel
    (``greenf`` + ``fourp``), analytic singular terms (``analyt``), mode
    projection (``fouri``) and the dense ``mnpd2 x mnpd2`` solve
    (``solver``), returns ``potvac`` plus the cached pieces
    (``mode_matrix`` = ``amatsav``, ``bvec_nonsing`` = ``bvecsav``).
  * ``skip(boundary, bexni, bvec_nonsing, mode_matrix)``: the incremental
    update (``ivacskip != 0``): only the analytic source is recomputed and
    the cached matrix is reused (``scalpot.f`` skip branch).
  * ``full_cached`` and ``skip_cached``: carry LU factors across skip updates.

- :func:`vacuum_channels`, surface field from ``potvac``:
  ``B_u = bexu + d(pot)/du`` etc., contravariant components through the
  boundary metric, and ``bsqvac = |B|^2/2`` (``vacuum.f`` tail).

Conventions (identical to VMEC NESTOR):

- Angular grid: ``theta_j = 2*pi*j/nu_full`` for ``j < ntheta3`` (full range
  when ``lasym``), ``zeta_k = 2*pi*k/nzeta`` per field period.
- ``Rv/Zv`` and the second derivatives are *geometric-phi* derivatives
  (``xn = n*nfp`` in ``surface.f``); the ``onp = 1/nfp`` factors below fold
  them into per-period metric quantities exactly as ``surface.f`` does.
- ``bexni = -(B.n) * wint * (2*pi)**2`` with the *non-unit* normal
  ``n = signgs*(R*Zu, Ru*Zv - Rv*Zu, -R*Ru)`` (``bextern.f``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve

__all__ = [
    "VacuumBasis",
    "VacuumBoundary",
    "VacuumSkipCache",
    "build_cmns",
    "make_vacuum_solver",
    "precal_tan_tables",
    "vacuum_basis",
    "vacuum_channels",
]

Array = Any


# ---------------------------------------------------------------------------
# Host precomputation (precal.f)
# ---------------------------------------------------------------------------


def build_cmns(*, mf: int, nf: int, onp: float) -> np.ndarray:
    """VMEC ``precal.f`` ``cmns(l, m, n)`` analytic-integral coefficients."""
    mf = max(0, int(mf))
    nf = max(0, int(nf))
    lmax = mf + nf
    cmn = np.zeros((lmax + 1, mf + 1, nf + 1), dtype=float)
    for m in range(mf + 1):
        for n in range(nf + 1):
            jmn = m + n
            imn = m - n
            kmn = abs(imn)
            smn = (jmn + kmn) // 2
            f1 = 1.0
            f2 = 1.0
            f3 = 1.0
            for i in range(1, kmn + 1):
                f1 *= float(smn + 1 - i)
                f2 *= float(i)
            for ell in range(kmn, jmn + 1, 2):
                cmn[ell, m, n] = (f1 / (f2 * f3)) * ((-1.0) ** ((ell - imn) // 2))
                f1 = f1 * 0.25 * float((jmn + ell + 2) * (jmn - ell))
                f2 = f2 * 0.5 * float(ell + 2 + kmn)
                f3 = f3 * 0.5 * float(ell + 2 - kmn)

    alp = 2.0 * np.pi * float(onp)
    cmns = np.zeros_like(cmn)
    if mf >= 1 and nf >= 1:
        cmns[:, 1:, 1:] = 0.5 * alp * (
            cmn[:, 1:, 1:] + cmn[:, :mf, 1:] + cmn[:, 1:, :nf] + cmn[:, :mf, :nf]
        )
    if mf >= 1:
        cmns[:, 1:, 0] = 0.5 * alp * (cmn[:, 1:, 0] + cmn[:, :mf, 0])
    if nf >= 1:
        cmns[:, 0, 1:] = 0.5 * alp * (cmn[:, 0, 1:] + cmn[:, 0, :nf])
    cmns[:, 0, 0] = 0.5 * alp * (cmn[:, 0, 0] + cmn[:, 0, 0])
    return cmns


def precal_tan_tables(*, nu: int, nv: int, nvper: int) -> tuple[np.ndarray, np.ndarray]:
    """VMEC ``precal.f`` ``tanu/tanv`` tables consumed by ``greenf.f``."""
    nu = max(1, int(nu))
    nv = max(1, int(nv))
    nvper = max(1, int(nvper))
    kp_count = int(nvper) if int(nv) == 1 else 1
    nuv_tan = int(2 * nu * nv * kp_count)
    tanu = np.zeros((nuv_tan,), dtype=float)
    tanv = np.zeros((nuv_tan,), dtype=float)
    alu = 2.0 * np.pi / float(nu)
    alv = 2.0 * np.pi / float(nv)
    alp_per = 2.0 * np.pi / float(nvper)
    epstan = np.finfo(float).eps
    bigno = 1.0e50
    i = 0
    for kp in range(1, kp_count + 1):
        argp = 0.5 * alp_per * float(kp - 1)
        for ku in range(1, 2 * nu + 1):
            argu = 0.5 * alu * float(ku - 1)
            near_quarter = (
                abs(argu - 0.25 * 2.0 * np.pi) < epstan
                or abs(argu - 0.75 * 2.0 * np.pi) < epstan
            )
            for kv in range(1, nv + 1):
                argv = 0.5 * alv * float(kv - 1) + argp
                tanu[i] = bigno if near_quarter else 2.0 * np.tan(argu)
                tanv[i] = bigno if abs(argv - 0.25 * 2.0 * np.pi) < epstan else 2.0 * np.tan(argv)
                i += 1
    return tanu, tanv


@dataclass(frozen=True, eq=False)
class VacuumBasis:
    """Geometry-independent NESTOR tables (host NumPy; ``precal.f``).

    Shapes: ``sin_phase/cos_phase/sinmni/cosmni`` are ``(nuv3, mnpd)``;
    ``theta/zeta/wint`` are flat ``(nuv3,)`` over the reduced ``(ntheta3,
    nzeta)`` grid; ``cmns`` is ``(mf+nf+1, mf+1, nf+1)``.
    """

    mf: int
    nf: int
    nfp: int
    nvper: int
    lasym: bool
    ntheta3: int
    nzeta: int
    nu_full: int
    nuv3: int
    nuv_full: int
    mnpd: int
    mnpd2: int
    mn0: int
    onp: float
    theta: np.ndarray
    zeta: np.ndarray
    wint: np.ndarray
    xmpot: np.ndarray
    n_raw: np.ndarray
    sin_phase: np.ndarray
    cos_phase: np.ndarray
    sinmni: np.ndarray
    cosmni: np.ndarray
    imirr: np.ndarray
    imirr_full: np.ndarray
    cmns: np.ndarray
    # -- greenf/fourp tables -------------------------------------------------
    idx_all: np.ndarray
    tanu: np.ndarray
    tanv: np.ndarray
    cosuv: np.ndarray
    sinuv: np.ndarray
    cosper: np.ndarray
    sinper: np.ndarray
    cosv_tab: np.ndarray
    sinv_tab: np.ndarray
    cosui: np.ndarray
    sinui: np.ndarray


def vacuum_basis(
    *,
    mf: int,
    nf: int,
    ntheta3: int,
    nzeta: int,
    nfp: int,
    lasym: bool,
    wint: np.ndarray,
) -> VacuumBasis:
    """Build every geometry-independent NESTOR table for one resolution.

    ``mf = mpol + 1`` and ``nf = ntor`` (VMEC ``vacmod0``); ``wint`` are the
    VMEC angular integration weights on the ``(ntheta3, nzeta)`` grid.
    Ported from the legacy ``build_vmec_mode_basis`` +
    ``ensure_vmec_nonsingular_kernel_tables``.
    """
    ntheta3 = int(ntheta3)
    nzeta = int(nzeta)
    nfp = max(1, int(nfp))
    mf = max(0, int(mf))
    nf = max(0, int(nf))
    lasym = bool(lasym)
    onp = 1.0 / float(nfp)
    nvper = 64 if nzeta == 1 else nfp

    pi2 = 2.0 * np.pi
    nu_full = int(ntheta3) if lasym else max(int(ntheta3), 2 * (int(ntheta3) - 1))
    theta = (pi2 / float(max(1, nu_full))) * np.arange(ntheta3, dtype=float)
    zeta = (pi2 / float(max(1, nzeta))) * np.arange(nzeta, dtype=float)
    th = np.broadcast_to(theta[:, None], (ntheta3, nzeta)).reshape(-1)
    ze = np.broadcast_to(zeta[None, :], (ntheta3, nzeta)).reshape(-1)

    w = np.asarray(wint, dtype=float).reshape(-1)
    if w.size != th.size:
        raise ValueError(f"wint size {w.size} != nuv3 {th.size}")

    # Mode table: n outer (-nf..nf), m inner (0..mf) — VMEC fouri.f order.
    mvals: list[int] = []
    nvals: list[int] = []
    for n in range(-nf, nf + 1):
        for m in range(0, mf + 1):
            mvals.append(m)
            nvals.append(n)
    xmpot = np.asarray(mvals, dtype=np.int64)
    n_raw = np.asarray(nvals, dtype=np.int64)
    mnpd = int(xmpot.size)
    mnpd2 = int(mnpd * (2 if lasym else 1))
    mn0 = int(np.flatnonzero((xmpot == 0) & (n_raw == 0))[0])

    phase = (xmpot[None, :] * th[:, None]) - (n_raw[None, :] * ze[:, None])
    sin_phase = np.sin(phase)
    cos_phase = np.cos(phase)
    weight = ((pi2 * pi2) * w)[:, None]

    idx = np.arange(th.size, dtype=np.int64)
    lt = idx // max(1, nzeta)
    lz = idx % max(1, nzeta)
    if lasym or (nu_full == ntheta3):
        lt_m = (ntheta3 - lt) % max(1, ntheta3)
    else:
        lt_m_full = (nu_full - lt) % max(1, nu_full)
        lt_m = np.minimum(lt_m_full, (nu_full - lt_m_full) % max(1, nu_full))
    lz_m = (nzeta - lz) % max(1, nzeta)
    imirr = (lt_m * nzeta + lz_m).astype(np.int64)
    nuv_full = int(max(1, nu_full) * max(1, nzeta))
    idx_full = np.arange(nuv_full, dtype=np.int64)
    ku_m_full = (nu_full - idx_full // max(1, nzeta)) % max(1, nu_full)
    kv_m_full = (nzeta - idx_full % max(1, nzeta)) % max(1, nzeta)
    imirr_full = (ku_m_full * nzeta + kv_m_full).astype(np.int64)

    # -- greenf/fourp trig tables (ensure_vmec_nonsingular_kernel_tables) ---
    nu = nu_full
    nv = nzeta
    tanu, tanv = precal_tan_tables(nu=nu, nv=nv, nvper=nvper)
    alv = pi2 / float(max(1, nv))
    alvp = onp * alv
    kv = np.arange(nv, dtype=np.int64)
    cosuv = np.broadcast_to(np.cos(alvp * kv)[None, :], (nu, nv)).reshape(-1)
    sinuv = np.broadcast_to(np.sin(alvp * kv)[None, :], (nu, nv)).reshape(-1)
    alp_per = pi2 / float(max(1, nvper))
    cosper = np.cos(alp_per * np.arange(nvper, dtype=float))
    sinper = np.sin(alp_per * np.arange(nvper, dtype=float))

    kv_idx = np.arange(nv, dtype=float)
    n_idx = np.arange(nf + 1, dtype=float)[:, None]
    cosv_tab = np.cos(alv * n_idx * kv_idx[None, :])
    sinv_tab = np.sin(alv * n_idx * kv_idx[None, :])

    alu = pi2 / float(max(1, nu))
    nu_fourp = int(nu // 2 + 1)
    ku_idx = np.arange(nu_fourp, dtype=float)
    m_idx = np.arange(mf + 1, dtype=float)[:, None]
    cosui = np.cos(alu * m_idx * ku_idx[None, :]) * (alu * alv * 2.0)
    sinui = np.sin(alu * m_idx * ku_idx[None, :]) * (alu * alv * 2.0)
    cosui[:, 0] *= 0.5
    cosui[:, -1] *= 0.5

    return VacuumBasis(
        mf=mf, nf=nf, nfp=nfp, nvper=nvper, lasym=lasym,
        ntheta3=ntheta3, nzeta=nzeta, nu_full=nu_full,
        nuv3=int(th.size), nuv_full=nuv_full, mnpd=mnpd, mnpd2=mnpd2,
        mn0=mn0, onp=onp,
        theta=th, zeta=ze, wint=w, xmpot=xmpot, n_raw=n_raw,
        sin_phase=sin_phase, cos_phase=cos_phase,
        sinmni=weight * sin_phase, cosmni=weight * cos_phase,
        imirr=imirr, imirr_full=imirr_full,
        cmns=build_cmns(mf=mf, nf=nf, onp=onp),
        idx_all=np.arange(nuv_full, dtype=np.int64),
        tanu=tanu, tanv=tanv, cosuv=cosuv, sinuv=sinuv,
        cosper=cosper, sinper=sinper,
        cosv_tab=cosv_tab, sinv_tab=sinv_tab, cosui=cosui, sinui=sinui,
    )


# ---------------------------------------------------------------------------
# Boundary bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VacuumBoundary:
    """Boundary geometry on the reduced ``(ntheta3, nzeta)`` grid.

    ``Ru/Zu``: theta derivatives; ``Rv/Zv`` (and all second derivatives):
    *geometric-phi* derivatives (``xn = n*nfp``), exactly as ``surface.f``.
    """

    R: Array
    Z: Array
    Ru: Array
    Zu: Array
    Rv: Array
    Zv: Array
    ruu: Array
    ruv: Array
    rvv: Array
    zuu: Array
    zuv: Array
    zvv: Array


jax.tree_util.register_dataclass(
    VacuumBoundary,
    data_fields=["R", "Z", "Ru", "Zu", "Rv", "Zv", "ruu", "ruv", "rvv", "zuu", "zuv", "zvv"],
    meta_fields=[],
)


# ---------------------------------------------------------------------------
# JAX assembly (greenf/fourp, analyt, fouri)
# ---------------------------------------------------------------------------


def _full_grid_from_active(b: VacuumBoundary, basis: VacuumBasis) -> tuple[Array, ...]:
    """Extend stellarator-symmetric active-grid geometry to the full grid.

    Symmetric runs sample only ``ntheta3 = ntheta1/2 + 1`` rows; the
    non-singular Green block needs all ``nu_full`` rows, rebuilt through
    stellarator symmetry ``(u, v) -> (-u, -v)``: ``R(-u,-v) = R(u,v)``,
    ``Z(-u,-v) = -Z(u,v)`` etc.  For ``lasym`` runs the active grid *is* the
    full grid.  (Second derivatives are only used on the primed (active)
    rows, so their mirrored rows stay zero, as in the legacy port.)
    """
    ntheta3, nv = int(basis.ntheta3), int(basis.nzeta)
    nu_full = int(basis.nu_full)
    arrays = (b.R, b.Z, b.Ru, b.Zu, b.Rv, b.Zv, b.ruu, b.ruv, b.rvv, b.zuu, b.zuv, b.zvv)
    if basis.lasym or nu_full == ntheta3:
        return tuple(jnp.asarray(a) for a in arrays)
    shape_full = (nu_full, nv)
    signs = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0)  # R, Z, Ru, Zu, Rv, Zv
    out: list[Array] = []
    kv_m = (nv - np.arange(nv, dtype=np.int64)) % max(1, nv)
    rows = [
        (ku, (nu_full - ku) % max(1, nu_full))
        for ku in range(1, max(1, ntheta3 - 1))
        if ((nu_full - ku) % max(1, nu_full)) >= ntheta3
    ]
    for i, arr in enumerate(arrays):
        a = jnp.asarray(arr)
        full = jnp.zeros(shape_full, dtype=a.dtype).at[:ntheta3, :].set(a)
        if i < 6:
            for ku, km in rows:
                full = full.at[km, :].set(signs[i] * a[ku, kv_m])
        out.append(full)
    return tuple(out)


def _fourp_tables(basis: VacuumBasis) -> dict[str, np.ndarray]:
    """``fourp.f`` mode-projection index/coefficient tables (host)."""
    nv = int(basis.nzeta)
    nf = int(basis.nf)
    mf = int(basis.mf)
    nu_fourp = int(basis.cosui.shape[1])
    iuv_grid = (
        np.arange(nu_fourp, dtype=np.int64)[:, None] * nv
        + np.arange(nv, dtype=np.int64)[None, :]
    )
    iref_grid = basis.imirr_full[iuv_grid]
    mf1 = mf + 1
    idx_p_rows: list[int] = []
    idx_m_rows: list[int] = []
    negative_positions: list[int] = []
    flat_pos = 0
    for m in range(mf + 1):
        for n in range(nf + 1):
            idx_p_rows.append(m + (n + nf) * mf1)
            if n != 0 and m != 0:
                idx_m_rows.append(m + ((-n) + nf) * mf1)
                negative_positions.append(flat_pos)
            flat_pos += 1
    return {
        "iuv_grid": iuv_grid.astype(np.int32),
        "iref_grid": np.asarray(iref_grid, dtype=np.int32),
        "cosv_modes": 0.5 * basis.onp * basis.cosv_tab[: nf + 1, :],
        "sinv_modes": 0.5 * basis.onp * basis.sinv_tab[: nf + 1, :],
        "idx_p_flat": np.asarray(idx_p_rows, dtype=np.int32),
        "idx_m_negative": np.asarray(idx_m_rows, dtype=np.int32),
        "negative_positions": np.asarray(negative_positions, dtype=np.int32),
        "sinm_sym": basis.sinui[: mf + 1, :],
        "cosm_sym": -basis.cosui[: mf + 1, :],
        "sinm_asym": basis.cosui[: mf + 1, :],
        "cosm_asym": basis.sinui[: mf + 1, :],
    }


def _nonsingular_terms(
    full: tuple[Array, ...], bexni: Array, basis: VacuumBasis, signgs: int
) -> tuple[Array, Array]:
    """``greenf.f`` + ``fourp.f``: non-singular source ``gstore`` and kernel ``grpmn``.

    Ported from the legacy ``vmec_nonsingular_terms_from_bexni_jax``
    (a ``lax.scan`` over primed points ``ip``).
    """
    R2, Z2, Ru2, Zu2, Rv2, Zv2, ruu2, ruv2, rvv2, zuu2, zuv2, zvv2 = full
    nu = int(basis.nu_full)
    nv = int(basis.nzeta)
    nuv_full = int(nu * nv)
    nuv3 = int(basis.nuv3)
    mnpd = int(basis.mnpd)
    mnpd2 = int(basis.mnpd2)
    onp = float(basis.onp)
    sign = float(int(signgs))
    nvper = int(basis.nvper)
    lasym = bool(basis.lasym)

    Rf = jnp.reshape(R2, (-1,))
    Zf = jnp.reshape(Z2, (-1,))
    R_uf = jnp.reshape(Ru2, (-1,))
    Z_uf = jnp.reshape(Zu2, (-1,))
    R_vf = jnp.reshape(Rv2, (-1,))
    Z_vf = jnp.reshape(Zv2, (-1,))
    ruuf = jnp.reshape(ruu2, (-1,))
    ruvf = jnp.reshape(ruv2, (-1,))
    rvvf = jnp.reshape(rvv2, (-1,))
    zuuf = jnp.reshape(zuu2, (-1,))
    zuvf = jnp.reshape(zuv2, (-1,))
    zvvf = jnp.reshape(zvv2, (-1,))

    snr = sign * Rf * Z_uf
    snv = sign * (R_uf * Z_vf - R_vf * Z_uf)
    snz = -sign * Rf * R_uf
    drv = -(Rf * snr + Zf * snz)
    guu_b = R_uf * R_uf + Z_uf * Z_uf
    guv_b = (R_uf * R_vf + Z_uf * Z_vf) * onp * 2.0
    gvv_b = (R_vf * R_vf + Z_vf * Z_vf + Rf * Rf) * (onp * onp)
    auu = 0.5 * (snr * ruuf + snz * zuuf)
    auv = (snr * ruvf + snv * R_uf + snz * zuvf) * onp
    avv = (snv * R_vf + 0.5 * (snr * (rvvf - Rf) + snz * zvvf)) * (onp * onp)
    rzb2 = Rf * Rf + Zf * Zf

    idx_all = jnp.asarray(basis.idx_all, dtype=jnp.int32)
    tanu = jnp.asarray(basis.tanu)
    tanv = jnp.asarray(basis.tanv)
    cosper = jnp.asarray(basis.cosper)
    sinper = jnp.asarray(basis.sinper)
    rcosuv = Rf * jnp.asarray(basis.cosuv)
    rsinuv = Rf * jnp.asarray(basis.sinuv)
    bex = jnp.reshape(jnp.asarray(bexni), (-1,))[:nuv3]

    ft = _fourp_tables(basis)
    iuv_grid = jnp.asarray(ft["iuv_grid"])
    iref_grid = jnp.asarray(ft["iref_grid"])
    cosv_modes = jnp.asarray(ft["cosv_modes"])
    sinv_modes = jnp.asarray(ft["sinv_modes"])
    idx_p_flat = jnp.asarray(ft["idx_p_flat"])
    idx_m_negative = jnp.asarray(ft["idx_m_negative"])
    negative_positions = jnp.asarray(ft["negative_positions"])
    sinm_sym = jnp.asarray(ft["sinm_sym"])
    cosm_sym = jnp.asarray(ft["cosm_sym"])
    sinm_asym = jnp.asarray(ft["sinm_asym"])
    cosm_asym = jnp.asarray(ft["cosm_asym"])

    def _ip_body(ip: Array) -> tuple[Array, ...]:
        ip = jnp.asarray(ip, dtype=jnp.int32)
        xip = rcosuv[ip]
        yip = rsinuv[ip]
        ivoff = jnp.asarray(nuv_full, dtype=jnp.int32) - ip
        iskip = ip // jnp.asarray(max(1, nv), dtype=jnp.int32)
        iuoff = jnp.asarray(nuv_full, dtype=jnp.int32) - jnp.asarray(nv, dtype=jnp.int32) * iskip
        gsave = rzb2[ip] + rzb2 - 2.0 * Zf[ip] * Zf
        dsave = drv[ip] + Zf * snz[ip]
        delgr = jnp.zeros((nuv_full,), dtype=Rf.dtype)
        delgrp = jnp.zeros((nuv_full,), dtype=Rf.dtype)

        for kp in range(nvper):
            xper = xip * cosper[kp] - yip * sinper[kp]
            yper = yip * cosper[kp] + xip * sinper[kp]
            sxsave = (snr[ip] * xper - snv[ip] * yper) / Rf[ip]
            sysave = (snr[ip] * yper + snv[ip] * xper) / Rf[ip]
            base = gsave - 2.0 * (xper * rcosuv + yper * rsinuv)
            deriv_num = rcosuv * sxsave + rsinuv * sysave + dsave

            if kp == 0 or nv == 1:
                tidx_u = idx_all + iuoff
                ivoff_k = ivoff + jnp.asarray(2 * nu * kp if nv == 1 else 0, dtype=jnp.int32)
                tidx_v = idx_all + ivoff_k
                tanu_use = tanu[tidx_u]
                tanv_use = tanv[tidx_v]
                ga1 = tanu_use * (guu_b[ip] * tanu_use + guv_b[ip] * tanv_use) \
                    + gvv_b[ip] * tanv_use * tanv_use
                ga2 = (tanu_use * (auu[ip] * tanu_use + auv[ip] * tanv_use)
                       + avv[ip] * tanv_use * tanv_use) / ga1
                ga1s = 1.0 / jnp.sqrt(ga1)
                mask = idx_all != ip if kp == 0 else jnp.ones((nuv_full,), dtype=bool)
                safe_base = jnp.where(mask, base, 1.0)
                ftemp = 1.0 / safe_base
                htemp = jnp.sqrt(ftemp)
                deriv = ftemp * htemp * deriv_num
                delgr = delgr + jnp.where(mask, htemp - ga1s, 0.0)
                delgrp = delgrp + jnp.where(mask, deriv - ga2 * ga1s, 0.0)
            else:
                ftemp = 1.0 / base
                htemp = jnp.sqrt(ftemp)
                delgr = delgr + htemp
                delgrp = delgrp + ftemp * htemp * deriv_num

        if nv == 1 and nvper > 1:
            scale = 1.0 / float(nvper)
            delgr = delgr * scale
            delgrp = delgrp * scale

        del_iuv = delgrp[iuv_grid]
        del_ref = delgrp[iref_grid]

        def project(ka_grid, sin_m, cos_m):
            g1 = jnp.einsum("uv,fv->uf", ka_grid, cosv_modes)
            g2 = jnp.einsum("uv,fv->uf", ka_grid, sinv_modes)
            gcos = jnp.einsum("mu,uf->mf", sin_m, g1)
            gsin = jnp.einsum("mu,uf->mf", cos_m, g2)
            return jnp.reshape(gcos + gsin, (-1,)), jnp.reshape(gcos - gsin, (-1,))

        out = (bex[ip] * delgr, *project(del_iuv - del_ref, sinm_sym, cosm_sym))
        if lasym:
            out += project(del_iuv + del_ref, sinm_asym, cosm_asym)
        return out

    # Primed points are independent: evaluate them in vectorized chunks
    # (bounded memory) and scatter the mode columns once.
    chunk = max(1, min(nuv3, (1 << 19) // max(1, nuv_full * nvper)))
    res = jax.lax.map(_ip_body, jnp.arange(nuv3, dtype=jnp.int32), batch_size=chunk)
    gstore = jnp.sum(res[0], axis=0)
    grpmn = jnp.zeros((mnpd2, nuv3), dtype=Rf.dtype)
    grpmn = grpmn.at[idx_p_flat].add(res[1].T).at[idx_m_negative].add(res[2][:, negative_positions].T)
    if lasym:
        grpmn = grpmn.at[mnpd + idx_p_flat].add(res[3].T)
        grpmn = grpmn.at[mnpd + idx_m_negative].add(res[4][:, negative_positions].T)
    return gstore, grpmn


#: ``ln(1e7)`` — forward/backward switch threshold for the analytic
#: ``T^{+/-}_l`` recurrence: forward iteration is kept while the spurious-
#: mode growth ``(B/A)^(mf+nf)`` stays below ``1e7`` of the particular
#: solution (rounding then amplifies to at most ~1e-16 * sqrt(1e7) * O(mf+nf)
#: ~ 1e-11 relative).  Same criterion form as vmecpp
#: ``singular_integrals.cc`` (which uses ``ln(1e10)``); tightened here, with
#: the Miller tail below sized to match, so both branches stay ~1e-11 or
#: better on their own side of the switch even at ``mf + nf = 45``.
_TL_LOG_GROWTH_THRESHOLD = 7.0 * 2.30258509299


def _tl_backward_tail(lmax: int) -> int:
    """Extra backward (Miller) steps beyond ``l = lmax`` (vmecpp
    ``kTailExtra``, made ``lmax``-aware).

    The zero-seed contamination decays like ``(B/A)^(-tail/2)`` and is worst
    at the switch ratio ``B/A = exp(threshold / lmax)``, giving
    ``exp(-1.75 * threshold) ~ 3e-13`` for ``tail = 3.5 * lmax``, vmecpp's
    fixed 50 is enough only for ``lmax`` up to ~20.
    """
    return max(50, -(-7 * lmax // 2))  # ceil(3.5 * lmax)


def _tl_forward(
    A: Array, B: Array, cma: Array, sqrtc: Array, sqrta: Array, t0: Array,
    lmax: int,
) -> Array:
    """Forward three-term recurrence for ``T_l``, ``l = 0..lmax``.

    ``T_l = int_{-1}^{1} x^l / sqrt(A x^2 + 2 cma x + B) dx`` satisfies

        ``A (l+1) T_{l+1} + (2l+1) cma T_l + l B T_{l-1}
        = sqrtc + (-1)^{l+1} sqrta``

    (``analyt.f``; ``T^+``: ``A = adp, B = adm``, ``T^-`` swapped).  The
    arithmetic below reproduces the legacy in-loop update bit-for-bit, so
    every result below the instability onset is unchanged.  Returns shape
    ``(lmax + 1,) + t0.shape``.
    """
    tl = [t0]
    t_prev = jnp.zeros_like(t0)
    t = t0
    sign1 = 1.0
    fl1 = 0.0
    for _ell in range(lmax):
        fl = fl1
        fl1 = fl1 + 1.0
        fl2 = 2.0 * fl1 - 1.0
        sign1 = -sign1
        t_next = ((sqrtc + sign1 * sqrta) - fl2 * cma * t - fl * B * t_prev) / (A * fl1)
        t_prev = t
        t = t_next
        tl.append(t)
    return jnp.stack(tl, axis=0)


def _tl_backward(
    A: Array, B: Array, cma: Array, sqrtc: Array, sqrta: Array, t0: Array,
    lmax: int,
) -> Array:
    """Backward (Miller) recurrence for ``T_l``, normalized to the analytic
    ``T_0`` (vmecpp ``singular_integrals.cc`` backward branch).

    Runs the same three-term recurrence downward from a zero seed at
    ``l = lmax + _tl_backward_tail(lmax)``; the homogeneous modes (which
    grow forward like ``(B/A)^{l/2}``) decay in this direction, so the seed
    error is damped over the tail and the final scaling to the analytic
    ``T_0`` removes the residual contamination.
    """
    kltail = lmax + _tl_backward_tail(lmax)
    ls = np.arange(kltail, 0, -1)
    lsf = jnp.asarray(ls, dtype=t0.dtype)
    sgn = jnp.asarray(np.where(ls % 2 == 0, -1.0, 1.0), dtype=t0.dtype)

    def _step(carry, xs):
        t_hi, t_cur = carry
        lf, s = xs
        rhs = sqrtc + s * sqrta
        t_lo = (rhs - (2.0 * lf + 1.0) * cma * t_cur - (lf + 1.0) * A * t_hi) / (lf * B)
        return (t_cur, t_lo), t_lo

    seed = (jnp.zeros_like(t0), jnp.full_like(t0, 1.0e-300))
    _, ys = jax.lax.scan(_step, seed, (lsf, sgn))
    # ys[i] = T_{kltail - 1 - i}; keep T_0..T_lmax in ascending order.
    t = ys[kltail - 1 - np.arange(lmax + 1)]
    t0_b = t[0]
    scale = t0 / jnp.where(t0_b == 0.0, 1.0, t0_b)
    return t * scale[None]


def _tl_stable(
    A: Array, B: Array, cma: Array, sqrtc: Array, sqrta: Array, t0: Array,
    lmax: int,
) -> Array:
    """``T_l`` for ``l = 0..lmax`` via the stability-selected recurrence.

    The legacy VMEC2000 ``analyt.f`` forward recurrence is numerically
    unstable whenever ``B > A``: rounding excites the homogeneous modes
    (complex-conjugate roots of ``A r^2 + 2 cma r + B = 0``, modulus
    ``sqrt(B/A)``), which grow like ``(B/A)^{l/2}`` and destroy double
    precision once ``(mf + nf) * ln(B/A)`` exceeds ``ln(1e10)``, the
    free-boundary onset sits around ``mpol``/``ntor`` ~ 12.  Following
    vmecpp (``free_boundary/singular_integrals/singular_integrals.cc``,
    commit f5dbf76), each evaluation point selects between the forward
    recurrence (kept while spurious growth stays bounded, where the
    zero-seed backward pass would misconverge) and the backward Miller
    recurrence (stable exactly where forward is not); see
    ``_TL_LOG_GROWTH_THRESHOLD`` / ``_tl_backward_tail`` for the constants,
    tightened relative to vmecpp's so both branches hold ~1e-11 relative
    accuracy through the switch at any practical ``mf + nf``.

    Both directions are evaluated unconditionally with static shapes (jit/
    vmap-safe) and combined with ``jnp.where``; each branch sees mask-
    sanitized coefficients (benign, branch-stable dummies on the points it
    does not own) so neither the primal nor its AD sweeps can meet the huge
    intermediates of the wrong branch.  On forward-selected points the
    inputs pass through unchanged and the result is bit-identical to the
    legacy recurrence.
    """
    kl = float(lmax)
    pos = A > 0.0
    grow = (B > A) & pos
    ratio = jnp.where(grow, B, 1.0) / jnp.where(pos, A, 1.0)
    log_ratio = jnp.where(grow, jnp.log(ratio), 0.0)
    use_bwd = kl * log_ratio > _TL_LOG_GROWTH_THRESHOLD

    # Dummy coefficients (a = c = 1, guv-like cross term -/+1) keep the
    # unselected branch of each point finite and well-conditioned: B/A = 3
    # damps backward, B/A = 1/3 damps forward.
    one = jnp.ones_like(A)
    t_fwd = _tl_forward(
        jnp.where(use_bwd, 3.0, A), jnp.where(use_bwd, 1.0, B),
        jnp.where(use_bwd, 0.0, cma), jnp.where(use_bwd, 2.0, sqrtc),
        jnp.where(use_bwd, 2.0, sqrta), jnp.where(use_bwd, one, t0), lmax,
    )
    # The Miller pass is a ``lmax + tail``-step sequential scan, the most
    # expensive part of a skip-step NESTOR update on CPU, and most boundaries
    # never select it: run it only when some point does.  (Under ``vmap`` the
    # cond becomes a select and both branches run, as before.)
    t_bwd = jax.lax.cond(
        jnp.any(use_bwd),
        lambda: _tl_backward(
            jnp.where(use_bwd, A, 1.0), jnp.where(use_bwd, B, 3.0),
            jnp.where(use_bwd, cma, 0.0), jnp.where(use_bwd, sqrtc, 2.0),
            jnp.where(use_bwd, sqrta, 2.0), jnp.where(use_bwd, t0, one), lmax,
        ),
        lambda: jnp.zeros_like(t_fwd),
    )
    return jnp.where(use_bwd[None], t_bwd, t_fwd)


def _analytic_terms(
    b: VacuumBoundary, bexni: Array, basis: VacuumBasis, signgs: int,
    *, include_kernel: bool = True,
) -> tuple[Array, Array | None]:
    """``analyt.f``: singular source ``bvec`` and (optionally) kernel ``grpmn``.

    Ported from the legacy ``vmec_analytic_terms_from_geometry_jax``,
    including the Fortran ``analysesum2`` swapped-argument quirk for the
    ``m != 0 and n != 0`` branch.  ``include_kernel=False`` mirrors
    ``analyt(ivacskip != 0)``, which recomputes the source only.  The
    ``T^{+/-}_l`` integrals use the stability-selected recurrence
    (:func:`_tl_stable`) instead of ``analyt.f``'s forward-only loop, which
    loses double precision at high mode numbers.
    """
    lasym = bool(basis.lasym)
    mf = int(basis.mf)
    nf = int(basis.nf)
    onp = float(basis.onp)
    sign = float(int(signgs))
    npts = int(basis.nuv3)
    bex = jnp.reshape(jnp.asarray(bexni), (-1,))[:npts]

    Rf = jnp.reshape(jnp.asarray(b.R), (-1,))
    Ruf = jnp.reshape(jnp.asarray(b.Ru), (-1,))
    Rvf = jnp.reshape(jnp.asarray(b.Rv), (-1,))
    Zuf = jnp.reshape(jnp.asarray(b.Zu), (-1,))
    Zvf = jnp.reshape(jnp.asarray(b.Zv), (-1,))
    ruuf = jnp.reshape(jnp.asarray(b.ruu), (-1,))
    ruvf = jnp.reshape(jnp.asarray(b.ruv), (-1,))
    rvvf = jnp.reshape(jnp.asarray(b.rvv), (-1,))
    zuuf = jnp.reshape(jnp.asarray(b.zuu), (-1,))
    zuvf = jnp.reshape(jnp.asarray(b.zuv), (-1,))
    zvvf = jnp.reshape(jnp.asarray(b.zvv), (-1,))

    guu_b = Ruf * Ruf + Zuf * Zuf
    guv_b = (Ruf * Rvf + Zuf * Zvf) * (2.0 * onp)
    gvv_b = (Rvf * Rvf + Zvf * Zvf + Rf * Rf) * (onp * onp)
    adp = guu_b + guv_b + gvv_b
    adm = guu_b - guv_b + gvv_b
    cma = gvv_b - guu_b
    sqrtc = 2.0 * jnp.sqrt(gvv_b)
    sqrta = 2.0 * jnp.sqrt(guu_b)
    sqad1 = jnp.sqrt(adp)
    sqad2 = jnp.sqrt(adm)
    tlp0 = (1.0 / sqad1) * jnp.log((sqad1 * sqrtc + adp + cma) / (sqad1 * sqrta - adp + cma))
    tlm0 = (1.0 / sqad2) * jnp.log((sqad2 * sqrtc + adm + cma) / (sqad2 * sqrta - adm + cma))
    # All T^{+/-}_l up front via the stability-selected recurrence
    # (T^+: A = adp, B = adm; T^- swapped) — see _tl_stable.
    lmax = mf + nf
    tlp_all = _tl_stable(adp, adm, cma, sqrtc, sqrta, tlp0, lmax)
    tlm_all = _tl_stable(adm, adp, cma, sqrtc, sqrta, tlm0, lmax)

    snr = sign * Rf * Zuf
    snv = sign * (Ruf * Zvf - Rvf * Zuf)
    snz = -sign * Rf * Ruf
    auu = 0.5 * (snr * ruuf + snz * zuuf)
    auv = (snr * ruvf + snv * Ruf + snz * zuvf) * onp
    avv = (snv * Rvf + 0.5 * (snr * (rvvf - Rf) + snz * zvvf)) * (onp * onp)
    azp1u = auu + auv + avv
    azm1u = auu - auv + avv
    cma11u = avv - auu
    delt1u = adp * adm - cma * cma
    r1p = (azp1u * (delt1u - cma * cma) / adp - azm1u * adp + 2.0 * cma11u * cma) / delt1u
    r1m = (azm1u * (delt1u - cma * cma) / adm - azp1u * adm + 2.0 * cma11u * cma) / delt1u
    r0p = (-azp1u * adm * cma / adp - azm1u * cma + 2.0 * cma11u * adm) / delt1u
    r0m = (-azm1u * adp * cma / adm - azp1u * cma + 2.0 * cma11u * adp) / delt1u
    ra1p = azp1u / adp
    ra1m = azm1u / adm

    # Contract recurrence orders before projecting onto Fourier modes.  The
    # former ell/m/n scatter loop expanded the differentiated NESTOR program
    # with every nonzero cmns coefficient, overwhelming CPU compilation.
    m = np.asarray(basis.xmpot, dtype=np.int64)
    n = np.asarray(basis.n_raw, dtype=np.int64)
    weights = jnp.asarray(np.asarray(basis.cmns)[:, m, np.abs(n)], dtype=Rf.dtype)
    weights = jnp.where(jnp.asarray((m == 0) & (n < 0))[None, :], 0., weights)

    def contract(plus, minus):
        # analysesum2 swaps T/S+ and T/S-: positive n uses minus,
        # negative n uses plus; m=0 or n=0 uses their sum.
        p = jnp.einsum("lk,lp->kp", weights, plus, precision=jax.lax.Precision.HIGHEST)
        q = jnp.einsum("lk,lp->kp", weights, minus, precision=jax.lax.Precision.HIGHEST)
        axis = jnp.asarray((m == 0) | (n == 0))[:, None]
        return jnp.where(axis, p + q, jnp.where(jnp.asarray(n > 0)[:, None], q, p))

    trig = jnp.asarray(basis.sin_phase).T
    if lasym:
        trig = jnp.concatenate((trig, jnp.asarray(basis.cos_phase).T), axis=0)
    integral = contract(tlp_all, tlm_all)
    if lasym:
        integral = jnp.concatenate((integral, integral), axis=0)
    bvec = jnp.sum(integral * bex * trig, axis=1)
    if not include_kernel:
        return bvec, None
    ell = jnp.arange(lmax + 1, dtype=Rf.dtype)[:, None]
    parity = jnp.where(jnp.arange(lmax + 1)[:, None] % 2 == 0, 1., -1.)

    def kernel(t, r1, r0, ra1):
        previous = jnp.concatenate((jnp.zeros_like(t[:1]), t[:-1]), axis=0)
        return ((r1 * ell + ra1) * t + r0 * ell * previous
                - (r1 + r0) / sqrtc + parity * (r0 - r1) / sqrta)

    integral = contract(kernel(tlp_all, r1p, r0p, ra1p),
                        kernel(tlm_all, r1m, r0m, ra1m))
    if lasym:
        integral = jnp.concatenate((integral, integral), axis=0)
    return bvec, integral * trig


def _mode_rhs_from_gsource(gsource: Array, basis: VacuumBasis) -> Array:
    """``fouri.f`` source symmetrization + mode projection (``bvec``)."""
    gsrc = jnp.reshape(jnp.asarray(gsource), (-1,))
    nuv3 = int(basis.nuv3)
    onp = float(basis.onp)
    if basis.lasym:
        src = onp * gsrc[:nuv3]
    else:
        mirror = jnp.asarray(basis.imirr_full, dtype=jnp.int32)[:nuv3]
        src = 0.5 * onp * (gsrc[:nuv3] - gsrc[mirror])
    sin = jnp.asarray(basis.sinmni)
    bsin = sin.T @ src
    skip = jnp.asarray((basis.xmpot == 0) & (basis.n_raw < 0))
    bsin = jnp.where(skip, 0.0, bsin)
    if not basis.lasym:
        return bsin
    bcos = jnp.asarray(basis.cosmni).T @ src
    return jnp.concatenate([bsin, jnp.where(skip, 0.0, bcos)], axis=0)


def _mode_matrix_from_grpmn(grpmn: Array, basis: VacuumBasis) -> Array:
    """``fouri.f`` mode-space matrix assembly (``amatrix``/``amatsav``)."""
    g = jnp.asarray(grpmn)
    sin = jnp.asarray(basis.sinmni)
    mnpd = int(basis.mnpd)
    skip_col = jnp.asarray((basis.xmpot == 0) & (basis.n_raw < 0))
    pi3 = float(4.0 * (np.pi**3))

    gsin = g[:mnpd, :]
    a11 = gsin @ sin
    a11 = jnp.where(skip_col[None, :], 0.0, a11)
    a11 = a11 + pi3 * jnp.eye(mnpd, dtype=a11.dtype)
    if not basis.lasym:
        return a11

    cos = jnp.asarray(basis.cosmni)
    gcos = g[mnpd: 2 * mnpd, :]
    a12 = jnp.where(skip_col[None, :], 0.0, gsin @ cos)
    a21 = jnp.where(skip_col[None, :], 0.0, gcos @ sin)
    a22 = jnp.where(skip_col[None, :], 0.0, gcos @ cos)
    a22 = a22 + pi3 * jnp.eye(mnpd, dtype=a22.dtype)
    mn0 = int(basis.mn0)
    a22 = a22.at[mn0, mn0].add(pi3)
    return jnp.concatenate(
        [jnp.concatenate([a11, a12], axis=1), jnp.concatenate([a21, a22], axis=1)], axis=0
    )


# ---------------------------------------------------------------------------
# Solver closures
# ---------------------------------------------------------------------------


class VacuumSkipCache(NamedTuple):
    """Matrix factors and nonsingular source from one full NESTOR update."""

    factors: Array
    pivots: Array
    bvec_nonsing: Array


@dataclass(frozen=True, eq=False)
class VacuumSolver:
    """Jitted NESTOR update closures over one :class:`VacuumBasis`.

    ``assemble`` returns the unsolved ``(mode_matrix, rhs, ...)`` equation.
    ``full``: complete update, returns ``(potvac, mode_matrix,
    bvec_nonsing, rhs, gsource, grpmn)``.  ``skip``: incremental update with
    the cached ``(bvec_nonsing, mode_matrix)``, returns ``(potvac, rhs)``.

    ``full_cached(boundary, bexni)`` returns ``(full_result, cache)``.
    Pass that cache to ``skip_cached(boundary, bexni, cache)`` for the ensuing
    skip steps on this solver. Use a fresh cache after each full update,
    including a vacuum restart. Skip steps refresh the analytic source and
    intentionally keep the matrix and nonsingular source from the full step.
    """

    basis: VacuumBasis
    signgs: int
    full: Any
    skip: Any
    assemble: Any = None
    full_cached: Any = field(default=None, kw_only=True)
    skip_cached: Any = field(default=None, kw_only=True)


def make_vacuum_solver(basis: VacuumBasis, *, signgs: int = -1) -> VacuumSolver:
    """Build the jit-compiled full/skip NESTOR updates for one basis."""

    def _assemble(boundary: VacuumBoundary, bexni: Array):
        full_grid = _full_grid_from_active(boundary, basis)
        gsource, grpmn_nonsing = _nonsingular_terms(full_grid, bexni, basis, signgs)
        bvec_nonsing = _mode_rhs_from_gsource(gsource, basis)
        bvec_analytic, grpmn_analytic = _analytic_terms(
            boundary, bexni, basis, signgs, include_kernel=True
        )
        rhs = bvec_nonsing + bvec_analytic
        grpmn = grpmn_nonsing + grpmn_analytic
        mode_matrix = _mode_matrix_from_grpmn(grpmn, basis)
        return mode_matrix, rhs, bvec_nonsing, gsource, grpmn

    def _full_cached(boundary: VacuumBoundary, bexni: Array):
        mode_matrix, rhs, bvec_nonsing, gsource, grpmn = _assemble(boundary, bexni)
        factors, pivots = lu_factor(mode_matrix)
        potvac = lu_solve((factors, pivots), rhs)
        return (
            (potvac, mode_matrix, bvec_nonsing, rhs, gsource, grpmn),
            VacuumSkipCache(factors, pivots, bvec_nonsing),
        )

    def _full(boundary: VacuumBoundary, bexni: Array):
        return _full_cached(boundary, bexni)[0]

    def _skip_rhs(boundary: VacuumBoundary, bexni: Array, bvec_nonsing: Array):
        bvec_analytic, _ = _analytic_terms(
            boundary, bexni, basis, signgs, include_kernel=False
        )
        return jnp.asarray(bvec_nonsing) + bvec_analytic

    def _skip(boundary: VacuumBoundary, bexni: Array, bvec_nonsing: Array, mode_matrix: Array):
        rhs = _skip_rhs(boundary, bexni, bvec_nonsing)
        return jnp.linalg.solve(jnp.asarray(mode_matrix), rhs), rhs

    def _skip_cached(boundary: VacuumBoundary, bexni: Array, cache: VacuumSkipCache):
        rhs = _skip_rhs(boundary, bexni, cache.bvec_nonsing)
        return lu_solve((cache.factors, cache.pivots), rhs), rhs

    return VacuumSolver(
        basis=basis, signgs=int(signgs), full=jax.jit(_full),
        skip=jax.jit(_skip), assemble=jax.jit(_assemble),
        full_cached=jax.jit(_full_cached), skip_cached=jax.jit(_skip_cached),
    )


# ---------------------------------------------------------------------------
# Surface field from potvac (vacuum.f tail)
# ---------------------------------------------------------------------------


def vacuum_channels(
    *,
    basis: VacuumBasis,
    potvac: Array,
    bexu: Array,
    bexv: Array,
    guu: Array,
    guv: Array,
    gvv: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """``(bsqvac, bsubu, bsubv, bsupu, bsupv)`` on the boundary grid.

    ``bexu/bexv`` are the covariant external-field components with the
    geometric-phi convention (``bexv = Rv*br + R*bp + Zv*bz``); ``guu/guv/
    gvv`` the matching physical surface metric.  Equivalent to the
    ``vacuum.f`` tail (whose ``huv = 0.5*nfp*guv_b`` and ``hvv = nfp^2*
    gvv_b`` reduce to exactly this physical metric).  ``bsqvac = |B|^2/2``.
    """
    pot = jnp.reshape(jnp.asarray(potvac), (-1,))
    mnpd = int(basis.mnpd)
    potsin = pot[:mnpd]
    xm = jnp.asarray(basis.xmpot, dtype=jnp.float64)
    xn = jnp.asarray(basis.n_raw, dtype=jnp.float64) * float(basis.nfp)
    cos_phase = jnp.asarray(basis.cos_phase)
    sin_phase = jnp.asarray(basis.sin_phase)

    potu = cos_phase @ (xm * potsin)
    potv = cos_phase @ (-xn * potsin)
    if basis.lasym:
        potcos = pot[mnpd: 2 * mnpd]
        potu = potu - sin_phase @ (xm * potcos)
        potv = potv - sin_phase @ (-xn * potcos)

    shape = jnp.asarray(bexu).shape
    bsubu = jnp.asarray(bexu) + jnp.reshape(potu, shape)
    bsubv = jnp.asarray(bexv) + jnp.reshape(potv, shape)
    det = jnp.asarray(guu) * jnp.asarray(gvv) - jnp.asarray(guv) * jnp.asarray(guv)
    bsupu = (jnp.asarray(gvv) * bsubu - jnp.asarray(guv) * bsubv) / det
    bsupv = (jnp.asarray(guu) * bsubv - jnp.asarray(guv) * bsubu) / det
    bsqvac = 0.5 * (bsubu * bsupu + bsubv * bsupv)
    return bsqvac, bsubu, bsubv, bsupu, bsupv
