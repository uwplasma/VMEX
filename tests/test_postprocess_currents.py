"""Focused current-density regressions for VMEC/C++ VMEC WOUT parity."""

from __future__ import annotations

import numpy as np
import pytest

from vmex.core.postprocess import MU0, compute_currents


def test_lasym_odd_m_uses_inner_half_mesh_sqrt_s() -> None:
    """Pin the C++ VMEC 0.7.1/PARVMEC correction for ``currvmns``.

    The historical asymmetric ``read_wout_mod.f90`` branch divided the
    inner ``bsubumns`` value by the *outer* half-mesh sqrt(s).  That makes
    the two neighboring terms use the same denominator.  The physical
    radial derivative, and C++ VMEC's PARVMEC-calibrated implementation, use
    the corresponding inner and outer denominators.
    """
    ns = 5
    zeros = np.zeros((ns, 1))
    bsubumns = np.asarray([[0.0], [2.0], [9.0], [20.0], [35.0]])
    _currumnc, _currvmnc, currumns, currvmns = compute_currents(
        bsubsmns=zeros,
        bsubumnc=zeros,
        bsubvmnc=zeros,
        xm_nyq=np.asarray([1]),
        xn_nyq=np.asarray([0]),
        bsubsmnc=zeros,
        bsubumns=bsubumns,
        bsubvmns=zeros,
        lasym=True,
    )

    ohs = float(ns - 1)
    hs = 1.0 / ohs
    j = 1
    sqrt_s_inner = np.sqrt(hs * (j - 0.5))
    sqrt_s_outer = np.sqrt(hs * (j + 0.5))
    sqrt_s_full = np.sqrt(hs * j)
    bu0 = bsubumns[j, 0] / sqrt_s_inner
    bu1 = bsubumns[j + 1, 0] / sqrt_s_outer
    expected = (
        ohs * (bu1 - bu0) * sqrt_s_full
        + 0.25 * (bu0 + bu1) / sqrt_s_full
    ) / MU0

    legacy_bu0 = bsubumns[j, 0] / sqrt_s_outer
    legacy = (
        ohs * (bu1 - legacy_bu0) * sqrt_s_full
        + 0.25 * (legacy_bu0 + bu1) / sqrt_s_full
    ) / MU0

    assert currumns is not None and currvmns is not None
    assert currumns[j, 0] == 0.0
    np.testing.assert_allclose(currvmns[j, 0], expected, rtol=2.0e-15)
    assert not np.isclose(currvmns[j, 0], legacy, rtol=1.0e-8)


def test_full_mesh_bsubs_is_not_averaged_as_half_mesh() -> None:
    """A full-mesh ``bsubsmns`` enters on its own surface, without a half-cell shift."""
    ns, s = 11, np.linspace(0, 1, 11)
    zeros = np.zeros((ns, 2))
    bsubsmns = np.stack((np.sqrt(s), s), axis=1)  # m = 1 and m = 2 radial scalings
    _, currvmnc, _, _ = compute_currents(
        bsubsmns=bsubsmns, bsubumnc=zeros, bsubvmnc=zeros,
        xm_nyq=np.asarray([1, 2]), xn_nyq=np.asarray([0, 0]))
    np.testing.assert_allclose(currvmnc[2:-1]*MU0, -bsubsmns[2:-1]*[1, 2], rtol=1e-13)


@pytest.mark.parametrize("ns", [17, 33, 65])
@pytest.mark.parametrize("lasym", [False, True])
def test_uniform_vertical_field_has_zero_current(ns, lasym):
    """Independent curl oracle on circular tori, with s = r**2.

    For B = e_Z, B_s = sin(theta)/(2*r) and B_theta = r*cos(theta).
    The parity-aware radial derivative and full-mesh angular derivative
    cancel exactly; averaging B_s onto a neighboring radius breaks this.
    A poloidal rotation exercises the asymmetric block as well.
    """
    s = np.linspace(0.0, 1.0, ns)
    half = np.maximum(s - 0.5 / (ns - 1), 0.0)
    bs = np.zeros((ns, 1))
    bs[1:, 0] = 0.5 / np.sqrt(s[1:])
    bu = np.sqrt(half)[:, None]
    zeros = np.zeros_like(bs)
    currents = compute_currents(
        bsubsmns=bs, bsubumnc=bu, bsubvmnc=zeros,
        xm_nyq=np.array([1]), xn_nyq=np.array([0]), lasym=lasym,
        bsubsmnc=bs if lasym else None,
        bsubumns=-bu if lasym else None,
        bsubvmns=zeros if lasym else None,
    )
    for current in currents:
        if current is not None:
            np.testing.assert_allclose(MU0 * current[2:-1], 0.0, atol=2e-14)


def test_ampere_on_linear_mean_covariant_field() -> None:
    """Ampere for the (0, 0) harmonics: sqrt(g) J^u = -dB_v/ds, sqrt(g) J^v = dB_u/ds (exact on linear B)."""
    from vmex.core.postprocess import force_balance

    ns = 9
    half = np.maximum(np.linspace(0, 1, ns) - 0.5 / (ns - 1), 0.0)[:, None]
    bu, bv, zeros = 2.0 * half, half, np.zeros((ns, 1))
    m, n = np.array([0]), np.array([0])
    curru, currv, _, _ = compute_currents(bsubsmns=zeros, bsubumnc=bu, bsubvmnc=bv, xm_nyq=m, xn_nyq=n)
    np.testing.assert_allclose(MU0 * curru[1:-1], -1.0, rtol=1e-12)
    np.testing.assert_allclose(MU0 * currv[1:-1], 2.0, rtol=1e-12)
    _, _, jcuru, jcurv, _, _ = force_balance(
        bsubumnc=bu, bsubvmnc=bv, xm_nyq=m, xn_nyq=n, phipf=np.ones(ns), chipf=np.ones(ns),
        pres=np.zeros(ns), vp=np.ones(ns), signgs=-1)
    np.testing.assert_allclose(MU0 * jcuru[1:-1], 1.0, rtol=1e-12)  # signgs * sqrt(g) J
    np.testing.assert_allclose(MU0 * jcurv[1:-1], -2.0, rtol=1e-12)
