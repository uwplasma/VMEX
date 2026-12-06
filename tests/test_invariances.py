"""Exact-identity property tests on the ``cth_like_fixed_bdy`` deck (~15 s).

Each transformation of the input maps the VMEC equilibrium onto a known
image of itself, so the converged scalars (and the iteration count) must agree
with the untransformed run to solver round-off:

- mirror image ``Z -> -Z`` (flips the coordinate handedness, ``signgs``);
- ``nfp=5`` vs ``nfp=1`` for an axisymmetric deck run through the 3-D path;
- uniform length rescaling ``R, Z -> L R, L Z`` with ``phiedge -> L**2 phiedge``
  and ``curtor -> L curtor`` (B unchanged): ``V ~ L**3``, ``wb ~ L**3``;
- field reversal ``phiedge, curtor -> -phiedge, -curtor`` (``signgs`` unchanged),
  alone and combined with the mirror image, on the deck's nonzero current profile;
- free-boundary coil-current rescaling;
- mirror image at finite beta: Mercier and ballooning on the mapped field line;
- coarse-to-fine continuation vs the direct solve at the same final ``ns``;
- a 3-D finite-beta deck rotated toroidally and solved with ``lasym``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import vmex as vj  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


@pytest.fixture(scope="module")
def base():
    inp = vj.VmecInput.from_file(DATA / "input.cth_like_fixed_bdy")
    return inp, _solve(inp)


def _solve(inp):
    r = vj.solve_multigrid(inp, verbose=False)
    w = vj.wout_from_state(
        inp=inp, state=r.state, fsqr=float(r.fsqr), fsqz=float(r.fsqz),
        fsql=float(r.fsql), niter=int(r.iterations), converged=bool(r.converged))
    return dict(wb=float(w.wb), vol=float(w.volume_p), aspect=float(w.aspect), beta=float(w.betatotal),
                iota=np.asarray(w.iotaf), iters=int(r.iterations))


def _same_shape(got, ref, iters=True, rtol=1e-11):
    for k in ("wb", "vol", "aspect"):
        assert got[k] == pytest.approx(ref[k], rel=rtol), k
    np.testing.assert_allclose(got["iota"], ref["iota"], rtol=1e-9)
    if iters:
        assert got["iters"] == ref["iters"]


def test_mirror_image_z_flip(base):
    inp, ref = base
    flip = replace(inp, zbs=-inp.zbs, zaxis_s=-inp.zaxis_s)
    _same_shape(_solve(flip), ref)


def test_nfp1_equals_whole_torus(base):
    """Axisymmetric deck padded to ntor=1: nfp=5 and nfp=1 are the same torus."""
    inp, ref = base
    pad = lambda a: np.vstack([np.zeros_like(a), a, np.zeros_like(a)])  # noqa: E731
    ext = lambda a: np.r_[a, 0.0]  # noqa: E731
    d3 = replace(
        inp, ntor=1, rbc=pad(inp.rbc), zbs=pad(inp.zbs), rbs=pad(inp.rbs),
        zbc=pad(inp.zbc), raxis_c=ext(inp.raxis_c), zaxis_s=ext(inp.zaxis_s),
        raxis_s=ext(inp.raxis_s), zaxis_c=ext(inp.zaxis_c))
    for nfp in (inp.nfp, 1):
        _same_shape(_solve(replace(d3, nfp=nfp)), ref)


def test_length_rescaling(base):
    inp, ref = base
    s = 2.0
    big = replace(
        inp, rbc=s * inp.rbc, zbs=s * inp.zbs, raxis_c=s * inp.raxis_c,
        zaxis_s=s * inp.zaxis_s, phiedge=s**2 * inp.phiedge,
        curtor=s * inp.curtor)
    got = _solve(big)
    assert got["wb"] == pytest.approx(s**3 * ref["wb"], rel=1e-11)
    assert got["vol"] == pytest.approx(s**3 * ref["vol"], rel=1e-11)
    assert got["aspect"] == pytest.approx(ref["aspect"], rel=1e-11)
    np.testing.assert_allclose(got["iota"], ref["iota"], rtol=1e-9)
    assert got["iters"] == ref["iters"]


def test_continuation_matches_direct_solve(base):
    """A coarse-to-fine ladder converges to the direct ns=15 equilibrium."""
    inp, ref = base
    lad = replace(inp, ns_array=[7, 15], ftol_array=[1e-10, 1e-14],
                  niter_array=[2000, 2000])
    got = _solve(lad)
    assert got["wb"] == pytest.approx(ref["wb"], rel=1e-9)
    assert got["vol"] == pytest.approx(ref["vol"], rel=1e-9)
    np.testing.assert_allclose(got["iota"], ref["iota"], atol=1e-5)


@pytest.mark.parametrize("mirror", [False, True])
def test_field_reversal_with_current_is_exact(base, mirror):
    """B -> -B (phiedge, curtor flipped) leaves wb, volume, iota and iterations."""
    inp, ref = base
    rev = replace(inp, phiedge=-inp.phiedge, curtor=-inp.curtor)
    if mirror:
        rev = replace(rev, zbs=-inp.zbs, zaxis_s=-inp.zaxis_s)
    _same_shape(_solve(rev), ref)


def test_free_boundary_coil_current_rescaling():
    """EXTCUR, PHIEDGE, CURTOR -> c x and PRES_SCALE -> c^2 x: B -> c B (c = 2, exact).

    The normalised equilibrium (boundary shape, iota, iteration count) is
    unchanged because every force residual is normalised by the field energy;
    ``wb`` scales as c^2.  Fixed iteration budget on the LASYM-small deck.
    """
    inp = vj.VmecInput.from_file(DATA / "input.cth_like_free_bdy_lasym_small")
    inp = replace(inp, niter_array=[100])
    c = 2.0
    big = replace(inp, extcur=c * inp.extcur, phiedge=c * inp.phiedge,
                  curtor=c * inp.curtor, pres_scale=c**2 * inp.pres_scale)
    run = lambda i: vj.solve_free_boundary_multigrid(  # noqa: E731
        i, mgrid_path=DATA / i.mgrid_file, verbose=False,
        raise_on_max_iterations=False)
    a, b = run(inp), run(big)
    assert a.iterations == b.iterations
    np.testing.assert_allclose(b.rmnc[-1], a.rmnc[-1], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(b.zmns[-1], a.zmns[-1], rtol=1e-8, atol=1e-10)
    assert b.wb == pytest.approx(c**2 * a.wb, rel=1e-8)


def test_mirror_image_keeps_stability_on_the_mapped_field_line():
    """Z -> -Z maps theta to pi - theta, so field line alpha goes to pi - alpha."""
    from vmex import optimize as opt
    from vmex.core.stability import ballooning_lambda

    inp = vj.VmecInput.from_file(DATA / "input.minimal_seed_nfp2")
    rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
    rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -.03, .03
    inp = replace(inp, rbc=rbc, zbs=zbs, am=np.array([1., -1.]), pres_scale=2000.)
    a = opt.solve_equilibrium(inp, verbose=False)
    b = opt.solve_equilibrium(replace(inp, zbs=-zbs, zaxis_s=-inp.zaxis_s), verbose=False)
    assert float(a.wout.iotaf[10]) == pytest.approx(-float(b.wout.iotaf[10]), rel=1e-7)
    np.testing.assert_allclose(b.wout.DMerc[1:-1], a.wout.DMerc[1:-1],
                               atol=1e-6*np.abs(a.wout.DMerc[1:-1]).max())
    options = dict(surfaces=[.5], zeta0s=[0., .3])
    alphas = np.array([0., .4])
    np.testing.assert_allclose(
        ballooning_lambda(b.state, b.runtime, alphas=np.pi - alphas, **options),
        ballooning_lambda(a.state, a.runtime, alphas=alphas, **options), rtol=1e-6)


def test_toroidal_rotation_through_the_asymmetric_lane():
    """Rotating a 3-D stellarator-symmetric boundary by ``phi -> phi + 0.35`` gives
    ``rbs = rbc sin(n nfp dphi)`` and ``zbc = -zbs sin(n nfp dphi)``: a
    non-symmetric deck whose equilibrium is the symmetric one, rotated.  Its
    ``lasym`` solve exercises every antisymmetric force channel and must
    return the symmetric solve's invariants.  Measured differences: ``wb``
    6e-11, ``betatotal`` 1.7e-7, ``iotaf`` 1.0e-6 (the theta origin of the
    asymmetric run differs, so the angular discretization error differs).  A
    3 % error in the antisymmetric force split moves them to 7e-5, 2.4e-3 and
    8.7e-3."""
    inp = vj.VmecInput.from_file(DATA / "input.nfp2_QA_finite_beta")
    m, n = 4, 2
    inp = replace(inp, mpol=m, ntor=n, rbc=inp.rbc[5 - n:6 + n, :m], zbs=inp.zbs[5 - n:6 + n, :m],
                  rbs=None, zbc=None, raxis_c=np.zeros(n + 1), zaxis_s=np.zeros(n + 1), ns_array=np.array([9]),
                  ftol_array=np.array([1e-13]), niter_array=np.array([6000]))
    phase = inp.nfp * 0.35 * np.arange(-n, n + 1)[:, None]
    rotated = replace(inp, lasym=True, rbc=inp.rbc * np.cos(phase), rbs=inp.rbc * np.sin(phase),
                      zbs=inp.zbs * np.cos(phase), zbc=-inp.zbs * np.sin(phase))
    ref, got = _solve(inp), _solve(rotated)
    assert got["vol"] == pytest.approx(ref["vol"], rel=1e-12)
    assert got["wb"] == pytest.approx(ref["wb"], rel=1e-9)
    assert got["beta"] == pytest.approx(ref["beta"], rel=2e-6)
    np.testing.assert_allclose(got["iota"], ref["iota"], rtol=0.0, atol=1e-5)
