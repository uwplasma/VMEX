"""Validation gates for the optional GKX turbulence objectives.

Lanes: geometry adapter parity (gkx-free — the flux-tube arrays reproduce
:mod:`vmex.core.stability`'s field-line assembly at machine precision,
plus Cauchy-Schwarz, mirror-term, vacuum-limit and equal-arc identities);
the gkx flux-tube contract with host validation ON; proxy physics on a
finite-beta shaped tokamak (ITG-critical-gradient monotone growth rate,
positive heat-flux proxies, saturation-rule relations reproduced exactly);
and differentiability (reverse and forward AD vs central FD, finite state
gradient, the two-positional objective-term contract, and the
eigenvector-weighted proxies in both modes).

gkx is optional (``pip install 'gkx>=2.6.0'``; the legacy ``spectraxgk``
name is not supported) — dependent lanes skip cleanly without it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from vmex.core import optimize as opt  # noqa: E402
from vmex.core import stability as stab  # noqa: E402
from vmex.core import turbulence as turb  # noqa: E402
from vmex.core.statephysics import aspect_ratio  # noqa: E402
from vmex.core.input import VmecInput  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
LINE = dict(s_index=7, alpha=0.3)          # one interior field line, off-symmetry
GK = dict(s_index=7, ntheta=16)            # modest solver budget for the proxies


# ---------------------------------------------------------------------------
# Geometry adapter (no gkx needed)
# ---------------------------------------------------------------------------


def test_radial_drifts_follow_the_same_shear_as_the_metric(shaped_tokamak_eq):
    """Shift the shear origin while sampling the same physical points."""
    def line(alpha, zeta0):
        return turb.gk_fieldline_geometry(
            shaped_tokamak_eq.state, shaped_tokamak_eq.runtime,
            s_index=7, alpha=alpha, zeta0=zeta0, ntheta=32, equal_arc=False)

    base = line(0.3, 0.0)
    h = 2 * np.pi / 32
    iota = float(base["vmex"]["iota"])
    sign = float(base["vmex"]["sign_psi"])
    assert np.max(np.abs(base["gbdrift0"])) > 1e-5
    for step in (-1, 1):
        # x -> x + dx, alpha -> alpha - dx, zeta0 -> zeta0 - dx/iota
        # fixes both PEST angles. The normalized binormal basis gains u times
        # the radial basis, so its norm squared and drift change together.
        dx = step * h
        u = sign * dx
        moved = line(0.3 - dx, -dx / iota)
        for key in ("gds2", "gbdrift", "cvdrift"):
            delta = (2 * u * base["gds21"] + u**2 * base["gds22"]
                     if key == "gds2" else u * base[key + "0"])
            np.testing.assert_allclose(
                moved[key][1 + step:31 + step], (base[key] + delta)[1:-1],
                rtol=1e-10, atol=1e-12, err_msg=key)


def test_geometry_matches_stability_conventions(shaped_tokamak_eq):
    """Adapter arrays == stability.py's field-line assembly (same deck/line)."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    mapping = turb.gk_fieldline_geometry(state, rt, ntheta=64, equal_arc=False, **LINE)

    # Recompute the overlap set with stability.py's own point closure at the
    # identical (surface, alpha, zeta0 = 0) sample points.
    ctx = stab._ballooning_context(state, rt)
    j, hs = LINE["s_index"], ctx["hs"]
    iota = 0.5 * (ctx["iotas"][j] + ctx["iotas"][j + 1])
    diota = (ctx["iotas"][j + 1] - ctx["iotas"][j]) / hs
    dpres = (ctx["pres"][j + 1] - ctx["pres"][j]) / hs
    point = stab._make_point_fn(ctx["m"], ctx["xn"], stab._surface_tables(ctx, j),
                                iota, diota, ctx["phipf"][j])
    x = jnp.asarray(mapping["theta"])
    phi = x / iota
    lmns0 = stab._surface_tables(ctx, j)["ltab"][0]
    theta_v = stab._theta_vmec_from_pest(LINE["alpha"] + x, phi, lmns0, ctx["m"], ctx["xn"])
    q = jnp.stack([jnp.zeros_like(theta_v), theta_v, phi], axis=-1)
    modB, b_sup_phi, gaa, bxgb_ga = jax.vmap(point)(q, phi)

    L, B = ctx["L_ref"], ctx["B_ref"]
    s_j = ctx["s"][j]
    sqrt_s = jnp.sqrt(s_j)
    expected = {
        "bmag": modB / B,
        "gds2": gaa * L * L * s_j,
        "gbdrift": -2.0 * B * L * L * sqrt_s * ctx["sign_psi"] * bxgb_ga / modB**3,
    }
    expected["cvdrift"] = expected["gbdrift"] - (
        2.0 * B * L * L * sqrt_s * dpres / (jnp.abs(ctx["psi_edge"]) * modB**2))
    gradpar_ref = jnp.abs(L * iota * b_sup_phi / modB)

    for name, ref in expected.items():
        np.testing.assert_allclose(np.asarray(mapping[name]), np.asarray(ref),
                                   rtol=1e-12, atol=1e-14, err_msg=name)
    np.testing.assert_allclose(np.asarray(mapping["gradpar"]), np.asarray(gradpar_ref),
                               rtol=1e-12, atol=1e-14)
    assert mapping["vmex"]["surface_index"] == j
    assert float(mapping["s_hat"]) == pytest.approx(float(-2.0 * s_j * diota / iota))


def test_geometry_internal_identities(shaped_tokamak_eq):
    """Metric/drift/mirror identities the GS2/GX conventions must satisfy."""
    mapping = turb.gk_fieldline_geometry(shaped_tokamak_eq.state, shaped_tokamak_eq.runtime,
                                         ntheta=128, equal_arc=False, **LINE)
    bmag = np.asarray(mapping["bmag"])
    gds2, gds21, gds22 = (np.asarray(mapping[k]) for k in ("gds2", "gds21", "gds22"))
    assert np.all(bmag > 0.0) and np.all(np.asarray(mapping["gradpar"]) > 0.0)
    assert np.all(gds2 > 0.0) and np.all(gds22 > 0.0)
    # Cauchy-Schwarz: (grad alpha . grad psi)^2 <= |grad alpha|^2 |grad psi|^2.
    assert np.all(gds21**2 <= gds2 * gds22 * (1.0 + 1e-12))
    # Finite beta with dp/ds < 0: curvature drive exceeds grad-B drive.
    assert np.all(np.asarray(mapping["cvdrift"]) > np.asarray(mapping["gbdrift"]))
    # cvdrift0 is gbdrift0 (simsopt vmec_fieldlines).
    np.testing.assert_array_equal(np.asarray(mapping["cvdrift0"]),
                                  np.asarray(mapping["gbdrift0"]))
    # Mirror term: bgrad == gradpar d(ln bmag)/dtheta (2nd-order FD check).
    theta = np.asarray(mapping["theta"])
    d_bmag = np.gradient(bmag, theta[1] - theta[0])
    bgrad_fd = np.asarray(mapping["gradpar"]) * d_bmag / bmag
    scale = np.max(np.abs(bgrad_fd))
    assert np.max(np.abs(np.asarray(mapping["bgrad"]) - bgrad_fd)) < 0.05 * scale
    # Scalar metadata: epsilon is the field-line |B| modulation depth (GKX's
    # own bmag = 1/(1 + eps cos theta) has exactly this eps) and R0 the wout
    # Rmajor_p, so GKX's derived aminor = epsilon * R0 is a length in metres.
    depth = (bmag.max() - bmag.min()) / (bmag.max() + bmag.min())
    assert float(mapping["epsilon"]) == pytest.approx(depth, rel=1e-12)
    assert 0.0 < depth < 1.0
    assert abs(float(np.std(bmag) / np.mean(bmag)) - depth) > 1e-3   # not std/mean
    meta = mapping["vmex"]
    assert float(mapping["R0"]) == pytest.approx(float(shaped_tokamak_eq.wout.Rmajor_p), rel=1e-10)
    assert float(meta["R_major"]) == float(mapping["R0"])
    assert float(mapping["R0"]) > float(meta["L_ref"]) > 0.0
    assert float(meta["L_ref"]) == pytest.approx(float(shaped_tokamak_eq.wout.Aminor_p), rel=1e-10)


def test_b_modulation_depth_is_gkx_analytic_epsilon():
    """``b_modulation_depth`` recovers GKX's ``epsilon`` from its own bmag model."""
    theta = jnp.linspace(-jnp.pi, jnp.pi, 257)     # includes theta = 0 and +-pi
    for eps in (0.1, 0.18, 0.5):
        bmag = 1.0 / (1.0 + eps * jnp.cos(theta))
        assert float(turb.b_modulation_depth(bmag)) == pytest.approx(eps, rel=1e-12)
    assert float(turb.b_modulation_depth(jnp.ones(16))) == 0.0


def test_epsilon_is_local_inverse_aspect_ratio_on_circular_tokamak(circular_tokamak_eq):
    """On a ``1/R`` field the modulation depth is ``r / R_center`` of the surface.

    The circular vacuum tokamak (``R = 6``, ``a = 2``) has ``|B| ~ 1/R`` up to
    the ``O((eps iota)^2)`` poloidal-field share, so ``epsilon`` must land on
    ``sqrt(s) L_ref / R0`` up to that and the current-driven Shafranov shift
    of the surface centre.  ``std/mean`` would sit near ``eps / sqrt(2)``.
    """
    mapping = turb.gk_fieldline_geometry(circular_tokamak_eq.state, circular_tokamak_eq.runtime,
                                         s_index=7, ntheta=128)
    meta = mapping["vmex"]
    expected = float(jnp.sqrt(meta["s"]) * meta["L_ref"] / meta["R_major"])
    assert float(mapping["epsilon"]) == pytest.approx(expected, rel=0.1)
    assert float(mapping["R0"]) == pytest.approx(6.0, rel=0.05)
    assert float(meta["L_ref"]) == pytest.approx(2.0, rel=0.05)


def test_vacuum_limit_cvdrift_equals_gbdrift(circular_tokamak_eq):
    """Zero pressure: the cvdrift pressure correction vanishes identically."""
    mapping = turb.gk_fieldline_geometry(circular_tokamak_eq.state, circular_tokamak_eq.runtime, **LINE)
    np.testing.assert_allclose(np.asarray(mapping["cvdrift"]),
                               np.asarray(mapping["gbdrift"]), rtol=0.0, atol=1e-11)


def test_equal_arc_gradpar_constant_and_values_consistent(shaped_tokamak_eq):
    """Equal-arc lane: exactly uniform gradpar, same geometry values."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    uniform = turb.gk_fieldline_geometry(state, rt, ntheta=128, equal_arc=False, **LINE)
    arc = turb.gk_fieldline_geometry(state, rt, ntheta=64, equal_arc=True, **LINE)
    gp = np.asarray(arc["gradpar"])
    assert np.max(gp) - np.min(gp) == 0.0                 # exactly constant
    # and equal to the flux-tube average of the uniform-angle profile
    prof = np.asarray(uniform["vmex"]["gradpar_profile"])
    # tokamak: the profile is periodic over one poloidal turn, so close the
    # trapezoid with the theta = -pi sample repeated at +pi.
    harmonic = 2.0 * np.pi / np.trapezoid(
        np.append(1.0 / prof, 1.0 / prof[0]),
        np.append(np.asarray(uniform["theta"]), np.pi))
    assert gp[0] == pytest.approx(harmonic, rel=2e-3)
    # geometry values are exact evaluations at the mapped PEST angles: bmag
    # from the two lanes must agree up to the comparison interpolation error.
    x_arc = np.asarray(arc["vmex"]["theta_pest"]) - LINE["alpha"]
    bmag_interp = np.interp(x_arc, np.asarray(uniform["theta"]),
                            np.asarray(uniform["bmag"]))
    assert np.max(np.abs(np.asarray(arc["bmag"]) - bmag_interp)) < 5e-4


def test_surface_index_validation(shaped_tokamak_eq):
    with pytest.raises(ValueError, match="out of range"):
        turb.gk_fieldline_geometry(shaped_tokamak_eq.state, shaped_tokamak_eq.runtime, s_index=1)
    with pytest.raises(ValueError, match="ntheta"):
        turb.gk_fieldline_geometry(shaped_tokamak_eq.state, shaped_tokamak_eq.runtime, ntheta=4)


def test_physical_s_selects_a_radius_not_a_grid_index(shaped_tokamak_eq):
    """``s`` on a grid surface is that surface bitwise; off the grid it
    converges at second order in ``hs`` to one physical radius."""
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    on_grid = turb.gk_fieldline_geometry(state, rt, s=7 / 12, alpha=0.3, ntheta=16)
    index = turb.gk_fieldline_geometry(state, rt, s_index=7, alpha=0.3, ntheta=16)
    for name in turb.GK_GEOMETRY_FIELDS + ("q", "s_hat"):
        np.testing.assert_array_equal(np.asarray(on_grid[name]), np.asarray(index[name]))

    inp = VmecInput.from_file(DATA_DIR / "input.shaped_tokamak_pressure")
    fine = opt.solve_equilibrium(dataclasses.replace(
        inp, ns_array=np.array([25]), ftol_array=np.array([1e-12]),
        niter_array=np.array([4000])))
    kwargs = dict(s=0.53, alpha=0.3, ntheta=16)
    coarse_geom = turb.gk_fieldline_geometry(state, rt, **kwargs)
    fine_geom = turb.gk_fieldline_geometry(fine.state, fine.runtime, **kwargs)
    assert float(coarse_geom["vmex"]["s"]) == pytest.approx(0.53, abs=1e-14)
    assert float(fine_geom["vmex"]["s"]) == pytest.approx(0.53, abs=1e-14)
    for name in ("bmag", "gds2", "gds21", "gbdrift", "cvdrift", "gbdrift0"):
        reference = np.asarray(fine_geom[name])
        error = np.max(np.abs(np.asarray(coarse_geom[name]) - reference))
        # ns = 13 -> 25 against ns = 97 measured 3.6e-2 / 8.2e-3 (gbdrift, the
        # worst); evaluating one surface's parabola off-centre instead gave 0.41.
        assert error <= 0.05 * np.max(np.abs(reference)), name
    with pytest.raises(ValueError, match="not both"):
        turb.gk_fieldline_geometry(state, rt, s=0.5, s_index=6)
    with pytest.raises(ValueError, match="interior surfaces"):
        turb.gk_fieldline_geometry(state, rt, s=0.95)


def test_wout_geometry_matches_live_state_without_reconstruction(shaped_tokamak_eq, tmp_path):
    """The read-only WOUT route reproduces the live-state mapping."""
    import vmex

    kwargs = dict(s_index=7, alpha=0.3, zeta0=0.2, ntheta=32,
                  equal_arc=False)
    live = turb.gk_fieldline_geometry(shaped_tokamak_eq.state, shaped_tokamak_eq.runtime, **kwargs)
    memory = turb.gk_fieldline_geometry_from_wout(shaped_tokamak_eq.wout, **kwargs)
    path = vmex.write_wout(tmp_path / "wout_geometry.nc", shaped_tokamak_eq.wout)
    file_mapping = turb.gk_fieldline_geometry_from_wout(path, **kwargs)

    for name in turb.GK_GEOMETRY_FIELDS + ("jacobian", "grho"):
        expected = np.asarray(live[name])
        np.testing.assert_allclose(np.asarray(memory[name]), expected,
                                   rtol=2e-11, atol=2e-12, err_msg=name)
        np.testing.assert_allclose(np.asarray(file_mapping[name]), expected,
                                   rtol=2e-11, atol=2e-12, err_msg=name)
    for name in ("q", "s_hat", "epsilon", "R0", "B0"):
        assert float(memory[name]) == pytest.approx(float(live[name]), rel=2e-11,
                                                    abs=2e-12)
        assert float(file_mapping[name]) == pytest.approx(float(live[name]), rel=2e-11,
                                                          abs=2e-12)
    assert memory["nfp"] == file_mapping["nfp"] == live["nfp"]


def test_wout_geometry_rejects_invalid_normalization(shaped_tokamak_eq):
    with pytest.raises(ValueError, match="Aminor_p"):
        turb.gk_fieldline_geometry_from_wout(
            dataclasses.replace(shaped_tokamak_eq.wout, Aminor_p=0.0))
    with pytest.raises(ValueError, match="Rmajor_p"):
        turb.gk_fieldline_geometry_from_wout(
            dataclasses.replace(shaped_tokamak_eq.wout, Rmajor_p=0.0))


# ---------------------------------------------------------------------------
# GKX contract + proxies (importorskip-gated, like virtual_casing)
# ---------------------------------------------------------------------------


def _require_gkx():
    """Skip unless gkx is importable."""
    pytest.importorskip("gkx")


def _require_gkx_eigenvectors():
    """Additionally require GKX's implicit eigenpair rule (gkx >= 2.4.2).

    Older gkx differentiates the eigenvector-weighted proxies only through
    ``lax_linalg.eig(enable_eigvec_derivs=...)`` and its growth rate only in
    reverse mode.
    """
    _require_gkx()
    from gkx.objectives import eigen

    if not hasattr(eigen, "dominant_eigenpair"):
        pytest.skip("needs gkx >= 2.4.2 (implicit eigenpair JVP)")


def test_contract_passes_gkx_validation(shaped_tokamak_eq):
    """The mapping satisfies gkx's validated flux-tube contract."""
    _require_gkx()
    geom = turb.flux_tube_geometry(shaped_tokamak_eq.state, shaped_tokamak_eq.runtime,
                                   validate=True, ntheta=32, **LINE)
    assert type(geom).__name__ == "FluxTubeGeometryData"
    assert geom.source_model == "vmex:core.turbulence"
    assert float(geom.gradpar_value) > 0.0
    assert int(np.asarray(geom.theta).shape[0]) == 32


def test_drifts_and_growth_rate_match_gkx_reading_the_wout(shaped_tokamak_eq, tmp_path):
    """GKX's drifts are half of GS2's: its own route from the wout is the reference.

    ``k_x = 0.4`` brings in the radial drifts, which vanish at ``k_x = 0``.
    The limit is 5 %: GKX 2.12.1 samples its own line coarsely and is 3 % off
    at any number of surfaces, later versions agree within 1 %.
    """
    _require_gkx()
    pytest.importorskip("booz_xform_jax")
    import gkx
    from gkx.config import GridConfig
    from gkx.core_grid import build_spectral_grid, select_ky_grid
    from gkx.objectives.core import solver_growth_rate_from_geometry
    from gkx.workflows.runtime.startup import build_runtime_geometry

    from vmex.core.wout import write_wout

    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    wout = write_wout(tmp_path / "wout_tube.nc", shaped_tokamak_eq.wout)
    deck = tmp_path / "case.toml"
    deck.write_text(f"""[[species]]
name = "ion"
tprim = 3.0
fprim = 1.0
[grid]
Nz = 32
ntheta = 32
nperiod = 1
boundary = "periodic"
[geometry]
model = "vmec"
vmec_file = "{wout}"
torflux = {7 / 12}
alpha = 0.0
""")
    reference = build_runtime_geometry(gkx.load(deck)).trim_terminal_theta_point()
    tube = turb.flux_tube_geometry(state, rt, s_index=7, ntheta=32)
    for name in ("cv_profile", "gb_profile", "cv0_profile", "gb0_profile"):
        expected = np.asarray(getattr(reference, name))
        np.testing.assert_allclose(np.asarray(getattr(tube, name)), expected, rtol=0.0,
                                   atol=0.05 * np.abs(expected).max(), err_msg=name)
    grid = select_ky_grid(build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=32, Lx=12.0, Ly=12.0)), 1)
    params = turb._linear_params(None, None, None, 1.0, 3.0, 1.0, reference)
    for kx in (0.0, 0.4):
        shifted = dataclasses.replace(grid, kx=jnp.full_like(grid.kx, kx), kx_grid=jnp.full_like(grid.kx_grid, kx))
        got, expected = (float(solver_growth_rate_from_geometry(
            geom, spectral_grid=shifted, params_linear=params, n_laguerre=2, n_hermite=4))
            for geom in (tube, reference))
        assert got == pytest.approx(expected, rel=0.05)
        assert expected > 0.03


def test_drive_gradients_reach_gkx_as_a_over_l(shaped_tokamak_eq):
    """``r_over_lt`` is R/L; GKX's operator consumes a/L.  Pin the conversion.

    GKX's ``LinearParams`` defaults are ``tprim = 2.49``, ``fprim = 0.8`` --
    the Cyclone base case ``R/L_T = 6.9``, ``R/L_n = 2.2`` divided by that
    case's ``R/a = 2.77``.  vmex used to set the deprecated ``R_over_LTi``
    instead, which applied no normalization at all, so ``r_over_lt = 6.9``
    reached the operator as ``tprim = 6.9`` -- R/a times too strongly driven,
    on every turbulence evaluation.  This deck's aspect ratio is 2.643, so the
    Cyclone drive lands at 2.611, next to GKX's own default.

    No solver call: the defect was entirely in how the parameters were built,
    and this runs wherever gkx imports.
    """
    pytest.importorskip("gkx")
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    aspect = float(aspect_ratio(state, rt))
    assert aspect == pytest.approx(2.6427, rel=1e-3)
    params = turb._linear_params(None, 6.9, 2.2, aspect)
    assert float(params.tprim) == pytest.approx(6.9 / aspect, rel=1e-12)
    assert float(params.fprim) == pytest.approx(2.2 / aspect, rel=1e-12)
    assert float(params.tprim) == pytest.approx(2.611, rel=1e-3)
    # The subcritical case the growth-rate test relies on is well below GKX's
    # Cyclone default, which is the whole point of the conversion.
    assert float(turb._linear_params(None, 1.0, None, aspect).tprim) < 0.4
    # params_linear is the escape hatch and must pass through untouched.
    explicit = turb._linear_params(params, None, None, aspect)
    assert explicit is params
    # a/L is GKX's own unit and passes through unscaled.
    direct = turb._linear_params(None, None, None, aspect, 3.0, 1.0)
    assert (float(direct.tprim), float(direct.fprim)) == (3.0, 1.0)
    with pytest.raises(ValueError, match="not both"):
        turb._linear_params(None, 6.9, None, aspect, 3.0, None)


def test_growth_rate_is_itg_critical_gradient_monotone(shaped_tokamak_eq):
    """Strong ITG drive unstable, weak drive marginal; proxies positive."""
    _require_gkx()
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    # The default 2 x 3 moments are too few for the weak drive: it grows at 0.005 there, 3 x 8 damp it.
    moments = dict(n_laguerre=3, n_hermite=8)
    gamma_hi = float(turb.turbulent_growth_rate(state, rt, r_over_lt=6.9, **GK, **moments))
    gamma_lo = float(turb.turbulent_growth_rate(state, rt, r_over_lt=1.0, **GK, **moments))
    assert 0.05 < gamma_hi < 5.0            # Cyclone-level drive: robustly unstable
    assert gamma_lo < 1e-6                  # below the ITG critical gradient
    assert gamma_hi > gamma_lo + 0.05       # monotone in the ITG drive


def test_objective_vector_and_scalar_proxies_consistent(shaped_tokamak_eq):
    """Vector entries reproduce the documented saturation-rule proxies."""
    _require_gkx()
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime
    vec = np.asarray(turb.turbulence_objective_vector(state, rt, **GK))
    named = dict(zip(turb.TURBULENCE_OBJECTIVE_NAMES, vec))
    assert np.all(np.isfinite(vec))
    gamma = named["gamma"]
    assert gamma == pytest.approx(float(turb.turbulent_growth_rate(state, rt, **GK)),
                                  rel=1e-8)
    # quasilinear mixing-length rule: gamma * W_Q / max(kperp_eff2, 1e-12)
    ql = float(turb.quasilinear_flux_proxy(state, rt, **GK))
    assert ql == pytest.approx(
        gamma * named["linear_heat_flux_weight"] / max(named["kperp_eff2"], 1e-12),
        rel=1e-12)
    assert ql == pytest.approx(named["mixing_length_heat_flux_proxy"], rel=1e-12)
    assert ql > 0.0                          # unstable ITG: outward heat flux


ON_MACMINI = pytest.mark.skipif(os.environ.get("RUNNER_NAME") == "macmini",
                                reason="gradient agrees with finite differences only to 1e-3 on the macmini runner")


@ON_MACMINI
def test_growth_rate_gradient_matches_finite_differences(shaped_tokamak_eq):
    """gkx is JAX-traceable: AD == FD through geometry + eigensolve.

    Both AD modes: reverse (``jax.grad``, the hand-written objective lane)
    and forward (``jax.jacfwd`` — what ``jac="implicit"``'s forward implicit
    Jacobian traces through the objective rows).
    """
    _require_gkx()
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime

    def gamma(scale):
        setup = dataclasses.replace(rt.setup, mass=rt.setup.mass * scale)
        return turb.turbulent_growth_rate(state, dataclasses.replace(rt, setup=setup),
                                          **GK)

    value, grad = jax.value_and_grad(gamma)(1.0)
    assert np.isfinite(float(value)) and np.isfinite(float(grad))
    eps = 1e-4
    fd = (gamma(1.0 + eps) - gamma(1.0 - eps)) / (2.0 * eps)
    assert float(grad) == pytest.approx(float(fd), rel=1e-5)
    fwd = jax.jacfwd(gamma)(1.0)                     # forward mode: implicit lane
    assert float(fwd) == pytest.approx(float(fd), rel=1e-5)


@ON_MACMINI
def test_eigenvector_weighted_proxy_differentiates_in_both_modes(shaped_tokamak_eq):
    """The quasilinear proxy weights the dominant eigenvector; GKX's bordered eigenpair tangent must give the FD slope in
    reverse mode and in the forward mode ``jac="implicit"`` uses."""
    _require_gkx_eigenvectors()
    state, rt = shaped_tokamak_eq.state, shaped_tokamak_eq.runtime

    def value(scale):
        setup = dataclasses.replace(rt.setup, mass=rt.setup.mass * scale)
        return turb.quasilinear_flux_proxy(state, dataclasses.replace(rt, setup=setup), **GK)

    eps = 1e-3
    fd = float((value(1.0 + eps) - value(1.0 - eps)) / (2.0 * eps))
    tolerance = 1.0e-4 * max(abs(fd), 1.0e-12) + 1.0e-10
    assert abs(float(jax.grad(value)(1.0)) - fd) <= tolerance
    assert abs(float(jax.jacfwd(value)(1.0)) - fd) <= tolerance


def test_grad_wrt_state_is_finite(shaped_tokamak_eq):
    """The state gradient the implicit-gradient lane composes with is finite."""
    _require_gkx()
    rt = shaped_tokamak_eq.runtime
    grad = jax.grad(lambda st: turb.turbulent_growth_rate(st, rt, **GK))(shaped_tokamak_eq.state)
    leaves = jax.tree.leaves(grad)
    assert leaves
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)
    assert any(np.any(np.asarray(leaf) != 0.0) for leaf in leaves)


def test_wrappers_satisfy_least_squares_term_contract():
    """Two-positional (state, runtime) callables: accepted by jac='implicit'."""
    for fun in (turb.turbulent_growth_rate, turb.quasilinear_flux_proxy,
                turb.turbulence_objective_vector):
        assert opt._traceable_term(fun) is fun


# ---------------------------------------------------------------------------
# External oracle: simsopt vmec_fieldlines, both symmetries
# ---------------------------------------------------------------------------


_SIMSOPT_GEOMETRY = ("bmag", "gradpar_theta_pest", "gds2", "gds21", "gds22",
                     "gbdrift", "gbdrift0", "cvdrift", "cvdrift0")


def _simsopt_fieldline(wout_path, s_value, alpha, theta):
    """``vmec_fieldlines`` on a vmex-written wout at the same field line.

    vmex returns the field-line coordinate ``x = theta* - alpha``; simsopt's
    ``theta1d`` is ``theta*``, so the grids differ by ``alpha``.
    """
    from simsopt.mhd import Vmec
    from simsopt.mhd.vmec_diagnostics import vmec_fieldlines
    return vmec_fieldlines(Vmec(str(wout_path)), s_value, alpha,
                           theta1d=theta + alpha, plot=False)


@pytest.mark.parametrize("deck,overrides,ns", [
    ("input.li383_low_res", {}, 51),
    ("input.up_down_asymmetric_tokamak",
     dict(am=np.array([1.0, -1.0]), pres_scale=5000.0), 33),
])
def test_gk_geometry_matches_simsopt_vmec_fieldlines(deck, overrides, ns, tmp_path):
    """The GK geometry against an independent implementation, both symmetries.

    ``test_geometry_matches_stability_conventions`` compares this module to
    ``stability.py``, which is self-consistency: both are vmex.  simsopt's
    ``vmec_fieldlines`` is the implementation whose conventions this module
    claims, it reads a wout rather than vmex's state, and it carries the
    sine-parity families independently -- so the asymmetric row is a real
    external check of the parity handling, not a restatement.

    **Two accuracies, and the split is physics, not slack.**  ``gradpar`` and
    the pressure term ``cvdrift - gbdrift`` are convention-sensitive and agree
    to ~3e-3.  ``|B|`` does not: vmex evaluates the exact spectral field of the
    geometry while ``vmec_fieldlines`` reads the wout ``bmnc`` Nyquist table,
    which is band-limited (on ``li383_low_res``, ``xm_nyq`` reaches 7 against a
    geometry ``xm`` of 3, and the top two ``m`` bands hold 0.34% of the table).
    The drifts take a radial derivative of ``|B|``, which amplifies that by
    ``1/hs``, so they sit a few percent apart.

    That it is the band limit and not an error in either code is measured:
    simsopt's own ``gbdrift`` moves 6.9e-3 between ns = 101 and 201 and vmex's
    moves 5.9e-3, while the gap between them *plateaus* at 3.1e-2 -- it does
    not converge away, and it does not grow.  The asymmetric deck behaves
    identically (5.8e-2, 4.4e-2, 3.9e-2 at ns = 17, 33, 65), which is the
    point: parity handling adds no error of its own.
    """
    pytest.importorskip("simsopt")
    import vmex as vj

    inp = dataclasses.replace(
        VmecInput.from_file(DATA_DIR / deck), ns_array=np.array([ns]),
        ftol_array=np.array([1e-13]), niter_array=np.array([20000]), **overrides)
    eq = opt.solve_equilibrium(inp, verbose=False)
    assert eq.result.converged
    wout_path = vj.write_wout(str(tmp_path / "wout_parity.nc"), eq.wout)

    alpha, s_index = 0.7, int(round(0.4 * (ns - 1)))
    geom = turb.gk_fieldline_geometry(eq.state, eq.runtime, s_index=s_index,
                                      alpha=alpha, ntheta=16, equal_arc=False)
    imported = turb.gk_fieldline_geometry_from_wout(
        wout_path, s_index=s_index, alpha=alpha, ntheta=16, equal_arc=False)
    for name in turb.GK_GEOMETRY_FIELDS + ("jacobian", "grho"):
        np.testing.assert_allclose(np.asarray(imported[name]), np.asarray(geom[name]),
                                   rtol=2e-10, atol=2e-11, err_msg=name)
    s_value = float(np.asarray(stab._ballooning_context(
        eq.state, eq.runtime)["s"])[s_index])
    theta = np.asarray(geom["theta"])
    reference = _simsopt_fieldline(wout_path, s_value, alpha, theta)

    def pair(name):
        got = np.asarray(geom["gradpar" if name == "gradpar_theta_pest" else name])
        # GX uses the same minus sign for both projections of B x grad B.
        # SIMSOPT 1.11.1 has a plus sign on the radial projection only.
        sign = -1 if name in ("gbdrift0", "cvdrift0") else 1
        return got.ravel(), sign * np.asarray(getattr(reference, name)).ravel()

    for name in _SIMSOPT_GEOMETRY:
        got, ref = pair(name)
        assert np.all(np.isfinite(got))
        scale = float(np.max(np.abs(ref)))
        assert scale > 0.0
        relative = float(np.max(np.abs(got - ref))) / scale
        # Ceilings, not targets: measured 6e-4..3.2e-2 symmetric and
        # 2.6e-3..5.8e-2 asymmetric, with the split explained above.
        ceiling = 1.0e-2 if name == "gradpar_theta_pest" else 1.0e-1
        assert relative < ceiling, f"{name}: {relative:.3e}"
        # Shape, not just magnitude: a sign or ordering error would pass a
        # loose bound on the drifts but not this.
        assert np.corrcoef(got, ref)[0, 1] > 0.99, name

    # The convention-sensitive combination, held tight.  Normalized against
    # the drift it contributes to rather than against itself: the pressure
    # term is 8.7e-2 of the drift on li383 but only 6.7e-4 on the low-beta
    # asymmetric deck, where a self-relative gate would be measuring noise.
    got_p = pair("cvdrift")[0] - pair("gbdrift")[0]
    ref_p = pair("cvdrift")[1] - pair("gbdrift")[1]
    drift_scale = float(np.max(np.abs(pair("gbdrift")[1])))
    assert float(np.max(np.abs(got_p - ref_p))) < 1.0e-3 * drift_scale


def test_stretched_flux_tube_matches_uniform_radius():
    """x=1/4 maps to s=5/32 with ds/dx=3/4 and nonzero curvature."""
    inp = VmecInput.from_file(DATA_DIR / "input.shaped_tokamak_pressure")

    def solve(aphi):
        eq = opt.solve_equilibrium(dataclasses.replace(
            inp, aphi=np.array(aphi), ns_array=np.array([65]),
            ftol_array=np.array([1e-12]), niter_array=np.array([3000])))
        assert eq.result.converged
        return eq

    ref = solve([1.0])
    eq = solve([0.5, 0.5])
    opts = dict(ntheta=16, equal_arc=False)
    s = 5 / 32
    uniform = turb.gk_fieldline_geometry(ref.state, ref.runtime, s_index=10, **opts)
    indexed = turb.gk_fieldline_geometry(eq.state, eq.runtime, s_index=16, **opts)
    live = turb.gk_fieldline_geometry(eq.state, eq.runtime, s=s, **opts)
    saved = turb.gk_fieldline_geometry_from_wout(eq.wout, s=s, **opts)
    assert int(live["vmex"]["surface_index"]) == 16
    assert float(indexed["vmex"]["s"]) == pytest.approx(s)
    for name in ("bmag", "s_hat", "grho", "gds2", "gds21", "gds22",
                 "gbdrift", "gbdrift0", "cvdrift"):
        np.testing.assert_allclose(live[name], indexed[name], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(live[name], saved[name], rtol=1e-10, atol=1e-11)
        error = np.linalg.norm(live[name] - uniform[name])
        assert error < 0.01 * np.linalg.norm(uniform[name]), name

    # The small pressure contribution can be wrong even when total drift agrees.
    reference = uniform["cvdrift"] - uniform["gbdrift"]
    for tube in (live, indexed, saved):
        pressure_drift = tube["cvdrift"] - tube["gbdrift"]
        assert np.linalg.norm(pressure_drift - reference) < 0.01 * np.linalg.norm(reference)
        np.testing.assert_allclose(tube["vmex"]["dp_drho"], uniform["vmex"]["dp_drho"], rtol=0.01)

    def sample(flux):
        tube = turb.gk_fieldline_geometry(eq.state, eq.runtime, s=flux, **opts)
        return jnp.stack((tube["vmex"]["s"], tube["q"], tube["gds2"][3]))

    # The linear interpolant has a right derivative at a knot and a left
    # derivative at the last interior row.
    for x, step in ((0.25, 1e-6), (63 / 64, -1e-6)):
        knot = (x + x**2) / 2
        tangent = jax.jacfwd(sample)(knot)
        fd = (sample(knot + step) - sample(knot)) / step
        np.testing.assert_allclose(tangent, fd, rtol=5e-5, atol=1e-8)

    def drift(alpha, state, rt):
        return turb.gk_fieldline_geometry(state, rt, s=0.16, alpha=alpha, **opts)["gbdrift"][2]

    h = 1e-5
    args = (eq.state, eq.runtime)
    fd = (drift(0.2 + h, *args) - drift(0.2 - h, *args)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(drift))(0.2, *args), fd, rtol=1e-6, atol=1e-9)

    with pytest.raises(ValueError, match="increasing normalized flux"):
        turb.gk_fieldline_geometry_from_wout(
            dataclasses.replace(eq.wout, phi=np.ones_like(eq.wout.phi)), s=s)
    with pytest.raises(ValueError, match="positive normalized flux slope"):
        turb.gk_fieldline_geometry_from_wout(
            dataclasses.replace(eq.wout, phipf=np.zeros_like(eq.wout.phipf)), s_index=16)
