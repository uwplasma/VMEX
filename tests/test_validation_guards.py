"""Input-validation and small-helper contracts across the core modules.

Zero-crash policy tests: every user-facing constructor/parser must reject
malformed input with a specific exception (not a crash deep in the
numerics), and the small pure helpers (Boozer path/surface resolution,
optimize table adapters) must implement their documented conventions.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax.numpy as jnp

from vmex.core import boozer, optimize as opt
from vmex.core.fourier import Resolution
from vmex.core.input import _read_indata_text, _parse_scalar


# ---------------------------------------------------------------------------
# fourier.Resolution invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field,bad", [
    ("mpol", 0), ("ntor", -1), ("ntheta", 1), ("nzeta", 0), ("nfp", 0), ("ns", 0),
])
def test_resolution_rejects_invalid_dimensions(field, bad):
    good = dict(mpol=4, ntor=2, ntheta=16, nzeta=8, nfp=3, lasym=False, ns=11)
    good[field] = bad
    with pytest.raises(ValueError, match=field):
        Resolution(**good)


# ---------------------------------------------------------------------------
# input.py INDATA parsing errors + Fortran token coercion
# ---------------------------------------------------------------------------


def test_read_indata_requires_namelist_and_terminator():
    with pytest.raises(ValueError, match="no &INDATA namelist"):
        _read_indata_text("&OTHER\nX = 1\n/\n")
    with pytest.raises(ValueError, match="terminating"):
        _read_indata_text("&INDATA\nMPOL = 4\n")


def test_parse_scalar_fortran_conventions():
    assert _parse_scalar("42") == 42
    assert _parse_scalar("1.5D-3") == pytest.approx(1.5e-3)
    assert _parse_scalar("'text'") == "'text'" or isinstance(_parse_scalar("'text'"), str)


# ---------------------------------------------------------------------------
# optimize.py adapters and driver argument validation
# ---------------------------------------------------------------------------


def test_as_1d_handles_scalars_and_sequences():
    np.testing.assert_array_equal(np.asarray(opt._as_1d(0.5)), [0.5])
    np.testing.assert_array_equal(np.asarray(opt._as_1d([0.25, 0.5])), [0.25, 0.5])


def test_mode_matrix_layouts_and_errors():
    ns, mn = 4, 3
    table = np.arange(12.0).reshape(ns, mn)
    w = SimpleNamespace(bmnc=table, bmnc_t=table.T, nothing=None)
    got = opt._mode_matrix(w, "bmnc", ns=ns, mn=mn)
    np.testing.assert_array_equal(np.asarray(got), table)
    got_t = opt._mode_matrix(w, "bmnc_t", ns=ns, mn=mn)
    np.testing.assert_array_equal(np.asarray(got_t), table)  # transposed input
    zeros = opt._mode_matrix(w, "absent", ns=ns, mn=mn, optional=True)
    assert np.count_nonzero(np.asarray(zeros)) == 0
    with pytest.raises(AttributeError, match="absent"):
        opt._mode_matrix(w, "absent", ns=ns, mn=mn)
    with pytest.raises(ValueError, match="unexpected shape"):
        opt._mode_matrix(SimpleNamespace(bad=np.zeros((2, 2))), "bad", ns=ns, mn=mn)


DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"


def test_least_squares_rejects_unknown_jac():
    from vmex.core.input import VmecInput

    inp = VmecInput.from_file(str(DATA_DIR / "input.solovev"))
    with pytest.raises(ValueError, match="jac must be None or 'implicit'"):
        opt.least_squares([(opt.aspect_ratio, 6.0, 1.0)], inp, jac="magic")


def test_least_squares_implicit_boundary_map_supports_lasym():
    """The implicit lane's boundary parameter map handles non-stellarator-
    symmetric (lasym) decks via the four RBC/ZBS/RBS/ZBC families — the map
    that lets ``jac="implicit"`` optimise lasym boundaries (the end-to-end
    differentiable lasym gradients are validated in ``test_implicit_grad.py``).
    Fast, pure-function check of the pack/unpack round-trip; no solve."""
    from vmex.core.input import VmecInput

    inp = VmecInput.from_file(str(DATA_DIR / "input.up_down_asymmetric_tokamak"))
    assert bool(inp.lasym)
    assert opt._n_boundary_families(inp) == 4  # rbc/zbs/rbs/zbc

    names = opt.boundary_dof_names(inp, 1)
    assert any(nm.startswith("RBS") for nm in names)
    assert any(nm.startswith("ZBC") for nm in names)

    x = opt.pack_boundary(inp, 1)
    assert x.size == len(names)
    inp2 = opt.unpack_boundary(inp, x, 1)
    np.testing.assert_allclose(opt.pack_boundary(inp2, 1), x)


def test_traceable_term_vetting():
    """jac='implicit' term adapter: residuals_state > (state, rt) > reject."""
    qs = opt.QuasisymmetryRatioResidual([0.5], 1, 0)
    assert opt._traceable_term(qs.total_state) == qs.residuals_state
    assert opt._traceable_term(opt.aspect_ratio) is opt.aspect_ratio
    assert opt._traceable_term(opt.d_merc_state) is opt.d_merc_state
    assert (
        opt._traceable_term(opt.mercier_stability_residual)
        is opt.mercier_stability_residual
    )
    with pytest.raises(ValueError, match="not implicit-differentiable"):
        opt._traceable_term(opt.d_merc)


def test_interp_half_grid_single_sample_broadcasts():
    out = opt._interp_half_grid(jnp.asarray([3.0]), jnp.asarray([0.2, 0.8]),
                                jnp.asarray([0.5]))
    np.testing.assert_array_equal(np.asarray(out), [3.0, 3.0])


# ---------------------------------------------------------------------------
# boozer.py pure helpers
# ---------------------------------------------------------------------------


def test_case_from_wout_naming():
    assert boozer._case_from_wout(Path("wout_li383.nc")) == "li383"
    assert boozer._case_from_wout(Path("input.li383")) == "li383"
    assert boozer._case_from_wout(Path("state.nc")) == "state"


def test_resolve_boozmn_path_precedence(tmp_path):
    wout = tmp_path / "wout_case.nc"
    assert boozer.resolve_boozmn_path(wout) == tmp_path / "boozmn_case.nc"
    assert boozer.resolve_boozmn_path(wout, outdir=tmp_path / "out") == (
        tmp_path / "out" / "boozmn_case.nc")
    explicit = tmp_path / "custom.nc"
    assert boozer.resolve_boozmn_path(wout, outdir=tmp_path, output_path=explicit) == explicit


def test_surface_indices_conventions():
    bx = SimpleNamespace(ns_in=10, s_in=np.linspace(0.05, 0.95, 10))
    assert boozer._surface_indices(bx, None) is None
    assert boozer._surface_indices(bx, ()) is None
    # normalized s values map to the nearest half-mesh surface
    assert boozer._surface_indices(bx, [0.05, 0.95]) == [0, 9]
    assert boozer._surface_indices(bx, 0.5) == [np.argmin(np.abs(bx.s_in - 0.5))]
    # At 0.5 the upper Boozer row is one rounding step closer on this grid.
    grid = np.linspace(0., 1., 35)
    native = SimpleNamespace(ns_in=34, s_in=(grid[1:] + grid[:-1]) / 2)
    assert boozer._surface_indices(native, [0.5, 1.0]) == [17, 33]
    # integer indices pass through with bounds checking
    assert boozer._surface_indices(bx, [3.0, 7.0]) == [3, 7]
    with pytest.raises(ValueError, match="outside"):
        boozer._surface_indices(SimpleNamespace(ns_in=10, s_in=()), [12.0])
    with pytest.raises(ValueError, match="before reading"):
        boozer._surface_indices(SimpleNamespace(ns_in=0), [0.5])
    # missing s_in falls back to the uniform half grid
    fallback = boozer._surface_indices(SimpleNamespace(ns_in=10, s_in=()), [0.05])
    assert fallback == [0]


@pytest.mark.parametrize("edge", [-2., 3.])
def test_radial_labels(edge):
    from vmex.core.postprocess import convert_radial_label, normalized_flux_nodes

    x = np.linspace(0., 1., 9)
    profiles = dict(phi=edge*(x+x**3)/2, phipf=edge*(1+3*x**2)/2)
    full, half = normalized_flux_nodes(**profiles)
    nodes = np.linspace(0., 1., 17)
    s = (nodes+nodes**3)/2
    np.testing.assert_allclose(full, s[::2])
    np.testing.assert_allclose(half, s[1::2])
    for label, expected in (("s", s), ("rho", np.sqrt(s))):
        got = convert_radial_label(nodes, source="x", target=label, **profiles)
        np.testing.assert_allclose(got, expected)
        np.testing.assert_allclose(
            convert_radial_label(got, source=label, target="x", **profiles), nodes)
    uniform = dict(phi=edge*x, phipf=np.full_like(x, edge))
    uniform["phi"][4] += 1e-15
    for source, target in (("x", "s"), ("s", "x")):
        assert convert_radial_label(0.5, source=source, target=target, **uniform) == 0.5
    for factor in (-1., 2*np.pi, 1/(2*np.pi), 2., .5, 1.9, .6):
        with pytest.raises(ValueError, match="phipf"):
            normalized_flux_nodes(uniform["phi"], factor*uniform["phipf"])
    with pytest.raises(ValueError, match="Radial"):
        convert_radial_label(np.nan, source="rho", target="s", **profiles)
    with pytest.raises(ValueError, match="flux"):
        normalized_flux_nodes(profiles["phi"], profiles["phipf"][:-1])
    with pytest.raises(ValueError, match="flux"):
        normalized_flux_nodes(np.ma.masked_equal(profiles["phi"], 0), profiles["phipf"])


def test_steep_flux_checks_integrated_slope_and_midpoints():
    from vmex.core.postprocess import normalized_flux_nodes

    x = np.linspace(0., 1., 5)
    # A norm dominated by the edge can hide a spurious division by 2*pi.
    with pytest.raises(ValueError, match="phipf"):
        normalized_flux_nodes(x**20, 20*x**19 / (2*np.pi))
    full, half = normalized_flux_nodes(x**5, 5*x**4)
    assert np.all((full[:-1] < half) & (half < full[1:]))
    with pytest.raises(ValueError, match="missing: phi$"):
        normalized_flux_nodes(None, x)
    with pytest.raises(ValueError, match="missing: phipf"):
        normalized_flux_nodes(x, None)


@pytest.mark.parametrize("power", [3, 4, 5, 10])
def test_packed_flux_rows(power):
    from vmex.core.postprocess import nearest_flux_rows, normalized_flux_nodes

    x = np.linspace(0., 1., 101)
    m = (x[1:] + x[:-1]) / 2
    phi = np.r_[0., np.cumsum(power*m**(power-1)) / m.size]
    full, half = normalized_flux_nodes(phi, power*x**(power-1))
    assert np.all((full[:-1] < half) & (half < full[1:]))
    np.testing.assert_array_equal(nearest_flux_rows(half, half), np.arange(m.size))
    packed, reverse = normalized_flux_nodes(phi[-1]-phi[::-1], power*x[::-1]**(power-1))
    assert np.all((packed[:-1] <= reverse) & (reverse <= packed[1:]))
    assert nearest_flux_rows(reverse, np.array([1.]))[0] == m.size - 1
    np.testing.assert_allclose(reverse, 1-half[::-1], atol=2e-15, rtol=0)


@pytest.mark.parametrize("edge", [-6.2971, 6.2971])
def test_single_precision_flux_nodes(edge):
    from vmex.core.postprocess import nearest_flux_rows, normalized_flux_nodes

    x = np.linspace(0., 1., 101)
    mid = (x[1:] + x[:-1]) / 2
    for power in (1, 2):
        phi = (edge*x**power).astype(np.float32)
        slope = (edge*power*x**(power-1)).astype(np.float32)
        _, half = normalized_flux_nodes(phi, slope)
        np.testing.assert_allclose(half, mid**power, atol=1e-7, rtol=0)
        if power == 1:
            np.testing.assert_array_equal(nearest_flux_rows(half, x[1:-1]), np.arange(99))
        with pytest.raises(ValueError, match="phipf"):
            normalized_flux_nodes(phi, -slope)
    phi[50] = phi[48]
    with np.errstate(divide="raise", invalid="raise"), pytest.raises(ValueError, match="flux"):
        normalized_flux_nodes(phi, np.zeros_like(slope))


def test_boozer_file_and_qi_use_physical_half_flux(tmp_path, monkeypatch):
    import netCDF4
    from vmex.core.qi import boozer_modes_from_wout

    booz = pytest.importorskip("booz_xform_jax")
    x = np.linspace(0., 1., 9)
    w = SimpleNamespace(phi=-(x+x**2), phipf=-(1+2*x))
    path = tmp_path / "wout_case.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("ns", x.size)
        for key, value in vars(w).items():
            ds.createVariable(key, "f8", ("ns",))[:] = value
    # Row 5 has x=11/16. A uniform x lookup for this flux picks row 4.
    target = (11/16 + (11/16)**2)/2
    bx = SimpleNamespace(ns_in=8, nfp=1, iota=np.arange(8), bmnc_b=np.ones((2, 1)),
                         xm_b=np.arange(2), xn_b=np.arange(2), run=lambda: None,
                         read_wout=lambda *a, **kw: None, read_wout_data=lambda w: None,
                         write_boozmn=lambda path: None)
    native = (x[1:] + x[:-1])/2
    monkeypatch.setattr(booz, "Booz_xform", lambda **kw: bx)
    missing = tmp_path / "wout_missing.nc"
    with netCDF4.Dataset(missing, "w"):
        pass
    with pytest.raises(ValueError, match="phipf"):
        boozer.run_booz_xform(missing, surfaces=[target])
    boozer.run_booz_xform(missing, surfaces=None)
    assert bx.compute_surfs is None
    boozer.run_booz_xform(missing, surfaces=[3, 5])
    assert bx.compute_surfs == [3, 5]
    bx.s_in = native.copy()
    boozer.run_booz_xform(path, surfaces=[target])
    assert bx.compute_surfs == [5]
    bx.s_in = native.copy()
    modes = boozer_modes_from_wout(w, surfaces=[target])
    np.testing.assert_array_equal(modes["iota_b"], [5])
    np.testing.assert_allclose(modes["s_b"], [target])


def test_flux_clamps_only_roundoff_at_the_outer_edge():
    from vmex.core.postprocess import normalized_flux_nodes

    x = np.linspace(0., 1., 101)
    phi = 1 - (1 - x)**10
    slope = 10 * (1 - x)**9
    phi[-2] += 1e-13
    slope[-1] = -1e-11
    full, half = normalized_flux_nodes(phi, slope)
    assert full[-2] == half[-1] == 1
    for index, value in ((-1, -1e-6), (30, -1e-11)):
        bad = slope.copy()
        bad[index] = value
        with pytest.raises(ValueError, match="phipf"):
            normalized_flux_nodes(phi, bad)
