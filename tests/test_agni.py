"""The VMEX -> AGNI adapter (``vmex.core.agni``) and ``vmex --stability``.

The adapter is checked against identities of the PEST chart (root residual,
``psi_r``, the ``B`` representation, ``J^phi``), central differences of its own
``sqrtg`` and its jitted gradient.  The command is checked against AGNI's own
DSHAPE growth rate and on a finite-beta QI stellarator whose families 0 and 1
are unstable.  Everything that needs agnimhd skips without it.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

try:
    import agnimhd
except ImportError:  # optional dependency (Python >= 3.12): collect the tests, skip them
    agnimhd = None

import vmex as vj
from vmex import _compat
from vmex.core import agni
from vmex.core.cli import main
from vmex.core.input import VmecInput
from vmex.core.solver import prepare_runtime, resolution_from_input

jax.config.update("jax_enable_x64", True)

needs_agni = pytest.mark.skipif(agnimhd is None, reason="needs agnimhd (pip install 'vmex[stability]')")
DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
DECK = DATA / "input.nfp2_QA_finite_beta"
AUTOMORPHISM = {"eps": 0.05, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0}
SHAPE = (6, 7, 5)


def test_stability_flag_reaches_the_driver_and_names_a_missing_agnimhd(tmp_path, monkeypatch, capsys):
    """The solve path hands its WOUT and options to the driver; a missing agnimhd stops before any solve."""
    calls = []
    monkeypatch.setattr(agni, "require_agnimhd", lambda: None)
    monkeypatch.setattr(agni, "run_stability", lambda wout, outdir, **kw: calls.append((wout, kw)))
    assert main(["--test", "--stability", "--stability-families", "0", "2", "--stability-resolution", "8", "4", "3",
                 "--outdir", str(tmp_path), "--quiet"]) == 0
    wout, options = calls[0]
    assert wout.name.startswith("wout_") and options["families"] == [0, 2] and options["resolution"] == [8, 4, 3]

    monkeypatch.undo()
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: (_ for _ in ()).throw(
        _compat.importlib_metadata.PackageNotFoundError(name)))
    assert main(["--test", "--stability", "--outdir", str(tmp_path / "again")]) != 0
    out = capsys.readouterr().out
    assert "OPTIONAL DEPENDENCY" in out and "agnimhd" in out and not (tmp_path / "again").exists()


def _figure_grid(monkeypatch) -> list:
    """Record ``(rows, axes per row)`` of every figure the command saves."""
    import matplotlib.figure

    grids, save = [], matplotlib.figure.Figure.savefig

    def record(fig, *args, **kwargs):
        grids.append([len(sub.axes) for sub in fig.subfigs])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", record)
    return grids


@needs_agni
def test_tokamak_reproduces_agni_dshape(tmp_path, capsys, monkeypatch):
    """AGNI's DSHAPE case through VMEX: gamma^2(n = 1) within 5 % of AGNI's recorded 2.8554e-5.

    AGNI exports it from a DESC equilibrium (examples/data/dshape_imax_zernike_64x48x1.json):
    the DSHAPE boundary at R0 = 4 m, Psi = 4.9508 Wb, iota = 0.977952 + 0.00512 s + 0.176 s^2
    - 0.8 s^3 and p = 1215.27 + 60763.34 (1 - s)^5 Pa.  Measured 2.8163e-5 at ns = 128.
    """
    text = (DATA / "input.DSHAPE").read_text()
    for key, value in {"PHIEDGE": "4.950784757411684", "PRES_SCALE": "1.0", "RAXIS": "4.0",
                       "AM": "61978.60327428 -303816.68271705 607633.36543409 -607633.36543409 "
                             "303816.68271705 -60763.33654341", "AI": "0.977952 0.00512 0.176 -0.8"}.items():
        text = re.sub(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", text)
    deck = tmp_path / "input.dshape_agni"
    deck.write_text(text.replace("RBC( 0,0) =  3.510", "RBC( 0,0) =  4.000"))
    grids = _figure_grid(monkeypatch)
    assert main([str(deck), "--stability", "--stability-families", "1", "--quiet"]) == 0
    assert main([str(tmp_path / "wout_dshape_agni.nc"), "--stability", "--stability-families", "1"]) == 0
    row = re.search(r"^\s+1\s+n = 1\s+(\S+)\s+(\S+)\s+\S+\s+unstable$", capsys.readouterr().out, re.M)
    assert float(row[1]) == pytest.approx(2.8554e-5, rel=0.05) and float(row[2]) < 1e-8
    assert grids[-1] == [3] and (tmp_path / "dshape_agni_finite_n.png").stat().st_size > 20_000


@needs_agni
def test_finite_beta_qi_families_and_figure(tmp_path, monkeypatch):
    """NFP = 4 QI at twice its pressure (beta 5 %): family 0 unstable, 2 not; family 3 is family 1 conjugated.

    At the default bandwidth (5, 4) families 0 and 1 are unstable (4.08e-4, 4.12e-4) and family 2 is not
    (-8.4e-8); this coarser (4, 3) basis keeps the family-0 mode (2.76e-4).  The figure has NFP rows of 3 planes.
    """
    inp = VmecInput.from_file(DATA / "input.nfp4_QI_finite_beta")
    inp = dataclasses.replace(inp, pres_scale=2.0 * float(inp.pres_scale), ns_array=np.asarray([13, 25, 45]),
                              ftol_array=np.asarray([1e-10, 1e-11, 1e-12]), niter_array=np.asarray([5000, 10000, 40000]))
    wout = vj.write_wout(tmp_path / "wout_qi.nc", vj.wout_from_result(inp, vj.solve_multigrid(inp, verbose=False)))
    grids = _figure_grid(monkeypatch)
    rows = agni.run_stability(wout, tmp_path, resolution=(8, 4, 3), emit=lambda *a: None)
    gamma2 = [row["gamma2"] for row in rows]
    assert [row["family"] for row in rows] == [0, 1, 2, 3] and gamma2[3] == gamma2[1]
    assert gamma2[0] == pytest.approx(2.762e-4, rel=0.02) and max(gamma2[1:]) < 1e-9
    assert rows[0]["result"] == "unstable" and all(row["residual"] < 1e-9 for row in rows)
    assert grids == [[3, 3, 3, 3]] and (tmp_path / "qi_finite_n.png").exists()


@pytest.fixture(scope="module")
def deck():
    """Converged nfp=2 QA at about 2 % beta, its runtime, and the AGNI node set."""
    inp = VmecInput.from_file(DECK)
    inp = dataclasses.replace(inp, ns_array=np.asarray([21]), ftol_array=np.asarray([1e-12]),
                              niter_array=np.asarray([8000]))
    state = vj.solve_multigrid(inp, verbose=False).state
    runtime = prepare_runtime(inp, resolution_from_input(inp, ns=21))
    basis = agnimhd.Basis(*SHAPE, radial="lobatto", automorphism=AUTOMORPHISM, restrict=True)
    nodes, diffmat = basis.nodes_and_diffmat(inp.nfp, 0)
    return inp, state, runtime, nodes, diffmat


@pytest.fixture(scope="module")
def mapped(deck):
    inp, state, runtime, nodes, _ = deck
    emap = agni.make_agni_map(runtime, nodes, inp=inp)
    eq, extras = jax.jit(lambda pair: emap(pair, extras=True))((state, runtime))
    return eq, {k: np.asarray(v) for k, v in extras.items()}


@needs_agni
def test_nodes_are_rho_major_and_profiles_are_surface_functions(deck, mapped):
    _, _, _, nodes, _ = deck
    eq, extras = mapped
    pts = extras["points"].reshape(*SHAPE, 3)
    np.testing.assert_array_equal(pts[:, 0, 0, 0], np.asarray(nodes["rho"]))
    np.testing.assert_array_equal(pts[0, :, 0, 1], np.asarray(nodes["theta"]))
    np.testing.assert_array_equal(pts[0, 0, :, 2], np.asarray(nodes["zeta"]))
    for name in ("iota", "p", "p_r", "psi_r"):
        surface = np.asarray(getattr(eq, name)).reshape(SHAPE[0], -1)
        assert np.ptp(surface, axis=1).max() == 0.0 or np.ptp(surface, axis=1).max() < 1e-13 * np.abs(surface).max()


@needs_agni
def test_pest_root_and_jacobian_sign(mapped):
    eq, extras = mapped
    assert np.abs(extras["root_residual"]).max() < 1e-12
    sqrtg = np.asarray(eq.sqrtg)
    assert np.all(sqrtg * sqrtg[0] > 0.0)
    assert np.all(np.asarray(eq.g_sup_rr) > 0.0)
    assert float(eq.a) > 0.0 and np.all(np.isfinite(eq.psi_rr))


@needs_agni
def test_flux_and_field_representations(deck, mapped):
    inp, _, runtime, _, _ = deck
    eq, extras = mapped
    rho = extras["points"][:, 0]
    Psi = float(inp.phiedge)
    np.testing.assert_allclose(eq.psi_rr, Psi / np.pi, rtol=1e-14)
    psi_r = np.asarray(eq.psi_r)
    np.testing.assert_allclose(psi_r, rho * Psi / np.pi, rtol=1e-14)
    sqrtg = np.asarray(eq.sqrtg)
    np.testing.assert_allclose(extras["B_dot_grad_phi"] * sqrtg / psi_r, 1.0, rtol=1e-10)
    e, iota = extras["e"], np.asarray(eq.iota)
    B = (psi_r / sqrtg)[:, None] * (iota[:, None] * e[:, :, 1] + e[:, :, 2])
    assert np.linalg.norm(B - extras["B"], axis=1).max() / np.linalg.norm(extras["B"], axis=1).max() < 1e-10


@needs_agni
def test_toroidal_current_is_j_dot_grad_phi(mapped):
    eq, extras = mapped
    contravariant = np.linalg.solve(extras["e"], extras["J"][..., None])[..., 0]
    expected = np.asarray(eq.J_sup_zeta)
    assert np.abs(contravariant[:, 2] - expected).max() < 1e-10 * np.abs(expected).max()
    np.testing.assert_allclose(np.asarray(eq.abs_J), np.linalg.norm(extras["J"], axis=1), rtol=1e-13)


@needs_agni
def test_validate_passes_on_the_concrete_output(mapped):
    eq, _ = mapped
    assert eq.validate() is eq


@needs_agni
def test_sqrtg_partials_match_central_differences(deck):
    """One tensor grid holds two base points per axis and their +-h neighbours."""
    inp, state, runtime, _, _ = deck
    h = 1e-5

    def stencil(c):
        return np.array([c[0], c[0] + h, c[0] - h, c[1], c[1] + h, c[1] - h])

    nodes = {"rho": stencil((0.4, 0.8)), "theta": stencil((0.3, 2.1)), "zeta": stencil((0.1, 0.7))}
    eq = jax.jit(agni.make_agni_map(runtime, nodes, inp=inp, radius_quadrature=(4, 8, 2)))((state, runtime))
    shape, base = (6, 6, 6), [0, 3]

    def along(values, axis, indices):
        picked = np.moveaxis(np.asarray(values).reshape(shape), axis, 0)[indices]
        return picked[:, base][:, :, base]  # other axes at their base points

    for axis, field in enumerate(("sqrtg_r", "sqrtg_v", "sqrtg_p")):
        fd = (along(eq.sqrtg, axis, [1, 4]) - along(eq.sqrtg, axis, [2, 5])) / (2.0 * h)
        np.testing.assert_allclose(along(getattr(eq, field), axis, base), fd, rtol=1e-6, atol=1e-8 * np.abs(fd).max())


@needs_agni
def test_eager_and_jit_agree(deck):
    inp, state, runtime, _, _ = deck
    nodes = {"rho": np.array([0.5]), "theta": np.array([0.4, 3.0]), "zeta": np.array([0.2])}
    emap = agni.make_agni_map(runtime, nodes, inp=inp, radius_quadrature=(4, 8, 2))
    jitted = jax.jit(emap)((state, runtime))
    eager = emap((state, runtime))
    for name in agnimhd.equilibrium.REQUIRED_ARRAYS + ("J_cross_grad_rho", "B_dot_grad_grad_rho"):
        np.testing.assert_allclose(np.asarray(getattr(eager, name)), np.asarray(getattr(jitted, name)),
                                   rtol=1e-12, atol=1e-12 * np.abs(np.asarray(getattr(jitted, name))).max())
    assert float(eager.a) == pytest.approx(float(jitted.a), rel=1e-13)


@needs_agni
def test_density_weight_is_passed_through(deck):
    inp, state, runtime, _, _ = deck
    nodes = {"rho": np.array([0.4, 0.9]), "theta": np.array([1.0]), "zeta": np.array([0.3])}
    emap = agni.make_agni_map(runtime, nodes, inp=inp, radius_quadrature=(4, 8, 2),
                              density=lambda rho: 1.0 - 0.5 * rho ** 2)
    np.testing.assert_allclose(np.asarray(emap((state, runtime)).density), [1.0 - 0.08, 1.0 - 0.405])
    with pytest.raises(ValueError, match="one entry per node"):
        agni.make_agni_map(runtime, nodes, density=np.ones(3))


@needs_agni
def test_jitted_value_and_grad_matches_finite_differences(deck):
    """The map sits inside an optimization loop: its jitted reverse pass must be exact."""
    inp, state, runtime, nodes, _ = deck
    emap = agni.make_agni_map(runtime, nodes, inp=inp, radius_quadrature=(4, 8, 2))

    def objective(pair):
        eq = emap(pair)
        return jnp.sum(eq.sqrtg * eq.p) + 1e-3 * jnp.sum(eq.sqrtg_r * eq.g_sup_rr) + jnp.sum(
            eq.J_cross_grad_rho * eq.B_dot_grad_grad_rho) + eq.a

    value, (grad_state, _) = jax.jit(jax.value_and_grad(objective, allow_int=True))((state, runtime))
    shifted = lambda t: (dataclasses.replace(state, Z_sin=state.Z_sin * (1.0 + t)), runtime)  # noqa: E731
    h = 1e-5
    fd = (objective(shifted(h)) - objective(shifted(-h))) / (2.0 * h)
    assert float(value) == pytest.approx(float(objective((state, runtime))), rel=1e-13)
    assert float(jnp.vdot(grad_state.Z_sin, state.Z_sin)) == pytest.approx(float(fd), rel=1e-7)


@needs_agni
def test_unsupported_inputs_are_rejected(deck):
    inp, _, runtime, nodes, _ = deck
    with pytest.raises(NotImplementedError, match="APHI"):
        agni.make_agni_map(runtime, nodes, inp=dataclasses.replace(inp, aphi=np.r_[1.0, 0.1, np.zeros(18)]))
    # Without inp the identity map is inferred from the runtime flux profiles.
    warped = dataclasses.replace(inp, aphi=np.r_[0.9, 0.1, np.zeros(18)])
    with pytest.raises(NotImplementedError, match="APHI"):
        agni.make_agni_map(prepare_runtime(warped, resolution_from_input(warped, ns=21)), nodes)
    for flag in ("lasym", "lflip"):
        flagged = dataclasses.replace(runtime, setup=dataclasses.replace(runtime.setup, **{flag: True}))
        with pytest.raises(NotImplementedError, match=flag):
            agni.make_agni_map(flagged, nodes)
    with pytest.raises(ValueError, match="field period"):
        agni.make_agni_map(runtime, {**nodes, "zeta": np.asarray(nodes["zeta"]) + 2.0 * np.pi})
