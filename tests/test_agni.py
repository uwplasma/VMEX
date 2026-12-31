"""The VMEX -> AGNI adapter (``vmex.core.agni``) and ``vmex --stability``.

The adapter is checked against identities of the PEST chart (root residual,
``psi_r``, the ``B`` representation, ``J^phi``), central differences of its own
``sqrtg``, its jitted gradient, and the force-balance current against ``curl B``.
The command is checked on a vacuum, which cannot be unstable; the ``full`` tests
compare DSHAPE with AGNI's own benchmark and pin the finite-beta QI families.
Everything that needs agnimhd skips without it.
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
from vmex.core import agni, implicit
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
    """A WOUT and the options reach the driver; a missing agnimhd stops ``--test`` before its solve."""
    calls = []
    monkeypatch.setattr(agni, "require_agnimhd", lambda: None)
    monkeypatch.setattr(agni, "run_stability", lambda wout, outdir, **kw: calls.append((wout, kw)))
    wout = tmp_path / "wout_case.nc"
    wout.touch()  # the driver is stubbed, so the file is never read
    assert main([str(wout), "--stability", "--stability-families", "0", "2", "--stability-resolution", "8", "4", "3",
                 "--quiet"]) == 0
    assert main([str(wout), "--stability", "--stability-no-reconverge", "--outdir", str(tmp_path / "a" / "b"),
                 "--quiet"]) == 0
    assert (tmp_path / "a" / "b").is_dir()  # created, as the other analyses do
    assert calls[0][0] == wout and calls[0][1]["families"] == [0, 2] and calls[0][1]["resolution"] == [8, 4, 3]
    assert [kw["reconverge"] for _, kw in calls] == [True, False]
    assert main([str(wout), "--stability", "--stability-ballooning", "scan", "--quiet"]) == 0
    assert [kw["ballooning"] for _, kw in calls] == ["profile", "profile", "scan"]
    monkeypatch.setattr(agni, "run_stability", lambda *a, **kw: (_ for _ in ()).throw(ValueError("families are 0 ... 3")))
    assert main([str(wout), "--stability", "--stability-families", "9"]) != 0
    assert "--stability: families are 0 ... 3" in capsys.readouterr().out
    monkeypatch.setattr(agni, "run_stability", lambda *a, **kw: (_ for _ in ()).throw(ImportError("no agnimhd")))
    assert main([str(wout), "--stability"]) != 0 and "OPTIONAL DEPENDENCY" in capsys.readouterr().out

    monkeypatch.undo()
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: (_ for _ in ()).throw(
        _compat.importlib_metadata.PackageNotFoundError(name)))
    monkeypatch.setattr(_compat, "_module_version", lambda name: None)  # not importable either
    assert main(["--test", "--stability", "--stability-ballooning", "off", "--outdir", str(tmp_path / "again")]) != 0
    out = capsys.readouterr().out
    assert "OPTIONAL DEPENDENCY" in out and "agnimhd" in out and not (tmp_path / "again").exists()


def test_ballooning_check_runs_before_a_missing_agnimhd_stops_the_command(tmp_path, monkeypatch):
    """The infinite-n check needs no AGNI: it writes its output, then the missing dependency is named."""
    from vmex.core import ballooning_run

    ran = []
    missing = ImportError("vmex --stability needs agnimhd")
    monkeypatch.setattr(agni, "require_agnimhd", lambda: (_ for _ in ()).throw(missing))
    monkeypatch.setattr(agni, "_equilibrium", lambda wout, reconverge, emit: (None, "state", "runtime"))
    monkeypatch.setattr(ballooning_run, "run_ballooning", lambda state, runtime, stem, **kw: ran.append((state, stem)))
    with pytest.raises(ImportError, match="agnimhd"):
        agni.run_stability(tmp_path / "wout_case.nc", tmp_path, emit=lambda *a: None)
    assert ran == [("state", f"{tmp_path / 'case'}_ballooning")]
    monkeypatch.setattr(agni, "_equilibrium", lambda *a: pytest.fail("solved although nothing could analyse it"))
    with pytest.raises(ImportError, match="agnimhd"):
        agni.run_stability(tmp_path / "wout_case.nc", tmp_path, ballooning="off", emit=lambda *a: None)


def _figure_grid(monkeypatch) -> dict:
    """Record the axes per subfigure row of every figure the command saves, keyed by file name."""
    import matplotlib.figure

    grids, save = {}, matplotlib.figure.Figure.savefig

    def record(fig, path, *args, **kwargs):
        grids[Path(path).name] = [len(sub.axes) for sub in fig.subfigs]
        return save(fig, path, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", record)
    return grids


def _solve(tmp_path, deck: Path, **overrides) -> Path:
    inp = dataclasses.replace(VmecInput.from_file(deck), **overrides)
    return vj.write_wout(tmp_path / f"wout_{deck.name.removeprefix('input.')}.nc",
                         vj.wout_from_result(inp, vj.solve_multigrid(inp, verbose=False)))


@needs_agni
@pytest.mark.full  # JIT-bound: over a minute on a hosted runner
def test_vacuum_stellarator_is_stable_in_every_family(tmp_path, monkeypatch, resolution=None):
    """A vacuum has no current or pressure, so ``delta W = int |Q|^2 >= 0``: no family may be unstable.

    The quick-start QH deck of ``vmex --test`` at the default resolution.
    """
    wout = _solve(tmp_path, Path(vj.__file__).parent / "resources" / "input.nfp4_QH_warm_start",
                  ns_array=np.asarray([16]), ftol_array=np.asarray([1e-12]))  # J = 0 holds at any ns
    grids = _figure_grid(monkeypatch)
    rows = agni.run_stability(wout, tmp_path, resolution=resolution, reconverge=False, emit=lambda *a: None)
    assert [row["label"] for row in rows] == ["family 0 (n = 0 + 4k)", "families 1 and 3 (n = ±1 + 4k)",
                                              "family 2 (n = 2 + 4k)"]
    assert all(abs(row["gamma2"]) < 1e-9 and row["result"].startswith("no instability") for row in rows)
    assert grids["nfp4_QH_warm_start_finite_n.png"] == [3, 3, 3]
    assert sorted(grids) == ["nfp4_QH_warm_start_ballooning.png", "nfp4_QH_warm_start_finite_n.png"]
    assert all((tmp_path / name).exists() for name in grids)


@pytest.fixture(scope="module")
def circular(tmp_path_factory) -> Path:
    """The zero-pressure circular tokamak, ``q`` from 1.11 to 4."""
    return _solve(tmp_path_factory.mktemp("circular"), DATA / "input.circular_tokamak")


@needs_agni
def test_force_balance_current_of_a_tokamak_is_curl_b(circular):
    """On an axisymmetric equilibrium ``div J = 0`` with ``J x B = grad p`` fixes ``J`` from the
    pressure and the current profile alone, so away from the axis and the edge it must agree
    with ``curl B / mu0`` of the solved equilibrium.
    """
    inp, state, runtime = agni._equilibrium(circular, False, print)
    nodes, _ = agni._basis((10, 6, 0)).nodes_and_diffmat(1, 0)
    curl, balanced = (jax.jit(agni.make_agni_map(runtime, nodes, inp=inp, force_balance=fb))((state, runtime))
                      for fb in (False, True))
    J0, J1 = (np.asarray(eq.J_sup_zeta).reshape(10, -1)[2:-2] for eq in (curl, balanced))
    np.testing.assert_allclose(J1, J0, rtol=0.02, atol=0.02 * np.abs(J0).max())


@needs_agni
@pytest.mark.full  # JIT-bound: over a minute on a hosted runner
def test_tokamak_continuum_mode_is_not_reported_unstable(tmp_path, circular):
    """Zero pressure, ``q > 1`` and a wall at the boundary: ideal theory says stable.  Its ``n = 1`` mode at
    ``q = 2`` falls as ``1 / n_rho^2`` (2.6e-4 at 16 shells, 1.1e-4 at 24), a continuum mode."""
    row, = agni.run_stability(circular, tmp_path, families=[1], resolution=(16, 6, 0), reconverge=False,
                              emit=lambda *a: None)
    assert row["gamma2"] == pytest.approx(2.6e-4, rel=0.1) and row["result"].endswith("(continuum)")


@needs_agni
@pytest.mark.full
def test_dshape_matches_agni_benchmark(tmp_path, capsys):
    """AGNI's DSHAPE case (``q(0) = 1.02``, ``input.DSHAPE_iota_axis_098``): ``gamma^2`` of ``n = 2, 3``
    against AGNI's converged values on a 96 x 96 Zernike grid, 2.7706e-4 and 2.7911e-4."""
    deck = tmp_path / "input.DSHAPE_iota_axis_098"
    deck.write_text((DATA / deck.name).read_text())
    assert main([str(deck), "--stability", "--stability-families", "2", "3"]) == 0
    out = capsys.readouterr().out
    gamma2 = [float(re.search(rf"^ n = {n}\s+(\S+)", out, re.M)[1]) for n in (2, 3)]
    assert gamma2 == pytest.approx([2.7706e-4, 2.7911e-4], rel=0.05)


def test_default_resolution_and_cli_help():
    """Stellarators default to (16, 8, 4), tokamaks keep (32, 12, 0), and CLI help matches."""
    from vmex.core.cli import build_parser

    assert agni.DEFAULT_RESOLUTION == {"stellarator": (16, 8, 4), "tokamak": (32, 12, 0)}
    help_text = " ".join(build_parser().format_help().split())
    assert "16 8 4 for stellarators, 32 12 0 for tokamaks" in help_text


@needs_agni
@pytest.mark.parametrize("nfp, shells, gb", [(4, 16, "0.863"), (10, 16, "0.863"), (4, 100, "33.7")])
def test_matrix_storage_before_assembly(tmp_path, monkeypatch, nfp, shells, gb):
    """Changing the number of families leaves the size of one matrix unchanged."""
    from types import SimpleNamespace

    inp = SimpleNamespace(nfp=nfp, ntor=4)
    monkeypatch.setattr(agni, "_equilibrium", lambda *a: (inp, None, None))

    def stop(*args, **kwargs):
        raise StopIteration

    monkeypatch.setattr(agni, "make_agni_map", stop)
    lines = []
    with pytest.raises(StopIteration):
        agni.run_stability("wout_case.nc", tmp_path, resolution=(shells, 8, 4), ballooning="off", emit=lines.append)
    assert any(f"complex128 matrix takes {gb} GB" in line for line in lines)
    assert any("WARNING" in line for line in lines) == (shells == 100)


def test_larger_space_hint():
    """After "no instability" the example is given only where it is larger than the basis used."""
    example = "for example --stability-resolution 16 8 4."
    hint = agni._larger_space_hint((10, 5, 4), False)
    assert hint.endswith(example) and "not a proof of stability" in hint
    for resolution, axisym in (((16, 8, 4), False), ((20, 5, 4), False), ((10, 8, 4), False), ((10, 5, 5), False),
                               ((32, 12, 0), True), ((10, 5, 0), True)):
        assert agni._larger_space_hint(resolution, axisym).endswith("a larger bandwidth than this one.")


@needs_agni
@pytest.mark.full
def test_finite_beta_qi_families(tmp_path):
    """NFP = 4 QI at twice its pressure (beta 5 %): all three families are unstable at the defaults."""
    wout = _solve(tmp_path, DATA / "input.nfp4_QI_finite_beta", pres_scale=2.0, ns_array=np.asarray([13, 25, 45]),
                  ftol_array=np.asarray([1e-10, 1e-11, 1e-12]), niter_array=np.asarray([5000, 10000, 40000]))
    rows = agni.run_stability(wout, tmp_path, reconverge=False, emit=lambda *a: None)
    gamma2 = [row["gamma2"] for row in rows]
    assert gamma2 == pytest.approx([8.924e-4, 2.018e-3, 8.419e-5], rel=0.02)
    assert [row["result"] for row in rows] == ["unstable", "unstable", "unstable"]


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
def test_force_balance_current_keeps_the_current_profile(deck):
    """``NCURR = 1``: the net current per surface taken from the deck's profile equals that of ``curl B``."""
    inp, state, runtime, nodes, _ = deck
    averages = [np.mean((np.asarray(eq.sqrtg) * np.asarray(eq.J_sup_zeta)).reshape(SHAPE[0], -1), axis=1)
                for eq in (jax.jit(agni.make_agni_map(runtime, nodes, inp=inp, force_balance=fb))((state, runtime))
                           for fb in (False, True))]
    np.testing.assert_allclose(averages[1][1:-2], averages[0][1:-2], rtol=0.015)  # curl B errs near the edge


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_current_contact_from_rounded_flux_ratio(dtype):
    """Multiplying both flux derivatives by the same scale preserves contact."""
    scale = 0.401
    root = dtype(7 * scale) / dtype(5 * scale)
    m, k = jnp.array([5, -5]), jnp.array([-7, 7])
    curl = jnp.arange(6.).reshape(3, 2) + 1

    @jax.jit
    def current(io):
        return agni._current_harmonics(io[:, None], m, k, True, 1., 1., curl)

    io = jnp.array([1.5, root, 1.5], dtype=dtype)
    np.testing.assert_array_equal(current(io), curl)
    away = io.at[1].add(128 * jnp.finfo(dtype).eps)
    np.testing.assert_allclose(current(away)[0], [-10., -10.])
    # With k = 0 a small nonzero transform is not a cancellation.
    tiny = jnp.full((3, 1), jnp.finfo(dtype).eps / 8, dtype=dtype)
    values = agni._current_harmonics(tiny, m, 0, True, 1., 1., curl)
    np.testing.assert_allclose(values * tiny, -1.)


@pytest.mark.parametrize("mode", [3, 4])
def test_current_harmonics_at_radial_contact(mode):
    """Check rounded and exactly representable rational transforms under JIT."""
    m = jnp.array([mode, -mode, 2, 7])
    k = jnp.array([4, -4, 4, 4])
    curl = jnp.arange(12.).reshape(3, 4) + 1
    root = -4 / mode

    def current(io):
        values = agni._current_harmonics(io[:, None], m, k, abs(m) <= 4, 1., 1., curl)
        return values.sum(), values

    evaluate = jax.jit(jax.value_and_grad(current, has_aux=True))
    for profile in ([-0.9, root, -0.9], [root, -0.9, -0.9], [-0.9, root, -1.5]):
        io = jnp.array(profile)
        (_, values), grad = evaluate(io)
        np.testing.assert_array_equal(values[:, :2], curl[:, :2])
        np.testing.assert_allclose(values[:, 2], -2 / (2 * io + 4))
        np.testing.assert_array_equal(values[:, 3], 0.)
        np.testing.assert_allclose(grad, 4 / (2 * io + 4) ** 2)
    io = jnp.array([-0.9, root + 1e-8, -0.9])
    np.testing.assert_allclose(current(io)[1][:, 0], -mode / (mode * io + 4))


@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize("straddles", [False, True])
def test_current_fourier_derivatives_on_fixed_resonance_branch(mode, straddles):
    """Move the current, Jacobian and pressure factor while retaining a rational shell."""
    m = np.fft.fftfreq(12, 1 / 12)[None, :, None]
    k = 4 * np.fft.fftfreq(8, 1 / 8)[None, None, :]
    represented = (np.abs(m) <= 4) & (np.abs(k) <= 4) & (m != 0)
    theta = 2 * jnp.pi * jnp.arange(12)[None, :, None] / 12
    phase = 2 * jnp.pi * jnp.arange(8)[None, None, :] / 8
    contact = jnp.sin(mode * theta + phase)
    regular = jnp.cos(2 * theta + phase)
    shell = jnp.array([1., 2., 3.])[:, None, None]

    def fields(t):
        # Move the middle shell only when its neighbours already straddle the rational.
        middle = -4 / mode + (t if straddles else 0.)
        outer = -1.5 if straddles else -.8
        io = jnp.stack([-.9 + t, middle, outer - t])[:, None, None]
        c = shell + t
        curl = (shell - t) * contact + regular
        jac = 2 + (.2 + t) * regular + .1 * contact
        return io, c, curl, jac

    def current(t):
        io, c, curl, jac = fields(t)
        spectrum = agni._current_harmonics(io, m, k, represented, c, jnp.fft.fft2(jac), jnp.fft.fft2(curl))
        return jnp.fft.ifft2(spectrum).real

    def check(t):
        result, tangent = jax.jvp(current, (t,), (jnp.ones_like(t),))
        _, pull = jax.vjp(current, t)
        return result, tangent, pull(shell * (contact + regular))[0]

    value, jvp, vjp = jax.jit(check)(0.)
    io, c, _, _ = fields(0.)
    expected = shell * contact - 2 * c * .2 * regular / (2 * io + 4)
    np.testing.assert_allclose(value, expected, atol=1e-12, rtol=1e-12)
    assert jnp.isfinite(vjp) and jnp.isfinite(jvp).all()
    np.testing.assert_allclose(vjp, jnp.sum(jvp * shell * (contact + regular)), rtol=1e-12)
    for h in (1e-5, 1e-6):
        fd = (current(h) - current(-h)) / (2 * h)
        np.testing.assert_allclose(jvp, fd, rtol=1e-8, atol=2e-9, equal_nan=False)


@needs_agni
def test_resonant_harmonics_keep_the_equilibrium_current(deck):
    """A harmonic with ``m iota + n`` changing sign inside the plasma keeps ``curl B``; the others are solved.

    Its force-balance Pfirsch-Schlueter amplitude would be ``1/(m iota + n)``, which a nested-surface
    equilibrium cannot carry (Newcomb 1959).  Here ``(m, n) = (6, 2)`` is resonant across the shells.
    """
    inp, state, runtime, nodes, _ = deck
    nodes = {**nodes, "theta": np.linspace(0, 2 * np.pi, 13, endpoint=False),
             "zeta": np.linspace(0, np.pi, 5, endpoint=False)}
    curl, balanced = (jax.jit(agni.make_agni_map(runtime, nodes, inp=inp, force_balance=fb))((state, runtime))
                      for fb in (False, True))
    F0, F1 = (np.fft.fft2((np.asarray(eq.sqrtg) * np.asarray(eq.J_sup_zeta)).reshape(SHAPE[0], 13, 5), axes=(1, 2))
              for eq in (curl, balanced))
    den = 6 * np.asarray(curl.iota).reshape(SHAPE[0], -1)[:, 0] + 2
    assert den.min() < 0 < den.max()
    np.testing.assert_allclose(F1[:, 6, 1], F0[:, 6, 1], rtol=1e-10)  # m = 6, n = 2 (k = 1 of nfp = 2)
    assert np.abs(F1[:, 2, 1] - F0[:, 2, 1]).max() > 1e-3 * np.abs(F0[:, 2, 1]).max()  # (2, 2) is solved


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
@pytest.mark.parametrize("shells", [True, False], ids=["shells", "no-shells"])
def test_top_mode_is_the_lowest_eigenpair_of_the_restricted_operator(deck, mapped, shells, monkeypatch):
    """``_top_mode`` against ``U^H A U`` written out from AGNI's own ``A`` and ``U`` and diagonalized by NumPy."""
    from agnimhd.assemble import matfree_operator, represented_basis

    eq, _ = mapped
    basis = agnimhd.Basis(*SHAPE, radial="lobatto", automorphism=AUTOMORPHISM, restrict=True)
    diffmat = basis.nodes_and_diffmat(eq.NFP, 1)[1]
    U = np.asarray(represented_basis(matfree_operator(eq, diffmat), diffmat))
    if not shells:  # without represented_shells, represented_basis writes U out
        monkeypatch.delattr(agnimhd.assemble, "represented_shells", raising=False)
        monkeypatch.setattr(agnimhd.assemble, "represented_basis", lambda op, diffmat: jnp.asarray(U))
    gamma2, v, residual, op = agni._top_mode(eq, basis, 1, False, lambda *a: None)
    A = np.asarray(jax.vmap(op["Ax"], out_axes=1)(jnp.eye(op["n_keep"], dtype=U.dtype)))
    lam, y = np.linalg.eigh(U.conj().T @ A @ U)
    assert gamma2 == pytest.approx(-lam[0], rel=1e-9, abs=1e-12) and residual < 1e-9 * np.abs(lam).max()
    assert abs(np.vdot(U @ y[:, 0], v)) == pytest.approx(1.0, rel=1e-8)  # the same unit eigenvector


def test_bracketed_root_converges_where_plain_newton_diverges():
    """``u + a sin(u - c) = t`` with ``a`` near 1: Newton from ``u = t`` leaves the bracket, the bracketed one does not."""
    a, c = 0.98, 0.3
    target = jnp.linspace(-np.pi, np.pi, 257)
    f = lambda u: (u + a * jnp.sin(u - c) - target, 1.0 + a * jnp.cos(u - c))  # noqa: E731
    u = agni._bracketed_root(f, target, jnp.full_like(target, a), 30)
    u = u - jnp.divide(*f(u))  # the live step make_agni_map takes after the bracketed iteration
    assert float(jnp.max(jnp.abs(f(u)[0]))) < 1e-13
    plain = jax.lax.fori_loop(0, 30, lambda _, u: u - jnp.divide(*f(u)), target)
    assert not float(jnp.max(jnp.abs(f(plain)[0]))) < 1e-6  # the defect the bracket removes


@pytest.mark.parametrize("iterations", [0, 1, 2, 5, 30])
def test_bracketed_root_keeps_an_exact_root(iterations):
    """``g = 0`` at the start narrows no side of the bracket, so the root stays put for any bound."""
    f = lambda u: (u + 0.5 * jnp.sin(u), 1.0 + 0.5 * jnp.cos(u))  # noqa: E731
    bound = jnp.asarray([0.5, 0.0, 2.0])
    u = agni._bracketed_root(f, jnp.zeros(3), bound, iterations)
    np.testing.assert_array_equal(np.asarray(u), np.zeros(3))


def test_pest_root_derivatives_are_implicit_near_a_fold():
    """``u + p sin(u - c) = t`` at ``p = 0.95``, where ``D = 1 + p cos(u - c)`` falls to 0.05.  After 3 bracketed
    steps the detached root is off by 2.4e-2 and the returned one by 1e-7; the first derivative in ``p`` is
    within 1e-4 of the implicit ``u_p = -sin/D``, where one live Newton step from the same point is off by
    0.11.  From a converged root the second derivative is ``u_pp = -(2 cos u_p - p sin u_p^2)/D``."""
    c, t, p = 0.3, jnp.linspace(-np.pi, np.pi, 129), 0.95
    g = lambda q, u: (u + q * jnp.sin(u - c) - t, 1.0 + q * jnp.cos(u - c))  # noqa: E731
    root = lambda q, n: agni._pest_root(g, q, t, lambda q: jnp.ones_like(t), n)  # noqa: E731
    exact = root(p, 80)
    D = 1.0 + p * jnp.cos(exact - c)
    u_p = -jnp.sin(exact - c) / D
    u_pp = -(2.0 * jnp.cos(exact - c) * u_p - p * jnp.sin(exact - c) * u_p**2) / D
    assert float(jnp.min(D)) < 0.06
    u, du = jax.jvp(lambda q: root(q, 3), (p,), (1.0,))
    assert 1e-9 < float(jnp.max(jnp.abs(u - exact))) < 1e-6
    assert float(jnp.max(jnp.abs(du - u_p))) < 1e-4
    second = jax.jacfwd(jax.jacrev(lambda q: root(q, 80)))(p)
    np.testing.assert_allclose(np.asarray(second), np.asarray(u_pp), rtol=1e-9, atol=1e-9)
    u0 = agni._bracketed_root(lambda u: g(p, u), t, jnp.ones_like(t), 3)
    old = jax.jvp(lambda q: u0 - jnp.divide(*g(q, u0)), (p,), (1.0,))[1]
    assert float(jnp.max(jnp.abs(old - u_p))) > 1e-2


def test_two_live_newton_steps_are_approximate_off_root():
    """``u^2 = p`` from a detached seed 1: two Newton steps give ``(1 + p)/4 + p/(1 + p)``, so at ``p = 4``
    value 2.05, first derivative 0.29 and second -0.016, against the root's 2, 0.25 and -0.03125."""
    def root(p):
        return agni._pest_root(lambda q, u: (u**2 - q, 2 * u), p, jnp.asarray(1.0), jnp.ones_like, 0)

    p = jnp.asarray(4.0)
    value, first = jax.jvp(root, (p,), (jnp.ones_like(p),))
    second = jax.jacfwd(jax.jacrev(root))(p)
    np.testing.assert_allclose([value, first, second], [2.05, 0.29, -0.016], rtol=1e-12, atol=1e-12)


def _plain_newton_root(f, target, bound, iterations):
    """The PEST root as solved before the bracket: Newton from ``u = target``."""
    return jax.lax.fori_loop(0, iterations, lambda _, u: u - jnp.divide(*f(u)), target + 0.0 * bound)


def _qa_at_pressure(factor):
    inp = dataclasses.replace(VmecInput.from_file(DECK), pres_scale=factor, ns_array=np.asarray([51]),
                              ftol_array=np.asarray([1e-12]), niter_array=np.asarray([10000]))
    return inp, vj.solve_multigrid(inp, verbose=False).state, prepare_runtime(inp, resolution_from_input(inp, ns=51))


_STABILITY_BASIS = dict(radial="lobatto", automorphism=dict(AUTOMORPHISM, eps=0.02), restrict=True)


@pytest.mark.parametrize(("a", "certified"), [(0.5, True), (0.9, True), (1.5, False)])
def test_chart_margin_is_a_lower_bound_and_detects_a_fold(a, certified):
    """``lambda = -a sin u``: ``D = 1 - a cos u`` has minimum ``1 - a``; ``a > 1`` folds the chart.

    On 16 nodes in ``u`` the Taylor slack is ``0.5 a (pi/16)^2``, so ``a = 0.9`` (true minimum 0.1) is
    certified at 0.0827, above the floor."""
    m, n = np.array([0.0, 1.0]), np.array([0.0, 0.0])
    margin = float(agni._chart_margin(jnp.zeros((1, 2)), jnp.asarray([[0.0, -a]]), m, n)[0])
    assert margin <= 1.0 - a
    assert margin == pytest.approx(1.0 - a - 0.5 * a * (np.pi / 16) ** 2, abs=1e-12)
    assert (margin > agni.CHART_FLOOR) == certified


@needs_agni
@pytest.mark.parametrize(("factor", "certified"), [(1.5, True), (2.0, False)])
def test_raised_pressure_of_the_qa_deck_is_mapped_or_refused(factor, certified, monkeypatch):
    """Plain Newton left PEST-root residuals of 7.5e10 (1.5x: a finite but wrong operator) and 2.8e23 (2x).

    At 1.5x the map converges (root 1e-15) on a certified chart (margin +0.086) and its implicit derivative
    matches central differences; at 2x the certified margin is -0.006, so it fails closed: NaN fields and a
    refusal in ``vmex --stability``.  The plain Newton path on the same states is the failure guarded against."""
    inp, state, runtime = _qa_at_pressure(factor)
    basis = agnimhd.Basis(10, 26, 24, mpol=5, ntor=4, **_STABILITY_BASIS)
    emap = agni.make_agni_map(runtime, basis.nodes_and_diffmat(2, 0)[0], inp=inp, force_balance=True)
    eq, extras = emap((state, runtime), extras=True)
    assert bool(extras["valid"]) == certified
    assert float(extras["chart_margin"]) == pytest.approx(0.0857 if certified else -0.0058, abs=5e-4)
    if certified:
        assert float(jnp.max(jnp.abs(extras["root_residual"]))) < 1e-12
        assert np.isfinite(agni._top_mode(eq, basis, 0, False, lambda *a: None)[0])

        def objective(pair):
            e = emap(pair)
            return jnp.sum(e.sqrtg * e.p) + jnp.sum(e.J_cross_grad_rho * e.B_dot_grad_grad_rho)

        grad_state = jax.grad(objective, allow_int=True)((state, runtime))[0]
        shifted = lambda t: (dataclasses.replace(state, Z_sin=state.Z_sin * (1.0 + t)), runtime)  # noqa: E731
        h = 1e-6
        fd = (float(objective(shifted(h))) - float(objective(shifted(-h)))) / (2.0 * h)
        assert float(jnp.vdot(grad_state.Z_sin, state.Z_sin)) == pytest.approx(fd, rel=1e-6)
        # Along lambda, which moves the PEST root.
        lam = lambda t: (dataclasses.replace(state, L_sin=state.L_sin * (1.0 + t)), runtime)  # noqa: E731
        fd_lam = (float(objective(lam(h))) - float(objective(lam(-h)))) / (2.0 * h)
        assert fd_lam != 0.0
        assert float(jnp.vdot(grad_state.L_sin, state.L_sin)) == pytest.approx(fd_lam, rel=1e-6)
    else:
        assert np.all(np.isnan(np.asarray(eq.sqrtg)))
        with pytest.raises(FloatingPointError):
            agni._checked(emap, (state, runtime))
    monkeypatch.setattr(agni, "_bracketed_root", _plain_newton_root)
    old = agni.make_agni_map(runtime, basis.nodes_and_diffmat(2, 0)[0], inp=inp, force_balance=True)
    old_residual = float(jnp.max(jnp.abs(old((state, runtime), extras=True)[1]["root_residual"])))
    assert np.isfinite(old_residual) and old_residual > 1e-9


@needs_agni
def test_a_folded_chart_is_refused_in_value_and_derivatives(deck, monkeypatch):
    """Negative control: lambda scaled until 1 + lambda_u < 0 somewhere.  The bracketed root still converges,
    so the map would be finite and wrong.  Its fields, ``a`` and ``psi_r``, and their JVP and gradient under
    jit, must all be NaN, and the CLI must refuse it."""
    inp, state, runtime, nodes, _ = deck
    folded = dataclasses.replace(state, L_sin=30.0 * state.L_sin, L_cos=30.0 * state.L_cos)
    emap = agni.make_agni_map(runtime, nodes, inp=inp)
    eq, extras = emap((folded, runtime), extras=True)
    assert float(extras["chart_margin"]) < 0.0 and not bool(extras["valid"])
    for name in ("sqrtg", "g_sup_rr", "J_cross_grad_rho", "psi_r", "psi_rr"):
        assert np.all(np.isnan(np.asarray(getattr(eq, name)))), name
    for name in ("B", "J", "e", "B_dot_grad_phi", "X"):
        assert np.all(np.isnan(np.asarray(extras[name]))), name
    assert np.all(np.isfinite(np.asarray(extras["root_residual"])))  # diagnostics stay readable
    assert np.isnan(float(eq.a))
    total = lambda s: jnp.sum(emap((s, runtime)).sqrtg) + emap((s, runtime)).a  # noqa: E731
    grad = jax.jit(jax.grad(total, allow_int=True))(folded)
    assert np.all(np.isnan(np.asarray(grad.Z_sin)))
    tangent = jax.tree.map(jnp.zeros_like, folded)
    tangent = dataclasses.replace(tangent, Z_sin=folded.Z_sin)
    assert np.isnan(float(jax.jit(lambda s, t: jax.jvp(total, (s,), (t,))[1])(folded, tangent)))
    with pytest.raises(FloatingPointError, match="unable to certify"):
        agni._checked(emap, (folded, runtime))
    # A valid map: the guard is exactly 1, so value and gradient equal the unguarded ones.
    valid_eq, valid_extras = emap((state, runtime), extras=True)
    assert bool(valid_extras["valid"])
    grad_valid = jax.jit(jax.grad(total, allow_int=True))(state)
    monkeypatch.setattr(agni, "CHART_FLOOR", -np.inf)
    monkeypatch.setattr(agni, "ROOT_TOLERANCE", np.inf)
    unguarded = agni.make_agni_map(runtime, nodes, inp=inp)
    assert np.all(np.isfinite(np.asarray(unguarded((folded, runtime)).sqrtg)))  # the patched thresholds are live
    total_unguarded = lambda s: jnp.sum(unguarded((s, runtime)).sqrtg) + unguarded((s, runtime)).a  # noqa: E731
    np.testing.assert_array_equal(np.asarray(valid_eq.sqrtg), np.asarray(unguarded((state, runtime)).sqrtg))
    np.testing.assert_array_equal(np.asarray(grad_valid.Z_sin),
                                  np.asarray(jax.jit(jax.grad(total_unguarded, allow_int=True))(state).Z_sin))


@pytest.mark.parametrize("scale", [0.08, 0.25])  # every case unfolded, every case folded
@pytest.mark.parametrize("seed", range(8))
def test_chart_margin_bounds_mixed_off_grid_modes(seed, scale):
    """Random lambda with mixed (m, n) harmonics, folded and not: the bound never exceeds min D on a fine grid."""
    rng = np.random.default_rng(seed)
    m = np.array([0, 1, 1, 2, 2, 3, 4], dtype=float)
    n = np.array([0, 0, 3, -2, 5, 1, -3], dtype=float)
    c, s = (rng.normal(scale=scale, size=(1, m.size)) / np.maximum(m, 1) for _ in range(2))
    margin = float(agni._chart_margin(jnp.asarray(c), jnp.asarray(s), m, n)[0])
    u, z = np.meshgrid(np.linspace(0, 2 * np.pi, 1024, endpoint=False), np.linspace(0, 2 * np.pi, 1024, endpoint=False),
                       indexing="ij")
    theta = m * u[..., None] - n * z[..., None]
    D = 1.0 + np.sum(m * (-c[0] * np.sin(theta) + s[0] * np.cos(theta)), axis=-1)
    assert margin <= D.min() + 1e-12


@needs_agni
def test_map_under_vmap_guards_each_state_and_has_implicit_second_derivatives(deck):
    """The actual map under ``jit`` and ``vmap``.  Batched over a valid and a folded state, the valid primal
    equals its unbatched map and the folded one is NaN.  Along a direction in ``lambda`` (``L_sin``), which
    moves the PEST root, the batched gradient is finite and nonzero for the valid state and NaN for the folded
    one, and a Hessian-vector product of the valid state matches central differences of the gradient."""
    inp, state, runtime, nodes, _ = deck
    emap = agni.make_agni_map(runtime, nodes, inp=inp)
    folded = dataclasses.replace(state, L_sin=30.0 * state.L_sin, L_cos=30.0 * state.L_cos)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), state, folded)
    sqrtg = np.asarray(jax.jit(jax.vmap(lambda s: emap((s, runtime)).sqrtg))(batch))
    assert np.all(np.isfinite(sqrtg[0])) and np.all(np.isnan(sqrtg[1]))
    np.testing.assert_allclose(sqrtg[0], np.asarray(emap((state, runtime)).sqrtg), rtol=1e-12)  # batched round-off 1.6e-13

    def objective(s, l_sin):
        e = emap((dataclasses.replace(s, L_sin=l_sin), runtime))
        return jnp.sum(e.sqrtg * e.p) + jnp.sum(e.J_cross_grad_rho * e.B_dot_grad_grad_rho)

    gradient = jax.grad(objective, argnums=1)
    batched = np.asarray(jax.jit(jax.vmap(gradient))(batch, batch.L_sin))
    assert np.all(np.isfinite(batched[0])) and np.abs(batched[0]).max() > 0.0
    # Folded: the coefficients that enter this map get NaN, and those that do not stay exactly 0, at the
    # same places as in the valid gradient.  This holds for this fixture only: a zero in a valid gradient can
    # also be a cancellation, and m = 0 sine modes with n != 0 can contribute in general.  Whether a map was
    # refused is decided by extras["valid"], not by the NaN pattern of a gradient.
    assert np.isnan(batched[1]).any() and np.all(np.isnan(batched[1]) | (batched[1] == 0.0))
    np.testing.assert_array_equal(batched[1] == 0.0, batched[0] == 0.0)
    direction = state.L_sin
    hvp = np.asarray(jax.jit(lambda ls: jax.jvp(lambda x: gradient(state, x), (ls,), (direction,))[1])(state.L_sin))
    h = 1e-5
    grad_jit = jax.jit(lambda ls: gradient(state, ls))
    fd = np.asarray((grad_jit(state.L_sin + h * direction) - grad_jit(state.L_sin - h * direction)) / (2.0 * h))
    assert np.all(np.isfinite(hvp)) and np.all(np.isfinite(fd)) and np.abs(fd).max() > 0.0
    np.testing.assert_allclose(hvp, fd, rtol=1e-5, atol=1e-7 * np.abs(fd).max())

    # A scalar scaling of lambda moves the PEST root itself; the node positions X depend on it.  The second
    # derivative, batched over two scalings, matches central differences of the batched gradient.
    x0 = emap((state, runtime), extras=True)[1]["X"]

    def misfit(scale):
        return jnp.sum((emap((dataclasses.replace(state, L_sin=scale * state.L_sin), runtime), extras=True)[1]["X"]
                        - x0) ** 2)

    first = jax.grad(misfit)
    scales = jnp.asarray([1.0, 1.0001])
    second = np.asarray(jax.jit(jax.vmap(lambda c: jax.jvp(first, (c,), (jnp.ones_like(c),))[1]))(scales))
    batched = jax.jit(jax.vmap(first))
    fd = np.asarray((batched(scales + h) - batched(scales - h)) / (2.0 * h))
    assert np.all(np.isfinite(second)) and np.all(np.isfinite(fd)) and fd[0] > 0.0
    np.testing.assert_allclose(second, fd, rtol=1e-5, atol=1e-12)


@needs_agni
def test_bracketed_root_reproduces_plain_newton_where_it_converged(deck, monkeypatch):
    """At the deck's own pressure plain Newton converged; the bracketed root gives the same map and gradient."""
    inp, state, runtime, nodes, _ = deck
    gradient = lambda m: jax.grad(lambda pair: jnp.sum(m(pair).sqrtg), allow_int=True)((state, runtime))[0].R_cos  # noqa: E731
    # Maps trace on first use, so the bracketed results are computed before the patch.
    emap = agni.make_agni_map(runtime, nodes, inp=inp)
    new_eq, g_new = emap((state, runtime)), gradient(emap)
    calls = []
    monkeypatch.setattr(agni, "_bracketed_root", lambda *a: calls.append(1) or _plain_newton_root(*a))
    old = agni.make_agni_map(runtime, nodes, inp=inp)
    old_eq, g_old = old((state, runtime)), gradient(old)
    assert calls  # the plain Newton path was traced
    for name in ("sqrtg", "J_cross_grad_rho", "B_dot_grad_grad_rho", "g_sup_rr"):
        np.testing.assert_allclose(np.asarray(getattr(new_eq, name)), np.asarray(getattr(old_eq, name)),
                                   rtol=1e-11, atol=1e-11 * float(jnp.max(jnp.abs(getattr(old_eq, name)))))
    np.testing.assert_allclose(np.asarray(g_new), np.asarray(g_old), rtol=1e-10, atol=1e-12)


@needs_agni
def test_growth_rate_gradient_matches_central_differences():
    """``d(gamma^2)`` through ``solve_implicit``, the AGNI map and ``agnimhd.growth_rate`` against re-solves.

    The unstable ``n = 1`` mode of the DSHAPE tokamak; ``RBC(0,1)`` and the pressure scale move together.
    Held fixed: the AGNI nodes and Fourier basis, hence the represented space of the physical trial vector.
    Each difference leg solves the equilibrium and the eigenvector again.
    """
    inp = dataclasses.replace(VmecInput.from_file(DATA / "input.DSHAPE_iota_axis_098"), ns_array=np.asarray([17]),
                              ftol_array=np.asarray([1e-14]), niter_array=np.asarray([20000]))
    cfg, p0 = implicit.make_config(inp), implicit.params_from_input(inp)
    nodes, diffmat = agni._basis((10, 4, 0)).nodes_and_diffmat(1, 0)
    emap = agni.make_agni_map(implicit.runtime_from_params(p0, cfg), nodes, inp=inp, force_balance=True)
    n1 = agnimhd.AssemblyConfig(axisym=True, n_mode_axisym=1)

    def gamma2(t):
        p = dataclasses.replace(p0, rbc=p0.rbc.at[0, 1].multiply(1.0 + t), pres_scale=p0.pres_scale * (1.0 + t))
        pair = implicit.solve_implicit(p, cfg), implicit.runtime_from_params(p, cfg)
        return agnimhd.growth_rate(pair, diffmat, n1, equilibrium_map=emap)

    value, gradient = jax.value_and_grad(gamma2)(0.0)
    h = 1e-3
    difference = (gamma2(h) - gamma2(-h)) / (2.0 * h)
    assert value > 1e-4  # a separate unstable mode, not the cluster near zero
    assert float(gradient) == pytest.approx(float(difference), rel=1e-5)  # measured h^2 truncation: 4.1e-6


@needs_agni
def test_top_mode_names_a_non_finite_operator(mapped):
    """A non-finite equilibrium gives an operator with no eigenvalues: a clear error, not an empty index."""
    eq, _ = mapped
    bad = eq.replace(sqrtg=eq.sqrtg.at[len(eq.sqrtg) // 2].set(jnp.nan))
    basis = agnimhd.Basis(*SHAPE, radial="lobatto", automorphism=AUTOMORPHISM, restrict=True)
    with pytest.raises(FloatingPointError, match="family 1: AGNI's operator has [0-9]+ non-finite entries"):
        agni._top_mode(bad, basis, 1, False, lambda *a: None)


@needs_agni
def test_density_weights_the_kinetic_energy_on_every_node(deck, mapped):
    """``density(s)`` reaches ``EquilibriumData.density`` on every node, rho-major, and changes nothing else."""
    inp, state, runtime, nodes, diffmat = deck
    profile = lambda s: 1.0 - 0.9 * s**5  # noqa: E731
    weighted = agni.make_agni_map(runtime, nodes, inp=inp, density=profile)((state, runtime))
    rho = np.asarray(nodes["rho"])
    np.testing.assert_allclose(np.asarray(weighted.density).reshape(SHAPE),
                               np.broadcast_to(profile(rho**2)[:, None, None], SHAPE), rtol=1e-15)
    eq, _ = mapped
    assert eq.density is None
    np.testing.assert_array_equal(np.asarray(weighted.sqrtg), np.asarray(eq.sqrtg))
    with pytest.raises(ValueError, match="finite and positive"):
        agni.make_agni_map(runtime, nodes, inp=inp, density=lambda s: 1.0 - s)


@needs_agni
@pytest.mark.full  # one ns = 51 finite-beta solve and three dense eigensolves
def test_density_rescales_an_isolated_unstable_mode():
    """The NFP 4 QI deck's family 0 is unstable.  gamma^2 = -min dW/K, so a uniform weight
    of 4 on the kinetic energy K divides gamma^2 by 4 and keeps the mode; a profile keeps it unstable."""
    inp = dataclasses.replace(VmecInput.from_file(DATA / "input.nfp4_QI_finite_beta"), ns_array=np.asarray([51]),
                              ftol_array=np.asarray([1e-12]), niter_array=np.asarray([10000]))
    state = vj.solve_multigrid(inp, verbose=False).state
    runtime = prepare_runtime(inp, resolution_from_input(inp, ns=51))
    basis = agni._basis(agni.DEFAULT_RESOLUTION["stellarator"])
    nodes = basis.nodes_and_diffmat(4, 0)[0]
    maps = {name: agni.make_agni_map(runtime, nodes, inp=inp, force_balance=True, density=density)
            for name, density in (("uniform", None), ("heavy", lambda s: np.full_like(s, 4.0)),
                                  ("profile", lambda s: 1.0 - 0.9 * s**5))}
    top = {name: agni._top_mode(m((state, runtime)), basis, 0, False, lambda *a: None) for name, m in maps.items()}
    gamma2 = {name: t[0] for name, t in top.items()}
    assert gamma2["uniform"] > 1e-4
    assert gamma2["heavy"] == pytest.approx(gamma2["uniform"] / 4.0, rel=1e-8)
    v_uniform, v_heavy = (np.asarray(top[name][1]) for name in ("uniform", "heavy"))
    overlap = abs(np.vdot(v_uniform, v_heavy)) / (np.linalg.norm(v_uniform) * np.linalg.norm(v_heavy))
    assert overlap == pytest.approx(1.0, abs=1e-8)
    assert gamma2["profile"] > 1e-4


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
