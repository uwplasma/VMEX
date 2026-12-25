"""End-to-end tests for the new-core ``vmec`` CLI (``vmex.core.cli``):
``vmec input.solovev`` writes a readable wout with ``wb`` at golden parity
(1e-8); stdout structure matches the golden ``xvmec2000`` capture at print
precision; ``--plot``/``--booz`` smoke; JSON input solves to the same
``wb``; ``--test`` smoke; and zero-crash exit codes (unreadable input ->
``ier_flag = 5`` with the werror INPUT message; NITER exhaustion ->
``ier_flag = 2`` with the WOUT written — fileout.f semantics).
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

from vmex.core import cli
from vmex.core.errors import INPUT_ERROR_FLAG, MORE_ITER_FLAG, WERROR_MESSAGES
from vmex.core.input import VmecInput
from vmex.core.wout import read_wout

from tests.conftest import resolve_golden_dir, run_cli

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
SOLOVEV_DECK = DATA_DIR / "input.solovev"
GOLDEN_DIR = resolve_golden_dir()

_ITER_ROW = re.compile(r"^\d\.\d{2}E[+-]\d{2}$")


def _iteration_rows(text: str) -> list[tuple[int, list[float]]]:
    """Parse VMEC2000 screen-format iteration rows from console output."""
    rows = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) >= 6 and tokens[0].isdigit() and _ITER_ROW.match(tokens[1]):
            rows.append((int(tokens[0]), [float(tok) for tok in tokens[1:]]))
    return rows


def _line_containing(text: str, pattern: str) -> str | None:
    return next((ln for ln in text.splitlines() if pattern in ln), None)


@pytest.fixture(scope="module")
def solovev_cli(tmp_path_factory) -> tuple[int, str, Path]:
    """One CLI solve of the solovev deck, shared by the checks below."""
    outdir = tmp_path_factory.mktemp("solovev_cli")
    rc, stdout = run_cli([str(SOLOVEV_DECK), "--outdir", str(outdir)])
    return rc, stdout, outdir / "wout_solovev.nc"


# ---------------------------------------------------------------------------
# solve -> wout
# ---------------------------------------------------------------------------


def test_solovev_run_writes_readable_wout(solovev_cli):
    rc, _, wout_path = solovev_cli
    assert rc == 0
    assert wout_path.exists()
    wout = read_wout(wout_path)
    assert int(wout.ns) == 11
    assert int(wout.mnmax) == 6
    assert int(wout.nfp) == 1
    assert int(wout.ier_flag) == 0
    assert np.isfinite(np.asarray(wout.rmnc)).all()


@pytest.mark.skipif(GOLDEN_DIR is None, reason="golden VMEC2000 fixtures unavailable")
def test_solovev_wb_matches_golden(solovev_cli):
    _, _, wout_path = solovev_cli
    wout = read_wout(wout_path)
    with netCDF4.Dataset(str(GOLDEN_DIR / "solovev" / "wout_solovev.nc")) as gd:
        wb_gold = float(gd["wb"][()])
    assert abs(float(wout.wb) / wb_gold - 1.0) < 1e-8


# ---------------------------------------------------------------------------
# stdout structure vs the golden xvmec2000 capture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(GOLDEN_DIR is None, reason="golden VMEC2000 fixtures unavailable")
def test_solovev_stdout_structure_matches_golden(solovev_cli):
    _, stdout, _ = solovev_cli
    golden = (GOLDEN_DIR / "solovev" / "stdout.txt").read_text()

    for pattern in (
        "- - - -",
        "SEQ =",
        "PROCESSING INPUT.solovev",
        "THIS IS",
        "NS = ",
        "EXECUTION TERMINATED NORMALLY",
        "FILE : solovev",
        "NUMBER OF JACOBIAN RESETS",
        "TOTAL COMPUTATIONAL TIME",
    ):
        assert _line_containing(stdout, pattern) is not None, f"missing banner: {pattern!r}"
        assert _line_containing(golden, pattern) is not None

    # NS-stage banner and iteration header are byte-identical to VMEC2000.
    assert _line_containing(stdout, "NS = ") == _line_containing(golden, "NS = ")
    header = _line_containing(golden, "ITER    FSQR")
    assert _line_containing(stdout, "ITER    FSQR") == header

    ours, gold = _iteration_rows(stdout), _iteration_rows(golden)
    assert ours and gold
    # First iteration row: same column count, values equal at print precision.
    assert ours[0][0] == gold[0][0] == 1
    assert len(ours[0][1]) == len(gold[0][1])
    np.testing.assert_allclose(ours[0][1], gold[0][1], rtol=5e-2)
    # Final row: same column count, iteration count near golden (215 +- 20%),
    # residual columns at/below the printed golden values' magnitude.
    assert len(ours[-1][1]) == len(gold[-1][1])
    assert 0.8 * gold[-1][0] <= ours[-1][0] <= 1.2 * gold[-1][0]
    for k in range(3):  # FSQR, FSQZ, FSQL all converged below ftol
        assert ours[-1][1][k] <= 1.1e-14
    np.testing.assert_allclose(ours[-1][1][-1], gold[-1][1][-1], rtol=1e-3)  # WMHD


def test_summary_reports_iota_and_modb(solovev_cli):
    """The equilibrium summary carries the iota and |B| axis/edge lines."""
    _, stdout, _ = solovev_cli
    for pattern in (
        " Iota on Axis          = ",
        " Iota at Edge          = ",
        " |B| on Axis (b0)      = ",
        " <|B|> at Edge (half)  = ",
    ):
        line = _line_containing(stdout, pattern)
        assert line is not None, f"missing summary line: {pattern!r}"
        assert np.isfinite(float(line.split("=")[1].split("[")[0]))
    # iota can be legitimately tiny (near-axisymmetric decks: ~1e-10), so the
    # summary prints it in E-notation; fixed-point %f would show -0.000000.
    for pattern in (" Iota on Axis ", " Iota at Edge "):
        value_text = _line_containing(stdout, pattern).split("=")[1].strip()
        assert "E" in value_text, f"iota not in E-notation: {value_text!r}"


def test_stdout_has_no_consecutive_blank_lines(solovev_cli):
    """At most one blank line between blocks anywhere in the CLI output."""
    _, stdout, _ = solovev_cli
    assert "\n\n\n" not in stdout


def test_no_stale_preconditioned_legend(solovev_cli):
    """The screen path never prints lowercase preconditioned rows, so the
    legend must not announce them (threed1-file-only, printout.f FORMAT 40)."""
    _, stdout, _ = solovev_cli
    assert "Preconditioned" not in stdout
    assert _line_containing(stdout, "FSQR, FSQZ = Normalized") is not None


# ---------------------------------------------------------------------------
# --plot / --booz on the produced wout
# ---------------------------------------------------------------------------


def test_plot_wout_smoke(solovev_cli, tmp_path):
    _, _, wout_path = solovev_cli
    rc, _ = run_cli(["--plot", str(wout_path), "--outdir", str(tmp_path), "--quiet"])
    assert rc == 0
    pngs = sorted(p.name for p in tmp_path.glob("*.png"))
    assert pngs == [
        "solovev_boundary3d.png", "solovev_modB.png", "solovev_stability.png",
        "solovev_summary.png", "solovev_surfaces.png",
    ]
    assert not list(tmp_path.glob("boozmn_*.nc"))  # in-process Boozer panels need no --booz


def test_booz_and_plot_boozmn_smoke(solovev_cli, tmp_path):
    _, _, wout_path = solovev_cli
    rc, _ = run_cli(
        [
            str(wout_path), "--booz", "--mbooz", "8", "--nbooz", "8",
            "--booz-surfaces", "0.5", "--outdir", str(tmp_path), "--quiet",
        ]
    )
    assert rc == 0
    boozmn = tmp_path / "boozmn_solovev.nc"
    assert boozmn.exists()
    rc, _ = run_cli(["--plot", str(boozmn), "--outdir", str(tmp_path), "--quiet"])
    assert rc == 0
    assert (tmp_path / "boozmn_solovev_modB.png").exists()


def test_neoclassical_calls_dkx_with_the_preset(solovev_cli, tmp_path, monkeypatch):
    """``--neoclassical`` hands the wout, profiles and Redl curve to DKX; an outdated DKX is named."""
    import sys
    import types

    _, _, wout_path = solovev_cli
    profiles = tmp_path / "profiles.json"
    profiles.write_text('{"ne_coeffs": [1e20, -1e20], "Te_coeffs": [2e3, -2e3], "Ti_coeffs": [2e3, -2e3]}')
    argv = [str(wout_path), "--neoclassical", "--nc-preset", "quick", "--nc-profiles", str(profiles),
            "--nc-er", "-5", "--outdir", str(tmp_path), "--quiet"]
    from vmex import _compat

    found = {"dkx": "0.1"}  # below the floor: the upgrade command, not a TypeError
    real_version = _compat.importlib_metadata.version
    monkeypatch.setattr(_compat.importlib_metadata, "version",
                        lambda name: found[name] if name in found else real_version(name))
    rc, stdout = run_cli(argv)
    assert rc != 0 and f'needs dkx>={_compat.floor("dkx")} (found 0.1); run: pip install -U "dkx>=' in stdout
    found["dkx"] = _compat.floor("dkx")
    calls = []

    def run_representative(path, *, out_path, quick, full, emit, er=None, profiles=None, redl_jdotb=None):
        calls.append((path, out_path, quick, er, profiles, redl_jdotb))
        return out_path

    fake = types.ModuleType("dkx.representative")
    fake.run_representative = run_representative
    monkeypatch.setitem(sys.modules, "dkx", types.ModuleType("dkx"))
    monkeypatch.setitem(sys.modules, "dkx.representative", fake)
    assert run_cli(argv)[0] == 0
    path, out, quick, er, kinetic, (s, jdotb) = calls.pop()
    assert (path, out, quick, er) == (wout_path, tmp_path / "solovev_neoclassical.png", True, -5.0)
    assert float(kinetic.ne_coeffs[0]) == 1e20 and s.shape == jdotb.shape and np.all(np.isfinite(jdotb))
    rc, stdout = run_cli([str(SOLOVEV_DECK), *argv[1:-1]])  # solve first, not quiet
    assert rc == 0 and "Wrote neoclassical figure" in stdout
    ((path, _, quick, _, kinetic, _),) = calls
    assert path == tmp_path / "wout_solovev.nc" and quick and kinetic is not None
    (tmp_path / "boozmn_solovev.nc").touch()
    with pytest.raises(SystemExit):
        run_cli([str(tmp_path / "boozmn_solovev.nc"), "--neoclassical"])


@pytest.mark.parametrize("argv, message", [
    (["input.x", "--neoclasical"], "unrecognized arguments: --neoclasical (did you mean --neoclassical?)"),
    (["input.x", "--nc-er", "1"], "--nc-er applies only with --neoclassical"),
    (["input.x", "--collisional"], "--collisional applies only with --trace"),
    (["input.x", "--ftol", "-1"], "argument --ftol: must be at least zero, got -1"),
    (["input.x", "--max-iter", "0"], "argument --max-iter: must be greater than zero, got 0"),
])
def test_cli_usage_errors_name_the_fix(argv, message, capsys):
    """Command-line mistakes stop before any work with exit 5; 2 stays "more iterations required"."""
    with pytest.raises(SystemExit) as caught:
        cli.main(argv)
    assert caught.value.code == INPUT_ERROR_FLAG and message in capsys.readouterr().err
    with pytest.raises(SystemExit) as caught:
        cli.main(["--help"])
    assert caught.value.code == 0


def test_cli_reports_a_missing_accelerator_and_an_unreadable_file(tmp_path, monkeypatch):
    """An absent GPU and a non-netCDF wout give a message and exit code 5, not a traceback."""
    (tmp_path / "wout_x.nc").write_text("not netCDF")
    rc, stdout = run_cli([str(tmp_path / "wout_x.nc"), "--plot"])
    assert rc == INPUT_ERROR_FLAG and "CANNOT READ OR WRITE A FILE" in stdout and "OSError: " in stdout
    monkeypatch.setattr(jax, "local_devices", lambda backend: (_ for _ in ()).throw(RuntimeError(backend)))
    rc, stdout = run_cli([str(SOLOVEV_DECK), "--device", "cuda"])
    assert rc == INPUT_ERROR_FLAG and "NO CUDA DEVICE" in stdout and "--device auto" in stdout


def test_cli_checks_flag_packages_first_and_shows_other_import_errors(monkeypatch):
    """A missing package for a flag stops before the solve; a broken import keeps its traceback."""
    from vmex import _compat

    monkeypatch.setattr(_compat, "_module_version", lambda name: None)
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: (_ for _ in ()).throw(
        _compat.importlib_metadata.PackageNotFoundError(name)))
    rc, stdout = run_cli([str(SOLOVEV_DECK), "--neoclassical"])
    assert rc == INPUT_ERROR_FLAG and 'pip install "dkx>=' in stdout and "WOUT" not in stdout
    monkeypatch.undo()
    monkeypatch.setattr(cli, "_dispatch", lambda *a, **k: (_ for _ in ()).throw(ImportError("symbol not found")))
    with pytest.raises(ImportError, match="symbol not found"):
        run_cli([str(SOLOVEV_DECK)])
    monkeypatch.setattr(cli, "_dispatch", lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError()))
    monkeypatch.setattr(cli.os, "dup2", lambda *a: None)
    assert cli.main([str(SOLOVEV_DECK)]) == 141


# ---------------------------------------------------------------------------
# C++ VMEC-style JSON input
# ---------------------------------------------------------------------------


def test_json_input_solves_to_same_wb(solovev_cli, tmp_path):
    _, _, wout_path = solovev_cli
    json_deck = VmecInput.from_file(SOLOVEV_DECK).to_json(tmp_path / "solovev.json")
    rc, _ = run_cli([str(json_deck), "--outdir", str(tmp_path), "--quiet"])
    assert rc == 0
    wb_json = float(read_wout(tmp_path / "wout_solovev.nc").wb)
    wb_indata = float(read_wout(wout_path).wb)
    assert abs(wb_json / wb_indata - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# --test bundled smoke (reduced tolerance for CI speed)
# ---------------------------------------------------------------------------


def test_bundled_test_smoke(tmp_path):
    rc, _ = run_cli(["--test", "--outdir", str(tmp_path), "--ftol", "1e-8", "--quiet"])
    assert rc == 0
    wout = read_wout(tmp_path / "wout_nfp4_QH_warm_start.nc")
    assert int(wout.ns) == 35
    figures = sorted(p.name for p in (tmp_path / "figures").glob("*.png"))
    # boundary3d, modB, stability, summary, surfaces
    assert len(figures) == 5, figures
    assert any("stability" in f for f in figures), figures


# ---------------------------------------------------------------------------
# zero-crash exit codes
# ---------------------------------------------------------------------------


def test_unreadable_input_exits_with_input_error(tmp_path):
    bad = tmp_path / "input.bad"
    bad.write_text("this is not a namelist\n")
    rc, stdout = run_cli([str(bad)])
    assert rc == INPUT_ERROR_FLAG
    assert WERROR_MESSAGES[INPUT_ERROR_FLAG] in stdout


def test_missing_input_exits_with_input_error(tmp_path):
    rc, stdout = run_cli([str(tmp_path / "input.does_not_exist")])
    assert rc == INPUT_ERROR_FLAG
    assert WERROR_MESSAGES[INPUT_ERROR_FLAG] in stdout


def test_iteration_exhaustion_writes_wout_without_lfull3d1out(tmp_path):
    """VMEC2000 reaches fileout on NITER exhaustion whatever LFULL3D1OUT is.

    ``vmec.f`` zeroes ``ictrl(2)`` before the output re-entry and
    ``fileout.f`` sets ``lwrite = lterm .or. ier_flag == more_iter_flag``,
    so ``wrout`` runs.  Discarding the state would throw away a solve that
    is often within a small factor of its tolerance; the non-zero exit code
    and ``wout.ier_flag`` carry the non-convergence instead.
    """
    rc, stdout = run_cli(
        [str(SOLOVEV_DECK), "--outdir", str(tmp_path), "--max-iter", "20"]
    )
    assert rc == MORE_ITER_FLAG
    assert WERROR_MESSAGES[MORE_ITER_FLAG] in stdout
    assert "Wrote WOUT file:" in stdout
    wout = read_wout(tmp_path / "wout_solovev.nc")
    assert int(wout.ier_flag) == MORE_ITER_FLAG


def test_lfull3d1out_writes_wout_on_iteration_exhaustion(tmp_path):
    """LFULL3D1OUT=T forces VMEC2000's full-output path for ier=2."""
    inp = dataclasses.replace(
        VmecInput.from_file(SOLOVEV_DECK),
        lfull3d1out=True,
    )
    deck = inp.to_indata(tmp_path / "input.lfull3d1out")
    rc, stdout = run_cli(
        [str(deck), "--outdir", str(tmp_path), "--max-iter", "20"]
    )
    assert rc == MORE_ITER_FLAG
    for pattern in (
        "Aspect Ratio", "Volume Average B", "Iota on Axis", "Iota at Edge",
        "|B| on Axis (b0)", "<|B|> at Edge (half)", "MHD Energy (wb + wp)",
        "NUMBER OF JACOBIAN RESETS", "TOTAL COMPUTATIONAL TIME",
        "Wrote WOUT file:", "HINT : increase NITER or loosen FTOL",
    ):
        assert _line_containing(stdout, pattern) is not None, pattern
    wout = read_wout(tmp_path / "wout_lfull3d1out.nc")
    assert int(wout.ier_flag) == MORE_ITER_FLAG


def test_iteration_exhaustion_quiet_still_writes_wout(tmp_path):
    rc, stdout = run_cli(
        [str(SOLOVEV_DECK), "--outdir", str(tmp_path), "--max-iter", "20", "--quiet"]
    )
    assert rc == MORE_ITER_FLAG
    # Typed termination messages remain visible even under --quiet.
    assert WERROR_MESSAGES[MORE_ITER_FLAG] in stdout
    assert (tmp_path / "wout_solovev.nc").exists()


def test_lforbal_iteration_exhaustion_writes_wout(tmp_path):
    """LFORBAL=T is solved, not ignored, and keeps VMEC's NITER WOUT policy."""
    inp = dataclasses.replace(
        VmecInput.from_file(SOLOVEV_DECK),
        lforbal=True,
        lfull3d1out=True,
        lmove_axis=False,
        nstep=1,
        niter_array=np.asarray([3]),
        ftol_array=np.asarray([1.0e-30]),
    )
    deck = inp.to_indata(tmp_path / "input.lforbal")
    rc, stdout = run_cli([str(deck), "--outdir", str(tmp_path)])
    assert rc == MORE_ITER_FLAG
    rows = _iteration_rows(stdout)
    assert [row[1][:3] for row in rows] == [
        [8.33e-2, 4.94e-4, 3.21e-2],
        [6.82e-3, 1.41e-3, 4.37e-3],
        [1.52e-2, 9.15e-4, 6.98e-3],
    ]
    wout_path = tmp_path / "wout_lforbal.nc"
    assert wout_path.exists()
    wout = read_wout(wout_path)
    assert int(wout.ier_flag) == MORE_ITER_FLAG
    assert bool(wout.lmove_axis) is False


def test_hold_m1_flag_keeps_the_constrained_coordinate(tmp_path, monkeypatch, capsys):
    """Held, ``(Rss - Zcs)/2`` of the wout is the guess, ``sqrt(s)`` times its edge value; released, it is not."""
    deck = VmecInput.from_file(DATA_DIR / "input.li383_low_res").change_resolution(mpol=4, ntor=2, ntheta=0, nzeta=0)
    path = dataclasses.replace(deck, ns_array=np.array([13]), ftol_array=np.array([1e-9]),
                               niter_array=np.array([2000])).to_indata(tmp_path / "input.small")
    departure = {}
    for flags in ((), ("--hold-m1",)):
        outdir = tmp_path / f"run{len(flags)}"
        assert run_cli([str(path), "--quiet", "--outdir", str(outdir), *flags])[0] == 0
        w = read_wout(outdir / "wout_small.nc")
        column = {(int(m), int(n) // int(w.nfp)): k for k, (m, n) in enumerate(zip(w.xm, w.xn))}
        r, z = np.asarray(w.rmnc), np.asarray(w.zmns)
        c = np.stack([(r[:, column[1, n]] - r[:, column[1, -n]] - z[:, column[1, -n]] + z[:, column[1, n]]) / 2
                      for n in (1, 2)])
        departure[flags] = np.abs(c - np.sqrt(np.linspace(0, 1, int(w.ns))) * c[:, -1:]).max()
    assert departure["--hold-m1",] < 1e-13 < 1e-6 < departure[()]

    monkeypatch.setattr(cli, "_free_boundary_plan", lambda *a, **k: cli._FreeBoundaryPlan(solver_kwargs={}))
    rc, text = run_cli([str(path), "--quiet", "--hold-m1"])
    assert rc != 0 and "--hold-m1 requires a fixed-boundary input" in text + capsys.readouterr().err


def test_polish_cli_flags_override_file_directives():
    """--polish/--polish-fail beat !@VMEX directives; untouched fields stay file."""
    from vmex.core.run_options import parse_indata_run_options

    file_options = parse_indata_run_options(
        "!@VMEX POLISH = AUTO\n!@VMEX POLISH_FAIL = WARN\n&INDATA\n/\n")
    options, sources = cli._resolve_polish_cli(cli.build_parser().parse_args(["input.x"]), file_options)
    assert options.polish == "auto" and sources["polish"] == "file"
    assert options.polish_fail == "warn" and sources["polish_fail"] == "file"
    args = cli.build_parser().parse_args(["input.x", "--polish", "--polish-fail", "error"])
    options, sources = cli._resolve_polish_cli(args, file_options)
    assert options.polish is True and sources["polish"] == "cli"
    assert options.polish_fail == "error" and sources["polish_fail"] == "cli"


def test_error_text_carries_the_hint_once(capsys):
    """A library traceback shows the remedy; the CLI prints message and hint once each."""
    from vmex.core.errors import VmecInputError

    err = VmecInputError("NO GPU DEVICE", hint="install a JAX build for the accelerator")
    assert str(err) == "NO GPU DEVICE\nHINT: install a JAX build for the accelerator"
    assert str(VmecInputError("BAD")) == "BAD"
    import jax

    if jax.default_backend() == "cpu":
        assert cli.main(["--device", "gpu", "missing.input"]) == 5
        assert capsys.readouterr().out.count("HINT") == 1
