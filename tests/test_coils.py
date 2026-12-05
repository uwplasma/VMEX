"""``vmex --coils``: option parsing, defaults, outputs and the optional-dependency error."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

from vmex import _compat
from vmex.core import cli
from vmex.core.coils import default_targets

def _has_coil_separation() -> bool:
    if importlib.util.find_spec("essos") is None:
        return False
    import essos.objective_functions as objective_functions

    return hasattr(objective_functions, "coil_separation") and hasattr(objective_functions, "optimize_coils_for_wout")


needs_essos = pytest.mark.skipif(not _has_coil_separation(),
                                 reason="needs ESSOS with optimize_coils_for_wout and exact coil separation")

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
QA_DECK = DATA_DIR / "input.LandremanPaul2021_QA_lowres"


def _parse(*argv):
    parser = cli.build_parser()
    args = parser.parse_args(argv)
    cli._normalize_coils(args, parser)
    return args


@pytest.fixture(scope="module")
def qa_wout(tmp_path_factory) -> Path:
    """The Landreman-Paul QA deck on a coarse radial ladder: one quiet CLI solve shared by the tests below."""
    outdir = tmp_path_factory.mktemp("coils_wout")
    deck = outdir / "input.qa"
    text = QA_DECK.read_text()
    text = re.sub(r"(?im)^\s*NS_ARRAY\s*=.*$", "  NS_ARRAY = 9 17", text)
    text = re.sub(r"(?im)^\s*FTOL_ARRAY\s*=.*$", "  FTOL_ARRAY = 1e-9 1e-10", text)
    deck.write_text(text)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(deck), "--outdir", str(outdir), "--quiet"])
    assert rc == 0, buffer.getvalue()
    return outdir / "wout_qa.nc"


# -- option parsing ---------------------------------------------------------------


def test_bare_coils_optimizes_and_a_path_keeps_the_free_boundary_meaning():
    bare = _parse("wout_x.nc", "--coils")
    assert bare.optimize_coils and bare.coils is None and bare.input == "wout_x.nc"
    path = _parse("input.case", "--coils", "coils.json")
    assert not path.optimize_coils and path.coils == "coils.json" and path.input == "input.case"
    # the wout may follow the flag, as with --plot
    leading = _parse("--coils", "wout_x.nc")
    assert leading.optimize_coils and leading.coils is None and leading.input == "wout_x.nc"


def test_coil_options_default_to_none_so_the_scaled_defaults_apply():
    args = _parse("wout_x.nc", "--coils")
    assert all(getattr(args, name) is None for name in cli._COIL_OPTIONS)
    args = _parse("wout_x.nc", "--coils", "--coils-count", "3", "--coils-order", "4", "--coils-max-evaluations", "50",
                  "--coils-max-length", "9", "--coils-max-curvature", "2", "--coils-min-distance", "0.2",
                  "--coils-min-surface-distance", "0.4")
    assert (args.coils_count, args.coils_order, args.coils_max_evaluations) == (3, 4, 50)
    assert (args.coils_max_length, args.coils_max_curvature) == (9.0, 2.0)
    assert (args.coils_min_distance, args.coils_min_surface_distance) == (0.2, 0.4)


@pytest.mark.parametrize("argv", [
    ("wout_x.nc", "--coils-count", "3"),
    ("wout_x.nc", "--coils", "coils.json", "--coils-order", "3"),
    ("wout_x.nc", "--coils", "coils.json"),
])
def test_bad_coil_options_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        _parse(*argv)
    assert exc.value.code == 2
    assert "--coils" in capsys.readouterr().err


def test_scale_composes_with_coils_on_a_wout_only(tmp_path, monkeypatch, capsys):
    """``--scale --coils`` scales to ARIES-CS size first and optimizes the coils of the scaled wout."""
    seen = {}
    monkeypatch.setattr(cli, "_scale_file", lambda args, path, outdir, emit: seen.setdefault("scaled", path) and 0)
    monkeypatch.setattr(cli, "_run_coils", lambda path, *a, **k: seen.setdefault("coils", path))
    wout = tmp_path / "wout_x.nc"
    wout.write_bytes(b"")
    assert cli.main([str(wout), "--scale", "--coils"]) == 0
    assert seen == {"scaled": wout.resolve(), "coils": tmp_path.resolve() / "wout_x_scaled.nc"}
    deck = tmp_path / "input.x"
    deck.write_text("&INDATA\n/\n")
    with pytest.raises(SystemExit):
        cli.main([str(deck), "--scale", "--coils"])
    assert "--scale with --coils needs a wout_*.nc input" in capsys.readouterr().err


# -- defaults ------------------------------------------------------------------------


def test_defaults_scale_with_the_major_radius_of_the_boundary():
    wout = SimpleNamespace(rmnc=np.array([[9.0, 1.0], [6.0, 1.0]]))
    t = default_targets(wout)
    R = 6.0
    assert t == pytest.approx({
        "major_radius_m": R, "minor_radius_m": R / 2, "max_length_m": 1.5 * np.pi * R,
        "max_curvature_per_m": 5 / R, "min_coil_distance_m": R / 10, "min_surface_distance_m": 0.3 * R})
    with pytest.raises(ValueError, match="major radius"):
        default_targets(SimpleNamespace(rmnc=np.zeros((2, 2))))


@needs_essos
def test_defaults_from_a_small_wout(qa_wout):
    from vmex.core.wout import read_wout

    wout = read_wout(qa_wout)
    t = default_targets(wout)
    assert t["major_radius_m"] == pytest.approx(float(wout.rmnc[-1, 0]))
    assert t["major_radius_m"] == pytest.approx(1.0)  # the QA deck is normalized to R = 1 m
    assert t["min_surface_distance_m"] == pytest.approx(0.3 * t["major_radius_m"])


def test_a_chosen_cpu_device_count_is_left_alone(monkeypatch):
    from vmex.core.coils import _one_host_device

    with monkeypatch.context() as chosen:
        chosen.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=3")
        updates = []
        chosen.setattr(jax.config, "update", lambda *a: updates.append(a))
        _one_host_device()
        assert updates == []
    _one_host_device()  # the backend is running: the request is refused and ignored
    assert jax.device_count() >= 1


def test_nonpositive_counts_are_rejected_before_any_work():
    from vmex.core.coils import optimize_coils

    for kwargs in ({"coils_per_half_period": 0}, {"order": 0}, {"max_evaluations": 0}):
        with pytest.raises(ValueError, match="must be positive"):
            optimize_coils("wout_missing.nc", **kwargs)


@needs_essos
def test_asymmetric_equilibria_and_bad_thresholds_are_input_errors(qa_wout):
    from dataclasses import replace

    from vmex.core.coils import optimize_coils
    from vmex.core.wout import read_wout

    wout = read_wout(qa_wout)
    with pytest.raises(ValueError, match="stellarator-symmetric"):
        optimize_coils(replace(wout, lasym=True))
    with pytest.raises(ValueError, match="max_length_m must be positive"):
        optimize_coils(wout, max_length=-1.0)


@needs_essos
def test_an_input_file_is_solved_first(qa_wout, tmp_path):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout.parent / "input.qa"), "--coils", "--coils-count", "1", "--coils-order", "1",
                       "--coils-max-evaluations", "2", "--outdir", str(tmp_path), "--quiet"])
    assert rc == 0, buffer.getvalue()
    assert (tmp_path / "wout_qa.nc").exists() and (tmp_path / "qa_coils.json").exists()


@needs_essos
def test_thresholds_override_the_scaled_defaults(qa_wout):
    from vmex.core.coils import optimize_coils

    result = optimize_coils(qa_wout, coils_per_half_period=1, order=1, max_evaluations=2, max_length=7.0, max_curvature=4.0,
                            min_coil_distance=0.05, min_surface_distance=0.2)
    s = result.summary["settings"]
    assert (s["max_length_m"], s["max_curvature_per_m"]) == (7.0, 4.0)
    assert (s["min_coil_distance_m"], s["min_surface_distance_m"]) == (0.05, 0.2)
    assert s["minor_radius_m"] == pytest.approx(0.5 * s["major_radius_m"])

    # the currents carry the field direction of the wout whatever the sign the fit ended with
    from essos.coils import Coils

    from vmex.core.coils import _orient
    from vmex.core.tracing import essos_vmec_field
    from vmex.core.wout import read_wout

    vmec = essos_vmec_field(read_wout(qa_wout))
    flipped = Coils(curves=result.coils.curves, currents=-result.coils.dofs_currents_raw)
    assert float(np.sum(_orient(flipped, vmec).currents * result.coils.currents)) > 0


@needs_essos
def test_a_non_finite_fit_is_reported_not_raised(qa_wout, tmp_path, monkeypatch):
    import scipy.optimize

    monkeypatch.setattr(scipy.optimize, "minimize", lambda *a, **k: SimpleNamespace(
        fun=np.nan, x=np.zeros(1), nfev=3, success=False, message="line search failed"))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout), "--coils", "--outdir", str(tmp_path), "--quiet"])
    assert rc != 0
    assert "COIL OPTIMIZATION FAILED" in buffer.getvalue() and "failed after 3 evaluations" in buffer.getvalue()


# -- the optional dependency --------------------------------------------------------------


def test_coils_name_the_pip_command_without_essos(tmp_path, monkeypatch):
    """A missing or outdated ESSOS gets the fix, not an ImportError traceback."""
    wout = tmp_path / "wout_x.nc"
    wout.write_bytes(b"")
    for patch in (lambda: monkeypatch.setitem(_compat.OPTIONAL_MINIMUMS, "essos", "999.0"),
                  lambda: monkeypatch.setattr(_compat.importlib_metadata, "version", _missing)):
        patch()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = cli.main([str(wout), "--coils", "--outdir", str(tmp_path), "--quiet"])
        assert rc != 0
        assert "MISSING OR OUTDATED OPTIONAL DEPENDENCY" in buffer.getvalue()
        assert 'pip install' in buffer.getvalue() and "essos>=" in buffer.getvalue()
        monkeypatch.undo()


@needs_essos
def test_an_essos_without_exact_coil_separation_is_named(qa_wout, tmp_path, monkeypatch):
    import essos.objective_functions as objective_functions

    monkeypatch.delattr(objective_functions, "coil_separation")
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout), "--coils", "--outdir", str(tmp_path), "--quiet"])
    assert rc != 0
    assert "exact coil separation" in buffer.getvalue() and "pip install -U essos" in buffer.getvalue()


def _missing(name):
    raise _compat.importlib_metadata.PackageNotFoundError(name)


# -- a small run ------------------------------------------------------------------------------


@needs_essos
def test_cli_coils_writes_loadable_coils_summary_and_figures(qa_wout, tmp_path):
    """The --coils contract: coils.json that ESSOS reloads, the summary, two figures, the quality numbers."""
    from essos.coils import Coils

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout), "--coils", "--outdir", str(tmp_path), "--coils-count", "2",
                       "--coils-order", "2", "--coils-max-evaluations", "3"])
    stdout = buffer.getvalue()
    assert rc == 0, stdout
    for line in ("Optimizing 2 coils per half period of order 2", "|B.n|/|B| on the boundary: mean",
                 "Min coil-coil distance:", "linking number 0", "On-axis |B|:", "Saved coils:"):
        assert line in stdout, line
    for suffix in ("coils.json", "coils_summary.json", "coils.png", "coils_3d.png"):
        assert (tmp_path / f"qa_{suffix}").exists(), suffix
    coils = Coils.from_json(str(tmp_path / "qa_coils.json"))
    assert coils.gamma.shape[0] == 2 * 2 * 2  # 2 coils per half period, nfp = 2, stellarator symmetry
    summary = json.loads((tmp_path / "qa_coils_summary.json").read_text())
    assert summary["settings"]["coils_per_half_period"] == 2 and summary["settings"]["order"] == 2
    assert summary["settings"]["min_surface_distance_m"] == pytest.approx(0.3 * summary["settings"]["major_radius_m"])
    assert summary["evaluations"] <= 4 and summary["loss_final"] < summary["loss_initial"]
    assert summary["linking_number"] == 0 and summary["min_coil_coil_distance_m"] > 0
    assert summary["on_axis_B_direction_cosine"] > 0  # the currents carry the field direction of the wout
    assert summary["coil_on_axis_B_T"] == pytest.approx(summary["on_axis_B_T"], rel=0.5)
    assert len(summary["lengths_m"]) == len(summary["currents_A"]) == 2
    assert {"mean_abs_B_dot_n_over_B", "max_abs_B_dot_n_over_B", "min_coil_boundary_distance_m", "on_axis_B_T",
            "fit_time_s", "compile_time_s", "versions", "platform"} <= set(summary)


@needs_essos
@pytest.mark.full  # nightly: the default run on a QA, about 4 minutes on 8 CPU cores
def test_default_run_reaches_a_small_normal_field_within_the_limits(qa_wout, tmp_path):
    """The defaults on the Landreman-Paul QA: SIMSOPT's stage-two example leaves a mean |B.n|/|B| of 1.4e-3."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout), "--coils", "--outdir", str(tmp_path), "--quiet"])
    assert rc == 0, buffer.getvalue()
    s = json.loads((tmp_path / "qa_coils_summary.json").read_text())
    t = s["settings"]
    assert s["mean_abs_B_dot_n_over_B"] < 2e-3
    assert max(s["lengths_m"]) < 1.05 * t["max_length_m"]
    assert max(s["max_curvatures_per_m"]) < 1.1 * t["max_curvature_per_m"]
    assert s["min_coil_coil_distance_m"] > 0.9 * t["min_coil_distance_m"]
    assert s["min_coil_boundary_distance_m"] > 0.9 * t["min_surface_distance_m"]
    assert s["linking_number"] == 0
    assert s["coil_on_axis_B_T"] == pytest.approx(s["on_axis_B_T"], rel=0.02)
    assert s["on_axis_B_direction_cosine"] > 0.99
