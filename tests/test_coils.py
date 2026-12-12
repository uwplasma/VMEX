"""``vmex --coils``: option parsing, defaults, outputs and the dependency error."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

from vmex import _compat
from vmex.core import cli
from vmex.core.coils import _coils_with_samples_inside_boundary, _seed_geometry, default_targets
from vmex.core.errors import INPUT_ERROR_FLAG

needs_essos = pytest.mark.skipif(importlib.util.find_spec("essos") is None, reason="requires ESSOS")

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
                  "--coils-min-surface-distance", "0.4", "--coils-initial-radius", "0.8")
    assert (args.coils_count, args.coils_order, args.coils_max_evaluations) == (3, 4, 50)
    assert (args.coils_max_length, args.coils_max_curvature) == (9.0, 2.0)
    assert (args.coils_min_distance, args.coils_min_surface_distance) == (0.2, 0.4)
    assert args.coils_initial_radius == 0.8


@pytest.mark.parametrize("argv", [
    ("wout_x.nc", "--coils-count", "3"),
    ("input.case", "--coils", "coils.json", "--coils-initial-radius", "0.8"),
    ("wout_x.nc", "--coils", "coils.json", "--coils-order", "3"),
    ("wout_x.nc", "--coils", "coils.json"),
])
def test_bad_coil_options_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        _parse(*argv)
    assert exc.value.code == INPUT_ERROR_FLAG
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


@pytest.mark.parametrize("name, expected_ratio", [
    ("LandremanPaul2021_QA_lowres", 0.5),
    ("LandremanPaul2021_QH_reactorScale_lowres", 0.5),
    ("nfp2_QI", 0.6541),
])
def test_initial_circles_clear_the_bundled_boundary_sections(name, expected_ratio):
    from vmex.core.input import VmecInput

    deck = VmecInput.from_file(DATA_DIR / f"input.{name}")
    n, m = np.meshgrid(np.arange(-deck.ntor, deck.ntor + 1), np.arange(deck.rbc.shape[1]), indexing="ij")
    boundary = SimpleNamespace(nfp=deck.nfp, xm=m.ravel(), xn=n.ravel() * deck.nfp,
                               rmnc=deck.rbc.reshape(1, -1), zmns=deck.zbs.reshape(1, -1))
    R = deck.rbc[deck.ntor, 0]
    radius, gap, separation = _seed_geometry(boundary, 4, R, None)
    assert radius / R == pytest.approx(expected_ratio, abs=5e-4)
    assert gap > 0
    assert separation == pytest.approx(2 * (R - radius) * np.sin(np.pi / (8 * deck.nfp)))
    radius, gap, _ = _seed_geometry(boundary, 4, R, 0.3 * R)
    assert radius == 0.3 * R
    for invalid in (R, 1.1 * R):
        with pytest.raises(ValueError, match="smaller than the major radius"):
            _seed_geometry(boundary, 4, R, invalid)
    assert gap < 0


def test_penetration_checks_sample_azimuths_and_counts_coils():
    boundary = SimpleNamespace(xm=np.array([0, 1, 0]), xn=np.array([0, 0, 2]),
                               rmnc=np.array([[2.0, 0.3, 0.2]]), zmns=np.array([[0.0, 0.3, 0.0]]))
    # R=2.35 lies inside the outward-shifted section at phi=0, but outside at phi=pi/2.
    gamma = np.array([[[2.35, 0.0, 0.0], [2.35, 0.0, 0.1]],
                      [[0.0, 2.35, 0.0], [0.0, 2.35, 0.1]]])
    assert _coils_with_samples_inside_boundary(gamma, boundary) == 1
    assert _coils_with_samples_inside_boundary(gamma[1:], boundary) == 0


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
    for radius in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="initial_radius must be positive and finite"):
            optimize_coils("wout_missing.nc", initial_radius=radius)


@pytest.mark.parametrize("success", [None, False, True])
def test_coil_progress_reports_settings_and_the_available_solver_status(monkeypatch, capsys, success):
    from vmex.core import coils, tracing

    wout = SimpleNamespace(rmnc=np.array([[2.0]]), zmns=np.array([[0.0]]), xm=np.array([0]), xn=np.array([0]),
                           lasym=False, nfp=3)
    result = {"history": [[0.4, 0, 0, 0, 0], [0.2, 0, 0, 0, 0]], "evaluations": 4}
    if success is not None:
        result.update(success=success, message="requested tolerance reached" if success else "evaluation limit reached")

    def legacy_optimizer(vmec, **settings):
        assert settings["max_curvature_per_m"] == 7
        assert settings["min_surface_distance_m"] == 0.6
        return object(), result

    def optimizer(vmec, *, progress=None, **settings):
        if progress is not None:
            progress(0, 1, 0.4)
            progress(1, 4, 0.2)
        return legacy_optimizer(vmec, **settings)

    essos = ModuleType("essos")
    objective_functions = ModuleType("essos.objective_functions")
    objective_functions.optimize_coils_for_wout = legacy_optimizer if success is None else optimizer
    essos.objective_functions = objective_functions
    monkeypatch.setitem(sys.modules, "essos", essos)
    monkeypatch.setitem(sys.modules, "essos.objective_functions", objective_functions)
    monkeypatch.setattr(coils, "require_optional", lambda *args: None)
    monkeypatch.setattr(coils, "_one_host_device", lambda: None)
    monkeypatch.setattr(coils, "version", lambda name: "test")
    monkeypatch.setattr(coils, "_orient", lambda field, vmec: field)
    monkeypatch.setattr(coils, "_coil_report", lambda field, vmec: ({}, np.zeros((1, 1)), object(), np.ones((1, 1))))
    monkeypatch.setattr(tracing, "_COMPILE_S", [0.0, 1.0])
    monkeypatch.setattr(tracing, "essos_vmec_field", lambda wout: object())
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="test")])

    assert coils.optimize_coils(wout, max_curvature=7).summary["optimizer_success"] is success
    assert capsys.readouterr().out == ""
    progress = io.StringIO()
    fit = coils.optimize_coils(wout, max_curvature=7, progress=progress)
    output = progress.getvalue()
    assert "Boundary major radius 2 m, initial coil radius 1 m, 3 field periods" in output
    assert "7 1/m" in output and "0.6 m" in output
    assert output.index("Targets") < output.index("Preparing the equilibrium field") < output.index("Running L-BFGS-B")
    assert output.index("Iterations 1, evaluations 4") < output.index("Computing final coil quality")
    if success is None:
        assert "termination reason unavailable from ESSOS" in output
        assert "L-BFGS-B iteration 0" not in output
    else:
        assert "iteration 0, evaluations 1, objective 0.4" in output
        assert "iteration 1, evaluations 4, objective 0.2" in output
        assert result["message"] in output
        assert ("L-BFGS-B converged" if success else "L-BFGS-B stopped without convergence") in output
    assert fit.summary["optimizer_success"] is success
    assert fit.summary["optimizer_message"] == result.get("message")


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
                            min_coil_distance=0.05, min_surface_distance=0.2, initial_radius=0.45)
    s = result.summary["settings"]
    assert (s["max_length_m"], s["max_curvature_per_m"]) == (7.0, 4.0)
    assert (s["min_coil_distance_m"], s["min_surface_distance_m"]) == (0.05, 0.2)
    assert s["minor_radius_m"] == 0.45

    # the currents carry the field direction of the wout whatever the sign the optimization ended with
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


# -- a missing dependency --------------------------------------------------------------


def test_coils_name_the_pip_command_without_essos(tmp_path, monkeypatch):
    """A missing or outdated ESSOS gets the fix, not an ImportError traceback."""
    wout = tmp_path / "wout_x.nc"
    wout.write_bytes(b"")
    for patch in (lambda: monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: "0.1"),
                  lambda: (monkeypatch.setattr(_compat.importlib_metadata, "version", _missing),
                         monkeypatch.setattr(_compat, "_module_version", lambda name: None))):
        patch()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = cli.main([str(wout), "--coils", "--outdir", str(tmp_path), "--quiet"])
        assert rc != 0
        assert "MISSING OR OUTDATED DEPENDENCY" in buffer.getvalue()
        assert 'pip install' in buffer.getvalue() and "essos>=" in buffer.getvalue()
        monkeypatch.undo()


def _missing(name):
    raise _compat.importlib_metadata.PackageNotFoundError(name)


# -- a small run ------------------------------------------------------------------------------


def _vtk_arrays(path):
    """Read pyevtk's raw appended blocks and the XML metadata that indexes them."""
    xml, raw = path.read_bytes().split(b"<AppendedData", 1)
    root = ET.fromstring(xml + b"</VTKFile>")
    raw = raw.split(b">", 1)[1].lstrip()
    assert raw.startswith(b"_")
    raw = raw[1:]
    endian = "<" if root.attrib["byte_order"] == "LittleEndian" else ">"
    dtypes = {"Float32": "f4", "Int32": "i4", "UInt8": "u1"}
    arrays = {}
    for array in root.findall(".//DataArray"):
        start = int(array.attrib["offset"])
        size = int.from_bytes(raw[start:start + 8], "little" if endian == "<" else "big")
        arrays[array.attrib["Name"]] = np.frombuffer(raw[start + 8:start + 8 + size], endian + dtypes[array.attrib["type"]])
    return root, arrays


def _reference_field(point, gamma, dash, currents):
    """Periodic Biot-Savart quadrature with coordinates in metres and currents in amperes."""
    delta = point - gamma
    integrand = np.cross(dash, delta) / np.linalg.norm(delta, axis=-1)[..., None]**3
    return 1e-7 * np.sum(currents[:, None] * integrand.mean(axis=1), axis=0)


@needs_essos
def test_cli_coils_writes_loadable_coils_summary_and_figures(qa_wout, tmp_path):
    """The --coils outputs include loadable coils, a summary, two figures and ParaView grids."""
    from essos.coils import Coils

    from vmex.core.coils import REPORT_GRID, _mutual_field_strength, coil_report
    from vmex.core.tracing import essos_vmec_field
    from vmex.core.wout import read_wout

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main([str(qa_wout), "--coils", "--outdir", str(tmp_path), "--coils-count", "2",
                       "--coils-order", "2", "--coils-max-evaluations", "3"])
    stdout = buffer.getvalue()
    assert rc == 0, stdout
    for line in ("Optimizing 2 coils per half period of order 2", "evaluation budget 3", "Targets",
                 "Running L-BFGS-B", "Computing final coil quality", "|B.n|/|B| on the boundary: mean",
                 "Min coil-coil distance:", "linking number 0", "Coil penetration check:", "On-axis |B|:", "Saved coils:",
                 "Saved summary:", "Saved boundary VTK:", "Saved coils VTK:", "Rendering coil figures"):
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
    assert 0 <= summary["coils_with_samples_inside_boundary"] <= summary["coils"]
    assert summary["on_axis_B_direction_cosine"] > 0  # the currents carry the field direction of the wout
    assert summary["coil_on_axis_B_T"] == pytest.approx(summary["on_axis_B_T"], rel=0.5)
    assert len(summary["lengths_m"]) == len(summary["currents_A"]) == 2
    assert {"mean_abs_B_dot_n_over_B", "max_abs_B_dot_n_over_B", "min_coil_boundary_distance_m", "on_axis_B_T",
            "optimize_time_s", "compile_time_s", "versions", "platform"} <= set(summary)

    gamma, dash, currents = map(np.asarray, (coils.gamma, coils.gamma_dash, coils.currents))
    n_coils, n_points, _ = gamma.shape
    root, vtu = _vtk_arrays(tmp_path / "qa_coils.vtu")
    assert root.attrib["type"] == "UnstructuredGrid"
    np.testing.assert_array_equal(vtu["types"], np.full(n_coils, 4))  # VTK_POLY_LINE
    offsets = (n_points + 1) * np.arange(1, n_coils + 1)
    np.testing.assert_array_equal(vtu["offsets"], offsets)
    links = vtu["connectivity"].reshape(n_coils, n_points + 1)
    np.testing.assert_array_equal(links[:, :-1], np.arange(n_coils * n_points).reshape(n_coils, n_points))
    np.testing.assert_array_equal(links[:, -1], links[:, 0])
    np.testing.assert_array_equal(vtu["coil_id"], np.arange(n_coils))
    np.testing.assert_array_equal(vtu["current_A"], currents.astype(np.float32))
    np.testing.assert_array_equal(vtu["points"].reshape(gamma.shape), gamma.astype(np.float32))
    mutual = vtu["B_mutual_T"].reshape(n_coils, n_points)
    assert np.isfinite(mutual).all()
    for i in (0, n_coils - 1):
        others = np.arange(n_coils) != i
        reference = _reference_field(gamma[i, 0], gamma[others], dash[others], currents[others])
        assert mutual[i, 0] == pytest.approx(np.linalg.norm(reference), rel=1e-6)
    single = SimpleNamespace(gamma=gamma[:1], gamma_dash=dash[:1], currents=currents[:1])
    np.testing.assert_array_equal(_mutual_field_strength(single), np.zeros((1, n_points)))

    vmec = essos_vmec_field(read_wout(qa_wout))
    nphi, ntheta = REPORT_GRID * int(vmec.nfp), REPORT_GRID
    _, bn_report, surface = coil_report(coils, vmec)
    root, vts = _vtk_arrays(tmp_path / "qa_coils_boundary.vts")
    assert root.find("StructuredGrid").attrib["WholeExtent"] == f"0 0 0 {nphi} 0 {ntheta}"
    shape = (nphi + 1, ntheta + 1)
    bn, bmag = (vts[name].reshape(shape, order="F") for name in ("B_dot_n_over_B", "B_coils_T"))
    xyz = vts["points"].reshape(-1, 3).reshape((*shape, 3), order="F")
    for data in (xyz, bn, bmag):
        np.testing.assert_array_equal(data[0], data[-1])
        np.testing.assert_array_equal(data[:, 0], data[:, -1])
    np.testing.assert_array_equal(xyz[:-1, :-1], np.asarray(surface.gamma, dtype=np.float32))
    np.testing.assert_allclose(bn[:-1, :-1], bn_report, atol=1e-7, rtol=1e-6)
    assert np.all(bmag > 0)
    assert np.mean(np.abs(bn[:-1, :-1])) == pytest.approx(summary["mean_abs_B_dot_n_over_B"], rel=1e-6)
    i, j = nphi // 3, ntheta // 4
    reference = _reference_field(np.asarray(surface.gamma[i, j]), gamma, dash, currents)
    assert bmag[i, j] == pytest.approx(np.linalg.norm(reference), rel=1e-6)
    assert bn[i, j] == pytest.approx(np.dot(reference, surface.unitnormal[i, j]) / np.linalg.norm(reference), abs=1e-7)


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
    assert s["coils_with_samples_inside_boundary"] == 0
    assert s["coil_on_axis_B_T"] == pytest.approx(s["on_axis_B_T"], rel=0.02)
    assert s["on_axis_B_direction_cosine"] > 0.99
