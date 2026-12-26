"""``vmex --alfven``: the dependency message and end-to-end smoke runs (ALFVEX)."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

from vmex.core import alfven_run
from vmex.core.cli import main

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"


def test_alfven_flag_runs_after_a_solve_and_reports_missing_alfvex(tmp_path, monkeypatch, capsys):
    """The solve path hands its WOUT and the options to the driver; an ImportError becomes the dependency message."""
    from vmex import _compat

    calls = []
    monkeypatch.setattr(_compat, "require_optional", lambda name, feature: None)
    monkeypatch.setattr(alfven_run, "run_alfven", lambda wout, outdir, **kw: calls.append((wout, kw)))
    assert main(["--test", "--alfven", "--alfven-density", "5e19", "--alfven-ion-mass", "1", "--outdir", str(tmp_path),
                 "--quiet"]) == 0
    assert calls[0][0].name.startswith("wout_") and calls[0][1]["density"] == 5e19 and calls[0][1]["ion_mass"] == 1.0

    monkeypatch.setattr(alfven_run, "run_alfven", lambda *a, **k: (_ for _ in ()).throw(ValueError("ntheta=32 aliases")))
    assert main([str(calls[0][0]), "--alfven", "--quiet"]) == 5
    assert "ntheta=32 aliases; set it in the [run] table of an --alfven-config" in capsys.readouterr().out
    monkeypatch.undo()
    monkeypatch.setattr(_compat, "_module_version", lambda name: None)
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: (_ for _ in ()).throw(
        _compat.importlib_metadata.PackageNotFoundError(name)))
    assert main([str(calls[0][0]), "--alfven", "--quiet"]) == 5
    assert 'MISSING OR OUTDATED DEPENDENCY\n\n HINT : vmex --alfven needs alfvex>=' in capsys.readouterr().out
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda name: "1.2.1")  # before the module was named alfvex
    with pytest.raises(ImportError, match=re.escape(f"alfvex>={_compat.floor('alfvex')} (found 1.2.1)")):
        _compat.require_optional("alfvex", "vmex --alfven")


def test_alfven_cli_smoke(tmp_path, capsys, monkeypatch):
    import vmex
    pytest.importorskip("alfvex")
    from vmex.core import optimize as opt
    from vmex.core.input import VmecInput

    inp = VmecInput.from_file(DATA_DIR / "input.shaped_tokamak_pressure")
    inp = dataclasses.replace(inp, ns_array=np.array([8]), ftol_array=np.array([1e-12]), niter_array=np.array([2000]))
    wout = vmex.write_wout(tmp_path / "wout_smoke.nc", opt.solve_equilibrium(inp).wout)
    case = tmp_path / "alfven.toml"
    case.write_text('[geometry]\nmboz = 4\nnboz = 4\nsurfaces = [0.2, 0.4, 0.6, 0.8]\n[modes]\nn = [1]\nm_max = 4\nm_min = 0\n'
                    '[plasma]\ndensity_profile = [1.0, -0.5]\n[run]\nntheta = 16\nnzeta = 8\ncount = 3\n')
    argv = [str(wout), "--alfven", "--outdir", str(tmp_path), "--alfven-config", str(case)]
    assert main(argv) == 0
    assert "ALFVEX shear-Alfven continuum" in capsys.readouterr().out
    out = json.loads((tmp_path / "smoke_alfven.json").read_text())
    n_i, rho = np.array(out["density_m3"]), np.array(out["density_kg_m3"])
    assert n_i[0] < 1e19 and np.all(np.diff(n_i) < 0) and out["ion_mass_amu"] == 2.0 and out["sound"]  # 1 - s / 2, finite pressure
    assert rho == pytest.approx(n_i * 2 * 1.6605e-27, rel=1e-3) and out["alfven_khz"] > 0
    assert out["mode"] is None or (out["mode"]["converged"] and np.isfinite(out["mode"]["frequency_khz"]))
    assert out["mode"] or out["mode_reason"]
    assert (tmp_path / "smoke_alfven.png").stat().st_size > 5_000
    case.write_text('[geometry]\nmboz = 4\nnboz = 4\n[modes]\nm_max = 4\n[run]\ncount = 2\n')
    assert main(argv) == 0  # Boozer on the half-mesh surfaces themselves; alfven_harmonics picks n = 1, 2
    assert {n for _, n in json.loads((tmp_path / "smoke_alfven.json").read_text())["harmonics"]} == {1, 2}
    assert len(json.loads((tmp_path / "smoke_alfven.json").read_text())["density_m3"]) == 7  # ns = 8
    # Default grid on n = 0: its cos and sin sectors hold m = -8..8, which ntheta = 32 aliases (it needs > 2 * 16)
    case.write_text('[geometry]\nmboz = 4\nnboz = 4\nsurfaces = [0.2, 0.4, 0.6, 0.8]\n[modes]\nn = [0]\nm_max = 8\n[run]\ncount = 1\n')
    assert main(argv) == 0
    case.write_text("[bogus]\nx = 1\n")
    assert main(argv) != 0
    assert "unknown table or key in [bogus]" in capsys.readouterr().out


@pytest.mark.parametrize("aphi", [(1.0,), (0.2, 0.8), (0.6, 0.2, 0.2)])
def test_alfven_pressure_follows_the_flux(tmp_path, monkeypatch, aphi):
    """A pressure linear in flux reaches ALFVEX at the flux of its surfaces for any ``APHI``."""
    import vmex
    alfvex = pytest.importorskip("alfvex")
    from vmex.core import optimize as opt
    from vmex.core.input import VmecInput

    inp = VmecInput.from_file(DATA_DIR / "input.shaped_tokamak_pressure")
    inp = dataclasses.replace(inp, ns_array=np.array([17]), ftol_array=np.array([1e-10]), niter_array=np.array([4000]),
                              aphi=np.array(aphi), pmass_type="power_series", am=np.array([1.0, -0.9]), gamma=0.0)
    wout = vmex.write_wout(tmp_path / "wout_flux.nc", opt.solve_equilibrium(inp).wout)
    seen = {}

    def capture(geo, harmonics, rho, *, pressure, **options):
        seen.update(s=np.asarray(geo.s), pressure=np.asarray(pressure))
        raise RuntimeError("captured")

    monkeypatch.setattr(alfvex, "summary", capture)
    case = tmp_path / "alfven.toml"
    case.write_text("[geometry]\nmboz = 4\nnboz = 4\nsurfaces = [0.2, 0.4, 0.6, 0.8]\n[modes]\nn = [1]\nm_max = 2\n")
    with pytest.raises(RuntimeError, match="captured"):
        alfven_run.run_alfven(wout, tmp_path, config=case, emit=lambda line: None)
    # Between the first and last half-mesh rows, where no end value is held.
    mesh = np.array([0.5, 15.5]) / 16
    inner = slice(*np.searchsorted(seen["s"], sum(a * mesh ** (k + 1) for k, a in enumerate(aphi))))
    assert len(seen["s"][inner]) >= 2
    np.testing.assert_allclose(seen["pressure"][inner], inp.pres_scale * (1 - 0.9 * seen["s"][inner]), rtol=2e-4)
