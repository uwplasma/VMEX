"""Contract and stand-in execution tests for the NEARAX-to-VMEX example."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import vmex as vj

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "nearax_to_vmex_optimization.py"


def _make_nearax_standin() -> types.ModuleType:
    """Return a minimal nearax stand-in matching Qsc.from_paper and to_vmex_problem."""
    module = types.ModuleType("nearax")

    class _Qsc:
        @staticmethod
        def from_paper(name: str, **_kwargs):
            return SimpleNamespace(
                inputs=SimpleNamespace(sG=1, spsi=1, nfp=2, order="r3", name=name),
                iota=-0.420473,
                r_singularity=0.2258,
                rc=[1.0, 0.155, 0.0102],
                zs=[0.0, 0.154, 0.0111],
            )

    def to_vmex_problem(
        solution,
        *,
        r,
        mpol,
        ntor,
        ns_array,
        ftol,
        qs_surfaces,
        **_kwargs,
    ):
        del qs_surfaces
        vmec_mpol = mpol + 1
        rbc = np.zeros((2 * ntor + 1, vmec_mpol), dtype=float)
        zbs = np.zeros((2 * ntor + 1, vmec_mpol), dtype=float)
        rbc[ntor + 0, 0] = 1.0
        rbc[ntor + 1, 0] = 0.155
        zbs[ntor + 1, 0] = -0.154
        rbc[ntor + 0, 1] = float(r)
        zbs[ntor + 0, 1] = float(r)
        rbc[ntor - 1, 1] = -0.25 * float(r)
        zbs[ntor - 1, 1] = 0.25 * float(r)
        am = np.zeros(21, dtype=float)
        ac = np.zeros(21, dtype=float)
        ac[0] = 1.0
        inp = vj.VmecInput(
            lasym=False,
            lfreeb=False,
            nfp=solution.inputs.nfp,
            mpol=vmec_mpol,
            ntor=ntor,
            ns_array=np.asarray(ns_array, dtype=int),
            ftol_array=np.full(len(ns_array), float(ftol)),
            niter_array=np.full(len(ns_array), 4000, dtype=int),
            delt=0.9,
            tcon0=2.0,
            phiedge=float(np.pi * r**2),
            pres_scale=1.0,
            am=am,
            ncurr=1,
            ac=ac,
            curtor=0.0,
            raxis_c=np.asarray(solution.rc, dtype=float),
            raxis_s=np.zeros(len(solution.rc), dtype=float),
            zaxis_c=np.zeros(len(solution.zs), dtype=float),
            zaxis_s=-np.asarray(solution.zs, dtype=float),
            rbc=rbc,
            rbs=np.zeros_like(rbc),
            zbc=np.zeros_like(zbs),
            zbs=zbs,
        )
        return SimpleNamespace(input=inp)

    module.Qsc = _Qsc
    module.to_vmex_problem = to_vmex_problem
    return module


def test_nearax_example_reports_missing_dependency(tmp_path: Path) -> None:
    """Missing optional NEARAX raises ImportError with install instructions."""
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "nearax.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'nearax'\")\n",
        encoding="utf-8",
    )
    env = dict(os.environ, JAX_ENABLE_X64="1")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{blocker}{os.pathsep}{existing}" if existing else str(blocker)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "Install the optional NEARAX package" in proc.stderr
    assert "uwplasma/NEARAX" in proc.stderr


def test_nearax_example_runs_with_standin(tmp_path: Path, monkeypatch) -> None:
    """Run the actual example under VMEX_EXAMPLES_CI=1 with a minimal nearax stand-in."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert "SAVE_PLOT = False\n" in source
    patched = tmp_path / SCRIPT.name
    patched.write_text(source.replace("SAVE_PLOT = False\n", "SAVE_PLOT = True\n", 1), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "nearax", _make_nearax_standin())
    monkeypatch.setenv("VMEX_EXAMPLES_CI", "1")
    monkeypatch.chdir(tmp_path)

    ns = runpy.run_path(str(patched))

    seed_input = ns["seed_input"]
    mpol, ntor = ns["MPOL"], ns["NTOR"]
    assert mpol != ntor  # Ensures nzeta is verified independently of mpol.
    assert seed_input.mpol == mpol
    assert seed_input.ntor == ntor
    assert seed_input.ntheta == 2 * mpol + 6
    assert seed_input.nzeta == 2 * ntor + 4
    for key in ("verify_seed_eq", "verify_opt_eq"):
        wout = ns[key].wout
        assert max(float(wout.fsqr), float(wout.fsqz), float(wout.fsql)) <= ns["VERIFY_FTOL"]
    assert np.isclose(ns["na_iota"], 0.420473)
    assert np.isclose(ns["iota_floor"], abs(ns["na_iota"]) * ns["IOTA_FLOOR_FRACTION"])
    iota_term = ns["objective_terms"][2]
    assert iota_term[1] == vj.optimize.at_least(ns["iota_floor"])
    seed_qs, opt_qs = ns["seed_v"]["QS total"], ns["opt_v"]["QS total"]
    assert np.isfinite(opt_qs) and opt_qs < seed_qs
    for suffix in ("summary", "surfaces"):
        plot_path = tmp_path / f"{ns['OUTPUT_NAME']}_{suffix}.png"
        assert plot_path.is_file() and plot_path.stat().st_size > 5_000
