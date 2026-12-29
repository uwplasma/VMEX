"""Lightweight contract and geometry tests for the NEARAX-to-VMEX example."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import vmex as vj
from vmex import optimize as opt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "nearax_to_vmex_optimization.py"


def test_nearax_example_reports_missing_dependency(tmp_path: Path) -> None:
    """Missing optional NEARAX raises ImportError with install instructions."""
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "nearax.py").write_text(
        "raise ModuleNotFoundError(\"No module named \x27nearax\x27\")\n",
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


def test_nearax_boundary_input_and_qs_objective() -> None:
    """In-memory boundary Fourier arrays build a converged VMEX equilibrium and QS Jacobian."""
    nfp, mpol, ntor = 2, 4, 3
    rbc = np.zeros((2 * ntor + 1, mpol), dtype=float)
    zbs = np.zeros((2 * ntor + 1, mpol), dtype=float)

    # Compact stellarator-symmetric QA boundary in NEARAX/VMEC (2*ntor+1, mpol) layout.
    rbc[ntor + 0, 0] = 1.0
    rbc[ntor + 1, 0] = 0.155
    zbs[ntor + 1, 0] = -0.154
    rbc[ntor + 0, 1] = 0.10
    zbs[ntor + 0, 1] = 0.10
    rbc[ntor - 1, 1] = -0.025
    zbs[ntor - 1, 1] = 0.025

    am = np.zeros(21, dtype=float)
    ac = np.zeros(21, dtype=float)
    ac[0] = 1.0
    inp = vj.VmecInput(
        lasym=False,
        lfreeb=False,
        nfp=nfp,
        mpol=mpol,
        ntor=ntor,
        ns_array=np.array([11]),
        ftol_array=np.array([1.0e-10]),
        niter_array=np.array([3000]),
        delt=0.5,
        tcon0=2.0,
        phiedge=float(np.pi * 0.10**2),
        pres_scale=1.0,
        am=am,
        ncurr=1,
        ac=ac,
        curtor=0.0,
        raxis_c=np.array([1.0, 0.155]),
        raxis_s=np.zeros(2),
        zaxis_c=np.zeros(2),
        zaxis_s=np.array([0.0, -0.154]),
        rbc=rbc,
        rbs=np.zeros_like(rbc),
        zbc=np.zeros_like(zbs),
        zbs=zbs,
    ).change_resolution(mpol=mpol, ntor=ntor, ntheta=2 * mpol + 6, nzeta=2 * ntor + 4)

    eq = opt.solve_equilibrium(inp, raise_on_max_iterations=True)
    max_fres = max(float(eq.wout.fsqr), float(eq.wout.fsqz), float(eq.wout.fsql))
    assert max_fres <= 1.0e-10

    qs = opt.QuasisymmetryRatioResidual(np.linspace(0.25, 1.0, 3), helicity_m=1, helicity_n=0)
    qs_val = float(qs.total(eq.wout))
    aspect = float(opt.aspect_ratio(eq.state, eq.runtime))
    iota_mean = float(opt.mean_iota(eq.state, eq.runtime))
    assert np.isfinite(qs_val) and qs_val > 0.0
    assert 6.0 < aspect < 15.0
    assert np.isfinite(iota_mean) and abs(iota_mean) > 0.05

    terms = [
        (qs, 0.0, 1.0),
        (opt.aspect_ratio, aspect, 1.0),
    ]
    problem = opt.VmecProblem.from_tuples(
        inp,
        terms,
        max_mode=1,
        vary_major_radius=False,
        use_ess=True,
        restart_from=eq,
        progress=False,
        evaluation_progress=False,
    )
    residual = problem.residual(problem.x0)
    jacobian = problem.residual_jac(problem.x0)
    assert residual.ndim == 1 and np.all(np.isfinite(residual))
    assert jacobian.shape == (residual.size, problem.x0.size)
    assert np.all(np.isfinite(jacobian))
    assert float(np.linalg.norm(jacobian)) > 0.0
