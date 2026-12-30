#!/usr/bin/env python
"""Converge a finite-beta QI equilibrium to DKX's ambipolar bootstrap current.

The plasma boundary and pressure profile stay fixed as in the input deck.
``self_consistent_bootstrap`` alternates fixed-boundary VMEX solves with
``dkx_current_model`` (``pip install "vmex[neoclassical]"``, DKX >= 3.1.0),
which evaluates DKX's ambipolar ``<j.B>`` one surface at a time to keep memory
low.  The converged current profile is then verified on a finer radial grid.
"""

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import vmex as vj
from vmex import optimize as opt
from vmex.core.bootstrap import (
    ELEMENTARY_CHARGE,
    KineticProfiles,
    bootstrap_rms_mismatch,
    dkx_bootstrap_current,
    dkx_current_model,
    self_consistent_bootstrap,
    vmec_j_dot_B,
)

# Boundary, pressure and starting current (nfp = 2, beta = 1.5 %):
INPUT_FILE = Path(__file__).resolve().parent / "data" / "input.QI_nfp2_beta1p5"

# Equilibrium resolution for Picard updates and finer radial verification:
PICARD_MPOL, PICARD_NS, PICARD_FTOL = 9, 91, 1e-14
FINAL_MPOL, FINAL_NS, FINAL_FTOL = 9, 151, 1e-15
NITER = 40000

# Kinetic surfaces (exact half-mesh points of ns = 31, 91, 151), DKX grid,
# Boozer resolution, and ambipolar E_r guesses [kV/m]:
KINETIC_SURFACES = (11 / 60, 23 / 60, 35 / 60, 47 / 60)
KINETIC_GRID = dict(Ntheta=13, Nzeta=31, Nxi=40, Nx=5, NL=4)
MBOZ = 8
ER_INITIAL = (-3.0, -6.0, -9.0, -13.0)
ER_TOLERANCE = 0.05
# Higher-resolution research settings:
#   KINETIC_GRID = dict(Ntheta=17, Nzeta=53, Nxi=64, Nx=6, NL=4), MBOZ = 10

# Picard iteration controls and relative RMS consistency threshold:
PICARD_ITERATIONS = 4
PICARD_TOLERANCE = 0.05
PICARD_DEGREE = 9
PICARD_SURFACES = np.linspace(0.02, 0.98, 25)
CONSISTENCY_LIMIT = 0.05

OUTPUT_NAME = "QI_bootstrap_kinetic"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    PICARD_MPOL = FINAL_MPOL = 5
    PICARD_NS = FINAL_NS = 31
    PICARD_FTOL = FINAL_FTOL = 1e-10
    KINETIC_SURFACES, ER_INITIAL = (29 / 60,), (-7.0,)
    KINETIC_GRID = dict(Ntheta=9, Nzeta=9, Nxi=32, Nx=5, NL=4)
    MBOZ = 6
    PICARD_ITERATIONS = 2
    CONSISTENCY_LIMIT = np.inf

###############################################################################
# End of input parameters.
###############################################################################

t_start = time.perf_counter()

### 1. Equilibrium deck and pressure-matched kinetic profiles #################

inp = replace(
    vj.VmecInput.from_file(INPUT_FILE).change_resolution(
        mpol=PICARD_MPOL,
        ntor=PICARD_MPOL,
        ntheta=2 * PICARD_MPOL + 6,
        nzeta=2 * PICARD_MPOL + 4,
    ),
    ns_array=np.array([PICARD_NS]),
    ftol_array=np.array([PICARD_FTOL]),
    niter_array=np.array([NITER]),
)

# ne = n0 (1 - s^5), Te = Ti = T0 (1 - s) match p = 2 e ne Te of the deck:
scale = inp.pres_scale / (2 * ELEMENTARY_CHARGE * 3.0e20 * 15.0e3)
n0, T0 = 3.0e20 * scale ** (1 / 3), 15.0e3 * scale ** (2 / 3)
profiles = KineticProfiles(
    n0 * np.array([1, 0, 0, 0, 0, -1]),
    T0 * np.array([1, -1]),
    T0 * np.array([1, -1]),
)

### 2. Self-consistent Picard iteration with DKX ##############################

print("===== self-consistent DKX bootstrap updates =====")
dkx_kwargs = dict(
    resolution=KINETIC_GRID,
    mboz=MBOZ,
    er_initial=ER_INITIAL,
    er_tol=ER_TOLERANCE,
    verbose=True,
)
picard = self_consistent_bootstrap(
    inp,
    profiles,
    0,
    n_iter=PICARD_ITERATIONS,
    tol=PICARD_TOLERANCE,
    degree=PICARD_DEGREE,
    s_eval=PICARD_SURFACES,
    current_model=dkx_current_model(profiles, KINETIC_SURFACES, **dkx_kwargs),
    verbose=True,
)
if not (picard.converged or ci_smoke):
    raise RuntimeError("the current profile did not stop changing")

### 3. Verify on the finer radial equilibrium #################################

print("===== finer-grid verification =====")
final_input = replace(
    picard.input.change_resolution(
        mpol=FINAL_MPOL,
        ntor=FINAL_MPOL,
        ntheta=2 * FINAL_MPOL + 6,
        nzeta=2 * FINAL_MPOL + 4,
    ),
    ns_array=np.array([PICARD_NS, FINAL_NS]) if FINAL_NS > PICARD_NS else np.array([FINAL_NS]),
    ftol_array=np.array([PICARD_FTOL, FINAL_FTOL]) if FINAL_NS > PICARD_NS else np.array([FINAL_FTOL]),
    niter_array=np.full(2 if FINAL_NS > PICARD_NS else 1, NITER),
)
final = opt.solve_equilibrium(final_input, raise_on_max_iterations=True)
j_vmex = np.asarray(vmec_j_dot_B(final.state, final.runtime, surfaces=np.array(KINETIC_SURFACES)))
j_dkx, e_r = dkx_bootstrap_current(final, profiles, KINETIC_SURFACES, **dkx_kwargs)
rms_mismatch = bootstrap_rms_mismatch(j_vmex, j_dkx)

### 4. Report, plot, and save #################################################

for s, er, jv, jk in zip(KINETIC_SURFACES, e_r, j_vmex, j_dkx):
    print(
        f"[final] s = {s:.3f}: E_r {er:+.3f} kV/m, "
        f"<j.B> VMEX {jv / 1e3:+.3f}, DKX {jk / 1e3:+.3f} kA T/m^2, "
        f"diff {abs(jv / jk - 1):.1%}"
    )
print(f"[final] rms(VMEX - DKX) / rms(DKX) = {rms_mismatch:.2%} ({time.perf_counter() - t_start:.1f} s)")

print(f"Wrote {final_input.to_indata(f'input.{OUTPUT_NAME}')}")
print(f"Wrote {vj.write_wout(f'wout_{OUTPUT_NAME}.nc', final.wout)}")
Path(f"{OUTPUT_NAME}.json").write_text(
    json.dumps(
        dict(
            s=list(KINETIC_SURFACES),
            er_kV_per_m=e_r.tolist(),
            vmex=j_vmex.tolist(),
            dkx=j_dkx.tolist(),
            rms_mismatch=rms_mismatch,
            curtor=[step["curtor"] for step in picard.history],
        ),
        indent=1,
        allow_nan=False,
    )
    + "\n"
)
print(f"Wrote {OUTPUT_NAME}.json")
print(
    f"Wrote {vj.plot_bootstrap_current(f'{OUTPUT_NAME}.png', surfaces=KINETIC_SURFACES, equilibrium_current=j_vmex, model_current=j_dkx, model_label='DKX at ambipolar $E_r$')}"
)

if rms_mismatch >= CONSISTENCY_LIMIT:
    raise SystemExit("The equilibrium current does not match DKX.")
