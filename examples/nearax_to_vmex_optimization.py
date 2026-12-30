#!/usr/bin/env python
"""Seed a fixed-boundary VMEX optimization from a NEARAX near-axis equilibrium.

Constructs a second-order quasi-axisymmetric near-axis configuration with the
third-order boundary correction (Landreman & Sengupta, J. Plasma Phys. 85,
815850601, 2019, sec. 5.1) using NEARAX, converts its finite-radius boundary
into an in-memory VMEX ``VmecInput``, checks the fixed-boundary equilibrium
against the near-axis rotational transform, and runs differentiable VMEX
least-squares optimization for two-term quasisymmetry.

Install NEARAX (optional, not in ``vmex[all]``) before running:
``python -m pip install git+https://github.com/uwplasma/NEARAX.git``.
Set ``SAVE_PLOT = True`` near the top of the script to write VMEX summary and
cross-section figures for the optimized equilibrium.
"""

import os
import time
from dataclasses import replace

import jax
import numpy as np

import vmex as vj
from vmex import optimize as opt

jax.config.update("jax_enable_x64", True)

# NEARAX near-axis preset and finite minor radius [m] (aspect ~ 9.7):
CONFIGURATION = "r2 section 5.1"
RADIUS = 0.10

# Fixed-boundary VMEX resolution and optimization budget:
MPOL = 5
NTOR = 5
STAGE_NS = 21
STAGE_FTOL = 1.0e-11
MAX_MODE = 3
MAX_NFEV = 12

# Two-term quasisymmetry objective and rotational-transform floor:
SURFACES = np.linspace(0.2, 1.0, 5)
HELICITY_M = 1
HELICITY_N = 0
IOTA_FLOOR_FRACTION = 0.98
IOTA_WEIGHT = 20.0

# Finer radial verification solve of seed and optimized boundaries:
VERIFY_NS = 31
VERIFY_FTOL = 1.0e-12

# Set SAVE_PLOT = True to write VMEX summary and cross-section figures:
SAVE_PLOT = False
OUTPUT_NAME = "nearax_to_vmex_optimized"

# VMEX_EXAMPLES_CI=1 runs a short smoke pass for automated verification:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MPOL, MAX_MODE, MAX_NFEV = 4, 1, 4
    STAGE_NS, STAGE_FTOL = 15, 1.0e-10
    VERIFY_NS, VERIFY_FTOL = 17, 1.0e-10

###############################################################################
# End of input parameters.
###############################################################################

try:
    import nearax
except ImportError as error:
    raise ImportError(
        "Install the optional NEARAX package to run this example: "
        "python -m pip install git+https://github.com/uwplasma/NEARAX.git"
    ) from error

t_start = time.perf_counter()

### 1. Build the near-axis seed and convert it to VMEX ########################

near_axis = nearax.Qsc.from_paper(CONFIGURATION)
na_iota = float(-near_axis.inputs.sG * near_axis.inputs.spsi * near_axis.iota)
print(
    f"NEARAX ({CONFIGURATION}): iota (VMEC sign) = {na_iota:.6f}, "
    f"r_singularity = {float(near_axis.r_singularity):.4f} m "
    f"(r / r_singularity = {RADIUS / float(near_axis.r_singularity):.2f})"
)

seed_input = replace(
    nearax.to_vmex_problem(
        near_axis,
        r=RADIUS,
        mpol=MPOL - 1,
        ntor=NTOR,
        ns_array=(STAGE_NS,),
        ftol=STAGE_FTOL,
        qs_surfaces=(),
    ).input,
    delt=0.5,
).change_resolution(mpol=MPOL, ntor=NTOR, ntheta=2 * MPOL + 6, nzeta=2 * NTOR + 4)

### 2. Solve the seed and run differentiable VMEX optimization ################

qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=HELICITY_M, helicity_n=HELICITY_N)
report = opt.EquilibriumReporter(
    ("QS total", qs.total, ".6e"),
    ("aspect", opt.aspect_ratio, ".4f"),
    ("min |iota|", opt.min_abs_iota, ".6f"),
    ("mean iota", opt.mean_iota, ".6f"),
)

seed_eq = opt.solve_equilibrium(seed_input, raise_on_max_iterations=True)
seed_metrics = report("NEARAX seed (stage)", seed_eq)

iota_floor = abs(na_iota) * IOTA_FLOOR_FRACTION
objective_terms = [
    (qs, 0.0, 1.0),
    (opt.aspect_ratio, seed_metrics["aspect"], 1.0),
    (opt.min_abs_iota, opt.at_least(iota_floor), IOTA_WEIGHT),
]

result = opt.least_squares(
    objective_terms,
    seed_input,
    max_mode=MAX_MODE,
    jac="implicit",
    use_ess=True,
    initial_state=seed_eq.solution,
    max_nfev=MAX_NFEV,
    ftol=1.0e-6,
    xtol=1.0e-10,
    verbose=2,
)
opt_input = result.input

### 3. Verify seed and optimized boundaries on a finer radial grid ############

verify_grid = dict(ns_array=np.array([VERIFY_NS]), ftol_array=np.array([VERIFY_FTOL]))
verify_seed_eq = opt.solve_equilibrium(
    replace(seed_input, **verify_grid), raise_on_max_iterations=True
)
verify_opt_eq = opt.solve_equilibrium(
    replace(opt_input, **verify_grid), raise_on_max_iterations=True
)

seed_v = report("NEARAX seed (verified)", verify_seed_eq)
opt_v = report("VMEX optimized (verified)", verify_opt_eq)
print(f"QS reduction factor: {seed_v['QS total'] / opt_v['QS total']:.2f}x")
print(f"Total elapsed: {time.perf_counter() - t_start:.2f} s")

if SAVE_PLOT:
    for path in vj.plot_wout(
        verify_opt_eq.wout, ".", which=("summary", "surfaces"), name=OUTPUT_NAME
    ).values():
        print(f"Wrote {path}")
