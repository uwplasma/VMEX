#!/usr/bin/env python
"""Optimize a stellarator-asymmetric boundary for quasi-isodynamic confinement in vacuum.

LASYM adds the independent sine-R and cosine-Z boundary families, doubling the
decision variables. A stellarator-symmetric boundary is a stationary point of
that larger problem, so a local optimizer started there never leaves it: the
seed below sets RBS(1,1) and ZBC(1,1) explicitly to start off that subspace.
Setting ASYMMETRY_PERTURBATION to zero reproduces the symmetric seed, and the
stationary subspace with it.

A stage costs roughly twice its stellarator-symmetric equivalent, and the
asymmetric boundary norm printed at the end is what shows the optimizer stayed
off the symmetric subspace.
"""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt
from vmex.core.qi import ConstructedQIResidual

# Number of field periods, and the seed deck the boundary is shaped from:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[2] / "data" / f"input.minimal_seed_nfp{NFP}"

# Rotating-ellipse amplitude added to the circular seed, and the RBS(1,1)/
# ZBC(1,1) pair that opens the asymmetric families:
SEED_PERTURBATION = 0.05
ASYMMETRY_PERTURBATION = 0.01

# Flux surfaces the quasisymmetry residual is evaluated on:
SURFACES = np.linspace(0.1, 1.0, 6)

# Mode ladder: highest boundary mode number varied in each stage, and the
# residual evaluations each stage may spend:
MAX_MODES = [1, 2]
MAX_NFEV = [5, 8]
# Research budget (over the 5-minute laptop default):
#   MAX_MODES, MAX_NFEV = [1, 2], [8, 12]

# Targets and limits:
ASPECT_TARGET = 8.0               # as the symmetric QI example; 5 was not reached (12.4)
IOTA_FLOOR = 0.51                 # minimum |iota| over the profile
MIRROR_LIMIT = 0.21
ELONGATION_LIMIT = 8.0

# Boozer resolution the constructed-QI residual is evaluated on:
QI_OPTIONS = dict(mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21)

# The deck's own radial ladder is used at the shipped settings:
STAGE_OVERRIDES = {}

# Forward-solve iteration cap inside an optimizer trial:
STAGE_MAX_ITERATIONS = 2000

# Step control. One scaled variable moves a low-order coefficient by
# PARAMETER_STEP metres, and a stage may move it MAX_PARAMETER_CHANGE steps:
PARAMETER_STEP = 0.01
MAX_PARAMETER_CHANGE = 3.0
ESS_ALPHA = 1.2                   # lower only after a low-mode QI basin has converged

# Equilibrium resolution: poloidal and toroidal mode numbers are max_mode + 2,
# but never below MINIMUM_MPOL:
MINIMUM_MPOL = 5

# Verification solve of the optimized boundary:
FINAL_NS = 51
FINAL_FTOL = 1e-12
FINAL_NITER = 20000

# Every output file name contains this; each stage also writes its own
# boundary as input.<STAGE_NAME>_max_mode_NNN:
OUTPUT_NAME = "QI_LASYM_optimized"
STAGE_NAME = "QI"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    SURFACES = np.array([0.25, 0.6, 0.9])
    MINIMUM_MPOL = 3
    QI_OPTIONS = dict(mboz=8, nboz=8, nphi=31, nalpha=7, n_bounce=7)
    MAX_MODES, MAX_NFEV = [1], [2]
    STAGE_OVERRIDES = dict(ns_array=np.array([11]), ftol_array=np.array([1e-8]),
                           niter_array=np.array([1500]))
    STAGE_MAX_ITERATIONS = 100
    PARAMETER_STEP = 0.001
    FINAL_NS, FINAL_FTOL = 31, 1e-10

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

# VmecInput is frozen, so copy its arrays before shaping the seed boundary.
inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs, rbs, zbc = inp.rbc.copy(), inp.zbs.copy(), inp.rbs.copy(), inp.zbc.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -SEED_PERTURBATION, SEED_PERTURBATION
rbs[inp.ntor + 1, 1], zbc[inp.ntor + 1, 1] = ASYMMETRY_PERTURBATION, -ASYMMETRY_PERTURBATION
inp = replace(inp, lasym=True, rbc=rbc, zbs=zbs, rbs=rbs, zbc=zbc, **STAGE_OVERRIDES)

### Set up the objective ######################################################

# Each term is (function, target, weight); at_least / at_most are one-sided limits that
# cost nothing while they hold. A mean target could hide a near-zero iota surface.
qi = ConstructedQIResidual(SURFACES, **QI_OPTIONS)
objective_function_terms = [(qi, 0.0, 10.0), (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (opt.min_abs_iota, opt.at_least(IOTA_FLOOR), 10.0),
    (opt.mirror_ratio, opt.at_most(MIRROR_LIMIT), 10.0),
    (opt.max_elongation, opt.at_most(ELONGATION_LIMIT), 10.0)]
report = opt.EquilibriumReporter(
    ("constructed QI", qi.total, ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("mean iota", opt.mean_iota, ".4f"), ("mirror", opt.mirror_ratio, ".4f"))
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

print("Running the equilibrium solve", flush=True)
equilibrium = seed_equilibrium = opt.solve_equilibrium(inp)
for max_mode, max_nfev in zip(MAX_MODES, MAX_NFEV):
    print(f"\n===== LASYM QI stage, max_mode = {max_mode} =====", flush=True)
    mpol = max(max_mode + 2, MINIMUM_MPOL)
    inp = replace(inp, delt=0.5).change_resolution(
        mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
    # A RuntimeWarning about uncertified Jacobian columns is expected once the
    # optimizer leaves the seed and needs no action; see examples/README.md.
    problem = opt.VmecProblem.from_tuples(inp, objective_function_terms, max_mode=max_mode,
        use_ess=True, ess_alpha=ESS_ALPHA, restart_from=equilibrium,
        forward_max_iterations=STAGE_MAX_ITERATIONS, progress=True, evaluation_progress=True)
    print(f"dof_names = {problem.dof_names}", flush=True)
    problem.compile_residual_and_jacobian()
    monitor.problem = problem
    step = PARAMETER_STEP * problem.scales
    result = least_squares(problem.residual, problem.x0, jac=problem.residual_jac,
        x_scale=step, bounds=(problem.x0 - MAX_PARAMETER_CHANGE * step,
                             problem.x0 + MAX_PARAMETER_CHANGE * step),
        max_nfev=max_nfev, ftol=1e-6, xtol=1e-10,
        verbose=2, callback=monitor)
    inp, equilibrium = problem.input_from_x(result.x), problem.equilibrium_from_x(result.x)
    report(f"mode {max_mode}", equilibrium)
    inp.to_indata(f"input.{STAGE_NAME}_max_mode_{max_mode:03d}")

### Check the result ##########################################################

# The optimizer's grid is not the certificate: re-solve the optimized boundary
# on a finer radial grid to a tighter tolerance and quote that.
final_input = replace(inp, ns_array=np.array([FINAL_NS]),
    ftol_array=np.array([FINAL_FTOL]), niter_array=np.array([FINAL_NITER]))
print("Running the equilibrium solve", flush=True)
final_equilibrium = opt.solve_equilibrium(
    final_input, initial_state=equilibrium.solution, verbose=not ci_smoke,
    raise_on_max_iterations=True)

### Print, plot and save ######################################################

print(f"asymmetric boundary norm = "
      f"{np.linalg.norm(final_input.rbs) + np.linalg.norm(final_input.zbc):.6e}", flush=True)
report("final", final_equilibrium)
opt.report_targets(final_equilibrium, aspect=ASPECT_TARGET, iota_floor=IOTA_FLOOR,
                   mirror_limit=MIRROR_LIMIT, elongation_limit=ELONGATION_LIMIT)

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}", flush=True)
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}", flush=True)
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}", flush=True)
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}", flush=True)
