#!/usr/bin/env python
"""Optimize a quasi-axisymmetric boundary to ideal-ballooning stability at fixed beta.

The seed (``input.nfp2_QA_finite_beta``, beta = 2.7 %, aspect 5.0) is
Mercier-stable and ballooning-unstable on its outer surfaces, s >= 0.85, which
is the case a ballooning objective is for: the interchange criteria see nothing
to fix.

The objective follows DESC's ``BallooningStability`` (Gaur et al., J. Plasma
Phys. 89 (2023), doi:10.1017/S0022377823000995; Plasma Phys. Control. Fusion
67, 125015 (2025)): every sampled field line whose growth rate exceeds a
threshold contributes its excess, a stable line contributes nothing, and one
more row follows the most unstable line, so the optimizer spends its steps on
the lines that are unstable instead of on the mean. Pressure, current and toroidal flux are held as in
DESC's example; beta, aspect ratio and Mercier stability are held by their own
rows, so ballooning cannot be bought by lowering beta or by changing the device.
"""

import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt
from vmex.core.stability import ballooning_lambda

# The finite-beta seed deck:
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp2_QA_finite_beta"

# Flux surfaces the quasisymmetry residual is evaluated on:
SURFACES = np.linspace(0.1, 1.0, 6)

# Mode ladder: highest boundary mode number varied in each stage, and the
# residual evaluations each stage may spend. The default fits a 5-minute
# laptop budget; the research budget is MAX_NFEV = [8, 12]:
MAX_MODES = [1, 2]
MAX_NFEV = [5, 8]

# Ballooning field lines and surfaces. lambda depends on zeta0 on a
# three-dimensional state, so zeta0 is scanned as in Gaur et al. 2025 (Sec. 4)
# and DESC. The surfaces span the stable core and the unstable edge. The
# optimizer uses 3 poloidal turns at the documented 64 points per turn: each
# residual evaluation and its Jacobian cover 240 lines, and the 20-turn default
# would multiply that cost by about seven. The unstable modes of this seed are
# localized within a turn or two, and the result is reported at the default too:
ZETA0S = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 5)
LINES = dict(npoints=193, nturns=3.0, zeta0s=ZETA0S)
BALLOONING_S = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]

# A line contributes max(lambda - BALLOONING_THRESHOLD, 0), and one more row,
# BALLOONING_WORST_WEIGHT times the largest contribution, follows the worst
# line (DESC's w1). The threshold sits slightly below zero because lambda on
# the optimizer's grid is not the resolved one:
BALLOONING_THRESHOLD = -5.0e-4
BALLOONING_WEIGHT = 30.0
BALLOONING_WORST_WEIGHT = 2.0

# Held quantities. The aspect ratio and beta are the seed's own; a mismatched
# aspect target moves the minor radius and, at fixed flux and pressure, beta
# with it. Mercier rows act on the dimensionless PHIEDGE**2 DMerc over
# s >= MERCIER_MIN_S (nearer the axis the finite-difference DMerc is a
# cancellation of much larger terms):
ASPECT_TARGET = 5.0
BETA_TARGET = 0.027
BETA_WEIGHT = 1.0 / BETA_TARGET
MERCIER_MARGIN = 5.0e-3
MERCIER_WEIGHT = 10.0
MERCIER_MIN_S = 0.1

# Radial grid the optimizer trials are solved on, and the finer one the
# certificate is solved on:
STAGE_NS = 41
STAGE_FTOL = 1.0e-11
STAGE_NITER = 4000
FINAL_NS = 71

# Step control. One scaled variable moves a low-order coefficient by
# PARAMETER_STEP metres, and a stage may move it MAX_PARAMETER_CHANGE steps:
PARAMETER_STEP = 0.02
MAX_PARAMETER_CHANGE = 4.0
ESS_ALPHA = 1.2                   # smaller values let high Fourier modes move more

# Equilibrium resolution: poloidal and toroidal mode numbers are max_mode + 2,
# but never below MINIMUM_MPOL:
MINIMUM_MPOL = 5

# Verification solve of the optimized boundary:
FINAL_FTOL = 1.0e-13
FINAL_NITER = 8000

# Every output file name contains this:
OUTPUT_NAME = "QA_ballooning_optimized"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAX_MODES, MAX_NFEV = [1], [3]
    STAGE_NS, FINAL_NS = 21, 21
    FINAL_FTOL = 1.0e-11
    ZETA0S = np.array([0.0])
    LINES = dict(LINES, zeta0s=ZETA0S)

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

inp = replace(vj.VmecInput.from_file(INPUT_FILE),
              ns_array=np.array([STAGE_NS]), ftol_array=np.array([STAGE_FTOL]),
              niter_array=np.array([STAGE_NITER]))
# Hold the seed's plasma volume at fixed major radius (TVOLUME with
# LVOLUME_RFIX), so the optimizer cannot change the plasma size:
inp = replace(inp, tvolume=vj.boundary_volume(inp), lvolume_rfix=True)
seed_input = inp

### Set up the objective ######################################################

PHIEDGE = float(inp.phiedge)


def lambdas(state, runtime):
    """Growth rate of every sampled line, shaped (surface, alpha, zeta0)."""
    return ballooning_lambda(state, runtime, surfaces=BALLOONING_S, **LINES)


def surface_lambda(eq):
    """Largest lambda of each BALLOONING_S surface on the default 20-turn lines."""
    values = np.asarray(ballooning_lambda(eq.solution, eq.solver_context, surfaces=BALLOONING_S,
                                          zeta0s=ZETA0S))
    return values.reshape(len(BALLOONING_S), -1).max(axis=1)


def worst_lambda(state, runtime):
    """Hard max lambda over the sampled lines, the number worth quoting."""
    return jnp.max(lambdas(state, runtime))


def mercier_window(state, runtime):
    """PHIEDGE**2 DMerc on the interior surfaces with s >= MERCIER_MIN_S."""
    dmerc = PHIEDGE**2 * opt.d_merc_state(state, runtime)
    s = np.linspace(0.0, 1.0, dmerc.shape[0])
    return dmerc[(s >= MERCIER_MIN_S) & (s < 1.0)]


def minimum_mercier(state, runtime):
    """Least stable PHIEDGE**2 DMerc in the window, reported not targeted."""
    return jnp.min(mercier_window(state, runtime))


ballooning_rows = partial(
    opt.ballooning_residual, threshold=BALLOONING_THRESHOLD,
    worst_weight=BALLOONING_WORST_WEIGHT, surfaces=BALLOONING_S, **LINES)

# Each term is (function, target, weight).
qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)
objective_function_terms = [
    (qs, 0.0, 1.0),
    (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (opt.volume_average_beta, BETA_TARGET, BETA_WEIGHT),
    (mercier_window, opt.at_least(MERCIER_MARGIN), MERCIER_WEIGHT),
    (ballooning_rows, 0.0, BALLOONING_WEIGHT),
]

report = opt.EquilibriumReporter(
    ("QS total", qs.total, ".4e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("beta", opt.volume_average_beta, ".3%"), ("mean iota", opt.mean_iota, ".4f"),
    ("max lambda", worst_lambda, "+.3e"), ("min PHIEDGE^2 DMerc", minimum_mercier, "+.3e"))
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

print("Running the equilibrium solve")
equilibrium = opt.solve_equilibrium(inp, verbose=not ci_smoke)
report("seed", equilibrium)

# Every stage shares one resolution, so one problem at the largest max_mode
# serves them all: problem.subproblem() frees only the stage's harmonics and
# every jitted residual and Jacobian is compiled once.
mpol = max(max(MAX_MODES) + 2, MINIMUM_MPOL)
inp = replace(inp, delt=0.5).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
problem = opt.VmecProblem.from_tuples(
    inp, objective_function_terms, max_mode=max(MAX_MODES), use_ess=True,
    ess_alpha=ESS_ALPHA, restart_from=equilibrium,
    progress=not ci_smoke, evaluation_progress=not ci_smoke)
monitor.problem = problem
x = problem.x0
for max_mode, max_nfev in zip(MAX_MODES, MAX_NFEV):
    print(f"\n===== QA + ballooning stage, max_mode = {max_mode} =====")
    stage = problem.subproblem(max_mode=max_mode, x=x)
    step = PARAMETER_STEP * stage.scales
    result = least_squares(
        stage.residual, stage.x0, jac=stage.residual_jac, x_scale=step,
        bounds=(stage.x0 - MAX_PARAMETER_CHANGE * step,
                stage.x0 + MAX_PARAMETER_CHANGE * step),
        max_nfev=max_nfev, ftol=1e-6, xtol=1e-10, verbose=2, callback=monitor)
    x = stage.embed(result.x)
    inp = problem.input_from_x(x)
    equilibrium = problem.equilibrium_from_x(x)
    report(f"mode {max_mode}", equilibrium)

### Check the result ##########################################################

# The physics certificate is the resolved solve, not the optimizer's grid:
# ballooning is radially stiff, so the same normalized radii are re-read at
# FINAL_NS.
final_input = replace(inp, ns_array=np.array([FINAL_NS]),
                      ftol_array=np.array([FINAL_FTOL]),
                      niter_array=np.array([FINAL_NITER]))
print("Running the equilibrium solve")
final_equilibrium = opt.solve_equilibrium(
    final_input, initial_state=equilibrium.solution, verbose=not ci_smoke,
    raise_on_max_iterations=True)

### Print, plot and save ######################################################

final = report("final", final_equilibrium)
print(f"Running the seed equilibrium at NS = {FINAL_NS}")
seed_input = replace(seed_input, ns_array=np.array([FINAL_NS]),
                     ftol_array=np.array([FINAL_FTOL]),
                     niter_array=np.array([FINAL_NITER]))
seed_equilibrium = opt.solve_equilibrium(
    seed_input, verbose=not ci_smoke, raise_on_max_iterations=True)
seed = report("seed, same grid", seed_equilibrium)



seed_lambda, final_lambda = seed["max lambda"], final["max lambda"]
print(f"\nOn one grid (NS = {FINAL_NS}), same field lines, seed -> final:\n"
      f"max lambda {seed_lambda:+.4e} -> {final_lambda:+.4e} "
      f"({'stable' if final_lambda < 0.0 else 'still unstable'})\n"
      f"QS total {seed['QS total']:.4e} -> {final['QS total']:.4e}, "
      f"aspect {seed['aspect']:.4f} -> {final['aspect']:.4f}\n"
      f"min PHIEDGE^2 DMerc {seed['min PHIEDGE^2 DMerc']:+.3e} -> "
      f"{final['min PHIEDGE^2 DMerc']:+.3e}, "
      f"beta {seed['beta']:.3%} -> {final['beta']:.3%}")
print("lambda per surface on the default lines (20 turns, 1281 points), seed -> final:")
for s_value, before, after in zip(BALLOONING_S, surface_lambda(seed_equilibrium),
                                  surface_lambda(final_equilibrium)):
    print(f"lambda at s = {s_value:.2f}: {before:+.3e} -> {after:+.3e}")

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}")
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}")
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}")
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}")
