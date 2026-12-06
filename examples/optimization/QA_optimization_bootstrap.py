#!/usr/bin/env python
"""Optimize a finite-beta QA boundary against a self-consistent bootstrap current.

The current profile is not prescribed and then forgotten: a Picard loop
alternates hot-restarted VMEC solves with Redl bootstrap fits until the two
agree, and the optimization that follows varies a stage-refined current spline
alongside the boundary, with the Redl mismatch as a residual row. Mercier and
resistive-interchange rows act on the dimensionless criteria
PHIEDGE**2 DMerc and PHIEDGE**2 D_R over the window s >= STABILITY_MIN_S, and
the reported extrema are taken over that same window on every radial grid.

The kinetic profiles are the Landreman-Buller-Drevlak forms, ne = n0 (1 - s^5)
and Te = Ti = T0 (1 - s); one seed solve calibrates their amplitude to the
requested volume-average beta for this field scale.
"""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt
from vmex.core.bootstrap import (ELEMENTARY_CHARGE, KineticProfiles,
                                 RedlBootstrapMismatch, self_consistent_bootstrap,
                                 trapped_fraction_from_state, vmec_j_dot_B)

# Number of field periods, and the seed deck the boundary is shaped from:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"

# Seed boundary: a circular cross-section of this minor radius, plus a
# rotating-ellipse perturbation that gives the optimizer a QA basin:
SEED_MINOR_RADIUS = 0.20
SEED_PERTURBATION = 0.10

# Pressure the profiles are calibrated to, and the weight of the beta residual,
# which is relative because the target is small:
TARGET_BETA = 0.025
BETA_WEIGHT = 1.0 / TARGET_BETA**2

# Flux surfaces the quasisymmetry and bootstrap residuals are evaluated on:
SURFACES = np.linspace(0.1, 0.9, 8)

# Mode ladder: highest boundary mode number varied in each stage, the residual
# evaluations each stage may spend, and the optimized I'(s) spline knots:
MAX_MODES = [1, 2]
MAX_NFEV = [6, 16]
N_CURRENT_SPLINE = [6, 8]

# Targets:
ASPECT_TARGET = 6.0
IOTA_FLOOR = 0.42                 # minimum |iota| over the profile

# Stability rows. VMEC's DMerc and D_R are per unit toroidal flux squared, so
# PHIEDGE**2 * DMerc is the dimensionless criterion in s, O(1e-2) here; the
# weight and margin below act on that form. Each row is a one-sided
# limit, zero on a stable surface. Below STABILITY_MIN_S the finite-difference DMerc is a
# cancellation of DWell and DGeod, each O(1e3) there, and its sign follows the
# grid (the first interior surface of the 71-surface grid reads -1.3e3 while
# its neighbours read +65 and +27), so rows and reported extrema both start at
# STABILITY_MIN_S. Reported extrema are the same dimensionless quantities.
# At the other end the criterion is resolved and genuinely negative in a thin
# layer: on the optimized boundary PHIEDGE**2 DMerc crosses zero at s = 0.977
# and reaches -9e-4 at s = 0.986, and NS = 51, 71, 101 and 141 agree on the
# crossing to 0.003, so it is not a finite-difference artifact. There p' -> 0
# and the well term (Mercier's D_W) falls faster than the current terms
# (Greene, Comments Plasma Phys. Control. Fusion 17 (1997) 389). The stage grid
# (NS = 31) ends at s = 0.967 and does not see the layer; adding the edge
# extrapolation as a row (weights 30 and 100) did not remove it either:
STABILITY_WEIGHT = 30.0
STABILITY_MARGIN = 2.0e-3
STABILITY_MIN_S = 0.1

# Picard loop that makes the seed current self-consistent:
PICARD_ITERATIONS = 8
PICARD_TOLERANCE = 1e-3
REDL_N_LAMBDA = 32

# Step control. Boundary coefficients move in metres; the current dofs are
# dimensionless, so they carry their own optimizer scale:
PARAMETER_STEP = 0.02
CURRENT_PARAMETER_STEP = 0.05
MAX_PARAMETER_CHANGE = 10.0       # per-stage box guardrail, in scaled step units
VARY_MAJOR_RADIUS = False         # True optimizes RBC(0,0) instead of fixing it

# Equilibrium resolution: poloidal and toroidal mode numbers are max_mode + 2,
# but never below MINIMUM_MPOL:
MINIMUM_MPOL = 5

# Verification solve of the optimized boundary:
FINAL_NS = 71
FINAL_FTOL = 1e-14
FINAL_NITER = 8000

# Every output file name contains this:
OUTPUT_NAME = "QA_bootstrap_optimized"
CURRENT_FIGURE = "QA_bootstrap_current.png"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    SURFACES = np.linspace(0.2, 0.8, 4)
    MAX_MODES, MAX_NFEV, N_CURRENT_SPLINE = [1], [4], [4]
    PICARD_ITERATIONS, REDL_N_LAMBDA = 2, 12
    FINAL_NS, FINAL_FTOL = 31, 1e-10

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

# VmecInput is frozen, so copy its arrays before shaping the seed boundary.
inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = SEED_MINOR_RADIUS
rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = SEED_PERTURBATION, -SEED_PERTURBATION

# The Landreman-Buller-Drevlak profiles. Their product gives p = 2 e ne Te;
# AM below is (1 - s)(1 - s^5), matching that shape.
n0 = 3.0e20 * (TARGET_BETA / 0.05) ** (1 / 3)
T0 = 15.0e3 * (TARGET_BETA / 0.05) ** (2 / 3)
am = np.zeros(21)
am[[0, 1, 5, 6]] = [1.0, -1.0, -1.0, 1.0]
ac = np.zeros(21)
ac[0] = 1.0
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5, pmass_type="power_series", am=am,
              pres_scale=2 * ELEMENTARY_CHARGE * n0 * T0, ncurr=1,
              pcurr_type="power_series", ac=ac, curtor=0.0)

# One seed solve calibrates the profile amplitude to the requested beta.
print("Running the equilibrium solve", flush=True)
seed = opt.solve_equilibrium(inp)
profile_scale = TARGET_BETA / float(seed.wout.betatotal)
n0 *= profile_scale ** (1 / 3)
T0 *= profile_scale ** (2 / 3)
inp = replace(inp, pres_scale=inp.pres_scale * profile_scale)
inp = replace(inp, tvolume=vj.boundary_volume(inp), lvolume_rfix=True)  # hold the seed plasma volume

# These polynomials provide ne(s), Te(s) and Ti(s) to the Redl model. The
# Picard loop leaves the prescribed pressure and boundary shape unchanged and
# updates the current profile (I'(s), CURTOR) to the bootstrap response.
profiles = KineticProfiles(n0 * np.array([1, 0, 0, 0, 0, -1]),
                           T0 * np.array([1, -1]), T0 * np.array([1, -1]))
picard = self_consistent_bootstrap(inp, profiles, 0, n_iter=PICARD_ITERATIONS,
                                   tol=PICARD_TOLERANCE, degree=N_CURRENT_SPLINE[0] - 1,
                                   s_eval=SURFACES, verbose=not ci_smoke)
inp, equilibrium = picard.input, picard.equilibrium

### Set up the objective ######################################################

def stability_window(profile):
    """Interior surfaces with s >= STABILITY_MIN_S, on any radial grid."""
    s = np.linspace(0.0, 1.0, profile.shape[0])
    return profile[(s >= STABILITY_MIN_S) & (s < s[-1])]


def minimum_dmerc(equilibrium_state, solver_context):
    """Minimum of PHIEDGE**2 DMerc over the stability window."""
    return stability_window(PHIEDGE**2 * opt.d_merc_state(equilibrium_state, solver_context)).min()


def maximum_dr(equilibrium_state, solver_context):
    """Maximum of PHIEDGE**2 D_R over the stability window."""
    return stability_window(PHIEDGE**2 * opt.glasser_d_r_state(equilibrium_state, solver_context)).max()


PHIEDGE = float(inp.phiedge)

# Each term is (function, target, weight).
bootstrap = RedlBootstrapMismatch(profiles, helicity_n=0, surfaces=SURFACES,
                                  n_lambda=REDL_N_LAMBDA)
qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)
objective_function_terms = [
    (qs, 0.0, 1.0), (bootstrap, 0.0, 1.0),
    (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (opt.min_abs_iota, opt.at_least(IOTA_FLOOR), 10.0),
    (opt.volume_average_beta, TARGET_BETA, BETA_WEIGHT),
    *opt.stability_terms(inp, margin=STABILITY_MARGIN, weight=STABILITY_WEIGHT,
                         from_s=STABILITY_MIN_S),
]

report = opt.EquilibriumReporter(
    ("QS", qs.total, ".4e"), ("f_boot", bootstrap.total, ".4e"),
    ("beta", opt.volume_average_beta, ".3%"), ("aspect", opt.aspect_ratio, ".3f"),
    ("min |iota|", opt.min_abs_iota, ".3f"), ("min DMerc", minimum_dmerc, ".2e"),
    ("max DR", maximum_dr, ".2e"))
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

report("self-consistent seed", equilibrium)
for max_mode, max_nfev, n_spline in zip(MAX_MODES, MAX_NFEV, N_CURRENT_SPLINE):
    print(f"\n===== QA bootstrap stage, max_mode = {max_mode} =====", flush=True)
    mpol = max(max_mode + 2, MINIMUM_MPOL)
    inp = inp.change_resolution(mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6,
                                nzeta=2 * mpol + 4)
    inp = opt.resample_current_profile(inp, n_spline)
    # A RuntimeWarning about uncertified Jacobian columns is expected once the
    # optimizer leaves the seed and needs no action; see examples/README.md.
    problem = opt.VmecProblem.from_tuples(
        inp, objective_function_terms,
        max_mode=max_mode,
        current_dofs=n_spline - 1, vary_major_radius=VARY_MAJOR_RADIUS,
        use_ess=True, restart_from=equilibrium, progress=not ci_smoke)
    print(f"dof_names = {problem.dof_names}", flush=True)
    monitor.problem = problem
    step = PARAMETER_STEP * problem.scales
    step[-n_spline:] = CURRENT_PARAMETER_STEP  # n-1 spline shapes plus CURTOR
    result = least_squares(
        problem.residual, problem.x0, jac=problem.residual_jac, x_scale=step,
        bounds=(problem.x0 - MAX_PARAMETER_CHANGE * step,
                problem.x0 + MAX_PARAMETER_CHANGE * step),
        max_nfev=max_nfev, ftol=1e-6, xtol=1e-10, verbose=2, callback=monitor)
    inp = problem.input_from_x(result.x)
    equilibrium = problem.equilibrium_from_x(result.x)
    report(f"mode {max_mode}", equilibrium)

### Check the result ##########################################################

# The optimizer's grid is not the certificate: re-solve the optimized boundary
# on a finer radial grid to a tighter tolerance and quote that.
final_input = replace(inp, ns_array=np.array([FINAL_NS]),
    ftol_array=np.array([FINAL_FTOL]), niter_array=np.array([FINAL_NITER]))
print("Running the equilibrium solve", flush=True)
final_equilibrium = opt.solve_equilibrium(final_input, initial_state=equilibrium.solution,
    verbose=not ci_smoke, raise_on_max_iterations=True)

### Print, plot and save ######################################################

report("final", final_equilibrium)
# The equilibrium <J.B> from the MHD identity and the effective trapped
# fraction, the two geometric inputs of the Redl bootstrap formula:
jdotb = vmec_j_dot_B(final_equilibrium.state, final_equilibrium.runtime)
f_trapped = trapped_fraction_from_state(final_equilibrium.state, final_equilibrium.runtime)
print(f"<J.B> on s = 0.05..0.95 [A T/m^2]: {np.array2string(np.asarray(jdotb), precision=3)}", flush=True)
print(f"effective trapped fraction at the edge: {float(f_trapped[-1]):.3f}", flush=True)

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}", flush=True)
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}", flush=True)
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}", flush=True)
vj.plot_bootstrap_current(CURRENT_FIGURE, final_equilibrium, bootstrap)
print(f"Wrote {CURRENT_FIGURE}", flush=True)
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}", flush=True)
