#!/usr/bin/env python
"""Optimize a boundary for quasi-isodynamic confinement at finite beta with one adjoint per gradient.

This minimizes the same weighted sum of squared residuals as the least-squares
example of the same family. The difference is algorithmic: the residual rows
are summed into one scalar before implicit differentiation, so SciPy L-BFGS-B
receives a value and a gradient from one reverse equilibrium adjoint instead of
a residual vector and its full Jacobian.

The scalar form trades objective progress per evaluation for a cheaper cold
start and lower peak memory: at a matched evaluation budget the least-squares
driver reached roughly a 3x lower objective on the same problem, so it remains
the default for objective progress.

The pressure is prescribed, p(s) = PRES_SCALE (1 - s), and the toroidal flux
sets beta.  At zero net current ideal MHD is unchanged by p -> lambda**2 p,
PHIEDGE -> lambda PHIEDGE (the field scales, the geometry does not), so beta
depends on PRES_SCALE / PHIEDGE**2 alone, and B0 = PHIEDGE / (pi a**2) with
<p> = PRES_SCALE / 2 gives

    PHIEDGE = pi a**2 sqrt(mu0 PRES_SCALE / TARGET_BETA),   a = R0 / ASPECT_TARGET.

The seed is scaled to the target aspect ratio and one solve corrects the
estimate. Beta and the aspect ratio then agree at the targets, so the beta row
only absorbs what reshaping does to <B**2> at fixed aspect ratio (10 to 20 per
cent without the row) and no per-stage pressure recalibration is needed.
Holding PHIEDGE while calibrating PRES_SCALE on the seed instead makes the two
rows disagree: at fixed flux beta scales as ASPECT**-4, so the targets are
consistent only at the seed's aspect ratio.
"""

import os
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import vmex as vj
from vmex import optimize as opt
from vmex.core.qi import ConstructedQIResidual
from vmex.core.scaling import input_minor_radius

NFP = 2
TARGET_BETA = 0.01
# Pressure p(s) = PRES_SCALE (1 - s), in pascal.  With TARGET_BETA it sets the
# field, B0 = sqrt(mu0 PRES_SCALE / TARGET_BETA); this value keeps PHIEDGE near
# the seed deck's, where the Mercier and resistive-interchange weights were
# tuned (DMerc scales as PHIEDGE**-2):
PRES_SCALE = 3.0e3
SURFACES = np.linspace(0.1, 0.9, 6)
MAX_MODES = [1, 3]
MAXITER = [8, 8]
ASPECT_TARGET = 8.0
IOTA_FLOOR = 0.51                 # minimum |iota| over the profile
MIRROR_LIMIT = 0.21
ELONGATION_LIMIT = 8.0
MAGNETIC_WELL_FLOOR = None        # a limit on (V'(0) - V'(1)) / V'(0); None drops the row
MAGNETIC_WELL_WEIGHT = 1.0e3
MERCIER = True                    # False drops the Mercier and resistive-interchange rows
STABILITY_MIN_S = 0.2
STABILITY_WEIGHT = 1e-6
EDGE_WEIGHT_FACTOR = 10.0
PARAMETER_STEP = 0.01
MAX_PARAMETER_CHANGE = 3.0
ESS_ALPHA = 1.2                   # smaller values let high Fourier modes move more
MINIMUM_MPOL = 5
VARY_MAJOR_RADIUS = False         # True optimizes RBC(0,0) instead of fixing it
SEED_PERTURBATION = 0.05

# Verification solve of the optimized boundary:
FINAL_NS = 71
FINAL_FTOL = 1e-14
FINAL_NITER = 20000

# Every output file name contains this:
OUTPUT_NAME = "QI_finite_beta_scalar_optimized"
QI_OPTIONS = dict(mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21)
VALIDATION_OPTIONS = dict(mboz=14, nboz=14, nphi=101, nalpha=29, n_bounce=31)

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    SURFACES = np.array([0.25, 0.6, 0.9])
    MAX_MODES, MAXITER, MINIMUM_MPOL = [1], [2], 3
    QI_OPTIONS = dict(mboz=8, nboz=8, nphi=31, nalpha=7, n_bounce=7)
    VALIDATION_OPTIONS = QI_OPTIONS
    FINAL_NS, FINAL_FTOL = 31, 1e-10

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -SEED_PERTURBATION, SEED_PERTURBATION
# Start at the target aspect ratio: scale the cross-section (every m >= 1
# harmonic) about the circular seed axis, which keeps the major radius.
minor_radius = float(inp.rbc[inp.ntor, 0]) / ASPECT_TARGET
scale = minor_radius / input_minor_radius(replace(inp, rbc=rbc, zbs=zbs))
rbc[:, 1:] *= scale
zbs[:, 1:] *= scale

# Beta from the toroidal flux: the closed form, then one correction solve.
mu0 = 4.0e-7 * np.pi
closed_form_phiedge = np.pi * minor_radius**2 * np.sqrt(mu0 * PRES_SCALE / TARGET_BETA)
am = np.zeros(21)
am[:2] = [1.0, -1.0]  # p(s) = PRES_SCALE * (1 - s)
inp = replace(inp, rbc=rbc, zbs=zbs, pmass_type="power_series", am=am,
              pres_scale=PRES_SCALE, phiedge=closed_form_phiedge)
print("Running the equilibrium solve", flush=True)
equilibrium = opt.solve_equilibrium(inp)
closed_form_beta = float(equilibrium.wout.betatotal)
inp = replace(inp, phiedge=closed_form_phiedge * np.sqrt(closed_form_beta / TARGET_BETA))
# Hold the seed's plasma volume at fixed major radius (TVOLUME with
# LVOLUME_RFIX), so the optimizer cannot change the plasma size:
inp = replace(inp, tvolume=vj.boundary_volume(inp), lvolume_rfix=True)
print("Running the equilibrium solve", flush=True)
equilibrium = opt.solve_equilibrium(inp, initial_state=equilibrium.solution)
print(f"PHIEDGE: closed form {closed_form_phiedge:.6f} Wb gives beta "
      f"{closed_form_beta:.4%}; corrected {inp.phiedge:.6f} Wb gives beta "
      f"{float(equilibrium.wout.betatotal):.4%}", flush=True)

stability_s = np.linspace(0.0, 1.0, int(inp.ns_array[-1]))[2:-1]
stability_weights = np.where(
    stability_s >= STABILITY_MIN_S,
    STABILITY_WEIGHT * (1.0 + (EDGE_WEIGHT_FACTOR - 1.0) * stability_s**4), 0.0)


def iota_floor(state, runtime):
    return jnp.maximum(IOTA_FLOOR - opt.min_abs_iota(state, runtime), 0.0)


def mirror_excess(state, runtime):
    return jnp.maximum(opt.mirror_ratio(state, runtime) - MIRROR_LIMIT, 0.0)


def elongation_excess(state, runtime):
    return jnp.maximum(opt.max_elongation(state, runtime) - ELONGATION_LIMIT, 0.0)


### Set up the objective ######################################################


qi = ConstructedQIResidual(SURFACES, **QI_OPTIONS)
objective_terms = [
    (qi, 0.0, 10.0), (opt.aspect_ratio, ASPECT_TARGET, 0.01),
    (iota_floor, 0.0, 10.0), (mirror_excess, 0.0, 10.0),
    (elongation_excess, 0.0, 10.0),
    # The aspect-ratio row is deliberately light, so this row is what holds beta
    # (at fixed flux beta scales as ASPECT**-4); it carries the QI row's weight.
    (opt.volume_average_beta, TARGET_BETA, 10.0 / TARGET_BETA**2)]
if MAGNETIC_WELL_FLOOR is not None:
    objective_terms.append((opt.magnetic_well, opt.at_least(MAGNETIC_WELL_FLOOR),
                            MAGNETIC_WELL_WEIGHT))
if MERCIER:
    objective_terms += [(opt.mercier_stability_residual, 0.0, stability_weights),
                        (opt.glasser_stability_residual, 0.0, stability_weights)]

report = opt.EquilibriumReporter(
    ("constructed QI", qi.total, ".4e"),
    ("beta", opt.volume_average_beta, ".3%"),
    ("aspect", opt.aspect_ratio, ".3f"),
    ("min |iota|", opt.min_abs_iota, ".3f"),
    ("mirror", opt.mirror_ratio, ".3f"))
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

def loss(state, runtime, terms=objective_terms):
    """The scalar that is differentiated: 0.5 * r.T @ r over all residual rows."""
    rows = opt.residuals_from_tuples(state, runtime, terms)
    return 0.5 * jnp.vdot(rows, rows)


# Stages that share a boundary resolution share one problem, built at the
# group's largest max_mode; problem.subproblem() frees one stage's harmonics
# and holds the rest, so the value-and-gradient graph compiles once per group.
resolution_of = {max_mode: max(max_mode + 2, MINIMUM_MPOL) for max_mode in MAX_MODES}
problem, mpol = None, None
for max_mode, maxiter in zip(MAX_MODES, MAXITER):
    print(f"\n===== scalar finite-beta QI stage, max_mode = {max_mode} =====", flush=True)
    if resolution_of[max_mode] != mpol:
        mpol = resolution_of[max_mode]
        inp = replace(inp, delt=0.5).change_resolution(
            mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
        problem = opt.VmecProblem.from_loss(
            inp, loss, max_mode=max(m for m in MAX_MODES if resolution_of[m] == mpol),
            vary_major_radius=VARY_MAJOR_RADIUS,
            use_ess=True, ess_alpha=ESS_ALPHA, restart_from=equilibrium,
            progress=not ci_smoke, evaluation_progress=not ci_smoke)
        x = problem.x0
        monitor.problem = problem
        if not ci_smoke:
            problem.compile_value_and_gradient()
    stage = problem.subproblem(max_mode=max_mode, x=x)
    print(f"dof_names = {stage.dof_names}", flush=True)

    # SciPy works in dimensionless increments y, with x = x0 + step * y, so
    # every coefficient moves on a similar scale.
    x0 = stage.x0
    step = PARAMETER_STEP * stage.scales

    def value_and_gradient(y):
        """What SciPy calls.  The monitor caches it, so its callback never re-solves."""
        value, gradient = stage.value_and_grad(x0 + step * y)
        return monitor.cache_evaluation(x0 + step * y, value, step * gradient)

    def record(intermediate_result):
        """SciPy callback: one monitor row per accepted iterate."""
        monitor({"x": x0 + step * intermediate_result.x, "fun": intermediate_result.fun})

    initial_value = float(value_and_gradient(np.zeros_like(x0))[0])
    print("Starting optimization", flush=True)
    result = minimize(
        value_and_gradient, np.zeros_like(x0), jac=True, method="L-BFGS-B",
        bounds=[(-MAX_PARAMETER_CHANGE, MAX_PARAMETER_CHANGE)] * x0.size,
        callback=record,
        options={"maxiter": maxiter, "gtol": 1e-6, "ftol": 1e-12,
                 "maxls": 20, "maxcor": 20})
    print(f"scalar cost: {initial_value:.12e} -> {float(result.fun):.12e}", flush=True)
    x = stage.embed(x0 + step * result.x)
    inp = problem.input_from_x(x)
    equilibrium = problem.equilibrium_from_x(x)
    report(f"mode {max_mode}", equilibrium)

### Check the result ##########################################################

# The optimizer's grid is not the certificate: re-solve the optimized boundary
# on a finer radial grid to a tighter tolerance and quote that.
final_input = replace(
    inp, ns_array=np.array([FINAL_NS]), ftol_array=np.array([FINAL_FTOL]),
    niter_array=np.array([FINAL_NITER]))
print("Running the equilibrium solve", flush=True)
final_equilibrium = opt.solve_equilibrium(
    final_input, initial_state=equilibrium.solution,
    verbose=not ci_smoke, raise_on_max_iterations=True)
qi_final = report("final", final_equilibrium)["constructed QI"]
qi_validation = ConstructedQIResidual(SURFACES, **VALIDATION_OPTIONS)
print(f"QI total {qi_final:.3e}; independent fine-grid validation "
      f"{float(qi_validation.total(final_equilibrium)):.3e}", flush=True)

### Print, plot and save ######################################################

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}", flush=True)
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}", flush=True)
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}", flush=True)
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}", flush=True)
