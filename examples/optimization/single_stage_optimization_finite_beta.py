#!/usr/bin/env python
r"""Single-stage fixed-boundary optimization at finite beta with VMEX + ESSOS.

Extends ``single_stage_optimization.py`` to volume-average beta 0.5% with
pressure profile ``p(s) = PRES_SCALE * (1 - s)`` and zero net toroidal current
(``NCURR = 1, CURTOR = 0, AC = 0``). Virtual casing evaluates the plasma's own
boundary field ``B_plasma`` on every trial so the normal-field limit applies to
the total field ``(B_coils + B_plasma).n / |B|``.

The coils are first fitted to the frozen seed boundary, the enclosed toroidal
flux ``PHIEDGE`` is integrated from that fitted field, and ``PRES_SCALE`` is
calibrated to ``TARGET_BETA`` before running the joint boundary-and-coil solve.

Run with ``VMEX_EXAMPLES_CI=1`` for a short smoke pass that reports and exits 0.
Otherwise a run that misses a stated target prints which target failed and exits 1.
"""

from dataclasses import replace
import os
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import vmex as vj
from vmex import optimize as opt
from vmex.core import single_stage as ss

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.surfaces import surfacerzfourier_from_boundary

# Field periods, seed deck, optimization modes, and flux surfaces:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
MAX_MODE = 2
SURFACES = np.linspace(0.05, 1.0, 6)
SEED_MINOR_RADIUS = 0.195
SEED_ELLIPSE = 0.10

# Volume-average beta, power-series pressure profile, and relative check tolerance:
TARGET_BETA = 0.005
PRESSURE_PROFILE = [1.0, -1.0]
BETA_TOLERANCE = 0.1

# Targets verified on the finer post-optimization solve:
IOTA_FLOOR = 0.42
ASPECT_LIMIT = 6.0
NORMAL_FIELD_LIMIT = 0.01
COIL_SURFACE_DISTANCE_LIMIT = 0.15
COIL_DISTANCE_LIMIT = 0.17
CURVATURE_LIMIT = 7.0

# Tighter thresholds given to the one-sided quadratic penalties:
IOTA_CONSTRAINT = 0.43
ASPECT_CONSTRAINT = 5.97
NORMAL_FIELD_CONSTRAINT = 0.008
CURVATURE_OBJECTIVE_LIMIT = 6.9
COIL_DISTANCE_CONSTRAINT = 0.19
COIL_SURFACE_DISTANCE_CONSTRAINT = 0.16

# Initial modular coils:
N_COILS = 3
COIL_ORDER = 4
COIL_MAJOR_RADIUS = 1.0
COIL_MINOR_RADIUS = 0.5
COIL_CURRENT = 2.7e5
N_SEGMENTS = 64
STELLSYM = True

# Coil and constraint penalty weights:
LENGTH_TARGET = 5.5
LENGTH_WEIGHT = 0.5
CURVATURE_WEIGHT = 10.0
COIL_DISTANCE_WEIGHT = 1.0e4
COIL_SURFACE_DISTANCE_WEIGHT = 1.0e4
CONSTRAINT_WEIGHT = 1.0e3
REJECTED_TRIAL_COST = 10.0

# Variable bounds, optimizer budgets, surface grid, and virtual-casing digits:
PARAMETER_BOUND = 3.0
COIL_SCALE = 0.05  # change of a coil Fourier coefficient per unit of its variable
MAXITER = 12
MAX_TRIALS = 35
COIL_FIT_MAXITER = 200
NPHI, NTHETA = 37, 32
VC_DIGITS = 4

# Optional animated GIF of accepted iterates:
MAKE_MOVIE = False
MOVIE_SURFACE_COLOR = "absB"

ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAXITER, MAX_TRIALS, COIL_FIT_MAXITER = 2, 4, 2
    N_SEGMENTS, COIL_ORDER, NPHI, NTHETA = 24, 2, 8, 8

###############################################################################
# End of input parameters.
###############################################################################

started = time.perf_counter()

### Set up the seed boundary and pre-fit coils ################################

inp = vj.VmecInput.from_file(INPUT_FILE)
if inp.lasym:
    raise SystemExit("This example needs a stellarator-symmetric deck (LASYM = F).")
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = SEED_MINOR_RADIUS
rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = SEED_ELLIPSE, -SEED_ELLIPSE
mpol = max(MAX_MODE + 2, 5)
am = np.zeros(21)
am[:len(PRESSURE_PROFILE)] = PRESSURE_PROFILE
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5, pmass_type="power_series", am=am,
              pres_scale=1.0, ncurr=1, curtor=0.0, ac=np.zeros(21)).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
surface_seed = surfacerzfourier_from_boundary(
    jnp.asarray(inp.rbc), jnp.asarray(inp.zbs), NFP, nphi=NPHI, ntheta=NTHETA)

curves0 = CreateEquallySpacedCurves(
    N_COILS, COIL_ORDER, COIL_MAJOR_RADIUS, COIL_MINOR_RADIUS,
    n_segments=N_SEGMENTS, nfp=NFP, stellsym=STELLSYM)
coils_circular = Coils(curves0, np.full(N_COILS, COIL_CURRENT))
x_coils_circular = np.asarray(curves0.dofs).ravel()
coil_scales = np.full(x_coils_circular.size, COIL_SCALE)
coil_penalty = ss.CoilPenalty(
    LENGTH_TARGET, CURVATURE_OBJECTIVE_LIMIT, COIL_DISTANCE_CONSTRAINT,
    COIL_SURFACE_DISTANCE_CONSTRAINT, LENGTH_WEIGHT, CURVATURE_WEIGHT,
    COIL_DISTANCE_WEIGHT, COIL_SURFACE_DISTANCE_WEIGHT)


print("Running single_stage_optimization_finite_beta.py")
coil_fit_vg = ss.make_coil_fit_value_and_grad(
    coils_circular, surface_seed, coil_penalty,
    normal_field_limit=NORMAL_FIELD_CONSTRAINT, constraint_weight=CONSTRAINT_WEIGHT,
    scale=COIL_SCALE)
coil_fit = minimize(
    coil_fit_vg, np.zeros_like(x_coils_circular), jac=True, method="L-BFGS-B",
    bounds=[(-PARAMETER_BOUND, PARAMETER_BOUND)] * x_coils_circular.size,
    options={"maxiter": COIL_FIT_MAXITER, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
x_coils0 = x_coils_circular + coil_scales * coil_fit.x
coils0 = coils_circular.with_dofs(jnp.concatenate((jnp.asarray(x_coils0), coils_circular.dofs_currents)))
print(f"[coil fit] {coil_fit.nit} L-BFGS-B iterations, no equilibrium solves: B.n/B RMS "
      f"= {100 * float(ss.normal_field_rms(coils0, surface_seed)):.3f}% on the seed")

### Calibrate PHIEDGE and pressure, then build the joint problem ##############

# VMEC counts toroidal angle opposite to Cartesian +phi, hence the minus sign.
inp = replace(inp, phiedge=-ss.toroidal_flux(inp, coils0))
beta_at_unit_pressure = float(opt.solve_equilibrium(inp).wout.betatotal)
inp = replace(inp, pres_scale=TARGET_BETA / beta_at_unit_pressure,
              tvolume=vj.boundary_volume(inp), lvolume_rfix=True)
print(f"[flux] PHIEDGE = {inp.phiedge:.6f} Wb from the fitted coils; "
      f"PRES_SCALE = {inp.pres_scale:.1f} Pa for beta {100 * TARGET_BETA:.2f}%")


def relative_beta(equilibrium_state, solver_context):
    return opt.volume_average_beta(equilibrium_state, solver_context) / TARGET_BETA


qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)
plasma_problem = opt.VmecProblem.from_tuples(
    inp, [(qs.residuals_state, 0.0, 1.0), (relative_beta, 1.0, 1.0)], max_mode=MAX_MODE,
    use_ess=True, progress=not ci_smoke)
joint = ss.SingleStageProblem(
    plasma_problem, coils0, coil_penalty, nphi=NPHI, ntheta=NTHETA,
    iota_floor=IOTA_CONSTRAINT, aspect_limit=ASPECT_CONSTRAINT,
    normal_field_limit=NORMAL_FIELD_CONSTRAINT, constraint_weight=CONSTRAINT_WEIGHT,
    vc_digits=VC_DIGITS, coil_scale=COIL_SCALE, rejected_trial_cost=REJECTED_TRIAL_COST,
    term_names=("quasisymmetry", "beta"))
rbc0, zbs0 = plasma_problem.boundary_from_x(plasma_problem.x0)

### Run joint L-BFGS-B optimization ###########################################

print(f"Fixed-boundary VMEX + virtual casing + ESSOS at beta {100 * TARGET_BETA:.2f}%: "
      f"{joint.n_boundary} boundary and {x_coils0.size} coil variables, exact reverse-mode "
      "derivatives")
report = opt.EquilibriumReporter(
    ("QA total", qs.total, ".6e"), ("beta", opt.volume_average_beta, ".4%"),
    ("aspect", opt.aspect_ratio, ".4f"), ("mean iota", opt.mean_iota, ".4f"),
    ("min |iota|", opt.min_abs_iota, ".4f"))
seed_values = report("seed", joint.seed_equilibrium)

u = np.zeros_like(joint.x0)
vj.FunctionProblem.from_functions(u, value_and_grad=joint.value_and_grad).compile_value_and_gradient(
    report_interval=10.0)
initial_value = joint.monitor.records[0].cost
result = minimize(
    joint.value_and_grad, u, jac=True, method="L-BFGS-B", callback=joint.monitor,
    bounds=[(-PARAMETER_BOUND, PARAMETER_BOUND)] * joint.x0.size,
    options={"maxiter": MAXITER, "maxfun": MAX_TRIALS, "maxcor": 20,
             "maxls": 20, "ftol": 1e-12, "gtol": 1e-8})
u, final_value = result.x, float(result.fun)
print(f"[solve] {result.nit} L-BFGS-B iterations, {joint.counts['trials']} trials "
      f"({joint.counts['rejected']} rejected), status {result.status}: {result.message}")
optimization_seconds = time.perf_counter() - started

### Verify on a finer grid, check targets, and save outputs ###################

x_final = joint.x0 + joint.scales * u
_, coils_final = joint.objects_from_x(jnp.asarray(x_final))
final_input, final_equilibrium, surface_final, metrics = ss.evaluate_fixed_boundary_design(
    plasma_problem, x_final[:joint.n_boundary], coils_final, ns=31 if ci_smoke else 101,
    ftol=1.0e-10 if ci_smoke else 1.0e-12, n_unique=N_COILS,
    use_virtual_casing=True, vc_digits=VC_DIGITS, verbose=not ci_smoke)

final_values = report("final", final_equilibrium)
print(f"\nObjective: {initial_value:.6e} -> {final_value:.6e} after "
      f"{result.nit} L-BFGS-B iterations and {joint.counts['trials']} trials")
summary, unmet = ss.build_single_stage_report(
    "single_stage_optimization_finite_beta.py", smoke=ci_smoke,
    optimization_seconds=optimization_seconds, seed=seed_values,
    final_values=final_values, geometry=metrics,
    minimum_iota=metrics["min |iota|"], aspect=metrics["aspect"],
    converged=metrics["verification solve converged"],
    iota_floor=IOTA_FLOOR, aspect_limit=ASPECT_LIMIT,
    coil_surface_distance_limit=COIL_SURFACE_DISTANCE_LIMIT,
    coil_distance_limit=COIL_DISTANCE_LIMIT, curvature_limit=CURVATURE_LIMIT,
    normal_field_rms=metrics["B.n/B RMS"], normal_field_max=metrics["B.n/B max"],
    normal_field_limit=NORMAL_FIELD_LIMIT, normal_field_label="(B_coils + B_plasma).n/B",
    beta=metrics["beta"], target_beta=TARGET_BETA, beta_tolerance=BETA_TOLERANCE,
    convergence_message="the ns=101 verification solve did not converge",
    extra_summary={"coil_fit_iterations": int(coil_fit.nit), "trials": joint.counts["trials"],
                   "lbfgsb_iterations": int(result.nit),
                   "equilibrium_solves": joint.monitor.records[-1].equilibrium_solves,
                   "phiedge": float(inp.phiedge), "pres_scale": float(inp.pres_scale)})
if unmet:
    print("\nThis run did NOT meet its stated targets: " + "; ".join(unmet) + ".")
    if ci_smoke:
        print("Smoke mode caps the budget far below what the targets need; exit status 0.")
else:
    print("\nAll stated targets met.")

surface_initial = surfacerzfourier_from_boundary(rbc0, zbs0, NFP, nphi=60, ntheta=60)
ss.write_single_stage_outputs(
    final_input, final_equilibrium.wout, coils0, coils_final, surface_initial, surface_final,
    joint.monitor, prefix="single_stage_finite_beta", summary=summary,
    summary_path="single_stage_optimization_finite_beta_summary.json",
    objective_title="Finite-beta single-stage objective terms",
    make_movie=MAKE_MOVIE, surface_color=MOVIE_SURFACE_COLOR,
    movie_objects=joint.objects_from_x, x0=joint.x0, scales=joint.scales,
    plasma_problem=plasma_problem, nphi=NPHI, ntheta=NTHETA)
if unmet and not ci_smoke:
    raise SystemExit(1)
