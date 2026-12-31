#!/usr/bin/env python
r"""Single-stage fixed-boundary optimization with the targets as constraints.

Solves the same joint plasma-and-coil problem as ``single_stage_optimization.py``
with the rotational-transform floor, aspect-ratio limit, and normal-field limit
enforced by a Powell-Hestenes-Rockafellar augmented Lagrangian rather than fixed
quadratic penalties.

Each outer stage runs one bounded L-BFGS-B solve at fixed multipliers, then
updates the multipliers directly from the multiplier gradient and grows the
penalty only if the constraint violation did not shrink by at least 4x.

Run with ``VMEX_EXAMPLES_CI=1`` for a short smoke pass that reports and exits 0.
Otherwise a run that misses a stated target prints which target failed and exits 1.
"""

from dataclasses import replace
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import vmex as vj
from vmex import optimize as opt
from vmex.core import single_stage as ss

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.surfaces import surfacerzfourier_from_boundary

# Field periods, seed deck, optimization modes, flux surfaces, and seed shape:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
MAX_MODE = 2
SURFACES = np.linspace(0.05, 1.0, 6)
SEED_MINOR_RADIUS = 0.195
SEED_ELLIPSE = 0.10

# Targets verified on the finer post-optimization solve:
IOTA_FLOOR = 0.42
ASPECT_LIMIT = 6.0
NORMAL_FIELD_LIMIT = 0.01
COIL_SURFACE_DISTANCE_LIMIT = 0.15
COIL_DISTANCE_LIMIT = 0.17
CURVATURE_LIMIT = 7.0

# Constraints given to the augmented Lagrangian:
IOTA_CONSTRAINT = 0.43
ASPECT_CONSTRAINT = 5.97
NORMAL_FIELD_CONSTRAINT = 0.008
CURVATURE_OBJECTIVE_LIMIT = 6.9

# Initial modular coils:
N_COILS = 3
COIL_ORDER = 4
COIL_MAJOR_RADIUS = 1.0
COIL_MINOR_RADIUS = 0.5
COIL_CURRENT = 2.7e5
N_SEGMENTS = 64
STELLSYM = True

# Coil geometry weights and augmented-Lagrangian schedule:
LENGTH_TARGET = 5.5
LENGTH_WEIGHT = 0.5
CURVATURE_WEIGHT = 10.0
COIL_DISTANCE_WEIGHT = 1.0e3
COIL_SURFACE_DISTANCE_WEIGHT = 1.0e3
PENALTY_START = 10.0
PENALTY_GROWTH = 10.0
PENALTY_MAX = 1.0e6
CONSTRAINT_TOLERANCE = 1.0e-3

# Variable bounds, optimizer budgets, surface grid, and optional movie:
PARAMETER_BOUND = 3.0
MAX_STAGES = 8
STAGE_MAXITER = 25
MAX_TRIALS = 120
COIL_FIT_MAXITER = 200
NPHI, NTHETA = 37, 32
MAKE_MOVIE = False
MOVIE_SURFACE_COLOR = "absB"

ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAX_STAGES, STAGE_MAXITER, MAX_TRIALS, COIL_FIT_MAXITER = 1, 1, 4, 2
    N_SEGMENTS, COIL_ORDER, NPHI, NTHETA = 24, 2, 8, 8

###############################################################################
# End of input parameters.
###############################################################################

started = time.perf_counter()

### Set up the equilibrium and initial coils ##################################

inp = vj.VmecInput.from_file(INPUT_FILE)
if inp.lasym:
    raise SystemExit("This example needs a stellarator-symmetric deck (LASYM = F).")
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = SEED_MINOR_RADIUS
rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = SEED_ELLIPSE, -SEED_ELLIPSE
mpol = max(MAX_MODE + 2, 5)
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)

qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)
plasma_problem = opt.VmecProblem.from_tuples(
    inp, [(qs.residuals_state, 0.0, 1.0)], max_mode=MAX_MODE,
    use_ess=True, progress=not ci_smoke)

curves0 = CreateEquallySpacedCurves(
    N_COILS, COIL_ORDER, COIL_MAJOR_RADIUS, COIL_MINOR_RADIUS,
    n_segments=N_SEGMENTS, nfp=NFP, stellsym=STELLSYM)
coils0 = Coils(curves0, np.full(N_COILS, COIL_CURRENT))

x_boundary0 = plasma_problem.x0
rbc0, zbs0 = plasma_problem.boundary_from_x(x_boundary0)
x_coils0 = np.asarray(curves0.dofs).ravel()
x0 = np.concatenate([x_boundary0, x_coils0])
scales = np.concatenate([0.02 * plasma_problem.scales, np.full(x_coils0.size, 0.05)])
n_boundary = x_boundary0.size


def objects_from_x(x):
    rbc_x, zbs_x = plasma_problem.boundary_from_x(x[:n_boundary])
    surface = surfacerzfourier_from_boundary(rbc_x, zbs_x, NFP, nphi=NPHI, ntheta=NTHETA)
    coils = coils0.with_dofs(jnp.concatenate((x[n_boundary:], coils0.dofs_currents)))
    return surface, coils


### Set up the augmented-Lagrangian objective #################################

coil_penalty = ss.CoilPenalty(
    LENGTH_TARGET, CURVATURE_OBJECTIVE_LIMIT, COIL_DISTANCE_LIMIT,
    COIL_SURFACE_DISTANCE_LIMIT, LENGTH_WEIGHT, CURVATURE_WEIGHT,
    COIL_DISTANCE_WEIGHT, COIL_SURFACE_DISTANCE_WEIGHT)


def augmented_lagrangian(constraints, multipliers, penalty):
    shifted = jnp.maximum(multipliers - penalty * constraints, 0.0)
    return jnp.sum(shifted**2 - multipliers**2) / (2.0 * penalty)


def plasma_objective(u, multipliers, penalty):
    x = jnp.asarray(x0) + jnp.asarray(scales) * u
    return plasma_problem.jax_objective_from_state(
        x[:n_boundary],
        lambda state, ctx: augmented_lagrangian(jnp.stack([
            opt.min_abs_iota(state, ctx) / IOTA_CONSTRAINT - 1.0,
            1.0 - opt.aspect_ratio(state, ctx) / ASPECT_CONSTRAINT]),
            multipliers[:2], penalty),
        n_extra_terms=1)


def coil_objective(u, multipliers, penalty):
    surface, coils = objects_from_x(jnp.asarray(x0) + jnp.asarray(scales) * u)
    costs = coil_penalty(coils, surface)
    normal_field = 1.0 - ss.normal_field_rms(coils, surface) / NORMAL_FIELD_CONSTRAINT
    return (jnp.sum(costs) + augmented_lagrangian(normal_field[None], multipliers[2:], penalty),
            costs)


plasma_value_and_grad = jax.jit(jax.value_and_grad(plasma_objective, argnums=(0, 1), has_aux=True))
coil_value_and_grad = jax.jit(jax.value_and_grad(coil_objective, argnums=(0, 1), has_aux=True))
multipliers, penalty, next_multipliers = np.zeros(3), PENALTY_START, {}

monitor = opt.OptimizationMonitor(plasma_problem)
counts, cached = {"trials": 0}, {}
COIL_TERMS = ("coil length", "coil curvature", "coil separation", "coil-surface separation")


def value_and_grad(u):
    u = np.asarray(u, dtype=float)
    key = (u.tobytes(), multipliers.tobytes(), float(penalty))
    if cached.get("key") == key:
        return cached["value"], cached["gradient"].copy()
    counts["trials"] += 1
    args = (jnp.asarray(u), jnp.asarray(multipliers), jnp.asarray(penalty))
    (plasma_value, (qs_rows, plasma_penalty)), (plasma_gradient, d_plasma) = \
        plasma_value_and_grad(*args)
    (coil_value, coil_costs), (coil_gradient, d_coil) = coil_value_and_grad(*args)
    next_multipliers[u.tobytes()] = np.maximum(
        multipliers + penalty * (np.asarray(d_plasma) + np.asarray(d_coil)), 0.0)
    qs_rows = np.asarray(qs_rows)
    terms = {"quasisymmetry": 0.5 * float(qs_rows @ qs_rows),
             "iota and aspect constraints": float(np.asarray(plasma_penalty)[0])}
    terms.update(zip(COIL_TERMS, map(float, np.asarray(coil_costs))))
    value, gradient = monitor.cache_evaluation(
        u, plasma_value + coil_value, plasma_gradient + coil_gradient, terms)
    cached.update(key=key, value=value, gradient=gradient)
    return value, gradient.copy()


### Run coil pre-fit and outer augmented-Lagrangian stages ####################

print("Running single_stage_optimization_augmented_lagrangian.py")
print(f"Fixed-boundary VMEX + ESSOS: {n_boundary} boundary and {x_coils0.size} coil "
      "variables, exact reverse-mode derivatives")
report = opt.EquilibriumReporter(
    ("QA total", qs.total, ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("mean iota", opt.mean_iota, ".4f"), ("min |iota|", opt.min_abs_iota, ".4f"))
seed_values = report("seed", plasma_problem.equilibrium_from_x(x_boundary0))

fit_multipliers = jnp.asarray([0.0, 0.0, PENALTY_START])


def coil_fit_value_and_grad(u):
    (value, _), (gradient, _) = coil_value_and_grad(
        jnp.asarray(u), fit_multipliers, jnp.asarray(PENALTY_START))
    return float(value), np.asarray(gradient)


coil_fit = minimize(
    coil_fit_value_and_grad, np.zeros_like(x0), jac=True, method="L-BFGS-B",
    bounds=[(0.0, 0.0)] * n_boundary + [(-PARAMETER_BOUND, PARAMETER_BOUND)] * x_coils0.size,
    options={"maxiter": COIL_FIT_MAXITER, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
surface_seed, coils_fit = objects_from_x(jnp.asarray(x0 + scales * coil_fit.x))
print(f"[coil fit] {coil_fit.nit} L-BFGS-B iterations, no equilibrium solves: B.n/B RMS "
      f"= {100 * float(ss.normal_field_rms(coils_fit, surface_seed)):.3f}% on the seed")

u = coil_fit.x
vj.FunctionProblem.from_functions(u, value_and_grad=value_and_grad).compile_value_and_gradient(
    report_interval=10.0)
initial_value = monitor.records[0].cost
bounds = [(-PARAMETER_BOUND, PARAMETER_BOUND)] * x0.size
previous_violation, stages, iterations, final_value = np.inf, 0, 0, initial_value
for stage in range(MAX_STAGES):
    if counts["trials"] >= MAX_TRIALS:
        break
    result = minimize(value_and_grad, u, jac=True, method="L-BFGS-B", bounds=bounds,
                      callback=monitor,
                      options={"maxiter": STAGE_MAXITER,
                               "maxfun": MAX_TRIALS - counts["trials"], "maxcor": 20,
                               "maxls": 20, "ftol": 1e-12, "gtol": 1e-8})
    u, final_value = result.x, float(result.fun)
    stages, iterations = stages + 1, iterations + int(result.nit)
    if u.tobytes() not in next_multipliers:
        value_and_grad(u)
    updated = next_multipliers[u.tobytes()]
    violation = float(np.max(np.abs(updated - multipliers))) / penalty
    print(f"[stage {stage + 1}] {result.nit} L-BFGS-B iterations, "
          f"{counts['trials']} trials, violation = {violation:.3e}, multipliers = "
          f"{np.array2string(updated, precision=4)}, penalty = {penalty:.1e}")
    multipliers = updated
    if violation <= CONSTRAINT_TOLERANCE and result.status != 1:
        break
    if violation > 0.25 * previous_violation:
        penalty = min(PENALTY_GROWTH * penalty, PENALTY_MAX)
    previous_violation = violation
optimization_seconds = time.perf_counter() - started

### Verify on a finer grid, check targets, and save outputs ###################

x_final = x0 + scales * u
_, coils_final = objects_from_x(jnp.asarray(x_final))
final_input, final_equilibrium, surface_final, metrics = ss.evaluate_fixed_boundary_design(
    plasma_problem, x_final[:n_boundary], coils_final, ns=31 if ci_smoke else 101,
    ftol=1.0e-10 if ci_smoke else 1.0e-12, n_unique=N_COILS, verbose=not ci_smoke)

final_values = report("final", final_equilibrium)
print(f"\nObjective: {initial_value:.6e} -> {final_value:.6e} after {stages} "
      f"augmented-Lagrangian stages, {iterations} L-BFGS-B iterations and "
      f"{counts['trials']} trials")
summary, unmet = ss.build_single_stage_report(
    "single_stage_optimization_augmented_lagrangian.py", smoke=ci_smoke,
    optimization_seconds=optimization_seconds, seed=seed_values,
    final_values=final_values, geometry=metrics,
    minimum_iota=metrics["min |iota|"], aspect=metrics["aspect"],
    converged=metrics["verification solve converged"],
    iota_floor=IOTA_FLOOR, aspect_limit=ASPECT_LIMIT,
    coil_surface_distance_limit=COIL_SURFACE_DISTANCE_LIMIT,
    coil_distance_limit=COIL_DISTANCE_LIMIT, curvature_limit=CURVATURE_LIMIT,
    normal_field_rms=metrics["B.n/B RMS"], normal_field_max=metrics["B.n/B max"],
    normal_field_limit=NORMAL_FIELD_LIMIT,
    convergence_message="the ns=101 verification solve did not converge",
    extra_summary={"coil_fit_iterations": int(coil_fit.nit), "trials": counts["trials"],
                   "stages": stages, "lbfgsb_iterations": iterations,
                   "equilibrium_solves": monitor.records[-1].equilibrium_solves})
if unmet:
    print("\nThis run did NOT meet its stated targets: " + "; ".join(unmet) + ".")
    if ci_smoke:
        print("Smoke mode caps the budget far below what the targets need; exit status 0.")
else:
    print("\nAll stated targets met.")

surface_initial = surfacerzfourier_from_boundary(rbc0, zbs0, NFP, nphi=60, ntheta=60)
ss.write_single_stage_outputs(
    final_input, final_equilibrium.wout, coils0, coils_final, surface_initial, surface_final,
    monitor, prefix="single_stage_augmented_lagrangian", summary=summary,
    summary_path="single_stage_augmented_lagrangian_summary.json",
    objective_title="Single-stage augmented-Lagrangian objective terms",
    make_movie=MAKE_MOVIE, surface_color=MOVIE_SURFACE_COLOR,
    movie_objects=objects_from_x, x0=x0, scales=scales,
    plasma_problem=plasma_problem, nphi=NPHI, ntheta=NTHETA)
if unmet and not ci_smoke:
    raise SystemExit(1)
