#!/usr/bin/env python
r"""Single-stage fixed-boundary plasma and coil optimization with VMEX + ESSOS.

Optimizes the plasma boundary and modular coils together as one Fourier vector.
VMEX solves the fixed-boundary equilibrium on each trial and differentiates the
converged state implicitly; ESSOS and JAX differentiate the coil geometry and
Biot-Savart field.

The scalar objective combines quasisymmetry, one-sided coil length, curvature,
separation, and clearance penalties, plus one-sided quadratic penalties on the
rotational-transform floor, aspect ratio, and normal field ``B.n / |B|``.
Companions in this directory solve the same design with an augmented Lagrangian
(``single_stage_optimization_augmented_lagrangian.py``) and with Gauss-Newton
least squares (``single_stage_optimization_least_squares.py``).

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

# Configuration family ("QA" from a minimal nfp=2 seed, or "QH" from Landreman-Paul):
FAMILY = "QA"
HELICITY_N = 0
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"

# Boundary optimization modes, flux surfaces, and rotating-ellipse seed:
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

# Variable bounds, rejected-trial wall scale, and optimizer budgets:
PARAMETER_BOUND = 3.0
REJECTED_TRIAL_COST = 10.0
MAXITER = 12
MAX_TRIALS = 30
COIL_FIT_MAXITER = 200
QS_WEIGHTS = [1.0]

if FAMILY == "QH":
    NFP, HELICITY_N = 4, -1
    INPUT_FILE = INPUT_FILE.with_name("input.LandremanPaul2021_QH_reactorScale_lowres")
    IOTA_FLOOR, ASPECT_LIMIT, CURVATURE_LIMIT = 1.0, 8.2, 10.0
    COIL_SURFACE_DISTANCE_LIMIT, COIL_DISTANCE_LIMIT = 0.08, 0.10
    IOTA_CONSTRAINT, ASPECT_CONSTRAINT, CURVATURE_OBJECTIVE_LIMIT = 1.05, 8.1, 9.5
    COIL_DISTANCE_CONSTRAINT, COIL_SURFACE_DISTANCE_CONSTRAINT = 0.12, 0.09
    N_COILS, COIL_ORDER, N_SEGMENTS, COIL_MINOR_RADIUS, COIL_FIT_MAXITER = 4, 6, 96, 0.3, 800
    QS_WEIGHTS, CONSTRAINT_WEIGHT, MAXITER, MAX_TRIALS = [1.0e3, 1.0e4], 1.0e2, 20, 40

# Odd toroidal surface grid avoids aliasing with the modular coils:
NPHI, NTHETA = 37, 32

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

### Set up the equilibrium and initial coils ##################################

inp = vj.VmecInput.from_file(INPUT_FILE)
if inp.lasym:
    raise SystemExit("This example needs a stellarator-symmetric deck (LASYM = F).")
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
if FAMILY == "QH":
    r0 = rbc[inp.ntor, 0]
    rbc, zbs = rbc / r0, zbs / r0
    inp = replace(inp, phiedge=inp.phiedge / r0**2, pres_scale=0.0)
else:
    rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = SEED_MINOR_RADIUS
    rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = SEED_ELLIPSE, -SEED_ELLIPSE
mpol = max(MAX_MODE + 2, 5)
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)

qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=HELICITY_N)


def make_plasma_problem(weight):
    return opt.VmecProblem.from_tuples(
        inp, [(qs.residuals_state, 0.0, weight)], max_mode=MAX_MODE,
        use_ess=True, progress=not ci_smoke)


plasma_problem = make_plasma_problem(QS_WEIGHTS[0])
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


### Set up the joint objective ################################################

coil_penalty = ss.CoilPenalty(
    LENGTH_TARGET, CURVATURE_OBJECTIVE_LIMIT, COIL_DISTANCE_CONSTRAINT,
    COIL_SURFACE_DISTANCE_CONSTRAINT, LENGTH_WEIGHT, CURVATURE_WEIGHT,
    COIL_DISTANCE_WEIGHT, COIL_SURFACE_DISTANCE_WEIGHT)


def hinge(constraints):
    return ss.hinge(constraints, CONSTRAINT_WEIGHT)


def plasma_objective(u):
    x = jnp.asarray(x0) + jnp.asarray(scales) * u
    return plasma_problem.jax_objective_from_state(
        x[:n_boundary],
        lambda state, ctx: hinge(jnp.stack([
            opt.min_abs_iota(state, ctx) / IOTA_CONSTRAINT - 1.0,
            1.0 - opt.aspect_ratio(state, ctx) / ASPECT_CONSTRAINT])),
        n_extra_terms=1)


def coil_objective(u):
    surface, coils = objects_from_x(jnp.asarray(x0) + jnp.asarray(scales) * u)
    costs = coil_penalty(coils, surface)
    normal_field = 1.0 - ss.normal_field_rms(coils, surface) / NORMAL_FIELD_CONSTRAINT
    return jnp.sum(costs) + hinge(normal_field[None]), costs


plasma_value_and_grad = jax.jit(jax.value_and_grad(plasma_objective, has_aux=True))
coil_value_and_grad = jax.jit(jax.value_and_grad(coil_objective, has_aux=True))

monitor = opt.OptimizationMonitor(plasma_problem)
counts, cached = {"trials": 0, "rejected": 0}, {}
COIL_TERMS = ("coil length", "coil curvature", "coil separation", "coil-surface separation")


def value_and_grad(u):
    u = np.asarray(u, dtype=float)
    if cached.get("key") == u.tobytes():
        return cached["value"], cached["gradient"].copy()
    counts["trials"] += 1
    (plasma_value, (qs_rows, plasma_penalty)), plasma_gradient = plasma_value_and_grad(jnp.asarray(u))
    qs_rows = np.asarray(qs_rows)
    if not np.any(qs_rows) and "seed cost" in cached:
        counts["rejected"] += 1
        value, gradient = ss.rejected_trial_penalty(u, REJECTED_TRIAL_COST * cached["seed cost"])
        print(f"  trial {counts['trials']}: no certified equilibrium, rejected")
        cached.update(key=u.tobytes(), value=value, gradient=gradient)
        return value, gradient.copy()
    (coil_value, coil_costs), coil_gradient = coil_value_and_grad(jnp.asarray(u))
    cached.setdefault("seed cost", float(plasma_value + coil_value))
    terms = {"quasisymmetry": 0.5 * float(qs_rows @ qs_rows),
             "iota and aspect penalty": float(np.asarray(plasma_penalty)[0])}
    terms.update(zip(COIL_TERMS, map(float, np.asarray(coil_costs))))
    value, gradient = monitor.cache_evaluation(
        u, plasma_value + coil_value, plasma_gradient + coil_gradient, terms)
    cached.update(key=u.tobytes(), value=value, gradient=gradient)
    return value, gradient.copy()


### Run coil pre-fit and joint L-BFGS-B optimization ##########################

print("Running single_stage_optimization.py")
print(f"Fixed-boundary VMEX + ESSOS: {n_boundary} boundary and {x_coils0.size} coil "
      "variables, exact reverse-mode derivatives")
report = opt.EquilibriumReporter(
    ("QA total", qs.total, ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("mean iota", opt.mean_iota, ".4f"), ("min |iota|", opt.min_abs_iota, ".4f"))
seed_values = report("seed", plasma_problem.equilibrium_from_x(x_boundary0))

def coil_fit_value_and_grad(v):
    (value, _), gradient = coil_value_and_grad(jnp.asarray(v))
    return float(value), np.asarray(gradient)


coil_fit = minimize(
    coil_fit_value_and_grad, np.zeros_like(x0), jac=True, method="L-BFGS-B",
    bounds=[(0.0, 0.0)] * n_boundary + [(-PARAMETER_BOUND, PARAMETER_BOUND)] * x_coils0.size,
    options={"maxiter": COIL_FIT_MAXITER, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
surface_seed, coils_fit = objects_from_x(jnp.asarray(x0 + scales * coil_fit.x))
print(f"[coil fit] {coil_fit.nit} L-BFGS-B iterations, no equilibrium solves: B.n/B RMS "
      f"= {100 * float(ss.normal_field_rms(coils_fit, surface_seed)):.3f}% on the seed")

u, iterations = coil_fit.x, 0
for stage, weight in enumerate(QS_WEIGHTS):
    if stage:
        plasma_problem = make_plasma_problem(weight)
        plasma_value_and_grad = jax.jit(jax.value_and_grad(plasma_objective, has_aux=True))
        monitor = opt.OptimizationMonitor(plasma_problem)
        cached.clear()
    print(f"[stage {stage}] quasisymmetry weight {weight:g}")
    vj.FunctionProblem.from_functions(u, value_and_grad=value_and_grad).compile_value_and_gradient(
        report_interval=10.0)
    if not stage:
        initial_value = monitor.records[0].cost
    result = minimize(value_and_grad, u, jac=True, method="L-BFGS-B", callback=monitor,
                      bounds=[(-PARAMETER_BOUND, PARAMETER_BOUND)] * x0.size,
                      options={"maxiter": MAXITER, "maxfun": MAX_TRIALS, "maxcor": 20,
                               "maxls": 20, "ftol": 1e-12, "gtol": 1e-8})
    u, final_value, iterations = result.x, float(result.fun), iterations + result.nit
result.nit = iterations
print(f"[solve] {result.nit} L-BFGS-B iterations, {counts['trials']} trials "
      f"({counts['rejected']} rejected), status {result.status}: {result.message}")
optimization_seconds = time.perf_counter() - started

### Verify on a finer grid, check targets, and save outputs ###################

x_final = x0 + scales * u
_, coils_final = objects_from_x(jnp.asarray(x_final))
final_input, final_equilibrium, surface_final, metrics = ss.evaluate_fixed_boundary_design(
    plasma_problem, x_final[:n_boundary], coils_final, ns=31 if ci_smoke else 101,
    ftol=1.0e-10 if ci_smoke else 1.0e-12, n_unique=N_COILS, verbose=not ci_smoke)

final_values = report("final", final_equilibrium)
print(f"\nObjective: {initial_value:.6e} -> {final_value:.6e} after "
      f"{result.nit} L-BFGS-B iterations and {counts['trials']} trials")
summary, unmet = ss.build_single_stage_report(
    "single_stage_optimization.py", smoke=ci_smoke, optimization_seconds=optimization_seconds,
    seed=seed_values, final_values=final_values, geometry=metrics,
    minimum_iota=metrics["min |iota|"], aspect=metrics["aspect"],
    converged=metrics["verification solve converged"],
    iota_floor=IOTA_FLOOR, aspect_limit=ASPECT_LIMIT,
    coil_surface_distance_limit=COIL_SURFACE_DISTANCE_LIMIT,
    coil_distance_limit=COIL_DISTANCE_LIMIT, curvature_limit=CURVATURE_LIMIT,
    normal_field_rms=metrics["B.n/B RMS"], normal_field_max=metrics["B.n/B max"],
    normal_field_limit=NORMAL_FIELD_LIMIT,
    convergence_message="the ns=101 verification solve did not converge",
    extra_summary={"coil_fit_iterations": int(coil_fit.nit), "trials": counts["trials"],
                   "lbfgsb_iterations": int(result.nit),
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
    monitor, prefix="single_stage", summary=summary,
    summary_path="single_stage_optimization_summary.json",
    make_movie=MAKE_MOVIE, surface_color=MOVIE_SURFACE_COLOR,
    movie_objects=objects_from_x, x0=x0, scales=scales,
    plasma_problem=plasma_problem, nphi=NPHI, ntheta=NTHETA)
if unmet and not ci_smoke:
    raise SystemExit(1)
