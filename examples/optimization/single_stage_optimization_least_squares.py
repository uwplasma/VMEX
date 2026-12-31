#!/usr/bin/env python
r"""Single-stage fixed-boundary optimization as one joint least-squares problem.

Solves the same design problem as ``single_stage_optimization.py`` by keeping
the plasma and coil terms as a residual vector ``r`` and assembling the exact
block-structured Jacobian (with an identically zero plasma-coil block) for
SciPy's bounded trust-region reflective Gauss-Newton solver (TRF).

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
from scipy.optimize import least_squares, minimize

import vmex as vj
from vmex import optimize as opt
from vmex.core import single_stage as ss

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.objective_functions import loss_coil_separation, loss_coil_surface_distance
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

# Tighter thresholds given to the one-sided residual rows:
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

# Variable bounds, optimizer budgets, surface grid, and optional movie:
PARAMETER_BOUND = 3.0
MAX_TRIALS = 20
COIL_FIT_MAXITER = 200
NPHI, NTHETA = 37, 32
MAKE_MOVIE = False
MOVIE_SURFACE_COLOR = "absB"

ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAX_TRIALS, COIL_FIT_MAXITER = 4, 2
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
    inp,
    [(qs.residuals_state, 0.0, 1.0),
     (opt.min_abs_iota, opt.at_least(IOTA_CONSTRAINT), CONSTRAINT_WEIGHT),
     (opt.aspect_ratio, opt.at_most(ASPECT_CONSTRAINT), CONSTRAINT_WEIGHT)],
    max_mode=MAX_MODE, use_ess=True, progress=not ci_smoke)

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


### Set up the joint residual vector and block Jacobian #######################

def safe_sqrt(x):
    positive = x > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0)


def coil_residuals(u):
    surface, coils = objects_from_x(jnp.asarray(x0) + jnp.asarray(scales) * u)
    normal_field = ss.normal_field_rms(coils, surface) / NORMAL_FIELD_CONSTRAINT
    return jnp.concatenate([
        jnp.sqrt(LENGTH_WEIGHT) * jnp.maximum(coils.length[:N_COILS] - LENGTH_TARGET, 0.0),
        jnp.sqrt(CURVATURE_WEIGHT) * jnp.maximum(
            coils.curvature[:N_COILS] - CURVATURE_OBJECTIVE_LIMIT, 0.0).ravel(),
        safe_sqrt(COIL_DISTANCE_WEIGHT * loss_coil_separation(
            coils, COIL_DISTANCE_CONSTRAINT, block_size=32))[None],
        safe_sqrt(COIL_SURFACE_DISTANCE_WEIGHT * loss_coil_surface_distance(
            coils, surface, COIL_SURFACE_DISTANCE_CONSTRAINT, block_size=32))[None],
        jnp.sqrt(CONSTRAINT_WEIGHT) * jnp.maximum(normal_field - 1.0, 0.0)[None],
    ])


coil_residuals_jit = jax.jit(coil_residuals)
coil_jacobian_jit = jax.jit(jax.jacfwd(coil_residuals))

monitor = opt.OptimizationMonitor(plasma_problem)
counts, cached = {"trials": 0}, {}
COIL_BLOCKS = ("coil length", "coil curvature", "coil separation",
               "coil-surface separation", "normal field")


def terms_from_rows(plasma_rows, coil_rows):
    sizes = np.cumsum([N_COILS, coil_rows.size - N_COILS - 3, 1, 1])
    blocks = [plasma_rows[:-2], plasma_rows[-2:], *np.split(coil_rows, sizes)]
    names = ("quasisymmetry", "iota and aspect penalty", *COIL_BLOCKS)
    return {name: 0.5 * float(block @ block) for name, block in zip(names, blocks)}


def residual_and_jacobian(u):
    u = np.asarray(u, dtype=float)
    if cached.get("key") == u.tobytes():
        return cached["residual"], cached["jacobian"]
    counts["trials"] += 1
    x = x0 + scales * u
    plasma_rows, plasma_jac = plasma_problem.residual_and_jac(x[:n_boundary])
    coil_rows = np.asarray(coil_residuals_jit(jnp.asarray(u)))
    coil_jac = np.asarray(coil_jacobian_jit(jnp.asarray(u)))
    plasma_jac = np.asarray(plasma_jac) * scales[None, :n_boundary]
    top = np.hstack([plasma_jac, np.zeros((plasma_jac.shape[0], x_coils0.size))])
    plasma_rows = np.asarray(plasma_rows)
    residual = np.concatenate([plasma_rows, coil_rows])
    jacobian = np.vstack([top, coil_jac])
    monitor.cache_evaluation(u, 0.5 * float(residual @ residual), jacobian.T @ residual,
                             terms_from_rows(plasma_rows, coil_rows))
    cached.update(key=u.tobytes(), residual=residual, jacobian=jacobian)
    return residual, jacobian


### Run coil pre-fit and joint TRF least-squares solve ########################

print("Running single_stage_optimization_least_squares.py")
print(f"Fixed-boundary VMEX + ESSOS: {n_boundary} boundary and {x_coils0.size} coil "
      "variables, exact Jacobian with a structurally zero plasma-coil block")
report = opt.EquilibriumReporter(
    ("QA total", qs.total, ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("mean iota", opt.mean_iota, ".4f"), ("min |iota|", opt.min_abs_iota, ".4f"))
seed_values = report("seed", plasma_problem.equilibrium_from_x(x_boundary0))


def coil_fit_value_and_grad(u):
    rows = coil_residuals_jit(jnp.asarray(u))
    jac = np.asarray(coil_jacobian_jit(jnp.asarray(u)))
    return 0.5 * float(jnp.vdot(rows, rows)), jac.T @ np.asarray(rows)


coil_fit = minimize(
    coil_fit_value_and_grad, np.zeros_like(x0), jac=True, method="L-BFGS-B",
    bounds=[(0.0, 0.0)] * n_boundary + [(-PARAMETER_BOUND, PARAMETER_BOUND)] * x_coils0.size,
    options={"maxiter": COIL_FIT_MAXITER, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
surface_seed, coils_fit = objects_from_x(jnp.asarray(x0 + scales * coil_fit.x))
print(f"[coil fit] {coil_fit.nit} L-BFGS-B iterations, no equilibrium solves: B.n/B RMS "
      f"= {100 * float(ss.normal_field_rms(coils_fit, surface_seed)):.3f}% on the seed")

u = coil_fit.x
initial_residual, _ = residual_and_jacobian(u)
initial_value = 0.5 * float(initial_residual @ initial_residual)
result = least_squares(
    lambda v: residual_and_jacobian(v)[0], u,
    jac=lambda v: residual_and_jacobian(v)[1], method="trf", callback=monitor,
    bounds=(-PARAMETER_BOUND * np.ones_like(x0), PARAMETER_BOUND * np.ones_like(x0)),
    max_nfev=MAX_TRIALS, xtol=1e-12, ftol=1e-12, gtol=1e-8, verbose=0)
u, final_value = result.x, 0.5 * float(result.fun @ result.fun)
print(f"[solve] {result.nfev} residual evaluations, {counts['trials']} trials, "
      f"status {result.status}: {result.message}")
optimization_seconds = time.perf_counter() - started

### Verify on a finer grid, check targets, and save outputs ###################

x_final = x0 + scales * u
_, coils_final = objects_from_x(jnp.asarray(x_final))
final_input, final_equilibrium, surface_final, metrics = ss.evaluate_fixed_boundary_design(
    plasma_problem, x_final[:n_boundary], coils_final, ns=31 if ci_smoke else 101,
    ftol=1.0e-10 if ci_smoke else 1.0e-12, n_unique=N_COILS, verbose=not ci_smoke)

final_values = report("final", final_equilibrium)
print(f"\nObjective: {initial_value:.6e} -> {final_value:.6e} after "
      f"{result.nfev} residual evaluations and {counts['trials']} trials")
summary, unmet = ss.build_single_stage_report(
    "single_stage_optimization_least_squares.py", smoke=ci_smoke,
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
                   "residual_evaluations": int(result.nfev),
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
    monitor, prefix="single_stage_least_squares", summary=summary,
    summary_path="single_stage_least_squares_summary.json",
    objective_title="Single-stage least-squares objective terms",
    make_movie=MAKE_MOVIE, surface_color=MOVIE_SURFACE_COLOR,
    movie_objects=objects_from_x, x0=x0, scales=scales,
    plasma_problem=plasma_problem, nphi=NPHI, ntheta=NTHETA)
if unmet and not ci_smoke:
    raise SystemExit(1)
