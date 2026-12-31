#!/usr/bin/env python
r"""Single-stage free-boundary plasma and coil optimization with VMEX + ESSOS.

Solves the same design problem as ``single_stage_optimization.py`` with only
the coil Fourier coefficients as optimization variables. Each trial runs a
NESTOR free-boundary solve directly in the coils' Biot-Savart field (with no
mgrid file), and VMEX differentiates the free-boundary equilibrium implicitly
with respect to the coil variables.

Coils are first fitted to the fixed-boundary rotating-ellipse seed, their
enclosed toroidal flux ``PHIEDGE`` is integrated on the seed cross-section, and
one free-boundary solve confirms that the fitted coils confine the seed before
L-BFGS-B optimization begins.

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
from vmex.core import implicit as im
from vmex.core import single_stage as ss

from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.surfaces import SurfaceRZFourier, surfacerzfourier_from_boundary

# Field periods, seed deck, flux surfaces, and rotating-ellipse seed:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
SURFACES = np.linspace(0.05, 1.0, 6)
SEED_MINOR_RADIUS = 0.195
SEED_ELLIPSE = 0.10

# Targets verified on the independent cold free-boundary re-solve:
IOTA_FLOOR = 0.42
IOTA_CEILING = 0.44
ASPECT_LIMIT = 6.0
NORMAL_FIELD_LIMIT = 0.01
DELBSQ_LIMIT = 0.02
COIL_SURFACE_DISTANCE_LIMIT = 0.15
COIL_DISTANCE_LIMIT = 0.17
CURVATURE_LIMIT = 7.0

# Tighter thresholds given to the one-sided quadratic penalties:
IOTA_CONSTRAINT = 0.43
IOTA_CEILING_CONSTRAINT = 0.437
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

# Variable bounds, trial free-boundary grid, and optimizer budgets:
PARAMETER_BOUND = 3.0
COIL_SCALE = 0.05  # change of a coil Fourier coefficient per unit of its variable
NS = 16
FTOL = 1.0e-10
NITER = 1500
MAXITER = 8
MAX_TRIALS = 20
COIL_FIT_MAXITER = 200
NPHI, NTHETA = 37, 32

ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAXITER, MAX_TRIALS = 1, 2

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
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5).change_resolution(
    mpol=5, ntor=5, ntheta=16, nzeta=14)
surface_seed = surfacerzfourier_from_boundary(
    jnp.asarray(inp.rbc), jnp.asarray(inp.zbs), NFP, nphi=NPHI, ntheta=NTHETA)

curves0 = CreateEquallySpacedCurves(
    N_COILS, COIL_ORDER, COIL_MAJOR_RADIUS, COIL_MINOR_RADIUS,
    n_segments=N_SEGMENTS, nfp=NFP, stellsym=STELLSYM)
coils_circular = Coils(curves0, np.full(N_COILS, COIL_CURRENT))
x_circular = np.asarray(curves0.dofs).ravel()
scales = np.full(x_circular.size, COIL_SCALE)
coil_penalty = ss.CoilPenalty(
    LENGTH_TARGET, CURVATURE_OBJECTIVE_LIMIT, COIL_DISTANCE_CONSTRAINT,
    COIL_SURFACE_DISTANCE_CONSTRAINT, LENGTH_WEIGHT, CURVATURE_WEIGHT,
    COIL_DISTANCE_WEIGHT, COIL_SURFACE_DISTANCE_WEIGHT)


def coils_from_x(x):
    return coils_circular.with_dofs(jnp.concatenate((x, coils_circular.dofs_currents)))


print("Running single_stage_free_boundary_optimization.py")
coil_fit_vg = ss.make_coil_fit_value_and_grad(
    coils_circular, surface_seed, coil_penalty,
    normal_field_limit=NORMAL_FIELD_CONSTRAINT, constraint_weight=CONSTRAINT_WEIGHT,
    scale=COIL_SCALE)
coil_fit = minimize(
    coil_fit_vg, np.zeros_like(x_circular), jac=True, method="L-BFGS-B",
    bounds=[(-PARAMETER_BOUND, PARAMETER_BOUND)] * x_circular.size,
    options={"maxiter": COIL_FIT_MAXITER, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-10})
x0 = x_circular + scales * coil_fit.x
coils0 = coils_from_x(jnp.asarray(x0))
print(f"[coil fit] {coil_fit.nit} L-BFGS-B iterations, no equilibrium solves: B.n/B RMS "
      f"= {100 * float(ss.normal_field_rms(coils0, surface_seed)):.3f}% on the seed")

### Verify that the fitted coils confine the seed #############################

toroidal_flux = ss.toroidal_flux(inp, coils0)
inp = replace(inp, lfreeb=True, mgrid_file="direct ESSOS field", phiedge=toroidal_flux,
              ns_array=np.array([NS]), ftol_array=np.array([FTOL]),
              niter_array=np.array([NITER]))
print(f"[flux] PHIEDGE = {inp.phiedge:.6f} Wb, the fitted field's flux through the seed")

field0 = BiotSavart(coils0)


def field_from_u(u):
    return BiotSavart(coils_from_x(jnp.asarray(x0) + jnp.asarray(scales) * u))


params = im.params_from_input(inp)
config = vj.make_free_boundary_config(
    inp, field0, ns=NS, ftol=FTOL, max_iterations=NITER,
    adjoint_tol=1.0e-8, field_from_parameters=field_from_u)
solver_context = im.runtime_from_params(params, config.implicit)
qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)


def boundary_surface(equilibrium_state, nphi=NPHI, ntheta=NTHETA):
    return ss.boundary_surface_from_state(
        equilibrium_state, solver_context, NFP, nphi=nphi, ntheta=ntheta)


def max_abs_iota(equilibrium_state, context):
    return jnp.max(jnp.abs(im.iota_profile(equilibrium_state, context)[1:]))


def plasma_values(equilibrium_state, context=solver_context):
    return {"QA total": float(qs.total_state(equilibrium_state, context)),
            "aspect": float(opt.aspect_ratio(equilibrium_state, context)),
            "mean iota": float(opt.mean_iota(equilibrium_state, context)),
            "min |iota|": float(opt.min_abs_iota(equilibrium_state, context)),
            "max |iota|": float(max_abs_iota(equilibrium_state, context))}


state0, status0, _, _ = vj.solve_free_boundary_implicit_status(params, jnp.zeros_like(x0), config)
if int(status0) != 0:
    raise SystemExit("The fitted coils do not hold a converged free boundary "
                     f"(status {int(status0)}); raise COIL_FIT_MAXITER.")
free_seed = boundary_surface(state0)
boundary_shift = float(jnp.max(jnp.linalg.norm(free_seed.gamma - surface_seed.gamma, axis=-1)))
seed_values = plasma_values(state0)
print("[seed] " + ", ".join(f"{k} = {v:.4g}" for k, v in seed_values.items())
      + f"; free boundary within {boundary_shift:.4f} m of the fitted seed")

### Set up the coupled free-boundary objective ################################

COIL_TERMS = ("coil length", "coil curvature", "coil separation", "coil-surface separation")


@jax.jit
def accepted_terms(equilibrium_state, u):
    qs_rows = qs.residuals_state(equilibrium_state, solver_context)
    penalty = ss.hinge(jnp.stack([
        opt.min_abs_iota(equilibrium_state, solver_context) / IOTA_CONSTRAINT - 1.0,
        1.0 - max_abs_iota(equilibrium_state, solver_context) / IOTA_CEILING_CONSTRAINT,
        1.0 - opt.aspect_ratio(equilibrium_state, solver_context) / ASPECT_CONSTRAINT]),
        CONSTRAINT_WEIGHT)
    coils = coils_from_x(jnp.asarray(x0) + jnp.asarray(scales) * u)
    costs = coil_penalty(coils, boundary_surface(equilibrium_state))
    return 0.5 * jnp.vdot(qs_rows, qs_rows) + penalty + jnp.sum(costs), (qs_rows, penalty, costs)


def objective(u):
    equilibrium_state, status, _, _ = vj.solve_free_boundary_implicit_status(params, u, config)
    value, aux = accepted_terms(equilibrium_state, u)
    if int(status) == 0:
        return value, (*aux, status)
    wall = 1.0e3 * (1.0 + jnp.sqrt(1.0e-12 + jnp.vdot(u, u)))**2
    return wall, (*map(jnp.zeros_like, aux), status)


value_and_grad_jax = jax.value_and_grad(objective, has_aux=True)
monitor = opt.OptimizationMonitor()
counts = {"trials": 0, "rejected": 0}
best = {"value": np.inf, "u": None}


def value_and_grad(u):
    counts["trials"] += 1
    (value, (qs_rows, penalty, costs, status)), gradient = value_and_grad_jax(jnp.asarray(u))
    qs_rows = np.asarray(qs_rows)
    terms = {"quasisymmetry": 0.5 * float(qs_rows @ qs_rows),
             "iota and aspect penalty": float(penalty)}
    terms.update(zip(COIL_TERMS, map(float, np.asarray(costs))))
    counts["rejected"] += int(status) != 0
    if int(status) == 0 and float(value) < best["value"]:
        best.update(value=float(value), u=np.array(u, dtype=float))
    terms["rejected trial"] = float(value) if int(status) else 0.0
    return monitor.cache_evaluation(u, value, gradient, terms)


### Run L-BFGS-B optimization #################################################

print(f"True NESTOR free boundary + ESSOS: {x0.size} coil variables, "
      "no boundary variables and no mgrid file")
free_problem = vj.FunctionProblem.from_functions(
    np.zeros_like(x0), value_and_grad=value_and_grad, evaluation_progress=not ci_smoke)
first = free_problem.compile_value_and_gradient(progress=not ci_smoke, report_interval=10.0)
initial_value = float(first.value)
result = minimize(free_problem.value_and_grad, np.zeros_like(x0), jac=True,
                  method="L-BFGS-B", callback=monitor,
                  bounds=[(-PARAMETER_BOUND, PARAMETER_BOUND)] * x0.size,
                  options={"maxiter": MAXITER, "maxfun": MAX_TRIALS, "maxcor": 20,
                           "maxls": 20, "ftol": 1e-12, "gtol": 1e-8})
u, final_value = best["u"], best["value"]
if u is None:
    raise RuntimeError("no trial converged a free boundary; see the trial log")
print(f"[solve] {result.nit} L-BFGS-B iterations, {counts['trials']} trials "
      f"({counts['rejected']} rejected), status {result.status}: {result.message}")
optimization_seconds = time.perf_counter() - started

### Independent cold free-boundary verification and outputs ###################

coils_final = coils_from_x(jnp.asarray(x0 + scales * u))
final_input, free_result, final_context, wout = ss.verify_free_boundary(
    inp, coils_final, ns_array=[NS] if ci_smoke else [16, 51],
    ftol=FTOL if ci_smoke else 1.0e-12, verbose=not ci_smoke)
final_converged = bool(np.all(np.asarray(free_result.converged)))
final_delbsq = float(free_result.vacuum.delbsq)
final_values = plasma_values(free_result.state, final_context)

wout_path = vj.write_wout("wout_single_stage_free_boundary_optimized.nc", wout)
surface_final = SurfaceRZFourier.from_wout_file(wout_path, nphi=61, ntheta=64)
normal_field_rms_final = float(ss.normal_field_rms(coils_final, surface_final))
geometry = ss.coil_geometry_metrics(coils_final, surface_final, n_unique=N_COILS)
print("[final] " + ", ".join(f"{k} = {v:.4g}" for k, v in final_values.items()))
print(f"\nObjective: {initial_value:.6e} -> {final_value:.6e} after "
      f"{result.nit} L-BFGS-B iterations and {counts['trials']} trials")
summary, unmet = ss.build_single_stage_report(
    "single_stage_free_boundary_optimization.py", smoke=ci_smoke,
    optimization_seconds=optimization_seconds, seed=seed_values,
    final_values=final_values, geometry=geometry,
    minimum_iota=final_values["min |iota|"], aspect=final_values["aspect"],
    converged=final_converged, iota_floor=IOTA_FLOOR, iota_ceiling=IOTA_CEILING,
    maximum_iota=final_values["max |iota|"], aspect_limit=ASPECT_LIMIT,
    coil_surface_distance_limit=COIL_SURFACE_DISTANCE_LIMIT,
    coil_distance_limit=COIL_DISTANCE_LIMIT, curvature_limit=CURVATURE_LIMIT,
    normal_field_rms=normal_field_rms_final, normal_field_limit=NORMAL_FIELD_LIMIT,
    normal_field_label="B.n/B of the coil field on the free boundary",
    delbsq=final_delbsq, delbsq_limit=DELBSQ_LIMIT,
    convergence_message="the verification free-boundary solve did not converge",
    extra_summary={"coil_fit_iterations": int(coil_fit.nit), "trials": counts["trials"],
                   "rejected_trials": counts["rejected"], "lbfgsb_iterations": int(result.nit),
                   "free_boundary_solves": counts["trials"] + 2,
                   "phiedge": float(inp.phiedge), "seed boundary shift": boundary_shift})
if unmet:
    print("\nThis run did NOT meet its stated targets: " + "; ".join(unmet) + ".")
    if ci_smoke:
        print("Smoke mode caps the budget far below what the targets need; exit status 0.")
else:
    print("\nAll stated targets met.")

surface_initial = surfacerzfourier_from_boundary(
    jnp.asarray(inp.rbc), jnp.asarray(inp.zbs), NFP, nphi=60, ntheta=60)
ss.write_single_stage_outputs(
    final_input, wout, coils0, coils_final, surface_initial, surface_final, monitor,
    prefix="single_stage_free_boundary", summary=summary,
    summary_path="single_stage_free_boundary_optimization_summary.json",
    wout_path=wout_path, objective_title="Free-boundary single-stage objective terms",
    plot_wout_figures=False)
if unmet and not ci_smoke:
    raise SystemExit(1)
