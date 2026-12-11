#!/usr/bin/env python
"""Compare QI and maximum-J objectives on one seed under one trust region.

Starting from the bundled nfp = 3 QI equilibrium, the same short least-squares
run is repeated with three confinement terms: the constructed-QI residual, the
smooth level-set QI proxy, and the constructed-well J-invariance plus maximum-J
residual (j_invariant_qi_maxj_residual_from_boozer). All runs share the shape
terms, trust region and evaluation budget. For each variant the script prints:

- cold and warm time of one residual + Jacobian pair (the cold time includes
  JIT compilation),
- residual and Jacobian evaluations used and the optimization wall time,
- the directional Jacobian of the confinement rows against independent, cold
  central differences at three step sizes on the same equilibrium branch,
- the finished boundary re-scored on one common fine grid: constructed QI,
  the maximum-J slope statistics, the effective ripple, the aspect ratio and
  the rotational transform.

The variants and their weights live in QI_objective_comparison.toml. The
effective ripple needs the optional neoclassical extra and is NaN without it.
"""

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import least_squares

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

import vmex as vj
from vmex import optimize as opt
from vmex.core import omnigenity as omni
from vmex.core.qi import ConstructedQIResidual

# Central-difference step sizes in units of the boundary parameter scales:
FD_STEPS = (1e-5, 3e-6, 1e-6)

# Every output file name contains this:
OUTPUT_NAME = "QI_objective_comparison"

# Number of Boozer modes used to score every finished boundary:
SCORE_MBOZ = 14

# Seed and the radial grid every optimizer trial is solved on:
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp3_QI_fixed_resolution_final"
STAGE_NS, STAGE_FTOL, STAGE_NITER = 31, 1e-11, 4000
VARIANTS_FILE = Path(__file__).with_suffix(".toml")

# Flux surfaces every confinement term is evaluated on:
SURFACES = np.array([0.20, 0.35, 0.50, 0.65, 0.80, 0.90])

# Highest boundary mode varied, residual evaluations per variant, and the
# largest boundary step as a multiple of the parameter scales:
MAX_MODE, MAX_NFEV, BOUNDARY_STEP = 2, 6, 0.05

# Shape limits (the aspect ratio is held at the seed's):
IOTA_FLOOR, MIRROR_LIMIT = 1.03, 0.35
ASPECT_WEIGHT, IOTA_WEIGHT, MIRROR_WEIGHT = 1.0, 10.0, 100.0

# Common scoring grid for the finished boundaries, and the effective-ripple surfaces:
SCORE_QI = dict(nphi=101, nalpha=29, n_bounce=31)
SCORE_J = dict(nphi=101, nalpha=12, n_bounce=24, nphi_int=96, target_maxj=-0.002)
RIPPLE_SURFACES = (0.25, 0.5, 0.75)

# Verification solve of every finished boundary:
FINAL_NS, FINAL_FTOL, FINAL_NITER = 51, 1e-13, 8000

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    STAGE_NS, STAGE_FTOL, STAGE_NITER = 11, 1e-8, 2000
    MAX_MODE, MAX_NFEV = 1, 2
    SURFACES = np.array([0.25, 0.45, 0.65, 0.85])
    SCORE_MBOZ, SCORE_QI = 8, dict(nphi=25, nalpha=5, n_bounce=5)
    SCORE_J = dict(nphi=25, nalpha=3, n_bounce=4, nphi_int=16, target_maxj=-0.002)
    FINAL_NS, FINAL_FTOL = 31, 1e-10

###############################################################################
# End of input parameters.
###############################################################################

with open(VARIANTS_FILE, "rb") as handle:
    VARIANTS = tomllib.load(handle)
if ci_smoke:
    SMOKE = dict(mboz=8, nphi=25, nalpha=3, n_bounce=4, n_levels=4, nphi_int=16)
    for variant in VARIANTS.values():
        variant.update(mboz=SMOKE["mboz"])
        variant["options"].update({k: SMOKE[k] for k in variant["options"] if k in SMOKE})


def constructed_j_rows(state, runtime, *, mboz, options):
    """Rows of the constructed-well J residual on SURFACES (G + iota I weights the integral)."""
    booz = omni.boozer_spectrum_state(state, runtime, surfaces=SURFACES, mboz=mboz, nboz=mboz)
    return omni.j_invariant_qi_maxj_residual_from_boozer(
        bmnc_b=booz["bmnc_b"], xm_b=booz["xm_b"], xn_b=booz["xn_b"], iota_b=booz["iota_b"],
        gi_b=booz["G_b"] + booz["iota_b"] * booz["I_b"], s_b=booz["s_b"], nfp=booz["nfp"],
        **options)["residuals1d"]


def confinement_term(variant):
    """Objective term (function or object) of one TOML variant."""
    kind, options, mboz = variant["kind"], variant["options"], variant["mboz"]
    if kind == "constructed_qi":
        return ConstructedQIResidual(SURFACES, mboz=mboz, nboz=mboz, **options)
    if kind == "smooth_qi":
        return omni.QIResidual(SURFACES, mboz=mboz, nboz=mboz, **options)
    return lambda state, runtime: constructed_j_rows(state, runtime, mboz=mboz, options=options)


### Set up the equilibrium ####################################################

inp = replace(vj.VmecInput.from_file(INPUT_FILE), ns_array=np.array([STAGE_NS]),
              ftol_array=np.array([STAGE_FTOL]), niter_array=np.array([STAGE_NITER]))
seed = opt.solve_equilibrium(inp)
ASPECT_TARGET = float(opt.aspect_ratio(seed.solution, seed.solver_context))
shape_terms = [
    (opt.aspect_ratio, ASPECT_TARGET, ASPECT_WEIGHT),
    (opt.min_abs_iota, opt.at_least(IOTA_FLOOR), IOTA_WEIGHT),
    (opt.mirror_ratio, opt.at_most(MIRROR_LIMIT), MIRROR_WEIGHT),
]

# One scoring residual for every variant, so the numbers are comparable:
score_qi = ConstructedQIResidual(SURFACES, mboz=SCORE_MBOZ, nboz=SCORE_MBOZ, **SCORE_QI)


def score(equilibrium):
    """Common-grid quality of an equilibrium."""
    state, runtime = equilibrium.solution, equilibrium.solver_context
    rows = {"QI": float(score_qi.total(equilibrium)),
            "aspect": float(opt.aspect_ratio(state, runtime)),
            "mean iota": float(opt.mean_iota(state, runtime))}
    booz = omni.boozer_spectrum_state(state, runtime, surfaces=SURFACES,
                                      mboz=SCORE_MBOZ, nboz=SCORE_MBOZ)
    j = omni.j_invariant_qi_maxj_residual_from_boozer(
        bmnc_b=booz["bmnc_b"], xm_b=booz["xm_b"], xn_b=booz["xn_b"], iota_b=booz["iota_b"],
        gi_b=booz["G_b"] + booz["iota_b"] * booz["I_b"], s_b=booz["s_b"], nfp=booz["nfp"],
        **SCORE_J)
    slope = np.asarray(j["maxj_slope"])
    rows["J-QI"] = float(j["qi_objective"])
    rows["max-J violation"] = float(j["maxj_objective"])
    rows["max-J slope mean"] = float(slope.mean())
    rows["max-J slope variance"] = float(slope.var())
    try:
        ripple = vj.epsilon_effective_3_2_from_state(state, runtime, RIPPLE_SURFACES)
        rows["eps_eff^1.5 mean"] = float(np.mean(np.asarray(ripple)))
    except ImportError:
        rows["eps_eff^1.5 mean"] = float("nan")
    return rows


def timed(function, *args):
    """Run ``function`` and wait for its result; return (result, seconds)."""
    start = time.perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, time.perf_counter() - start


### Run every variant #########################################################

summary = {"seed": score(seed)}
rng = np.random.default_rng(0)
for name, variant in VARIANTS.items():
    print(f"\n===== {name}: {variant['kind']}, weight {variant['weight']:g} =====")
    terms = [(confinement_term(variant), 0.0, variant["weight"]), *shape_terms]
    options = dict(max_mode=MAX_MODE, use_ess=True, progress=False, evaluation_progress=False)
    problem = opt.VmecProblem.from_tuples(inp, terms, restart_from=seed, **options)

    # Cold (compile + run) and warm timings of one residual + Jacobian pair:
    x0 = problem.x0

    def rows_and_jacobian(x):
        return problem.residual(x), problem.residual_jac(x)

    (_, jacobian), cold = timed(rows_and_jacobian, x0)
    _, warm = timed(rows_and_jacobian, x0 + 1e-6 * problem.scales)

    # Keep trial-state predictions out of the reference: solve both perturbed
    # equilibria from scratch, with the same constraints as the Jacobian.
    reference = opt.VmecProblem.from_tuples(inp, terms, warm_start=None, **options)
    direction = rng.standard_normal(x0.size)
    direction *= problem.scales / np.linalg.norm(direction)
    predicted = np.asarray(jacobian) @ direction
    confinement = slice(None, -len(shape_terms))
    fd_errors = {}
    for h in FD_STEPS:
        fd = (reference.residual(x0 + h * direction)
              - reference.residual(x0 - h * direction)) / (2.0 * h)
        error = np.linalg.norm((predicted - fd)[confinement])
        norm = np.linalg.norm(fd[confinement])
        fd_errors[h] = float(error / norm) if norm else float("nan")
        print(f"h={h:g} confinement |AD-FD|={error:.4e}, relative={fd_errors[h]:.4e}; "
              f"iota-floor row AD={predicted[-2]:.8g}, FD={fd[-2]:.8g}")

    step = BOUNDARY_STEP * problem.scales
    start = time.perf_counter()
    result = least_squares(problem.residual, x0, jac=problem.residual_jac,
                           x_scale=problem.scales, bounds=(x0 - step, x0 + step),
                           max_nfev=MAX_NFEV, ftol=1e-6, xtol=1e-10, verbose=0)
    wall = time.perf_counter() - start
    final_input = replace(problem.input_from_x(result.x), ns_array=np.array([FINAL_NS]),
                          ftol_array=np.array([FINAL_FTOL]), niter_array=np.array([FINAL_NITER]))
    final = opt.solve_equilibrium(
        final_input, initial_state=problem.equilibrium_from_x(result.x).solution,
        verbose=False, raise_on_max_iterations=True)
    summary[name] = {"cold [s]": cold, "warm [s]": warm, "nfev": result.nfev, "njev": result.njev,
                     "run [s]": wall, "Jacobian vs FD": fd_errors[FD_STEPS[-1]], **score(final)}
    vj.write_wout(f"wout_{OUTPUT_NAME}_{name}.nc", final.wout)
    final_input.to_indata(f"input.{OUTPUT_NAME}_{name}")

### Print and save ############################################################

keys = list(dict.fromkeys(key for row in summary.values() for key in row))
print("\n" + f"{'':24s}" + "".join(f"{name:>20s}" for name in summary))
for key in keys:
    print(f"{key:24s}" + "".join(
        f"{row[key]:20.4e}" if key in row else f"{'':20s}" for row in summary.values()))
np.savez(f"{OUTPUT_NAME}.npz", **{f"{name}/{key}": value
                                  for name, row in summary.items() for key, value in row.items()})
print(f"Wrote {OUTPUT_NAME}.npz")
