#!/usr/bin/env python
"""Exact Jacobian on the GPU, finite differences on CPU threads.

A least-squares boundary optimization needs the residual and its Jacobian
with respect to the boundary coefficients at every step. VMEX computes the
exact Jacobian by implicit differentiation of the converged equilibrium,
on the GPU when JAX's default backend is one (``device="gpu"`` below says so
explicitly). A finite-difference Jacobian instead
re-solves the equilibrium once per perturbed coefficient; those solves are
independent, and ``workers`` runs them on that many CPU threads.

The script evaluates both Jacobians at the starting point, compares them, and
then runs a short optimization with the exact one. On an HPC node with A100
GPUs one exact Jacobian of this problem (24 coefficients) took 0.64-0.68 s warm
on the GPU and 4.0 s on 16 host cores; the finite-difference one took 36 s on
32 CPU threads.
"""

import os
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt

INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.minimal_seed_nfp2"

# Equilibrium resolution and the highest boundary mode varied:
MPOL = 7
NS = 51
MAX_MODE = 2

# Where the exact Jacobian runs: the GPU when one is visible:
JACOBIAN_DEVICE = "gpu" if any(d.platform == "gpu" for d in jax.local_devices()) else "cpu"

# CPU threads for the finite-difference re-solves (None: every available CPU):
FD_WORKERS = None

# Optimizer budget:
MAX_NFEV = 10

# Every output file name contains this:
OUTPUT_NAME = "gpu_jacobian"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MPOL, NS, MAX_MODE, MAX_NFEV = 4, 15, 1, 2

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium and the objective ##################################

inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -0.05, 0.05
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5).change_resolution(
    mpol=MPOL, ntor=MPOL, ntheta=2 * MPOL + 6, nzeta=2 * MPOL + 4)
inp = replace(inp, ns_array=[NS], ftol_array=[1e-12], niter_array=[20000])
qs = opt.QuasisymmetryRatioResidual(np.linspace(0.1, 1.0, 10), helicity_m=1, helicity_n=0)
terms = [(qs, 0.0, 1.0), (opt.aspect_ratio, 6.0, 1.0),
         (opt.min_abs_iota, opt.at_least(0.42), 10.0)]
exact = opt.VmecProblem.from_tuples(inp, terms, max_mode=MAX_MODE, device=JACOBIAN_DEVICE)
finite = opt.VmecProblem.from_tuples(inp, terms, max_mode=MAX_MODE, device="cpu",
                                     derivative_method="finite_difference", workers=FD_WORKERS)
x0 = np.asarray(exact.x0, dtype=float)
x1 = x0 + 1e-3 * np.maximum(np.abs(x0), 1e-2)  # a second point: the problems cache the first

### Compare the two Jacobians #################################################

gradients = []
for name, problem in (("exact, " + JACOBIAN_DEVICE, exact), ("finite differences", finite)):
    problem.residual_and_jac(x0)  # compile
    started = time.perf_counter()
    residual, jacobian = problem.residual_and_jac(x1)
    gradients.append(jacobian.T @ residual)  # gradient of the cost 0.5 |r|^2
    print(f"{name:>20}: {time.perf_counter() - started:6.2f} s for {x0.size} columns, "
          f"cost {0.5 * residual @ residual:.6e}", flush=True)
error = np.linalg.norm(gradients[1] - gradients[0]) / np.linalg.norm(gradients[0])
print(f"relative difference of the two cost gradients: {error:.1e}", flush=True)

### Optimize with the exact Jacobian ##########################################

started = time.perf_counter()
print("Starting least-squares optimization", flush=True)
fit = least_squares(exact.residual, x0, jac=exact.residual_jac, max_nfev=MAX_NFEV, x_scale="jac")
print(f"cost {0.5 * np.dot(exact.residual(x0), exact.residual(x0)):.4e} -> {fit.cost:.4e} "
      f"in {fit.nfev} evaluations, {time.perf_counter() - started:.1f} s", flush=True)
np.save(f"{OUTPUT_NAME}_x.npy", fit.x)
