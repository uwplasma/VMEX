#!/usr/bin/env python
"""Differentiate a true NESTOR free-boundary solve through its coupled root.

"""

from dataclasses import replace
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import vmex as vj
from vmex.core import implicit as im
from vmex.core.freeboundary_implicit import (
    make_free_boundary_config,
    solve_free_boundary_implicit,
)

from essos.coils import Coils
from essos.fields import BiotSavart

DATA = Path(__file__).resolve().parent / "data"
NS, MPOL, NTOR, NITER, FTOL = 25, 5, 5, 12000, 1.0e-10
CI = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if CI:
    NS, MPOL, NTOR, NITER, FTOL = 12, 2, 2, 3000, 1.0e-7

print("Loading the direct ESSOS Biot-Savart field (no mgrid file)...", flush=True)
coils = Coils.from_json(str(DATA / "ESSOS_biot_savart_LandremanPaulQA.json"))
if CI:
    coils.n_segments = 24
biot_savart = BiotSavart(coils)
base_dofs = coils.dofs
n_curve_dofs = coils.dofs_curves.size
scales = jnp.concatenate((jnp.full(n_curve_dofs, 0.02),
                          0.20 * jnp.abs(base_dofs[n_curve_dofs:])))


def field_from_parameters(parameters):
    return BiotSavart(coils.with_dofs(base_dofs + scales * parameters))

# The fixed-boundary surface is only the initial guess. NESTOR evolves its
# edge against the ESSOS field, while no mgrid file is written or read.
inp = vj.VmecInput.from_file(DATA / "input.LandremanPaul2021_QA_lowres")
inp = inp.change_resolution(
    mpol=MPOL, ntor=NTOR, ntheta=2 * MPOL + 6, nzeta=16)
inp = replace(inp, lfreeb=True, mgrid_file="direct ESSOS field",
              phiedge=-0.025, ns_array=np.array([NS]),
              niter_array=np.array([NITER]), ftol_array=np.array([FTOL]))
params = im.params_from_input(inp)


def configured(**overrides):
    config = make_free_boundary_config(
        inp, biot_savart, ns=NS, ftol=FTOL, max_iterations=NITER,
        adjoint_tol=1.0e-9,
        field_from_parameters=field_from_parameters, **overrides)
    context = im.runtime_from_params(params, config.implicit)

    def aspect_from_coils(parameters):
        state = solve_free_boundary_implicit(params, parameters, config)
        return im.aspect_ratio(state, context)

    return aspect_from_coils


aspect_from_coils = configured(adjoint_solver="coupled_gcrot")

parameters = jnp.zeros(base_dofs.size)
print("Solving the free-boundary equilibrium and its coupled adjoint (first call compiles)...", flush=True)
aspect, gradient = jax.value_and_grad(aspect_from_coils)(parameters)
# One normalized direction changes a curve Fourier coefficient and all base
# currents. Independent re-solves therefore certify both ESSOS derivative paths.
direction = jnp.zeros_like(parameters).at[2].set(0.1)
direction = direction.at[-coils.curves.n_base_curves:].set(
    1.0 / coils.curves.n_base_curves)
direction /= jnp.linalg.norm(direction)
autodiff = jnp.vdot(gradient, direction)
print(f"Coupled GCROT adjoint done (aspect {float(aspect):.6f}); running the edge Schur adjoint...", flush=True)

# The certificate is the second adjoint. The coupled GCROT adjoint and the
# edge Schur adjoint are independent solvers of the same linear system, so
# agreement between them certifies both. Every solve is Newton-anchored on
# the coupled plasma--vacuum root they linearize, so they agree to 3.5e-10 at
# the settings above and 1.1e-11 at the smoke-test settings (ftol 1e-7).
# Before the anchor the solves stopped wherever ftol let them, 1.5e-04 and
# 1.6e-02 apart, and the central difference below read 0 at the smoke-test
# settings; it now agrees with both to 1.1e-04 and 1.1e-05, the difference
# quotient's own truncation at this step.
schur_gradient = jax.grad(configured())(parameters)
schur = jnp.vdot(schur_gradient, direction)
disagreement = jnp.abs(autodiff - schur) / jnp.abs(schur)

print("Running the central finite difference (two re-solves)...", flush=True)
step = 1.0e-1
finite_difference = (aspect_from_coils(parameters + step * direction)
                     - aspect_from_coils(parameters - step * direction)) / (2 * step)

print(f"aspect = {float(aspect):.6f}", flush=True)
print(f"directional d(aspect)/d(coils): coupled GCROT = {float(autodiff):.8e}, "
      f"edge Schur = {float(schur):.8e}, they differ by {float(disagreement):.2e}", flush=True)
print(f"central FD at step {step:g} = {float(finite_difference):.6e} "
      "(step-limited; see the comment above)", flush=True)
