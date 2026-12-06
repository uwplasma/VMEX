#!/usr/bin/env python
"""Evaluate the coil plus finite-beta plasma field outside a VMEX boundary.

"""

from pathlib import Path

import jax
import jax.numpy as jnp

import vmex as vj
from vmex import optimize as opt

from essos.coils import Coils
from essos.fields import BiotSavart

DATA = Path(__file__).resolve().parent / "data"
INPUT = DATA / "input.LandremanPaul2021_QA_beta0p5_bootstrap"
COILS = DATA / "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json"

print("Building the optimized 0.5%-beta QA equilibrium and its derivative graph...", flush=True)
inp = vj.VmecInput.from_file(INPUT)
problem = opt.VmecProblem.from_input(inp, max_mode=1, use_ess=True, progress=True)
final_equilibrium = problem.equilibrium_from_x(problem.x0)

print("Loading the ESSOS coils optimized against this finite-beta equilibrium...", flush=True)
coils = Coils.from_json(str(COILS))

def coil_field_from_dofs(dofs):
    field = BiotSavart(coils.with_dofs(dofs))
    return lambda points: jax.vmap(field.B)(points)

# The exterior total field is the actual ESSOS coil field plus the plasma-current
# field from virtual casing. Away from the boundary the plasma part is a periodic
# trapezoid rule whose error decays as exp(-2 pi d / h) with h the source spacing,
# and the source grid is sized from the boundary's aspect ratio and the requested
# digits. Within a few spacings of the boundary the default near_surface="auto"
# switches each point to the target-graded rule, so points close to the LCFS
# are accurate too; this point is placed 0.25 m (1.5 minor radii) outboard of
# it, still well inside the coils, where the direct rule already meets DIGITS.
DISTANCE = 0.25  # metres along the axis-to-edge ray at theta = phi = 0
DIGITS = 4
final_equilibrium.set_points_flux([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
axis, edge = final_equilibrium.field.get_points_cart()
xyz = edge + DISTANCE * (edge - axis) / jnp.linalg.norm(edge - axis)
print("Building the coil + virtual-casing exterior field...", flush=True)
outside = final_equilibrium.exterior_field(
    external_parameters=coils.dofs, external_field_from_parameters=coil_field_from_dofs,
    external_dof_names=coils.dof_names,
    # Refuse, rather than return, a field whose estimated error exceeds
    # 10**-DIGITS. This is a constructor argument, not only an attribute.
    digits=DIGITS, accuracy_check="raise").set_points_xyz(xyz[None])

# All returned field components and spatial derivative axes are Cartesian.
# VJPs hold xyz fixed and return boundary modes followed by ESSOS coil modes.
print("Evaluating B and its spatial derivatives...", flush=True)
B = outside.B()
error_estimate = outside.B_error_estimate()
print(f"estimated relative error of the plasma field = {float(error_estimate.max()):.1e} "
      f"(requested {10.0 ** -DIGITS:.0e})", flush=True)
absB = outside.absB()
gradB = outside.gradB()
gradgradB = outside.gradgradB()
gradgradgradB = outside.gradgradgradB()
print("Evaluating B VJP...", flush=True)
dBdx = outside.B_vjp(jnp.ones_like(B))
print("Evaluating gradB VJP...", flush=True)
dgradBdx = outside.gradB_vjp(jnp.ones_like(gradB))
print("Evaluating gradgradB VJP...", flush=True)
d2Bdx = outside.gradgradB_vjp(jnp.ones_like(gradgradB))
print("Evaluating gradgradgradB VJP (the most expensive derivative)...", flush=True)
d3Bdx = outside.gradgradgradB_vjp(jnp.ones_like(gradgradgradB))

print("outside Cartesian point (x, y, z) =", xyz, flush=True)
print("B [T] =", B, flush=True)
print("|B| [T] =", absB, flush=True)
print("uses virtual casing =", outside.uses_virtual_casing, flush=True)
print("gradB, gradgradB, gradgradgradB shapes =",
      gradB.shape, gradgradB.shape, gradgradgradB.shape, flush=True)
print("dof_names =", outside.dof_names, flush=True)
print("B, gradB, gradgradB, gradgradgradB VJP shapes =",
      dBdx.shape, dgradBdx.shape, d2Bdx.shape, d3Bdx.shape, flush=True)
print("largest VJP entries =",
      [float(jnp.abs(vjp).max()) for vjp in (dBdx, dgradBdx, d2Bdx, d3Bdx)], flush=True)
