#!/usr/bin/env python
r"""Single-stage coil optimization on the three-term free boundary.

The coils are the only variables.  Every trial solves the free boundary of its
coils from all three plasma-vacuum interface conditions (``B . n = 0``,
pressure balance and no sheet current; Conlin et al. 2024, arXiv:2412.05680),
at the gauge-free root, and ``vj.ThreeTermsDesign`` differentiates that root
exactly with respect to the coils' Fourier coefficients.  The plasma is the
Landreman & Paul (2021) QA at 0.5% beta in its fitted ESSOS coils
(``data/input.LandremanPaul2021_QA_three_terms``: boundary m <= 2, |n| <= 3,
ns 13, the interior two modes finer).

The objective is

    J = (1/2) |r_QS|^2 + (1/2) ASPECT_WEIGHT (A - ASPECT_TARGET)^2
      + (1/2) IOTA_WEIGHT max(IOTA_FLOOR - |mean iota|, 0)^2
      + (1/2) LENGTH_WEIGHT |max(L - LENGTH_GROWTH L_0, 0)|^2

with ``L_0`` the starting coils' longest length.  The run prints the
objective, the quasisymmetry, the aspect ratio, the mean iota and the three
interface residuals before and after.  Run it with ``VMEX_EXAMPLES_CI=1`` for
a one-iteration smoke pass.
"""

import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import vmex as vj
from vmex import optimize as opt

jax.config.update("jax_enable_x64", True)

# The deck and its fitted coils:
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INPUT_FILE = DATA_DIR / "input.LandremanPaul2021_QA_three_terms"
COILS_FILE = DATA_DIR / "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json"
# Flux surfaces of the quasisymmetry residual:
SURFACES = np.linspace(0.1, 1.0, 5)
# Targets and weights:
ASPECT_TARGET, ASPECT_WEIGHT = 6.0, 1.0
IOTA_FLOOR, IOTA_WEIGHT = 0.30, 1.0e2
LENGTH_GROWTH, LENGTH_WEIGHT = 1.02, 1.0
# Metres of coil Fourier coefficient per unit of an optimizer variable:
COIL_SCALE = 1.0e-2
MAXITER = 10
OUTPUT_NAME = "single_stage_free_boundary_three_terms"
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAXITER = 1

###############################################################################
# End of input parameters.
###############################################################################

from essos.coils import Coils  # noqa: E402 (deferred import)
from essos.fields import BiotSavart  # noqa: E402

started = time.perf_counter()
inp = vj.VmecInput.from_file(INPUT_FILE)
coils0 = Coils.from_json(str(COILS_FILE))
x_coils, currents = jnp.asarray(coils0.dofs_curves).ravel(), coils0.dofs_currents
n_coils = int(np.asarray(coils0.dofs_curves).shape[0])  # coils of distinct shape
length_limit = LENGTH_GROWTH * float(np.max(np.asarray(coils0.length[:n_coils])))
qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)


def coils_from(x):
    return coils0.with_dofs(jnp.concatenate([x_coils + COIL_SCALE * x, currents]))


def field_from_parameters(x):
    return BiotSavart(coils_from(x))


def objective(state, runtime, x):
    r = qs.residuals_state(state, runtime)
    aspect, iota = opt.aspect_ratio(state, runtime), opt.mean_iota(state, runtime)
    length = jnp.maximum(coils_from(x).length[:n_coils] - length_limit, 0.0)
    return (0.5 * jnp.vdot(r, r) + 0.5 * ASPECT_WEIGHT * (aspect - ASPECT_TARGET) ** 2
            + 0.5 * IOTA_WEIGHT * jnp.maximum(IOTA_FLOOR - jnp.abs(iota), 0.0) ** 2
            + 0.5 * LENGTH_WEIGHT * jnp.vdot(length, length))


def summary(name, value, result):
    eq, r = result.equilibrium, result.residuals
    return (f"{name}: objective {value:.6e}, QA {float(qs.total_state(eq.state, eq.runtime)):.4e}, "
            f"aspect {float(opt.aspect_ratio(eq.state, eq.runtime)):.4f}, "
            f"mean iota {float(opt.mean_iota(eq.state, eq.runtime)):.4f}; B.n {r.normal:.2e}, "
            f"pressure balance {r.pressure:.2e}, sheet current {r.sheet_current:.2e}")


x0 = np.zeros(x_coils.size)
design = vj.ThreeTermsDesign(inp, field_from_parameters, objective, verbose=not ci_smoke)
value0, _ = design.value_and_grad(x0)
print(summary("initial", value0, design.best.result))
result = minimize(design.value_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": MAXITER})
best = design.best  # the lowest trial that succeeded: its coils and equilibrium are saved together
print(summary("optimized", best.value, best.result))
print(f"{result.nit} L-BFGS-B iterations, {result.nfev} trials, {time.perf_counter() - started:.0f} s: "
      f"{result.message}")
coils_from(best.x).to_json(f"coils_{OUTPUT_NAME}.json")
vj.write_wout(f"wout_{OUTPUT_NAME}.nc", best.result.equilibrium.wout)
if not ci_smoke and not best.value < value0:
    raise SystemExit(1)
