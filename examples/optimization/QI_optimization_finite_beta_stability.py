#!/usr/bin/env python
"""Re-optimize a quasi-isodynamic boundary at finite beta with a global MHD stability row from AGNI.

The seed is the NFP = 2 QI deck with the pressure p ~ 1 - s scaled to a volume-averaged beta of
5 %. The residual holds the constructed QI residual (normalized to one at the seed), the seed's
aspect ratio, beta and mean rotational transform within TOLERANCES, a magnetic-well floor, and
one stability row:

    sqrt(AGNI_WEIGHT) * sum_f sum_k SOFTNESS * softplus(gamma2_fk / (GAMMA_SCALE * SOFTNESS)),

with gamma2_fk the TOP_K largest squared growth rates of toroidal family f (positive is
unstable), computed by AGNI on the equilibrium. The top modes of a family are close and swap
under small boundary steps, so their sum is used, not the largest alone. The eigenvectors come
from a dense eigensolve of AGNI's restricted operator on the host, and each gamma2 is the
Rayleigh quotient of its eigenvector, whose gradient through the equilibrium VMEX computes by its
adjoint. An unresolved eigensolve returns NaN, so the optimizer rejects the step.

Set AGNI_WEIGHT = 0 to run the same optimization without the stability row.

The growth rates live in a finite perturbation space (bandwidth AGNI_MPOL, AGNI_NTOR, AGNI_NRHO
radial shells) on a fixed-boundary annulus. They rise with the bandwidth, so check the result at
a larger one with vmex WOUT --stability --stability-resolution 12 6 5. Needs agnimhd
(pip install "vmex[stability]"); about 15 minutes with AGNI_WEIGHT = 0 and an hour with the
stability row on 16 cores.
"""

import os
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares

import agnimhd as ag
import vmex as vj
from agnimhd.assemble import matfree_operator, operator_dtype, represented_basis
from vmex import optimize as opt
from vmex.core.agni import make_agni_map
from vmex.core.qi import ConstructedQIResidual
from vmex.core.solver import prepare_runtime, resolution_from_input

# Seed deck and the pressure p = PRES_SCALE (1 - s), which gives a volume-averaged beta of 5 %:
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp2_QI"
AM, PRES_SCALE = [1.0, -1.0], 2.427992812982627e4
NS_ARRAY, FTOL_ARRAY, NITER_ARRAY = [13, 35], [1e-10, 1e-12], [5000, 30000]

# Constructed QI residual surfaces and resolution:
QI_SURFACES = np.linspace(0.1, 0.9, 5)
QI_OPTIONS = dict(mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21)

# Relative tolerances of the targets held at their seed values, and the well floor as a fraction
# of the seed's well:
TOLERANCES = dict(aspect=0.01, beta=0.02, mean_iota=0.02)
WELL_FRACTION, WELL_WEIGHT = 0.9, 1.0e4

# Global stability row (AGNI_WEIGHT = 0 runs the same optimization without it) and the AGNI
# discretization: perturbation bandwidth, radial shells, nodes per direction (at least
# 2*AGNI_MPOL+16 and 2*AGNI_NTOR+14) and the annular axis cutoff eps:
AGNI_WEIGHT = 1.0
GAMMA_SCALE, SOFTNESS, TOP_K = 1e-4, 0.05, 2
AGNI_MPOL, AGNI_NTOR, AGNI_NRHO = 5, 4, 10
AGNI_NTHETA, AGNI_NZETA = 2 * AGNI_MPOL + 16, 2 * AGNI_NTOR + 14
AUTOMORPHISM = {"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0}
RESIDUAL_MAX = 1e-9               # ||H y - lambda y|| above this makes an eigensolve unresolved

# Boundary modes varied, evaluations, and step control:
MAX_MODE, MAX_NFEV = 2, 20
PARAMETER_STEP, MAX_PARAMETER_CHANGE, ESS_ALPHA = 0.01, 5.0, 1.2

OUTPUT_NAME = "QI_finite_beta_stability_nfp2" + ("" if AGNI_WEIGHT else "_baseline")

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs; the tiny basis
# does not resolve the physics:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    NS_ARRAY, FTOL_ARRAY, NITER_ARRAY, MAX_MODE, MAX_NFEV = [13], [1e-10], [5000], 1, 3
    QI_SURFACES, QI_OPTIONS = np.array([0.25, 0.6, 0.9]), dict(mboz=8, nboz=8, nphi=31, nalpha=7, n_bounce=7)
    AGNI_MPOL, AGNI_NTOR, AGNI_NRHO, AGNI_NTHETA, AGNI_NZETA = 2, 1, 6, 14, 12

###############################################################################
# End of input parameters.
###############################################################################

assert jnp.zeros(()).dtype == jnp.float64, "x64 is off; AGNI needs float64"

### Seed equilibrium and its targets ##########################################

inp = replace(vj.VmecInput.from_file(INPUT_FILE), am=np.array(AM), pres_scale=PRES_SCALE,
              ns_array=np.array(NS_ARRAY), ftol_array=np.array(FTOL_ARRAY), niter_array=np.array(NITER_ARRAY))
NFP = int(inp.nfp)
seed = opt.solve_equilibrium(inp)
qi = ConstructedQIResidual(QI_SURFACES, **QI_OPTIONS)
seed_qi = float(qi.total_state(seed.state, seed.runtime))
targets = dict(aspect=opt.aspect_ratio, beta=opt.volume_average_beta, mean_iota=opt.mean_iota)
seed_values = {k: float(f(seed.state, seed.runtime)) for k, f in targets.items()}
seed_well = float(opt.magnetic_well(seed.state, seed.runtime))
print(f"seed: QI total {seed_qi:.4e}, " + ", ".join(f"{k} {v:.5g}" for k, v in seed_values.items())
      + f", well {seed_well:.4f}")

### Stability row #############################################################

basis = ag.Basis(AGNI_NRHO, AGNI_NTHETA, AGNI_NZETA, radial="lobatto", automorphism=AUTOMORPHISM,
                 mpol=AGNI_MPOL, ntor=AGNI_NTOR, restrict=True)
assembly = ag.AssemblyConfig(gamma=5 / 3, parity=None)
families = [1] if ci_smoke else list(basis.families(NFP))
nodes = basis.nodes_and_diffmat(NFP, 0)[0]
diffmat = {f: basis.nodes_and_diffmat(NFP, f)[1] for f in families}
runtime = prepare_runtime(inp, resolution_from_input(inp, ns=NS_ARRAY[-1]))
equilibrium_map = make_agni_map(runtime, nodes, inp=inp)
agni_eq0 = equilibrium_map((seed.solution, runtime))
treedef = jax.tree_util.tree_structure(agni_eq0)
n_keep = {f: int(matfree_operator(agni_eq0, diffmat[f], assembly)["n_keep"]) for f in families}
dtype = {f: operator_dtype(assembly, diffmat[f]) for f in families}


@jax.jit
def restricted_block(agni_eq, dm):
    """The basis U of the represented space and the Hermitian block H = U^H A U."""
    op = matfree_operator(agni_eq, dm, assembly)
    U = represented_basis(op, dm)
    H = jnp.conj(U).T @ jax.lax.map(op["Ax"], U.T, batch_size=32).T
    return U, 0.5 * (H + jnp.conj(H).T)


def top_modes(family, *leaves):
    """gamma2 and eigenvectors of the TOP_K most unstable modes on the host; NaN when unresolved."""
    nan = (np.full(TOP_K, np.nan), np.full((TOP_K, n_keep[family]), np.nan, dtype=dtype[family]))
    try:
        U, H = (np.asarray(a) for a in restricted_block(
            jax.tree_util.tree_unflatten(treedef, [jnp.asarray(a) for a in leaves]), diffmat[family]))
        lam, y = eigh(H, subset_by_index=[0, TOP_K - 1])
        resolved = np.max(np.linalg.norm(H @ y - y * lam, axis=0)) <= RESIDUAL_MAX
        out = (-lam, (U @ y).T.astype(dtype[family])) if resolved else nan
    except Exception as error:  # never treated as stable
        print(f"  eigensolve failed: {str(error)[:100]}")
        out = nan
    print(f"  family {family}: gamma2 {', '.join(f'{g:.4e}' for g in out[0])}", flush=True)
    return out


def stability(state, runtime):
    """The softplus sum of the TOP_K growth rates of every family."""
    agni_eq = equilibrium_map((state, runtime))
    leaves = jax.tree_util.tree_leaves(jax.lax.stop_gradient(agni_eq))
    total = 0.0
    for family in families:
        shapes = (jax.ShapeDtypeStruct((TOP_K,), jnp.float64),
                  jax.ShapeDtypeStruct((TOP_K, n_keep[family]), dtype[family]))
        vectors = jax.pure_callback(lambda *a, f=family: top_modes(f, *a), shapes, *leaves)[1]
        for k in range(TOP_K):
            gamma2 = ag.growth_rate((agni_eq,), diffmat[family], assembly, v_fixed=vectors[k],
                                    equilibrium_map=lambda p: p[0])
            total = total + SOFTNESS * jnp.logaddexp(0.0, gamma2 / GAMMA_SCALE / SOFTNESS)
    return total


### Optimization ##############################################################

terms = [(qi, 0.0, 1.0 / seed_qi)]
terms += [(targets[k], seed_values[k], 1.0 / (TOLERANCES[k] * seed_values[k]) ** 2) for k in TOLERANCES]
terms.append((opt.magnetic_well, opt.at_least(WELL_FRACTION * seed_well), WELL_WEIGHT))
options = dict(max_mode=MAX_MODE, use_ess=True, ess_alpha=ESS_ALPHA, restart_from=seed)
problem = opt.VmecProblem.from_tuples(inp, terms, progress=False, **options)
stage = problem.subproblem(max_mode=MAX_MODE, x=problem.x0)
if AGNI_WEIGHT:
    # warm_start=None: warm-started re-solves are path dependent through the m = 1 gauge.
    row = opt.VmecProblem.from_loss(inp, stability, warm_start=None, progress=False, evaluation_progress=False,
                                    **options).subproblem(max_mode=MAX_MODE, x=problem.x0)


def residual(x):
    r = np.asarray(stage.residual(x))
    if AGNI_WEIGHT:
        r = np.append(r, np.sqrt(AGNI_WEIGHT) * row.value_and_grad(x)[0])
    return r if np.isfinite(r).all() else np.full_like(r, 1e6)


def jacobian(x):
    J = np.asarray(stage.residual_jac(x))
    if AGNI_WEIGHT:
        J = np.vstack((J, np.sqrt(AGNI_WEIGHT) * row.value_and_grad(x)[1]))
    return J if np.isfinite(J).all() else np.zeros_like(J)


step = PARAMETER_STEP * stage.scales
result = least_squares(residual, stage.x0, jac=jacobian, x_scale=step, max_nfev=MAX_NFEV,
                       bounds=(stage.x0 - MAX_PARAMETER_CHANGE * step, stage.x0 + MAX_PARAMETER_CHANGE * step),
                       ftol=1e-6, xtol=1e-10, verbose=2)
x = stage.embed(result.x)
final_input, final = problem.input_from_x(x), problem.equilibrium_from_x(x)

### Report and save ###########################################################

print("\nfinal equilibrium, AGNI growth rates at the optimization bandwidth:")
print(f"stability row / sqrt(AGNI_WEIGHT) = {float(stability(final.state, final.runtime)):.4e}")
print(f"QI total {seed_qi:.4e} -> {float(qi.total_state(final.state, final.runtime)):.4e}")
for k, f in targets.items():
    print(f"{k:10s} {seed_values[k]:.5g} -> {float(f(final.state, final.runtime)):.5g}")
print(f"Wrote {final_input.to_indata(f'input.{OUTPUT_NAME}')}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final.wout)
print(f"Wrote {wout_path}")
print(f"Check at a larger bandwidth: vmex {wout_path} --stability --stability-resolution 12 6 5")
