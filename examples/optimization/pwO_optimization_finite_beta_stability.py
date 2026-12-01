#!/usr/bin/env python
"""Optimize a piecewise-omnigenous boundary at finite beta for low bootstrap current and global MHD stability.

This is pwO_optimization_finite_beta.py with the bootstrap band term on and one
more residual row in the last stage: the finite-n ideal-MHD growth rates that
AGNI computes for every toroidal family of the equilibrium. The row is

    sqrt(AGNI_WEIGHT) * sum_f sum_k softplus(gamma2_fk / GAMMA_SCALE),

with gamma2_fk the TOP_K largest squared growth rates of family f (positive is
unstable). The top modes of a family are close and swap under small boundary
steps, so their sum is used, not the largest alone. The eigenvectors come from
a dense eigensolve of AGNI's restricted operator on the host, and each gamma2 is
the Rayleigh quotient of its eigenvector, whose gradient through the
equilibrium VMEX computes by its adjoint. An unresolved eigensolve returns NaN,
so the optimizer rejects the step instead of scoring it stable.

Set AGNI_WEIGHT = 0 to run the same optimization without the stability row; the
two runs share the seed, the ladder, the budgets and every other weight.

The growth rates are computed in a finite perturbation space (bandwidth
AGNI_MPOL, AGNI_NTOR) on a fixed-boundary annulus; they rise with the
bandwidth, so check the result at a larger one. Needs agnimhd
(pip install "vmex[stability]") and takes about an hour on 16 cores.
"""

import hashlib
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
from vmex.core.pwo import FreeMapProblem, MappedPwOResidual
from vmex.core.restart import restart_state
from vmex.core.solver import prepare_runtime, resolution_from_input

# Number of field periods and the seed deck the boundary is shaped from, with a
# rotating-ellipse kick RBC(n, m) = -a, ZBS(n, m) = +a (a as a fraction of the minor radius):
NFP = 3
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
SEED_MODES = {(-1, 1): 0.5}

# Volume-averaged beta of the last stage, and its weight on the relative beta error:
TARGET_BETA = 0.05
BETA_WEIGHT = 1.0e4

# pwO residual surfaces, loop resolution and initial map (a, b, c, eta_min), all free:
SURFACES = np.linspace(0.1, 0.9, 5)
LOOP_PWO = dict(mboz=8, nboz=8, oversample=1, ngamma=16, neta=16)
MAP_PARAMETERS = dict(a=0.3, b=0.0, c=-2.0, eta_min=2.8)
FREE_MAP = ("a", "b", "c", "eta_min")

# Local interchange limits (finite-beta stages only); None removes a limit. They are off
# here, so the global stability row is the only stability term. The bootstrap band flattens B
# across the unmapped band where B_max lives, the zero-bootstrap condition of the mapped field:
MAGNETIC_WELL_FLOOR, MAGNETIC_WELL_WEIGHT = None, 1.0e5
MERCIER_MARGIN, MERCIER_S_MIN, MERCIER_WEIGHT = None, 0.2, 100.0
BOOTSTRAP_WEIGHT = 1.0e3

# Global MHD stability row (AGNI_WEIGHT = 0 runs the same optimization without it), the
# number of final stages that carry it, and the AGNI discretization: perturbation
# bandwidth, nodes per direction (at least 2*AGNI_MPOL+16 and 2*AGNI_NTOR+14) and the
# annular axis cutoff eps:
AGNI_WEIGHT = 10.0
AGNI_STAGES = 1
GAMMA_SCALE, SOFTNESS, TOP_K = 1e-4, 0.05, 2
AGNI_MPOL, AGNI_NTOR, AGNI_NRHO = 6, 5, 10
AGNI_NTHETA, AGNI_NZETA = 2 * AGNI_MPOL + 16, 2 * AGNI_NTOR + 14
AUTOMORPHISM = {"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0}
RESIDUAL_MAX = 1e-9               # ||H y - lambda y|| above this makes an eigensolve unresolved

# Stage ladder: highest boundary mode, beta as a fraction of TARGET_BETA, evaluations:
MAX_MODES = [1, 2, 3, 3, 3, 3]
BETA_FRACTIONS = [0.0, 0.0, 0.0, 0.33, 0.67, 1.0]
MAX_NFEV = [15, 15, 15, 15, 20, 20]
NS_ARRAY, NITER_ARRAY, FTOL_ARRAY = np.array([35]), np.array([20000]), np.array([1e-12])

# Targets and shaping limits, as in pwO_optimization_finite_beta.py:
ASPECT_TARGET, ASPECT_WEIGHT = 6.0, 10.0
IOTA_FLOOR, IOTA_WEIGHT = 0.42, 1.0e4
MIRROR_LIMIT, MIRROR_WEIGHT = 0.16, 1.0e3
AXIS_LIMIT, ELONGATION_LIMIT, EDGE_JACOBIAN_FLOOR = 0.25, 6.0, 0.25
PWO_WEIGHT, BETA_PWO_WEIGHT = 1.0e3, 1.0e6
PARAMETER_STEP, MAX_PARAMETER_CHANGE, ESS_ALPHA = 0.05, 5.0, 1.2
MINIMUM_MPOL = 7

OUTPUT_NAME = f"pwO_finite_beta_stability_nfp{NFP}" + ("" if AGNI_WEIGHT else "_baseline")

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs; the tiny basis
# does not resolve the physics:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAX_MODES, BETA_FRACTIONS, MAX_NFEV, NS_ARRAY = [1, 1], [0.0, 1.0], [3, 3], np.array([13])
    AGNI_MPOL, AGNI_NTOR, AGNI_NRHO, AGNI_NTHETA, AGNI_NZETA = 2, 1, 6, 14, 12

###############################################################################
# End of input parameters.
###############################################################################

assert jnp.zeros(()).dtype == jnp.float64, "x64 is off; AGNI needs float64"

### Set up the equilibrium ####################################################

inp = vj.VmecInput.from_file(INPUT_FILE)
mpol = max(inp.mpol, MINIMUM_MPOL)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
for (n, m), fraction in SEED_MODES.items():
    amplitude = fraction * inp.rbc[inp.ntor, 1]
    rbc[inp.ntor + n, m], zbs[inp.ntor + n, m] = -amplitude, amplitude
inp = replace(inp, rbc=rbc, zbs=zbs, am=np.array([1.0, -1.0]), pres_scale=0.0, ns_array=NS_ARRAY,
              ftol_array=FTOL_ARRAY, niter_array=NITER_ARRAY, delt=0.5).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)

### Set up the objective ######################################################


def max_mirror(equilibrium_state, solver_context):
    """Full-surface mirror ratio on the pwO surfaces, which the mapped variance does not see."""
    return pwo.diagnostics_state(equilibrium_state, solver_context)[3]


def boozer_spectrum(equilibrium_state, solver_context):
    """The field and iota the map reads; FreeMapProblem turns these rows into the pwO residual."""
    return pwo.spectrum_state(equilibrium_state, solver_context)


def dmerc(equilibrium_state, solver_context):
    """DMerc from MERCIER_S_MIN to inside the edge; positive is stable."""
    values = opt.d_merc_state(equilibrium_state, solver_context)
    s = np.linspace(0.0, 1.0, values.shape[0])
    return values[(s >= MERCIER_S_MIN) & (s < 1.0)]


def mercier(equilibrium_state, solver_context):
    """DMerc limit, log-bounded: DMerc diverges at zero shear and would swamp every other row."""
    return jnp.log1p(opt.at_least(MERCIER_MARGIN)(dmerc(equilibrium_state, solver_context)))


def stage_terms(beta):
    """The objective rows of one stage; the beta, well and Mercier rows exist only at finite beta."""
    scale = BETA_PWO_WEIGHT / PWO_WEIGHT if beta > 0 else 1.0
    terms = [
        (boozer_spectrum, 0.0, 1.0),  # must stay first: FreeMapProblem reads these rows
        (opt.aspect_ratio, ASPECT_TARGET, scale * ASPECT_WEIGHT),
        (opt.min_abs_iota, opt.at_least(IOTA_FLOOR), scale * IOTA_WEIGHT),
        (max_mirror, opt.at_most(MIRROR_LIMIT), scale * MIRROR_WEIGHT),
        (opt.axis_excursion, opt.at_most(AXIS_LIMIT), scale * 100.0),
        (opt.edge_jacobian_ratio, opt.at_least(EDGE_JACOBIAN_FLOOR), scale * 100.0),
        (opt.max_elongation, opt.at_most(ELONGATION_LIMIT), scale * 10.0),
    ]
    if beta > 0:
        terms.append((opt.volume_average_beta, beta, BETA_WEIGHT / beta**2))
        if MAGNETIC_WELL_FLOOR is not None:
            terms.append((opt.magnetic_well, opt.at_least(MAGNETIC_WELL_FLOOR), MAGNETIC_WELL_WEIGHT))
        if MERCIER_MARGIN is not None:
            terms.append((mercier, 0.0, MERCIER_WEIGHT))
    return terms


basis = ag.Basis(AGNI_NRHO, AGNI_NTHETA, AGNI_NZETA, radial="lobatto", automorphism=AUTOMORPHISM,
                 mpol=AGNI_MPOL, ntor=AGNI_NTOR, restrict=True)
assembly = ag.AssemblyConfig(gamma=5 / 3, parity=None)
families = [0] if ci_smoke else list(basis.families(NFP))
nodes = basis.nodes_and_diffmat(NFP, 0)[0]
diffmat = {f: basis.nodes_and_diffmat(NFP, f)[1] for f in families}


@jax.jit
def restricted_block(agni_eq, dm):
    """The basis U of the represented space and the Hermitian block H = U^H A U."""
    op = matfree_operator(agni_eq, dm, assembly)
    U = represented_basis(op, dm)
    H = jnp.conj(U).T @ jax.lax.map(op["Ax"], U.T, batch_size=32).T
    return U, 0.5 * (H + jnp.conj(H).T)


def stability_loss(stage_input, equilibrium):
    """loss(state, runtime): the softplus sum of the TOP_K growth rates of every family."""
    runtime = prepare_runtime(stage_input, resolution_from_input(stage_input, ns=int(stage_input.ns_array[-1])))
    equilibrium_map = make_agni_map(runtime, nodes, inp=stage_input)
    agni_eq0 = equilibrium_map((equilibrium.solution, runtime))
    treedef = jax.tree_util.tree_structure(agni_eq0)
    n_keep = {f: int(matfree_operator(agni_eq0, diffmat[f], assembly)["n_keep"]) for f in families}
    dtype = {f: operator_dtype(assembly, diffmat[f]) for f in families}

    solved = {}  # the adjoint pass re-evaluates the loss at the same equilibrium: solve once

    def top_modes(family, *leaves):
        """gamma2 and eigenvectors of the TOP_K most unstable modes on the host; NaN when unresolved."""
        key = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in leaves)).hexdigest()
        if solved.get(family, (None,))[0] == key:
            return solved[family][1]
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
        solved[family] = (key, out)
        return out

    def loss(state, runtime):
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

    return loss


class WithStabilityRow:
    """The joint pwO problem plus one stability row, whose gradient comes from a scalar problem on the same boundary."""

    def __init__(self, joint, stability_stage):
        self.joint, self.stability, self.weight = joint, stability_stage, np.sqrt(AGNI_WEIGHT)

    def row(self, z):
        value, gradient = self.stability.value_and_grad(z[:self.joint.nx])
        return self.weight * value, self.weight * np.asarray(gradient)

    def residual(self, z):
        out = np.append(self.joint.residual(z), self.row(z)[0])
        return out if np.isfinite(out).all() else np.full_like(out, FreeMapProblem.REJECTED)

    def residual_jac(self, z):
        jacobian = self.joint.residual_jac(z)
        gradient = np.zeros(jacobian.shape[1])
        gradient[:self.joint.nx] = self.row(z)[1]
        out = np.vstack((jacobian, gradient))
        return out if np.isfinite(out).all() else np.zeros_like(out)


pwo = MappedPwOResidual(SURFACES, limit_map=True, **LOOP_PWO, **MAP_PARAMETERS)
report = opt.EquilibriumReporter(
    ("pwO total", lambda equilibrium: pwo.total(equilibrium), ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("beta", opt.volume_average_beta, ".3%"), ("min |iota|", opt.min_abs_iota, ".4f"),
    ("magnetic well", opt.magnetic_well, ".4f"),
    ("min DMerc", lambda state, rt: jnp.min(dmerc(state, rt)), ".3e"))

### Run the optimization ######################################################

equilibrium = opt.solve_equilibrium(inp)
report("seed", equilibrium)
n_stage = len(MAX_MODES)
problem, group = None, None
for i, (max_mode, max_nfev) in enumerate(zip(MAX_MODES, MAX_NFEV)):
    beta = BETA_FRACTIONS[i] * TARGET_BETA
    with_stability = AGNI_WEIGHT > 0 and i >= n_stage - AGNI_STAGES
    print(f"\n===== pwO stage {i}, max_mode = {max_mode}, beta = {beta:.2%}, stability row = {with_stability} =====")
    stage_group = (max(max_mode + 2, inp.mpol), BETA_FRACTIONS[i], with_stability)
    if stage_group != group:  # stages that share resolution, beta and terms share one compiled problem
        group = stage_group
        inp = inp.change_resolution(mpol=group[0], ntor=group[0], ntheta=2 * group[0] + 6, nzeta=2 * group[0] + 4)
        if beta > 0:  # pressure that gives this beta on the current boundary
            unit = opt.solve_equilibrium(replace(inp, pres_scale=1.0),
                                         initial_state=restart_state(equilibrium.wout, inp))
            inp = replace(inp, pres_scale=beta / float(unit.wout.betatotal))
        options = dict(max_mode=max(MAX_MODES[i:]), use_ess=True, ess_alpha=ESS_ALPHA, restart_from=equilibrium)
        problem = opt.VmecProblem.from_tuples(inp, stage_terms(beta), progress=not ci_smoke, **options)
        x = problem.x0
        if with_stability:
            # warm_start=None: warm-started re-solves are path dependent through the m = 1 gauge.
            stability = opt.VmecProblem.from_loss(inp, stability_loss(inp, equilibrium), warm_start=None,
                                                  progress=False, evaluation_progress=False, **options)
    stage = problem.subproblem(max_mode=max_mode, x=x)
    joint = FreeMapProblem(stage, pwo, equilibrium, MAP_PARAMETERS, FREE_MAP,
                           weight=PWO_WEIGHT if beta == 0 else BETA_PWO_WEIGHT, band_weight=BOOTSTRAP_WEIGHT)
    target = WithStabilityRow(joint, stability.subproblem(max_mode=max_mode, x=x)) if with_stability else joint
    # Map variables are sigmoid-scaled, so a unit step spans their bounds.
    step = np.concatenate((PARAMETER_STEP * stage.scales, np.ones(len(FREE_MAP))))
    change = np.concatenate((MAX_PARAMETER_CHANGE * step[:joint.nx], np.full(len(FREE_MAP), np.inf)))
    result = least_squares(target.residual, joint.x0, jac=target.residual_jac, x_scale=step, max_nfev=max_nfev,
                           bounds=(joint.x0 - change, joint.x0 + change), ftol=1e-6, xtol=1e-10, verbose=2)
    x = stage.embed(result.x[:joint.nx])
    MAP_PARAMETERS = joint.values(result.x)
    pwo.options.update(MAP_PARAMETERS)
    inp = problem.input_from_x(x)
    equilibrium = problem.equilibrium_from_x(x)
    report(f"stage {i}", equilibrium)

### Check and save the result ################################################

print("\nfinal equilibrium, AGNI growth rates at the optimization bandwidth:")
final_loss = stability_loss(inp, equilibrium)
print(f"stability row / sqrt(AGNI_WEIGHT) = {float(final_loss(equilibrium.state, equilibrium.runtime)):.4e}")
print(f"map = {MAP_PARAMETERS}")
print(f"Wrote {inp.to_indata(f'input.{OUTPUT_NAME}')}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", equilibrium.wout)
print(f"Wrote {wout_path}")
print(f"Check at a larger bandwidth: vmex {wout_path} --stability --stability-resolution 10 8 7")
