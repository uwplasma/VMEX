#!/usr/bin/env python
"""Lower AGNI's finite-n growth rates of a finite-beta QI equilibrium by boundary optimization.

This demonstrates the derivative and optimization machinery on a discrete
objective. It is not a stability design: no boundary it finds is claimed to be
stable.

Each evaluation solves ``input.nfp4_QI_finite_beta`` on VMEX's implicit route
with the constrained m = 1 combinations held on the input's guess, so every
compared state comes from one solve route (this does not establish that the
equilibrium is unique). It maps the state to
AGNI's nodes with the current model chosen below, builds AGNI's whitened
operator ``H`` of toroidal family 0 on the represented space as a dense matrix
and takes its lowest eigenvalues, ``gamma^2 = -lambda``, always including at
least one inactive eigenvalue past the active ones. The objective is

    F2 = sum_i max(gamma_i^2 - TAU, 0)^2,

which stays differentiable when unstable modes cross or cluster. Its gradient
is one reverse pass through AGNI's operator with the represented physical
trial space held fixed and re-whitened with the mass of each new state (the derivative
of the eigenvalues the code computes; holding the whitened vectors fixed
instead differentiates a different function), times the state tangents of
the implicit solve. L-BFGS-B moves the eight boundary coefficients with
m, |n| <= 1; aspect ratio, mean iota and volume are held by penalties, and a
soft penalty pushes the 4/3 rational surface out of the plasma (an
experimental restriction, not a stability criterion, and no guarantee that the
surface stays outside). Every evaluation is printed with its certificate:
eigen-residual over gap of the active modes, multiplicity of the leading
eigenvalue, the held m = 1 distance, the PEST chart and, as a sampled
diagnostic of the represented band only (not the full switch mask of the
force-balance current), the harmonics whose ``m iota + k`` changes sign over
AGNI's shells and the smallest ``|m iota + k|`` of the others. A point with an
invalid chart or non-finite operator stops the run instead of being accepted;
a starting boundary with no active mode is reported and the script ends. The
gradient is checked once, at the start, against a central difference. At the end the initial and final boundaries are evaluated one AGNI
resolution up and under the other current model.

What it does not show: convergence in AGNI's resolution or in the
equilibrium's Fourier resolution, or a result that holds for both current
models. With ``force_balance=True`` each current harmonic (m, k) is divided by
``m iota + k``: it has a pole at its rational surface and switches to the
``curl B`` value once that surface enters the plasma. With
``force_balance=False`` the current is ``curl B`` of the truncated equilibrium,
which on this deck misses force balance by tens of percent of the pressure
gradient. Both are discussed, with numbers, in the "Optimizing against AGNI's
spectrum" section of docs/explanation/ideal-mhd-stability.md.
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

import agnimhd as ag
import agnimhd.assemble as asm
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

import vmex as vj
from vmex import optimize as opt
from vmex.core.agni import make_agni_map
from vmex.core.implicit import _held, plasma_volume
from vmex.core.solver import prepare_runtime, resolution_from_input

jax.config.update("jax_enable_x64", True)

# The finite-beta seed deck and its equilibrium resolution (surfaces; poloidal = toroidal modes):
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp4_QI_finite_beta"
NS, MPOL = 31, 5

# Current model of AGNI's drive (see above); the other model is reported at the end:
FORCE_BALANCE = True

# AGNI displacement resolution (radial shells, poloidal and toroidal bandwidth) of the objective,
# and the resolution one step up at which the initial and final boundaries are re-evaluated:
AGNI_RESOLUTION = (8, 4, 3)
CHECK_RESOLUTION = (10, 5, 4)
N_EIGENVALUES = 16  # lowest eigenvalues computed; F2 sums those above TAU
TAU = 1e-6          # 1e4 times the eigensolve's round-off on this deck

# Held quantities: penalty weight on the squared relative change of aspect ratio, mean iota, volume:
CONSTRAINT_WEIGHT = 1e3

# Experimental restriction: penalty MARGIN_WEIGHT ((MARGIN - d) / MARGIN)^2 when d = 4 - 3 max|iota|
# falls below MARGIN, d > 0 meaning the 4/3 surface, where the current harmonic (3, -4) is resonant,
# is outside the plasma. It gives no guarantee that the surface stays outside. MARGIN = 0 removes it:
RESONANCE_M, RESONANCE_K = 3, 4
MARGIN, MARGIN_WEIGHT = 0.01, 1e4

# Step of the central difference that checks the gradient once, at the start:
FD_STEP = 1e-4

# Largest change of each boundary coefficient, and the optimizer's iterations:
MAX_CHANGE = 0.03
MAX_ITERATIONS = 10

# Every output file name contains this:
OUTPUT_NAME = "QI_agni_stability"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    AGNI_RESOLUTION, CHECK_RESOLUTION, MAX_ITERATIONS = (6, 4, 2), (8, 4, 3), 3

###############################################################################
# End of input parameters.
###############################################################################

inp = vj.VmecInput.from_file(INPUT_FILE).change_resolution(mpol=MPOL, ntor=MPOL, ntheta=2 * MPOL + 6,
                                                           nzeta=2 * MPOL + 4)
inp = replace(inp, ns_array=np.array([NS]), ftol_array=np.array([1e-14]), niter_array=np.array([20000]))
HELD = {"aspect": opt.aspect_ratio, "mean iota": opt.mean_iota, "volume": plasma_volume}


def rows(state, runtime):
    """The flattened state, then the held quantities: one Jacobian gives the state tangents too."""
    return jnp.concatenate([ravel_pytree(state)[0], jnp.stack([f(state, runtime) for f in HELD.values()])])


# max_mode = 1 frees the m, |n| <= 1 boundary coefficients; the Jacobian is forward mode, 8 columns:
problem = opt.VmecProblem.from_tuples(inp, [(rows, 0.0, 1.0)], max_mode=1, use_ess=False,
                                      implicit_jacobian_method="block_tridiagonal", weight_semantics="residual")
x0 = np.asarray(problem.x0, float)
runtime0 = prepare_runtime(inp, resolution_from_input(inp))
M_EQ, N_EQ, NFP = int(np.max(runtime0.modes.m)), int(np.max(np.abs(runtime0.modes.n))), int(inp.nfp)


def agni_model(resolution, force_balance):
    """Dense H, the gradient of sum_i w_i gamma_i^2 at fixed reduced vectors, the margin and the map's extras."""
    n_rho, mpol, ntor = resolution
    basis = ag.Basis(n_rho, 2 * mpol + 16, 4 * -(-(2 * ntor + 14) // 4), radial="lobatto", mpol=mpol, ntor=ntor,
                     restrict=True, automorphism={"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0})  # vmex --stability
    nodes, diffmat = basis.nodes_and_diffmat(NFP, 0)
    agni_map = make_agni_map(runtime0, nodes, inp=inp, force_balance=force_balance)
    config = ag.AssemblyConfig()

    def matvec(state, runtime, y):  # the represented physical space is fixed; its whitened image moves with the mass
        op = asm.matfree_operator(agni_map((state, runtime)), diffmat, config)
        shells = asm.represented_shells(op, diffmat)
        return shells.reduce_vector(op["Ax"](shells.expand_vector(y)))

    def weighted_gamma2(state, runtime, Y, w):
        return -jnp.sum(w * jax.vmap(lambda y: jnp.vdot(y, matvec(state, runtime, y)).real)(Y))

    def iota(state, runtime):
        return agni_map((state, runtime)).iota.reshape(len(nodes["rho"]), -1)[:, 0]

    def margin(state, runtime):
        return RESONANCE_K - RESONANCE_M * jnp.max(jnp.abs(iota(state, runtime)))

    pair = (equilibrium0.solution, equilibrium0.solver_context)
    r = int(asm.represented_shells(asm.matfree_operator(agni_map(pair), diffmat, config), diffmat).r)
    unit = jnp.zeros(r, asm.operator_dtype(config, diffmat))
    columns = jax.jit(lambda state, runtime, j: jax.vmap(lambda k: matvec(state, runtime, unit.at[k].set(1)))(j))
    return dict(
        name=f"{'force balance' if force_balance else 'curl B'}, AGNI {resolution}", r=r,
        H=lambda s, rt: np.concatenate([np.asarray(columns(s, rt, jnp.arange(j, min(j + 32, r)))) for j in range(0, r, 32)]),
        grad=jax.jit(jax.grad(weighted_gamma2)), iota=jax.jit(iota), margin=jax.jit(margin),
        margin_grad=jax.jit(jax.grad(margin)), extras=jax.jit(lambda s, rt: agni_map((s, rt), extras=True)[1]))


def lowest_eigenpairs(H, k=N_EIGENVALUES):
    """Lowest eigenpairs of H, widened until the last one is inactive (gamma^2 < TAU / 2): F2 then has every term."""
    while True:
        lam, Y = scipy.linalg.eigh(H, subset_by_index=[0, k - 1])
        if -lam[-1] < 0.5 * TAU:
            return lam, Y
        if k == len(H):
            raise RuntimeError(f"all {k} eigenvalues have gamma^2 >= TAU / 2: no inactive eigenvalue bounds F2")
        k = min(2 * k, len(H))


def require_finite(H, extras):
    """Stop on a point whose PEST chart is not certified or whose operator is not finite: never accept it."""
    if not bool(jnp.all(extras["valid"])):  # the map then returns NaN, so H is not finite either
        raise FloatingPointError(f"the PEST chart is not certified here (root residual "
                                 f"{float(jnp.max(jnp.abs(extras['root_residual']))):.1e}, chart margin "
                                 f"{float(extras['chart_margin']):.2e}); the point is not accepted")
    if not np.isfinite(H).all():
        raise FloatingPointError("AGNI's operator has non-finite entries here; the point is not accepted")


def evaluate(x, model, gradient=True, eq=None):
    """Solve, diagonalize and certify one boundary; with ``gradient``, dF2/dx and the penalty pieces."""
    eq = problem.equilibrium_from_x(x) if eq is None else eq
    s, rt = eq.solution, eq.solver_context
    if not bool(rt.setup.lconm1):  # with the constraint off, _held returns its input and the check proves nothing
        raise RuntimeError("the m = 1 constraint is disabled, so the held-state check does not apply")
    H, extras = model["H"](s, rt), model["extras"](s, rt)
    require_finite(H, extras)
    H = 0.5 * (H + H.T)
    lam, Y = lowest_eigenpairs(H)
    g2, active = -lam, -lam > TAU
    residual = np.linalg.norm(H @ Y - Y * lam, axis=0)
    gap = np.array([np.min(np.abs(np.delete(lam, i) - lam[i])) for i in range(len(lam))])
    iota = np.asarray(model["iota"](s, rt))
    m, k = np.meshgrid(np.arange(1, M_EQ + 1), NFP * np.arange(-N_EQ, N_EQ + 1), indexing="ij")
    den = m[None] * iota[:, None, None] + k[None]  # represented band, sampled on AGNI's shells: m iota + k
    crossed = (den.min(0) < 0) & (den.max(0) > 0)
    clustered = bool(np.any(gap[active] <= residual[active]))  # gaps not resolved by the residuals
    d = dict(x=x, g2=g2, F2=float(np.sum((g2[active] - TAU) ** 2)), active=int(active.sum()),
             res_gap=None if clustered else float(np.max(residual[active] / gap[active], initial=0.0)),
             multiplicity=int(np.sum(np.abs(lam - lam[0]) <= 1e-8 * max(abs(lam[0]), 1e-9))),
             held_m1=float(jnp.max(jnp.abs(_held(s, rt).Z_sin - s.Z_sin))), fsqr=float(eq.result.fsqr),
             chart=float(extras["chart_margin"]), crossed=[(int(a), int(b)) for a, b in zip(m[crossed], k[crossed])],
             nearest=float(np.abs(den[:, ~crossed]).min()), margin=float(model["margin"](s, rt)),
             held={name: float(f(s, rt)) for name, f in HELD.items()})
    if gradient:
        jacobian = np.asarray(problem.residual_jac(x))
        T = jacobian[: -len(HELD)]  # state tangents d(state)/dx
        w = 2 * (g2[active] - TAU)
        d["dF2"] = ravel_pytree(model["grad"](s, rt, jnp.asarray(Y[:, active].T), jnp.asarray(w)))[0] @ T
        d["dmargin"] = ravel_pytree(model["margin_grad"](s, rt))[0] @ T
        d["dheld"] = jacobian[-len(HELD):]
    return d


def certificate(d):
    if not d["active"]:
        residual_gap = ""
    elif d["res_gap"] is None:
        residual_gap = "res/gap unresolved (clustered), "
    else:
        residual_gap = f"max res/gap {d['res_gap']:.1e}, "
    return (f"F2 {d['F2']:.4e}, gamma^2 {np.array2string(d['g2'][:3], precision=3)}, {d['active']} active, "
            + residual_gap + f"multiplicity {d['multiplicity']}, held m=1 {d['held_m1']:.1e}, fsqr {d['fsqr']:.1e}, "
            f"chart {d['chart']:.3f}, {RESONANCE_K} - {RESONANCE_M} max|iota| {d['margin']:+.4f}; sampled "
            f"represented band: m iota + k changes sign for {d['crossed'] or 'none'}, "
            f"smallest other |m iota + k| {d['nearest']:.4f}")


### Run the optimization ######################################################

equilibrium0 = problem.equilibrium_from_x(x0)
model = agni_model(AGNI_RESOLUTION, FORCE_BALANCE)
print(f"{model['name']}: H is {model['r']} x {model['r']}")
start = evaluate(x0, model)
print("start:", certificate(start))
print("held:", ", ".join(f"{k} {v:.4f}" for k, v in start["held"].items()))
if start["active"] == 0:
    print(f"No eigenvalue above TAU = {TAU:g} at the start under {model['name']}: nothing to optimize.")
    sys.exit(0)
F2_0, held0, last = start["F2"], start["held"], {"d": start}

# One independent check of this script's gradient: a central difference of F2 along the boundary
# coefficient with the largest derivative (two more solves):
j = int(np.argmax(np.abs(start["dF2"])))
step = FD_STEP * np.eye(len(x0))[j]
fd = (evaluate(x0 + step, model, gradient=False)["F2"] - evaluate(x0 - step, model, gradient=False)["F2"]) / (2 * FD_STEP)
print(f"gradient check, coefficient {j}: reverse mode {start['dF2'][j]:+.6e}, central difference {fd:+.6e}, "
      f"relative difference {abs(start['dF2'][j] - fd) / abs(fd):.1e}")


def objective(x):
    if not np.array_equal(x, last["d"]["x"]):
        last["d"] = evaluate(x, model)
        print("  evaluated:", certificate(last["d"]))
    d = last["d"]
    change = np.array([(d["held"][k] - held0[k]) / held0[k] for k in HELD])
    J = d["F2"] / F2_0 + CONSTRAINT_WEIGHT * np.sum(change**2)
    g = d["dF2"] / F2_0 + CONSTRAINT_WEIGHT * 2 * (change / np.array(list(held0.values()))) @ d["dheld"]
    if MARGIN > 0 and d["margin"] < MARGIN:
        J += MARGIN_WEIGHT * ((MARGIN - d["margin"]) / MARGIN) ** 2
        g -= 2 * MARGIN_WEIGHT * (MARGIN - d["margin"]) / MARGIN**2 * d["dmargin"]
    if not (np.isfinite(J) and np.isfinite(g).all()):
        raise FloatingPointError(f"non-finite objective or gradient at x = {x}; the point is not accepted")
    return J, g


def accepted(x):
    J = objective(x)[0]  # L-BFGS-B accepts a point it has evaluated, so this is a lookup
    d = last["d"]
    print(f"accepted: J {J:.6e}, F2/F2_0 {d['F2'] / F2_0:.4f}, max|x - x0| {np.max(np.abs(x - x0)):.4f}, "
          + ", ".join(f"{k} {v:.4f}" for k, v in d["held"].items()))


result = minimize(objective, x0, jac=True, method="L-BFGS-B", callback=accepted,
                  bounds=[(a - MAX_CHANGE, a + MAX_CHANGE) for a in x0], options=dict(maxiter=MAX_ITERATIONS))
print(f"L-BFGS-B: {result.message} after {result.nit} iterations, {result.nfev} evaluations")
problem.input_from_x(result.x).to_indata(f"input.{OUTPUT_NAME}")
print(f"Wrote input.{OUTPUT_NAME}")

### Check the result under the other current model and one resolution up ######

print(f"\n{'model':<38} {'start gamma^2_max':>17} {'F2':>10} {'n':>3} {'final gamma^2_max':>17} {'F2':>10} {'n':>3}"
      f" {'F2 change':>9} {'res/gap':>10}")
ends = [(x, problem.equilibrium_from_x(x)) for x in (x0, result.x)]
for resolution in (AGNI_RESOLUTION, CHECK_RESOLUTION):
    for force_balance in (FORCE_BALANCE, not FORCE_BALANCE):
        check = agni_model(resolution, force_balance)
        a, b = (evaluate(x, check, gradient=False, eq=eq) for x, eq in ends)
        change = f"{100 * (b['F2'] / a['F2'] - 1):+.1f}%" if a["F2"] > 0 else "-"
        rg = [e["res_gap"] for e in (a, b) if e["active"]]
        rg = "-" if not rg else "unresolved" if None in rg else f"{max(rg):.1e}"
        print(f"{check['name']:<38} {a['g2'][0]:+17.4e} {a['F2']:10.3e} {a['active']:3d} {b['g2'][0]:+17.4e} "
              f"{b['F2']:10.3e} {b['active']:3d} {change:>9} {rg:>10}")
print("n = modes with gamma^2 > TAU; res/gap = largest eigen-residual over gap of those modes.\n"
      "Each row compares two boundaries under one model and resolution; no stability claim follows.")
