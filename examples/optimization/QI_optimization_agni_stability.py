#!/usr/bin/env python
"""Optimize a finite-beta quasi-isodynamic boundary against AGNI's global ideal-MHD modes.

The seed (``input.nfp4_QI_finite_beta``, beta = 2.5 %, aspect 6.0) has two
unstable global modes on AGNI's (8, 4, 3) displacement basis and more on finer
ones. They sit near the iota = 4/3 surface, which lies just outside the plasma.

The stability rows are the largest eigenvalues ``gamma^2`` of AGNI's energy
operator for toroidal family 0: a mode above the limit contributes its excess
and a stable mode contributes nothing, so the rows vanish when the basis holds
no unstable mode. The eigenvectors come from a dense eigensolve of each trial
state and are held; what is differentiated is the Rayleigh quotient with AGNI's
represented displacement space fixed, which is the derivative of the eigenvalue
for a converged, isolated mode. The QI residual, the aspect ratio, the mirror
ratio and a band on the mean rotational transform have rows of their own and
the volume is held, so stability is not bought with confinement or size.

The growth rates are those of a discrete operator: they depend on AGNI's basis,
on the equilibrium resolution and on the current model (FORCE_BALANCE). The
optimizer therefore works on a coarse basis and then on a finer one, and the
final check re-solves the seed and the optimized boundary at a finer
equilibrium resolution and reads both on a basis finer still, where a mode can
remain; docs/explanation/ideal-mhd-stability.md has the numbers.
"""

import os
from dataclasses import replace
from pathlib import Path

import agnimhd as ag
import agnimhd.assemble as asm
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt
from vmex.core.agni import make_agni_map
from vmex.core.qi import ConstructedQIResidual
from vmex.core.solver import prepare_runtime, resolution_from_input

# The finite-beta seed deck:
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp4_QI_finite_beta"

# Flux surfaces the QI residual is evaluated on:
SURFACES = np.linspace(0.1, 1.0, 6)

# Highest boundary mode number varied:
MAX_MODE = 1

# Basis ladder: AGNI's displacement basis (radial shells, poloidal and toroidal
# bandwidth) in each stage and the residual evaluations the stage may spend. A
# finer basis holds more unstable modes and costs more per evaluation, so the
# coarse stage does most of the work. The seed and the result are compared on
# CHECK_RESOLUTION:
AGNI_RESOLUTIONS = [(8, 4, 3), (10, 5, 4)]
MAX_NFEV = [20, 8]
CHECK_RESOLUTION = (12, 8, 5)

# The current AGNI is given. True rebuilds it from force balance on each
# surface, as vmex --stability does; False passes curl B of the equilibrium:
FORCE_BALANCE = True

# The N_MODES largest gamma^2 are rows; one contributes its excess over
# GROWTH_LIMIT_FRACTION * GROWTH_LIMIT. A mode counts as unstable above
# GROWTH_LIMIT, which is far above the round-off of the near-zero stable modes
# every equilibrium has. A finite-weight limit settles just above its
# threshold, so the rows start pulling below the limit:
N_MODES = 16
GROWTH_LIMIT = 1.0e-6
GROWTH_LIMIT_FRACTION = 0.5
GROWTH_WEIGHT = 1.0e10

# Held quantities. The aspect ratio and the mirror limit are the seed's own, and
# the transform may move 3 % either way:
ASPECT_TARGET = 6.01
IOTA_BAND = (-1.33, -1.25)
MIRROR_LIMIT = 0.28
QI_WEIGHT, IOTA_WEIGHT, MIRROR_WEIGHT = 300.0, 100.0, 1.0e4

# Radial grid the optimizer trials are solved on:
STAGE_NS = 31
STAGE_FTOL = 1.0e-14
STAGE_NITER = 20000

# Step control. One scaled variable moves a low-order coefficient by
# PARAMETER_STEP metres, and it may move MAX_PARAMETER_CHANGE steps:
PARAMETER_STEP = 0.02
MAX_PARAMETER_CHANGE = 4.0

# Verification solves of the seed and of the optimized boundary:
FINAL_NS = 51
FINAL_MPOL = 6
FINAL_FTOL = 1.0e-14
FINAL_NITER = 20000

QI_OPTIONS = dict(mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21)

# Every output file name contains this:
OUTPUT_NAME = "QI_agni_stability_optimized"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    AGNI_RESOLUTIONS, MAX_NFEV, CHECK_RESOLUTION = [(6, 4, 2)], [3], (6, 4, 2)
    QI_OPTIONS = dict(mboz=8, nboz=8, nphi=31, nalpha=7, n_bounce=7)
    FINAL_NS, FINAL_MPOL, FINAL_FTOL = 31, 5, 1.0e-10

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

inp = replace(vj.VmecInput.from_file(INPUT_FILE),
              ns_array=np.array([STAGE_NS]), ftol_array=np.array([STAGE_FTOL]),
              niter_array=np.array([STAGE_NITER]))
# Hold the seed's plasma volume at fixed major radius (TVOLUME with
# LVOLUME_RFIX), so the optimizer cannot change the plasma size:
inp = replace(inp, tvolume=vj.boundary_volume(inp), lvolume_rfix=True)
seed_input = inp

### Set up the objective ######################################################


def growth_rates(inp, resolution):
    """``(state, runtime) -> gamma^2`` of the N_MODES least stable modes on AGNI's basis ``resolution``."""
    n_rho, mpol, ntor = resolution
    basis = ag.Basis(n_rho, 2 * mpol + 16, 4 * -(-(2 * ntor + 14) // 4), radial="lobatto", mpol=mpol,
                     ntor=ntor, restrict=True, automorphism={"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0})
    nodes, diffmat = basis.nodes_and_diffmat(int(inp.nfp), 0)
    agni_map = make_agni_map(prepare_runtime(inp, resolution_from_input(inp)), nodes, inp=inp,
                             force_balance=FORCE_BALANCE)

    def operator(state, runtime):
        """AGNI's operator on its represented space, whose whitened basis moves with the state."""
        op = asm.matfree_operator(agni_map((state, runtime)), diffmat, ag.AssemblyConfig())
        shells = asm.represented_shells(op, diffmat)
        return lambda y: shells.reduce_vector(op["Ax"](shells.expand_vector(y))), shells.r

    def gamma2(state, runtime):
        held, size = operator(*jax.lax.stop_gradient((state, runtime)))
        H = jax.lax.map(held, jnp.eye(size), batch_size=32)
        modes = jnp.linalg.eigh(0.5 * (H + H.T))[1][:, :N_MODES].T
        live = operator(state, runtime)[0]
        return -jax.vmap(lambda y: jnp.vdot(y, live(y)))(modes)

    return gamma2


def reporter(growth):
    """The printed diagnostics, with the growth rates read from ``growth`` once per state."""
    growth, last = jax.jit(growth), {}

    def rates(state, runtime):
        if last.get("state") is not state:
            last.update(state=state, rates=growth(state, runtime))
        return last["rates"]

    return opt.EquilibriumReporter(
        ("max gamma^2", lambda state, runtime: rates(state, runtime)[0], "+.3e"),
        ("unstable modes", lambda state, runtime: jnp.sum(rates(state, runtime) > GROWTH_LIMIT), ".0f"),
        ("constructed QI", qi.total, ".4e"), ("aspect", opt.aspect_ratio, ".4f"),
        ("mean iota", opt.mean_iota, ".4f"), ("mirror", opt.mirror_ratio, ".4f"))


# Each term is (function, target, weight); every stage adds its growth-rate rows.
qi = ConstructedQIResidual(SURFACES, **QI_OPTIONS)
objective_function_terms = [
    (qi, 0.0, QI_WEIGHT),
    (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (opt.mean_iota, opt.between(*IOTA_BAND), IOTA_WEIGHT),
    (opt.mirror_ratio, opt.at_most(MIRROR_LIMIT), MIRROR_WEIGHT),
]
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

for resolution, max_nfev in zip(AGNI_RESOLUTIONS, MAX_NFEV):
    print(f"\n===== QI + AGNI stage, basis {resolution} =====")
    growth = growth_rates(inp, resolution)
    report = reporter(growth)
    problem = opt.VmecProblem.from_tuples(
        inp, [*objective_function_terms,
              (growth, opt.at_most(GROWTH_LIMIT_FRACTION * GROWTH_LIMIT), GROWTH_WEIGHT)],
        max_mode=MAX_MODE, use_ess=True, progress=not ci_smoke, evaluation_progress=not ci_smoke)
    monitor.problem = problem
    print(f"dof_names = {problem.dof_names}")
    start = report("start", problem.equilibrium_from_x(problem.x0))
    if start["unstable modes"] == N_MODES:
        raise SystemExit(f"all {N_MODES} computed modes are above GROWTH_LIMIT: raise N_MODES so none is cut off")
    step = PARAMETER_STEP * problem.scales
    result = least_squares(
        problem.residual, problem.x0, jac=problem.residual_jac, x_scale=step,
        bounds=(problem.x0 - MAX_PARAMETER_CHANGE * step, problem.x0 + MAX_PARAMETER_CHANGE * step),
        max_nfev=max_nfev, ftol=1e-6, xtol=1e-10, verbose=2, callback=monitor)
    inp = problem.input_from_x(result.x)
    report(f"basis {resolution}", problem.equilibrium_from_x(result.x))

### Check the result ##########################################################

# The optimizer's grid and bases are not the certificate: the seed and the
# optimized boundary are re-solved with more surfaces and Fourier modes, and
# their growth rates are read on the finer AGNI basis.
seed_input, final_input = (
    replace(deck.change_resolution(mpol=FINAL_MPOL, ntor=FINAL_MPOL, ntheta=2 * FINAL_MPOL + 6,
                                   nzeta=2 * FINAL_MPOL + 4),
            ns_array=np.array([FINAL_NS]), ftol_array=np.array([FINAL_FTOL]),
            niter_array=np.array([FINAL_NITER]))
    for deck in (seed_input, inp))
print("Running the equilibrium solve")
final_equilibrium = opt.solve_equilibrium(final_input, verbose=not ci_smoke, raise_on_max_iterations=True)
print(f"Running the seed equilibrium at NS = {FINAL_NS}")
seed_equilibrium = opt.solve_equilibrium(seed_input, verbose=not ci_smoke, raise_on_max_iterations=True)

### Print, plot and save ######################################################

report = reporter(growth_rates(final_input, CHECK_RESOLUTION))
seed, final = report("seed", seed_equilibrium), report("final", final_equilibrium)
print(f"\nNS = {FINAL_NS}, MPOL = {FINAL_MPOL}, AGNI {CHECK_RESOLUTION}, seed -> final:\n"
      f"max gamma^2 {seed['max gamma^2']:+.3e} -> {final['max gamma^2']:+.3e}, modes above "
      f"{GROWTH_LIMIT:g}: {seed['unstable modes']:.0f} -> {final['unstable modes']:.0f}\n"
      f"QI total {seed['constructed QI']:.4e} -> {final['constructed QI']:.4e}, "
      f"aspect {seed['aspect']:.4f} -> {final['aspect']:.4f}\n"
      f"mean iota {seed['mean iota']:.4f} -> {final['mean iota']:.4f}, "
      f"mirror {seed['mirror']:.4f} -> {final['mirror']:.4f}")

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}")
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}")
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}")
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}")
