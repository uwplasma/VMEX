#!/usr/bin/env python
"""Optimize a boundary for piecewise omnigenity with a magnetic well.

SciPy nonlinear least squares varies the boundary Fourier coefficients of a
vacuum equilibrium in stages of increasing mode number.
The residual vector holds the mapped pwO contour
variance, the aspect ratio, a floor on the rotational transform, the magnetic
well and a ceiling on the mirror ratio, and VMEX supplies its exact Jacobian.
The verified boundary is then compared with the seed by a matched NEO
calculation of epsilon_eff^(3/2). Requires vmex[neoclassical].
"""

import os
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import vmex as vj
from vmex import optimize as opt
from vmex.core.neoclassical import screen_transport
from vmex.core.pwo import FreeMapProblem, MappedPwOResidual

# Number of field periods, and the seed deck the boundary is shaped from:
NFP = 3
print(f"pwO optimization, NFP = {NFP}", flush=True)
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"

# Rotating-ellipse amplitude added to the circular seed. The exactly circular
# torus has zero first-order iota sensitivity; this gives the optimizer a basin:
SEED_PERTURBATION = 0.05

# Flux surfaces the pwO residual is evaluated on, and its Boozer resolution:
SURFACES = np.linspace(0.1, 0.9, 8)
MBOZ = 16

# Initial values of the pwO map (a, b, c, eta_min), and which of them the
# optimizer may change; remove a name to hold it fixed. Every value inside
# FreeMapProblem.MAP_BOUNDS is clipped to a one-to-one map on every surface:
MAP_PARAMETERS = dict(a=0.3, b=0.0, c=-2.0, eta_min=2.8)
FREE_MAP = ("a", "b", "c", "eta_min")

# Zero bootstrap current. The mapped field alone already has zero collisionless
# bootstrap geometry for every map; the current comes from the unmapped band where
# B_max lives. "band" flattens B across that band (sufficient, not necessary; DKX
# confirms it lowers the current, at higher edge eps_eff); None leaves it free:
BOOTSTRAP_TERM = None
BOOTSTRAP_WEIGHT = 1.0e3 if NFP == 3 else 1.0e4  # NFP 2 under-flattens at 1e3

# Mode ladder: highest boundary mode number varied in each stage, and the
# residual evaluations each stage may spend:
MAX_MODES = [1, 2, 3]
MAX_NFEV = [15]*len(MAX_MODES)
ASPECT_TARGET = 7.0
MAGNETIC_WELL_TARGET = 0          # 0 turns the well off
# MAGNETIC_WELL_TARGET = 0.01  # add a magnetic well (needed as the seed for pwO_optimization_finite_beta.py)
MAGNETIC_WELL_WEIGHT = 1e3
ELONGATION_LIMIT = 5.0           # lower limits cut alpha losses; 9 gave 5 % of alphas lost, 5 gives under 1 %
NS_ARRAY = np.array([35])
NITER_ARRAY = np.array([5000])
FTOL_ARRAY = np.array([1e-12])
STAGE_FTOL = [FTOL_ARRAY]*len(MAX_MODES)

# Stages that also minimize the smooth fast-ion proxy GammaC, its surfaces and weight:
GAMMA_C = [False]*len(MAX_MODES) #[False] * (len(MAX_MODES) - 2) + [True] * 2
GAMMA_C_SURFACES = tuple(SURFACES[1:])
GAMMA_C_WEIGHT = 100.0

# The last DKX_FINAL_STAGES stages also drive the DKX bootstrap <J.B> on DKX_SURFACES to zero
# (0 = off). The plasma is fixed: the Landreman-Buller-Drevlak 2.5 % profiles at ARIES-CS size.
# The boundary is optimized at the seed's size, where the same collisionality needs the density
# scaled by the size ratio and <J.B> scales by its square. The row is DKX's adjoint-traced
# pitch-angle operator with momentum restoring; verify the optimum with a converged DKX run.
# Spectral angles on 15 x 21 x 48 x 5 are within 8 % of the converged Fokker-Planck run on a
# 2-period design; the 11 x 11 finite-difference default is not converged on pwO.
# Residual units: MA T/m^2 at ARIES-CS size.
DKX_FINAL_STAGES = 0
DKX_SURFACES = (0.25, 0.55, 0.85)
DKX_WEIGHT = 30.0
DKX_RESOLUTION = dict(Ntheta=15, Nzeta=21, Nxi=48, NL=4, Nx=5)
ARIES_MINOR_RADIUS = 1.7044       # metres
ARIES_DENSITY, ARIES_TEMPERATURE = 2.38e20, 9.45e3  # ne (1 - s^5) in m^-3, Te = Ti (1 - s) in eV
DKX = [False] * (len(MAX_MODES) - DKX_FINAL_STAGES) + [True] * DKX_FINAL_STAGES

# Targets:
IOTA_FLOOR = 0.31 if NFP==1 else 0.42  # minimum |iota| over the profile; use 0.31 for NFP = 1
IOTA_CEILING = 0.9                # maximum |iota|: a profile that crosses iota = 1 (NFP 3) loses 2-5 % of the alphas; None leaves it free
MIRROR_LIMIT = 0.16               # maximum (Bmax-Bmin)/(Bmax+Bmin) on the pwO surfaces
AXIS_LIMIT = 0.25                 # maximum RMS helical excursion of the magnetic axis, metres
EDGE_JACOBIAN_FLOOR = 0.25        # minimum min/max Jacobian ratio in each of the three outer cells
PWO_WEIGHT = 1.0e3                # the seed's raw pwO variance is of order 0.01

# Step control. One scaled variable moves a low-order coefficient by
# PARAMETER_STEP metres, and a stage may move it MAX_PARAMETER_CHANGE steps:
PARAMETER_STEP = 0.05
MAX_PARAMETER_CHANGE = 5.0
ESS_ALPHA = 1.2                   # smaller values let high Fourier modes move more
VARY_MAJOR_RADIUS = False         # True optimizes RBC(0,0) instead of fixing it

# Equilibrium resolution: poloidal and toroidal mode numbers are max_mode + 2,
# but never below MINIMUM_MPOL:
MINIMUM_MPOL = 5

# Verification solve of the optimized boundary:
FINAL_NS = [37, 45, 55, 71]        # restarted in small steps: a large jump flips the Jacobian
FINAL_FTOL = 1.0e-13
FINAL_NITER = 30000

# Every output file name contains this:
OUTPUT_NAME = f"pwO_optimized_nfp{NFP}" + (f"_well{MAGNETIC_WELL_TARGET}" if MAGNETIC_WELL_TARGET > 0 else "")

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MAX_MODES, MAX_NFEV, STAGE_FTOL, GAMMA_C, DKX = [1], [4], [1.0e-11], [False], [False]
    FINAL_NS, FINAL_FTOL = [31], 1.0e-10

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

# VmecInput is frozen, so copy its arrays before shaping the seed boundary.
inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -SEED_PERTURBATION, SEED_PERTURBATION
inp = replace(inp, rbc=rbc, zbs=zbs)

### Set up the objective ######################################################

def max_mirror(equilibrium_state, solver_context):
    """Full-surface mirror ratio on the pwO surfaces, which the mapped variance does not see."""
    return pwo.diagnostics_state(equilibrium_state, solver_context)[3]


def boozer_spectrum(equilibrium_state, solver_context):
    """The field and iota the map reads; FreeMapProblem turns these rows into the pwO residual."""
    return pwo.spectrum_state(equilibrium_state, solver_context)


# Each term is (function, target, weight).
pwo = MappedPwOResidual(SURFACES, mboz=MBOZ, nboz=MBOZ, oversample=2, limit_map=True,
                        **MAP_PARAMETERS)
objective_function_terms = [
    (boozer_spectrum, 0.0, 1.0),  # must stay first: FreeMapProblem reads these rows
    (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (opt.min_abs_iota, opt.at_least(IOTA_FLOOR), 1000.0),
    (max_mirror, opt.at_most(MIRROR_LIMIT), 100.0),
    (opt.axis_excursion, opt.at_most(AXIS_LIMIT), 100.0),
    (opt.edge_jacobian_ratio, opt.at_least(EDGE_JACOBIAN_FLOOR), 100.0),
    (opt.max_elongation, opt.at_most(ELONGATION_LIMIT), 10.0),
]
if IOTA_CEILING:
    objective_function_terms.append((opt.max_abs_iota, opt.at_most(IOTA_CEILING), 1000.0))
if MAGNETIC_WELL_TARGET > 0:
    objective_function_terms.append(
        (opt.magnetic_well, MAGNETIC_WELL_TARGET, MAGNETIC_WELL_WEIGHT))

if any(DKX):
    from dkx.bootstrap import KineticBootstrapMismatch
    from vmex.core.bootstrap import KineticProfiles
    size = inp.rbc[inp.ntor, 0] / ASPECT_TARGET / ARIES_MINOR_RADIUS  # seed minor / ARIES-CS
    kinetic = KineticBootstrapMismatch(
        KineticProfiles(ARIES_DENSITY / size * np.array([1, 0, 0, 0, 0, -1.]),
                        ARIES_TEMPERATURE * np.array([1, -1.]), ARIES_TEMPERATURE * np.array([1, -1.])),
        DKX_SURFACES, mismatch=False, collision_model="pas+momentum_correction",
        resolution=DKX_RESOLUTION, spectral_angles=True)

    def dkx_j_dot_B(equilibrium_state, solver_context):
        """DKX <J.B> in MA T/m^2 at ARIES-CS size."""
        return kinetic.residuals_state(equilibrium_state, solver_context) * size**2

    kinetic._setup(int(NS_ARRAY[-1]), int(inp.nfp))  # DKX builds its host-side operators eagerly, not under a trace
    dkx_term = (dkx_j_dot_B, 0.0, DKX_WEIGHT)

report = opt.EquilibriumReporter(
    ("pwO total", pwo.total, ".6e"), ("aspect", opt.aspect_ratio, ".4f"),
    ("mean iota", opt.mean_iota, ".4f"), ("elongation", opt.max_elongation, ".4f"),
    ("axis excursion", opt.axis_excursion, ".4f"), ("magnetic well", opt.magnetic_well, ".3f"),
    ("max mirror", lambda state, rt: jnp.max(max_mirror(state, rt)), ".3f"))
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

seed_input = inp
print("Running the equilibrium solve", flush=True)
equilibrium = opt.solve_equilibrium(inp)
report("seed", equilibrium)
# Stages that share a boundary resolution and objective share ONE problem, as in
# QA_optimization.py: every jitted graph is compiled once for the whole group.
group_of = {max_mode: (max(max_mode + 2, MINIMUM_MPOL), gamma_c, dkx)
            for max_mode, gamma_c, dkx in zip(MAX_MODES, GAMMA_C, DKX)}
group_max_mode = {
    max_mode: max(other for other in MAX_MODES if group_of[other] == group_of[max_mode])
    for max_mode in MAX_MODES}
gamma_c_term = (opt.GammaC(GAMMA_C_SURFACES), 0.0, GAMMA_C_WEIGHT)
problem, group = None, None
for max_mode, max_nfev, stage_ftol in zip(MAX_MODES, MAX_NFEV, STAGE_FTOL):
    print(f"\n===== pwO stage, max_mode = {max_mode} =====", flush=True)
    if group_of[max_mode] != group:
        group = group_of[max_mode]
        mpol, gamma_c, dkx = group
        # The decks' iteration caps are too low for a new resolution's seed solve.
        inp = replace(inp, delt=0.5, ftol_array=stage_ftol,
                      ns_array=NS_ARRAY,
                      niter_array=NITER_ARRAY).change_resolution(
            mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
        problem = opt.VmecProblem.from_tuples(
            inp, objective_function_terms + [gamma_c_term] * gamma_c + [dkx_term for _ in range(dkx)],
            max_mode=group_max_mode[max_mode],
            vary_major_radius=VARY_MAJOR_RADIUS, use_ess=True,
            ess_alpha=ESS_ALPHA, restart_from=equilibrium,
            progress=True)
        x = problem.x0
        monitor.problem = problem
        if not ci_smoke:
            problem.compile_residual_and_jacobian()
    stage = problem.subproblem(max_mode=max_mode, x=x)
    print(f"dof_names = {stage.dof_names}", flush=True)
    joint = FreeMapProblem(stage, pwo, equilibrium, MAP_PARAMETERS, FREE_MAP, weight=PWO_WEIGHT,
                           band_weight=BOOTSTRAP_WEIGHT if BOOTSTRAP_TERM == "band" else 0.)
    # Map variables are sigmoid-scaled, so a unit step spans their bounds.
    step = np.concatenate((PARAMETER_STEP * stage.scales, np.ones(len(FREE_MAP))))
    change = np.concatenate((MAX_PARAMETER_CHANGE * step[:joint.nx], np.full(len(FREE_MAP), np.inf)))
    result = opt.scipy_least_squares(
        joint.residual, joint.x0, jac=joint.residual_jac,
        x_scale=step, max_nfev=max_nfev, bounds=(joint.x0 - change, joint.x0 + change),
        ftol=1e-6, xtol=1e-10, verbose=2, callback=monitor)
    x = stage.embed(result.x[:joint.nx])
    MAP_PARAMETERS = joint.values(result.x)
    pwo.options.update(MAP_PARAMETERS)
    print(f"map = {MAP_PARAMETERS}", flush=True)
    inp = problem.input_from_x(x)
    equilibrium = problem.equilibrium_from_x(x)
    report(f"mode {max_mode}", equilibrium)

### Check the result ##########################################################

# The optimizer's grid is not the certificate: re-solve the optimized boundary
# on a finer radial grid to a tighter tolerance and quote that.
final_resolution = dict(ftol_array=np.array([FINAL_FTOL]), niter_array=np.array([FINAL_NITER]))
final_equilibrium = equilibrium
for ns in FINAL_NS:
    final_input = replace(inp, ns_array=np.array([ns]), **final_resolution)
    print("Running the equilibrium solve", flush=True)
    final_equilibrium = opt.solve_equilibrium(
        final_input, initial_state=final_equilibrium.solution,
        verbose=not ci_smoke, raise_on_max_iterations=True)

# Matched NEO: the seed on the same radial grid, the same half-mesh surfaces.
print("Running the equilibrium solve", flush=True)
seed_equilibrium = opt.solve_equilibrium(
    replace(seed_input, ns_array=np.array([FINAL_NS[-1]]), **final_resolution),
    verbose=False, raise_on_max_iterations=True)
half_mesh = (np.arange(FINAL_NS[-1] - 1) + 0.5) / (FINAL_NS[-1] - 1)
neo_surfaces = half_mesh[np.abs(half_mesh[:, None] - SURFACES).argmin(axis=0)]
seed_Q = screen_transport(seed_equilibrium.wout, neo_surfaces)
final_Q = screen_transport(final_equilibrium.wout, neo_surfaces)
print(f"epsilon_eff^(3/2) at s = {neo_surfaces}: seed {seed_Q}, final {final_Q}", flush=True)

### Print, plot and save ######################################################

final_total = report("final", final_equilibrium)["pwO total"]
opt.report_targets(final_equilibrium, aspect=ASPECT_TARGET, iota_floor=IOTA_FLOOR,
                   well_floor=MAGNETIC_WELL_TARGET or None)
print(f"\npwO total {final_total:.3e}", flush=True)

input_path = final_input.to_indata(f"input.{OUTPUT_NAME}")
wout_path = vj.write_wout(f"wout_{OUTPUT_NAME}.nc", final_equilibrium.wout)
print(f"Wrote {input_path}\nWrote {wout_path}", flush=True)
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}", flush=True)
print(f"Wrote {monitor.plot(f'{OUTPUT_NAME}_objectives.png')}", flush=True)
for path in vj.plot_wout(wout_path, ".").values():
    print(f"Wrote {path}", flush=True)
