#!/usr/bin/env python
"""Seed a fixed-boundary VMEX optimization from a NEARAX near-axis equilibrium.

Constructs a second-order quasi-axisymmetric near-axis expansion with the
third-order flux-constraint boundary correction (``order="r3"``) using NEARAX
(Landreman & Sengupta, J. Plasma Phys. 85, 815850601, 2019, section 5.1) at
modest aspect ratio, which lowers the initial VMEX two-term QS total on this
deck from ``4.30e-2`` to ``1.89e-2``. Maps the finite-radius boundary into
an in-memory VMEX ``VmecInput``, verifies the fixed-boundary equilibrium
against the near-axis rotational transform, and runs a short differentiable
VMEX least-squares optimization for two-term quasisymmetry. The optimization
targets the seed aspect ratio and penalizes ``min |iota|`` below 98% of the
near-axis magnitude rather than fixing the rotational transform.

Install the optional NEARAX package (not included in ``vmex[all]``) before
running this script:
``python -m pip install git+https://github.com/uwplasma/NEARAX.git``.
Set ``SAVE_PLOT = True`` near the top of the script to save a compact summary
figure to the working directory.

To adapt this script to another symmetry class from NEARAX:
- Quasi-helical symmetry: pass a helical-axis ``nearax.Qsc`` seed and set
  ``HELICITY_N`` to the signed frame helicity ``sG * spsi * near_axis.helicity``.
- Quasi-isodynamic symmetry: construct a first-order seed with ``nearax.Qic``
  (first-order ``Qic`` has no ``r_singularity`` attribute, so drop that check),
  increase ``NTOR`` and the solver iteration limits for the pinch-point
  geometry, replace ``QuasisymmetryRatioResidual`` with
  ``vmex.core.qi.ConstructedQIResidual``, evaluate totals with
  ``total_state(state, runtime)`` or ``total(eq)`` instead of ``total(wout)``,
  and replace the ``qs.profile(wout)`` panel in the optional plot because
  ``ConstructedQIResidual`` has no ``profile(wout)`` method.
"""

import os
import time
from dataclasses import replace
from pathlib import Path

import jax

# Enable 64-bit floating-point arithmetic before creating any JAX arrays.
jax.config.update("jax_enable_x64", True)

import numpy as np

from vmex import optimize as opt
from vmex.core.plotting import surface_rz

# Second-order QA with third-order flux-constraint boundary correction
# (Landreman & Sengupta 2019, sec. 5.1):
NFP = 2
AXIS_RC = [1.0, 0.155, 0.0102]
AXIS_ZS = [0.0, 0.154, 0.0111]
ETABAR = 0.64
B2C = -0.00322
ORDER = "r3"
NPHI = 61

# Finite minor radius [m] (well below r_singularity ~ 0.226 m, aspect ~ 9.7):
RADIUS = 0.10
NTHETA_NEARAX = 24

# Fixed-boundary VMEX resolution and optimization budget:
MPOL = 5
NTOR = 5
STAGE_NS = 21
STAGE_FTOL = 1.0e-11
STAGE_NITER = 4000

# Two-term quasisymmetry residual surfaces and helicity (m=1, n=0 for QA):
SURFACES = np.linspace(0.2, 1.0, 5)
HELICITY_M = 1
HELICITY_N = 0

# Differentiable optimization controls:
MAX_MODE = 3
MAX_NFEV = 12
PARAMETER_STEP = 0.02
MAX_PARAMETER_CHANGE = 5.0
ESS_ALPHA = 1.2
IOTA_FLOOR_FRACTION = 0.98
IOTA_WEIGHT = 20.0

# Finer radial verification solve of both seed and optimized boundaries:
VERIFY_NS = 31
VERIFY_FTOL = 1.0e-12
VERIFY_NITER = 5000

# Set SAVE_PLOT = True to save a compressed summary figure:
SAVE_PLOT = False
PLOT_PATH = Path("nearax_to_vmex_optimization_summary.png")

# VMEX_EXAMPLES_CI=1 runs a short smoke pass for automated verification:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MPOL = 4
    MAX_MODE = 1
    MAX_NFEV = 4
    STAGE_NS = 15
    STAGE_FTOL = 1.0e-10
    VERIFY_NS = 17
    VERIFY_FTOL = 1.0e-10

###############################################################################
# End of input parameters.
###############################################################################

try:
    import nearax
except ImportError as error:
    raise ImportError(
        "Install the optional NEARAX package to run this example: "
        "python -m pip install git+https://github.com/uwplasma/NEARAX.git"
    ) from error

t_start = time.perf_counter()

### 1. Build the near-axis equilibrium with NEARAX ############################

print(f"Constructing {ORDER} QA near-axis equilibrium with NEARAX...")
t_na = time.perf_counter()
near_axis = nearax.Qsc(
    rc=AXIS_RC,
    zs=AXIS_ZS,
    nfp=NFP,
    etabar=ETABAR,
    B2c=B2C,
    order=ORDER,
    nphi=NPHI,
)
na_iota_vmec = float(-near_axis.inputs.sG * near_axis.inputs.spsi * near_axis.iota)
r_singularity = float(near_axis.r_singularity)
print(
    f"NEARAX solve ({time.perf_counter() - t_na:.2f} s): "
    f"iota (VMEC sign) = {na_iota_vmec:.6f}, "
    f"r_singularity = {r_singularity:.4f} m, "
    f"r / r_singularity = {RADIUS / r_singularity:.2f}"
)

### 2. Map the finite-radius boundary into a VMEX fixed-boundary input ########

print("Converting NEARAX finite-radius boundary to VMEX VmecInput...")
nearax_problem = nearax.to_vmex_problem(
    near_axis,
    r=RADIUS,
    ntheta=NTHETA_NEARAX,
    mpol=MPOL - 1,
    ntor=NTOR,
    ns_array=(STAGE_NS,),
    ftol=STAGE_FTOL,
    max_iterations=STAGE_NITER,
    qs_surfaces=(),
)
boundary = nearax_problem.boundary
print(
    "Boundary conversion: "
    f"max R error = {float(boundary.maximum_R_reconstruction_error):.3e} m, "
    f"max Z error = {float(boundary.maximum_Z_reconstruction_error):.3e} m"
)

seed_input = replace(nearax_problem.input, delt=0.5).change_resolution(
    mpol=MPOL,
    ntor=NTOR,
    ntheta=2 * MPOL + 6,
    nzeta=2 * NTOR + 4,
)

### 3. Converge the initial fixed-boundary VMEX equilibrium ###################

print("Solving initial fixed-boundary equilibrium with VMEX...")
t_seed = time.perf_counter()
seed_eq = opt.solve_equilibrium(seed_input, raise_on_max_iterations=True)
seed_fres = max(float(seed_eq.wout.fsqr), float(seed_eq.wout.fsqz), float(seed_eq.wout.fsql))

qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=HELICITY_M, helicity_n=HELICITY_N)
seed_aspect = float(opt.aspect_ratio(seed_eq.state, seed_eq.runtime))
seed_axis_iota = float(seed_eq.wout.iotaf[0])
seed_min_iota = float(opt.min_abs_iota(seed_eq.state, seed_eq.runtime))
seed_mean_iota = float(opt.mean_iota(seed_eq.state, seed_eq.runtime))
seed_qs = float(qs.total(seed_eq.wout))
print(
    f"Initial VMEX solve ({time.perf_counter() - t_seed:.2f} s): "
    f"max force residual = {seed_fres:.2e}, "
    f"aspect = {seed_aspect:.4f}, "
    f"min |iota| = {seed_min_iota:.6f}, "
    f"axis iota = {seed_axis_iota:.6f} (near-axis {na_iota_vmec:.6f}), "
    f"mean iota = {seed_mean_iota:.6f}, "
    f"QS total = {seed_qs:.6e}"
)

### 4. Run differentiable VMEX optimization on top of the NEARAX seed #########

iota_floor = abs(na_iota_vmec) * IOTA_FLOOR_FRACTION
objective_terms = [
    (qs, 0.0, 1.0),
    (opt.aspect_ratio, seed_aspect, 1.0),
    (opt.min_abs_iota, opt.at_least(iota_floor), IOTA_WEIGHT),
]

print(
    f"\nRunning differentiable VMEX optimization (max_mode={MAX_MODE}, "
    f"max_nfev={MAX_NFEV}, aspect_target={seed_aspect:.4f}, "
    f"min_|iota|_floor={iota_floor:.6f})..."
)
t_opt = time.perf_counter()
problem = opt.VmecProblem.from_tuples(
    seed_input,
    objective_terms,
    max_mode=MAX_MODE,
    vary_major_radius=False,
    use_ess=True,
    ess_alpha=ESS_ALPHA,
    restart_from=seed_eq,
    progress=False,
    evaluation_progress=False,
)
step = PARAMETER_STEP * problem.scales
r_initial = problem.residual(problem.x0)
cost_initial = 0.5 * float(np.dot(r_initial, r_initial))
result = opt.scipy_least_squares(
    problem.residual,
    problem.x0,
    jac=problem.residual_jac,
    x_scale=step,
    max_nfev=MAX_NFEV,
    bounds=(
        problem.x0 - MAX_PARAMETER_CHANGE * step,
        problem.x0 + MAX_PARAMETER_CHANGE * step,
    ),
    ftol=1.0e-6,
    xtol=1.0e-10,
    verbose=2,
)
opt_seconds = time.perf_counter() - t_opt
opt_input = problem.input_from_x(result.x)
print(
    f"Optimization ({result.nfev} fev, {result.njev} jev, {opt_seconds:.2f} s): "
    f"cost {cost_initial:.6e} -> {float(result.cost):.6e}"
)

### 5. Verify both seed and optimized boundaries on a finer radial grid #######

print(f"\nVerifying seed and optimized equilibria at ns={VERIFY_NS}, ftol={VERIFY_FTOL:.1e}...")
t_verify = time.perf_counter()
verify_seed_input = replace(
    seed_input,
    ns_array=np.array([VERIFY_NS]),
    ftol_array=np.array([VERIFY_FTOL]),
    niter_array=np.array([VERIFY_NITER]),
)
verify_opt_input = replace(
    opt_input,
    ns_array=np.array([VERIFY_NS]),
    ftol_array=np.array([VERIFY_FTOL]),
    niter_array=np.array([VERIFY_NITER]),
)
verify_seed_eq = opt.solve_equilibrium(verify_seed_input, raise_on_max_iterations=True)
verify_opt_eq = opt.solve_equilibrium(verify_opt_input, raise_on_max_iterations=True)
verify_seconds = time.perf_counter() - t_verify

seed_v_fres = max(
    float(verify_seed_eq.wout.fsqr),
    float(verify_seed_eq.wout.fsqz),
    float(verify_seed_eq.wout.fsql),
)
opt_v_fres = max(
    float(verify_opt_eq.wout.fsqr),
    float(verify_opt_eq.wout.fsqz),
    float(verify_opt_eq.wout.fsql),
)
seed_v_qs = float(qs.total(verify_seed_eq.wout))
opt_v_qs = float(qs.total(verify_opt_eq.wout))
seed_v_aspect = float(opt.aspect_ratio(verify_seed_eq.state, verify_seed_eq.runtime))
opt_v_aspect = float(opt.aspect_ratio(verify_opt_eq.state, verify_opt_eq.runtime))
seed_v_min_iota = float(opt.min_abs_iota(verify_seed_eq.state, verify_seed_eq.runtime))
opt_v_min_iota = float(opt.min_abs_iota(verify_opt_eq.state, verify_opt_eq.runtime))
seed_v_iota = float(opt.mean_iota(verify_seed_eq.state, verify_seed_eq.runtime))
opt_v_iota = float(opt.mean_iota(verify_opt_eq.state, verify_opt_eq.runtime))

print(
    f"Verification solves ({verify_seconds:.2f} s, "
    f"min |iota| floor = {iota_floor:.6f}, axis_iota shown for comparison only):"
)
print(
    f"  NEARAX seed (VMEX): max_fres={seed_v_fres:.2e}, aspect={seed_v_aspect:.4f}, "
    f"min_|iota|={seed_v_min_iota:.6f}, axis_iota={float(verify_seed_eq.wout.iotaf[0]):.6f}, "
    f"mean_iota={seed_v_iota:.6f}, QS={seed_v_qs:.6e}"
)
print(
    f"  Optimized   (VMEX): max_fres={opt_v_fres:.2e}, aspect={opt_v_aspect:.4f}, "
    f"min_|iota|={opt_v_min_iota:.6f}, axis_iota={float(verify_opt_eq.wout.iotaf[0]):.6f}, "
    f"mean_iota={opt_v_iota:.6f}, QS={opt_v_qs:.6e}"
)
print(f"QS reduction factor: {seed_v_qs / opt_v_qs:.2f}x")
print(f"Total elapsed: {time.perf_counter() - t_start:.2f} s")

### 6. Optional compressed summary plot (SAVE_PLOT = True) ####################

if SAVE_PLOT:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theta_grid = np.linspace(0.0, 2.0 * np.pi, 160)
    phi_cuts = np.array([0.0, np.pi / NFP])
    r_seed, z_seed = surface_rz(verify_seed_eq.wout, s_index=-1, theta=theta_grid, phi=phi_cuts)
    r_opt, z_opt = surface_rz(verify_opt_eq.wout, s_index=-1, theta=theta_grid, phi=phi_cuts)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))

    for phi_idx, style in enumerate(("-", "--")):
        phi_label = r"$\phi = 0$" if phi_idx == 0 else r"$\phi = \pi / N_{\mathrm{fp}}$"
        axes[0].plot(
            r_seed[:, phi_idx],
            z_seed[:, phi_idx],
            color="tab:blue",
            linestyle=style,
            label=f"NEARAX seed ({phi_label})",
        )
        axes[0].plot(
            r_opt[:, phi_idx],
            z_opt[:, phi_idx],
            color="tab:orange",
            linestyle=style,
            label=f"VMEX opt ({phi_label})",
        )
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("R [m]")
    axes[0].set_ylabel("Z [m]")
    axes[0].set_title("LCFS cross-sections")
    axes[0].legend(fontsize=7.5)

    s_grid = np.linspace(0.0, 1.0, VERIFY_NS)
    axes[1].axhline(na_iota_vmec, color="black", linestyle=":", label="NEARAX axis iota")
    axes[1].plot(s_grid, np.asarray(verify_seed_eq.wout.iotaf), color="tab:blue", label="NEARAX seed")
    axes[1].plot(s_grid, np.asarray(verify_opt_eq.wout.iotaf), color="tab:orange", label="VMEX optimized")
    axes[1].set_xlabel("normalized toroidal flux s")
    axes[1].set_ylabel(r"$\iota(s)$ (VMEC sign)")
    axes[1].set_title("Rotational transform")
    axes[1].legend(fontsize=8)

    qs_seed_prof = np.asarray(qs.profile(verify_seed_eq.wout))
    qs_opt_prof = np.asarray(qs.profile(verify_opt_eq.wout))
    axes[2].semilogy(SURFACES, qs_seed_prof, "o-", color="tab:blue", label="NEARAX seed")
    axes[2].semilogy(SURFACES, qs_opt_prof, "s-", color="tab:orange", label="VMEX optimized")
    axes[2].set_xlabel("normalized toroidal flux s")
    axes[2].set_ylabel("surface QS residual")
    axes[2].set_title("Quasisymmetry profile")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {PLOT_PATH} ({PLOT_PATH.stat().st_size / 1024:.1f} KiB)")
