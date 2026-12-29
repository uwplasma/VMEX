#!/usr/bin/env python
"""Make the current of a finite-beta QI equilibrium equal to DKX's bootstrap current at a fixed boundary.

The boundary and the pressure stay as in the input deck. self_consistent_bootstrap
alternates an equilibrium solve and DKX's <j.B> at the ambipolar E_r of each kinetic
surface (pip install "vmex[neoclassical]") until the current profile stops changing.

The bootstrap current of a QI field is small, so the resolution decides its value and
can decide its sign. The result is therefore checked on a finer equilibrium, and there
each DKX setting is refined by itself at the same E_r. The relative changes are added
up: an estimate of the grid error, not a bound. The script fails if the rms difference
between VMEX and DKX reaches 5 % of DKX's current for the base grid, or after any of the
refinements, added one after the other in the order listed.

DKX runs one surface at a time to limit the memory. It needs DKX 3.1.0: the released
3.0.3 compiles again for every surface and keeps each one in memory.
"""

import json
import os
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dkx.bootstrap import KineticBootstrapMismatch
from scipy.interpolate import PchipInterpolator

import vmex as vj
from vmex import optimize as opt
from vmex.core.bootstrap import (ELEMENTARY_CHARGE, KineticProfiles,
                                 self_consistent_bootstrap, vmec_j_dot_B)

# Boundary, pressure and starting current (nfp = 2, beta = 1.5 %):
INPUT_FILE = Path(__file__).resolve().parent / "data" / "input.QI_nfp2_beta1p5"

# Equilibrium of the current updates and the finer one of the check: mpol = ntor, then
# the radial grids and force tolerances of the multigrid ladder:
PICARD_EQUILIBRIUM = (9, [91], [1e-16])
FINAL_EQUILIBRIUM = (11, [31, 91, 151], [1e-12, 1e-14, 1e-17])
NITER = 100000

# Surfaces of the DKX solves (half-mesh points of all three radial grids), their grid, the
# Boozer resolution mboz = nboz, the first guesses of the ambipolar E_r in kV/m and the
# Newton tolerance on E_r:
KINETIC_SURFACES = (11 / 60, 23 / 60, 35 / 60, 47 / 60)
KINETIC_GRID = dict(Ntheta=17, Nzeta=53, Nxi=64, Nx=6, NL=4, mboz=10)
ER_INITIAL = (-3.0, -6.0, -9.0, -13.0)
ER_TOLERANCE = 0.05

# Refinements of the check: (changes of KINETIC_GRID for the base, the refined setting).
# A coarser base in another direction keeps the memory of the refined solve in reach.
# This can overstate a change: at s = 0.183 Nxi 64 to 80 gives 4.8 % from Nzeta = 45, but
# from Nzeta = 53 Nxi 96 and 128 differ from 64 by only 1.0 and 0.2 %:
REFINEMENTS = [
    (dict(Nzeta=45), dict(Nx=8)),
    (dict(Nzeta=45), dict(Nxi=80)),
    (dict(Nzeta=45, Nx=5), dict(Ntheta=21)),
    (dict(Nx=5), dict(Nzeta=61)),
    (dict(), dict(mboz=16)),
]

# Updates of the current: at most this many equilibria, the relative change of I'(s)
# that ends them, and the degree and grid of the fitted profile:
PICARD_ITERATIONS = 5
PICARD_TOLERANCE = 0.05
PICARD_DEGREE = 9
PICARD_SURFACES = np.linspace(0.02, 0.98, 25)

# rms(<j.B> VMEX - DKX) / rms(<j.B> DKX) must stay below this for the base grid and after
# each refinement, added in the order listed:
CONSISTENCY_LIMIT = 0.05

OUTPUT_NAME = "QI_bootstrap_kinetic"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    PICARD_EQUILIBRIUM = FINAL_EQUILIBRIUM = (5, [31], [1e-10])
    KINETIC_SURFACES, ER_INITIAL = (29 / 60,), (-7.0,)
    KINETIC_GRID = dict(Ntheta=9, Nzeta=9, Nxi=32, Nx=5, NL=4, mboz=6)
    REFINEMENTS = [(dict(), dict(Nx=6))]
    PICARD_ITERATIONS = 2
    CONSISTENCY_LIMIT = np.inf

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium and the profiles ###################################


def at_resolution(deck, resolution):
    """The deck at (mpol = ntor, radial grids, force tolerances)."""
    mpol, ns, ftol = resolution
    deck = deck.change_resolution(mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
    return replace(deck, ns_array=np.array(ns), ftol_array=np.array(ftol),
                   niter_array=np.full(len(ns), NITER))


inp = at_resolution(vj.VmecInput.from_file(INPUT_FILE), PICARD_EQUILIBRIUM)

# ne = n0 (1 - s^5) and Te = Ti = T0 (1 - s) give the pressure 2 e ne Te of the deck.
# n0 and T0 scale with beta^(1/3) and beta^(2/3) from 3e20 m^-3 and 15 keV at beta = 5 %.
scale = inp.pres_scale / (2 * ELEMENTARY_CHARGE * 3.0e20 * 15.0e3)
n0, T0 = 3.0e20 * scale ** (1 / 3), 15.0e3 * scale ** (2 / 3)
profiles = KineticProfiles(n0 * np.array([1, 0, 0, 0, 0, -1]),
                           T0 * np.array([1, -1]), T0 * np.array([1, -1]))

### The kinetic current #######################################################


def dkx_current(equilibrium, grid, prescribed=None):
    """<j.B> [A T/m^2] and E_r [kV/m] on the kinetic surfaces, at the ambipolar or a prescribed E_r."""
    residuals = [float(getattr(equilibrium.wout, name)) for name in ("fsqr", "fsqz", "fsql")]
    ftol = equilibrium.inp.ftol_array[-1]
    if not (equilibrium.result.converged and all(np.isfinite(x) and 0 <= x <= ftol for x in residuals)):
        raise RuntimeError(f"the equilibrium did not reach its force tolerance: {residuals}")
    grid = dict(grid)
    boozer = grid.pop("mboz")
    state, runtime = equilibrium.state, equilibrium.runtime
    currents, fields = [], []
    for i, s in enumerate(KINETIC_SURFACES):
        field = (dict(ambipolar=True, er_initial=ER_INITIAL[i], er_tol=ER_TOLERANCE)
                 if prescribed is None else dict(er_kV_per_m=float(prescribed[i])))
        kinetic = KineticBootstrapMismatch(
            profiles, (s,), resolution=grid, minor_radius=float(equilibrium.wout.Aminor_p),
            spectral_angles=True, mboz=boozer, nboz=boozer, **field)
        roots = None
        if prescribed is None:
            roots = kinetic.roots(state, runtime)
            if kinetic.unconverged:
                raise RuntimeError(f"no ambipolar E_r found at s = {s}")
        currents.append(float(kinetic.current_profiles(state, runtime, roots=roots)[2][0]))
        fields.append(float(roots[0][0]) if prescribed is None else float(prescribed[i]))
        print(f"  s = {s:.3f}: E_r {fields[-1]:+.3f} kV/m, DKX <j.B> {currents[-1] / 1e3:+.3f} kA T/m^2")
        if not np.isfinite([currents[-1], fields[-1]]).all() or currents[-1] == 0:
            raise RuntimeError(f"the DKX solve failed at s = {s}")
    return np.array(currents), np.array(fields)


def kinetic_current(equilibrium, s_eval, _):
    """DKX <j.B> on s_eval: monotone cubic through the kinetic surfaces, zero at s = 0 and 1."""
    j_dkx, _ = dkx_current(equilibrium, KINETIC_GRID)
    return PchipInterpolator(np.r_[0.0, KINETIC_SURFACES, 1.0], np.r_[0.0, j_dkx, 0.0])(s_eval)


def mismatch(j_vmex, j_dkx):
    """Relative rms difference between VMEX and DKX <j.B>."""
    denom = float(np.mean(j_dkx**2))
    if not np.isfinite(denom) or denom <= 0.0:
        raise RuntimeError("a current is zero or not finite")
    return float(np.sqrt(np.mean((j_vmex - j_dkx) ** 2) / denom))


### Update the current ########################################################

print("===== current updates =====")
picard = self_consistent_bootstrap(
    inp, profiles, 0, n_iter=PICARD_ITERATIONS, tol=PICARD_TOLERANCE, degree=PICARD_DEGREE,
    s_eval=PICARD_SURFACES, current_model=kinetic_current, verbose=True)
if not (picard.converged or ci_smoke):
    raise RuntimeError("the current profile did not stop changing")

### Check the result ##########################################################

print("===== finer equilibrium =====")
final_input = at_resolution(picard.input, FINAL_EQUILIBRIUM)
final = opt.solve_equilibrium(final_input, raise_on_max_iterations=True)
j_vmex = np.asarray(vmec_j_dot_B(final.state, final.runtime, surfaces=np.array(KINETIC_SURFACES)))
j_dkx, e_r = dkx_current(final, KINETIC_GRID)
errors, change, pairs = {"base": mismatch(j_vmex, j_dkx)}, np.zeros(len(KINETIC_SURFACES)), []
for coarser, finer in REFINEMENTS:
    base = {**KINETIC_GRID, **coarser}
    name = ", ".join(f"{k} {base[k]} to {v}" for k, v in finer.items())
    print(f"===== {name} =====")
    j_base, j_fine = (dkx_current(final, grid, e_r)[0] for grid in (base, {**base, **finer}))
    pairs.append(dict(setting=name, base=j_base.tolist(), refined=j_fine.tolist()))
    change += j_fine / j_base - 1
    errors[name] = mismatch(j_vmex, j_dkx * (1 + change))
j_refined = j_dkx * (1 + change)
if not np.isfinite([*j_vmex, *j_refined, *errors.values()]).all() or (j_refined == 0).any():
    raise RuntimeError("a current is zero or not finite")

### Print, plot and save ######################################################

for s, e, v, k, r in zip(KINETIC_SURFACES, e_r, j_vmex, j_dkx, j_refined):
    print(f"[final] s = {s:.3f}: E_r {e:+.3f} kV/m, <j.B> VMEX {v / 1e3:+.3f}, DKX {k / 1e3:+.3f} kA T/m^2, "
          f"difference {abs(v / k - 1):.1%}, after the refinements {abs(v / r - 1):.1%}")
print("[final] rms(VMEX - DKX) / rms(DKX), refinements added in turn:")
for name, error in errors.items():
    print(f"[final]   {name}: {error:.4f}")

print(f"Wrote {final_input.to_indata(f'input.{OUTPUT_NAME}')}")
print(f"Wrote {vj.write_wout(f'wout_{OUTPUT_NAME}.nc', final.wout)}")
Path(f"{OUTPUT_NAME}.json").write_text(json.dumps(
    dict(s=KINETIC_SURFACES, er_kV_per_m=e_r.tolist(), vmex=j_vmex.tolist(), dkx=j_dkx.tolist(),
         refinements=pairs, change=change.tolist(), mismatch=errors,
         curtor=[step["curtor"] for step in picard.history]), indent=1, allow_nan=False) + "\n")
print(f"Wrote {OUTPUT_NAME}.json")

figure, axis = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
axis.plot(KINETIC_SURFACES, j_dkx / 1e3, "s", ms=11, mfc="none", mew=2, label="DKX at the ambipolar $E_r$")
axis.plot(KINETIC_SURFACES, j_vmex / 1e3, "o", ms=6, label="VMEX equilibrium")
axis.set(xlabel="normalized toroidal flux $s$",
         ylabel=r"$\langle \mathbf{j}\cdot\mathbf{B}\rangle$ [kA T/m$^2$]", xlim=(0, 1))
axis.legend(frameon=False)
figure.savefig(f"{OUTPUT_NAME}.png", dpi=200)
print(f"Wrote {OUTPUT_NAME}.png")

if max(errors.values()) >= CONSISTENCY_LIMIT:
    raise SystemExit("The equilibrium current does not match DKX.")
