#!/usr/bin/env python
"""Free boundary from the three plasma-vacuum interface conditions, next to NESTOR.

A free boundary without an edge sheet current satisfies three conditions on the
plasma boundary: ``B . n = 0``, pressure balance and continuity of the tangential
field (Conlin et al. 2024, arXiv:2412.05680, Section 3).  NESTOR enforces the
first two and accepts any tangential jump, so a VMEC/NESTOR equilibrium may carry
a sheet current.

This solves the Landreman & Paul (2021) QA plasma at 0.5% beta in its fitted
ESSOS coils from ``data/input.LandremanPaul2021_QA_three_terms``, whose
``LTHREE_TERMS = T`` asks for the three-term solve, and with NESTOR.  NESTOR's
boundary has the deck's modes, like the fit's, and is re-solved at the fit's
interior resolution, two modes finer, so both are scored on one interior.  It
prints the interface residuals of both on a grid twice the fit's, the edge
rotational transform and the distance between the two boundaries.  The same
deck runs from the command line, in the ``data`` directory:

    vmex input.LandremanPaul2021_QA_three_terms --coils ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json
"""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

import vmex as vj

jax.config.update("jax_enable_x64", True)

# The deck (boundary m <= 2, |n| <= 3, ns 13; the interior is two modes finer) and its fitted coils:
DATA_DIR = Path(__file__).resolve().parent / "data"
INPUT_FILE = DATA_DIR / "input.LandremanPaul2021_QA_three_terms"
COILS_FILE = DATA_DIR / "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json"

# Interface points per direction over one field period for scoring both boundaries (the fit uses 48):
SCORE_GRID = 96

OUTPUT_NAME = "three_terms"

###############################################################################
# End of input parameters.
###############################################################################

from essos.coils import Coils  # noqa: E402 (deferred import)
from essos.fields import BiotSavart  # noqa: E402
from vmex.core.freeboundary_three_terms import interior_input  # noqa: E402
from vmex.core.optimize import solve_equilibrium  # noqa: E402

field = BiotSavart(Coils.from_json(str(COILS_FILE)))  # the coils' exact filament field (no field table)
inp = vj.VmecInput.from_file(INPUT_FILE)


def lcfs_distance_mm(a, b, nphi=5, ntheta=181):
    """Largest distance from ``a``'s last closed surface to ``b``'s over a few toroidal planes [mm]."""
    worst = 0.0
    theta, fine = np.linspace(0, 2 * np.pi, ntheta), np.linspace(0, 2 * np.pi, 4 * ntheta)
    for phi in np.linspace(0, np.pi / int(a.nfp), nphi):
        def rz(w, t):
            angle = np.outer(t, np.asarray(w.xm)) - np.asarray(w.xn) * phi
            return np.cos(angle) @ np.asarray(w.rmnc)[-1], np.sin(angle) @ np.asarray(w.zmns)[-1]
        (R, Z), (R0, Z0) = rz(a, theta), rz(b, fine)
        worst = max(worst, float(np.max(np.min(np.hypot(R[:, None] - R0[None], Z[:, None] - Z0[None]), axis=1))))
    return 1e3 * worst


def summary(name, wout):
    report = vj.PlasmaVacuumInterface.from_wout(wout, nphi=SCORE_GRID, ntheta=SCORE_GRID).report(field)
    return (f"{name}: B.n {report.normal:.2e}, pressure balance {report.pressure:.2e}, sheet current "
            f"{report.sheet_current:.2e}; iota edge {float(np.asarray(wout.iotaf)[-1]):+.5f}")


nestor_inp = replace(inp, lthree_terms=False)
nestor_free = vj.wout_from_result(nestor_inp, vj.solve_free_boundary_multigrid(nestor_inp, external_field=field))
rbc, zbs = np.zeros_like(inp.rbc), np.zeros_like(inp.zbs)  # NESTOR's last surface as the deck's boundary
for m, n, r, z in zip(np.asarray(nestor_free.xm, int), np.asarray(nestor_free.xn, int) // int(inp.nfp),
                      np.asarray(nestor_free.rmnc)[-1], np.asarray(nestor_free.zmns)[-1]):
    rbc[n + inp.ntor, m], zbs[n + inp.ntor, m] = r, z
nestor = solve_equilibrium(interior_input(replace(nestor_inp, lfreeb=False, rbc=rbc, zbs=zbs))).wout
print(summary("NESTOR", nestor))

result = vj.solve_free_boundary_multigrid(inp, external_field=field)  # follows the deck's LTHREE_TERMS
fit = result.three_terms
wout = vj.wout_from_result(fit.input, result)  # on the interior's resolution, two modes finer than inp
vj.write_wout(f"wout_{OUTPUT_NAME}.nc", wout)
print(summary("three terms", wout) + f"; {lcfs_distance_mm(wout, nestor):.2f} mm from NESTOR; "
      + ("converged" if fit.converged else "not converged: " + fit.message))
if not fit.converged:
    raise SystemExit(1)
