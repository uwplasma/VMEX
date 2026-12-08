#!/usr/bin/env python3
"""Draw ``readme_stability_ballooning_{tokamak,stellarator}.webp``, the ballooning figures of ``vmex --stability``.

Solves the two decks of the README's AGNI figures and writes the
``*_ballooning.png`` of ``vmex --stability --stability-ballooning scan`` for
each, resized to 900 px and saved as WebP at quality 72, like the AGNI figures.  About a
minute on a laptop.

Usage::

    python docs/_static/figures/sources/make_stability_ballooning_figures.py
"""

import tempfile
from pathlib import Path

import jax
import numpy as np
from PIL import Image

jax.config.update("jax_enable_x64", True)

import vmex.core.optimize as opt  # noqa: E402
from vmex.core.ballooning_run import run_ballooning  # noqa: E402
from vmex.core.input import VmecInput  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
CASES = {"tokamak": "input.DSHAPE_iota_axis_098", "stellarator": "input.nfp4_QI_finite_beta"}
WIDTH = 900

for label, deck in CASES.items():
    print(f"Solving {deck}")
    eq = opt.solve_equilibrium(VmecInput.from_file(REPO / "examples" / "data" / deck), verbose=False)
    if not eq.result.converged:
        raise RuntimeError(f"{deck} did not converge")
    with tempfile.TemporaryDirectory() as tmp:
        out = run_ballooning(eq.state, eq.runtime, Path(tmp) / "case_ballooning", scan=True)
        image = Image.open(Path(tmp) / "case_ballooning.png").convert("RGB")
    image = image.resize((WIDTH, round(image.height * WIDTH / image.width)), Image.LANCZOS)
    path = REPO / "docs" / "_static" / "figures" / f"readme_stability_ballooning_{label}.webp"
    image.save(path, "WEBP", quality=72, method=6)   # the encoding of the AGNI figures beside them
    print(f"Wrote {path.name} ({path.stat().st_size} bytes); max lambda {np.max(out['lambda_max']):+.3e} "
          f"at s = {out['s_top']:.2f}")
