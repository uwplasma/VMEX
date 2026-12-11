#!/usr/bin/env python3
"""Regenerate ``optimize_coils.webp``, the ``*_coils.png`` that ``vmex --coils`` writes.

The equilibrium is the bundled Landreman-Paul QA deck
(``examples/data/input.LandremanPaul2021_QA_lowres``) on a coarse radial ladder (9 and 17 surfaces: only its
boundary matters to the coils), solved with ``vmex`` and given the default coils: 4 per half period, order 5,
400 iterations. Needs ``pip install "vmex[coils]"``.

Usage::

    python docs/_static/figures/sources/make_coils_figure.py
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DECK = REPO / "examples" / "data" / "input.LandremanPaul2021_QA_lowres"
OUT = REPO / "docs" / "_static" / "figures" / "optimize_coils.webp"
WIDTH = 1100


def main() -> None:
    from PIL import Image

    from vmex.core import cli

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        deck = Path(tmp) / "input.LandremanPaul_QA"
        text = re.sub(r"(?im)^\s*NS_ARRAY\s*=.*$", "  NS_ARRAY = 9 17", DECK.read_text())
        deck.write_text(re.sub(r"(?im)^\s*FTOL_ARRAY\s*=.*$", "  FTOL_ARRAY = 1e-9 1e-10", text))
        for argv in ([str(deck), "--outdir", tmp, "--quiet"],
                     [str(Path(tmp) / "wout_LandremanPaul_QA.nc"), "--coils", "--outdir", tmp, "--quiet"]):
            if cli.main(argv):
                raise SystemExit(f"vmex {' '.join(argv)} failed")
        stem = Path(tmp) / "LandremanPaul_QA_coils"
        summary = json.loads(stem.with_name(stem.name + "_summary.json").read_text())
        image = Image.open(stem.with_name(stem.name + ".png")).convert("RGB")
    image = image.resize((WIDTH, round(image.height * WIDTH / image.width)), Image.LANCZOS)
    image.save(OUT, "WEBP", quality=75, method=6)
    print(OUT.name, OUT.stat().st_size, "bytes; mean |B.n|/|B|", summary["mean_abs_B_dot_n_over_B"])


if __name__ == "__main__":
    main()
