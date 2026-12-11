#!/usr/bin/env python3
"""Cost of a warm-seeded trial solve through the whole ``NS_ARRAY`` ladder.

An optimizer trial seeds its equilibrium solve with the previous converged
state.  This script solves a deck once, perturbs every boundary coefficient
except the major radius by a relative step ``eps``, and solves the perturbed
deck three ways from the same seed: through the whole ladder (the seed
resampled down to the coarsest rung), from the first rung the seed does not
exceed (what ``vmex.core.implicit`` does for a seeded trial), and cold.  It
records wall time, iterations, the final force residual and ``wb``.

    python tools/warm_seed_ladder.py --output benchmarks/warm_seed_ladder.json

The default deck is ``examples/data/input.nfp3_QI_fixed_resolution_final``
(``NS_ARRAY = 31 151``, ``FTOL_ARRAY = 1e-11 1e-13``).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import vmex as vj  # noqa: E402
from vmex.core.restart import skip_ladder_rungs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DECK = REPO / "examples" / "data" / "input.nfp3_QI_fixed_resolution_final"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--input", type=Path, default=DECK)
parser.add_argument("--steps", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
parser.add_argument("--repeats", type=int, default=2)
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()

inp = vj.VmecInput.from_file(args.input)
ns = np.asarray(inp.ns_array)
ftol = np.asarray(inp.ftol_array, dtype=float)
niter = np.asarray(inp.niter_array)


def solve(deck, seed, first):
    start = time.perf_counter()
    result = vj.solve_multigrid(
        deck, ns_array=ns[first:], ftol_array=ftol[first:], niter_array=niter[first:],
        initial_state=seed, raise_on_max_iterations=False, use_fft=False)
    jax.block_until_ready(result.state)
    return result, time.perf_counter() - start


base, base_seconds = solve(inp, None, 0)
fine = skip_ladder_rungs(ns, int(base.state.R_cos.shape[0]))
print(f"seed solve {base_seconds:.1f} s, {int(base.iterations)} iterations; "
      f"seeded trials start at ns = {int(ns[fine])}")
rng = np.random.default_rng(0)
rbc0, zbs0 = np.asarray(inp.rbc), np.asarray(inp.zbs)
major = np.argmax(np.abs(rbc0))
rows = []
for eps in args.steps:
    for repeat in range(args.repeats):
        rbc = rbc0 * (1 + eps * rng.standard_normal(rbc0.shape))
        zbs = zbs0 * (1 + eps * rng.standard_normal(zbs0.shape))
        rbc.flat[major] = rbc0.flat[major]
        deck = replace(inp, rbc=rbc, zbs=zbs)
        row = {"eps": eps, "repeat": repeat}
        for name, seed, first in (("whole_ladder", base.state, 0),
                                  ("seeded_rung", base.state, fine),
                                  ("cold", None, 0)):
            result, seconds = solve(deck, seed, first)
            row[name] = {
                "seconds": round(seconds, 3),
                "iterations": int(result.iterations),
                "converged": bool(result.converged),
                "fsq": float(result.fsqr + result.fsqz + result.fsql),
                "wb": float(result.wb),
            }
        rows.append(row)
        print(f"eps {eps:g}: whole ladder {row['whole_ladder']['seconds']:.1f} s "
              f"({row['whole_ladder']['iterations']} it), seeded rung "
              f"{row['seeded_rung']['seconds']:.1f} s ({row['seeded_rung']['iterations']} it), "
              f"cold {row['cold']['seconds']:.1f} s")

if args.output is not None:
    record = {
        "deck": str(args.input.resolve().relative_to(REPO)) if args.input.resolve().is_relative_to(REPO)
        else args.input.name,
        "mpol": int(inp.mpol), "ntor": int(inp.ntor), "ns_array": ns.tolist(),
        "ftol_array": ftol.tolist(), "device": jax.devices()[0].device_kind,
        "machine": platform.machine(), "jax": jax.__version__, "vmex": vj.__version__,
        "seed_seconds": round(base_seconds, 3), "seed_iterations": int(base.iterations),
        "rows": rows,
    }
    args.output.write_text(json.dumps(record, indent=1) + "\n")
