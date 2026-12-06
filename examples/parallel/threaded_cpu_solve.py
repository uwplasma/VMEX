#!/usr/bin/env python
"""Solve on the CPU with an explicit number of threads.

XLA sizes its CPU thread pool once, when JAX starts, from ``NPROC``. VMEX sets
``NPROC`` to the CPUs this process may use (its affinity mask or Slurm
allocation), at most 16, unless it is already set; past 16 threads one solve
gets little faster. Set it before the first JAX computation, as below, to
choose the count yourself.

Several solves at once share those cores: ``solve_ensemble`` runs its members
on a thread pool (``workers``, default: every available CPU), and each member
uses the XLA pool. A few workers with several XLA threads each is usually the
fastest split for an ensemble. Each member's result is bit-identical to
solving it alone, which the script checks.
"""

import os
import time
from dataclasses import replace
from pathlib import Path

# Threads of the XLA CPU pool; must be set before JAX starts:
THREADS = 4
os.environ["NPROC"] = str(THREADS)
os.environ["JAX_PLATFORMS"] = "cpu"

import vmex as vj  # noqa: E402

INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.nfp2_QA"

# Radial grid and stopping criterion of every solve:
NS = 51
FTOL = 1e-11

# Ensemble of PHIEDGE values solved concurrently on ENSEMBLE_WORKERS threads:
ENSEMBLE_SIZE = 4
ENSEMBLE_WORKERS = 2

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    NS, ENSEMBLE_SIZE = 15, 2

###############################################################################
# End of input parameters.
###############################################################################

inp = replace(vj.VmecInput.from_file(INPUT_FILE), ns_array=[NS], ftol_array=[FTOL],
              niter_array=[5000])
print(f"CPUs available: {vj.parallel.available_cpus()}, XLA threads: {os.environ['NPROC']}", flush=True)

### One solve #################################################################

vj.solve(inp, verbose=False)  # compile once, so the timings below are execution
started = time.perf_counter()
print("Running the equilibrium solve", flush=True)
result = vj.solve(inp, verbose=False)
print(f"one solve: {time.perf_counter() - started:.2f} s, {result.iterations} iterations, "
      f"converged {result.converged}", flush=True)

### An ensemble on a thread pool ##############################################

members = [replace(inp, phiedge=inp.phiedge * (1 + 0.01 * k)) for k in range(ENSEMBLE_SIZE)]
started = time.perf_counter()
results = vj.parallel.solve_ensemble(members, workers=ENSEMBLE_WORKERS, multigrid=False,
                                     verbose=False)
print(f"{ENSEMBLE_SIZE} solves on {ENSEMBLE_WORKERS} workers: "
      f"{time.perf_counter() - started:.2f} s, all converged {all(r.converged for r in results)}", flush=True)
print("first member identical to the single solve:",
      bool((results[0].state.R_cos == result.state.R_cos).all()) and results[0].iterations == result.iterations, flush=True)
