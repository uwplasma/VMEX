#!/usr/bin/env python
"""Run a scan as a task farm: one process per GPU, across nodes, under Slurm.

Each process takes every ``ntasks``-th member of the scan, solves its share on
its own GPU and writes its results to one file; nothing is exchanged between
processes, so ``jax.distributed`` is not needed. The processes share one
persistent compile cache on the scratch file system: the first process to
compile a program stores it, and the others load it (about 8 s instead of
25 s per process on an HPC system with A100 GPUs).

Launch it from a batch script, for example on 4 nodes with 4 GPUs each::

    #!/bin/bash
    #SBATCH -N 4
    #SBATCH --ntasks-per-node=4
    #SBATCH --gpus-per-task=1
    #SBATCH --cpus-per-task=32
    #SBATCH -t 00:30:00
    srun --cpu-bind=cores python slurm_task_farm.py

Run without Slurm (as the test suite does), it is one process solving every
member.
"""

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

# The compile cache on $SCRATCH, before VMEX starts JAX (VMEX's default location
# when $SCRATCH is not set):
if os.environ.get("SCRATCH"):
    os.environ.setdefault("VMEX_COMPILATION_CACHE_DIR", os.path.join(os.environ["SCRATCH"], "vmex-compile-cache"))

import vmex as vj  # noqa: E402

INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.LandremanPaul2021_QA_reactorScale_lowres"

# Resolution of every member, and its multigrid ladder:
MPOL = 8
NS_ARRAY = [16, 51, 101]

# Scan: SCAN_SIZE values of PHIEDGE within +-1 % of the deck's value:
SCAN_SIZE = 64

# Every output file name contains this:
OUTPUT_NAME = "task_farm"

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MPOL, NS_ARRAY, SCAN_SIZE = 4, [11], 2

###############################################################################
# End of input parameters.
###############################################################################

rank = int(os.environ.get("SLURM_PROCID", 0))
ntasks = int(os.environ.get("SLURM_NTASKS", 1))
inp = vj.VmecInput.from_file(INPUT_FILE).change_resolution(mpol=MPOL, ntor=MPOL)
inp = replace(inp, ns_array=NS_ARRAY, ftol_array=[1e-6] * (len(NS_ARRAY) - 1) + [1e-11],
              niter_array=[20000] * len(NS_ARRAY))
phiedge = inp.phiedge * (1 + 0.02 * (np.arange(SCAN_SIZE) / max(SCAN_SIZE - 1, 1) - 0.5))
mine = range(rank, SCAN_SIZE, ntasks)
assert len(mine) > 0, f"{ntasks} tasks for {SCAN_SIZE} members: rank {rank} has none; raise SCAN_SIZE"

### Solve this process's share ################################################

started = time.perf_counter()
print("Running the multigrid equilibrium solve", flush=True)
results = [vj.solve_multigrid(replace(inp, phiedge=float(phiedge[k])), verbose=False) for k in mine]
print(f"rank {rank} of {ntasks}: {len(results)} members in {time.perf_counter() - started:.1f} s "
      f"on {results[0].state.R_cos.devices() if results else 'nothing'}", flush=True)

### Save ######################################################################

output = Path(f"output_{OUTPUT_NAME}")
output.mkdir(exist_ok=True)
np.savez(output / f"{OUTPUT_NAME}_rank{rank:04d}.npz", member=np.array(list(mine)),
         phiedge=phiedge[list(mine)], wb=[r.wb for r in results],
         converged=[r.converged for r in results],
         rmnc=np.stack([np.asarray(r.rmnc) for r in results]))
print(f"saved {output / f'{OUTPUT_NAME}_rank{rank:04d}.npz'}", flush=True)
