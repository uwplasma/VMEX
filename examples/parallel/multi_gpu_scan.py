#!/usr/bin/env python
"""Spread a parameter scan over the GPUs of one node.

``solve_ensemble`` solves its members concurrently. With more than one GPU
visible to this process and a member large enough for the GPU, it deals the
members over the GPUs on its own and returns every result on the first GPU,
so the member states stack into one array. ``devices=`` chooses the GPUs
yourself (the results then stay where they were solved), and ``devices=[]``
keeps every member on the default device. ``CUDA_VISIBLE_DEVICES`` limits the
GPUs the process sees.

Without a GPU, as in the test suite, the same script runs on the CPU.
"""

import os
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp

import vmex as vj

INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "input.LandremanPaul2021_QA_reactorScale_lowres"

# Resolution of every member, and its multigrid ladder:
MPOL = 8
NS_ARRAY = [16, 51, 101]

# Scan: SCAN_SIZE values of PHIEDGE within +-1 % of the deck's value:
SCAN_SIZE = 16

# Devices to use: None lets VMEX decide; a list such as
# jax.local_devices(backend="gpu")[:2] pins the members to those devices:
DEVICES = None

# VMEX_EXAMPLES_CI=1 is the short smoke pass the test suite runs:
ci_smoke = os.environ.get("VMEX_EXAMPLES_CI") == "1"
if ci_smoke:
    MPOL, NS_ARRAY, SCAN_SIZE = 4, [11], 2

###############################################################################
# End of input parameters.
###############################################################################

inp = vj.VmecInput.from_file(INPUT_FILE).change_resolution(mpol=MPOL, ntor=MPOL)
inp = replace(inp, ns_array=NS_ARRAY, ftol_array=[1e-6] * (len(NS_ARRAY) - 1) + [1e-11],
              niter_array=[20000] * len(NS_ARRAY))
members = [replace(inp, phiedge=inp.phiedge * (1 + 0.02 * (k / max(SCAN_SIZE - 1, 1) - 0.5)))
           for k in range(SCAN_SIZE)]
print("devices:", jax.local_devices())

### Solve the scan ############################################################

# Compile (or load from the cache) on every device first, so the timing below is the scan:
vj.parallel.solve_ensemble(members[:jax.local_device_count()], devices=DEVICES, verbose=False)
started = time.perf_counter()
results = vj.parallel.solve_ensemble(members, devices=DEVICES, verbose=False)
seconds = time.perf_counter() - started

### Report ####################################################################

homes = {str(device) for r in results for device in r.state.R_cos.devices()}
print(f"{SCAN_SIZE} members in {seconds:.1f} s, results on {sorted(homes)}")
rmnc = jnp.stack([r.state.R_cos for r in results]) if len(homes) == 1 else None
print("stacked R_cos:", None if rmnc is None else rmnc.shape)
for k, r in enumerate(results):
    print(f"  phiedge {members[k].phiedge:.5f}  wb {r.wb:.6e}  iterations {r.iterations}")
