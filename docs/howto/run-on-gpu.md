# Run on GPU

VMEX runs on a GPU when JAX has one: install VMEX, then JAX for your accelerator
({doc}`/installation`). The default `device="auto"` decides per solve stage whether
the GPU or the CPU is faster, and an explicit `device="gpu"` or `"cpu"` (`--device`
on the command line) always wins. `vmex --doctor` prints what VMEX found and what it
will do; paste its output when asking for help.

JAX 0.11 GPU builds return wrong `jax.linearize` values for some programs; use JAX
0.12.1 or later on GPUs.

(gpu-auto-defaults)=
## What VMEX does automatically, and how to change it

| What | Automatic behaviour | Change it with |
| --- | --- | --- |
| CPU or GPU for a solve stage | `auto`: 3-D stages on the GPU from `ns * mnmax * nznt` = 100 000 with 32 or more surfaces (1 000 000 below), axisymmetric stages and smaller work on the CPU; back on the CPU if the GPU runs out of memory ({ref}`gpu-auto-rule`) | `device="cpu"` / `"gpu"` / a `jax.Device`; `--device`; `JAX_PLATFORMS=cpu` or `jax.default_device(...)` turn `auto` off |
| Which GPU | the process's first local GPU | `device=jax.local_devices(backend="gpu")[i]`, `CUDA_VISIBLE_DEVICES` |
| Ensembles with several GPUs | `solve_ensemble` deals the members over the process's GPUs when it sees two or more, the first member is GPU-sized, and no other task of the Slurm step sees the same GPUs without `jax.distributed`; every result comes back on the first device | `devices=[...]`; `device=` (no spreading) |
| Several processes (`jax.distributed`) | each process uses only its own devices; one equilibrium is never split over devices | one task per GPU (`srun --gpus-per-task=1`) |
| XLA threads in one CPU solve | the CPUs the process may use (affinity, cgroup, Slurm/PBS/LSF), at most 16 | `NPROC`, set before Python starts |
| Ensemble and finite-difference workers | one thread per available CPU, at most one per member | `workers=` |
| Probe threads of an exact Jacobian | available CPUs, at most 8, on a CPU device; one on a GPU | `probe_workers=` |
| BLAS threads | as XLA threads | `OPENBLAS_NUM_THREADS` |
| Exact (implicit) Jacobians in optimization | the least-squares block Jacobian on the GPU when it is the default backend; per-parameter GMRES on the CPU | `device=` of `VmecProblem.from_tuples` |
| Mirror solves and the dense free-boundary vacuum factor | CPU | `device=` of the mirror solvers |
| GPU memory | allocated on demand, so processes can share a GPU | `XLA_PYTHON_CLIENT_PREALLOCATE=true` |
| Compile cache | `~/.cache/vmex/jax_cache`, split per machine, bounded by free disk | `VMEX_COMPILATION_CACHE_DIR` (`disabled` turns it off), `VMEX_COMPILATION_CACHE_MAX_SIZE` |
| Free-boundary gradients | eager solves of large problems on the GPU, back to the CPU if GPU memory runs out | `device=` |

A value you set always wins. Environment variables take effect only when set
before the JAX backend (or SciPy's BLAS) starts. `examples/parallel/` has one
script per pattern: threads on a CPU (`threaded_cpu_solve.py`), a scan over the
GPUs of one node (`multi_gpu_scan.py`), a Slurm task farm over nodes
(`slurm_task_farm.py`), and an optimization with the exact Jacobian on the GPU
against finite differences on CPU threads (`gpu_jacobian_optimization.py`).

(gpu-auto-rule)=
## How `auto` chooses

A 3-D solve stage goes to the GPU when its per-iteration work `ns * mnmax * nznt`
(radial surfaces x Fourier modes x angular grid points) is at least 100 000 and it has
at least 32 surfaces, or when the work is at least 1 000 000. An axisymmetric stage
(one toroidal plane) stays on the CPU. A GPU pays a fixed cost per kernel launch and
per solve, and its radial sweeps are sequential, so it gains only when each surface
carries enough angular and spectral work and the solve is long enough to repay it.
If the GPU runs out of memory (another process may hold it), the stage reruns on the
CPU with a warning.

Warm single-stage solves, float64, two alternated rounds on one A100 and 16 threads
of its host CPU (the faster round shown). "Loss" is the time on the device `auto`
picks over the time on the faster one, for a single threshold `ns * mnmax * nznt` >=
100 000 and for this rule:

| Deck | `ns` | modes | work | A100 | 16 host threads | loss, work >= 100 000 | loss, this rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QA | 16 | 32 | 49 152 | 0.68 s | 0.35 s | 1.00 | 1.00 |
| QA | 51 | 18 | 64 260 | 1.03 s | 0.89 s | 1.00 | 1.00 |
| QA | 11 | 50 | 69 300 | 0.60 s | 0.37 s | 1.00 | 1.00 |
| QA | 25 | 32 | 76 800 | 0.84 s | 0.57 s | 1.00 | 1.00 |
| QA | 16 | 50 | 100 800 | 0.65 s | 0.44 s | 1.48 | 1.00 |
| QA | 11 | 72 | 126 720 | 0.71 s | 0.37 s | 1.92 | 1.00 |
| QA | 51 | 32 | 156 672 | 1.30 s | 1.26 s | 1.03 | 1.03 |
| QA | 25 | 50 | 157 500 | 0.89 s | 0.85 s | 1.05 | 1.00 |
| QA | 16 | 72 | 184 320 | 0.75 s | 0.50 s | 1.50 | 1.00 |
| QA | 51 | 50 | 321 300 | 1.23 s | 1.76 s | 1.00 | 1.00 |
| QA | 16 | 128 | 491 520 | 0.76 s | 0.59 s | 1.29 | 1.00 |
| QH | 16 | 800 | 13 516 800 | 1.28 s | 4.50 s | 1.00 | 1.00 |
| QH | 51 | 800 | 43 084 800 | 2.75 s | 17.33 s | 1.00 | 1.00 |
| QA | 51 | 1152 | 85 542 912 | 1.63 s | 14.94 s | 1.00 | 1.00 |
| DSHAPE (axisymmetric) | 501 | 12 | 96 192 | 25.30 s | 6.16 s | 1.00 | 1.00 |
| ITER model (axisymmetric) | 201 | 24 | 135 072 | 1.38 s | 1.64 s | 1.00 | 1.19 |
| DSHAPE (axisymmetric) | 256 | 24 | 172 032 | 3.06 s | 4.24 s | 1.00 | 1.39 |
| DSHAPE (axisymmetric) | 501 | 24 | 336 672 | 25.80 s | 9.94 s | 2.60 | 1.00 |

A three-stage QA ladder to `ns = 201` with 1152 modes takes 6.1 s on the A100 and
107 s on the host CPU. On a workstation with RTX A4000 GPUs and 12 shared host cores,
QA ladders ending at `ns = 51` ran 2-7 times faster on the GPU from 32 to 1152 modes;
the rule places their `ns = 51` stages there.

`device=None` leaves placement to JAX. `auto` stands down when you chose a JAX
default device or platform yourself (`jax.config.update("jax_default_device", ...)`,
`JAX_PLATFORMS`, `jax.default_device(...)`), so VMEX never fights your placement.

```python
from vmex.core.device import iteration_work, recommended_device
from vmex.core.solver import resolution_from_input

resolution = resolution_from_input(inp, ns=int(inp.ns_array[-1]))
print(iteration_work(resolution), recommended_device(resolution))
```


## Running on an HPC system

VMEX solves each equilibrium on one device. Parallel work on a cluster is many
independent solves: one process per GPU over nodes, or one process using every GPU
of its node. With Slurm and 4 GPUs per node:

```bash
#!/bin/bash
#SBATCH -N 4 --ntasks-per-node=4 --gpus-per-task=1 -c 32 -t 00:30:00
export VMEX_COMPILATION_CACHE_DIR=$SCRATCH/vmex-cache    # shared by every task
srun --cpu-bind=cores python examples/parallel/slurm_task_farm.py
```

Each task solves `members[SLURM_PROCID::SLURM_NTASKS]` and writes its own file.

For one node, a single process with `solve_ensemble(members)` uses all its GPUs.
Programs that shard the coil or virtual-casing kernels of the dependencies need
`jax.distributed`, started before any JAX computation
(`solvax.parallel.initialize_distributed()`), one task per GPU and `--gpu-bind=none`;
VMEX then uses each process's own devices but does not start it.

- **Compile cache on scratch.** `~/.cache` is usually a small, slow, quota-limited home
  file system. With the cache on scratch, the first solve of each task took 8 s once
  filled, against 25 s with no cache and 42-48 s with an empty cache in `$HOME`.
- **Threads.** VMEX follows the Slurm CPU mask; `--cpu-bind=cores` keeps the tasks of a
  node apart. `NPROC` 16, 32 and 64 gave 12.2, 12.5 and 13.2 s for one CPU solve.
- **Check.** `srun -n 1 vmex --doctor` shows the allocation as VMEX sees it.


## CUDA graphs

A solver iteration is many small kernels, so on a GPU it is launch-bound
(about 2 ms per iteration at `ns = 16` on an RTX A4000, rising only to 8 ms at
`ns = 101`). Unless you set `XLA_FLAGS` yourself, VMEX passes
`--xla_gpu_graph_min_graph_size=1`, so XLA captures every fused run of kernels
into a CUDA graph rather than only runs of five or more: 8-11 % faster per
iteration on an A4000 from `ns = 16` to `101`. Turning command buffers off
(`--xla_gpu_enable_command_buffer=`) makes the same iterations about twice as
slow. Capturing `while` loops crashed and capturing conditionals was slower,
so VMEX leaves both out.


## Single-stage coil and exterior-field costs

The single-stage path evaluates three batched kernels besides the equilibrium:
the coil Biot-Savart field on the boundary, the plasma's own field there by
virtual casing, and the coil geometry penalties. Their memory controls:

| Setting | Default | Effect |
| --- | --- | --- |
| `chunk_size`, `target_chunk_size` (`plan_vc_precision`, `plasma_field_on_boundary`, `PlasmaVacuumInterface`) | `"auto"` | `virtual_casing_jax` picks source and target blocks for the backend; pass integers to cap device memory |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates | lets several processes share one GPU |

## Verify what you got

```console
vmex --doctor
```

Per-deck CPU-vs-GPU timings are in {doc}`/reference/performance`.


## Separate cold compile, cache reload, and warm execution

For a new GPU or a slow installation, run the cache-reload audit from a VMEX
source checkout:

```console
python tools/device_cache_reload.py --devices cpu,gpu \
    --output vmex-device-cache-reload.json
```

The default bounded case records, independently for CPU and GPU:

- a fresh process with an empty compilation cache;
- a second fresh process reloading exactly that cache;
- an in-process warm repeat in each process;
- one implicit MHD-energy gradient;
- actual state/value/gradient placement;
- peak host RSS and device memory.

Each device gets a separate temporary cache, which is removed after the
measurements. `--cache-dir PATH` preserves entries for inspection but accepts
only an empty directory; the benchmark never deletes or mixes with a user's
normal VMEX cache. Use `--full` for the larger parity case and `--devices gpu`
for the shortest WSL2 report. Compare `forward_cache_reload_speedup` and
`gradient_cache_reload_speedup` with the two `reload_*_warm_speedup` values:
the former isolates persistent-cache value across processes, while the latter
shows tracing/cache-load/dispatch overhead still paid above a true warm call.
The committed M4 CPU control is
`benchmarks/device_cache_reload_m4.json`; retain the generated JSON from a
WSL2 GPU run as the hardware-specific comparison artifact.
