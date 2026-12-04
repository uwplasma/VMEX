# Run on GPU

VMEX runs on a GPU when JAX has one: install VMEX, then JAX for your accelerator
({doc}`/installation`). The default `device="auto"` decides per solve stage whether
the GPU or the CPU is faster, and an explicit `device="gpu"` or `"cpu"` (`--device`
on the command line) always wins. `vmex --doctor` prints what VMEX found and what it
will do; paste its output when asking for help.

(gpu-auto-defaults)=
## What VMEX does automatically, and how to change it

| What | Automatic behaviour | Change it with |
| --- | --- | --- |
| CPU or GPU for a solve stage | `auto`: the CPU below `GPU_MIN_ITERATION_WORK` (`ns * mnmax * nznt` < 100 000) or when the stage's estimated memory exceeds what JAX can still allocate on the GPU, the GPU otherwise ({ref}`gpu-auto-rule`) | `device="cpu"` / `"gpu"` / a `jax.Device`; `--device`; `JAX_PLATFORMS=cpu` or `jax.default_device(...)` turn `auto` off |
| Which GPU | the process's first local GPU | `device=jax.local_devices(backend="gpu")[i]`, `CUDA_VISIBLE_DEVICES` |
| Ensembles with several GPUs | `solve_ensemble` deals the members over the process's GPUs when it sees two or more and the first member is GPU-sized, and returns every result on the first GPU | `devices=[...]` (results stay where solved), `devices=[]` or `device=` (no spreading) |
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
before the JAX backend (or SciPy's BLAS) starts.

(gpu-auto-rule)=
## How `auto` chooses

A solve stage goes to the GPU when its per-iteration work `ns * mnmax * nznt`
(radial surfaces x Fourier modes x angular grid points) is at least 100 000 and
`256 MiB + 1600 bytes x ns x nznt` fits in what JAX can still allocate on that GPU: its
pool (75 % of the card unless `XLA_PYTHON_CLIENT_MEM_FRACTION` says otherwise) minus
what this process holds. Memory held by other processes is not visible to JAX; the
`nvidia-smi` line of `vmex --doctor` shows it. Below that the
fixed cost of launching the GPU iteration (about 1-2 ms) exceeds the CPU's whole
iteration. There is no upper limit on the mode count: the GPU's lead grows with it.

Warm solves, float64, two alternated rounds (QA reactor deck, `mpol = ntor` from 4
to 24; the workstation host was shared with other jobs):

| Case, modes | Datacenter GPU (A100) | 16 host cores | Workstation GPU (RTX A4000) | 12 host cores |
| --- | --- | --- | --- | --- |
| QA `ns = 51`, 32 | 1.3 s | 1.2 s | 1.3-1.6 s | 2.6-3.1 s |
| QA `ns = 51`, 288 | 1.7 s | 5.0-5.2 s | 1.9 s | 11.3-11.7 s |
| QA `ns = 51`, 800 | 1.8 s | 11.5 s | 3.3-3.4 s | 20-22 s |
| QA `ns = 51`, 1152 | 2.1 s | 17.4-17.5 s | 4.5 s | 32 s or more |
| QA `ns = 201`, 1152 | 6.1-6.2 s | 106 s | | |
| Nuhrenberg-Zille QHS, `ns = 201`, 162 | | | 35-37 s | 186-195 s |

Why the two GPUs differ: one force evaluation at 1152 modes and `ns = 201` does
1.4 GFLOP over 1.6 GB of memory traffic. The A100 does it in 3.7 ms, latency-bound;
the A4000 needs 16.5 ms, at about 85 GFLOP/s, a quarter of what a float64 matrix
product reaches on it (0.36 TFLOP/s; 18 on the A100): consumer and workstation
GPUs have few float64 units. Both are still 5-20 times faster than the host CPUs, which do the
same evaluation in 73-87 ms. Peak GPU memory of these solves stays under 400 MB, so
memory decides only for very large grids or many solves held in one process.

`device=None` leaves placement to JAX. `auto` stands down when you chose a JAX
default device or platform yourself (`jax.config.update("jax_default_device", ...)`,
`JAX_PLATFORMS`, `jax.default_device(...)`), so VMEX never fights your placement.

```python
from vmex.core.device import iteration_work, recommended_device, working_set_bytes
from vmex.core.solver import resolution_from_input

resolution = resolution_from_input(inp, ns=int(inp.ns_array[-1]))
print(iteration_work(resolution), working_set_bytes(resolution), recommended_device(resolution))
```


## Running on an HPC system

VMEX solves each equilibrium on one device. Parallel work on a cluster is many
independent solves: one process per GPU over nodes, or one process using every GPU
of its node. With Slurm and 4 GPUs per node:

```bash
#!/bin/bash
#SBATCH -N 4 --ntasks-per-node=4 --gpus-per-task=1 -c 32 -t 00:30:00
export VMEX_COMPILATION_CACHE_DIR=$SCRATCH/vmex-cache    # shared by every task
srun --cpu-bind=cores python my_scan.py    # members[SLURM_PROCID::SLURM_NTASKS]
```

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

Measured on nodes with 4 A100 GPUs (40 GB) and one 64-core CPU each, JAX 0.11.2,
float64, QA members at `ns = 101`, `mpol = ntor = 8` (about 3-4 s each on one A100):

| Case | Result |
| --- | --- |
| QA, `ns = 201`, `mpol = ntor = 16`, warm: A100 / 16 host cores | 5.7 s / 53 s |
| 16 members on one node: `devices=[]` (one GPU) / default (4 GPUs) | 51-55 s / 16.8-19.3 s |
| Gathering those 16 results on the first GPU | 0.01 s |
| Task farm, 8 members per GPU, 4 / 8 / 12 / 16 GPUs (weak), cache filled | 44 / 43 / 43 / 34 s |
| Task farm, 128 members, 4 / 8 / 12 / 16 GPUs (strong), cache filled | 122 / 66 / 50 / 34 s |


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

prints, in plain text meant to be pasted into an issue: the versions of Python,
VMEX, JAX, jaxlib, SOLVAX and the optional packages; the CPU model; every local
device with its memory; whether `jax.distributed` is running; the
threads VMEX will use; the compile cache with its free disk space; the `nvidia-smi` view of each GPU; the
JAX, XLA, CUDA, Slurm, thread and VMEX environment variables; what `auto` picks
for a small and a large solve; and a small solve on every device, with its time
and residual. The home directory is shown as `~` and the user name is hidden.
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
