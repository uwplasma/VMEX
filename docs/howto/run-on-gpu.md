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
| CPU or GPU for a solve stage | `auto`, by surfaces and work ({ref}`gpu-auto-rule`); said once per process with the reason; a call whose GPU runs out of memory reruns on the CPU, and later `auto` solves stay there | `device="cpu"` / `"gpu"` / a `jax.Device`; `--device`; `JAX_PLATFORMS=cpu` or `jax.default_device(...)` turn `auto` off |
| Which GPU | the process's first local GPU | `device=jax.local_devices(backend="gpu")[i]`, `CUDA_VISIBLE_DEVICES` |
| Ensembles with several GPUs | `solve_ensemble` deals the members over the process's GPUs when it sees two or more, the first member is GPU-sized, and no other task of the Slurm step sees the same GPUs without `jax.distributed`; every stage of a member runs on its GPU; every result comes back on the first device | `devices=[...]`; `device=` (no spreading) |
| Several processes (`jax.distributed`) | each process uses only its own devices; one equilibrium is never split over devices | one task per GPU (`srun --gpus-per-task=1`) |
| XLA threads in one CPU solve | the CPUs the process may use (affinity, cgroup, Slurm/PBS/LSF), at most 16; the `vmex` command starts them on the physical cores of one L3 cache domain for a CPU solve up to `mnmax * ns` = 100 000 on Linux, and says so | `NPROC`, set before Python starts; `VMEX_CPU_CACHE_DOMAIN=0/1`, `vmex.configure(cpu_cache_domain=True)` |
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

A solve stage goes to the GPU when its per-iteration work `ns * mnmax * nznt`
(radial surfaces x Fourier modes x angular grid points) is at least 100 000 with 32 or
more surfaces, or at least 500 000 with fewer; otherwise it runs on the CPU, which was
faster on those stages in the measurements below. Each choice is printed once per
process as a `RuntimeWarning` with its reason and the `device=` that overrides it. If
the GPU runs out of memory or cannot plan an FFT (another process may hold it), the
call reruns on the CPU with one warning and later `auto` solves in the process stay
there; `device="gpu"` stops on the error instead.

Measured on one A100 and 16 threads of its AMD EPYC 7763 host, float64, one stage
with `ftol = 1e-11`, each first solve in a fresh process (an empty compilation cache,
then a second process with that cache filled), the warm solve as the second call in
the process; nodes with A100 40 GB and 80 GB, one round per cell up to `ns = 201` and
the median of three above (one at `ns = 301` with 128 modes):

| Deck | `ns` | modes | work | warm: CPU / A100 | first solve, filled cache | first solve, empty cache | `auto` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QA | 16 | 72 | 184 320 | 0.4 / 0.6 s | 1.7 / 2.3 s | 5.2 / 10.1 s | CPU |
| QA | 25 | 128 | 768 000 | 1.1 / 0.7 s | 2.4 / 2.4 s | 6.0 / 10.4 s | GPU |
| QA | 16 | 288 | 2 064 384 | 1.1 / 0.7 s | 2.5 / 2.4 s | 5.9 / 10.1 s | GPU |
| QA | 51 | 32 | 156 672 | 1.2 / 1.0 s | 2.5 / 2.6 s | 5.8 / 9.9 s | GPU |
| QA | 51 | 128 | 1 566 720 | 2.5 / 1.0 s | 3.8 / 2.7 s | 7.2 / 10.6 s | GPU |
| QA | 51 | 512 | 18 800 640 | 6.9 / 1.2 s | 8.2 / 2.8 s | 11.9 / 12.1 s | GPU |
| QA | 25 | 1152 | 41 932 800 | 7.2 / 0.9 s | 8.3 / 9.5 s | 12.4 / 17.8 s | GPU |
| QA | 101 | 128 | 3 102 720 | 6.3 / 1.4 s | 7.6 / 2.9 s | 11.3 / 10.7 s | GPU |
| QA | 201 | 128 | 6 174 720 | 15.5 / 2.4 s | 16.8 / 4.0 s | 20.4 / 12.0 s | GPU |
| QA | 301 | 32 | 924 672 | 11.4 / 3.1 s | 12.4 / 4.6 s | 16.1 / 11.5 s | GPU |
| QA | 301 | 128 | 9 246 720 | 35.5 / 4.2 s | 36.8 / 5.8 s | 40.4 / 13.4 s | GPU |
| QA | 501 | 32 | 1 539 072 | 26.5 / 5.0 s | 27.2 / 6.5 s | 30.8 / 13.5 s | GPU |
| DSHAPE (axisymmetric) | 51 | 24 | 34 272 | 0.3 / 0.5 s | 1.1 / 1.7 s | 3.3 / 6.4 s | CPU |
| DSHAPE (axisymmetric) | 201 | 24 | 135 072 | 2.5 / 1.3 s | 3.4 / 2.4 s | 5.6 / 7.8 s | GPU |
| DSHAPE (axisymmetric) | 301 | 24 | 202 272 | 4.6 / 1.6 s | 5.5 / 2.8 s | 7.8 / 7.9 s | GPU |
| DSHAPE (axisymmetric) | 501 | 24 | 336 672 | 9.6 / 2.7 s | 10.8 / 3.7 s | 12.5 / 8.8 s | GPU |

Over 95 warm cases (QA and DSHAPE, `ns` 11 to 501, 4 to 1152 modes) the rule picks
the slower device by more than 5 % once, by 1.11 times (0.1 s); over 24 first solves
with a filled cache once, by 1.14 times (1.2 s). With an empty cache the CPU compiles
about 4.5 s faster, so it is faster in 10 of 24 cases where `auto` picks the GPU, by
at most 1.74 times (5.3 s); that cost is paid once per machine and resolution.
A three-stage QA ladder to `ns = 201` with 1152 modes takes 6.1 s on the A100 and
107 s on the host CPU.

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
