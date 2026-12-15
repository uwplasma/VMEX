# Automatic choices and their overrides

VMEX picks many settings for you: where a solve runs, how many threads it
uses, the angular grid, the tolerances of the gradient solves, the block sizes
of batched kernels.  This page lists each of those choices, the rule that
makes it, and the argument, deck key, command-line flag or environment
variable that replaces it.  Each rule is stated as the code applies it; the
linked pages give the measurements behind it.

Python arguments belong to the function named in the row.  Deck keys go in
`&INDATA`.  Environment variables must be set before `import vmex`, except
where the row says otherwise.

## Process and JAX setup

| Choice | What VMEX does | Override | Override when |
|---|---|---|---|
| float64 | `vmex.configure(x64=True)` on first use; solves refuse float32. | `vmex.configure(x64=...)` or `JAX_ENABLE_X64=0` before the first VMEX call. The `vmex` command always calls `configure()` and ignores the variable. | Only for float32 objectives outside the solver (turbulence runs pick their own precision). |
| XLA threads | `NPROC = min(available CPUs, 16)` and `OPENBLAS_NUM_THREADS` the same, set by `configure()` only if unset. Available CPUs is the smallest of the core count, the affinity mask, the cgroup quota and the batch-scheduler allocation. The `vmex` command starts XLA's CPU threads on the cores of one L3 cache domain for a CPU solve with `mnmax * ns <= 100 000` (not under an MPI-style launch, not on macOS), and says so once. The library does this only with `configure(cpu_cache_domain=True)` or `VMEX_CPU_CACHE_DOMAIN=1`. | `NPROC`, `OPENBLAS_NUM_THREADS` before the JAX backend starts; `VMEX_CPU_CACHE_DOMAIN=0`. | Several VMEX processes share a node, or a thread pool (`workers=`) runs several solves at once: give each process its share. |
| GPU memory | `XLA_PYTHON_CLIENT_PREALLOCATE=false` unless already set. | `XLA_PYTHON_CLIENT_PREALLOCATE=true` or `VMEX_GPU_PREALLOCATE=1`. | One process owns the GPU and allocation latency matters. |
| XLA flags | If `XLA_FLAGS` is unset: `--xla_gpu_graph_min_graph_size=1`, plus `--xla_cpu_parallel_codegen_split_count=128` on macOS (a linker-stack guard for large differentiated graphs). `VMEX_FAST_COMPILE=1` adds `--xla_backend_optimization_level=1 --xla_llvm_disable_expensive_passes=true` on CPU. | Set `XLA_FLAGS` yourself; VMEX then adds nothing. | You need other XLA flags. On macOS, copy the split-count flag into yours, because setting `XLA_FLAGS` drops it. |
| Compilation cache | On when jaxlib is 0.10 or newer, in a subdirectory per CPU type and jaxlib build (shared by identical nodes) of `VMEX_COMPILATION_CACHE_DIR`, else `JAX_COMPILATION_CACHE_DIR`, else `$XDG_CACHE_HOME/vmex/jax_cache` (`~/.cache` when unset). Older jaxlib: off. | `vmex.configure(compilation_cache=False)`, `VMEX_COMPILATION_CACHE=0` or `=1` (forces it on for old jaxlib), `VMEX_COMPILATION_CACHE_DIR`. | Home directory is small or slow (clusters): point it at scratch. See {doc}`performance`. |
| Executable release on Linux | When the process holds half of `vm.max_map_count` memory maps, VMEX clears JAX's in-memory executables (warns once); they recompile on next use. | None in VMEX; an administrator can raise `vm.max_map_count`. | Long optimizations that slow down after many hours. |

## Device placement

| Choice | What VMEX does | Override | Override when |
|---|---|---|---|
| Forward solve, per multigrid stage | `device="auto"` on a GPU host: CPU or GPU by the stage's surfaces and work, by the rule and measurements in {doc}`/howto/run-on-gpu`. Said once per process with the reason. A call whose GPU runs out of memory or cannot plan an FFT reruns on the CPU, said once, and later `auto` solves in the process stay on the CPU. Nothing is moved when you pinned a platform (`JAX_PLATFORMS`, `jax.default_device`). Stages of one ladder can run on different devices. | `device=` on `solve`, `solve_multigrid`, `solve_free_boundary_multigrid`, `make_problem`, `least_squares`; `vmex --device {auto,none,cpu,gpu}`. | Reproducing a timing or a bitwise result on one device, or many small solves in parallel on CPU cores. |
| Free-boundary vacuum solve | The dense NESTOR solve runs on CPU when the plasma is on a GPU, said once. With `lasym`, the first stage of an explicit GPU ladder runs on CPU. | None. | None. |
| Implicit gradients | On a GPU backend the adjoint lane is pinned to CPU, except the block Jacobian path. Free-boundary gradients run on the GPU eagerly when the stage rule above says GPU, on CPU under `jit`/`vmap`, and the configuration stays on the CPU after one GPU out-of-memory error. Each choice is said once per process. | `device=` on the optimization entry points and `make_free_boundary_config`. | Large free-boundary problems that fit on the GPU, or to avoid the CPU fallback after an OOM (restart the process). |
| Mirror solves | CPU unless a platform is pinned; said once per process. | `device=` on the mirror entry points. | None. |
| Ensembles | `solve_ensemble` deals the members over the process's GPUs when it sees two or more, the stage rule picks the GPU for the first member, and no other task of a Slurm step without `jax.distributed` sees the same GPUs; every stage of a member runs on its GPU and results come back on the first GPU. Said once. | `devices=[...]`, `device=`. | Several processes share the GPUs, or members of very different sizes. |
| Missing accelerator | An explicit `device="gpu"` (or `--device gpu`) on a machine where JAX sees no GPU raises `VmecInputError` naming the fix. | `device="auto"`. | None. |
| Silent GPU solves | A non-verbose GPU solve runs `mode="jit"` instead of the requested `"cli"` (same iterates, fewer host syncs). | `verbose=True` keeps `"cli"`. | You need per-block progress rows from a GPU run. |

## Grids, synthesis and resolution

| Choice | What VMEX does | Override | Override when |
|---|---|---|---|
| Poloidal grid | `NTHETA = 2*MPOL + 6` when `NTHETA <= 0`. | `NTHETA`. | Aliasing in high-`MPOL` boundaries. |
| Toroidal grid | `NZETA = 1` for `NTOR = 0`, else `2*NTOR + 4` when `NZETA <= 0`. With an mgrid file and `NZETA = 0`: the smallest divisor of the file's planes per period that is at least `2*NTOR + 4`. A divisor above that floor is said once. | `NZETA` (must divide the mgrid planes per period). | Matching a VMEC2000 run that used another `NZETA`. |
| Fourier synthesis | Matrix synthesis up to 512 active modes. Above that: FFT on accelerators and on ARM CPUs (Apple silicon, aarch64), matrix synthesis on x86 CPUs. | `use_fft=` on `solve`, `solve_multigrid`, `solve_free_boundary_multigrid`. | Comparing results bit for bit across machines; benchmarking a high-mode deck on your own CPU. |
| Radial ladder | `NS_ARRAY = [31]` when absent; `NS_ARRAY(1) = 0` gives `[max(3, NSIN), 31]`. | `NS_ARRAY`, `ns_array=`. | Always set it for production runs. |
| Tolerance per stage | `FTOL_ARRAY` defaults to `FTOL` (1e-10) on the first stage. `FTOL_ARRAY(1) = 0` with several stages gives a geometric sequence from 1e-8 to `FTOL`. In a deck, entries past the last one assigned are 0, as in VMEC2000: that stage never meets its tolerance and runs to its `NITER_ARRAY` limit. A short `ftol_array=` passed to `VmecInput` repeats its last entry. | `FTOL_ARRAY`, `FTOL`, `ftol_array=`, `vmex --ftol` (final stage only). | A deck with fewer `FTOL_ARRAY` than `NS_ARRAY` entries. A deck tuned for VMEC2000 with `FTOL` but no `FTOL_ARRAY`: VMEC2000 then uses 1e-10 on the first stage and 0 on the others. |
| Iterations per stage | `NITER = 100` per stage; unassigned `NITER_ARRAY` entries in a deck run one pass, as in VMEC2000. A short `niter_array=` passed to `VmecInput` repeats its last entry. | `NITER_ARRAY`, `NITER`, `niter_array=`, `vmex --max-iter` (final stage). | Hard decks at fine `ns`. |
| Coarse-grid retry | If the first stage has `ns > 3` and fails with a bad Jacobian, the ladder reruns once with an `ns = 3`, `ftol = 1e-4` stage in front. Said once per process. | `coarse_grid_retry=False` on `solve_multigrid` (no CLI flag). | Diagnosing why the first stage fails. |
| Jacobian recovery | Up to 2 restarts from the best checkpoint with `DELT` halved (VMEC2000 stops at the first fatal Jacobian). | `jacobian_retries=`, `vmex --jacobian-retries` (`0` is the VMEC2000 behaviour). | Matching a VMEC2000 failure exactly. |
| 2-D preconditioner | Off. `PRECON_TYPE = 'GMRES'` (also `'CG'`, `'GMRESR'`, `'TFQMR'`, all run GMRES) turns the Newton step on once the force falls below `PREC2D_THRESHOLD`, on the stage with the largest `ns` only, as in VMEC2000. | `PRECON_TYPE`, `PREC2D_THRESHOLD`, `prec2d=Prec2DConfig(...)`. | Stiff high-`ns` decks that stall in the descent. |

## Run behaviour: command line and Python

| Choice | `vmex` command | `solve_multigrid` / `solve_file` | Override |
|---|---|---|---|
| Stage reaches `NITER` unconverged | Writes the wout file with `ier_flag` set | Raises | `raise_on_max_iterations=` |
| Compile the next stage while the current one runs | On | On when the process may use eight or more CPUs and the call runs on the main thread (said once); off otherwise | `--no-prefetch-compile`, `prefetch_compile=` |
| Release each stage's executables after use | On | Off | `release_stage_cache=` |
| `RESTART_WOUT` in the deck | Read (relative to the deck); `--restart` wins | Ignored | `restart_from=` on `solve_multigrid` |
| Polish | Deck directive `!@VMEX POLISH` unless `--polish`/`--no-polish` | Keyword, then the directive (`solve_file` only) | `polish_force_balance=` |

`solve_ensemble` sets `raise_on_max_iterations=False` for every member.
A deck with `LFREEB = T` passed to `solve` or `solve_multigrid` runs
`solve_free_boundary` or `solve_free_boundary_multigrid` with its `MGRID_FILE` and
warns; an empty or missing mgrid raises `VmecInputError`. Pass
`dataclasses.replace(inp, lfreeb=False)` to solve the boundary as fixed.
A restart skips the stages whose `ns` is strictly below the seed's and runs
the stage equal to it.

## Gradients and optimization

| Choice | What VMEX does | Override | Override when |
|---|---|---|---|
| Derivatives in `least_squares` | SciPy two-point finite differences (`jac=None`). `make_problem` uses implicit derivatives. | `least_squares(jac="implicit")`. | Always, for more than a handful of parameters. |
| Adjoint tolerances | Optimization: `adjoint_tol=1e-6`, `jacobian_adjoint_tol=1e-4`, `adjoint_maxiter=300`. `implicit.make_config`: `adjoint_tol=1e-11`. Free boundary: `adjoint_tol=1e-10`, GCROT(30, 5). | Same-named arguments of `make_problem`, `least_squares`, `make_config`, `make_free_boundary_config`. | Gradient checks against finite differences (tighten), or noisy late-stage optimization steps. |
| Gradient method | With `implicit_jacobian_method="auto"`, VMEX uses the reverse adjoint for one row or when a `jax.custom_vjp` rule blocks forward differentiation. Other vectors use block-tridiagonal factorization with a reverse retry if uncertified. Host solves may retry with GCROT when forward differentiation is available. A final host solve failure raises `AdjointSolveError`. | `implicit_jacobian_method=` (`make_problem`), `jac_solver=` (`least_squares`). | Forcing one method to compare cost or accuracy. |
| Root refinement | Newton–Krylov polish of each forward root to `refine_tol=1e-10`; a warm start that fails is re-solved cold once. | `refine_tol=` (`inf` disables). | Timing the forward solve alone. |
| Warm start | `hot_restart=True`, `warm_start="perturbation"` in optimization; `make_config` uses `hot_restart=False`. | `hot_restart=`, `warm_start=`. | Reproducing a single gradient independently of the path. |
| Single-resolution implicit runs | `implicit.make_config(multigrid=False)` solves at the first `NS_ARRAY` entry with the final stage's `ftol` and `niter`. | `multigrid=True`, or a one-entry `NS_ARRAY`. | Decks with a ladder whose first entry is coarse. |
| Parameter scaling | `use_ess=True` in `make_problem`, `False` in `least_squares`. | `use_ess=`. | None. |
| Jacobian block width | `"auto"`: the largest divisor of the parameter count between `b/2` and `b`, with `b = min(memory-based width, ceil(sqrt(n)))`. | `jacobian_batch_size=` (`make_problem`), `jac_chunk_size=` (`least_squares`, `minimize`); `None` is the full width. | GPU out-of-memory errors (smaller), or idle accelerators (larger). |
| Worker threads | `workers=None`: one thread per available CPU, capped at the number of items. Probe threads: `min(CPUs, 8)` on CPU, 1 on accelerators and under a debugger or coverage. | `workers=` (`solve_ensemble`, `map_ensemble`, `finite_difference_jacobian`, `make_problem`), `probe_workers=`. | Each worker also uses `NPROC` XLA threads: lower one of the two on shared nodes. |

## Diagnostics and fields

| Choice | What VMEX does | Override |
|---|---|---|
| Virtual-casing block sizes | `chunk_size="auto"`, `target_chunk_size="auto"`: sizes chosen by the backend (CPU or GPU) and the number of source points. | `chunk_size=`, `target_chunk_size=` on `VmecExtender.from_wout` and the coil objectives. |
| Exterior-field grid | Source grid from the requested digits and the aspect ratio, at least 32 toroidal points; plasma field included when beta, pressure or net current is above 1e-8 (`plasma="auto"`). | `nphi=`, `ntheta=`, `levels=`, `digits=`, `plasma=`, `near_surface=` ({doc}`exterior-field`). |
| Boozer transform | `vmex --booz`: `mboz = nboz = 32` on all surfaces. Boozer-based objectives with more than 8 surfaces differentiate the transform in checkpointed blocks of 8 surfaces (same values, bounded memory). | `--mbooz`, `--nbooz`, `--booz-surfaces`; the block size is fixed. |
| Vacuum update interval | `NVACSKIP = NFP` when `NVACSKIP <= 0`; the vacuum starts once `fsqr + fsqz <= 1e-3`. | `NVACSKIP`. |
| Particle tracing devices | All CPU devices; one GPU. The `vmex --trace` command splits the host into one JAX device per CPU core. | `trace_alphas(devices=)`, `XLA_FLAGS=--xla_force_host_platform_device_count=N`. |

Flags and deck keys not listed here have fixed defaults documented in
{doc}`cli` and {doc}`vmec2000-compatibility`.
