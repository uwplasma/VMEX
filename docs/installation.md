# Installation

`pip install vmex` installs everything needed for solving, plotting, the
Boozer transform and optimization with SciPy. It includes ESSOS for coils and
tracing and `virtual-casing-jax` for exterior fields. Optional extras add
effective ripple, turbulence proxies and external optimizers. The core solver loads optional integrations on demand. NESTOR free-boundary solves from MGRID tables use the base install. Verify with
`vmex --doctor` and `vmex --test`.

## Requirements

VMEX supports Python 3.10 through 3.13, and pip selects compatible dependencies.

The base install includes CPU JAX, SciPy, netCDF4, h5py, SOLVAX linear solvers and booz_xform_jax transforms.

The minimum version of each package is declared once, in `pyproject.toml`.
  `import vmex` refuses a required package below it, and a feature whose
  optional package is missing or too old raises an `ImportError`; both name
  the `pip install` command that fixes it.

## From PyPI

```console
pip install vmex
vmex --doctor
vmex --test
```

`vmex --doctor` diagnoses mixed-Python environments: it prints the active
interpreter, pip location, package versions, JAX backend and devices, the
active JAX default device, a real float64 JIT device probe, and VMEX's
forward/implicit placement policies. Under WSL2 it also reports the
Windows-provided NVIDIA driver seen by `nvidia-smi`. If an install misbehaves,
first check that `pip --version` and
`python -m pip --version` point at the same Python.

`vmex --test` runs the bundled fixed-boundary QH case end to end: it copies
the packaged `input.nfp4_QH_warm_start` deck into `./vmex_test/`, solves it
(with `FTOL_ARRAY = 1e-12`), writes
`wout_nfp4_QH_warm_start.nc`, and renders diagnostic figures into
`vmex_test/figures/`. It also prints the equivalent manual commands so you
can reproduce each step yourself.

## Optional extras

| extra | adds | used by |
|---|---|---|
| `vmex[neoclassical]` | `neo-jax`, `dkx` | differentiable effective ripple, transport screening and `vmex --neoclassical` |
| `vmex[alfven]` | `alfvex`, `matplotlib` | shear-Alfven continuum gaps and modes (`vmex --alfven`, via ALFVEX) |
| `vmex[stability]` | `agnimhd` (Python 3.12 or newer) | global ideal-MHD stability (`vmex --stability`) |
| `vmex[turbulence]` | `gkx` (and the JAX that GKX requires) | gyrokinetic turbulence proxies |
| `vmex[optimizers]` | `jaxopt`, `optax` | the JAXopt and Optax example drivers |
| `vmex[all]` | all extras supported on the current Python | combined workflows |

### Upgrading to 0.18.0

Run `python -m pip install --upgrade vmex` for coils and exterior fields. Pip warns that VMEX does not provide the retired `coils` and `freeb` extras when an old install command requests them.

`vmex[alfven]` installs [ALFVEX](https://github.com/uwplasma/ALFVEX) (module and command `alfvex`).

```console
pip install "vmex[all]"
```

Installing over older packages upgrades each one below its floor; a nightly
CI lane installs `vmex[all]` over a stale environment. A package that caps JAX
shares the environment as long as its range overlaps VMEX's: DESC 0.17.4
accepts JAX up to 0.12.0.1, inside the JAX range of `vmex[turbulence]` and
`vmex[all]`.

## Messages that stop a command

`vmex` checks the packages its flags need before any solve and then stops at
the first problem with one message and a `HINT :` line. The Python API raises
the dependency and input messages as `OptionalDependencyError` (an
`ImportError`) and `ValueError`; file errors reach it as the underlying
`OSError`.

| message | cause | fix |
|---|---|---|
| `MISSING OR OUTDATED DEPENDENCY` (or `MISSING OR OUTDATED OPTIONAL DEPENDENCY` for `--stability`) | a package for a flag or function is absent or below its floor (the hint gives the version found) | run the `pip install` command in the hint, or install the extra from the table above |
| `ERROR READING INPUT FILE OR NAMELIST` | an unknown INDATA or JSON name (the hint suggests the closest one), an unimplemented control or profile type, or a missing input, mgrid or coils file | correct the name or value the hint gives |
| `CANNOT READ OR WRITE A FILE` | a file that is not netCDF, a file without read or write permission, or a full disk; the hint names the error type | regenerate or pass the intended file, or free space |
| `NO GPU DEVICE` (or `CUDA`, `ROCM`, `TPU`) | `--device` names an accelerator the installed JAX does not see | install JAX for the accelerator (below), or use `--device auto` |
| `vmex: error: ...` | a misspelled flag (the message suggests the closest one), an option without its flag, such as `--nc-er` without `--neoclassical`, or a negative tolerance or non-positive count | correct the command line |

The exit codes are listed in {doc}`/reference/cli`.

## From conda-forge

```console
conda install --channel conda-forge vmex
```

or, with [Pixi](https://pixi.prefix.dev/), `pixi add vmex`. The
[feedstock](https://github.com/conda-forge/vmex-feedstock) may lag PyPI. Install optional extras with pip.

## From source

```console
git clone https://github.com/uwplasma/VMEX
cd VMEX
pip install .
```

For an editable development install with optional integrations and test tools, use `pip install -e ".[all,dev]"`. Add `--filter=blob:none` to `git clone` to fetch older file contents on demand while retaining commit history.

## Float64 and other JAX settings

VMEC's numerics require double precision. `import vmex` changes no
`jax.config` setting; `vmex.configure()` applies VMEX's settings:

- float64 (`jax_enable_x64`);
- the machine-scoped persistent compilation cache (off for jaxlib below 0.10);
- synchronous CPU dispatch;
- JAX logging at `ERROR`;
- thread-count defaults (`NPROC`, `OPENBLAS_NUM_THREADS`) from the CPUs
  available to the process.

The `vmex` command calls it, and Python calls it on first use of `vmex.core`
or `vmex.mirror` unless you called it first (an explicit `JAX_ENABLE_X64`
sets its `x64`). Call it yourself to choose:

```python
import vmex

vmex.configure()                          # the defaults above
vmex.configure(compilation_cache=False)   # float64, no persistent cache
```

`import vmex` sets the environment defaults XLA reads once at backend start
(an explicit value wins; child processes inherit them): `XLA_FLAGS` (a
CUDA-graph flag, plus a codegen split on macOS), `XLA_PYTHON_CLIENT_PREALLOCATE=false`
(`VMEX_GPU_PREALLOCATE=1` keeps JAX's preallocation), `TF_CPP_MIN_LOG_LEVEL`,
`ABSL_MIN_LOG_LEVEL` and `GLOG_minloglevel`.

| `configure()` argument | Default | Overridden by |
|---|---|---|
| `x64` | `True` | `JAX_ENABLE_X64` (when VMEX configures itself) |
| `compilation_cache` | `True` (machine-scoped directory) | `VMEX_COMPILATION_CACHE`, `JAX_COMPILATION_CACHE_DIR` |
| `cpu_async_dispatch` | `False` | `JAX_CPU_ENABLE_ASYNC_DISPATCH` |
| `logging_level` | `ERROR` | `VMEX_JAX_LOGGING_LEVEL`, `JAX_LOGGING_LEVEL` (`INHERIT` leaves it) |

The solver refuses to run in float32 (`vmex.configure(x64=False)` or
`JAX_ENABLE_X64=0`) and says how to fix it.

## GPU support

VMEX does not pick the GPU wheel, which depends on the platform and the
CUDA/ROCm version. Install VMEX and JAX for your accelerator, from the
[JAX installation matrix](https://docs.jax.dev/en/latest/installation.html), in
one command. Keep the excluded versions in it, because an installer can otherwise
pick an older VMEX release together with a JAX that can hang on a CPU:

```console
pip install -U vmex "jax[cuda13]!=0.10.*,!=0.11.0.*"
```

CUDA 13 wheels need NVIDIA driver 580 or newer. On an older Python, pip may
resolve an older JAX whose accelerator extras differ; confirm with
`vmex --doctor`. CUDA 12, ROCm and TPU are in the same matrix.

On a GPU use JAX 0.12.1 or newer, which needs Python 3.12 or newer: JAX 0.11 returns wrong `jax.linearize` values
for jitted programs and, on GPUs older than Hopper, stops the free-boundary
gradient with a Pallas kernel error. Upgrade with
`pip install -U "jax[cuda13]>=0.12.1"`, or `"jax[rocm7-local]>=0.12.1"` on a
system with ROCm 7 installed. VMEX warns once when it compiles for a GPU under
JAX 0.11.

### Windows with WSL2 and NVIDIA GPUs

Use the NVIDIA driver installed on Windows. Do not install a Linux NVIDIA
driver inside WSL2; NVIDIA exposes the Windows driver there through a stub
`libcuda.so`. If `nvidia-smi` is not on `PATH`, VMEX also checks its standard
WSL location, `/usr/lib/wsl/lib/nvidia-smi`.

JAX/jaxlib 0.9.2 has two upstream logging defects that are especially visible
in this environment:

```text
Assume version compatibility. PjRt-IFRT does not track XLA executable versions.
Could not get kernel mode driver version: Version does not match the format X.Y.Z
```

The first is a spurious message on persistent-compilation-cache hits
([JAX issue 36294](https://github.com/jax-ml/jax/issues/36294), fixed by
[OpenXLA PR 40018](https://github.com/openxla/xla/pull/40018)). The second
rejects a valid two-component Windows driver version such as `566.36`; it does
not by itself mean CUDA failed ([OpenXLA PR
41380](https://github.com/openxla/xla/pull/41380)). Both upstream fixes are
present in JAX/jaxlib 0.10.1 and newer. Upgrade the matching accelerator
installation, which needs Python 3.12 or newer, then rerun the doctor:

```console
python -m pip install --upgrade "jax[cuda13]>=0.12.1"
vmex --doctor
```

A healthy report shows the `gpu` backend, at least one `cuda:` device and a
passed JIT device probe. Do not set `TF_CPP_MIN_LOG_LEVEL=3`: it also hides
real CUDA errors.

VMEX picks CPU or GPU per forward solve from a measured policy; {doc}`howto/run-on-gpu`
says when the GPU pays off and how to pin a device.

## Build the documentation locally

```console
pip install ".[docs]"
python -m sphinx -W -j auto -b html docs docs/_build/html
```
