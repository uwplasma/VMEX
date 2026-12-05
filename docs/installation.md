# Installation

`pip install vmex` installs everything needed for solving, plotting, the
Boozer transform and optimization with SciPy. Optional extras add coils,
virtual casing, effective ripple, turbulence proxies and external optimizers
(below). Verify with `vmex --doctor` and `vmex --test`.

## Requirements

- Python 3.10+, and 3.12+ recommended: jax and jaxlib 0.11 require Python 3.12,
  so a 3.11 environment resolves JAX 0.10.2 at the newest, and Python 3.10
  resolves JAX 0.6.2 and SciPy 1.15.3. CI tests 3.10, 3.11, 3.12 and 3.13.
- Installed automatically: `numpy`, `jax` + `jaxlib` (0.9.2 or newer, the
  oldest release CI tests; 0.6.2 or newer on Python 3.10), `scipy` (1.16 or
  newer: the optimization examples pass `least_squares(callback=...)`, which
  SciPy 1.16 introduced, so on Python 3.10, where SciPy stops at 1.15, those
  examples do not run, except `QA_optimization.py` and `pwO_optimization.py`,
  which call `vmex.optimize.scipy_least_squares` to pass the callback there),
  `netCDF4`, `h5py`, `matplotlib`, `packaging`, `filelock`,
  `booz_xform_jax>=0.5.2` and `solvax>=0.38.0` (the linear solvers and the profile splines). `import
  vmex` refuses a too-old `jax`, `jaxlib` or `scipy` and names the package to
  upgrade.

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
| `vmex[coils]` | `essos>=0.22.0` | coil fields, free boundary from coils, single-stage examples, alpha tracing |
| `vmex[freeb]` | `virtual-casing-jax>=0.0.18` | virtual-casing exterior fields (`VmecExtender`) |
| `vmex[neoclassical]` | `neo-jax>=1.3.0` | effective ripple |
| `vmex[alfven]` | `alfvex>=2.0.0`, `matplotlib` | shear-Alfven continuum gaps and modes (`vmex --alfven`, via ALFVEX) |
| `vmex[turbulence]` | `gkx>=2.6.0` (and `jax>=0.10.1`) | gyrokinetic turbulence proxies |
| `vmex[optimizers]` | `jaxopt`, `optax` | the JAXopt and Optax example drivers |
| `vmex[all]` | all of the above | every example |

`vmex[alfven]` installs [ALFVEX](https://github.com/uwplasma/ALFVEX) (module and command `alfvex`).

```console
pip install "vmex[all]"
```

Installing into an environment that already holds older packages is
supported: every floor (and the floors those packages declare, such as
solvax's `equinox>=0.13.3`) upgrades an older copy instead of keeping it, and a
nightly CI lane installs `vmex[all]` over a stale environment to keep it so.

DESC (`desc-opt`, which requires `jax<0.10`) and other packages that cap JAX
below 0.10 need their own environment: `vmex[turbulence]` and `vmex[all]`
require `jax>=0.10.1`, so pip either upgrades JAX past their cap (and warns)
or cannot resolve. The core `pip install vmex` still accepts JAX 0.9.2 and can
share an environment with DESC.

## Messages that stop a command

`vmex` checks the packages its flags need before any solve and then stops at
the first problem with one message and a `HINT :` line. The Python API raises
the dependency and input messages as `OptionalDependencyError` (an
`ImportError`) and `ValueError`; file errors reach it as the underlying
`OSError`.

| message | cause | fix |
|---|---|---|
| `MISSING OR OUTDATED OPTIONAL DEPENDENCY` | the optional package for a flag or function is absent or below its floor (the hint gives the version found) | run the `pip install` command in the hint, or install the extra from the table above |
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
[feedstock](https://github.com/conda-forge/vmex-feedstock) may lag PyPI.

## From source

```console
git clone https://github.com/uwplasma/VMEX
cd VMEX
pip install -e .          # editable install, recommended for development
```

## Float64 and other JAX settings

VMEC's numerics require double precision. `import vmex` changes no
`jax.config` setting. VMEX's settings are applied in one place,
`vmex.configure()`:

- float64 (`jax_enable_x64`);
- the machine-scoped persistent compilation cache;
- synchronous CPU dispatch;
- JAX logging at `ERROR`.

The `vmex` command calls it. In Python it runs on first use of `vmex.core`
or `vmex.mirror`, unless you called it first or set `JAX_ENABLE_X64`
yourself. Call it explicitly to choose:

```python
import vmex

vmex.configure()                          # the defaults above
vmex.configure(compilation_cache=False)   # float64, no persistent cache
```

Only these environment defaults are still set at `import vmex`, because XLA
reads them once, before its backend starts (an explicit value always wins):
`XLA_FLAGS` additions for CPU, `TF_CPP_MIN_LOG_LEVEL`, `ABSL_MIN_LOG_LEVEL` and
`GLOG_minloglevel`. Child processes inherit them.

| `configure()` argument | Default | Overridden by |
|---|---|---|
| `x64` | `True` | `JAX_ENABLE_X64` (when VMEX configures itself) |
| `compilation_cache` | `True` (machine-scoped directory) | `VMEX_COMPILATION_CACHE`, `JAX_COMPILATION_CACHE_DIR` |
| `cpu_async_dispatch` | `False` | `JAX_CPU_ENABLE_ASYNC_DISPATCH` |
| `logging_level` | `ERROR` | `VMEX_JAX_LOGGING_LEVEL`, `JAX_LOGGING_LEVEL` (`INHERIT` leaves it) |

The solver refuses to run in float32 (`vmex.configure(x64=False)` or
`JAX_ENABLE_X64=0`) and says how to fix it.

## GPU support

GPU-enabled JAX is intentionally not forced by VMEX because the right wheel
depends on your platform and CUDA/ROCm version. Install the CPU package
first, then install JAX for your accelerator following the
[official JAX installation matrix](https://docs.jax.dev/en/latest/installation.html),
e.g.:

```console
pip install -U "jax[cuda13]"
```

CUDA 13 wheels currently require an NVIDIA driver version of at least 580
and a Python version supported by the current JAX release. On older Python
versions, package resolution can select an older JAX release whose
accelerator extras differ; always confirm the result with `vmex --doctor`.
CUDA 12, ROCm, TPU, and platform-specific alternatives remain documented in
JAX's installation matrix.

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
installation, then rerun the doctor:

```console
python -m pip install --upgrade "jax[cuda13]>=0.10.1"
vmex --doctor
```

Use the CUDA extra selected by the current official JAX installation matrix
if CUDA 13 is not appropriate. A healthy report must show the `gpu` backend,
at least one `cuda:` device, and a passed JIT device probe. VMEX retains
error-level XLA logging: setting `TF_CPP_MIN_LOG_LEVEL=3` would hide genuine
CUDA failures and is not recommended. Disabling VMEX's persistent cache also
removes the PJRT cache-hit message on affected JAX releases, but makes cold
processes slower and is not the fix.

VMEX then picks CPU or GPU per forward solve using a measured device policy —
when the GPU actually pays off, and how to pin a device explicitly, is
{doc}`howto/run-on-gpu`.

## Build the documentation locally

```console
pip install ".[docs]"
python -m sphinx -W -j auto -b html docs docs/_build/html
```
