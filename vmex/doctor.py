"""Environment diagnostics behind ``vmex --doctor``.

:func:`collect_report` reads the interpreter, package versions and the JAX
backend without changing anything (its only subprocesses are
``python -m pip --version`` and ``nvidia-smi``, with short timeouts) and
applies warning heuristics for the failures that strand an install: missing
``setuptools``/``packaging``/``pip``, user-site packages outside a virtual
environment, a ``pip`` from another prefix, a failing JAX probe, and on WSL2
an old ``jaxlib`` or an ``nvidia-smi`` that disagrees with JAX.
:func:`format_report` adds what VMEX will do on this machine: the CPUs and
threads it uses, every local device with its memory, ``jax.distributed``
state, the compile cache, what ``device="auto"`` picks and why, the
environment variables that steer JAX and VMEX, and (from :func:`main`) a small
solve on every device.  The text hides the home directory, the user name and
secret-looking variables so it can be pasted into an issue.  :func:`main`
always returns ``0``: read the text, not the exit status.
"""

from __future__ import annotations

from dataclasses import dataclass
import getpass
import os
import platform
import re
import shutil
import site
import subprocess
import sys
from time import perf_counter
from importlib import metadata

from packaging.version import InvalidVersion, Version


_CORE_PACKAGES = (
    "vmex", "numpy", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt",
    "jax-cuda13-plugin", "jax-cuda13-pjrt", "solvax", "scipy", "netCDF4", "matplotlib",
    "booz_xform_jax", "essos", "virtual-casing-jax", "neo-jax", "dkx", "gkx", "alfvex",
    "psutil", "setuptools", "packaging", "pip",
)
#: Environment variables that steer JAX, XLA, CUDA, threads and VMEX (and every VMEX_*).
_ENV_NAMES = ("JAX_PLATFORMS", "JAX_PLATFORM_NAME", "JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION",
              "JAX_COMPILATION_CACHE_DIR", "JAX_COORDINATOR_ADDRESS", "JAX_NUM_PROCESSES", "JAX_PROCESS_ID",
              "XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
              "XLA_PYTHON_CLIENT_ALLOCATOR", "NCCL_DEBUG", "CUDA_VISIBLE_DEVICES", "CUDA_VERSION",
              "CUDA_DRIVER_VERSION", "NVIDIA_TF32_OVERRIDE", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "ESSOS_CPU_DEVICES", "SLURM_JOB_ID", "SLURM_JOB_NUM_NODES", "SLURM_NTASKS",
              "SLURM_CPUS_PER_TASK", "SLURM_GPUS_PER_NODE", "SLURM_GPUS_PER_TASK",
              "SLURM_STEP_NUM_TASKS", "SLURM_PROCID", "SLURM_LOCALID")
_SECRET = ("TOKEN", "KEY", "SECRET", "PASS", "CRED", "AUTH")
#: A circular tokamak small enough for the self-test solve on every device.
_SELF_TEST_DECK = """&INDATA
  NFP = 1, MPOL = 4, NTOR = 0, NS_ARRAY = 9, FTOL_ARRAY = 1e-12, NITER_ARRAY = 2000,
  DELT = 0.9, TCON0 = 2., PHIEDGE = 67.86, CURTOR = 1.0, NCURR = 0, AM = 0.0,
  AI = 0.9 -0.65, RBC(0,0) = 6.0, RBC(0,1) = 2.0, ZBS(0,1) = 2.0
/
"""


@dataclass(frozen=True)
class DoctorReport:
    """What :func:`collect_report` observed; an unavailable probe is ``None`` or a message.

    ``versions`` maps each name in ``_CORE_PACKAGES`` to its installed version
    or ``"not installed"``.  ``nvidia_smi`` holds the ``nvidia-smi`` rows (name,
    driver, memory used and total) when the tool is present.  ``jax_probe``
    reads ``"passed on <device> (<s> s)"`` after a jitted ``vdot`` returned the
    exact value.  ``warnings`` is empty when no heuristic fired.
    """

    python: str
    executable: str
    prefix: str
    base_prefix: str
    platform: str
    in_virtualenv: bool
    conda_prefix: str | None
    user_site: str | None
    user_site_on_path: bool
    pip_report: str
    versions: dict[str, str]
    wsl2: bool
    nvidia_smi: str | None
    jax_backend: str | None
    jax_default_device: str | None
    jax_devices: tuple[str, ...]
    jax_probe: str | None
    warnings: tuple[str, ...]


def _tidy(text: str) -> str:
    """Show the home directory as ``~`` and the user name as ``<user>``."""
    home = os.path.expanduser("~")
    text = text.replace(home, "~") if home not in ("", "/") else text
    try:
        user = getpass.getuser()
    except Exception:  # no user name in the environment or the password database
        return text
    return re.sub(rf"\b{re.escape(user)}\b", "<user>", text)


def _gib(value: int | None) -> str:
    """``value`` bytes in GiB, or TiB/PiB for large file systems."""
    if value is None:
        return "?"
    power = next(p for p in (5, 4, 3) if value >= 1024**p or p == 3)
    return f"{value / 1024**power:.1f} {'GTP'[power - 3]}iB"


def _cpu_line() -> str:
    """CPU model, logical CPUs, and the CPUs and XLA threads VMEX uses."""
    from solvax import available_cpus

    from ._compat import _MAX_THREADS

    try:
        with open("/proc/cpuinfo") as handle:
            model = next(line.split(":", 1)[1].strip() for line in handle if line.startswith("model name"))
    except (OSError, StopIteration):
        model = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                               text=True, timeout=5).stdout.strip() if sys.platform == "darwin" else ""
    cpus = available_cpus()
    return (f"CPU:         {model or platform.processor() or 'unknown'}, {os.cpu_count()} logical; "
            f"VMEX uses {cpus} (XLA threads {os.environ.get('NPROC') or min(cpus, _MAX_THREADS)}, "
            f"ensemble and finite-difference workers {cpus})")


def _compilation_cache_line() -> str:
    """The persistent compile cache: directory, size against its bound, free disk."""
    from ._compat import _default_cache_max_size, _default_compilation_cache_dir

    directory = _default_compilation_cache_dir()
    if not directory:
        return "VMEX compile cache:    disabled"
    try:
        used = sum(entry.stat().st_size for entry in os.scandir(directory) if entry.is_file())
    except OSError:
        return f"VMEX compile cache:    {directory} (not yet created)"
    cap = _default_cache_max_size(directory)
    note = "  [at the bound: raise VMEX_COMPILATION_CACHE_MAX_SIZE]" if used >= 0.95 * cap else ""
    return (f"VMEX compile cache:    {used / 2**30:.2f} of {cap / 2**30:.2f} GiB in {directory}, "
            f"{_gib(shutil.disk_usage(directory).free)} free on disk{note}")


def _device_lines() -> list[str]:
    """Process and device view, and what ``device="auto"`` picks for a small and a large solve."""
    import jax

    from solvax import available_memory

    from .core import device as policy
    from .core.input import VmecInput
    from .core.solver import resolution_from_input

    from ._compat import _jax_011_gpu, _jax_011_gpu_message

    lines = [f"JAX x64: {jax.config.jax_enable_x64}; jax.distributed "
             f"{'running' if jax.process_count() > 1 else 'not running'}, process "
             f"{jax.process_index()} of {jax.process_count()}", "Local devices:"]
    devices = _local_devices()
    for dev in devices:
        limit = (dev.memory_stats() or {}).get("bytes_limit") if dev.platform != "cpu" else (
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        cc = getattr(dev, "compute_capability", None)
        lines.append(f"  - {dev} {dev.device_kind}{f' (cc {cc})' if cc else ''}: {_gib(limit)} {'host RAM' if dev.platform == 'cpu' else 'JAX pool'}, "
                     f"{_gib(available_memory(dev))} free")
    if any(_jax_011_gpu(jax, device) for device in devices):
        lines.append(f"WARNING: {_jax_011_gpu_message()}")
    user = policy._user_selected_placement()
    for label, mpol, ns in (("small", 4, 9), ("large", 12, 101)):
        res = resolution_from_input(VmecInput.from_indata_text(_SELF_TEST_DECK).change_resolution(
            mpol=mpol, ntor=mpol), ns=ns)
        kind, why = policy._recommendation(res)
        place = ((jax.config.jax_default_device or jax.local_devices()[0]) if user or kind == "gpu" or jax.default_backend() == "cpu"
                 else jax.local_devices(backend="cpu")[0])
        lines.append(f"auto, {label} solve (ns {ns}, {res.mnmax} modes): {place}; " + (
            "JAX placement chosen by the user" if user else "no accelerator" if jax.default_backend() == "cpu"
            else why))
    return lines


def _local_devices() -> list:
    """This process's devices, plus its first CPU when the default backend is an accelerator."""
    import jax

    try:
        cpu = [] if jax.default_backend() == "cpu" else jax.local_devices(backend="cpu")[:1]
    except RuntimeError:  # JAX_PLATFORMS without cpu
        cpu = []
    return jax.local_devices() + cpu


def _environment_lines() -> list[str]:
    """The steering variables; values VMEX set itself are marked, secrets and host names hidden."""
    from ._compat import _USER_ENVIRONMENT

    def value(name: str) -> str:
        text = "<hidden>" if any(word in name for word in _SECRET) else os.environ[name]
        text = re.sub(r"^[^:/]+(?=:\d+$)", "<host>", text) if name.endswith("_ADDRESS") else text
        return text + ("" if name in _USER_ENVIRONMENT else "  (set by VMEX)")

    names = sorted(n for n in os.environ if n in _ENV_NAMES or n.startswith("VMEX_"))
    return ["Environment:"] + [f"  {n}={value(n)}" for n in names]


def _self_test_lines() -> list[str]:
    """Solve a small circular tokamak on the CPU and the first accelerator: wall time and residual."""
    from .core.input import VmecInput
    from .core.solver import solve

    devices = _local_devices()
    lines = ["Self-test solve (ns 9, mpol 4; time includes compilation):"]
    for dev in [d for d in devices if d.platform != "cpu"][:1] + [d for d in devices if d.platform == "cpu"][:1]:
        started = perf_counter()
        try:
            r = solve(VmecInput.from_indata_text(_SELF_TEST_DECK), device=dev, verbose=False)
            lines.append(f"  - {dev}: {perf_counter() - started:.1f} s, {r.iterations} iterations, residual "
                         f"{max(r.fsqr, r.fsqz, r.fsql):.1e}{'' if r.converged else ' NOT CONVERGED'}")
        except Exception as exc:
            lines.append(f"  - {dev}: FAILED {type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
    return lines


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"
    except Exception as exc:  # pragma: no cover - defensive diagnostics only.
        return f"error: {exc}"


def _version_at_least(version_text: str, minimum: str) -> bool:
    try:
        return Version(version_text) >= Version(minimum)
    except (InvalidVersion, TypeError):
        return False


def _pip_report() -> str:
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "--version"], check=False,
                              capture_output=True, text=True, timeout=15)
    except Exception as exc:  # pragma: no cover - depends on local interpreter.
        return f"unavailable: {exc}"
    return (proc.stdout or proc.stderr or "").strip() or f"pip exited with code {proc.returncode}"


def _user_site() -> str | None:
    try:
        return site.getusersitepackages()
    except Exception:
        return None


def _is_wsl2() -> bool:
    """Return whether this process is running under Windows Subsystem for Linux."""
    marker = f"{platform.release()} {platform.version()}".lower()
    return "microsoft" in marker or bool(os.environ.get("WSL_INTEROP"))


def _nvidia_smi_path() -> str | None:
    path = shutil.which("nvidia-smi")
    return path or ("/usr/lib/wsl/lib/nvidia-smi" if os.path.isfile("/usr/lib/wsl/lib/nvidia-smi") else None)


def _nvidia_smi() -> tuple[str | None, str | None]:
    """GPU name, driver and memory rows from ``nvidia-smi``, or an error message."""
    executable = _nvidia_smi_path()
    if executable is None:
        return None, "nvidia-smi was not found (also checked /usr/lib/wsl/lib)."
    try:
        proc = subprocess.run(
            [executable, "--query-gpu=name,driver_version,memory.used,memory.total",
             "--format=csv,noheader"], check=False, capture_output=True, text=True, timeout=10)
    except Exception as exc:  # pragma: no cover - host utility failure.
        return None, f"nvidia-smi could not run: {exc}"
    output = (proc.stdout or "").strip()
    if proc.returncode != 0 or not output:
        detail = (proc.stderr or output or f"exit code {proc.returncode}").strip()
        return None, f"nvidia-smi failed: {detail}"
    return "; ".join(line.strip() for line in output.splitlines() if line.strip()), None


def _jax_info() -> tuple[str | None, tuple[str, ...], str | None, str | None]:
    try:
        import jax
        import jax.numpy as jnp

        started = perf_counter()
        backend = str(jax.default_backend())
        live_devices = tuple(jax.local_devices())
        devices = tuple(str(device) for device in live_devices)
        if not live_devices:
            raise RuntimeError("JAX returned no devices")
        values = jax.device_put(jnp.arange(4, dtype=jnp.float64), live_devices[0])
        result = jax.jit(lambda value: jnp.vdot(value, value))(values)
        result.block_until_ready()
        observed = float(jax.device_get(result))
        if abs(observed - 14.0) > 1.0e-12:
            raise RuntimeError(f"JIT device probe returned {observed}, expected 14.0")
        result_device = getattr(result, "device", live_devices[0])
        if callable(result_device):  # JAX releases before Array.device became a property.
            result_device = result_device()
        probe = f"passed on {result_device} ({perf_counter() - started:.3f} s)"
        return backend, devices, probe, None
    except Exception as exc:
        return None, (), None, str(exc)


def _jax_default_device() -> str | None:
    try:
        import jax

        device = jax.config.jax_default_device
        return None if device is None else str(device)
    except Exception:  # pragma: no cover - defensive diagnostics only.
        return None


def collect_report() -> DoctorReport:
    """Collect installation diagnostics without modifying the environment.

    Never raises for a broken environment: a failure becomes a field value and
    a warning string.
    """
    versions = {name: _package_version(name) for name in _CORE_PACKAGES}
    user_site = _user_site()
    pip_text = _pip_report()
    in_virtualenv = sys.prefix != sys.base_prefix
    conda_prefix = os.environ.get("CONDA_PREFIX")
    user_site_on_path = bool(user_site and user_site in sys.path)
    wsl2 = _is_wsl2()
    nvidia_smi, nvidia_error = _nvidia_smi() if wsl2 or _nvidia_smi_path() else (None, None)
    backend, devices, jax_probe, jax_error = _jax_info()

    warnings: list[str] = []
    if versions["setuptools"] == "not installed":
        warnings.append("setuptools is not installed; source/editable installs need it.")
    if versions["packaging"] == "not installed":
        warnings.append("packaging is not installed; source/editable installs may need it.")
    elif not _version_at_least(versions["packaging"], "24.2"):
        warnings.append("packaging may be too old for current setuptools license validation.")
    if versions["pip"] == "not installed":
        warnings.append("pip is not installed in this interpreter.")
    if user_site_on_path and not in_virtualenv and conda_prefix is None:
        warnings.append(
            "user-site packages are on sys.path outside a virtual environment; "
            "this can mix Homebrew/system packages with user installs."
        )
    pip_prefix_matches = sys.prefix in pip_text or bool(conda_prefix and conda_prefix in pip_text)
    if " from " in pip_text and not pip_prefix_matches:
        warnings.append("pip appears to come from a different prefix than the active Python environment.")
    if jax_error is not None:
        warnings.append(f"JAX import/backend check failed: {jax_error}")
    if wsl2 and backend in ("gpu", "cuda"):
        if not _version_at_least(versions["jaxlib"], "0.10.1"):
            warnings.append(
                f"WSL2 GPU is using jaxlib {versions['jaxlib']}. Upgrade JAX and "
                "jaxlib together to 0.10.1 or newer: this is the first verified "
                "release containing the upstream fixes for the spurious PJRT "
                "cache-hit warning and two-component Windows NVIDIA driver versions."
            )
        if nvidia_error is not None:
            warnings.append(nvidia_error)
    elif wsl2 and nvidia_smi is not None and backend not in (None, "gpu", "cuda"):
        warnings.append(
            f"nvidia-smi sees {nvidia_smi}, but JAX selected the {backend} backend."
        )

    return DoctorReport(
        python=sys.version.replace("\n", " "),
        executable=sys.executable,
        prefix=sys.prefix,
        base_prefix=sys.base_prefix,
        platform=f"{platform.system()} {platform.release()} {platform.machine()}",
        in_virtualenv=in_virtualenv,
        conda_prefix=conda_prefix,
        user_site=user_site,
        user_site_on_path=user_site_on_path,
        pip_report=pip_text,
        versions=versions,
        wsl2=wsl2,
        nvidia_smi=nvidia_smi,
        jax_backend=backend,
        jax_default_device=_jax_default_device(),
        jax_devices=devices,
        jax_probe=jax_probe,
        warnings=tuple(warnings),
    )


def format_report(report: DoctorReport, self_test: bool = False) -> str:
    """Render ``report`` and this machine's VMEX view as the text the CLI prints.

    ``self_test`` adds a small solve on every local device.  The text ends
    with the warnings and a clean-install hint, or with one status line when
    there are none.
    """
    lines = [
        "vmex installation doctor",
        "----------------------------",
        f"Python:      {report.python}",
        f"Executable:  {report.executable}",
        f"Prefix:      {report.prefix}",
        f"Base prefix: {report.base_prefix}",
        f"Platform:    {report.platform}",
        _cpu_line(),
        f"WSL2:        {'yes' if report.wsl2 else 'no'}",
        f"Virtualenv:  {'yes' if report.in_virtualenv else 'no'}",
    ]
    if report.conda_prefix:
        lines.append(f"Conda env:   {report.conda_prefix}")
    lines.extend(
        [
            f"User site:   {report.user_site or 'unavailable'}",
            f"User site on sys.path: {'yes' if report.user_site_on_path else 'no'}",
            f"pip:         {report.pip_report}",
            "",
            "Packages:",
        ]
    )
    width = max(len(name) for name in report.versions)
    for name in _CORE_PACKAGES:
        lines.append(f"  {name:<{width}}  {report.versions.get(name, 'not checked')}")
    lines.extend(
        [
            "",
            f"JAX backend: {report.jax_backend or 'unavailable'}",
            f"JAX default device: {report.jax_default_device or 'automatic'}",
            f"JAX JIT probe: {report.jax_probe or 'failed or unavailable'}",
            "JAX devices:",
        ]
    )
    if report.jax_devices:
        lines.extend(f"  - {device}" for device in report.jax_devices)
    else:
        lines.append("  - none detected")
    if report.wsl2 or report.nvidia_smi:
        lines.append(f"nvidia-smi:  {report.nvidia_smi or 'unavailable'}")
    try:
        import vmex

        lines.append(f"VMEX imported:         {vmex.__version__} from {os.path.dirname(vmex.__file__)}")
        lines += ["VMEX forward default:  CPU or GPU from problem size; CPU if the GPU runs out of memory",
                  "VMEX implicit default: CPU on accelerator hosts; the least-squares block Jacobian "
                  "stays on the GPU",
                  "VMEX mirror default:   CPU for host-SciPy/JAX callback solves",
                  _compilation_cache_line()]
        lines += _device_lines() + _environment_lines() + (_self_test_lines() if self_test else [])
    except Exception as exc:
        lines.append(f"VMEX checks failed: {type(exc).__name__}: {exc}")
    lines.append("")
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in report.warnings)
        lines.extend(
            [
                "",
                "Recommended clean install:",
                "  pip install vmex",
                "  If pip targets a different Python, use the matching python -m pip form.",
            ]
        )
    else:
        lines.append("Status: no obvious installation problems detected.")
    return _tidy("\n".join(lines))


def main() -> int:
    """Print the report with a self-test solve on every device; always returns ``0``."""
    print(format_report(collect_report(), self_test=True))
    return 0
