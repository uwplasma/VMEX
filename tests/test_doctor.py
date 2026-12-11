"""Unit tests for :mod:`vmex.doctor` (the ``vmec --doctor`` engine).

The report must reflect the running interpreter truthfully: package
versions come from importlib metadata, the JAX backend/devices are live,
and each warning heuristic fires exactly on its documented condition.
"""

from __future__ import annotations

import dataclasses
import sys
import types

from vmex import doctor


def test_version_at_least():
    assert doctor._version_at_least("24.2", "24.2")
    assert doctor._version_at_least("25.0", "24.2")
    assert not doctor._version_at_least("24.1", "24.2")
    assert not doctor._version_at_least("not installed", "24.2")


def test_package_version_known_and_unknown():
    assert doctor._package_version("pytest") != "not installed"
    assert doctor._package_version("definitely-not-a-real-package") == "not installed"


def test_collect_report_reflects_interpreter():
    report = doctor.collect_report()
    assert report.executable == sys.executable
    assert report.prefix == sys.prefix
    assert sys.version.split()[0] in report.python
    # this test suite runs with JAX importable
    assert report.jax_backend is not None
    assert report.jax_default_device is None or isinstance(report.jax_default_device, str)
    assert len(report.jax_devices) >= 1
    assert report.jax_probe is not None and report.jax_probe.startswith("passed on ")
    assert isinstance(report.wsl2, bool)
    assert set(doctor._CORE_PACKAGES) == set(report.versions)
    assert report.versions["numpy"] != "not installed"
    assert "pip" in report.pip_report.lower() or "unavailable" in report.pip_report


def test_format_report_healthy_and_warning_paths():
    report = doctor.collect_report()
    healthy = dataclasses.replace(report, warnings=(), conda_prefix=None)
    text = doctor.format_report(healthy)
    assert "vmex installation doctor" in text
    assert "Status: no obvious installation problems detected." in text
    assert "JAX backend:" in text
    assert "JAX default device:" in text
    assert "JAX JIT probe:" in text
    assert "WSL2:" in text
    assert "VMEX forward default:" in text
    assert "VMEX implicit default:" in text
    assert "VMEX mirror default:" in text
    for name in doctor._CORE_PACKAGES:
        assert name in text

    warned = dataclasses.replace(
        report, warnings=("something is off",), conda_prefix="/opt/conda/envs/x",
        jax_devices=(),
    )
    text = doctor.format_report(warned)
    assert "Warnings:" in text
    assert "  - something is off" in text
    assert "Recommended clean install:" in text
    assert "Conda env:   /opt/conda/envs/x" in text
    assert "  - none detected" in text


def test_warning_heuristics(monkeypatch):
    # missing setuptools/packaging/pip and a failing JAX import must each warn
    monkeypatch.setattr(doctor, "_package_version", lambda name: "not installed")
    monkeypatch.setattr(doctor, "_jax_info", lambda: (None, (), None, "boom"))
    monkeypatch.setattr(doctor, "_pip_report", lambda: "pip 25.0 from /elsewhere/site-packages (python 3.12)")
    report = doctor.collect_report()
    joined = "\n".join(report.warnings)
    assert "setuptools is not installed" in joined
    assert "packaging is not installed" in joined
    assert "pip is not installed" in joined
    assert "JAX import/backend check failed: boom" in joined
    assert "different prefix" in joined
    assert report.jax_backend is None


def test_user_site_and_jax_info_failure_paths(monkeypatch):
    import site

    monkeypatch.setattr(site, "getusersitepackages",
                        lambda: (_ for _ in ()).throw(RuntimeError("no site")))
    assert doctor._user_site() is None

    # a broken jax module surfaces as (None, (), error-text)
    monkeypatch.setitem(sys.modules, "jax", object())
    backend, devices, probe, err = doctor._jax_info()
    assert backend is None and devices == () and probe is None and err


def test_old_packaging_and_user_site_warnings(monkeypatch):
    real = doctor._package_version
    monkeypatch.setattr(
        doctor, "_package_version",
        lambda name: "24.1" if name == "packaging" else real(name))
    # simulate a system interpreter with user-site on sys.path
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setattr(doctor, "_user_site", lambda: sys.path[-1])
    report = doctor.collect_report()
    joined = "\n".join(report.warnings)
    assert "packaging may be too old" in joined
    assert "user-site packages are on sys.path outside a virtual environment" in joined


def test_main_prints_report_and_returns_zero(capsys):
    assert doctor.main() == 0
    out = capsys.readouterr().out
    assert "vmex installation doctor" in out
    for section in ("CPU:", "VMEX imported:", "JAX x64: True", "Local devices:",
                    "auto, small solve", "auto, large solve", "Environment:"):
        assert section in out
    test = out.split("Self-test solve")[1].splitlines()
    assert "residual" in test[1] and "NOT CONVERGED" not in test[1] and not test[2].startswith("  - ")


def test_report_hides_home_user_secrets_and_hosts(monkeypatch):
    """The text is meant to be pasted: no home path, user name, credential or host name.

    Variables VMEX set itself are marked, and container variables are left out.
    """
    import os

    from vmex import _compat

    monkeypatch.setattr(doctor.getpass, "getuser", lambda: "someone")
    monkeypatch.setattr(_compat, "_USER_ENVIRONMENT", frozenset(
        ("VMEX_COMPILATION_CACHE_DIR", "VMEX_API_TOKEN", "SLURM_CPUS_PER_TASK", "JAX_COORDINATOR_ADDRESS")))
    monkeypatch.setenv("VMEX_COMPILATION_CACHE_DIR", os.path.expanduser("~/x/someone/cache"))
    monkeypatch.setenv("VMEX_API_TOKEN", "abc123")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "32")
    monkeypatch.setenv("JAX_COORDINATOR_ADDRESS", "nid001234:1234")
    monkeypatch.setenv("NPROC", "16")
    for name in ("SLURM_TOPOLOGY_ADDR", "CUDA_BASE_IMAGE", "JAX_TOOLBOX_REF", "NCCL_SOCKET_IFNAME"):
        monkeypatch.setenv(name, "skipped")
    env = "\n".join(doctor._environment_lines())
    assert "VMEX_API_TOKEN=<hidden>\n" in env + "\n" and "abc123" not in env
    assert "SLURM_CPUS_PER_TASK=32\n" in env and "skipped" not in env
    assert "JAX_COORDINATOR_ADDRESS=<host>:1234" in env and "NPROC=16  (set by VMEX)" in env
    text = doctor._tidy(env)
    assert "~/x/<user>/cache" in text and os.path.expanduser("~") not in text


def test_wsl2_gpu_reports_known_jaxlib_fixes(monkeypatch):
    real_version = doctor._package_version
    monkeypatch.setattr(doctor, "_is_wsl2", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_package_version",
        lambda name: "0.9.2" if name in ("jax", "jaxlib") else real_version(name),
    )
    monkeypatch.setattr(
        doctor,
        "_nvidia_smi",
        lambda: ("NVIDIA GeForce RTX 4090, 566.36", None),
    )
    monkeypatch.setattr(
        doctor,
        "_jax_info",
        lambda: ("gpu", ("cuda:0",), "passed on cuda:0 (0.100 s)", None),
    )
    report = doctor.collect_report()
    joined = "\n".join(report.warnings)
    assert report.wsl2
    assert report.nvidia_smi == "NVIDIA GeForce RTX 4090, 566.36"
    assert "0.10.1 or newer" in joined
    assert "PJRT" in joined
    assert "two-component Windows NVIDIA driver versions" in joined
    text = doctor.format_report(report)
    assert "WSL2:        yes" in text
    assert "nvidia-smi:  NVIDIA GeForce RTX 4090, 566.36" in text


def test_wsl2_detection_and_nvidia_smi_fallback(monkeypatch):
    monkeypatch.delenv("WSL_INTEROP", raising=False)
    monkeypatch.setattr(doctor.platform, "release", lambda: "6.6.0-linux")
    monkeypatch.setattr(doctor.platform, "version", lambda: "plain Linux")
    assert not doctor._is_wsl2()
    monkeypatch.setattr(
        doctor.platform, "release", lambda: "6.6.87.2-microsoft-standard-WSL2"
    )
    assert doctor._is_wsl2()

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(
            returncode=0,
            stdout="NVIDIA RTX A6000, 572.61\n",
            stderr="",
        ),
    )
    summary, error = doctor._nvidia_smi()
    assert summary == "NVIDIA RTX A6000, 572.61"
    assert error is None

    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor.os.path, "isfile", lambda path: False)
    summary, error = doctor._nvidia_smi()
    assert summary is None and "not found" in error


def test_nvidia_smi_failure_is_actionable(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(
            returncode=9,
            stdout="",
            stderr="driver unavailable",
        ),
    )
    summary, error = doctor._nvidia_smi()
    assert summary is None
    assert error == "nvidia-smi failed: driver unavailable"


def test_nvidia_smi_uses_the_standard_wsl_fallback(monkeypatch):
    observed = {}
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor.os.path, "isfile", lambda path: True)

    def run(args, **kwargs):
        observed["args"] = args
        return types.SimpleNamespace(
            returncode=0,
            stdout="NVIDIA RTX 4090, 566.36\n",
            stderr="",
        )

    monkeypatch.setattr(doctor.subprocess, "run", run)
    summary, error = doctor._nvidia_smi()
    assert observed["args"][0] == "/usr/lib/wsl/lib/nvidia-smi"
    assert summary == "NVIDIA RTX 4090, 566.36"
    assert error is None


def test_jax_probe_covers_empty_bad_and_legacy_device_paths(monkeypatch):
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_devices", lambda: ())
    backend, devices, probe, error = doctor._jax_info()
    assert backend is None and devices == () and probe is None
    assert error == "JAX returned no devices"

    class FakeResult:
        def __init__(self, value):
            self.value = value

        def block_until_ready(self):
            return self

        def __float__(self):
            return float(self.value)

        def device(self):
            return "cuda:0"

    monkeypatch.setattr(jax, "local_devices", lambda: ("cuda:0",))
    monkeypatch.setattr(jax, "device_put", lambda values, device: values)
    monkeypatch.setattr(jax, "device_get", lambda result: result)
    monkeypatch.setattr(jax, "jit", lambda function: lambda values: FakeResult(14.0))
    backend, devices, probe, error = doctor._jax_info()
    assert backend == "gpu" and devices == ("cuda:0",)
    assert probe.startswith("passed on cuda:0") and error is None

    monkeypatch.setattr(jax, "jit", lambda function: lambda values: FakeResult(13.0))
    backend, devices, probe, error = doctor._jax_info()
    assert backend is None and devices == () and probe is None
    assert error == "JIT device probe returned 13.0, expected 14.0"


def test_wsl2_visible_gpu_but_cpu_jax_warns(monkeypatch):
    monkeypatch.setattr(doctor, "_is_wsl2", lambda: True)
    monkeypatch.setattr(doctor, "_nvidia_smi", lambda: ("NVIDIA RTX, 580.1", None))
    monkeypatch.setattr(
        doctor,
        "_jax_info",
        lambda: ("cpu", ("TFRT_CPU_0",), "passed on TFRT_CPU_0 (0.010 s)", None),
    )
    report = doctor.collect_report()
    assert any("JAX selected the cpu backend" in item for item in report.warnings)


def test_current_wsl2_gpu_does_not_warn_about_fixed_jaxlib(monkeypatch):
    real_version = doctor._package_version
    monkeypatch.setattr(doctor, "_is_wsl2", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_package_version",
        lambda name: "0.10.1" if name in ("jax", "jaxlib") else real_version(name),
    )
    monkeypatch.setattr(doctor, "_nvidia_smi", lambda: (None, "driver query failed"))
    monkeypatch.setattr(
        doctor,
        "_jax_info",
        lambda: ("gpu", ("cuda:0",), "passed on cuda:0 (0.100 s)", None),
    )
    report = doctor.collect_report()
    joined = "\n".join(report.warnings)
    assert "0.10.1 or newer" not in joined
    assert "driver query failed" in joined


def test_compilation_cache_line_reports_each_cache_state(monkeypatch, tmp_path):
    """The cache line distinguishes disabled, not-yet-created, and in-use.

    A cache sitting at its bound is the visible symptom of eviction churn, so
    the line must name the bound and flag it, and it must never raise when the
    directory is absent or the feature is switched off.
    """
    from vmex import _compat

    monkeypatch.setattr(_compat, "_default_compilation_cache_dir", lambda: "")
    assert doctor._compilation_cache_line().endswith("disabled")

    missing = tmp_path / "absent"
    monkeypatch.setattr(_compat, "_default_compilation_cache_dir", lambda: str(missing))
    assert "not yet created" in doctor._compilation_cache_line()

    monkeypatch.setattr(_compat, "_default_compilation_cache_dir", lambda: str(tmp_path))
    (tmp_path / "entry.bin").write_bytes(b"x" * 4096)
    monkeypatch.setattr(_compat, "_default_cache_max_size", lambda _dir: 4096.0)
    line = doctor._compilation_cache_line()
    assert "GiB" in line and "at the bound" in line
    assert (doctor._gib(None), doctor._gib(2**29), doctor._gib(3 * 2**40), doctor._gib(14 * 2**50)) == (
        "?", "0.5 GiB", "3.0 TiB", "14.0 PiB")


def test_cpu_line_and_fallbacks(monkeypatch):
    """The CPU line names the XLA thread count; a missing /proc or user name never breaks the report."""
    monkeypatch.setattr("solvax.available_cpus", lambda: 32)
    monkeypatch.delenv("NPROC", raising=False)
    assert doctor._cpu_line().endswith("VMEX uses 32 (XLA threads 16, ensemble and finite-difference workers 32)")
    monkeypatch.setenv("NPROC", "8")
    monkeypatch.setattr(doctor, "open", lambda *a: (_ for _ in ()).throw(OSError()), raising=False)
    assert "XLA threads 8" in doctor._cpu_line()
    monkeypatch.setattr(doctor.getpass, "getuser", lambda: (_ for _ in ()).throw(KeyError()))
    assert doctor._tidy("x") == "x"


def test_device_failures_are_reported_not_raised(monkeypatch):
    """A failing solve, a backend without CPU and a broken VMEX import each become text."""
    import jax

    from vmex.core import solver

    monkeypatch.setattr(solver, "solve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory\nmore")))
    assert doctor._self_test_lines()[1].endswith("FAILED RuntimeError: no memory")
    devices = jax.local_devices
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_devices", lambda backend=None: devices() if backend is None else
                        (_ for _ in ()).throw(RuntimeError("no cpu")))
    assert doctor._local_devices() == devices()
    monkeypatch.setattr(doctor, "_device_lines", lambda: 1 / 0)
    assert "VMEX checks failed: ZeroDivisionError" in doctor.format_report(doctor.collect_report())


def test_device_report_warns_for_jax_011_gpu(monkeypatch):
    import jax

    from vmex import _compat

    gpu = types.SimpleNamespace(
        platform="gpu", device_kind="test GPU", memory_stats=lambda: {},
    )
    cpu = jax.local_devices(backend="cpu")[0]
    monkeypatch.setattr("solvax.available_memory", lambda device: 0)
    warning = f"WARNING: {_compat._jax_011_gpu_message()}"
    for version, devices, expected in (
        ("0.11.1", [cpu], False),
        ("0.11.1", [gpu, cpu], True),
        ("0.12.1", [gpu, cpu], False),
    ):
        monkeypatch.setattr(jax, "__version__", version)
        monkeypatch.setattr(doctor, "_local_devices", lambda: devices)
        assert (warning in doctor._device_lines()) is expected
