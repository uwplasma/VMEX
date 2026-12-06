from __future__ import annotations

"""Pytest configuration.

Allows running tests directly from the repo without requiring an editable
install, silences XLA/absl C++ noise, and gates ``full``-marked tests behind
``RUN_FULL=1``.  Tests run jitted, as users do.
"""

import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import jax
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def _open_ci_compilation_cache(root: Path) -> None:
    """Give this pytest process a private copy of CI's restored XLA cache.

    ``tools/ci_compile_cache.py prepare`` validated ``root/seed`` for this
    CPU, Python and jaxlib. Each process (every xdist worker, or the one
    process of a serial lane) gets its own hard-linked copy, opened with
    eviction off: JAX then takes no cross-process lock and never rewrites a
    file, so workers cannot serialize on each other or read a half-written
    entry. ``collect`` merges the copies back after the run. Set only from
    the pytest process's own config, never the environment, so subprocess
    tests that ask for a cold cache still get one.
    """
    import importlib.metadata
    import shutil

    seed = root / "seed"
    jaxlib = tuple(int(p) for p in importlib.metadata.version("jaxlib").split(".")[:2])
    if not seed.is_dir() or jaxlib < (0, 10):  # < 0.10 crashes on large reloads
        return
    mine = root / f"proc-{os.environ.get('PYTEST_XDIST_WORKER', 'main')}"
    if not mine.exists():
        shutil.copytree(seed, mine, copy_function=os.link)
    for name, value in (("jax_compilation_cache_dir", str(mine)),
                        ("jax_compilation_cache_max_size", -1),
                        ("jax_persistent_cache_min_compile_time_secs", 0.0),
                        ("jax_persistent_cache_min_entry_size_bytes", -1),
                        ("jax_persistent_cache_enable_xla_caches", "none")):
        jax.config.update(name, value)


if os.environ.get("VMEX_CI_COMPILATION_CACHE"):  # pragma: no cover - CI only
    _open_ci_compilation_cache(Path(os.environ["VMEX_CI_COMPILATION_CACHE"]))


def pytest_addoption(parser):
    group = parser.getgroup("vmex integration")
    group.addoption(
        "--run-vmec2000",
        action="store_true",
        help="run live integration tests against a local VMEC2000 executable",
    )
    group.addoption(
        "--vmec2000-executable",
        default="",
        metavar="PATH",
        help="VMEC2000 executable for --run-vmec2000 (otherwise auto-discover)",
    )
    group.addoption(
        "--vmex-report",
        default="",
        metavar="PATH",
        help="write the 50 slowest tests and every skip with manifest metadata",
    )


def pytest_collection_modifyitems(config, items):
    run_full = os.environ.get("RUN_FULL", "") == "1"
    run_vmec2000 = bool(config.getoption("--run-vmec2000"))
    for item in items:
        if item.get_closest_marker("full") is not None and not run_full:
            item.add_marker(pytest.mark.skip(reason="Full tests disabled. Set RUN_FULL=1."))
        if item.get_closest_marker("vmec2000_live") is not None and not run_vmec2000:
            item.add_marker(pytest.mark.skip(reason="Live VMEC2000 integration disabled; use --run-vmec2000"))


def _manifest_metadata(nodeid: str) -> dict[str, str]:
    """Metadata inherited by a collected test from its module."""
    data = json.loads((_ROOT / "tests" / "manifest.json").read_text())
    path = nodeid.split("::", 1)[0]
    row = next(row for row in data["records"] if row[0] == path)
    record = dict(zip(data["fields"], row, strict=True))
    return {key: record[key] for key in ("owner", "primary", "duration", "device", "asset", "oracle")}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Write machine-readable durations and otherwise-silent skip reasons."""
    target = config.getoption("--vmex-report")
    if not target:
        return
    durations: dict[str, float] = {}
    for reports in terminalreporter.stats.values():
        for report in reports:
            nodeid = getattr(report, "nodeid", "")
            duration = getattr(report, "duration", None)
            if nodeid and duration is not None:
                durations[nodeid] = durations.get(nodeid, 0.0) + duration
    slowest = [
        {"nodeid": nodeid, "seconds": seconds, **_manifest_metadata(nodeid)}
        for nodeid, seconds in sorted(durations.items(), key=lambda item: item[1], reverse=True)[:50]
    ]
    skips = []
    for report in terminalreporter.stats.get("skipped", ()):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        skips.append({"nodeid": report.nodeid, "reason": reason, **_manifest_metadata(report.nodeid)})
    payload = {
        "schema": "vmex.test-report/1",
        "collected": len(durations),
        "exitstatus": int(exitstatus),
        "slowest": slowest,
        "skips": sorted(skips, key=lambda item: item["nodeid"]),
    }
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    terminalreporter.write_line(f"VMEX test report: {path} ({len(slowest)} timings, {len(skips)} skips)")


_REVISION: list[str] = []


def _revision() -> str:
    """``git describe`` plus a hash of the uncommitted changes, once per session."""
    if not _REVISION:
        import hashlib
        import subprocess

        def git(*args):
            return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True,
                                  text=True, timeout=10, check=True).stdout

        try:
            revision, diff = git("describe", "--always").strip(), git("diff", "HEAD")
            if diff:
                revision += "-" + hashlib.sha256(diff.encode()).hexdigest()[:12]
        except Exception:
            revision = "nogit"
        _REVISION.append(revision)
    return _REVISION[0]


def result_cache(name: str) -> Path:
    """Directory for solves a test module keeps between runs.

    Keyed on the code (revision and uncommitted changes), JAX, x64 and the
    default backend, so a GPU run never reads results a CPU run left.  The
    files are unpickled, so the parent must be this user's own directory: in
    a shared ``/tmp`` that someone else created (or a symlink), nothing is
    reused and an empty private directory is returned.
    """
    import tempfile

    key = (f"{name}-{_revision()}-jax{jax.__version__}-{jax.default_backend()}"
           f"-x64{int(jax.config.jax_enable_x64)}")
    root = Path(tempfile.gettempdir()) / f"vmex-tests-{os.getuid() if hasattr(os, 'getuid') else 0}"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or (hasattr(os, "getuid") and root.lstat().st_uid != os.getuid()):
        return Path(tempfile.mkdtemp())
    root.chmod(0o700)
    path = root / "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
    path.mkdir(mode=0o700, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Golden VMEC2000 parity fixtures (stdout, threed1, wout, timings for the
# benchmark decks).  Resolution order:
#   1. VMEX_GOLDEN_DIR environment variable (explicit override),
#   2. ~/vmex_notes/golden (local development snapshot),
#   3. ~/.cache/vmex/golden-v1 (downloaded once from the golden-v1 release).
# ---------------------------------------------------------------------------
_ASSET_MANIFEST = json.loads((_ROOT / "assets" / "manifest.json").read_text())
_GOLDEN_BUNDLE = next(bundle for bundle in _ASSET_MANIFEST["bundles"] if bundle["name"] == "golden-v1")
GOLDEN_URL = _GOLDEN_BUNDLE["url"]
GOLDEN_SHA256 = _GOLDEN_BUNDLE["sha256"]
GOLDEN_SIZE_BYTES = _GOLDEN_BUNDLE["size_bytes"]


def _download_golden(cache_root: Path) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    tarball = cache_root / "vmec-jax-golden-v1.tar.gz"
    if not tarball.exists():
        urllib.request.urlretrieve(GOLDEN_URL, tarball)  # noqa: S310 - fixed https URL
    if tarball.stat().st_size != GOLDEN_SIZE_BYTES:
        tarball.unlink()
        raise RuntimeError("golden bundle size mismatch")
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if digest != GOLDEN_SHA256:
        tarball.unlink()
        raise RuntimeError(f"golden bundle checksum mismatch: {digest}")
    outdir = cache_root / "golden"
    if not outdir.exists():
        with tarfile.open(tarball) as tf:
            tf.extractall(cache_root, filter="data")
    return outdir


def resolve_golden_dir() -> Path | None:
    env = os.environ.get("VMEX_GOLDEN_DIR")
    if env:
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    local = Path.home() / "vmex_notes" / "golden"
    if local.is_dir():
        return local
    try:
        return _download_golden(Path.home() / ".cache" / "vmex" / "golden-v1")
    except Exception:
        return None


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    path = resolve_golden_dir()
    if path is None:
        pytest.skip("golden VMEC2000 fixtures unavailable (offline?)")
    return path




# ---------------------------------------------------------------------------
# Shared helpers and equilibria (solved once per test process)
# ---------------------------------------------------------------------------


def run_cli(argv: list[str]) -> tuple[int, str]:
    """Run ``vmex.core.cli.main`` in-process; return ``(exit code, stdout)``."""
    import contextlib
    import io

    from vmex.core import cli

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        rc = cli.main(argv)
    return int(rc), buffer.getvalue()


@pytest.fixture(scope="session")
def vmec2000_executable(pytestconfig) -> Path:
    """The ``xvmec2000`` of ``--vmec2000-executable`` or ``PATH``."""
    import shutil

    configured = str(pytestconfig.getoption("--vmec2000-executable")).strip()
    for candidate in (configured, shutil.which("xvmec2000")):
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    pytest.fail("--run-vmec2000 requested but xvmec2000 was not found; pass "
                "--vmec2000-executable PATH")


def _solved(deck: str, **overrides):
    import dataclasses

    from vmex.core.input import VmecInput
    from vmex.core.optimize import solve_equilibrium

    inp = VmecInput.from_file(_ROOT / "examples" / "data" / deck)
    eq = solve_equilibrium(dataclasses.replace(inp, **overrides))
    assert eq.result.converged
    return eq


@pytest.fixture(scope="session")
def circular_tokamak_eq():
    """Zero-pressure circular tokamak: ballooning-stable, ``cvdrift = gbdrift``, far from omnigenous."""
    return _solved("input.circular_tokamak")


@pytest.fixture(scope="session")
def shaped_tokamak_eq():
    """Finite-beta shaped tokamak, one 13-surface stage."""
    import numpy as np

    return _solved("input.shaped_tokamak_pressure", ns_array=np.array([13]),
                   ftol_array=np.array([1e-12]), niter_array=np.array([2000]))
