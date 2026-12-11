"""JAX environment defaults + persistent compilation-cache policy.

The old JAX/NumPy backend shim is gone (the core is JAX-only); the JAX backend uses the following helpers:

- :func:`_configure_jax_environment` (run at import, i.e. before
  ``vmex/__init__`` does ``import jax``): environment defaults that must
  be set before JAX/XLA initializes, float64 (``JAX_ENABLE_X64``, VMEC
  parity), synchronous CPU dispatch, quiet XLA/PjRt C++ logging, GPU
  demand allocation, the machine-scoped persistent compilation-cache
  directory, and the XLA:CPU compiler flags/guards;
- the compilation-cache policy helpers
  :func:`_default_compilation_cache_dir` / :func:`_cache_machine_fingerprint`
  / :func:`_configure_compilation_cache`, consumed by ``vmex/__init__``
  and re-applied by ``core.solver._harden_compilation_cache`` on every solve
  path (namespace-package shadowing guard).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import contextlib
import functools
import hashlib
import re
from importlib import metadata as importlib_metadata
import sys

import os
import platform

#: Environment variable names set before VMEX started, so ``vmex --doctor`` can mark its own.
_USER_ENVIRONMENT = frozenset(os.environ)


_SYS_CPU = "/sys/devices/system/cpu"
_MAX_THREADS = 16                    # past this, measured CPU time grows much faster than speed
_CACHE_FORMAT_VERSION = "4"
_CACHE_MAX_ENTRIES = 1024            # resident executables; see _prune_cache_entries
_CACHE_RECENT_SECONDS = 24 * 3600    # entries used this recently survive the cap, up to 4x it
_CACHE_SIZE_FLOOR = 2 << 30          # 2 GiB
_CACHE_SIZE_CEILING = 20 << 30       # 20 GiB
_CACHE_DISK_FRACTION = 0.10
_CACHE_ENTRY_SUFFIX = "-cache"       # jax._src.lru_cache naming
_CACHE_ATIME_SUFFIX = "-atime"
_CPUINFO_FILE = "/proc/cpuinfo"


def _default_cache_max_size(path: str | None = None) -> int:
    """Bytes of executables VMEX keeps in the persistent compilation cache.

    VMEX enforces the bound itself, once per process (:func:`_prune_cache_entries`),
    and leaves JAX's own eviction off.  JAX's bounded cache takes a
    directory-wide lock and re-scans the directory on every write, which made
    a cold first gradient on a bundled deck take 40.0 s instead of 22.9 s.

    The bound has to be large.  One free-boundary or single-stage executable
    is tens of megabytes and a single optimization walks a whole family of
    them, so a 1 GiB bound sits permanently at its cap and evicts the
    executables the next stage asks for -- every run pays a cold compile that
    the cache exists to avoid.  Scale with the filesystem that holds the
    cache and cap at a size any current workstation can spare.
    """
    try:
        import shutil

        free = shutil.disk_usage(path or os.path.expanduser("~")).free
    except Exception:  # unreadable path, exotic filesystem
        return _CACHE_SIZE_FLOOR
    scaled = int(_CACHE_DISK_FRACTION * float(free))
    return int(min(_CACHE_SIZE_CEILING, max(_CACHE_SIZE_FLOOR, scaled)))


def _prune_cache_entries(cache_dir: str, max_entries: int,
                         max_bytes: int | None = None) -> int:
    """Drop the least recently used cache entries above ``max_entries``.

    JAX's LRU cache re-scans the whole cache directory on every *write*: each
    ``put`` globs the directory, stats every entry and reads every atime
    sidecar, all under the directory-wide lock.  The cost is linear in the
    number of resident entries and, measured on an Apple M4, is 0.028 ms per
    entry -- 5.7 ms per write at 250 entries but 304 ms at 10880, the size a
    developer machine reaches in a few weeks.  With vmex's floor-0 policy (we
    store every program, which is worth it on reload) a cold QA solve writes
    ~170 entries, so a mature cache turned a 7.5 s solve into 31.3 s, 82% of
    it directory scans.  JAX's own bound is on bytes, and these entries are
    small, so it never fires.

    Bounding the entry count instead costs one scan per process rather than
    one per write.  A fixed bound alone evicts a large workload's own working
    set: the QI optimization example writes 1,342 executables, so a 1,024 cap
    dropped 318 of them at every import, and every returning run recompiled
    and rewrote the same 318.  Entries used within ``_CACHE_RECENT_SECONDS``
    are therefore kept up to four times ``max_entries``, and only older ones
    are trimmed to ``max_entries``.  Measured on a 36-thread Xeon: the QI
    example's warm run misses nothing (its compile 68.0 s -> 38.6 s); a cold
    seed-deck solve against 4,026 stale entries still sees the cache pruned to
    1,024 (10.2 s, against 9.7 s with the plain cap); and the worst case, 4,026
    recent entries, costs 17.9 s, where a fixed 4,096 cap costs 19.0 s on any
    mature cache (a write scans 99 ms at 4,026 entries against 26 ms at 1,024).

    ``max_bytes`` bounds the directory's size as well (``None``: no byte
    bound), dropping the oldest entries first.  JAX's own byte bound is off
    by default (see :func:`_default_cache_max_size`), so this is the only one.
    Entries JAX did not stamp with an atime sidecar, which is every entry
    when its eviction is off, are dated by their file times.
    Returns the number of entries removed.
    """
    try:
        import pathlib

        path = pathlib.Path(cache_dir)
        entries = list(path.glob(f"*{_CACHE_ENTRY_SUFFIX}"))
        sizes = {entry: entry.stat().st_size for entry in entries} if max_bytes else {}
        if len(entries) <= max_entries and sum(sizes.values()) <= (max_bytes or 0):
            return 0
    except Exception:  # missing directory, unreadable filesystem
        return 0

    lock = None
    try:
        import filelock

        lock = filelock.FileLock(path / ".lockfile")
        lock.acquire(timeout=5)
    except Exception:
        # No filelock, or another process holds it and is likely pruning too.
        return 0

    removed = 0
    try:
        def _atime(entry: "pathlib.Path") -> int:
            sidecar = entry.with_name(
                entry.name[: -len(_CACHE_ENTRY_SUFFIX)] + _CACHE_ATIME_SUFFIX
            )
            try:
                return int.from_bytes(sidecar.read_bytes(), "little")
            except Exception:
                pass
            try:
                stamp = entry.stat()
                return max(stamp.st_mtime_ns, stamp.st_atime_ns)
            except OSError:
                return 0

        import time

        atimes = {entry: _atime(entry) for entry in entries}
        ordered = sorted(entries, key=atimes.__getitem__, reverse=True)
        recent_cutoff = time.time_ns() - _CACHE_RECENT_SECONDS * 1_000_000_000
        recent = sum(1 for entry in ordered if atimes[entry] >= recent_cutoff)
        keep = max(max_entries, min(recent, 4 * max_entries))
        if max_bytes:
            held = 0
            for index, entry in enumerate(ordered[:keep]):
                held += sizes[entry]
                if held > max_bytes:
                    keep = index
                    break
        for entry in ordered[keep:]:
            sidecar = entry.with_name(
                entry.name[: -len(_CACHE_ENTRY_SUFFIX)] + _CACHE_ATIME_SUFFIX
            )
            try:
                entry.unlink()
                removed += 1
            except OSError:
                continue
            try:
                sidecar.unlink()
            except OSError:
                pass
    finally:
        try:
            lock.release()
        except Exception:
            pass
    return removed


def _env(name: str, default: str = "") -> str:
    """Read the environment variable ``VMEX_<name>``."""
    return os.environ.get(f"VMEX_{name}", default)


_CACHE_DESERIALIZE_SAFE_JAXLIB = (0, 10)


def _jaxlib_version_tuple() -> tuple[int, ...] | None:
    """Leading numeric components of the jaxlib Python will run, or None.

    The runtime ``jaxlib.version`` constant (pure Python, no native load)
    wins over distribution metadata: a stale or shadowed install can report
    one version while the interpreter imports another.
    """
    try:
        import jaxlib.version
        raw = jaxlib.version.__version__
    except Exception:
        try:
            raw = importlib_metadata.version("jaxlib")
        except Exception:
            return None
    parts: list[int] = []
    for token in raw.split(".")[:3]:
        digits = ""
        for char in token:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or None


def _cache_deserialize_unsafe() -> bool:
    """True when *reading* the persistent cache can kill this process.

    jaxlib < 0.10 dies inside ``PyClient::DeserializeExecutable`` when
    loading a cached XLA:CPU executable holding more than a few hundred
    kernels (SIGBUS/SIGILL on macOS, SIGSEGV on Linux): LLVM ORC
    materializes the per-kernel objects recursively on one fixed-size
    worker-thread stack (RTDyldObjectLinkingLayer::emit ->
    ExecutionSession::lookup -> dispatchOutstandingMUs -> emit -> ...),
    and every vmex solve/adjoint executable is large enough to overflow
    it deterministically on the first warm rerun.  Reproduced on jaxlib
    0.9.2 with a 300-kernel jit program on both platforms; the same
    program reloads cleanly on jaxlib 0.10.
    An unknown jaxlib version counts as unsafe: losing the cache costs a
    recompile, trusting it can cost the process.
    """
    version = _jaxlib_version_tuple()
    return version is None or version < _CACHE_DESERIALIZE_SAFE_JAXLIB


_EXT_DIGEST_CHUNK = 1 << 20


def _jaxlib_backend_identity() -> list[str]:
    """Fingerprint parts tied to the jaxlib build that will actually run.

    Distribution metadata can survive an in-place up/downgrade stale or
    broken, and that is exactly when reusing the old cache is most
    dangerous: XLA:CPU AOT entries record the target features the compiling
    backend chose (e.g. ``+prefer-no-gather``), and a different jaxlib's AOT
    loader rejects them or segfaults.  Record the version constant of the
    module Python will import, plus a bounded content digest (size, leading
    and trailing :data:`_EXT_DIGEST_CHUNK` bytes) of the native XLA
    extension, so any compiler/loader change lands in a fresh cache
    directory.  ``jaxlib.version`` is pure Python; nothing here loads the
    native extension.
    """
    parts: list[str] = []
    try:
        import jaxlib.version
        parts.append(f"jaxlib-runtime={jaxlib.version.__version__}")
    except Exception:
        return parts
    try:
        ext_dir = os.path.dirname(jaxlib.__file__ or "")
        digest = hashlib.sha256()
        for name in sorted(os.listdir(ext_dir)):
            if (name.split(".", 1)[0] in ("_jax", "xla_extension")
                    and name.endswith((".so", ".pyd", ".dylib"))):
                path = os.path.join(ext_dir, name)
                size = os.path.getsize(path)
                digest.update(f"{name}:{size}".encode())
                with open(path, "rb") as fh:
                    digest.update(fh.read(_EXT_DIGEST_CHUNK))
                    fh.seek(max(size - _EXT_DIGEST_CHUNK, _EXT_DIGEST_CHUNK))
                    digest.update(fh.read(_EXT_DIGEST_CHUNK))
        parts.append(f"jaxlib-ext={digest.hexdigest()[:16]}")
    except Exception:
        pass
    return parts


@functools.lru_cache(maxsize=None)
def _sysctl_cpu() -> tuple[str, ...]:
    """macOS CPU description, read once per process (four ``sysctl`` calls)."""
    out: list[str] = []
    try:
        import subprocess
        for key in ("machdep.cpu.brand_string", "machdep.cpu.features",
                    "hw.optional.arm.FEAT_SME", "hw.cpufamily"):
            run = subprocess.run(["sysctl", "-n", key], capture_output=True,
                                 text=True, timeout=2)
            if run.returncode == 0 and run.stdout.strip():
                out.append(f"{key}={run.stdout.strip()}")
    except Exception:
        pass
    return tuple(out)


def _cache_machine_fingerprint() -> str:
    """Return the per-machine subdirectory name of the compilation cache.

    Persistent-cache entries are native executables.  JAX's key and the
    serialized-executable key (:mod:`vmex.core.aot`) both hold the compile
    target (CPU name and features), so an entry built for another CPU is a
    miss; the directory keeps those apart on disk as well, keyed on OS,
    architecture, every distinct per-core CPU model, family, stepping,
    variant, revision and feature value (``/proc/cpuinfo``, or ``sysctl``
    on macOS), Python, and the jaxlib build
    (:func:`_jaxlib_backend_identity`).  Identical nodes of a cluster and
    successive containers on one machine share a directory, so a job on a
    new node reuses what an earlier job compiled; any CPU or compiler
    difference moves it.  Where no CPU description is readable the hostname
    stands in for it.
    """

    parts = [
        f"vmex-cache={_CACHE_FORMAT_VERSION}",
        platform.system(),
        platform.machine(),
        platform.processor(),
        f"python={sys.version_info.major}.{sys.version_info.minor}",
    ]
    for package in ("jax", "jaxlib"):
        try:
            parts.append(f"{package}={importlib_metadata.version(package)}")
        except Exception:
            pass
    parts.extend(_jaxlib_backend_identity())
    cpu: list[str] = []
    try:
        wanted = ("model name", "cpu family", "model", "stepping", "flags", "Features",
                  "CPU implementer", "CPU variant", "CPU part", "CPU revision")
        with open(_CPUINFO_FILE, encoding="utf-8", errors="ignore") as fh:
            cpu = sorted({f"{key}={value}" for key, _, value in
                          (map(str.strip, line.partition(":")) for line in fh)
                          if key in wanted})
    except OSError:
        pass
    if platform.system() == "Darwin":
        cpu.extend(_sysctl_cpu())
    parts.extend(cpu or [f"host={platform.node()}"])
    digest = hashlib.sha256("|".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:16]
    system = platform.system().lower() or "unknown"
    machine = platform.machine().lower() or "unknown"
    return f"{system}-{machine}-{digest}"


_FINGERPRINT_NAME = re.compile(r"[a-z0-9_]+-[a-z0-9_.]+-[0-9a-f]{16}")


def _machine_scoped(directory: str) -> str:
    """Return ``directory/<this machine's fingerprint>``.

    Idempotent, and never nests one machine inside another: a path whose
    last component is already a fingerprint -- this machine's, or another's
    inherited through the environment of a job launched from a different
    node -- is re-rooted at its parent.
    """
    import pathlib

    path = pathlib.Path(directory).expanduser()
    if _FINGERPRINT_NAME.fullmatch(path.name):
        path = path.parent
    return str(path / _cache_machine_fingerprint())


_OFF = ("disabled", "0", "false", "no", "off")
_ON = ("1", "true", "yes", "on", "enabled")


def _default_compilation_cache_dir() -> str | None:
    """Return this machine's persistent-cache directory, or None for no cache.

    Zero configuration gives ``$XDG_CACHE_HOME/vmex/jax_cache/<fingerprint>``
    (``~/.cache`` when ``XDG_CACHE_HOME`` is unset;
    :func:`_cache_machine_fingerprint`); a repeated run then reuses compiled
    kernels instead of recompiling (a solovev CLI rerun drops 4.3 s -> 1.2 s).
    In order of precedence:

    - ``VMEX_COMPILATION_CACHE=disabled`` (or ``0/false/no/off``, or
      ``VMEX_COMPILATION_CACHE_DIR=disabled``, or an empty/disabled
      ``JAX_COMPILATION_CACHE_DIR``) turns the cache off, whatever else is set;
    - a jaxlib whose deserializer can crash the process
      (:func:`_cache_deserialize_unsafe`) keeps it off unless
      ``VMEX_COMPILATION_CACHE=1`` asks for it -- a cache path alone, often
      set by a cluster module, is not that request;
    - ``VMEX_COMPILATION_CACHE_DIR``, then ``JAX_COMPILATION_CACHE_DIR``,
      replace the parent directory, still split per machine.
    """
    if _CONFIGURED.get("compilation_cache") is False:
        return None
    flag = _env("COMPILATION_CACHE").strip().lower()
    vmex_dir = _env("COMPILATION_CACHE_DIR").strip()
    jax_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if (flag in _OFF or vmex_dir.lower() in _OFF
            or (jax_dir is not None and jax_dir.strip().lower() in _OFF + ("",))):
        return None
    if flag not in _ON and _cache_deserialize_unsafe():
        return None
    import pathlib

    xdg = os.environ.get("XDG_CACHE_HOME", "").strip() or "~/.cache"
    parent = vmex_dir or (jax_dir or "").strip() or str(
        pathlib.Path(xdg, "vmex", "jax_cache").expanduser())
    return _machine_scoped(parent)


def _apply_compilation_cache_policy(jax_module: Any) -> str | None:
    """Make JAX's persistent cache match :func:`_default_compilation_cache_dir`.

    JAX reads ``JAX_COMPILATION_CACHE_DIR`` itself at import, so without
    this a raw shared path (or a cache the policy turned off) would stay
    live.  A directory the program itself set through ``jax.config`` (neither
    that variable's value nor one vmex applied) is the caller's choice and is
    left as it is.  Idempotent: a config already matching the policy is left
    alone.
    """
    cache_dir = _default_compilation_cache_dir()
    current = jax_module.config.jax_compilation_cache_dir
    enabled = jax_module.config.jax_enable_compilation_cache
    env_dir = (os.environ.get("JAX_COMPILATION_CACHE_DIR") or "").strip()
    if current and current not in (env_dir, cache_dir, _APPLIED[0]):
        return current
    if cache_dir is not None and (current != cache_dir or not enabled):
        try:
            os.makedirs(cache_dir, exist_ok=True)
            if not os.access(cache_dir, os.W_OK):
                raise PermissionError(f"{cache_dir} is not writable")
        except OSError as error:  # unwritable: no cache rather than JAX's raw path
            from .core.errors import notice_once

            notice_once("cache-dir", (
                f"VMEX could not create its compile cache in {cache_dir} ({type(error).__name__}: {error}); "
                "solves still run but compile again in each new process. Set VMEX_COMPILATION_CACHE_DIR to a "
                "writable directory, or VMEX_COMPILATION_CACHE=0 to turn the cache off"))
            cache_dir = None
        else:
            _configure_compilation_cache(jax_module, cache_dir)
            _reset_jax_cache()
    if cache_dir is None and (current or enabled):
        jax_module.config.update("jax_enable_compilation_cache", False)
        jax_module.config.update("jax_compilation_cache_dir", None)
        _reset_jax_cache()
    _APPLIED[0] = cache_dir
    return cache_dir


_APPLIED: list[str | None] = [None]   # the directory this module last set


def _reset_jax_cache() -> None:
    """Drop JAX's already-opened cache object so the new setting applies."""
    with contextlib.suppress(Exception):
        from jax._src import compilation_cache

        compilation_cache.reset_cache()


def _drop_unreadable_entries() -> None:
    """Delete a cache entry that fails to load, so the next compile rewrites it.

    JAX warns and recompiles on an unreadable entry (truncated by a job killed
    mid-write, say) but never replaces it, because its writer skips keys whose
    file exists: every later run on every node sharing the directory would
    miss again.  Wraps JAX's reader once per process.
    """
    from jax._src import compilation_cache

    read = getattr(compilation_cache, "get_executable_and_time", None)
    if read is None or getattr(read, "_vmex_drops_unreadable", False):
        return

    @functools.wraps(read)
    def get_executable_and_time(cache_key, *args, **kwargs):
        try:
            return read(cache_key, *args, **kwargs)
        except Exception:
            import jax
            directory = jax.config.jax_compilation_cache_dir
            if directory:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(directory, cache_key + _CACHE_ENTRY_SUFFIX))
            raise

    get_executable_and_time._vmex_drops_unreadable = True
    compilation_cache.get_executable_and_time = get_executable_and_time


def _configure_compilation_cache(jax_module: Any, cache_dir: str | None) -> None:
    """Apply vmex's persistent-cache defaults to an imported JAX module."""
    if cache_dir is None:
        return
    _drop_unreadable_entries()

    def setting(name: str, value: Callable[[], Any]) -> None:
        # ``value`` is evaluated here, so a malformed variable is reported like a refused key.
        try:
            jax_module.config.update(name, value())
        except Exception as error:
            _cache_notice(cache_dir, name, error)

    try:
        # Keep the directory small before anything writes to it: every write
        # re-scans it (see _prune_cache_entries).  0 disables the bound.
        max_entries = int(_env("CACHE_MAX_ENTRIES", str(_CACHE_MAX_ENTRIES)))
        if max_entries > 0:
            _prune_cache_entries(cache_dir, max_entries,
                                 _default_cache_max_size(cache_dir))
    except Exception as error:
        _cache_notice(cache_dir, "VMEX_CACHE_MAX_ENTRIES", error)
    setting("jax_enable_compilation_cache", lambda: True)
    setting("jax_compilation_cache_dir", lambda: cache_dir)
    # Store every compilation. The 1 s floor JAX defaults to left most of
    # the polishing path's programs unstored - hundreds of sub-second
    # compiles whose reload savings add up: the polished shaped-tokamak
    # CLI rerun measured 60.6 s at floor 1 versus 31.6 s at floor 0
    # (first runs 81.5 s versus 90.7 s, the write cost, paid once). Disk
    # stays bounded by the eviction cap configured below.
    setting("jax_persistent_cache_min_compile_time_secs",
            lambda: float(_env("CACHE_MIN_COMPILE_TIME_SECS", "0")))
    setting("jax_persistent_cache_min_entry_size_bytes",
            lambda: int(_env("CACHE_MIN_ENTRY_SIZE_BYTES", "-1")))
    xla_caches = _env("PERSISTENT_CACHE_XLA_CACHES").strip()
    if not xla_caches:
        platform_name = os.environ.get("JAX_PLATFORM_NAME", "").strip().lower()
        platforms = os.environ.get("JAX_PLATFORMS", "").strip().lower()
        visible_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
        gpu_requested = (
            platform_name in ("gpu", "cuda")
            or any(part.strip() in ("gpu", "cuda") for part in platforms.split(","))
            or visible_cuda not in ("", "-1", "none", "no")
        )
        xla_caches = "xla_gpu_per_fusion_autotune_cache_dir" if gpu_requested else "none"
    if xla_caches.lower() not in ("", "none", "0", "false", "no", "off"):
        setting("jax_persistent_cache_enable_xla_caches", lambda: xla_caches)
    # JAX's own eviction stays off (its default, -1): with it on, every
    # cache write scans the directory under a lock (first gradient of a
    # bundled deck, cold: 40.0 s against 22.9 s).  VMEX bounds the
    # directory itself in _prune_cache_entries.  Without eviction JAX
    # writes entries without its lock; a reader that meets a half-written
    # entry warns and recompiles, and every entry is a valid executable
    # for its key.  VMEX_COMPILATION_CACHE_MAX_SIZE=<bytes> turns JAX's
    # bounded cache back on.
    max_size = _env("COMPILATION_CACHE_MAX_SIZE")
    if max_size:
        setting("jax_compilation_cache_max_size", lambda: int(max_size))
    if _env("EXPLAIN_CACHE_MISSES").strip().lower() not in ("", "0", "false", "no"):
        setting("jax_explain_cache_misses", lambda: True)


def _cache_notice(cache_dir: str, what: str, error: BaseException) -> None:
    """Say once per process that part of the compile-cache setup was skipped, and why."""
    from .core.errors import notice_once

    notice_once("cache-setup", (
        f"VMEX could not apply {what} to its compile cache in {cache_dir} ({type(error).__name__}: {error}); "
        "solves still run but may compile more than needed. Fix or unset the VMEX_* cache variable it names, "
        "or set VMEX_COMPILATION_CACHE=0 to turn the cache off"))

_MAP_LIMIT_FILE = "/proc/sys/vm/max_map_count"
_MAPS_FILE = "/proc/self/maps"
_MAP_PRESSURE = 0.5     # release compiled executables above this share of the limit
_MAP_HEADROOM = 0.25    # ... and only after this much growth since the last release
_MAP_STATE: dict[str, Any] = {"floor": 0, "warned": False}


def _map_count() -> int | None:
    """Memory mappings of this process, or None where Linux /proc is absent."""
    with contextlib.suppress(OSError), open(_MAPS_FILE, "rb") as fh:
        return fh.read().count(b"\n")
    return None


def _relieve_map_pressure(jax_module: Any) -> bool:
    """Drop compiled executables before the process runs out of mappings.

    Every XLA:CPU kernel lives in its own JIT object with separate code,
    read-only and data mappings -- about three per kernel -- until its
    executable dies, and JAX keeps every executable it compiled.  A long
    free-boundary or optimization run reaches tens of thousands of mappings;
    at Linux's per-process ``vm.max_map_count`` (65530 by default on most
    clusters) every further ``mmap`` fails, so the next compile or load
    fails ("LLVM compilation error: Cannot allocate memory", "Failed to
    materialize symbols") or aborts the process.  Run after every XLA
    compilation or cache load (a JAX monitoring listener), this clears JAX's
    executable caches once the count passes half the limit, and again only
    after another quarter of growth, so a working set near the limit
    degrades to recompiling instead of thrashing.  Never while a vmex
    prefetch thread compiles.  Returns True when it released.
    """
    import threading

    try:
        with open(_MAP_LIMIT_FILE, encoding="ascii") as fh:
            limit = int(fh.read().strip())
    except (OSError, ValueError):
        return False
    count = _map_count()
    if (count is None or count < _MAP_PRESSURE * limit
            or count < _MAP_STATE["floor"] + _MAP_HEADROOM * limit):
        return False
    if any("prefetch" in t.name and t.is_alive() for t in threading.enumerate()):
        return False
    import gc

    jax_module.clear_caches()
    gc.collect()
    after = _map_count() or 0
    _MAP_STATE["floor"] = after
    if not _MAP_STATE["warned"]:
        _MAP_STATE["warned"] = True
        import warnings

        warnings.warn(
            f"vmex: this process held {count} memory mappings against the "
            f"kernel limit vm.max_map_count={limit}; compiled executables "
            f"were released ({after} mappings left) and will be recompiled "
            "when needed.  A larger limit (e.g. vm.max_map_count=1048576, "
            "set by an administrator) avoids the recompilation.",
            RuntimeWarning, stacklevel=2)
    return True


def _after_compile(event: str, *_: Any, **__: Any) -> None:
    """JAX monitoring listener: the mapping check, at most once a second."""
    import time

    now = time.monotonic()
    if (event == "/jax/core/compile/backend_compile_duration"
            and now - _MAP_STATE.get("checked", -1.0) >= 1.0):
        _MAP_STATE["checked"] = now
        _relieve_map_pressure(sys.modules["jax"])


@functools.lru_cache(maxsize=1)
def _jax_011_gpu_message() -> str:
    """The JAX 0.11 GPU notice, with the upgrade command for the installed GPU plugin."""
    names = {re.sub(r"[-_.]+", "-", name).lower() for name in
             (dist.metadata["Name"] for dist in importlib_metadata.distributions()) if name}
    if any(name.startswith("jax-rocm") for name in names):
        extra = "rocm7-local"
    else:
        extra = "cuda13" if "jax-cuda13-plugin" in names else "cuda12"
    return (
        "JAX 0.11 GPU builds can return wrong values and derivatives from jax.linearize "
        "(measured: NESTOR's free-boundary edge response 1.2% off in value and 8.7% in its "
        "Jacobian). This affects gradients through free-boundary and implicit solves; "
        "forward solves, jax.jvp and jax.jacfwd agreed with the CPU. JAX 0.11.1 also stops "
        "free-boundary gradients with a Pallas kernel error on NVIDIA GPUs older than Hopper. "
        f'JAX 0.12.1 or later fixes both: pip install -U "jax[{extra}]>=0.12.1"'
    )


def _jax_011_gpu(jax_module, device=None) -> bool:
    """Whether the selected device uses the affected JAX release series."""
    return (jax_module.__version__.startswith("0.11.")
            and (getattr(device, "platform", device) or jax_module.default_backend())
            in ("gpu", "cuda", "rocm"))


def _linearize_with_gpu_workaround(fun, point, *, device=None):
    """Evaluate the force and apply its JVP directly on affected GPU builds."""
    import jax

    if _jax_011_gpu(jax, device if device is not None else jax.config.jax_default_device):
        from .core.errors import notice_once

        notice_once("jax-0.11-gpu", _jax_011_gpu_message())
        return fun(point), lambda tangent: jax.jvp(fun, (point,), (tangent,))[1]
    return jax.linearize(fun, point)


def _jax_011_gpu_notice(event: str, *_: Any, **__: Any) -> None:
    """Warn once at the first compile on a JAX 0.11 GPU backend."""
    if event == "/jax/core/compile/backend_compile_duration" and _jax_011_gpu(sys.modules["jax"]):
        from .core.errors import notice_once

        notice_once("jax-0.11-gpu", _jax_011_gpu_message())


def _configure_jax_environment() -> None:
    """Set JAX/XLA environment defaults, then import + configure JAX.

    Runs once at ``vmex._compat`` import time, before
    ``vmex/__init__`` (or anything else in the package) imports JAX, so
    the env-var defaults reliably reach XLA backend initialization.  Every
    default uses ``setdefault``: an explicit user environment always wins.
    """
    try:
        # Suppress harmless informational C++ logs from XLA/PjRt.  Level
        # 0=INFO, 1=WARNING, 2=ERROR — default to ERROR-only so genuine errors
        # still surface.  JAX/jaxlib 0.9.1-0.9.2 can nevertheless print a
        # spurious PJRT warning on persistent-cache hits; the upstream fix is
        # in 0.10.0+, and the WSL driver-parser fix joins it in 0.10.1.  Do not
        # raise this to level 3 merely to hide the separate CUDA error stream.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("GLOG_minloglevel", "2")
        # JAX's default GPU allocator preallocates most device memory.  That
        # hurts vmex's exact-optimizer workload in practice: it prevents
        # concurrent profiling/worker processes from starting and can make the
        # accepted-point replay path much slower.  Default to demand allocation
        # unless the user already set JAX's allocator env var or explicitly
        # asks vmex to keep JAX's preallocation default.
        _vmec_gpu_prealloc = _env("GPU_PREALLOCATE").strip().lower()
        if (
            "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ
            and _vmec_gpu_prealloc not in ("1", "true", "yes", "on")
        ):
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

        # XLA:CPU compile-time flags.  The differentiable/optimization pipeline
        # is COMPILE-dominated (the fused adjoint VJP + GMRES graph dominates a
        # cold ``value_and_grad``); backend optimization level 1 plus disabling
        # expensive LLVM passes cuts compile wall-time ~1.3-2x at the cost of
        # slightly slower *warm* kernels.  Applied on CPU only (LLVM codegen),
        # never with fast-math (that would break float64 parity/determinism),
        # skipped if the user set XLA_FLAGS, and opt-in via
        # VMEX_FAST_COMPILE=1.  Pre-import environment hints cannot reliably
        # distinguish a normally discovered GPU installation, so VMEX must
        # not inject optional CPU tuning by default.  The macOS linker guard
        # below is a separate correctness default for large graphs.
        _fast_compile = _env("FAST_COMPILE", "0").strip().lower()
        _accel_req = os.environ.get("JAX_PLATFORM_NAME", "").strip().lower()
        _accel_reqs = os.environ.get("JAX_PLATFORMS", "").strip().lower()
        _cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        _on_accel = (
            any(a in f"{_accel_req} {_accel_reqs}" for a in ("cuda", "gpu", "tpu", "rocm"))
            or (_cuda_vis not in ("", "-1"))
        )
        if "XLA_FLAGS" not in os.environ:
            # A solver iteration is many small kernels, so on a GPU it is
            # launch-bound: let XLA capture every fused run into a CUDA graph,
            # not only runs of five or more kernels (8-11 % per iteration on
            # an RTX A4000, ns 16-101).  The CPU backend ignores GPU flags.
            _xla_flags = ["--xla_gpu_graph_min_graph_size=1"]
            if not _on_accel:
                # Large differentiated single-stage graphs can exhaust the small
                # macOS worker-thread stack while LLVM links its default 32 object
                # partitions.  Finer partitioning bounds linker recursion without
                # changing the executable's numerical operations.
                if platform.system() == "Darwin":
                    _xla_flags.append("--xla_cpu_parallel_codegen_split_count=128")
                if _fast_compile not in ("0", "false", "no", "off"):
                    _xla_flags.extend((
                        "--xla_backend_optimization_level=1",
                        "--xla_llvm_disable_expensive_passes=true",
                    ))
            os.environ["XLA_FLAGS"] = " ".join(_xla_flags)


        if os.path.exists(_MAP_LIMIT_FILE) and not _MAP_STATE.get("listening"):
            from jax import monitoring

            monitoring.register_event_duration_secs_listener(_after_compile)
            _MAP_STATE["listening"] = True
    except Exception:
        # Never block a vmex import over environment tuning (e.g. docs
        # builds with a mocked JAX): core.solver enforces the hard
        # requirements (x64, cache hardening) on every solve path anyway.
        pass


_configure_jax_environment()

# ``None`` until :func:`configure` runs; then the x64 choice it applied.
_CONFIGURED: dict[str, bool] = {}


def _cpu_ids(text: str) -> list[int]:
    """Parse a Linux CPU list such as ``16-23,80-87``."""
    out: list[int] = []
    for part in text.strip().split(","):
        low, _, high = part.partition("-")
        out.extend(range(int(low), int(high or low) + 1))
    return out


def _one_cache_domain() -> list[int] | None:
    """Physical cores of the largest L3 cache domain this thread may use.

    ``None`` unless the allowed CPUs span several L3 domains (Linux only).
    Iteration threads that hand work across L3 domains pay for every hand-off;
    see :func:`_pin_cache_domain` for when that is worth confining them.
    """
    allowed: set[int] = getattr(os, "sched_getaffinity", lambda _: set())(0)
    domains: dict[str, list[int]] = {}
    try:
        for cpu in sorted(allowed):
            base = f"{_SYS_CPU}/cpu{cpu}/"
            with open(base + "topology/thread_siblings_list") as fh:
                siblings = [c for c in _cpu_ids(fh.read()) if c in allowed]
            with open(base + "cache/index3/shared_cpu_list") as fh:
                if siblings[0] == cpu:          # one hardware thread per core
                    domains.setdefault(fh.read().strip(), []).append(cpu)
    except (OSError, ValueError, IndexError):
        return None
    best = max(domains.values(), key=len, default=[])
    return best[:_MAX_THREADS] if len(domains) > 1 and len(best) > 1 else None


#: The NPROC value VMEX itself exported (a user's own value is left alone).
_OWN_NPROC: str | None = None


def _pin_cache_domain(explicit: bool = False) -> int | None:
    """Start JAX's CPU threads on one L3 cache domain; return its core count.

    Iteration threads that hand work across L3 domains pay for every hand-off.
    The calling (main) thread is confined to the physical cores of the largest
    domain while the CPU backend starts its thread pool, which keeps that
    placement, and is then given its full mask back, so other libraries,
    child processes and :func:`solvax.available_cpus` see the whole
    allocation.  Does nothing when the user chose threads (``NPROC``,
    ``PJRT_NPROC``, ``OMP_NUM_THREADS``), off the main thread, after the JAX
    backend started, or when the CPUs already share one domain; an
    ``explicit`` request says which of these stopped it.
    """
    import threading
    import warnings

    reason = (
        "it runs off the main thread" if threading.current_thread() is not threading.main_thread()
        else "NPROC, PJRT_NPROC or OMP_NUM_THREADS is set"
        if (os.environ.get("NPROC", _OWN_NPROC) != _OWN_NPROC
            or any(os.environ.get(name) for name in ("PJRT_NPROC", "OMP_NUM_THREADS")))
        else "the JAX backend already started"
        if getattr(sys.modules.get("jax._src.xla_bridge"), "_backends", None) else None)
    if reason is None:
        _CONFIGURED["cache_domain_tried"] = True
        cores = _one_cache_domain()
        reason = None if cores else ("the allowed CPUs share one L3 cache domain, or the CPU "
                                     "topology is not readable (Linux only)")
    if reason is not None:
        if explicit:
            warnings.warn(f"VMEX_CPU_CACHE_DOMAIN / cpu_cache_domain=True has no effect: {reason}",
                          RuntimeWarning, stacklevel=3)
        return None
    full = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cores)
        os.environ["NPROC"] = str(len(cores))      # the pool's size, read at backend start
        import jax

        jax.devices("cpu")                      # the pool starts with this placement
    except (OSError, RuntimeError) as err:
        warnings.warn(f"VMEX could not place its threads on one L3 cache domain ({err}); "
                      "computing unpinned", RuntimeWarning, stacklevel=3)
        return None
    finally:
        os.sched_setaffinity(0, full)
        if _OWN_NPROC is not None:      # the pool is sized; children see VMEX's usual default
            os.environ["NPROC"] = _OWN_NPROC
    return len(cores)


def configure(*, x64: bool = True, compilation_cache: bool = True,
              cpu_async_dispatch: bool | None = None,
              logging_level: str | None = None,
              cpu_cache_domain: bool | None = None) -> None:
    """Apply VMEX's JAX settings to this process, explicitly.

    ``import vmex`` leaves ``jax.config`` alone.  The settings below are
    applied here, by the ``vmex`` command, and on first use of
    :mod:`vmex.core` or :mod:`vmex.mirror` when this was not called before.

    - thread and device defaults: see :doc:`/howto/parallel-ensembles`.
    - ``x64``: float64 (``jax_enable_x64``).  The solver needs it, and
      :func:`require_x64` refuses to solve without it.
    - ``compilation_cache``: the machine-scoped persistent XLA cache
      (``VMEX_COMPILATION_CACHE`` and friends). ``False`` stays off on later
      solves; a directly configured JAX cache directory remains caller-owned.
    - ``cpu_async_dispatch``: CPU dispatch mode.  The default is synchronous
      (``JAX_CPU_ENABLE_ASYNC_DISPATCH`` overrides), so memory is reclaimed
      at the host callbacks of exact-Jacobian optimizations.  It takes effect
      only before JAX first runs a computation.
    - ``cpu_cache_domain``: on Linux, run JAX's CPU threads on the physical
      cores of one L3 cache domain (see :func:`_pin_cache_domain`).  Off by
      default; ``VMEX_CPU_CACHE_DOMAIN=1`` turns it on at this call or, without
      one, at the first solve.  The ``vmex`` command chooses it for small and
      medium CPU solves, never when a GPU may take the solve (a CPU-only run
      on a GPU node needs ``JAX_PLATFORMS=cpu`` or ``--device cpu``).  Applied
      last, so the CPU backend starts with the settings above; it has no
      effect once JAX has run a computation.
    - ``logging_level``: ``jax_logging_level``, default ``ERROR``
      (``VMEX_JAX_LOGGING_LEVEL`` or ``JAX_LOGGING_LEVEL`` overrides;
      ``INHERIT`` leaves it).
    """
    global _OWN_NPROC
    from solvax import available_cpus

    # Neither pool sees a quota or a scheduler allocation, and idle pools spin.
    # NPROC is read when the JAX backend starts, OPENBLAS_NUM_THREADS when SciPy
    # loads BLAS: values already set, or set too late to apply, stay the user's.
    cpus = available_cpus()
    if "NPROC" not in os.environ:
        os.environ["NPROC"] = _OWN_NPROC = str(min(cpus, _MAX_THREADS))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(cpus, _MAX_THREADS)))
    os.environ.setdefault("ESSOS_CPU_DEVICES", str(cpus))
    import jax

    jax.config.update("jax_enable_x64", bool(x64))
    if cpu_async_dispatch is None:
        cpu_async_dispatch = os.environ.get("JAX_CPU_ENABLE_ASYNC_DISPATCH", "false").strip().lower() \
            not in ("0", "false", "no", "off")
    try:
        jax.config.update("jax_cpu_enable_async_dispatch", bool(cpu_async_dispatch))
    except Exception:  # pragma: no cover - option absent in this jaxlib
        pass
    level = logging_level or os.environ.get("VMEX_JAX_LOGGING_LEVEL") or os.environ.get(
        "JAX_LOGGING_LEVEL", "ERROR")
    if level.strip().upper() not in ("", "INHERIT"):
        jax.config.update("jax_logging_level", level.strip().upper())
    _CONFIGURED["compilation_cache"] = bool(compilation_cache)
    _apply_compilation_cache_policy(jax)
    if jax.__version__.startswith("0.11.") and not _MAP_STATE.get("gpu-notice"):
        # Read at the first compile: asking for the backend here would start it.
        jax.monitoring.register_event_duration_secs_listener(_jax_011_gpu_notice)
        _MAP_STATE["gpu-notice"] = True
    _CONFIGURED["x64"] = bool(x64)
    if cpu_cache_domain or (cpu_cache_domain is None and _cache_domain_requested()):
        _pin_cache_domain(explicit=True)     # last: the CPU client starts with every setting above


def ensure_configured() -> None:
    """Apply :func:`configure` defaults once, unless the caller already chose.

    An explicit ``JAX_ENABLE_X64`` in the environment is respected.
    """
    if _CONFIGURED:
        return
    value = os.environ.get("JAX_ENABLE_X64", "").strip().lower()
    # Implicit at import: VMEX_CPU_CACHE_DOMAIN waits for the first solve (require_x64).
    configure(x64=value not in ("0", "false", "no", "off", "n", "f"), cpu_cache_domain=False)


def _cache_domain_requested() -> bool:
    return _env("CPU_CACHE_DOMAIN").lower() in ("1", "true", "yes", "on")


def require_x64() -> None:
    """Raise when JAX is not in float64: VMEX's solver is float64 only.

    Every solve starts here, so ``VMEX_CPU_CACHE_DOMAIN=1`` is applied here
    on the first solve (not at import) when no explicit :func:`configure`
    applied it before.
    """
    if _cache_domain_requested() and not _CONFIGURED.get("cache_domain_tried"):
        _pin_cache_domain(explicit=True)
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "VMEX solves in float64, but jax_enable_x64 is off. Call "
            "vmex.configure() (or jax.config.update('jax_enable_x64', True)) "
            "before solving.")


@functools.cache
def declared() -> tuple[str, dict[str, list[str]]]:
    """VMEX's version and requirements by extra (``""``: core) from the ``pyproject.toml`` of a checkout
    (editable or on ``PYTHONPATH``), else from the installed metadata, which a wheel builds from that file."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
    if os.path.exists(path):  # a test checks this reading against tomllib, whose import costs 7 ms
        with open(path, encoding="utf-8") as file:
            tables = dict(re.findall(r"^\[([\w.-]+)\]\n(.*?)(?=^\[|\Z)", file.read(), re.M | re.S))
        arrays = {table: dict((key, re.findall(r'^\s*"([^"]+)"', body, re.M)) for key, body in
                              re.findall(r"^([\w-]+) = \[(?:\n(.*?)^)?\]", tables.get(table, ""), re.M | re.S))
                  for table in ("project", "project.optional-dependencies")}
        if re.search(r'^name = "vmex"$', tables.get("project", ""), re.M):
            version = re.search(r'^version = "(.+)"$', tables["project"], re.M)[1]
            return version, {"": arrays["project"]["dependencies"], **arrays["project.optional-dependencies"]}
    try:
        meta = importlib_metadata.metadata("vmex")
    except importlib_metadata.PackageNotFoundError:
        return "0+unknown", {"": []}
    return meta["Version"], {"": meta.get_all("Requires-Dist") or [],
                             **dict.fromkeys(meta.get_all("Provides-Extra") or [], [])}


_REQUIREMENT = re.compile(r"\s*([\w.-]+)\s*(?:\[[^\]]*\])?([^;]*)(?:;(.*))?")
_CLAUSE = re.compile(r"""(\w+)\s*(<=|>=|==|!=|<|>)\s*['"]([^'"]*)['"]""")
_OPERATOR = {"<": "__lt__", "<=": "__le__", "==": "__eq__", "!=": "__ne__", ">=": "__ge__", ">": "__gt__"}


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def floors(*extras: str, python: str | None = None) -> dict[str, str]:
    """Lowest version (``>=``) of each requirement of the core and ``extras`` on this (or ``python``'s) Python.

    Markers must be ``and``-joined ``name op 'value'`` clauses on the names below; anything else raises
    rather than being guessed.  A test checks this against ``packaging``, which costs 30 ms to import.
    """
    from packaging.version import Version

    def holds(marker: str, extra: str) -> bool:
        env = {"python_version": python or "%d.%d" % sys.version_info[:2], "sys_platform": sys.platform, "extra": extra}
        clauses = _CLAUSE.findall(marker)
        if re.sub(r"\band\b", "", _CLAUSE.sub("", marker)).strip() or any(key not in env for key, _, _ in clauses):
            raise ValueError(f"unsupported marker in pyproject.toml: {marker}")
        for key, op, value in clauses:
            have, want = (Version(env[key]), Version(value)) if key == "python_version" else (env[key], value)
            if not getattr(have, _OPERATOR[op])(want):
                return False
        return True

    found: dict[str, str] = {}
    for extra, lines in declared()[1].items():
        for name, specifiers, marker in (_REQUIREMENT.fullmatch(line).groups() for line in lines if extra in ("", *extras)):
            if any(holds(marker or "", e) for e in (extra, *extras)):
                for low in re.findall(r">=\s*([\w.+!-]+)", specifiers):
                    found[_canonical(name)] = max(found.get(_canonical(name), low), low, key=Version)
    return found


def floor(name: str) -> str | None:
    """The lowest version of ``name`` that the core or any extra requires here; None when none applies."""
    return floors(*declared()[1]).get(_canonical(name))


def install_hint(name: str, feature: str) -> str:
    """What to install for ``feature``: the floor, the Python a marker requires, or the extra."""
    minimum = floor(name)
    if minimum is not None:
        return f'{feature} needs {name}>={minimum}; run: pip install "{name}>={minimum}"'
    for extra, lines in declared()[1].items():
        for found, _, marker in (_REQUIREMENT.fullmatch(line).groups() for line in lines):
            if _canonical(found) == _canonical(name):
                python = re.search(r"python_version\s*>=?\s*['\"]([\d.]+)", marker or "")
                if python:
                    return f"{feature} needs {name}, which requires Python {python[1]} or newer"
                return f'{feature} needs {name}; run: pip install "vmex[{extra}]"' if extra else \
                    f'{feature} needs {name}; run: pip install "{name}"'
    return f'{feature} needs {name}; run: pip install "{name}"'


class OptionalDependencyError(ImportError):
    """A feature dependency is missing or below its floor. The message names the install command."""


def _module_version(name: str) -> str | None:
    """``__version__`` ("" if unset) of the module that distribution ``name`` installs; None if not importable."""
    import importlib
    import importlib.util

    module = name.replace("-", "_")
    if module in sys.modules:
        if sys.modules[module] is None:
            return None
    elif importlib.util.find_spec(module) is None:
        return None
    return str(getattr(importlib.import_module(module), "__version__", ""))


def require_optional(name: str, feature: str) -> None:
    """Raise :class:`OptionalDependencyError` naming the fix if ``name`` is missing or below its floor.

    A package importable without distribution metadata (a source checkout on ``PYTHONPATH``) is
    judged by its ``__version__``, or accepted with a warning when it has none.
    """
    import warnings

    from packaging.version import Version

    minimum = floor(name)  # None: no floor applies
    try:
        found = importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        found = _module_version(name)
        if found is None:
            raise OptionalDependencyError(install_hint(name, feature)) from None
        if not found:
            warnings.warn(f"{feature} needs {name}; the importable {name} has no version to check",
                          RuntimeWarning, stacklevel=2)
            return
    if minimum is not None and Version(found) < Version(minimum):
        raise OptionalDependencyError(f'{feature} needs {name}>={minimum} (found {found}); '
                                      f'run: pip install -U "{name}>={minimum}"')
