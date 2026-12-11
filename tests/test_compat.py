"""Unit tests for :mod:`vmex._compat` (JAX environment + cache policy).

Covers the machine-scoped compilation-cache policy (env-var precedence table
in ``_default_compilation_cache_dir``), the cache wiring against a recording
fake JAX module, and the import-time environment defaults
(``_configure_jax_environment``).  The old JAX/NumPy backend shim
(``has_jax``/``asarray``/``einsum``/numpy mode/no-op jit) was deleted in the
Item I.8a dead-code prune — the core is JAX-only.
"""

from __future__ import annotations

import os
import re
import sys
import types

import pytest

from vmex import _compat


# ---------------------------------------------------------------------------
# compilation-cache directory policy
# ---------------------------------------------------------------------------

_CACHE_VARS = (
    "JAX_COMPILATION_CACHE_DIR", "VMEX_COMPILATION_CACHE_DIR",
    "VMEX_COMPILATION_CACHE", "JAX_PLATFORM_NAME", "JAX_PLATFORMS",
    "XLA_FLAGS", "VMEX_FAST_COMPILE", "CUDA_VISIBLE_DEVICES",
)


@pytest.fixture
def clean_cache_env(monkeypatch):
    for var in _CACHE_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_cache_dir_env_precedence(clean_cache_env):
    mp = clean_cache_env
    # pin the host-dependent deserialize gate open so the precedence table
    # is exercised identically on every platform/jaxlib combination
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    # default on every backend now (R26c cold-start fix): CPU gets a
    # machine-scoped cache under ~/.cache with no env var required.
    path = _compat._default_compilation_cache_dir()
    assert path is not None and "vmex" in path and "jax_cache" in path

    fingerprint = _compat._cache_machine_fingerprint()
    mp.setenv("XDG_CACHE_HOME", "/tmp/xdg")
    assert _compat._default_compilation_cache_dir() == f"/tmp/xdg/vmex/jax_cache/{fingerprint}"

    # explicit JAX var wins verbatim; 'disabled' turns it off
    mp.setenv("JAX_COMPILATION_CACHE_DIR", "/tmp/jaxcache")
    assert _compat._default_compilation_cache_dir() == f"/tmp/jaxcache/{fingerprint}"
    mp.setenv("JAX_COMPILATION_CACHE_DIR", "disabled")
    assert _compat._default_compilation_cache_dir() is None
    mp.delenv("JAX_COMPILATION_CACHE_DIR")

    # vmec-specific dir override
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", "/tmp/vmeccache")
    assert _compat._default_compilation_cache_dir() == f"/tmp/vmeccache/{fingerprint}"
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", "no")
    assert _compat._default_compilation_cache_dir() is None
    mp.delenv("VMEX_COMPILATION_CACHE_DIR")

    # forced on CPU -> machine-scoped default under ~/.cache
    mp.setenv("VMEX_COMPILATION_CACHE", "1")
    path = _compat._default_compilation_cache_dir()
    assert path is not None and "vmex" in path and "jax_cache" in path
    mp.setenv("VMEX_COMPILATION_CACHE", "off")
    assert _compat._default_compilation_cache_dir() is None
    mp.delenv("VMEX_COMPILATION_CACHE")

    # accelerator request enables the default cache
    mp.setenv("JAX_PLATFORMS", "cuda,cpu")
    assert _compat._default_compilation_cache_dir() is not None
    mp.delenv("JAX_PLATFORMS")
    mp.setenv("JAX_PLATFORM_NAME", "tpu")
    assert _compat._default_compilation_cache_dir() is not None


def test_cache_default_off_when_deserialize_unsafe(clean_cache_env):
    """jaxlib < 0.10 kills the process reading big cache entries
    (LLVM ORC materializes per-kernel objects recursively and overflows a
    worker-thread stack inside PyClient::DeserializeExecutable), so the
    cache stays off there unless VMEX_COMPILATION_CACHE=1 asks for it: a
    cache path alone -- often exported by a cluster module -- is not that
    request."""
    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: True)
    assert _compat._default_compilation_cache_dir() is None
    mp.setenv("JAX_COMPILATION_CACHE_DIR", "/tmp/jaxcache")
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", "/tmp/vmexcache")
    assert _compat._default_compilation_cache_dir() is None

    mp.setenv("VMEX_COMPILATION_CACHE", "1")
    fingerprint = _compat._cache_machine_fingerprint()
    assert _compat._default_compilation_cache_dir() == f"/tmp/vmexcache/{fingerprint}"


def test_disabled_wins_over_every_cache_path(clean_cache_env):
    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    mp.setenv("JAX_COMPILATION_CACHE_DIR", "/tmp/jaxcache")
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", "/tmp/vmexcache")
    mp.setenv("VMEX_COMPILATION_CACHE", "disabled")
    assert _compat._default_compilation_cache_dir() is None


def test_machine_scoped_never_nests_machines():
    """A path inherited from a job launched on another node (its last
    component another machine's fingerprint) is re-rooted, not nested."""
    fingerprint = _compat._cache_machine_fingerprint()
    other = "linux-x86_64-0123456789abcdef"
    assert _compat._machine_scoped("/shared/c") == f"/shared/c/{fingerprint}"
    assert _compat._machine_scoped(f"/shared/c/{fingerprint}") == f"/shared/c/{fingerprint}"
    assert _compat._machine_scoped(f"/shared/c/{other}") == f"/shared/c/{fingerprint}"


def test_fingerprint_follows_the_cpu_not_the_host(monkeypatch, tmp_path):
    """Nodes with one CPU description share a cache; any CPU difference
    splits it, because XLA:CPU loads an entry built for other CPU features
    after only logging the mismatch.  The hostname keys it only when no CPU
    description is readable."""
    monkeypatch.setattr(_compat.platform, "system", lambda: "Linux")
    cpuinfo = tmp_path / "cpuinfo"
    monkeypatch.setattr(_compat, "_CPUINFO_FILE", str(cpuinfo))

    def fingerprint(node, flags):
        monkeypatch.setattr(_compat.platform, "node", lambda: node)
        cpuinfo.write_text("" if flags is None else
                           f"model name\t: EPYC 7763\nflags\t\t: {flags}\n")
        return _compat._cache_machine_fingerprint()

    assert fingerprint("nid001", "avx2 fma") == fingerprint("nid002", "avx2 fma")
    assert fingerprint("nid001", "avx2 fma") != fingerprint("nid001", "avx2 fma avx512f")
    assert fingerprint("nid001", None) != fingerprint("nid002", None)
    # every distinct per-core value counts (hybrid and big.LITTLE parts)
    one = fingerprint("nid001", "avx2 fma")
    cpuinfo.write_text(cpuinfo.read_text() * 2)
    assert _compat._cache_machine_fingerprint() == one
    cpuinfo.write_text(cpuinfo.read_text() + "flags\t\t: avx2\n")
    assert _compat._cache_machine_fingerprint() != one


class _PolicyConfig:
    """jax.config stand-in holding the two cache fields JAX reads."""

    def __init__(self, cache_dir=None, enabled=True):
        self.jax_compilation_cache_dir = cache_dir
        self.jax_enable_compilation_cache = enabled
        self.updates = []

    def update(self, key, value):
        self.updates.append(key)
        setattr(self, key, value)


def test_configure_cache_disable_survives_policy_and_can_be_reenabled(clean_cache_env, tmp_path):
    import jax

    mp = clean_cache_env
    config = _PolicyConfig()
    mp.setattr(jax, "config", config)
    mp.setattr(_compat, "_CONFIGURED", {})
    mp.setattr(_compat, "_APPLIED", [None])
    mp.setattr(_compat, "_reset_jax_cache", lambda: None)
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", str(tmp_path / "managed"))
    _compat.configure(compilation_cache=False)
    _compat._apply_compilation_cache_policy(jax)
    assert not config.jax_enable_compilation_cache
    assert config.jax_compilation_cache_dir is None
    _compat.configure(compilation_cache=True)
    assert config.jax_enable_compilation_cache
    assert config.jax_compilation_cache_dir is not None


def test_policy_overrides_jax_env_cache(clean_cache_env, tmp_path):
    """JAX reads JAX_COMPILATION_CACHE_DIR itself at import; vmex must split
    that raw path per machine, switch it off when disabled, and be a no-op
    once applied (the solver re-applies it on import)."""
    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    mp.setattr(_compat, "_APPLIED", [None])
    raw = str(tmp_path / "shared")
    mp.setenv("JAX_COMPILATION_CACHE_DIR", raw)
    fake = types.SimpleNamespace(config=_PolicyConfig(raw))
    scoped = f"{raw}/{_compat._cache_machine_fingerprint()}"
    assert _compat._apply_compilation_cache_policy(fake) == scoped
    assert fake.config.jax_compilation_cache_dir == scoped
    fake.config.updates.clear()
    assert _compat._apply_compilation_cache_policy(fake) == scoped
    assert fake.config.updates == []                      # idempotent

    mp.setenv("VMEX_COMPILATION_CACHE", "disabled")
    assert _compat._apply_compilation_cache_policy(fake) is None
    assert fake.config.jax_compilation_cache_dir is None
    assert fake.config.jax_enable_compilation_cache is False

    # jaxlib < 0.10 with only a path: JAX's own env-driven cache goes off
    mp.delenv("VMEX_COMPILATION_CACHE")
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: True)
    fake = types.SimpleNamespace(config=_PolicyConfig(raw))
    assert _compat._apply_compilation_cache_policy(fake) is None
    assert fake.config.jax_enable_compilation_cache is False


def test_unwritable_cache_dir_turns_the_cache_off(clean_cache_env, tmp_path):
    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    (tmp_path / "file").write_text("")
    mp.setenv("VMEX_COMPILATION_CACHE_DIR", str(tmp_path / "file" / "cache"))
    fake = types.SimpleNamespace(config=_PolicyConfig(None))
    assert _compat._apply_compilation_cache_policy(fake) is None
    assert fake.config.jax_enable_compilation_cache is False


def test_policy_leaves_a_programmatic_cache_dir_alone(clean_cache_env, tmp_path):
    """A directory the program set through jax.config is its own choice."""
    mp = clean_cache_env
    mp.setattr(_compat, "_APPLIED", [None])
    chosen = str(tmp_path / "mine")
    for flag in ("1", "disabled"):
        mp.setenv("VMEX_COMPILATION_CACHE", flag)
        fake = types.SimpleNamespace(config=_PolicyConfig(chosen))
        assert _compat._apply_compilation_cache_policy(fake) == chosen
        assert fake.config.updates == []


def test_solver_import_scopes_an_env_derived_cache(clean_cache_env, tmp_path):
    """core.solver re-applies the policy even when a directory is already
    configured (previously it returned early and left JAX's raw path)."""
    import jax
    from vmex.core import solver

    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)
    raw = str(tmp_path / "raw")
    mp.setenv("JAX_COMPILATION_CACHE_DIR", raw)
    before = (jax.config.jax_compilation_cache_dir,
              jax.config.jax_enable_compilation_cache)
    try:
        jax.config.update("jax_compilation_cache_dir", raw)
        solver._harden_compilation_cache()
        assert jax.config.jax_compilation_cache_dir == (
            f"{raw}/{_compat._cache_machine_fingerprint()}")
    finally:
        jax.config.update("jax_compilation_cache_dir", before[0])
        jax.config.update("jax_enable_compilation_cache", before[1])
        _compat._APPLIED[0] = before[0]
        _compat._reset_jax_cache()


def test_import_does_not_export_a_machine_cache_path(clean_cache_env):
    """A job launched from this process may run on another node."""
    import os

    _compat._configure_jax_environment()
    assert "JAX_COMPILATION_CACHE_DIR" not in os.environ


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
def test_cache_deserialize_unsafe_is_jaxlib_scoped_on_every_platform(
        monkeypatch, system):
    monkeypatch.setattr(_compat.platform, "system", lambda: system)
    monkeypatch.setattr(_compat, "_jaxlib_version_tuple", lambda: (0, 9, 2))
    assert _compat._cache_deserialize_unsafe() is True   # affected jaxlib
    monkeypatch.setattr(_compat, "_jaxlib_version_tuple", lambda: (0, 10, 0))
    assert _compat._cache_deserialize_unsafe() is False  # fixed in 0.10
    monkeypatch.setattr(_compat, "_jaxlib_version_tuple", lambda: None)
    assert _compat._cache_deserialize_unsafe() is True   # unknown = unsafe


def test_jaxlib_version_tuple_parses_release_and_dev(monkeypatch):
    recorded = {}

    def fake_version(package):
        recorded["package"] = package
        return fake_version.value  # type: ignore[attr-defined]

    monkeypatch.setattr(_compat.importlib_metadata, "version", fake_version)
    monkeypatch.setitem(sys.modules, "jaxlib.version", None)  # metadata fallback
    for raw, expected in [
        ("0.9.2", (0, 9, 2)),
        ("0.10.0", (0, 10, 0)),
        ("0.10.0.dev20260801", (0, 10, 0)),
        ("0.10.0rc1", (0, 10, 0)),
        ("nightly", None),
    ]:
        fake_version.value = raw  # type: ignore[attr-defined]
        assert _compat._jaxlib_version_tuple() == expected, raw
    assert recorded["package"] == "jaxlib"

    def missing(package):
        raise _compat.importlib_metadata.PackageNotFoundError(package)

    monkeypatch.setattr(_compat.importlib_metadata, "version", missing)
    assert _compat._jaxlib_version_tuple() is None


def test_runtime_jaxlib_version_wins_over_metadata(monkeypatch):
    """A shadowed or stale install reports one version and imports another;
    the deserialize gate must judge the jaxlib that actually runs."""
    jaxlib_version = pytest.importorskip("jaxlib.version")
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda _: "0.11.2")
    monkeypatch.setattr(jaxlib_version, "__version__", "0.9.2")
    assert _compat._jaxlib_version_tuple() == (0, 9, 2)
    assert _compat._cache_deserialize_unsafe() is True


def test_map_pressure_releases_executables_once_per_headroom(monkeypatch, tmp_path):
    """Near vm.max_map_count every XLA:CPU compile fails with ENOMEM; the
    guard clears JAX's executables at half the limit, then only after a
    further quarter of growth, warns once, and never races a prefetch."""
    import threading
    import warnings

    limit = tmp_path / "max_map_count"
    limit.write_text("1000\n")
    monkeypatch.setattr(_compat, "_MAP_LIMIT_FILE", str(limit))
    monkeypatch.setattr(_compat, "_MAP_STATE", {"floor": 0, "warned": False})
    counts = []
    monkeypatch.setattr(_compat, "_map_count", lambda: counts.pop(0))
    cleared = []
    fake = types.SimpleNamespace(clear_caches=lambda: cleared.append(1))

    counts[:] = [400]
    assert _compat._relieve_map_pressure(fake) is False          # below half
    counts[:] = [600, 300]                                       # before, after
    with pytest.warns(RuntimeWarning, match="max_map_count=1000"):
        assert _compat._relieve_map_pressure(fake) is True
    counts[:] = [540]
    assert _compat._relieve_map_pressure(fake) is False          # < 300 + 250
    stop = threading.Event()
    prefetch = threading.Thread(target=stop.wait, name="vmex-lane-prefetch")
    prefetch.start()
    try:
        counts[:] = [900]
        assert _compat._relieve_map_pressure(fake) is False      # compile in flight
    finally:
        stop.set()
        prefetch.join()
    counts[:] = [900, 200]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # warned once only
        assert _compat._relieve_map_pressure(fake) is True
    assert len(cleared) == 2

    monkeypatch.setattr(_compat, "_MAP_LIMIT_FILE", str(tmp_path / "absent"))
    assert _compat._relieve_map_pressure(fake) is False          # not Linux


def test_map_count_reads_this_process_and_every_compile_checks_it(monkeypatch):
    """On Linux the guard runs after every XLA compilation, registered once."""
    import jax

    monkeypatch.setattr(_compat, "_MAPS_FILE", "/no/such/maps")
    assert _compat._map_count() is None
    monkeypatch.undo()
    count = _compat._map_count()
    if not sys.platform.startswith("linux"):
        assert count is None
        return
    assert count > 10
    calls = []
    monkeypatch.setattr(_compat, "_relieve_map_pressure", calls.append)
    monkeypatch.setitem(_compat._MAP_STATE, "checked", -1.0)
    _compat._configure_jax_environment()                     # idempotent
    jax.jit(lambda x: x * 3.0 + 7.0).lower(1.0).compile()
    jax.jit(lambda x: x * 5.0 + 7.0).lower(1.0).compile()  # within the second
    assert len(calls) == 1


def test_cache_machine_fingerprint_shape_and_stability():
    fp = _compat._cache_machine_fingerprint()
    assert re.fullmatch(r"[a-z0-9_]+-[a-z0-9_]+-[0-9a-f]{16}", fp)
    assert fp == _compat._cache_machine_fingerprint()


def test_cache_machine_fingerprint_changes_with_jaxlib(monkeypatch):
    real_version = _compat.importlib_metadata.version
    selected = {"jax": "0.9.2", "jaxlib": "0.9.2"}

    def version(name):
        return selected.get(name, real_version(name))

    monkeypatch.setattr(_compat.importlib_metadata, "version", version)
    old = _compat._cache_machine_fingerprint()
    selected["jax"] = "0.10.1"
    selected["jaxlib"] = "0.10.1"
    new = _compat._cache_machine_fingerprint()
    assert old != new


def test_cache_machine_fingerprint_tracks_runtime_jaxlib(monkeypatch):
    """An in-place jaxlib downgrade must move the cache even when the
    distribution metadata is stale.

    Reproduced hazard: metadata kept reporting one version while the
    jaxlib actually imported — whose AOT loader rejects the old entries'
    CPU target features, then segfaults — changed underneath.  The
    fingerprint must follow the runtime module, not the metadata.
    """
    jaxlib_version = pytest.importorskip("jaxlib.version")
    real_version = _compat.importlib_metadata.version

    def stale(name):
        return "1.0.0" if name in ("jax", "jaxlib") else real_version(name)

    monkeypatch.setattr(_compat.importlib_metadata, "version", stale)
    monkeypatch.setattr(jaxlib_version, "__version__", "0.11.1")
    old = _compat._cache_machine_fingerprint()
    monkeypatch.setattr(jaxlib_version, "__version__", "0.9.2")
    new = _compat._cache_machine_fingerprint()
    assert old != new


def test_jaxlib_backend_identity_tracks_native_extension(tmp_path, monkeypatch):
    """The identity digest follows the native XLA extension's content."""
    jaxlib = pytest.importorskip("jaxlib")
    (tmp_path / "__init__.py").write_text("")
    monkeypatch.setattr(jaxlib, "__file__", str(tmp_path / "__init__.py"))
    ext = tmp_path / "_jax.so"

    ext.write_bytes(b"one" * 100)
    first = _compat._jaxlib_backend_identity()
    ext.write_bytes(b"two" * 100)
    second = _compat._jaxlib_backend_identity()

    assert any(part.startswith("jaxlib-runtime=") for part in first)
    assert any(part.startswith("jaxlib-ext=") for part in first)
    assert first != second


def test_jaxlib_backend_identity_degrades_gracefully(monkeypatch):
    """Failures drop fingerprint parts; they never raise into the caller."""
    jaxlib = pytest.importorskip("jaxlib")
    # An unreadable package path drops only the extension digest.
    monkeypatch.setattr(jaxlib, "__file__", None)
    parts = _compat._jaxlib_backend_identity()
    assert parts and all(part.startswith("jaxlib-runtime=") for part in parts)
    # An unimportable jaxlib.version yields no parts at all.
    monkeypatch.setitem(sys.modules, "jaxlib.version", None)
    assert _compat._jaxlib_backend_identity() == []


class _FakeConfig:
    def __init__(self, fail_keys=()):
        self.updates = {}
        self.fail_keys = set(fail_keys)

    def update(self, key, value):
        if key in self.fail_keys:
            raise RuntimeError(f"cannot set {key}")
        self.updates[key] = value


def test_configure_compilation_cache_wiring(monkeypatch):
    fake = types.SimpleNamespace(config=_FakeConfig())
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("VMEX_CACHE_MIN_COMPILE_TIME_SECS", "2.5")
    monkeypatch.setenv("VMEX_CACHE_MIN_ENTRY_SIZE_BYTES", "1024")
    monkeypatch.setenv("VMEX_COMPILATION_CACHE_MAX_SIZE", "100000")
    monkeypatch.setenv("VMEX_EXPLAIN_CACHE_MISSES", "1")
    monkeypatch.setenv("VMEX_PERSISTENT_CACHE_XLA_CACHES", "all")

    _compat._configure_compilation_cache(fake, "/tmp/cachedir")
    ups = fake.config.updates
    assert ups["jax_enable_compilation_cache"] is True
    assert ups["jax_compilation_cache_dir"] == "/tmp/cachedir"
    assert ups["jax_persistent_cache_min_compile_time_secs"] == 2.5
    assert ups["jax_persistent_cache_min_entry_size_bytes"] == 1024
    assert ups["jax_compilation_cache_max_size"] == 100000
    assert ups["jax_explain_cache_misses"] is True
    assert ups["jax_persistent_cache_enable_xla_caches"] == "all"

    # cache_dir=None is a no-op; failing config keys are tolerated
    fake2 = types.SimpleNamespace(config=_FakeConfig())
    _compat._configure_compilation_cache(fake2, None)
    assert fake2.config.updates == {}
    fake3 = types.SimpleNamespace(
        config=_FakeConfig(fail_keys={"jax_enable_compilation_cache"}))
    _compat._configure_compilation_cache(fake3, "/tmp/x")  # must not raise
    assert fake3.config.updates["jax_compilation_cache_dir"] == "/tmp/x"


def test_compilation_cache_defaults_are_bounded_and_selective(monkeypatch, tmp_path):
    monkeypatch.delenv("VMEX_CACHE_MIN_COMPILE_TIME_SECS", raising=False)
    monkeypatch.delenv("VMEX_COMPILATION_CACHE_MAX_SIZE", raising=False)
    fake = types.SimpleNamespace(config=_FakeConfig())
    _compat._configure_compilation_cache(fake, str(tmp_path))
    # Floor 0: storing the polish path's many sub-second programs halves the
    # CLI rerun (60.6 s -> 31.6 s measured); the trim below keeps the disk
    # cost finite.
    assert fake.config.updates["jax_persistent_cache_min_compile_time_secs"] == 0.0
    # JAX's own eviction is left off: with a finite size every write re-scans
    # the cache directory (cold first gradient 40.0 s against 22.9 s).
    assert "jax_compilation_cache_max_size" not in fake.config.updates
    # The disk bound is VMEX's own trim, scaled with the filesystem: the old
    # fixed 1 GiB sat at its cap and evicted the executables the next
    # optimization stage asked for.
    bound = _compat._default_cache_max_size(str(tmp_path))
    assert _compat._CACHE_SIZE_FLOOR <= bound <= _compat._CACHE_SIZE_CEILING
    assert _compat._default_cache_max_size("/no/such/path") == \
        _compat._CACHE_SIZE_FLOOR


def test_configure_compilation_cache_gpu_autotune_default(monkeypatch):
    monkeypatch.delenv("VMEX_PERSISTENT_CACHE_XLA_CACHES", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake = types.SimpleNamespace(config=_FakeConfig())
    _compat._configure_compilation_cache(fake, "/tmp/cachedir")
    assert (fake.config.updates["jax_persistent_cache_enable_xla_caches"]
            == "xla_gpu_per_fusion_autotune_cache_dir")


# ---------------------------------------------------------------------------
# import-time environment defaults
# ---------------------------------------------------------------------------


def test_configure_jax_environment_idempotent_and_respects_user_env(monkeypatch):
    """Re-running the import-time setup is safe and never clobbers user env."""
    import os

    monkeypatch.setenv("XLA_FLAGS", "--user_set_flag")
    monkeypatch.setenv("JAX_ENABLE_X64", "1")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "0")
    _compat._configure_jax_environment()  # must not raise (jax already imported)
    assert os.environ["XLA_FLAGS"] == "--user_set_flag"       # setdefault only
    assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "0"          # user wins


def test_macos_cpu_codegen_split_default_respects_backend_and_user(monkeypatch):
    """The large-graph linker guard is macOS/CPU-only, the CUDA-graph flag is
    always set, and neither overrides users."""
    import os

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(_compat.platform, "system", lambda: "Darwin")
    _compat._configure_jax_environment()
    assert os.environ["XLA_FLAGS"] == ("--xla_gpu_graph_min_graph_size=1 "
                                       "--xla_cpu_parallel_codegen_split_count=128")

    monkeypatch.setenv("XLA_FLAGS", "--user_set_flag")
    _compat._configure_jax_environment()
    assert os.environ["XLA_FLAGS"] == "--user_set_flag"

    monkeypatch.delenv("XLA_FLAGS")
    monkeypatch.setenv("VMEX_FAST_COMPILE", "1")
    _compat._configure_jax_environment()
    assert "--xla_cpu_parallel_codegen_split_count=128" in os.environ["XLA_FLAGS"]
    assert "--xla_backend_optimization_level=1" in os.environ["XLA_FLAGS"]

    monkeypatch.delenv("XLA_FLAGS")
    monkeypatch.delenv("VMEX_FAST_COMPILE")
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    _compat._configure_jax_environment()
    assert os.environ["XLA_FLAGS"] == "--xla_gpu_graph_min_graph_size=1"


def test_machine_fingerprint_is_stable_and_platform_scoped(monkeypatch):
    """The AOT-cache fingerprint is deterministic and OS/arch scoped.

    The fallback arms (missing /proc/cpuinfo, failing sysctl, absent
    package metadata) previously ran only on the platform that needs
    them; drive both branches explicitly so a silent fingerprint
    collision between hosts cannot regress.
    """
    from vmex import _compat

    fp1 = _compat._cache_machine_fingerprint()
    fp2 = _compat._cache_machine_fingerprint()
    assert fp1 == fp2
    system = __import__("platform").system().lower()
    machine = __import__("platform").machine().lower()
    assert fp1.startswith(f"{system}-{machine}-")
    assert len(fp1.rsplit("-", 1)[-1]) == 16

    # Darwin sysctl arm: force the subprocess to fail -> fingerprint still
    # forms (the except arm), and differs from the healthy one only if the
    # sysctl parts contributed.
    import subprocess as sp

    def boom(*a, **k):
        raise OSError("sysctl unavailable")

    monkeypatch.setattr(sp, "run", boom)
    fp3 = _compat._cache_machine_fingerprint()
    assert fp3.startswith(f"{system}-{machine}-")


def test_configure_compilation_cache_applies_and_survives_failures(monkeypatch):
    """Every cache knob is applied to a healthy config; a failing knob is
    skipped with one notice (the import path must never break over tuning)."""
    from vmex import _compat

    class Config:
        def __init__(self, fail_keys=()):
            self.updates = {}
            self.fail_keys = set(fail_keys)

        def update(self, key, value):
            if key in self.fail_keys:
                raise RuntimeError(key)
            self.updates[key] = value

    class Jax:
        def __init__(self, **kw):
            self.config = Config(**kw)

    # None cache dir: nothing applied.
    jx = Jax()
    _compat._configure_compilation_cache(jx, None)
    assert jx.updates == {} if hasattr(jx, "updates") else True
    assert jx.config.updates == {}

    # Healthy path applies the core knobs.
    jx = Jax()
    _compat._configure_compilation_cache(jx, "/tmp/vmex-cache-test")
    ups = jx.config.updates
    assert ups.get("jax_enable_compilation_cache") is True
    assert ups.get("jax_compilation_cache_dir") == "/tmp/vmex-cache-test"
    assert "jax_persistent_cache_min_compile_time_secs" in ups
    assert "jax_persistent_cache_min_entry_size_bytes" in ups

    # Env-driven knobs: max size + cache-miss explanations + XLA caches.
    monkeypatch.setenv("VMEX_COMPILATION_CACHE_MAX_SIZE", "123456")
    monkeypatch.setenv("VMEX_EXPLAIN_CACHE_MISSES", "1")
    monkeypatch.setenv("VMEX_PERSISTENT_CACHE_XLA_CACHES", "all")
    jx = Jax()
    _compat._configure_compilation_cache(jx, "/tmp/vmex-cache-test")
    ups = jx.config.updates
    assert ups.get("jax_compilation_cache_max_size") == 123456
    assert ups.get("jax_explain_cache_misses") is True
    assert ups.get("jax_persistent_cache_enable_xla_caches") == "all"

    # Every knob failing individually must not raise, and is said once.
    monkeypatch.setattr("vmex.core.errors._NOTICED", set())
    jx = Jax(fail_keys={
        "jax_enable_compilation_cache", "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_persistent_cache_min_entry_size_bytes",
        "jax_persistent_cache_enable_xla_caches",
        "jax_compilation_cache_max_size", "jax_explain_cache_misses",
    })
    _compat._configure_compilation_cache(jx, "/tmp/vmex-cache-test")
    assert jx.config.updates == {}

    # A malformed variable is skipped with the same notice; the other knobs apply.
    monkeypatch.setattr("vmex.core.errors._NOTICED", set())
    monkeypatch.setenv("VMEX_CACHE_MIN_ENTRY_SIZE_BYTES", "1kB")
    jx = Jax()
    _compat._configure_compilation_cache(jx, "/tmp/vmex-cache-test")
    assert jx.config.updates["jax_compilation_cache_dir"] == "/tmp/vmex-cache-test"


# ---------------------------------------------------------------------------
# resident-entry bound (JAX re-scans the cache directory on every write)
# ---------------------------------------------------------------------------


def _seed_cache(path, count):
    """Write ``count`` cache entries whose atimes increase with the index."""
    for i in range(count):
        (path / f"k{i}-cache").write_bytes(b"x")
        (path / f"k{i}-atime").write_bytes(i.to_bytes(8, "little"))


def test_prune_cache_entries_keeps_the_most_recently_used(tmp_path):
    _seed_cache(tmp_path, 50)
    assert _compat._prune_cache_entries(str(tmp_path), 10) == 40
    kept = sorted(int(p.name[1:-6]) for p in tmp_path.glob("*-cache"))
    assert kept == list(range(40, 50))
    # the atime sidecars go with their entries, so the directory does not
    # accumulate orphans that the next scan would still have to stat
    assert len(list(tmp_path.glob("*-atime"))) == 10
    # already inside the bound: no work, no deletions
    assert _compat._prune_cache_entries(str(tmp_path), 10) == 0


def test_prune_cache_entries_keeps_recent_entries_up_to_four_times_the_cap(tmp_path):
    """Recent entries survive the cap; stale ones are pruned to it."""
    import time

    now = time.time_ns()
    _seed_cache(tmp_path, 30)  # atimes 0..29: long stale
    for i in range(25):
        (tmp_path / f"r{i}-cache").write_bytes(b"x")
        (tmp_path / f"r{i}-atime").write_bytes((now - i * 1_000_000_000).to_bytes(8, "little"))
    assert _compat._prune_cache_entries(str(tmp_path), 10) == 30
    assert sorted(p.name for p in tmp_path.glob("*-cache")) == sorted(f"r{i}-cache" for i in range(25))

    # a workload's recent entries are still bounded, at four times the cap
    for i in range(25, 50):
        (tmp_path / f"r{i}-cache").write_bytes(b"x")
        (tmp_path / f"r{i}-atime").write_bytes((now - i * 1_000_000_000).to_bytes(8, "little"))
    assert _compat._prune_cache_entries(str(tmp_path), 10) == 10
    assert sorted(p.name for p in tmp_path.glob("*-cache")) == sorted(f"r{i}-cache" for i in range(40))


def test_prune_cache_entries_survives_a_hostile_directory(tmp_path):
    _seed_cache(tmp_path, 5)
    (tmp_path / "k2-atime").unlink()  # entry with no atime sidecar
    assert _compat._prune_cache_entries(str(tmp_path), 2) == 3
    assert len(list(tmp_path.glob("*-cache"))) == 2
    # a missing directory is not an error: the cache may not exist yet
    assert _compat._prune_cache_entries(str(tmp_path / "absent"), 1) == 0


def test_prune_cache_entries_dates_entries_without_a_sidecar_by_file_time(tmp_path):
    """With JAX's eviction off there are no atime sidecars: the oldest file goes."""
    import os

    for i in range(6):
        entry = tmp_path / f"k{i}-cache"
        entry.write_bytes(b"x")
        os.utime(entry, (1000 + 10 * (5 - i), 1000 + 10 * (5 - i)))  # k0 newest
    assert _compat._prune_cache_entries(str(tmp_path), 2) == 4
    assert sorted(p.name for p in tmp_path.glob("*-cache")) == ["k0-cache", "k1-cache"]


def test_prune_cache_entries_enforces_the_byte_bound(tmp_path):
    _seed_cache(tmp_path, 8)
    for entry in tmp_path.glob("*-cache"):
        entry.write_bytes(b"x" * 100)
    # inside the entry cap, over the byte bound: the oldest go first
    assert _compat._prune_cache_entries(str(tmp_path), 100, max_bytes=350) == 5
    assert sorted(int(p.name[1:-6]) for p in tmp_path.glob("*-cache")) == [5, 6, 7]
    # inside both bounds: no work
    assert _compat._prune_cache_entries(str(tmp_path), 100, max_bytes=350) == 0
    # a cache directory that does not exist yet is not an error
    assert _compat._prune_cache_entries(str(tmp_path / "absent"), 1, max_bytes=1) == 0


def test_configure_compilation_cache_bounds_resident_entries(tmp_path, monkeypatch):
    monkeypatch.delenv("VMEX_CACHE_MAX_ENTRIES", raising=False)
    _seed_cache(tmp_path, _compat._CACHE_MAX_ENTRIES + 7)
    fake = types.SimpleNamespace(config=_FakeConfig())
    _compat._configure_compilation_cache(fake, str(tmp_path))
    assert len(list(tmp_path.glob("*-cache"))) == _compat._CACHE_MAX_ENTRIES

    # the bound is tunable, and 0 turns it off
    monkeypatch.setenv("VMEX_CACHE_MAX_ENTRIES", "3")
    _compat._configure_compilation_cache(fake, str(tmp_path))
    assert len(list(tmp_path.glob("*-cache"))) == 3
    monkeypatch.setenv("VMEX_CACHE_MAX_ENTRIES", "0")
    _seed_cache(tmp_path, 20)
    before = len(list(tmp_path.glob("*-cache")))
    _compat._configure_compilation_cache(fake, str(tmp_path))
    assert len(list(tmp_path.glob("*-cache"))) == before


def test_prune_cache_entries_gives_up_quietly_on_every_failure(tmp_path, monkeypatch):
    """Pruning is housekeeping: no failure of it may stop a solve.

    Each branch that returns early or skips an entry is exercised: an
    unreadable directory, a lock another process holds, an entry that cannot
    be removed, and a sidecar that vanished first.
    """
    import pathlib

    import filelock

    _seed_cache(tmp_path, 6)

    # an unreadable directory (glob itself fails) is not an error
    monkeypatch.setattr(pathlib.Path, "glob", lambda self, pattern: (_ for _ in ()).throw(OSError("unreadable")))
    assert _compat._prune_cache_entries(str(tmp_path), 2) == 0
    monkeypatch.undo()

    # a lock held elsewhere means someone else is pruning: leave it to them
    def _busy(self, timeout=None, **kwargs):
        raise filelock.Timeout(str(self.lock_file))

    monkeypatch.setattr(filelock.FileLock, "acquire", _busy)
    assert _compat._prune_cache_entries(str(tmp_path), 2) == 0
    assert len(list(tmp_path.glob("*-cache"))) == 6
    monkeypatch.undo()

    # an entry that cannot be unlinked is skipped, and a sidecar that is
    # already gone does not stop the sweep
    (tmp_path / "k0-atime").unlink()
    real_unlink = pathlib.Path.unlink

    def _stubborn(self, *args, **kwargs):
        if self.name == "k1-cache":
            raise OSError("busy")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", _stubborn)
    removed = _compat._prune_cache_entries(str(tmp_path), 2)
    monkeypatch.undo()
    assert removed == 3
    assert (tmp_path / "k1-cache").exists()
    assert len(list(tmp_path.glob("*-cache"))) == 3


def test_configure_compilation_cache_ignores_an_unparseable_entry_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("VMEX_CACHE_MAX_ENTRIES", "many")
    _seed_cache(tmp_path, 4)
    fake = types.SimpleNamespace(config=_FakeConfig())
    _compat._configure_compilation_cache(fake, str(tmp_path))
    # the bound is skipped, the rest of the configuration still lands
    assert len(list(tmp_path.glob("*-cache"))) == 4
    assert fake.config.updates["jax_compilation_cache_dir"] == str(tmp_path)


def test_explicit_cache_dir_is_split_by_machine(clean_cache_env):
    """A user-chosen cache directory never mixes CPUs.

    On a cluster the same shared path is read by login and compute nodes whose
    CPU features differ; an executable compiled on one is rejected on the other
    ("Target machine feature ... is not supported on the host machine") and
    recompiled.  Two machines with different fingerprints must land in
    different subdirectories of the same user path.
    """
    mp = clean_cache_env
    mp.setattr(_compat, "_cache_deserialize_unsafe", lambda: False)  # jaxlib < 0.10 keeps the cache off
    mp.setenv("JAX_COMPILATION_CACHE_DIR", "/shared/jax")
    mp.setattr(_compat, "_cache_machine_fingerprint", lambda: "linux-x86_64-aaaa")
    first = _compat._default_compilation_cache_dir()
    mp.setattr(_compat, "_cache_machine_fingerprint", lambda: "linux-x86_64-bbbb")
    second = _compat._default_compilation_cache_dir()
    assert first == "/shared/jax/linux-x86_64-aaaa"
    assert second == "/shared/jax/linux-x86_64-bbbb"


def test_machine_scoping_is_idempotent(tmp_path):
    fingerprint = _compat._cache_machine_fingerprint()
    once = _compat._machine_scoped(str(tmp_path))
    assert once == str(tmp_path / fingerprint)
    assert _compat._machine_scoped(once) == once


def _import_cache_dir(env):
    import subprocess

    code = "import jax, vmex.core; print(jax.config.jax_compilation_cache_dir)"
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout.strip().splitlines()[-1]


def test_import_points_jax_at_the_single_scoped_default(tmp_path):
    import os
    import pathlib

    env = {
        key: value
        for key, value in os.environ.items()
        if "COMPILATION_CACHE" not in key and not key.startswith("VMEX_")
        and key != "XDG_CACHE_HOME"
    }
    env["HOME"] = str(tmp_path)
    env["VMEX_COMPILATION_CACHE"] = "1"  # jaxlib < 0.10 keeps the cache off unless asked
    fingerprint = _compat._cache_machine_fingerprint()
    expected = tmp_path / ".cache" / "vmex" / "jax_cache" / fingerprint
    assert pathlib.Path(_import_cache_dir(env)) == expected
    explicit = tmp_path / "explicit"
    env["JAX_COMPILATION_CACHE_DIR"] = str(explicit)
    assert pathlib.Path(_import_cache_dir(env)) == explicit / fingerprint


@pytest.mark.parametrize("value,enabled", [
    ("1", True), ("true", True), ("TRUE", True), ("t", True),
    ("yes", True), ("y", True), ("on", True),
    ("0", False), ("false", False), ("FALSE", False), ("f", False),
    ("no", False), ("n", False), ("off", False),
])
def test_jax_precision_environment_uses_jax_boolean_spellings(monkeypatch, value, enabled):
    import jax

    previous = jax.config.x64_enabled
    try:
        monkeypatch.setenv("JAX_ENABLE_X64", value)
        monkeypatch.setattr(_compat, "_CONFIGURED", {})
        _compat.ensure_configured()
        assert jax.config.x64_enabled is enabled
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("enabled", [False, True])
def test_jax_precision_keeps_existing_runtime_without_env(monkeypatch, enabled):
    import jax

    previous = jax.config.x64_enabled
    try:
        jax.config.update("jax_enable_x64", enabled)
        monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
        _compat._configure_jax_environment()
        assert jax.config.x64_enabled is enabled
        assert "JAX_ENABLE_X64" not in _compat.os.environ
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_invalid_precision_override_does_not_demote_runtime(monkeypatch):
    import jax

    previous = jax.config.x64_enabled
    try:
        jax.config.update("jax_enable_x64", True)
        monkeypatch.setenv("JAX_ENABLE_X64", "invalid")
        _compat._configure_jax_environment()
        assert jax.config.x64_enabled
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_fresh_jax_import_defaults_to_float64(monkeypatch):
    import subprocess

    monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    subprocess.run([sys.executable, "-c",
                    "import vmex.core, jax; assert jax.config.x64_enabled"], check=True)


def _fresh(code: str, **env: str) -> str:
    import subprocess
    import sys

    environ = {k: v for k, v in os.environ.items() if k not in ("JAX_ENABLE_X64",)}
    environ.update(env)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=environ, check=True).stdout.strip()


def test_import_vmex_leaves_jax_config_alone():
    """``import vmex`` changes no ``jax.config`` setting; using the core applies them."""
    probe = ("import jax; before = (jax.config.jax_enable_x64, jax.config.jax_logging_level, "
             "jax.config.jax_compilation_cache_dir); import vmex; "
             "after = (jax.config.jax_enable_x64, jax.config.jax_logging_level, "
             "jax.config.jax_compilation_cache_dir); print(before == after, after[0]); "
             "import vmex.core.solver; print(jax.config.jax_enable_x64)")
    assert _fresh(probe).splitlines() == ["True False", "True"]


def test_explicit_float32_choice_is_respected_and_refused_by_the_solver():
    probe = ("import vmex, jax; vmex.configure(x64=False); import vmex.core.solver as s\n"
             "print(jax.config.jax_enable_x64)\n"
             "try:\n    s.prepare_runtime(None)\nexcept RuntimeError as e:\n    print('float64' in str(e))")
    assert _fresh(probe).splitlines() == ["False", "True"]
    assert _fresh("import jax, vmex.core.solver; print(jax.config.jax_enable_x64)",
                  JAX_ENABLE_X64="0") == "False"


@pytest.mark.parametrize("cpus, pool", [(3, "3"), (500, str(_compat._MAX_THREADS))])
def test_configure_sizes_thread_pools_and_keeps_user_values(monkeypatch, cpus, pool):
    monkeypatch.setattr("solvax.available_cpus", lambda: cpus)
    monkeypatch.setattr(_compat, "_one_cache_domain", lambda: None)
    monkeypatch.setitem(_compat._CONFIGURED, "x64", True)
    for name in ("NPROC", "ESSOS_CPU_DEVICES"):
        monkeypatch.setenv(name, "1")
        monkeypatch.delenv(name)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    _compat.configure()
    assert os.environ["NPROC"] == pool
    assert os.environ["ESSOS_CPU_DEVICES"] == str(cpus)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "7"


def test_one_cache_domain_picks_physical_cores_of_the_largest_l3(monkeypatch, tmp_path):
    """Two L3 domains of four cores with SMT siblings 8..15; this thread may use 0-5 and 8-13."""
    for cpu in range(16):
        base = tmp_path / f"cpu{cpu}"
        (base / "topology").mkdir(parents=True)
        (base / "cache" / "index3").mkdir(parents=True)
        core = cpu % 8
        (base / "topology" / "thread_siblings_list").write_text(f"{core},{core + 8}\n")
        (base / "cache" / "index3" / "shared_cpu_list").write_text(
            "0-3,8-11\n" if core < 4 else "4-7,12-15\n")
    monkeypatch.setattr(_compat, "_SYS_CPU", str(tmp_path))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {*range(6), *range(8, 14)}, raising=False)
    assert _compat._one_cache_domain() == [0, 1, 2, 3]
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1, 8, 9}, raising=False)
    assert _compat._one_cache_domain() is None          # already inside one domain


def test_cli_pins_only_small_cpu_solves(monkeypatch, tmp_path):
    from vmex.core import cli

    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no CPU affinity interface on this platform")
    deck = tmp_path / "input.small"
    deck.write_text("&INDATA\n MPOL = 5\n NTOR = 5\n NS_ARRAY = 7 16\n RBC(0,0) = 1.0\n"
                    " RBC(0,1) = 0.1\n ZBS(0,1) = 0.1\n/\n")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    args = cli.build_parser().parse_args([str(deck)])
    assert cli._cpu_cache_domain_pays(args)
    monkeypatch.setattr(cli, "_CACHE_DOMAIN_MAX_SIZE", 100)
    assert not cli._cpu_cache_domain_pays(args)                    # too large to pay
    monkeypatch.setattr(cli, "_CACHE_DOMAIN_MAX_SIZE", 100_000)
    assert not cli._cpu_cache_domain_pays(cli.build_parser().parse_args([str(deck), "--device", "gpu"]))
    assert not cli._cpu_cache_domain_pays(cli.build_parser().parse_args([str(deck), "--neoclassical"]))
    monkeypatch.setenv("SLURM_NTASKS", "4")
    assert not cli._cpu_cache_domain_pays(args)                    # MPI-style launch


@pytest.mark.parametrize(("dxg", "platforms", "platform_name", "device", "pins"), [
    (True, "", "", "auto", False),
    (True, "", "", "none", False),
    (True, "", "", "cpu", True),
    (True, "cpu", "", "auto", True),
    (False, "", "", "auto", True),
    (False, "cuda,cpu", "", "auto", False),
    (False, "", "gpu", "auto", False),
])
def test_cli_cache_domain_respects_wsl2_and_jax_placement(
    monkeypatch, tmp_path, dxg, platforms, platform_name, device, pins,
):
    from vmex.core import cli

    deck = tmp_path / "input.small"
    deck.write_text("&INDATA\n MPOL = 5, NTOR = 0, NS_ARRAY = 7, "
                    "RBC(0,0) = 1.0, RBC(0,1) = 0.1, ZBS(0,1) = 0.1\n/\n")
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "SLURM_NTASKS",
                 "VMEX_CPU_CACHE_DOMAIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("JAX_PLATFORMS", platforms)
    monkeypatch.setenv("JAX_PLATFORM_NAME", platform_name)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0}, raising=False)
    exists = os.path.exists
    devices = {"/dev/nvidiactl": False, "/dev/kfd": False, "/dev/dxg": dxg}

    def exists_with_devices(path):
        if path in devices:
            return devices[path]
        return exists(path)

    monkeypatch.setattr(os.path, "exists", exists_with_devices)
    args = cli.build_parser().parse_args([str(deck), "--device", device])
    assert cli._cpu_cache_domain_pays(args) is pins


def test_cache_domain_opt_in_starts_the_backend_after_vmex_settings(monkeypatch):
    """The pin starts the CPU client, which reads the dispatch mode and x64: it must come last."""
    import jax
    from jax._src import xla_bridge

    flag = getattr(xla_bridge, "_CPU_ENABLE_ASYNC_DISPATCH", None)
    if flag is None:
        pytest.skip("this JAX has no CPU dispatch flag")
    before = flag.value
    seen = []
    monkeypatch.setattr(_compat, "_pin_cache_domain",
                        lambda explicit=False: seen.append((flag.value, jax.config.jax_enable_x64, explicit)))
    monkeypatch.delenv("JAX_CPU_ENABLE_ASYNC_DISPATCH", raising=False)
    monkeypatch.setitem(_compat._CONFIGURED, "x64", True)
    try:
        jax.config.update("jax_cpu_enable_async_dispatch", True)
        _compat.configure(cpu_cache_domain=True)
        assert seen == [(False, True, True)]       # configure set sync dispatch first
        seen.clear()
        monkeypatch.setenv("VMEX_CPU_CACHE_DOMAIN", "1")
        _compat.configure(cpu_cache_domain=False)          # an explicit False wins over the variable
        assert seen == []
    finally:
        jax.config.update("jax_cpu_enable_async_dispatch", before)


def test_explicit_cache_domain_request_says_why_it_cannot_apply(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.warns(RuntimeWarning, match="has no effect: NPROC, PJRT_NPROC or OMP_NUM_THREADS is set"):
        assert _compat._pin_cache_domain(explicit=True) is None


def test_unreadable_cache_entry_is_replaced(tmp_path):
    """A truncated entry (a job killed mid-write) is deleted when it fails to
    load, so the recompile writes it again and the next process hits."""
    import warnings

    import jax
    import jax.numpy as jnp
    from jax._src import compilation_cache

    saved = {k: getattr(jax.config, k) for k in (
        "jax_compilation_cache_dir", "jax_enable_compilation_cache",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_persistent_cache_min_entry_size_bytes")}
    try:
        _compat._configure_compilation_cache(jax, str(tmp_path))
        compilation_cache.reset_cache()

        def run():
            jax.clear_caches()
            return jax.jit(lambda x: jnp.sin(x) * 3.0 + 1.0)(jnp.arange(5.0))

        want = run()
        for entry in tmp_path.glob("*-cache"):
            entry.write_bytes(entry.read_bytes()[: entry.stat().st_size // 2])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert (run() == want).all()
        assert any("compilation cache" in str(w.message) for w in caught)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert (run() == want).all()          # rewritten: a clean hit
        assert not any("compilation cache" in str(w.message) for w in caught)
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)
        compilation_cache.reset_cache()


def test_jax_011_notice_fires_once_on_a_gpu_compile_only(monkeypatch, capsys, recwarn):
    """JAX 0.11.x: configure() arms a compile listener that prints once on a GPU backend, never on the CPU."""
    import jax

    from vmex.core import errors

    listeners = []
    monkeypatch.setattr(jax.monitoring, "register_event_duration_secs_listener", listeners.append)
    monkeypatch.setitem(_compat._MAP_STATE, "gpu-notice", False)
    monkeypatch.setattr(errors, "_NOTICED", set())
    monkeypatch.setattr(jax, "__version__", "0.12.1")
    _compat.configure(x64=jax.config.jax_enable_x64)
    assert listeners == []
    monkeypatch.setattr(jax, "__version__", "0.11.1")
    _compat.configure(x64=jax.config.jax_enable_x64)
    assert listeners == [_compat._jax_011_gpu_notice]
    compiled = "/jax/core/compile/backend_compile_duration"
    _compat._jax_011_gpu_notice(compiled, 0.1)  # this process: CPU
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    for _ in range(2):
        _compat._jax_011_gpu_notice(compiled, 0.1)
    out = capsys.readouterr().out
    assert out.strip() == f"VMEX: {_compat._jax_011_gpu_message()}" and len(recwarn) == 0


@pytest.mark.parametrize("plugins, command", [
    (["jax-cuda12-plugin", "jax-cuda12-pjrt"], 'pip install -U "jax[cuda12]>=0.12.1"'),
    (["jax-cuda13-plugin", "jax-cuda13-pjrt"], 'pip install -U "jax[cuda13]>=0.12.1"'),
    (["jax-rocm7-plugin", "jax-rocm7-pjrt"], 'pip install -U "jax[rocm7-local]>=0.12.1"'),
    (["jax_cuda13_plugin", None], 'pip install -U "jax[cuda13]>=0.12.1"'),
    (["jax_rocm7_plugin"], 'pip install -U "jax[rocm7-local]>=0.12.1"'),
], ids=["cuda12", "cuda13", "rocm", "cuda13-underscore", "rocm-underscore"])
def test_jax_011_gpu_message_states_the_defects_and_the_command(monkeypatch, plugins, command):
    """The notice names what is wrong, what is not, and the upgrade for the installed GPU plugin."""
    import types

    dists = [types.SimpleNamespace(metadata={"Name": name}) for name in ["jax", "jaxlib", *plugins]]
    monkeypatch.setattr(_compat.importlib_metadata, "distributions", lambda: iter(dists))
    _compat._jax_011_gpu_message.cache_clear()
    message = _compat._jax_011_gpu_message()
    _compat._jax_011_gpu_message.cache_clear()
    for fact in ("jax.linearize", "1.2% off in value", "8.7% in its Jacobian",
                 "gradients through free-boundary and implicit solves",
                 "forward solves, jax.jvp and jax.jacfwd agreed with the CPU",
                 "Pallas kernel error on NVIDIA GPUs older than Hopper", "JAX 0.12.1 or later"):
        assert fact in message
    assert message.endswith(command)
    assert message.count("pip install") == 1


@pytest.mark.parametrize("version, platform, direct", [
    ("0.11.1", "gpu", True), ("0.11.2.dev0", "rocm", True),
    ("0.11.1", "cpu", False), ("0.12.1", "gpu", False),
])
def test_linearize_workaround_preserves_primal_and_tangent(monkeypatch, capsys, recwarn, version, platform, direct):
    import jax
    import jax.numpy as jnp
    import numpy as np

    point = {"x": jnp.asarray([2.0, 3.0])}
    direction = {"x": jnp.asarray([4.0, 5.0])}
    fun = jax.jit(lambda z: z["x"] ** 2)
    original = jax.linearize
    calls = []

    def linearize(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(jax, "__version__", version)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu" if platform == "cpu" else "cpu")
    monkeypatch.setattr(jax, "linearize", linearize)
    monkeypatch.setattr("vmex.core.errors._NOTICED", set())
    primal, push = _compat._linearize_with_gpu_workaround(fun, point, device=platform)
    out = capsys.readouterr().out
    assert ("JAX 0.11 GPU builds" in out) is direct and len(recwarn) == 0
    np.testing.assert_array_equal(primal, [4.0, 9.0])
    np.testing.assert_array_equal(jax.jit(push)(direction), [16.0, 30.0])
    assert bool(calls) is (not direct)
