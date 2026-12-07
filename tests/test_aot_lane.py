"""AotLane: serialized executables reload bit-identically and never block a call."""

import os
import subprocess
import sys
import textwrap
import warnings
from importlib.util import spec_from_file_location
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vmex.core import aot

_SCRIPT = textwrap.dedent("""
    import sys, jax, jax.numpy as jnp, numpy as np
    from pathlib import Path
    from vmex.core import aot
    from essos import shift
    jax.config.update("jax_num_cpu_devices", int(sys.argv[3]))
    aot._directory = lambda: Path(sys.argv[1]) / "aot"
    jax.config.update("jax_compilation_cache_dir", sys.argv[1] + "/xla")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    @jax.tree_util.register_pytree_node_class
    class Field:                 # computes in its unflatten, like an ESSOS field
        def __init__(self, y):
            self.y, self.scale = y, jnp.asarray(y).sum()
        def tree_flatten(self):
            return (self.y,), None
        @classmethod
        def tree_unflatten(cls, _, leaves):
            return cls(*leaves)
    def fn(x, f, *, k=2):
        # The solve is a LAPACK call, which a loaded executable must find bound.
        return jax.lax.fori_loop(0, 5, lambda i, c: jnp.linalg.solve(2 * jnp.eye(4), c) * k + shift(f.y), x)
    lane = aot.AotLane(fn, static_argnames=("k",))
    if sys.argv[2] == "build":   # the persistent cache already holds this program
        jax.jit(fn, static_argnames=("k",))(jnp.arange(4.0), Field(jnp.ones(4)), k=3)
        jax.clear_caches()
    if sys.argv[2] == "load":
        lane.jit = None          # a cached lane must not trace or lower
    x, y = jnp.arange(4.0), Field(jnp.ones(4))
    got = lane(x, y, k=3)
    np.testing.assert_array_equal(got, jax.jit(fn, static_argnames=("k",))(x, y, k=3)
                                  if sys.argv[2] != "load" else np.load(sys.argv[1] + "/want.npy"))
    np.save(sys.argv[1] + "/want.npy", got)
""")


@pytest.mark.parametrize("devices", [1, 4])
def test_executable_reloads_in_a_fresh_process(tmp_path, devices, monkeypatch):
    """Also when the build was served by the persistent cache (its blobs fail to run),
    on a backend with several devices, for a pytree that computes in its unflatten,
    and for a program whose first call in the process is a LAPACK kernel."""
    dependency = tmp_path / "dependency" / "essos"
    dependency.mkdir(parents=True)
    source = dependency / "__init__.py"
    source.write_text('__version__ = "1.0"\ndef shift(value): return value\n')
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        (str(dependency.parent), os.environ.get("PYTHONPATH", ""))))
    for mode in ("build", "load", "edit", "load"):
        if mode == "edit":  # editable dependency changes without a version bump
            source.write_text('__version__ = "1.0"\ndef shift(value): return value + 1\n')
        subprocess.run([sys.executable, "-B", "-c", _SCRIPT, str(tmp_path), mode, str(devices)],
                       check=True, capture_output=True)
    assert len(list((tmp_path / "aot").glob("*.aot"))) == 2
    original_spec = aot.find_spec
    hashes = []
    for present in (False, True):
        monkeypatch.setattr(aot, "_SOURCE_HASH", None)
        monkeypatch.setattr(aot, "find_spec", lambda name: (
            spec_from_file_location(name, source) if present else None
        ) if name == "essos" else original_spec(name))
        hashes.append(aot._source_hash())
    assert hashes[0] != hashes[1]  # optional dependency absent/present


def test_fallbacks_never_block_a_call(tmp_path, monkeypatch):
    monkeypatch.setattr(aot, "_directory", lambda: tmp_path / "aot")

    def fn(x, y):
        return x * 2 + y

    lane = aot.AotLane(fn)
    x, y = jnp.arange(4.0), jnp.ones(4)
    want = jax.jit(fn)(x, y)
    np.testing.assert_array_equal(jax.jit(lambda a: lane(a, y))(x), want)   # tracers
    assert not (tmp_path / "aot").exists()
    np.testing.assert_array_equal(lane(x, y), want)
    for f in (tmp_path / "aot").glob("*.aot"):
        f.write_bytes(b"corrupt")
    np.testing.assert_array_equal(aot.AotLane(fn)(x, y), want)              # corrupt entry
    entries = len(list((tmp_path / "aot").glob("*.aot")))
    with monkeypatch.context() as changed:
        changed.setattr(aot.jaxlib, "__version__", aot.jaxlib.__version__ + "-changed")
        np.testing.assert_array_equal(aot.AotLane(fn)(x, y), want)
    assert len(list((tmp_path / "aot").glob("*.aot"))) == entries + 1
    real = aot.xla_client.get_topology_for_devices

    class OtherCpu:                                   # same host, other CPU features
        def __init__(self, devices):
            self.real = real(devices)

        def __getattr__(self, name):                 # fingerprint, or serialize before JAX 0.10
            value = getattr(self.real, name)
            return lambda: value() + (1 if name == "fingerprint" else b"+avx512f")
    with monkeypatch.context() as other:
        other.setattr(aot, "xla_client", type("Client", (), {"get_topology_for_devices": OtherCpu}))
        np.testing.assert_array_equal(aot.AotLane(fn)(x, y), want)
        assert len(list((tmp_path / "aot").glob("*.aot"))) == entries + 2
        other.setattr(aot, "xla_client", None)
        assert aot.AotLane(fn).executable(x, y) is None             # target unreadable
    with monkeypatch.context() as unknown:
        unknown.setattr(aot, "_SOURCE_HASH", None)

        def no_spec(_name):
            raise ValueError("dependency has no import spec")

        unknown.setattr(aot, "find_spec", no_spec)
        uncacheable = aot.AotLane(fn)
        assert uncacheable.executable(x, y) is None
        np.testing.assert_array_equal(uncacheable(x, y), want)
    monkeypatch.setattr(aot, "_directory", lambda: None)                    # cache off
    np.testing.assert_array_equal(aot.AotLane(fn)(x, y), want)


def test_donating_lane_matches_jit_and_never_reuses_donated_inputs(tmp_path, monkeypatch):
    """Repeat calls, a rejected executable and a post-donation failure behave like the jit lane."""
    monkeypatch.setattr(aot, "_directory", lambda: tmp_path / "aot")

    def fn(c, y):
        return c * 2 + y

    lane = aot.AotLane(fn, donate_argnums=(0,))
    ref = jax.jit(fn, donate_argnums=(0,))
    y = jnp.ones(4)
    for _ in range(2):                              # build, then in-memory executable
        c, c_ref = jnp.arange(4.0), jnp.arange(4.0)
        np.testing.assert_array_equal(lane(c, y), ref(c_ref, y))
        assert c.is_deleted() == c_ref.is_deleted()
        assert not y.is_deleted()

    def rejecting(*_a):
        raise TypeError("argument drift")           # raised before any donation

    monkeypatch.setattr(lane, "executable", lambda *a, **k: rejecting)
    c = jnp.arange(4.0)
    np.testing.assert_array_equal(lane(c, y), ref(jnp.arange(4.0), y))     # fallback

    def failing_after_donation(c, _y):
        c.delete()
        raise RuntimeError("device failure")

    monkeypatch.setattr(lane, "executable", lambda *a, **k: failing_after_donation)
    with pytest.raises(RuntimeError, match="device failure"):
        lane(jnp.arange(4.0), y)


def test_target_device_follows_jit_placement():
    """Committed leaves fix the device, then a default-device context; two devices skip the cache."""
    cpu = jax.devices("cpu")[0]

    class Spread:                                   # committed to two devices
        committed, shape, dtype, weak_type = True, (2,), np.dtype("float64"), False

        def devices(self):
            return {"d0", "d1"}

    assert aot._device([Spread()]) is None
    assert aot._structure((jnp.ones(2), Spread()), {}) is None
    assert aot._device([jax.device_put(jnp.ones(2), cpu)]) == cpu
    with jax.default_device(cpu):
        assert aot._device([np.ones(2)]) == cpu


def test_results_of_a_loaded_executable_are_differentiable(tmp_path, monkeypatch):
    """A blob unpickled ``Layout.AUTO`` as a second object, which JAX's cotangent check rejects."""
    monkeypatch.setattr(aot, "_directory", lambda: tmp_path / "aot")

    def fn(x):
        return jnp.cos(x)

    x = jnp.arange(6.0).reshape(2, 3)
    aot.AotLane(fn)(x)  # builds and stores the blob
    loaded = aot.AotLane(fn)(x)  # a fresh lane loads it from disk
    np.testing.assert_array_equal(jax.grad(lambda z: jnp.sum(jnp.sin(z)))(loaded), jnp.cos(loaded))


def test_fallback_notices_never_abort_the_fallback(tmp_path, monkeypatch, capsys):
    """Each fallback finishes and is said once, even when RuntimeWarning is promoted to an error."""
    import pathlib

    from vmex import _compat
    from vmex.core import errors

    monkeypatch.setattr(errors, "_NOTICED", set())
    blocked = tmp_path / "file"
    blocked.write_text("")
    lane = aot.AotLane(lambda x: 2.0 * x)
    real_read = pathlib.Path.read_bytes
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aot.AotLane._store(blocked, blocked / "x.aot", object())  # write: read-only or full disk
        monkeypatch.setattr(aot, "_directory", lambda: tmp_path)
        monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: (_ for _ in ()).throw(ValueError("corrupt"))
                            if self.suffix == ".aot" else real_read(self))
        assert float(lane(jnp.float64(3.0))) == 6.0  # read: stale or corrupt entry
        monkeypatch.setattr(lane, "executable", lambda *a, **k: (lambda *b: (_ for _ in ()).throw(TypeError("drift"))))
        assert float(lane(jnp.float64(4.0))) == 8.0  # run: the compiled lane is rejected
        monkeypatch.setattr(_compat, "_default_compilation_cache_dir", lambda: str(blocked / "cache"))
        config = SimpleNamespace(jax_compilation_cache_dir=None, jax_enable_compilation_cache=False)
        _compat._apply_compilation_cache_policy(SimpleNamespace(config=config))  # creating the cache fails
    out = capsys.readouterr().out
    for text in ("could not write its compile cache in", "could not read its compile cache", "ValueError: corrupt",
                 "(TypeError: drift); the solve continues by compiling", "could not create its compile cache"):
        assert text in out, text


def test_cache_and_compiled_lane_failures_are_noticed_once(tmp_path, monkeypatch, capsys):
    """A cache that cannot be written, or a compiled lane that cannot run, is printed once as information; the result is unchanged."""
    import re
    from vmex.core import errors

    monkeypatch.setattr(errors, "_NOTICED", set())
    blocked = tmp_path / "file"
    blocked.write_text("")
    aot.AotLane._store(blocked, blocked / "x.aot", object())
    out = capsys.readouterr().out
    assert re.search(r"VMEX: .*could not write its compile cache in .*file \(.*VMEX_COMPILATION_CACHE_DIR", out)
    lane = aot.AotLane(lambda x: 2.0 * x)
    monkeypatch.setattr(lane, "executable", lambda *a, **k: (lambda *b: (_ for _ in ()).throw(TypeError("drift"))))
    assert float(lane(jnp.float64(3.0))) == 6.0
    out = capsys.readouterr().out
    assert re.search(r"VMEX: .*compiled solver lane \(TypeError: drift\); the solve continues by compiling", out)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # once per process
        assert float(lane(jnp.float64(4.0))) == 8.0
        aot.AotLane._store(blocked, blocked / "x.aot", object())
    assert capsys.readouterr().out == ""
