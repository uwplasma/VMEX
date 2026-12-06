"""Ahead-of-time lane executables that skip tracing and lowering on warm runs.

A warm persistent compilation cache still pays JAX tracing plus MLIR lowering
for every lane before it can even compute the cache key (about half of a warm
CLI call).  :func:`aot_lane` is ``jax.jit`` plus a second cache level: the
first call compiles through the ordinary jitted lane, serializes the
executable next to the persistent cache (``<cache>/aot``), and later
processes deserialize it directly, with no trace, lower or key hash.

Entries are keyed on the lane name, VMEX and solver dependency source hashes,
JAX/JAXlib and target compiler versions, the backend, the device's compile
target (CPU name and features, or GPU kind, as JAX's own key) and
call structure (pytree definition, leaf shapes,
dtypes, weak types, commitment, static arguments).  The lowering is the one
the jitted lane would build, so results are bit-identical.  Any miss, load
error or argument mismatch falls back to the jitted lane; tracers (calls
inside another transformation) and a disabled cache bypass it.  The
directory is kept to ``MAX_FILES`` executables, oldest first.
"""

from __future__ import annotations

import copyreg
import hashlib
import os
import pickle
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

import jax
import jaxlib
import numpy as np
from jax.experimental import serialize_executable as _se
from jax._src.lib import xla_client

from .errors import notice_compile_fallback, notice_once

_LANES: list = []               #: every AotLane, for :func:`release`
MAX_FILES = 64                  #: executables kept per cache directory
_SOURCE_HASH: str | None = None


def _compile(lower: Callable[[], Any]) -> Any:
    """Compile ``lower()`` fresh, without reading or writing the persistent cache.

    An executable served by that cache serializes into a blob which fails at
    execution (``call_kernel not found``) once loaded, after its donated
    inputs are already consumed.  The lowered module is named after the blob
    (:meth:`AotLane._flat`), so the cache never holds it; the write threshold
    is raised for this thread only, because the cache switch is process-wide
    and turning it off would also stop other threads (the multigrid
    prefetch) from reading and writing their compiles.
    """
    from jax._src import config
    with config.persistent_cache_min_compile_time_secs(float("inf")):
        return lower().compile()


def _source_hash() -> str | None:
    """Per-process source digest; restart after installed or editable dependency changes."""
    global _SOURCE_HASH
    if _SOURCE_HASH is None:
        h = hashlib.sha256()
        roots = [("vmex", Path(__file__).resolve().parents[1])]
        # SOLVAX runs in force/preconditioner lanes; optional ESSOS fields run
        # inside the free-boundary vacuum lane. Do not import optional packages.
        for package in ("solvax", "essos"):
            try:
                spec = find_spec(package)
            except (ImportError, ValueError):
                return None  # an unidentifiable dependency cannot safely reload
            if spec is not None:
                roots.extend((package, Path(root)) for root in spec.submodule_search_locations or ())
        for package, root in roots:
            h.update(package.encode())
            for path in sorted(root.rglob("*.py")):
                h.update(path.relative_to(root).as_posix().encode())
                h.update(path.read_bytes())
        _SOURCE_HASH = h.hexdigest()[:16]
    return _SOURCE_HASH


def _auto_layout() -> Any:
    """JAX's layout singleton, for unpickling it as itself."""
    from jax._src.layout import AutoLayout
    return AutoLayout


try:  # JAX 0.12.1 unpickles the singleton as a second object that its gradient
    # type check rejects, so outputs of a loaded executable fail jax.grad.
    if pickle.loads(pickle.dumps(_auto_layout())) is not _auto_layout():
        copyreg.pickle(type(_auto_layout()), lambda _: (_auto_layout, ()))
except ImportError:
    pass


def _target(device: Any) -> str | None:
    """Fingerprint of the device's compile target, or None when it cannot be read.

    The topology is what JAX's own cache key hashes (its ``fingerprint``,
    or before JAX 0.10 its serialized form): on the CPU it covers the LLVM
    target triple, CPU name and feature list, on a GPU the device kind.  A
    blob compiled for another target therefore never loads.
    """
    try:
        topology = xla_client.get_topology_for_devices([device])
        if hasattr(topology, "fingerprint"):
            return str(topology.fingerprint())
        return hashlib.sha256(topology.serialize()).hexdigest()
    except Exception:
        return None


def _directory() -> Path | None:
    """``<persistent cache>/aot``, or None when the persistent cache is off."""
    try:
        if not jax.config.jax_enable_compilation_cache:
            return None
        base = jax.config.jax_compilation_cache_dir
    except AttributeError:
        return None
    return Path(base) / "aot" if base else None


def _initialize_lapack() -> None:
    """Bind the CPU LAPACK kernels, which JAX otherwise does only while lowering.

    A loaded executable skips lowering, so its first LU or solve would call
    an unbound kernel and crash the process.
    """
    from jaxlib import lapack
    lapack._lapack.initialize()


def _device(leaves: list) -> Any:
    """The one device ``jax.jit`` runs these leaves on, or None (several).

    Committed arrays fix it; otherwise the default device (a
    ``jax.default_device`` context or ``jax.config``), else the default
    backend's first device.  A blob loads onto exactly this device: left to
    itself the loader targets every device of the backend, and on a host with
    several (GPUs, or XLA:CPU split into one device per core) the executable
    then rejects every call.
    """
    found = {d for leaf in leaves if getattr(leaf, "committed", False)
             for d in leaf.devices()}
    if len(found) > 1:
        return None
    if found:
        return found.pop()
    default = jax.config.jax_default_device
    if default is None or isinstance(default, str):
        return jax.local_devices(backend=default)[0]
    return default


def _structure(args: tuple, static: dict) -> tuple[str, Any] | None:
    """Exact call-structure string and target device, or None when not safely hashable."""
    leaves, treedef = jax.tree_util.tree_flatten(args)
    parts = [str(treedef), repr(sorted(static.items()))]
    for leaf in leaves:
        if isinstance(leaf, jax.core.Tracer):
            return None
        aval = jax.api_util.shaped_abstractify(leaf)
        parts.append(f"{aval.dtype}{aval.shape}{int(aval.weak_type)}"
                     f"{int(getattr(leaf, 'committed', True))}")
    device = _device(leaves)
    if device is None:
        return None
    parts.append(f"{device.platform}:{device.id}")
    text = "|".join(parts)
    # Elided arrays or object ids in a repr would make distinct calls collide.
    return None if ("..." in text or " at 0x" in text) else (text, device)


class _Flat:
    """Run a leaf-argument executable on the lane's structured arguments."""

    def __init__(self, compiled: Any) -> None:
        self.compiled = compiled

    def __call__(self, *args: Any) -> Any:
        return self.compiled(*jax.tree_util.tree_leaves(args))


class AotLane:
    """``jax.jit(fn, **jit_kwargs)`` with a serialized-executable cache."""

    def __init__(self, fn: Callable, *, identity: str = "", **jit_kwargs: Any) -> None:
        """``identity`` names whatever ``fn`` closes over (module-level lanes: none)."""
        self.jit = jax.jit(fn, **jit_kwargs)
        self.fn = fn
        self.donate = tuple(jit_kwargs.get("donate_argnums") or ())
        self.name = fn.__name__
        self.identity = identity
        self.__doc__ = fn.__doc__
        self._static_names = tuple(jit_kwargs.get("static_argnames") or ())
        self._memory: dict[str, Any] = {}
        _LANES.append(self)

    def __getattr__(self, name: str) -> Any:     # lower, eval_shape, ...
        return getattr(self.jit, name)

    def _cache_size(self) -> int:
        """Executables held in memory (jit cache plus AOT-loaded)."""
        return self.jit._cache_size() + len(self._memory)

    def clear_cache(self) -> None:
        """Drop the jit cache and the in-memory AOT executables."""
        self.jit.clear_cache()
        self._memory.clear()

    def executable(self, *args: Any, **static: Any) -> Any:
        """Compiled lane for this call structure (memory, disk, then build).

        Returns None when the call cannot be cached; the caller then uses
        the jitted lane.
        """
        directory = _directory()
        found = None if directory is None else _structure(args, static)
        if found is None:
            return None
        text, device = found
        hit = self._memory.get(text)
        if hit is not None:
            return hit
        source_hash = _source_hash()
        target = _target(device)
        if source_hash is None or target is None:
            return None
        digest = hashlib.sha256("\n".join(
            (self.name, self.identity, source_hash, jax.__version__, jaxlib.__version__,
             str(getattr(device.client, "platform_version", "")), target,
             jax.default_backend(), os.environ.get("XLA_FLAGS", ""),
             text)).encode()).hexdigest()[:32]
        path = directory / f"{self.name}-{digest}.aot"
        compiled = None
        try:
            _initialize_lapack()
            payload, in_tree, out_tree = pickle.loads(path.read_bytes())
            compiled = _se.deserialize_and_load(
                payload, in_tree, out_tree, backend=device.client,
                execution_devices=[device])
            os.utime(path)
        except FileNotFoundError:                # first use of this lane
            compiled = None
        except Exception as error:               # stale, corrupt or unreadable
            _notice_cache("read", directory, error)
            compiled = None
        if compiled is None:
            print(f"VMEX compiling {self.name} on {device}", file=sys.stderr, flush=True)
            compiled = _compile(lambda: self._flat(args, static, digest).lower(
                *jax.tree_util.tree_leaves(args)))
            print(f"VMEX compiled {self.name}", file=sys.stderr, flush=True)
            self._store(directory, path, compiled)
        compiled = _Flat(compiled)
        self._memory[text] = compiled
        return compiled

    def _flat(self, args: tuple, static: dict, digest: str) -> Any:
        """The lane jitted on the leaves of ``args``.

        Lowering a structured call unflattens the argument pytrees around
        placeholder ``ArgInfo`` leaves, which a pytree computing in its
        unflatten (an ESSOS field's coils) cannot survive; the leaf lowering
        is the same program.
        """
        treedef = jax.tree_util.tree_structure(args)
        sizes = [len(jax.tree_util.tree_leaves(a)) for a in args]
        starts = np.cumsum([0, *sizes])
        donate = tuple(j for i in self.donate for j in range(int(starts[i]), int(starts[i + 1])))

        def flat(*leaves):
            return self.fn(*jax.tree_util.tree_unflatten(treedef, leaves), **static)

        flat.__name__ = f"{self.name}_{digest}"
        return jax.jit(flat, donate_argnums=donate)

    @staticmethod
    def _store(directory: Path, path: Path, compiled: Any) -> None:
        try:
            blob = pickle.dumps(_se.serialize(compiled))
            directory.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            os.replace(tmp, path)
            old = sorted(directory.glob("*.aot"), key=lambda p: p.stat().st_mtime)
            for stale in old[:-MAX_FILES]:
                stale.unlink(missing_ok=True)
        except Exception as error:               # read-only or full disk
            _notice_cache("write", directory, error)

    def __call__(self, *args: Any, **static: Any) -> Any:
        """Run the cached executable, falling back to the jitted lane.

        Argument checks precede donation, so a rejected call leaves the inputs
        intact and the jitted lane may take over.  Once a donated buffer is
        gone the jitted lane could only fail on it and mask the real error,
        which is raised instead.
        """
        try:
            compiled = self.executable(*args, **static)
        except Exception as error:
            notice_compile_fallback(error)
            compiled = None
        if compiled is not None:
            try:
                return compiled(*args)
            except Exception as error:
                if any(getattr(leaf, "is_deleted", bool)()
                       for leaf in jax.tree_util.tree_leaves(args)):
                    raise
                notice_compile_fallback(error)
        return self.jit(*args, **static)


def _notice_cache(action: str, directory: Path, error: BaseException) -> None:
    """Say once per process that the compile cache cannot be read or written, and how to move it."""
    notice_once(f"cache-{action}", (
        f"VMEX could not {action} its compile cache in {directory} ({type(error).__name__}: {error}); "
        "solves still run but compile again in each new process. Set VMEX_COMPILATION_CACHE_DIR to a "
        "writable directory, or VMEX_COMPILATION_CACHE=0 to turn the cache off"))


def aot_lane(fn: Callable | None = None, **jit_kwargs: Any):
    """Decorator: ``@aot_lane(donate_argnums=(0,), static_argnames=...)``."""
    if fn is None:
        return lambda f: AotLane(f, **jit_kwargs)
    return AotLane(fn, **jit_kwargs)


def release() -> None:
    """Drop in-memory executables (the disk entries stay); frees memory between rungs."""
    for lane in _LANES:
        lane._memory.clear()


def compile_lane(lane: Any, *args: Any, **static: Any) -> Any:
    """Executable for ``lane(*args, **static)``: AOT-cached when possible."""
    compiled = lane.executable(*args, **static) if isinstance(lane, AotLane) else None
    if compiled is not None:
        return compiled
    name = getattr(lane, "__name__", type(lane).__name__)
    print(f"VMEX compiling {name} on {jax.default_backend()}", file=sys.stderr, flush=True)
    compiled = lane.lower(*args, **static).compile()
    print(f"VMEX compiled {name}", file=sys.stderr, flush=True)
    return compiled
