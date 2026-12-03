"""Backend (CPU/GPU) selection policy for the core solve lanes.

``device="auto"`` sends a solve stage to the GPU when its per-iteration work
``ns * mnmax * nznt`` (radial surfaces x spectral modes x angular grid, the
size of the synthesis contractions of one ``funct3d`` pass) is at least
:data:`GPU_MIN_ITERATION_WORK` and its estimated working set
(:func:`working_set_bytes`) fits in the GPU's free memory.  Below the work
threshold the GPU's fixed launch cost per iteration (1-2 ms) exceeds the
CPU's whole iteration.  Above it the GPU wins at every measured mode count,
up to 1152 modes, where it is 8x faster on an A100 and 7x on an RTX A4000
(whose float64 rate is 1/64 of its float32 rate) than 12-16 host cores
(``docs/howto/run-on-gpu.md``).  :func:`fast_fp64` tells the two GPU classes
apart for reports.

The policy is a *default* only: an explicit ``device=`` argument to
``solve``/``solve_multigrid`` always wins, while ``device=None`` follows
JAX placement.  The automatic policy stands down when the user selected a
JAX default device or platform themselves.
"""

from __future__ import annotations

import contextlib
from typing import Any

import jax
import numpy as np

__all__ = [
    "AUTO",
    "GPU_MIN_ITERATION_WORK",
    "GPU_MAX_SPECTRAL_MODES",
    "FAST_FP64_CAPABILITIES",
    "fast_fp64",
    "iteration_work",
    "recommended_device",
    "resolve_device",
    "resolve_implicit_device",
    "resolve_mirror_device",
    "working_set_bytes",
    "device_context",
    "device_scope",
    "mirror_device_context",
]

#: Apply VMEX's measured placement policy.  ``None`` deliberately has the
#: usual JAX meaning: do not add a placement context.
AUTO = "auto"

#: Minimum ``ns * mnmax * nznt`` per-iteration work for the GPU to be the
#: recommended default (see the module docstring).
GPU_MIN_ITERATION_WORK = 100_000

#: Above this many active Fourier modes the solver synthesizes with separable
#: FFTs on accelerators and ARM CPUs (``solve(use_fft=None)``).
GPU_MAX_SPECTRAL_MODES = 512

#: NVIDIA compute capabilities with float64 at half the float32 rate.
FAST_FP64_CAPABILITIES = ("6.0", "7.0", "8.0", "9.0", "10.0")


def iteration_work(resolution: Any) -> int:
    """Per-iteration work proxy ``ns * mnmax * nznt`` of a ``Resolution``."""
    return int(resolution.ns) * int(resolution.mnmax) * int(resolution.nznt)


def fast_fp64(device: Any) -> bool:
    """Whether ``device`` runs float64 at half its float32 rate.

    NVIDIA compute capabilities 6.0, 7.0, 8.0, 9.0 and 10.0 do (CUDA C++ Best
    Practices Guide, throughput table of native arithmetic instructions); the
    others run float64 at 1/32 to 1/64 of float32, about the rate of a
    workstation CPU.  AMD Instinct parts are counted as fast.
    """
    capability = getattr(device, "compute_capability", None)
    if capability:
        return str(capability) in FAST_FP64_CAPABILITIES
    return "instinct" in str(getattr(device, "device_kind", "")).lower()


def working_set_bytes(resolution: Any) -> int:
    """Upper estimate of one solve's device memory: 256 MiB + 200 float64 per grid point.

    Measured peaks on the GPU stay below half of it (350 MiB at ``ns = 401``,
    720 angular points).
    """
    return 2**28 + 1600 * int(resolution.ns) * int(resolution.nznt)


def recommended_device(resolution: Any, gpu: Any = None) -> str:
    """``"cpu"`` or ``"gpu"`` for one stage (see the module docstring).

    ``gpu`` is the candidate device, by default this process's first GPU,
    whose free memory is measured.  Does not check user pins or whether a GPU
    exists; :func:`resolve_device` does.
    """
    if iteration_work(resolution) < GPU_MIN_ITERATION_WORK:
        return "cpu"
    if gpu is None:
        try:
            gpu = jax.local_devices(backend="gpu")[0]
        except RuntimeError:
            return "gpu"  # nothing to measure; resolve_device stays on the CPU
    free = _measured_memory_bytes(gpu)
    return "cpu" if free is not None and working_set_bytes(resolution) > free else "gpu"


def _user_selected_placement() -> bool:
    """True when the user selected a JAX default device or platform."""
    return (
        jax.config.jax_default_device is not None
        or bool(jax.config.jax_platforms)
        or bool(jax.config.values.get("jax_platform_name"))
    )


def resolve_device(device: Any = AUTO, resolution: Any = None):
    """Map a ``device=`` argument to a concrete ``jax.Device`` (or ``None``).

    ``None`` means "leave placement alone" (no ``jax.default_device`` wrap):

    - explicit ``device`` (``"cpu"``/``"gpu"``/``"cuda"``/``"rocm"``/``"tpu"``
      or a ``jax.Device``) is always honored — missing hardware raises;
    - ``device=None`` does not intervene in JAX placement;
    - ``device="auto"`` applies :func:`recommended_device` **unless** the user
      selected an active :func:`jax.default_device` context or pinned
      ``JAX_PLATFORMS``/``JAX_PLATFORM_NAME``, the recommended platform is not
      available, or it already matches the default backend.
    """
    if device is None:
        return None
    if hasattr(device, "platform"):  # already a jax.Device
        return device
    kind = str(device).strip().lower()
    if kind == AUTO:
        if _user_selected_placement():
            return None
        if resolution is None:
            raise ValueError("resolution is required when device='auto'")
        kind = recommended_device(resolution)
        default = jax.default_backend()
        if kind == "gpu":
            if default != "cpu":
                return None  # already going to run on the accelerator
            try:
                return jax.local_devices(backend="gpu")[0]
            except RuntimeError:
                return None  # CPU-only machine: nothing to do
        if default == "cpu":
            return None  # already on CPU
        return jax.local_devices(backend="cpu")[0]
    if kind in ("gpu", "cuda", "rocm"):
        return jax.local_devices(backend="gpu")[0]
    if kind in ("cpu", "tpu"):
        return jax.local_devices(backend=kind)[0]
    raise ValueError(
        f"unknown device {device!r}; expected 'auto', None, 'cpu', 'gpu', "
        "'cuda', 'rocm', 'tpu' or a jax.Device"
    )


def resolve_implicit_device(device: Any = AUTO, resolution: Any = None, *,
                            block_jacobian: bool = False):
    """Device for the implicit-gradient Jacobian / adjoint GMRES (or ``None``).

    Unlike the forward solve, the ``jac="implicit"`` path builds a per-dof
    *vmapped* forward-implicit-differentiation graph — dozens of preconditioned
    GMRES solves (each with control flow), one per boundary Fourier dof — whose
    XLA compile grows with the dof count and whose evaluation is kernel-launch
    bound.  Measured (``benchmarks`` notes), it is *slower* on the GPU than on
    the CPU at every optimization size tested: a ``max_mode=2`` QH stage
    (24 dofs) did not finish a single Jacobian eval in 37 min on the GPU,
    versus minutes on the CPU.  The forward equilibrium callback uses the
    solver's independent automatic per-stage policy; this resolver controls
    only the residual/Jacobian work.  So the default here is the CPU:

    - explicit devices are honored (delegated to :func:`resolve_device`);
    - ``None`` leaves placement to JAX;
    - ``"auto"`` stands down for an active JAX device/platform selection and
      otherwise pins to CPU on an accelerator backend, except for the block
      Jacobian below.

    ``resolution`` is accepted for signature parity with :func:`resolve_device`
    (and in case a size-dependent rule is wanted later); it is unused today.

    ``block_jacobian=True`` (the least-squares problem's block-tridiagonal
    Jacobian and its anchor) keeps ``"auto"`` on a GPU backend: there the
    route is one block factorization and batched column solves, not per-dof
    GMRES, and on a workstation GPU it runs ``QA_optimization.py`` with a
    third of the host CPU time and the same result.
    """
    if device is None:
        return None
    if not (isinstance(device, str) and device.strip().lower() == AUTO):
        return resolve_device(device, resolution)
    if _user_selected_placement():
        return None
    if jax.default_backend() == "cpu":
        return None
    if block_jacobian and jax.default_backend() == "gpu":
        return jax.local_devices(backend="gpu")[0]
    try:
        return jax.local_devices(backend="cpu")[0]
    except RuntimeError:  # pragma: no cover - CPU device always present
        return None


def resolve_mirror_device(device: Any = AUTO):
    """Device for mirror solves with host SciPy control flow.

    The mirror fixed/free-boundary solvers repeatedly cross between SciPy and
    exact JAX value/JVP/VJP callbacks.  The measured ``15x15`` case is faster
    on CPU (35.2 s versus 44.2 s on GPU), so ``"auto"`` selects CPU unless
    the user has chosen a JAX placement.  Explicit devices and ``None``
    retain the same meanings as in :func:`resolve_device`.
    """
    if device is None:
        return None
    if not (isinstance(device, str) and device.strip().lower() == AUTO):
        return resolve_device(device)
    if _user_selected_placement() or jax.default_backend() == "cpu":
        return None
    return jax.local_devices(backend="cpu")[0]


def device_context(device: Any = AUTO, resolution: Any = None):
    """Context manager placing a solve stage on the resolved device.

    Returns ``jax.default_device(dev)`` for the :func:`resolve_device` result,
    or a null context when placement should be left untouched.
    """
    dev = resolve_device(device, resolution)
    if dev is None:
        return contextlib.nullcontext()
    return jax.default_device(dev)


def device_scope(device: Any):
    """Hold ``jax.default_device(device)`` around building AND executing a
    JAX transformation — the belt-and-braces supported path for running a
    whole program (forward solves, ``jax.grad``/``jax.value_and_grad``/
    ``jax.jacrev`` over :func:`vmex.core.implicit.run`, optimization
    drivers) on an explicit non-default device::

        gpu1 = jax.devices("gpu")[1]
        with device_scope(gpu1):
            p0 = im.params_from_input(inp)
            grad = jax.grad(lambda p: im.run(inp, p).wb)(p0)

    The scope is required for a non-default accelerator because it also
    steers caller-side constants and JAX's transformation machinery.  Inside
    it, omit ``device`` (or pass ``None``) so JAX owns the staged placement.

    Accepts ``"cpu"``/``"gpu"``/``"cuda"``/``"rocm"``/``"tpu"`` or a
    ``jax.Device``; ``None`` returns a null context (leave placement to
    JAX).  ``"auto"`` is rejected — the scope exists precisely to express an
    explicit placement choice.
    """
    if device is None:
        return contextlib.nullcontext()
    if isinstance(device, str) and device.strip().lower() == AUTO:
        raise ValueError(
            "device_scope needs an explicit device ('cpu', 'gpu', a "
            "jax.Device, ...); 'auto' expresses no placement to hold"
        )
    dev = resolve_device(device)
    if dev is None:  # pragma: no cover - only device=None maps to None here
        return contextlib.nullcontext()
    return jax.default_device(dev)


def mirror_device_context(device: Any = AUTO):
    """Context manager applying :func:`resolve_mirror_device`."""
    dev = resolve_mirror_device(device)
    if dev is None:
        return contextlib.nullcontext()
    return jax.default_device(dev)


def _measured_memory_bytes(device: Any = None) -> int | None:
    """Measured available memory of the execution target, in bytes.

    An accelerator ``jax.Device`` reports through its own runtime
    (``memory_stats()``: ``bytes_limit - bytes_in_use``).  Host execution
    measures free RAM via :mod:`psutil` when importable, else Linux
    ``/proc/meminfo`` ``MemAvailable``.  Returns ``None`` when nothing
    trustworthy is measurable — callers then fall back to solvax's
    device-independent square-root heuristic instead of guessing a budget.
    """
    if device is not None and getattr(device, "platform", "cpu") != "cpu":
        stats = getattr(device, "memory_stats", lambda: None)() or {}
        limit = stats.get("bytes_limit")
        if limit:
            return max(int(limit) - int(stats.get("bytes_in_use", 0)), 0)
        return None
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _placement_device(device: Any = AUTO, resolution: Any = None):
    """Concrete target for already-committed input arrays, or ``None``."""
    dev = resolve_device(device, resolution)
    if dev is not None or device is None:
        return dev
    configured = jax.config.jax_default_device
    return configured if configured is not None else jax.local_devices()[0]


def _mirror_placement_device(device: Any = AUTO):
    """Concrete mirror target for committed input arrays, or ``None``."""
    dev = resolve_mirror_device(device)
    if dev is not None or device is None:
        return dev
    configured = jax.config.jax_default_device
    return configured if configured is not None else jax.local_devices()[0]


def _put_numeric_leaves(value: Any, device: Any):
    """Move registered-pytree array leaves while preserving metadata/objects."""
    if value is None or device is None:
        return value

    def put(leaf):
        if not isinstance(leaf, (jax.Array, np.ndarray)):
            return leaf
        if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer):
            sources = leaf.devices()
            if sources == {device}:
                return leaf
            if (
                getattr(device, "platform", None) != "cpu"
                and any(source.platform != "cpu" for source in sources)
            ):
                leaf = np.asarray(leaf)
        return jax.device_put(leaf, device)

    return jax.tree.map(
        put,
        value,
    )


def commit_to_single_device(tree: Any) -> Any:
    """Commit ``tree``'s JAX arrays to the one single-device placement they share.

    JAX keys a compiled executable on array commitment as well as on shapes
    and dtypes, so arguments that mix committed and uncommitted arrays on the
    same device compile a second executable.  When every JAX-array leaf has
    the same ``SingleDeviceSharding``, put them all there: values and device
    are unchanged, only the commitment flag becomes uniform.  A tree with no
    array leaves, a tracer, or any other layout is returned unchanged, and
    non-array leaves always pass through untouched.
    """
    leaves, treedef = jax.tree.flatten(tree)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        return tree
    arrays = [index for index, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
    if not arrays:
        return tree
    sharding = leaves[arrays[0]].sharding
    if not isinstance(sharding, jax.sharding.SingleDeviceSharding) or any(
        leaves[index].sharding != sharding for index in arrays
    ):
        return tree
    placed = jax.device_put([leaves[index] for index in arrays], sharding)
    for index, leaf in zip(arrays, placed):
        leaves[index] = leaf
    return jax.tree.unflatten(treedef, leaves)


def placement_neutral(tree: Any):
    """Context that keeps the caller's default device out of jitted calls on ``tree``.

    JAX keys an executable on the ``jax.default_device`` in effect, so identical
    committed arguments compile twice when one call runs inside a device
    context and another outside it.  When jit is enabled and every JAX-array
    leaf of ``tree`` is concretely committed, the arguments already fix
    placement and the context is cleared; otherwise (jit disabled, a tracer,
    an uncommitted leaf, no arrays) the caller's context stands.  Use a fresh
    call per ``with`` block.
    """
    arrays = [leaf for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array)]
    if not jax.config.jax_disable_jit and arrays and all(
        not isinstance(leaf, jax.core.Tracer) and leaf.committed for leaf in arrays
    ):
        return jax.default_device(None)
    return contextlib.nullcontext()
