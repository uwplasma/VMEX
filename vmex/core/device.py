"""Backend (CPU/GPU) selection policy for the core solve lanes.

``device="auto"`` places each solve stage by its radial surfaces ``ns`` and its
per-iteration work ``ns * mnmax * nznt`` (surfaces x spectral modes x angular
grid points).  A stage goes to the GPU from :data:`GPU_MIN_ITERATION_WORK`
with at least :data:`GPU_MIN_SURFACES` surfaces and from
:data:`GPU_SHORT_GRID_WORK` below that; everything else runs on the CPU, where
the measured A100 solves were faster (the GPU's fixed per-solve cost).

The rule and its measurements (warm solves, and first solves with an empty
and with a filled compilation cache) are in ``docs/howto/run-on-gpu.md``.
Every choice is said once per process with the argument that overrides it;
:func:`cpu_if_gpu_full` reruns a call on the CPU, with a warning, when the
GPU runs out of memory.

The policy is a *default* only: an explicit ``device=`` argument to
``solve``/``solve_multigrid`` always wins, while ``device=None`` follows
JAX placement.  The automatic policy stands down when the user selected a
JAX default device or platform themselves.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from typing import Any

import jax
import numpy as np

__all__ = [
    "AUTO",
    "GPU_MIN_ITERATION_WORK",
    "GPU_MIN_SURFACES",
    "GPU_SHORT_GRID_WORK",
    "FFT_SYNTHESIS_MODES",
    "iteration_work",
    "recommended_device",
    "resolve_device",
    "resolve_implicit_device",
    "free_boundary_devices",
    "resolve_mirror_device",
    "device_context",
    "device_scope",
    "mirror_device_context",
]

#: Apply VMEX's measured placement policy.  ``None`` deliberately has the
#: usual JAX meaning: do not add a placement context.
AUTO = "auto"

#: Minimum ``ns * mnmax * nznt`` for a stage on the GPU (module docstring).
GPU_MIN_ITERATION_WORK = 100_000
#: Below this many surfaces a stage needs :data:`GPU_SHORT_GRID_WORK`.
GPU_MIN_SURFACES = 32
GPU_SHORT_GRID_WORK = 500_000

#: Above this many active Fourier modes the solver synthesizes with separable
#: FFTs on accelerators and ARM CPUs (``solve(use_fft=None)``).
FFT_SYNTHESIS_MODES = 512


def iteration_work(resolution: Any) -> int:
    """Per-iteration work proxy ``ns * mnmax * nznt`` of a ``Resolution``."""
    return int(resolution.ns) * int(resolution.mnmax) * int(resolution.nznt)


def recommended_device(resolution: Any) -> str:
    """``"cpu"`` or ``"gpu"`` for one stage (see the module docstring).

    Does not check user pins or whether a GPU exists; :func:`resolve_device` does.
    """
    return _recommendation(resolution)[0]


def _recommendation(resolution: Any) -> tuple[str, str]:
    """``(kind, reason)`` of :func:`recommended_device`; the reason is said to the user."""
    work, ns = iteration_work(resolution), int(resolution.ns)
    floor = GPU_MIN_ITERATION_WORK if ns >= GPU_MIN_SURFACES else GPU_SHORT_GRID_WORK
    if work < floor:
        return "cpu", (f"its work ns*mnmax*nznt = {work} is below {floor}, where the GPU's "
                       "measured CPU solves were faster")
    return "gpu", f"its work ns*mnmax*nznt = {work} is at least {floor}"


def _announce(kind: str, why: str, what: str = "this solve stage") -> None:
    """Say once per process and choice where ``device="auto"`` put ``what``, why, and how to override."""
    from .errors import notice_once

    notice_once(f"auto-{what}-{kind}", (
        f"device='auto' runs {what} on the {kind.upper()}: {why}. Pass device='cpu' or "
        "device='gpu' (vmex --device) to choose; said once per process."))


#: GPU allocation failures: XLA's out-of-memory status and cuFFT's plan allocation.
_GPU_FULL = ("RESOURCE_EXHAUSTED", "out of memory", "Failed to create cuFFT batched plan")
_gpu_state = threading.local()  # .depth: wrapped calls running in this thread


def cpu_if_gpu_full(solve):
    """Rerun ``device="auto"`` calls on the CPU when the GPU runs out of memory, and keep the CPU after.

    JAX sees only its own process's memory, so a GPU shared with another
    process can fail at allocation or FFT-plan creation.  The first failure
    is announced once; later ``auto`` calls in the process go straight to the
    CPU.  Only the outermost wrapped call reruns.
    """
    @functools.wraps(solve)
    def placed(*args, device: Any = AUTO, **kwargs):
        outer = not getattr(_gpu_state, "depth", 0)
        rerun = (outer and isinstance(device, str) and device == AUTO and not _user_selected_placement()
                 and jax.default_backend() != "cpu")
        if rerun and _GPU_FULL_SEEN:
            return solve(*args, device="cpu", **kwargs)
        _gpu_state.depth = getattr(_gpu_state, "depth", 0) + 1
        try:
            return solve(*args, device=device, **kwargs)
        except Exception as error:
            if not (rerun and any(word in str(error) for word in _GPU_FULL)):
                raise
            gpu_error = error
        finally:
            _gpu_state.depth -= 1
        from .errors import notice_once

        _GPU_FULL_SEEN.append(True)
        notice_once("gpu-full", (
            f"device='auto': the GPU ran out of memory ({str(gpu_error).strip().splitlines()[0][:160]}); this "
            "call and every later device='auto' solve in this process run on the CPU. Pass device='gpu' "
            "to stop on the error or device='cpu' to skip the GPU."))
        try:
            return solve(*args, device="cpu", **kwargs)
        except Exception as cpu_error:
            raise cpu_error from gpu_error
    return placed


_GPU_FULL_SEEN: list[bool] = []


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
        if jax.default_backend() == "cpu":
            return None  # no accelerator: nothing to choose
        kind, why = _recommendation(resolution)
        _announce(kind, why)
        return None if kind == "gpu" else jax.local_devices(backend="cpu")[0]
    if kind in ("gpu", "cuda", "rocm", "cpu", "tpu"):
        try:
            return jax.local_devices(backend="gpu" if kind in ("cuda", "rocm") else kind)[0]
        except RuntimeError:
            from .errors import VmecInputError

            found = ", ".join(sorted({d.platform for d in jax.devices()}))
            raise VmecInputError(f"NO {kind.upper()} DEVICE", hint=(
                f"device={device!r}: JAX sees only {found} devices. Install a JAX build for the "
                "accelerator (https://docs.jax.dev/en/latest/installation.html), or pass "
                "device='auto', which runs on the CPU when there is no accelerator")) from None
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
        _announce("gpu", "the block Jacobian is one factorization and batched solves", "the exact Jacobian")
        return jax.local_devices(backend="gpu")[0]
    _announce("cpu", "per-parameter GMRES solves are launch-bound on a GPU", "implicit derivatives")
    return jax.local_devices(backend="cpu")[0]


def free_boundary_devices(device: Any, resolution: Any):
    """``(configuration device, GPU for eager calls or None)`` of free-boundary derivatives.

    ``"auto"`` on a GPU host keeps the configuration on the CPU, where a
    ``jax.jit`` trace runs the host solve, and runs eager solves and gradients
    on the GPU when :func:`recommended_device` picks it; it says which.
    """
    if not (isinstance(device, str) and device.strip().lower() == AUTO
            and jax.default_backend() == "gpu" and not _user_selected_placement()):
        return resolve_implicit_device(device, resolution), None
    kind, why = _recommendation(resolution)
    _announce(kind, why + ("; under jax.jit, on the CPU" if kind == "gpu" else ""),
              "free-boundary solves and gradients")
    return jax.local_devices(backend="cpu")[0], (jax.local_devices(backend="gpu")[0] if kind == "gpu" else None)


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
    _announce("cpu", "it alternates host SciPy steps with JAX callbacks", "the mirror solve")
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
    the same one-device sharding, put them all there: values and device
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
    if len(sharding.device_set) != 1 or any(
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
