"""Unit tests for :mod:`vmex.core.device` — the CPU/GPU placement policy.

Most tests exercise host-side policy.  One tiny solve verifies that final
arrays stay on a selected nondefault CPU or GPU.  Accelerator-only branches
skip when the required hardware is unavailable.
"""

from __future__ import annotations

import contextlib
import gc
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vmex.core import device as dev
from vmex.core import errors, freeboundary, multigrid, solver, wout as wout_module
from vmex.core.fourier import Resolution
from vmex.core.input import VmecInput

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def _res(ns: int, mpol: int, ntor: int, nfp: int = 1) -> Resolution:
    return Resolution(mpol=mpol, ntor=ntor, ntheta=2 * mpol + 6,
                      nzeta=(2 * ntor + 4) if ntor else 1, nfp=nfp,
                      lasym=False, ns=ns)


def test_recommendation_follows_the_measured_crossover():
    """Cases the A100 measurements decide clearly (warm and filled-cache first solves, 16 host threads).

    CPU: 3-D at ns = 16 with 72 modes (1.4x faster there) and axisymmetric at
    ns = 51 with 24 modes (1.5x).  GPU: 3-D at ns = 51 with 128 modes (2.5x), at
    ns = 16 with 512 modes (2.4x) and at ns = 501 with 32 modes (5x), and
    axisymmetric at ns = 201 and 501 with 24 modes (1.2-3.6x).
    """
    for ns, mpol, ntor in ((16, 6, 6), (51, 24, 0)):
        assert dev.recommended_device(_res(ns=ns, mpol=mpol, ntor=ntor)) == "cpu"
    for ns, mpol, ntor in ((51, 8, 8), (16, 16, 16), (501, 4, 4), (201, 24, 0), (501, 24, 0)):
        assert dev.recommended_device(_res(ns=ns, mpol=mpol, ntor=ntor)) == "gpu"


def test_auto_reruns_on_the_cpu_when_the_gpu_is_full(monkeypatch):
    """A GPU held by another process fails at allocation; ``auto`` reruns on the CPU and keeps it."""
    calls = []

    def solve(inp, device="auto"):
        calls.append(device)
        if device == "auto":
            raise RuntimeError("INTERNAL: Failed to create cuFFT batched plan with scratch allocator")
        return device

    monkeypatch.setattr(dev.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: False)
    monkeypatch.setattr(dev, "_GPU_FULL_SEEN", [])
    monkeypatch.setattr(errors, "_NOTICED", set())
    placed = dev.cpu_if_gpu_full(solve)
    with pytest.warns(RuntimeWarning, match="every later device='auto' solve in this process run on the CPU"):
        assert placed("deck") == "cpu"
    assert placed("deck") == "cpu" and calls == ["auto", "cpu", "cpu"]  # the GPU is not retried
    outer = dev.cpu_if_gpu_full(lambda inp, device="auto": placed(inp, device=device))
    monkeypatch.setattr(dev, "_GPU_FULL_SEEN", [])
    calls.clear()
    assert outer("deck") == "cpu" and calls == ["auto", "cpu"]  # one rerun level
    for device, error in (("gpu", "RESOURCE_EXHAUSTED"), ("auto", "cuFFT error: invalid value")):
        monkeypatch.setattr(dev, "_GPU_FULL_SEEN", [])
        with pytest.raises(RuntimeError):
            dev.cpu_if_gpu_full(lambda inp, device: (_ for _ in ()).throw(RuntimeError(error)))("d", device=device)

    def both(inp, device="auto"):
        raise RuntimeError("RESOURCE_EXHAUSTED: gpu" if device == "auto" else "cpu failed")

    monkeypatch.setattr(dev, "_GPU_FULL_SEEN", [])
    with pytest.raises(RuntimeError, match="cpu failed") as raised:
        dev.cpu_if_gpu_full(both)("deck")
    assert "RESOURCE_EXHAUSTED" in str(raised.value.__cause__)


@pytest.mark.parametrize("key", ["jax_platforms", "jax_platform_name"])
def test_selected_jax_platform_is_never_overridden(key):
    previous = jax.config.values.get(key)
    try:
        jax.config.update(key, "cpu")
        # Even a GPU-recommended resolution is left alone when JAX is pinned.
        assert dev.resolve_device(
            dev.AUTO, _res(ns=201, mpol=16, ntor=16, nfp=5)
        ) is None
    finally:
        jax.config.update(key, previous)


def test_none_leaves_placement_to_jax(monkeypatch):
    monkeypatch.setattr(dev, "_recommendation", lambda _: pytest.fail("auto policy ran"))
    assert dev.resolve_device(None, _res(ns=11, mpol=6, ntor=0)) is None
    assert dev.resolve_implicit_device(None, None) is None
    assert dev.resolve_mirror_device(None) is None


def test_omitted_device_uses_auto_policy(monkeypatch):
    seen = []
    # A platform or default device another test left in the JAX config would
    # stand the auto policy down; this test is about the policy itself.
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: False)
    monkeypatch.setattr(dev, "_recommendation", lambda res: seen.append(res) or ("cpu", "why"))
    monkeypatch.setattr(dev.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(errors, "_NOTICED", set())
    with pytest.warns(RuntimeWarning, match="on the CPU: why. Pass device='cpu' or device='gpu'"):
        assert dev.resolve_device(resolution=_res(ns=11, mpol=6, ntor=0)).platform == "cpu"
    assert len(seen) == 1


def test_auto_without_resolution_has_a_clear_error(monkeypatch):
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: False)
    with pytest.raises(ValueError, match="resolution is required"):
        dev.resolve_device()
    with pytest.raises(ValueError, match="resolution is required"):
        dev.device_context()


def test_default_device_context_is_never_overridden(monkeypatch):
    # Pretend the process default backend is an accelerator: absent the active
    # CPU context, AUTO would explicitly return a CPU device for this deck.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    with jax.default_device(jax.devices("cpu")[0]):
        assert dev.resolve_device(dev.AUTO, _res(ns=11, mpol=6, ntor=0)) is None
        assert dev.resolve_implicit_device(dev.AUTO, None) is None
        assert dev.resolve_mirror_device(dev.AUTO) is None


def test_auto_cpu_recommendation_is_a_noop_on_cpu(monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    # CPU-recommended + default backend already CPU -> nothing to place.
    if jax.default_backend() == "cpu":
        assert dev.resolve_device(dev.AUTO, _res(ns=11, mpol=6, ntor=0)) is None


def test_synthesis_policy_uses_measured_hardware_defaults(monkeypatch):
    resolution = _res(ns=101, mpol=18, ntor=24, nfp=4)
    target = SimpleNamespace(platform="cpu")
    monkeypatch.setattr(solver, "_placement_device", lambda *_: target)
    monkeypatch.setattr(solver.platform, "machine", lambda: "x86_64")
    assert not solver._resolve_use_fft(None, "cpu", resolution)
    monkeypatch.setattr(solver.platform, "machine", lambda: "arm64")
    assert solver._resolve_use_fft(None, "cpu", resolution)
    target.platform = "gpu"
    assert solver._resolve_use_fft(None, "gpu", resolution)
    assert not solver._resolve_use_fft(
        None, "gpu", _res(ns=50, mpol=8, ntor=8, nfp=2)
    )
    assert solver._resolve_use_fft(False, "gpu", resolution) is False
    assert solver._resolve_use_fft(True, "cpu", resolution) is True


def test_synthesis_policy_respects_active_default_device(monkeypatch):
    monkeypatch.setattr(solver.platform, "machine", lambda: "x86_64")
    resolution = _res(ns=101, mpol=18, ntor=24, nfp=4)
    with jax.default_device(jax.devices("cpu")[0]):
        assert not solver._resolve_use_fft(None, None, resolution)


def test_auto_gpu_recommendation_without_accelerator(monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    # GPU-recommended but CPU-only machine -> None (nothing to do).
    if jax.default_backend() == "cpu":
        assert dev.resolve_device(dev.AUTO, _res(ns=201, mpol=16, ntor=16, nfp=5)) is None


def test_explicit_cpu_returns_a_cpu_device():
    resolved = dev.resolve_device("cpu", _res(ns=11, mpol=6, ntor=0))
    assert resolved is not None and resolved.platform == "cpu"


def test_named_devices_are_this_process_devices(monkeypatch):
    # Under jax.distributed, jax.devices() lists every process's devices and its
    # first entry belongs to process 0; other ranks must get one of their own.
    monkeypatch.setattr(jax, "devices", lambda *_: pytest.fail("global device list"))
    cpu = jax.local_devices(backend="cpu")[0]
    assert dev.resolve_device("cpu") == cpu
    assert dev.resolve_mirror_device("cpu") == cpu
    # A small stage on a GPU host resolves to the host CPU; elsewhere to the first local device.
    small = _res(ns=11, mpol=6, ntor=0)
    assert dev._placement_device(dev.AUTO, small) == (dev.resolve_device(dev.AUTO, small) or jax.local_devices()[0])


def test_explicit_jax_device_is_returned_unchanged():
    cpu0 = jax.devices("cpu")[0]
    assert dev.resolve_device(cpu0, _res(ns=11, mpol=6, ntor=0)) is cpu0


def test_unknown_device_raises():
    with pytest.raises(ValueError, match="unknown device"):
        dev.resolve_device("quantum", _res(ns=11, mpol=6, ntor=0))


def test_gpu_request_on_cpu_machine_raises():
    # explicit accelerator request is honored -> missing hardware raises.
    if jax.default_backend() == "cpu":
        with pytest.raises(errors.VmecInputError, match="NO GPU DEVICE") as raised:
            dev.resolve_device("gpu", _res(ns=11, mpol=6, ntor=0))
        assert "device='gpu': JAX sees only cpu devices" in raised.value.hint


def test_multigrid_moves_residual_continuation_with_the_state():
    """A rung placed on a new device must not leave the previous rung's
    residual scalars behind.

    ``solve_multigrid`` moves the state to each rung's placement device but
    carried ``(fsqr, fsqz, fsql)`` from the rung before straight through, so
    an AUTO ladder that crossed the CPU/GPU work threshold built a carry with
    the state on one device and its residual scalars on another; the jitted
    while lane rejects that.  Forcing consecutive rungs onto two devices
    reproduces it without needing a GPU.  Each rung's device context follows
    its placement, as ``device="auto"`` does, so the lane is lowered for the
    device its arguments live on.
    """
    devices = []
    for platform in ("gpu", "cpu"):
        try:
            devices = jax.devices(platform)
        except RuntimeError:
            pass
        if len(devices) >= 2:
            break
    if len(devices) < 2:
        pytest.skip("two devices unavailable")
    # Two short rungs: the failure is in how the second rung's carry is
    # assembled, so it needs a rung boundary, not convergence.
    inp = replace(
        VmecInput.from_file(DATA / "input.solovev"),
        ns_array=[3, 5], niter_array=[2, 2], ftol_array=[1.0, 1.0],
    )
    placements = []

    def rung_device(resolution):
        return devices[0] if int(resolution.ns) == 3 else devices[1]

    def alternating(_device, resolution):
        placements.append(rung_device(resolution))
        return placements[-1]

    def rung_context(_device, resolution=None):
        if resolution is None:
            return contextlib.nullcontext()
        return jax.default_device(rung_device(resolution))

    original = multigrid._placement_device, multigrid.device_context
    multigrid._placement_device, multigrid.device_context = alternating, rung_context
    try:
        result = multigrid.solve_multigrid(
            inp, mode="jit", device="auto", verbose=False,
            prefetch_compile=False,
        )
    finally:
        multigrid._placement_device, multigrid.device_context = original

    assert placements[:2] == [devices[0], devices[1]]
    assert np.all(np.isfinite(np.asarray(result.rmnc)))
    assert np.asarray(result.rmnc).shape[0] == 5  # the fine rung really ran


def test_fixed_boundary_honors_second_device_without_outer_context():
    devices = []
    for platform in ("gpu", "cpu"):
        try:
            devices = jax.devices(platform)
        except RuntimeError:
            pass
        if len(devices) >= 2:
            break
    if len(devices) < 2:
        pytest.skip("two devices unavailable")
    inp = replace(
        VmecInput.from_file(DATA / "input.solovev"),
        ns_array=[3, 5], niter_array=[2, 2], ftol_array=[1.0, 1.0],
    )
    reference = multigrid.solve_multigrid(
        inp, device=devices[0], verbose=False, prefetch_compile=False,
    )
    result = multigrid.solve_multigrid(
        inp,
        device=devices[1],
        verbose=False,
        prefetch_compile=False,
    )
    assert result.converged
    assert {
        leaf.device
        for leaf in jax.tree.leaves(result.state)
        if hasattr(leaf, "device")
    } == {devices[1]}
    for name in ("rmnc", "zmns", "iotaf", "fsq_history"):
        np.testing.assert_allclose(
            getattr(result, name), getattr(reference, name),
            rtol=5e-9, atol=1e-12,
        )

    single = solver.solve(
        inp,
        resolution=solver.resolution_from_input(inp, ns=5),
        initial_state=reference.state,
        device=devices[1],
        verbose=False,
    )
    for name in ("rmnc", "zmns", "iotaf"):
        np.testing.assert_allclose(
            getattr(single, name), getattr(reference, name),
            rtol=5e-9, atol=1e-12,
        )
    bad_state = replace(reference.state, R_cos=reference.state.R_cos[:-1])
    with pytest.raises(ValueError, match="interpolate_state"):
        solver.solve(inp, initial_state=bad_state, device=devices[1], verbose=False)


def test_fixed_boundary_builds_runtime_in_device_context(monkeypatch):
    active = False
    seen = []
    seed = SimpleNamespace(R_cos=np.zeros((2, 1)))
    runtime = SimpleNamespace(modes=object())
    carry = SimpleNamespace(
        ier=multigrid.MORE_ITER_FLAG,
        state=SimpleNamespace(R_cos=np.zeros((3, 1))),
        fsqr=1.0,
        fsqz=2.0,
        fsql=3.0,
    )
    result = object()

    @contextlib.contextmanager
    def context(*_):
        nonlocal active
        active = True
        yield
        active = False

    def prepare(*_, **__):
        assert active
        seen.append("runtime")
        return runtime

    def interpolate(*_, **__):
        assert active
        seen.append("interpolate")
        return carry.state

    def hot_restart(*_):
        assert active
        seen.append("hot restart")
        return carry.state

    def baselines(*_, **__):
        assert active
        seen.append("baselines")
        return runtime

    def solve(*_, **__):
        assert active
        return carry

    def unconverged(*_):
        assert active
        return result

    monkeypatch.setattr(multigrid, "device_context", context)
    monkeypatch.setattr(multigrid, "prepare_runtime", prepare)
    monkeypatch.setattr(multigrid, "interpolate_state", interpolate)
    monkeypatch.setattr(multigrid, "hot_restart_state", hot_restart)
    monkeypatch.setattr(multigrid, "runtime_with_baselines", baselines)
    monkeypatch.setattr(multigrid, "_solve_stage", solve)
    monkeypatch.setattr(multigrid, "_result_from_carry", unconverged)
    actual = multigrid.solve_multigrid(
        VmecInput(ns_array=[3]),
        initial_state=seed,
        device="cpu",
        raise_on_max_iterations=False,
    )
    assert actual is result
    assert seen == ["runtime", "interpolate", "hot restart", "baselines"]


@pytest.mark.parametrize(
    ("device", "expected_active"), [("cpu", True), (dev.AUTO, False)]
)
def test_free_boundary_loads_mgrid_in_explicit_device_context(
    monkeypatch, device, expected_active
):
    active = False

    @contextlib.contextmanager
    def context(*_):
        nonlocal active
        active = True
        yield
        active = False

    def load(*_):
        assert active is expected_active
        raise RuntimeError("mgrid reached")

    monkeypatch.setattr(multigrid, "device_context", context)
    monkeypatch.setattr(freeboundary, "_external_field_from_input", load)
    with pytest.raises(RuntimeError, match="mgrid reached"):
        multigrid.solve_free_boundary_multigrid(
            VmecInput(lfreeb=True, mgrid_file="fake", ns_array=[3]), device=device
        )


def test_resolve_implicit_device_defaults_to_cpu(monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    res = _res(ns=35, mpol=6, ntor=6, nfp=4)  # a QH-class stage
    resolved = dev.resolve_implicit_device(dev.AUTO, res)
    if jax.default_backend() == "cpu":
        # already on CPU -> nothing to place (the implicit path stays put).
        assert resolved is None
    else:
        # on an accelerator the launch-bound Jacobian is pinned to the CPU.
        assert resolved is not None and resolved.platform == "cpu"


def test_resolve_implicit_device_honors_explicit_and_pin():
    res = _res(ns=35, mpol=6, ntor=6, nfp=4)
    # explicit device is honored (delegated to resolve_device).
    explicit = dev.resolve_implicit_device("cpu", res)
    assert explicit is not None and explicit.platform == "cpu"
    # A JAX platform pin stands the auto policy down.
    previous = jax.config.jax_platforms
    try:
        jax.config.update("jax_platforms", "cpu")
        assert dev.resolve_implicit_device(dev.AUTO, res) is None
    finally:
        jax.config.update("jax_platforms", previous)


def test_resolve_mirror_device_defaults_to_cpu_and_honors_explicit():
    resolved = dev.resolve_mirror_device(dev.AUTO)
    if jax.default_backend() == "cpu":
        assert resolved is None
    else:
        assert resolved is not None and resolved.platform == "cpu"
    explicit = dev.resolve_mirror_device("cpu")
    assert explicit is not None and explicit.platform == "cpu"


def test_device_context_is_a_nullcontext_when_placement_untouched(monkeypatch):
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: True)
    res = _res(ns=11, mpol=6, ntor=0)
    for choice in (None, dev.AUTO):
        ctx = dev.device_context(choice, res)
        assert isinstance(ctx, contextlib.nullcontext)
        with ctx:
            pass


def test_device_context_wraps_default_device_for_explicit_cpu():
    ctx = dev.device_context("cpu", _res(ns=11, mpol=6, ntor=0))
    # jax.default_device(...) returns a context manager that is not nullcontext.
    assert not isinstance(ctx, contextlib.nullcontext)
    with ctx:
        pass


def test_wout_builder_uses_state_device_context(monkeypatch):
    active = False
    target = SimpleNamespace(platform="gpu")
    state = SimpleNamespace(R_cos=SimpleNamespace(device=target))

    @contextlib.contextmanager
    def context(device):
        nonlocal active
        assert device is target
        active = True
        yield
        active = False

    def build(**_):
        assert active
        return "wout"

    monkeypatch.setattr(jax, "default_device", context)
    wrapped = wout_module._on_state_device(build)
    assert wrapped(state=state) == "wout"
    state.R_cos.device = None
    assert wout_module._on_state_device(lambda **_: "wout")(state=state) == "wout"


def test_put_numeric_leaves_preserves_metadata_and_none_contract():
    resolution = _res(ns=11, mpol=6, ntor=0)
    assert dev._placement_device(None, resolution) is None
    cpu = jax.devices("cpu")[0]
    resident = jax.device_put(np.ones(2), cpu)
    assert dev._put_numeric_leaves(resident, cpu) is resident
    moved = dev._put_numeric_leaves(
        {"array": np.ones(2), "metadata": "kept"}, cpu,
    )
    assert moved["array"].device.platform == "cpu"
    assert moved["metadata"] == "kept"


def test_put_numeric_leaves_moves_registered_partial_captures():
    target = jax.devices("cpu")[0]
    field = jax.tree_util.Partial(
        lambda scale, points: scale * points,
        jax.numpy.asarray(2.0),
    )
    moved = dev._put_numeric_leaves(field, target)
    assert jax.tree.leaves(moved)[0].device.platform == "cpu"
    np.testing.assert_allclose(moved(jax.numpy.asarray([3.0])), 6.0)


def test_put_numeric_leaves_host_stages_cross_accelerator_copy(monkeypatch):
    class Device:
        platform = "gpu"

    class Array:
        def devices(self):
            return {Device()}

        def __array__(self, dtype=None):
            return np.asarray([1.0, 2.0], dtype=dtype)

    target = Device()
    monkeypatch.setattr(dev.jax, "Array", Array)
    monkeypatch.setattr(
        dev.jax, "device_put", lambda value, device: (np.asarray(value), device)
    )
    moved, placed = dev._put_numeric_leaves(Array(), target)
    np.testing.assert_array_equal(moved, [1.0, 2.0])
    assert placed is target


def test_put_numeric_leaves_does_not_inspect_tracer_devices(monkeypatch):
    target = SimpleNamespace(platform="gpu")
    monkeypatch.setattr(dev.jax, "device_put", lambda value, _: value)
    gradient = jax.grad(
        lambda x: jax.numpy.sum(dev._put_numeric_leaves(x, target))
    )(jax.numpy.ones(2))
    np.testing.assert_array_equal(gradient, np.ones(2))


def test_free_boundary_uses_shared_device_context(monkeypatch):
    resolution = _res(ns=11, mpol=6, ntor=0)
    seen = {}

    @contextlib.contextmanager
    def fake_context(device, resolved):
        seen["context"] = (device, resolved)
        yield

    def fake_solve(inp, **kwargs):
        seen["solve"] = (inp, kwargs)
        return SimpleNamespace(result="result")

    monkeypatch.setattr(freeboundary, "device_context", fake_context)
    monkeypatch.setattr(freeboundary, "_solve_free_boundary_stage", fake_solve)
    inp = object()
    result = freeboundary.solve_free_boundary(
        inp, resolution=resolution, device="cpu", max_iterations=3
    )

    assert result == "result"
    assert seen["context"] == ("cpu", resolution)
    assert seen["solve"][0] is inp
    assert seen["solve"][1]["resolution"] is resolution
    assert seen["solve"][1]["max_iterations"] == 3
    assert freeboundary.solve_free_boundary.__kwdefaults__["device"] == dev.AUTO
    assert multigrid.solve_free_boundary_multigrid.__kwdefaults__["device"] == dev.AUTO


def test_commit_to_single_device_only_normalizes_one_shared_placement():
    loose = jax.numpy.arange(3.0)
    target = next(iter(loose.devices()))
    pinned = jax.device_put(np.ones(2), target)
    assert not loose._committed and pinned._committed
    host = np.zeros(1)
    tree = {"loose": loose, "pinned": pinned, "label": "kept", "host": host, "none": None}

    out = dev.commit_to_single_device(tree)

    assert out["loose"]._committed and out["pinned"]._committed
    assert out["loose"].sharding == loose.sharding
    np.testing.assert_array_equal(out["loose"], loose)
    np.testing.assert_array_equal(out["pinned"], pinned)
    assert out["label"] == "kept" and out["host"] is host and out["none"] is None

    scalars = {"x": 1.0, "host": host}
    assert dev.commit_to_single_device(scalars) is scalars
    mesh = jax.sharding.Mesh(np.asarray([target]), ("device",))
    named = jax.device_put(
        np.ones(2), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    )
    mixed = (loose, named)
    assert dev.commit_to_single_device(mixed) is mixed

    traced = []
    jax.make_jaxpr(
        lambda x: traced.append(dev.commit_to_single_device((x, pinned))[0] is x) or x
    )(loose)
    assert traced == [True]


def test_placement_neutral_clears_the_context_only_for_committed_jit_arguments():
    loose = jax.numpy.arange(3.0)
    target = next(iter(loose.devices()))
    pinned = jax.device_put(np.ones(2), target)

    def clears(tree):
        with jax.default_device(target):
            with dev.placement_neutral(tree):
                return jax.config.jax_default_device is None

    with jax.disable_jit(False):
        assert clears((pinned, "label"))
        assert not clears((loose, pinned))
        assert not clears({"x": 1.0})
        assert isinstance(dev.placement_neutral((loose,)), contextlib.nullcontext)
    with jax.disable_jit(True):
        assert not clears((pinned,))


def test_host_callback_is_not_pinned_across_platforms():
    """A CPU pin inside an accelerator computation is not expressible in JAX.

    ``resolve_implicit_device`` stands the implicit-gradient path down to the
    CPU on an accelerator backend.  Pinning the host callback there while the
    enclosing jit compiles for the accelerator made JAX's lowering raise
    ``tuple.index(x): x not in tuple`` -- every jitted optimization gradient on
    a GPU machine.  Same-platform pins, including the two-accelerator case the
    pin exists for, are kept.
    """
    import dataclasses

    from vmex.core import implicit as im

    class _FakeDevice:
        def __init__(self, platform: str) -> None:
            self.platform = platform

    cfg = im.make_config(VmecInput.from_file(DATA / "input.solovev"), multigrid=True)
    here = jax.default_backend()
    other = "gpu" if here != "gpu" else "tpu"

    assert im._callback_sharding(dataclasses.replace(cfg, device=None)) is None
    assert im._callback_sharding(
        dataclasses.replace(cfg, device=_FakeDevice(other))) is None
    same = im._callback_sharding(
        dataclasses.replace(cfg, device=jax.devices(here)[0]))
    assert isinstance(same, jax.sharding.SingleDeviceSharding)
def test_host_call_leaves_the_accelerator_only_for_concrete_calls(monkeypatch):
    """A concrete call on a GPU config dispatches on the CPU; a traced one cannot."""
    import dataclasses

    from vmex.core import implicit as im

    class _FakeGpu:
        platform = "gpu"

    cfg = dataclasses.replace(
        im.make_config(VmecInput.from_file(DATA / "input.solovev"), multigrid=True),
        device=_FakeGpu())
    pinned = []
    monkeypatch.setattr(im, "_device_pin", lambda _, tree: pinned.append(
        jax.config.jax_default_device) or tree)
    shape = jax.ShapeDtypeStruct((2,), jnp.float64)
    x = jnp.ones(2)
    double = lambda v: np.asarray(v) * 2.0  # noqa: E731

    np.testing.assert_array_equal(im._host_call(cfg, double, shape, x), [2.0, 2.0])
    assert pinned == [jax.devices("cpu")[0]]
    monkeypatch.setattr(im.jax, "default_backend", lambda: "gpu")
    with pytest.raises(ValueError, match="deadlock"):
        jax.jit(lambda v: im._host_call(cfg, double, shape, v))(x)
    assert len(pinned) == 1
    monkeypatch.setattr(im, "_LAST_SOLVE", {cfg: "seed solve"})
    monkeypatch.setattr(im, "_callback_sharding", lambda _: None)
    jax.jit(lambda v: im._host_call(cfg, double, shape, v))(x)


@pytest.mark.parametrize("recommended, backend, chosen", [
    ("gpu", "gpu", "gpu"), ("gpu", "tpu", None), ("cpu", "gpu", None)])
def test_free_boundary_auto_takes_the_gpu_only_when_large(
        monkeypatch, recommended, backend, chosen):
    import dataclasses
    from types import SimpleNamespace

    from vmex.core import freeboundary_implicit as fbi
    from vmex.core import implicit as im

    base = im.make_config(VmecInput.from_file(DATA / "input.solovev"), multigrid=True)
    monkeypatch.setattr(fbi.jax, "local_devices", lambda backend=None: [backend])
    monkeypatch.setattr(dev, "resolve_implicit_device", lambda *_: "cpu")
    monkeypatch.setattr(dev, "_recommendation", lambda _: (recommended, "why"))
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: False)
    monkeypatch.setattr(fbi.jax, "default_backend", lambda: backend)
    monkeypatch.setattr(fbi, "free_boundary_resolution", lambda *_, **__: base.resolution)
    monkeypatch.setattr(fbi, "_vacuum_program", lambda _: "program")
    monkeypatch.setattr(im, "make_config", lambda _, **k: dataclasses.replace(base, device=k["device"]))

    made = fbi.make_free_boundary_config(SimpleNamespace(lfreeb=True), object(), device="auto")
    assert made.implicit.device == "cpu"
    assert (made.concrete and made.concrete.implicit.device) == chosen
    if made.concrete is not None:  # the fallback map must not keep dropped configs alive
        sibling = weakref.ref(made.concrete)
        del made
        gc.collect()
        assert sibling() is None and not fbi._AUTO_OF


def test_free_boundary_auto_gpu_is_for_eager_calls_and_falls_back(monkeypatch):
    """Eager values and gradients take the GPU sibling, jit the CPU; GPU exhaustion falls back once."""
    from vmex.core import freeboundary_implicit as fbi

    gpu = type("Gpu", (), {"concrete": None})()
    cfg = type("Auto", (), {"concrete": gpu, "implicit": SimpleNamespace(device=None)})()
    seen = []

    def solve(p, f, c):
        seen.append(c)
        if c is gpu and f is not None:
            raise RuntimeError(f"INTERNAL: CpuCallback error: {f}: Out of memory")
        return p * 2.0

    monkeypatch.setattr(fbi, "_GPU_EXHAUSTED", set())
    placed = fbi._auto_placed(solve)
    assert jax.grad(lambda p: placed(p, None, cfg))(1.0) == 2.0
    jax.jit(lambda p: placed(p, None, cfg))(1.0)
    jax.vmap(lambda p: placed(p, None, cfg))(jnp.ones(2))
    assert seen == [gpu, cfg, cfg]
    with monkeypatch.context() as patch:  # AD tracers kept by a future JAX degrade to the CPU
        patch.setattr(fbi.jax.lax, "stop_gradient", lambda leaf: leaf)
        jax.grad(lambda p: placed(p, None, cfg))(1.0)
    assert seen.pop() is cfg
    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        placed(1.0, "INVALID_ARGUMENT", cfg)
    with pytest.warns(RuntimeWarning, match="GPU memory"):
        assert placed(1.0, "RESOURCE_EXHAUSTED", cfg) == 2.0
    assert placed(1.0, None, cfg) == 2.0 and seen[4:] == [gpu, cfg, cfg]


def test_free_boundary_auto_gpu_returns_results_on_the_config_device():
    """An eager solve on the GPU sibling hands its state back on ``cfg.implicit.device``.

    Objectives pair that state with ``runtime_from_params(params, cfg.implicit)``;
    left on the sibling's device, their first jitted call raised "incompatible
    devices" (without a GPU, a second host device stands in for it).
    """
    from vmex.core import freeboundary_implicit as fbi

    home, *others = jax.devices("cpu")
    gpu = ([d for d in jax.devices() if d.platform == "gpu"] or others or [None])[0]
    if gpu is None:
        pytest.skip("needs a GPU or two host devices (--xla_force_host_platform_device_count=2)")
    sibling = type("Gpu", (), {"concrete": None, "implicit": SimpleNamespace(device=gpu)})()
    cfg = type("Auto", (), {"concrete": sibling, "implicit": SimpleNamespace(device=home)})()
    placed = fbi._auto_placed(lambda p, _f, c: jax.device_put(2.0 * p, c.implicit.device))
    runtime = jax.device_put(jnp.ones(()), home)
    value, grad = jax.value_and_grad(
        lambda p: jax.jit(jnp.multiply)(placed(p, None, cfg), runtime))(jnp.ones(()))
    assert value == 2.0 and grad == 2.0


@pytest.mark.parametrize("error", ["RESOURCE_EXHAUSTED: Out of memory", "INVALID_ARGUMENT"])
def test_free_boundary_auto_gradient_falls_back_to_the_cpu(monkeypatch, error):
    from types import SimpleNamespace

    from vmex.core import freeboundary_implicit as fbi

    cpu = jax.devices("cpu")[0]
    gpu, auto = type("Gpu", (), {"implicit": SimpleNamespace(device=cpu)})(), type("Auto", (), {})()
    calls = []

    def bwd(cfg, saved, state_bar):
        calls.append(cfg)
        if cfg is gpu:
            raise RuntimeError(error)
        return jnp.ones(2), None

    monkeypatch.setattr(fbi, "_placed_bwd", bwd)
    monkeypatch.setattr(fbi, "_AUTO_OF", {gpu: auto})
    monkeypatch.setattr(fbi, "_GPU_EXHAUSTED", set())
    if error.startswith("INVALID"):
        with pytest.raises(RuntimeError, match=error):
            fbi._solve_bwd(gpu, "saved", "bar")
        return
    with pytest.warns(RuntimeWarning, match="gradient ran out of GPU memory"):
        params_bar, _ = fbi._solve_bwd(gpu, "saved", "bar")
    assert calls == [gpu, auto] and fbi._GPU_EXHAUSTED == {auto} and params_bar.devices() == {cpu}


def test_free_boundary_callbacks_use_the_host_call(monkeypatch):
    from types import SimpleNamespace

    from vmex.core import freeboundary_implicit as fbi
    from vmex.core import implicit as im

    cfg = SimpleNamespace(implicit="implicit")
    monkeypatch.setattr(fbi, "_baseline_struct", lambda _: ("rcon", "zcon"))
    monkeypatch.setattr(im, "_state_struct", lambda _: "state")
    monkeypatch.setattr(im, "_host_callable", lambda fn, _: fn)
    monkeypatch.setattr(im, "_host_call", lambda *call: call)

    for callback, host in ((fbi._callback, fbi._host_solve_and_mask),
                           (fbi._callback_status, fbi._host_solve_and_mask_status)):
        implicit, called, _, *args = callback("params", "field", cfg)
        assert (implicit, called, args) == ("implicit", host, ["params", "field"])


def test_host_callback_reuses_main_thread_executables():
    """A lane traced on the main thread is not traced again in a callback.

    JAX runs ``pure_callback`` bodies under ``default_device(cpu)``, which is
    part of the trace-cache key: without ``_on_host`` every solver lane an
    optimization's seed solve compiled was compiled again on its first trial.
    """
    from vmex.core import implicit as im

    if jax.default_backend() != "cpu":
        pytest.skip("the override is CPU-only")
    traces = []
    lane = jax.jit(lambda x: traces.append(1) or jnp.sin(x) + 1.0)
    x = jnp.arange(3.0)
    lane(x)
    host = im._host_callable(lambda cfg, v: np.asarray(lane(jnp.asarray(v))), None)
    jax.jit(lambda v: jax.pure_callback(
        host, jax.ShapeDtypeStruct(v.shape, v.dtype), v))(x).block_until_ready()
    assert len(traces) == 1


def test_free_boundary_backward_traces_like_the_forward_solve(monkeypatch):
    """The backward rule runs with no abstract mesh and committed arguments,
    as the forward anchor does, so the anchor's lanes are reused."""
    from vmex.core import freeboundary_implicit as fbi

    seen = {}
    forward = jax.sharding.get_abstract_mesh()

    def impl(cfg, saved, state_bar):
        seen["mesh"] = jax.sharding.get_abstract_mesh()
        seen["committed"] = saved[0].committed
        return state_bar

    monkeypatch.setattr(fbi, "_solve_bwd_impl", impl)
    cfg = SimpleNamespace(implicit=SimpleNamespace(device=None))
    saved, state_bar = (jnp.ones(2), jnp.ones(2)), jnp.ones(2)
    from jax._src import mesh as jax_mesh

    use_abstract_mesh = getattr(jax.sharding, "use_abstract_mesh", None) or jax_mesh.use_abstract_mesh
    with use_abstract_mesh(jax.sharding.AbstractMesh((1,), ("x",))):
        fbi._solve_bwd(cfg, saved, state_bar)
    assert seen["mesh"] == forward
    assert seen["committed"]


def test_block_jacobian_stays_on_the_gpu_backend(monkeypatch):
    """``block_jacobian`` keeps "auto" on a GPU backend; every other case is unchanged."""
    res = _res(ns=35, mpol=6, ntor=6, nfp=4)
    gpu, cpu = object(), object()
    monkeypatch.setattr(dev, "_user_selected_placement", lambda: False)
    for name in ("devices", "local_devices"):  # either listing: one process sees the same devices in both
        monkeypatch.setattr(dev.jax, name, lambda kind=None, backend=None: [gpu if "gpu" in (kind, backend) else cpu])
    for backend, want, want_block in (("gpu", cpu, gpu), ("cpu", None, None)):
        monkeypatch.setattr(dev.jax, "default_backend", lambda b=backend: b)
        assert dev.resolve_implicit_device(dev.AUTO, res) is want
        assert dev.resolve_implicit_device(dev.AUTO, res, block_jacobian=True) is want_block
