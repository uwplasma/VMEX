"""Focused placement tests for the public implicit-differentiation API."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest

from vmex.core import implicit as im
from vmex.core import optimize as opt
from vmex.core import setup as setup_mod
from vmex.core.device import AUTO
from vmex.core.input import VmecInput


class _Stop(Exception):
    pass


def _device(kind):
    try:
        return jax.devices(kind)[0]
    except RuntimeError:
        pytest.skip(f"{kind.upper()} unavailable")


def _platforms(params):
    def platform(array):
        device = array.device
        return (device() if callable(device) else device).platform

    return {platform(leaf) for leaf in jax.tree.leaves(params)}


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_params_from_input_honors_explicit_device(kind):
    params = im.params_from_input(VmecInput(), device=_device(kind))
    assert _platforms(params) == {kind}


@pytest.mark.parametrize("requested", [AUTO, None, "cpu"])
def test_run_forwards_device_when_constructing_params(monkeypatch, requested):
    seen = []

    def params_from_input(inp, *, device=None):
        seen.append(device)
        raise _Stop

    monkeypatch.setattr(im, "params_from_input", params_from_input)
    with pytest.raises(_Stop):
        im.run(VmecInput(), device=requested)
    assert seen == [requested]


def test_omitted_implicit_device_follows_jax(monkeypatch):
    seen = []

    def params_from_input(inp, *, device=None):
        seen.append(device)
        raise _Stop

    monkeypatch.setattr(im, "params_from_input", params_from_input)
    with pytest.raises(_Stop):
        im.run(VmecInput())
    assert seen == [None]


def test_run_preserves_supplied_params_for_auto_and_none(monkeypatch):
    params = im.params_from_input(VmecInput(), device="cpu")

    def solve_implicit(got, cfg):
        assert got is params
        raise _Stop

    monkeypatch.setattr(im, "solve_implicit", solve_implicit)
    for requested in (AUTO, None):
        with pytest.raises(_Stop):
            im.run(VmecInput(), params, device=requested)


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_run_places_supplied_params_on_requested_device(monkeypatch, kind):
    requested = _device(kind)
    inp = VmecInput()
    params = im.params_from_input(inp, device="cpu")

    def solve_implicit(got, cfg):
        assert _platforms(got) == {kind}
        raise _Stop

    monkeypatch.setattr(im, "solve_implicit", solve_implicit)
    with pytest.raises(_Stop):
        im.run(inp, params, device=requested)


def test_least_squares_places_params_on_jacobian_device(monkeypatch):
    requested = _device("cpu")
    seen = []

    def params_from_input(inp, *, device=None):
        seen.append(device)
        raise _Stop

    monkeypatch.setattr(im, "params_from_input", params_from_input)
    with pytest.raises(_Stop):
        opt.least_squares(
            [(opt.aspect_ratio, 4.0, 1.0)], VmecInput(), jac="implicit",
            device=requested,
        )
    assert seen == [requested]


def test_second_device_placement_and_gradient_no_outer_context(tmp_path):
    """Full-fidelity second-device audit on forced host devices (subprocess —
    the device-count flag must precede JAX init).  cpu:1 stands in for the
    second accelerator; caches are warmed by a default-device pass first
    (the poisoning order), then with NO outer context the second-device pass
    asserts: every state/runtime/gradient leaf committed to device 1
    (identity, not platform); ``value_and_grad`` matches the default device
    and is nonzero; a derived diagnostic stays finite; ``device="auto"``
    preserves the supplied parameters' committed home."""
    import os
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "second_device_audit.py"
    script.write_text(textwrap.dedent("""
        import jax
        import numpy as np
        import vmex
        print("VMEX-AT", __import__("pathlib").Path(vmex.__file__).resolve().parents[1])
        from vmex.core import implicit as im
        from vmex.core import optimize
        from vmex.core.input import VmecInput

        inp = VmecInput.from_file("examples/data/input.solovev")
        dev0, dev1 = jax.devices("cpu")[:2]

        def strays(tree, home):
            bad = set()
            for leaf in jax.tree.leaves(tree):
                if hasattr(leaf, "devices"):
                    ds = {str(d) for d in leaf.devices()}
                    if ds != {str(home)}:
                        bad |= ds
            return bad

        # default-device pass FIRST: warms every device-blind cache the way
        # a CPU-then-accelerator audit does
        p0 = im.params_from_input(inp, device=dev0)
        v0, g0 = jax.value_and_grad(lambda p: im.run(
            inp, p, ftol=1e-11, max_iterations=600, device=dev0).wb)(p0)

        p1 = im.params_from_input(inp, device=dev1)
        v1, g1 = jax.value_and_grad(lambda p: im.run(
            inp, p, ftol=1e-11, max_iterations=600, device=dev1).wb)(p1)
        s1 = im.run(inp, p1, ftol=1e-11, max_iterations=600, device=dev1)
        well = float(np.asarray(optimize.magnetic_well(s1.state, s1.runtime)))
        s1a = im.run(inp, p1, ftol=1e-11, max_iterations=600, device="auto")

        assert not strays(s1.state, dev1), strays(s1.state, dev1)
        assert not strays(s1.runtime, dev1), strays(s1.runtime, dev1)
        assert not strays(g1, dev1), strays(g1, dev1)
        assert not strays(s1a.state, dev1) and not strays(s1a.runtime, dev1)
        gr0 = float(np.asarray(g0.rbc)[inp.ntor, 1])
        gr1 = float(np.asarray(g1.rbc)[inp.ntor, 1])
        assert gr1 != 0.0, "second-device gradient collapsed to zero"
        np.testing.assert_allclose(gr1, gr0, rtol=1e-9)
        np.testing.assert_allclose(float(v1), float(v0), rtol=1e-12)
        assert np.isfinite(well), "derived diagnostic went non-finite"

        # With no carried device (JAX_PLATFORMS set on a GPU host) the
        # forward solve still places its own state, possibly on another
        # device than the parameters; the refinement must rehome it.
        import dataclasses
        solve = im._host_solve

        def solve_elsewhere(cfg, params):
            result = solve(cfg, params)
            return dataclasses.replace(result, state=jax.device_put(result.state, dev1))

        im._host_solve = solve_elsewhere
        moved = im.run(inp, im.params_from_input(inp, device=dev0), ftol=1e-11,
                       max_iterations=600, device=None)
        np.testing.assert_allclose(float(moved.wb), float(v0), rtol=1e-12)
        print("SECOND-DEVICE AUDIT OK")
    """))
    env = dict(os.environ)
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "")
                        + " --xla_force_host_platform_device_count=2")
    env["JAX_ENABLE_X64"] = "1"
    repo = str(Path(__file__).resolve().parents[1])
    # `python script.py` puts the SCRIPT's directory (tmp) on sys.path, not
    # the cwd — without this the child imports whatever vmex happens to be
    # installed (review found it picking up an older editable checkout).
    # Prepend this exact checkout and assert the child really used it.
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=repo, env=env,
        # 1800: the audit subprocess cold-imports jax and compiles the
        # implicit solve from scratch; ~25 s on a developer machine but
        # measured >600 s on a busy 4-core hosted runner sharing the shard
        # with three coverage workers (two c1 failures were exactly this
        # cap expiring).  The generous cap only bounds a genuine hang.
        capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "SECOND-DEVICE AUDIT OK" in proc.stdout
    assert f"VMEX-AT {repo}" in proc.stdout, proc.stdout[-500:]


def test_jit_value_and_grad_first_call_matches_eager():
    # The first outer-jit call builds the runtime template and packing tables
    # inside the trace; they must come out concrete and match eager.
    inp = VmecInput.from_file("examples/data/input.solovev")
    p0 = im.params_from_input(inp)

    def f(p):
        return im.run(inp, p, ftol=1e-12, max_iterations=2000).wb

    # Cold host caches: the traced first call must populate them itself.
    im._template_runtime.cache_clear()
    im._PACK_TABLE_CACHE.clear()
    setup_mod._setup_lane.cache_clear()
    v_jit, g_jit = jax.jit(jax.value_and_grad(f))(p0)
    for leaf in jax.tree.leaves(list(im._PACK_TABLE_CACHE.values())):
        assert not isinstance(leaf, jax.core.Tracer)

    v_eager, g_eager = jax.value_and_grad(f)(p0)
    np.testing.assert_allclose(float(v_jit), float(v_eager), rtol=1e-12)
    for a, b in zip(jax.tree.leaves(g_jit), jax.tree.leaves(g_eager)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-8, atol=1e-12)
    assert any(np.any(np.asarray(a) != 0.0) for a in jax.tree.leaves(g_jit))


def test_device_pin_under_jit_keeps_home_constants_concrete():
    """A traced runtime keeps its p-independent arrays (the radial grid) concrete.

    DKX's bootstrap rows read ``rt.setup.s_full`` on the host; a staged
    ``device_put`` of that constant raised TracerArrayConversionError on a GPU.
    """
    from types import SimpleNamespace

    cfg = SimpleNamespace(device=_device("cpu"))
    s_full = jax.device_put(np.linspace(0.0, 1.0, 5), cfg.device)

    def pinned(x):
        grid, value = im._device_pin(cfg, (s_full, x))
        assert grid is s_full and isinstance(value, jax.core.Tracer)
        return value * np.asarray(grid)

    np.testing.assert_array_equal(jax.jit(pinned)(np.ones(5)), np.linspace(0.0, 1.0, 5))



@pytest.mark.parametrize("backend, recommended, full, expected", [
    ("gpu", "gpu", False, ["gpu1", AUTO]),        # seeded on the config's GPU, cold rung on auto
    ("gpu", "gpu", True, ["gpu1", AUTO, AUTO]),   # a full GPU reruns the seeded rung on auto
    ("gpu", "cpu", False, [AUTO, AUTO]),           # small grids keep auto's CPU choice
    ("cpu", "gpu", False, [AUTO, AUTO]),           # CPU-only machine: unchanged
])
def test_seeded_trial_solve_device(monkeypatch, backend, recommended, full, expected):
    """Inside the CPU-pinned callback a seeded trial solve takes the GPU auto would pick outside it."""
    import dataclasses
    from types import SimpleNamespace

    gpus = [SimpleNamespace(platform="gpu", name=f"gpu{i}") for i in range(2)]
    devices = []

    @dataclasses.dataclass(frozen=True)
    class Result:
        converged: bool
        fsqr: float = 1e-13
        fsqz: float = 0.0
        fsql: float = 0.0
        iterations: int = 10
        state: None = None
        fsq_history: np.ndarray = dataclasses.field(default_factory=lambda: np.full((10, 6), 1e-6))

    def fake_solve(_inp, _resolution, *, initial_state, device, **_kwargs):
        devices.append(getattr(device, "name", device))
        if full and device != AUTO:
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
        return Result(converged=initial_state is None)

    monkeypatch.setattr(im, "solve", fake_solve)
    monkeypatch.setattr(im, "input_with_params", lambda inp, params: inp)
    monkeypatch.setattr(im.jax, "default_backend", lambda: backend)
    monkeypatch.setattr(im.jax, "local_devices", lambda backend=None: gpus)
    monkeypatch.setattr(im, "recommended_device", lambda resolution: recommended)
    monkeypatch.setattr(im, "_placement_device", lambda device, resolution: None)
    monkeypatch.setattr(im, "_GPU_FULL_SEEN", [])

    class Config(SimpleNamespace):  # weak-referenceable, like ImplicitConfig
        __hash__ = object.__hash__

    cfg = Config(inp=None, hot_restart=True, multigrid=False, resolution=None, device=gpus[1],
                 ftol=1e-12, max_iterations=10, mode=None, lconm1=True)
    im._HOT_CACHE[cfg] = "warm"
    im._host_solve(cfg, {"leaf": np.zeros(1)})
    assert devices == expected
    assert im._TRIAL_GPU.get(cfg) is (gpus[1] if expected[0] == "gpu1" and not full else None)


@pytest.mark.parametrize("requested, pinned", [("cpu", True), (AUTO, False)])
def test_run_records_an_explicit_cpu_for_the_forward_solve(monkeypatch, requested, pinned):
    seen = []
    canonical = im._canonical_config

    def recording(cfg):
        seen.append(cfg.forward_device)
        return canonical(cfg)

    def params_from_input(inp, *, device=None):
        raise _Stop

    monkeypatch.setattr(im, "_canonical_config", recording)
    monkeypatch.setattr(im, "params_from_input", params_from_input)
    with pytest.raises(_Stop):
        im.run(VmecInput(), device=requested)
    assert (seen[-1] == jax.devices("cpu")[0]) if pinned else seen[-1] is None


def test_requested_cpu_names_only_an_explicit_cpu():
    """``device="cpu"`` (or a CPU ``jax.Device``) pins the forward solve; auto, None and GPUs do not."""
    from types import SimpleNamespace

    cpu = jax.devices("cpu")[0]
    assert im._requested_cpu("cpu") == cpu and im._requested_cpu(" CPU ") == cpu
    assert im._requested_cpu(cpu) is cpu
    for request in (AUTO, None, "gpu", SimpleNamespace(platform="gpu")):
        assert im._requested_cpu(request) is None


def test_explicit_cpu_keeps_seeded_trial_solves_on_the_cpu(monkeypatch):
    """On a GPU box an explicit ``device="cpu"`` sends every rung to the CPU, seeded ones included."""
    import dataclasses
    from types import SimpleNamespace

    cpu = jax.devices("cpu")[0]
    devices = []

    @dataclasses.dataclass(frozen=True)
    class Result:
        converged: bool
        fsqr: float = 1e-13
        fsqz: float = 0.0
        fsql: float = 0.0
        iterations: int = 10
        state: None = None
        fsq_history: np.ndarray = dataclasses.field(default_factory=lambda: np.full((10, 6), 1e-6))

    def fake_solve(_inp, _resolution, *, initial_state, device, **_kwargs):
        devices.append(device)
        return Result(converged=initial_state is None)

    monkeypatch.setattr(im, "solve", fake_solve)
    monkeypatch.setattr(im, "input_with_params", lambda inp, params: inp)
    monkeypatch.setattr(im.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(im, "recommended_device", lambda resolution: "gpu")

    class Config(SimpleNamespace):  # weak-referenceable, like ImplicitConfig
        __hash__ = object.__hash__

    cfg = Config(inp=None, hot_restart=True, multigrid=False, resolution=None, device=cpu,
                 forward_device=cpu, ftol=1e-12, max_iterations=10, mode=None, lconm1=True)
    im._HOT_CACHE[cfg] = "warm"
    im._host_solve(cfg, {"leaf": np.zeros(1)})
    assert devices == [cpu, cpu]
