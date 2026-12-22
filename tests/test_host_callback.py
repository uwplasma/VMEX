"""The host solve behind the implicit derivatives: no deadlock, and errors as they are raised."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = """
import sys, threading, time
import jax, jax.numpy as jnp
jnp.arange(3.0).sum().block_until_ready()  # JAX starts here, before VMEX can ask for synchronous dispatch
import numpy as np
from vmex.core import freeboundary_implicit as fbi, implicit as im
from vmex.core.input import VmecInput

inp = VmecInput.from_file("examples/data/input.solovev")
cfg = im.make_config(inp)
params = im.params_from_input(inp)

class Free:
    implicit = cfg

caller, seen = threading.get_ident(), []

def slow_solve(_cfg, *_args):
    seen.append(threading.get_ident() == caller)
    print("SOLVE ON ANOTHER THREAD", not seen[-1], flush=True)
    time.sleep(1.0)  # the caller starts its operations meanwhile
    ones = np.asarray(jnp.sin(jnp.arange(4.0)) * 0.0 + 1.0)
    fill = lambda struct: jax.tree.map(lambda s: np.full(s.shape, ones[0], s.dtype), struct)
    state = im._state_struct(cfg)
    if sys.argv[1] == "status":
        return (fill(state), fill(state), np.int32(0), np.float64(1.0), np.float64(1.0))
    return (fill(state), fill(state), *fill(fbi._baseline_struct(Free)))

# An earlier operation that still runs: otherwise the CPU backend runs the callback on this thread and nothing overlaps.
busy = jax.jit(lambda a: jax.lax.fori_loop(0, 300, lambda _, b: jnp.tanh(b @ a), a))
busy(jnp.eye(300)).block_until_ready()  # compiled
running = busy(jnp.eye(300) * 0.5)
print("EARLIER WORK UNFINISHED", not running.is_ready(), flush=True)
if sys.argv[1] == "status":
    im._host_solve_and_mask_status = slow_solve
    state = im.solve_implicit_status(params, cfg)[0]
else:
    fbi._host_solve_and_mask = slow_solve
    state = fbi._callback(params, None, Free)[0]
x = jnp.ones(8)
for _ in range(200):  # more than the CPU backend lets wait at a time
    x = jnp.sin(x) + 1.0
print("DONE", float(state.R_cos[0, 0]), float(x[0]) > 0)
"""


@pytest.mark.parametrize("solve", ["status", "free"])
def test_operations_after_a_solve_cannot_block_it(solve):
    """JAX's CPU backend lets a fixed number of operations wait, and with JAX
    0.10 the host solve needs one of those places for its own operations."""
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_CPU_ENABLE_ASYNC_DISPATCH="true",
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    done = subprocess.run([sys.executable, "-c", SCRIPT, solve], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert "SOLVE ON ANOTHER THREAD False" in done.stdout and "DONE 1.0 True" in done.stdout, done.stderr[-3000:]


def test_host_call_is_direct_only_without_a_trace():
    import threading

    import jax
    import jax.numpy as jnp
    import numpy as np

    from vmex.core import implicit as im
    from vmex.core.input import VmecInput

    cfg = im.make_config(VmecInput.from_file(str(ROOT / "examples/data/input.solovev")))
    shape, x, callers = jax.ShapeDtypeStruct((2,), jnp.float64), jnp.ones(2), []

    def double(v):
        assert not isinstance(v, jax.core.Tracer)
        callers.append(threading.get_ident())
        return np.asarray(v) * 2.0

    call = lambda v: im._host_call(cfg, double, shape, v)  # noqa: E731
    np.testing.assert_array_equal(call(x), [2.0, 2.0])
    assert callers == [threading.get_ident()]
    for traced in (jax.jit(call), jax.jit(lambda v: call(x) + 0.0 * v)):  # the second hides the trace from the arguments
        assert "pure_callback" in str(jax.make_jaxpr(traced)(x))
        np.testing.assert_array_equal(traced(x), [2.0, 2.0])
    # A gradient outside jit reaches the solve with concrete arguments too, so it is direct.
    solve = jax.custom_vjp(call)
    solve.defvjp(lambda v: (call(v), None), lambda _, bar: (2.0 * bar,))
    callers.clear()
    np.testing.assert_array_equal(jax.grad(lambda v: solve(v).sum())(x), [2.0, 2.0])
    assert callers == [threading.get_ident()]
    for transform in (lambda: jax.jvp(call, (x,), (x,)), lambda: jax.vmap(call)(x[None])):
        with pytest.raises((ValueError, NotImplementedError)):  # refused by JAX, never run on tracers
            transform()

    class Broken(Exception):
        pass

    failure = Broken("as raised")

    def fail(_):
        raise failure

    with pytest.raises(Broken) as caught:
        im._host_call(cfg, fail, shape, x)
    assert caught.value is failure


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_direct_call_returns_what_the_callback_returns(explicit, committed):
    import dataclasses

    import jax
    import jax.numpy as jnp
    import numpy as np

    from vmex.core import implicit as im
    from vmex.core.input import VmecInput

    cfg = im.make_config(VmecInput.from_file(str(ROOT / "examples/data/input.solovev")))
    cfg = dataclasses.replace(cfg, device=jax.devices()[-1] if explicit else None)
    state = im._state_struct(cfg)
    shape = (state, jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.float64))
    values = jax.tree.map(lambda s: np.sin(np.arange(np.prod(s.shape), dtype=float)).reshape(s.shape), state)
    host = lambda _: (values, np.int32(3), np.float64(np.inf))  # noqa: E731
    x = jax.device_put(jnp.ones(2), jax.devices()[-1]) if committed else jnp.ones(2)
    direct = im._host_call(cfg, host, shape, x)
    with jax.default_device(cfg.device):
        callback = jax.pure_callback(host, shape, x, sharding=im._callback_sharding(cfg))
    assert jax.tree.structure(direct) == jax.tree.structure(callback)
    for a, b in zip(jax.tree.leaves(direct), jax.tree.leaves(callback)):
        assert (a.shape, a.dtype, a.weak_type, a.sharding, a.committed) == (b.shape, b.dtype, b.weak_type, b.sharding, b.committed)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.parametrize("partitioned", [False, True])
def test_arguments_on_two_devices_give_usable_results(partitioned):
    import dataclasses

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from vmex.core import implicit as im
    from vmex.core.input import VmecInput

    if len(jax.devices()) < 2:
        pytest.skip("needs two devices (--xla_force_host_platform_device_count=2)")
    cfg = dataclasses.replace(
        im.make_config(VmecInput.from_file(str(ROOT / "examples/data/input.solovev"))), device=None)
    spec = PartitionSpec("d") if partitioned else PartitionSpec()
    x = jax.device_put(jnp.ones(2), NamedSharding(Mesh(np.array(jax.devices()[:2]), ("d",)), spec))
    out = im._host_call(cfg, lambda v: np.arange(3.0) * np.asarray(v).sum(), jax.ShapeDtypeStruct((3,), jnp.float64), x)
    np.testing.assert_array_equal(out + 1.0, [1.0, 3.0, 5.0])
