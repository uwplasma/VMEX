"""Implicit-differentiation gradient tests for ``vmex.core.implicit``.

Self-referential against central finite differences through the full host
solver: the traceable parameter map reproduces ``prepare_runtime`` exactly;
the residual vanishes at the fixed point; solovev (ns=11, ftol=1e-14)
gradients match central FD to rtol <= 1e-6; the adjoint GMRES converges
(< 1e-10) within ~300 matvecs on the preconditioned formulation but not on
raw force; li383 3D ``d(wb)/d(RBC(0,1))`` matches FD to rtol 2e-4 (measured
FD noise floor ~3e-5); the gradient is iteration-policy independent;
solver-sensitive metrics (iota_edge, DMerc, jdotb, D_R) match the
*frozen-path* FD where a naive re-solve FD sign-flips; typed errors relay
through the callback; and the multigrid lane is FD-validated directly.

FD steps: central differences with the same ftol/iteration policy on both
sides, disk-cached per (case, parameter, step, ftol); chosen so truncation
~ h^2 sits above solver-termination noise ~ eps_wb / h: solovev h = 3e-5
(boundary), 1e-5 (phiedge), 1e-4 (pres_scale); li383 h = 4e-4 (boundary).

Sections 5-9 (li383 through multigrid) run from
``test_implicit_grad_fd.py`` so the pull-request lanes fit their time cap.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from vmex.core import implicit as im
from vmex.core import solver
from vmex.core import stability as stab
from vmex.core.errors import AdjointSolveError
from vmex.core.input import VmecInput

from tests.conftest import result_cache

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
# Host solves as the implicit path runs them: the m=1 constrained family held.
_held_solve = im._holding_m1(solver.solve)


def _beside_params(state):
    """The host solve's state on the default device, where the parameters are.

    A small deck solves on the CPU under ``auto``; on a GPU host the fixtures'
    parameters are on the GPU.
    """
    return jax.device_put(state, jax.local_devices()[0])


@pytest.fixture(autouse=True)
def _release_jax_caches_in_full_matrix():
    """Full-lane sweeps accumulate executable caches until the hosted CI
    worker is memory-evicted (happened twice); release after each test in
    the full matrix only — the ordinary lanes keep their compile reuse."""
    yield
    if os.environ.get("RUN_FULL"):
        jax.clear_caches()
        gc.collect()

CASES = {
    "solovev": dict(ftol=1e-14, max_iterations=2000),
    "li383_low_res": dict(ftol=1e-13, max_iterations=6000),
}


# ---------------------------------------------------------------------------
# helpers: cached FD solves through the host solver
# ---------------------------------------------------------------------------


def _fd_cache() -> Path:
    return result_cache("implicit_grad") / "fd_held_m1_n0.pkl"


def _load_cache() -> dict:
    if _fd_cache().exists():
        try:
            with _fd_cache().open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            return {}
    return {}


def _store_cache(cache: dict) -> None:
    try:
        with _fd_cache().open("wb") as fh:
            pickle.dump(cache, fh)
    except OSError:
        pass


def _perturb(p0: im.ImplicitParams, field: str, idx, h: float) -> im.ImplicitParams:
    value = getattr(p0, field)
    if idx is None:
        return dataclasses.replace(p0, **{field: value + h})
    arr = np.asarray(value).copy()
    arr[idx] += h
    return dataclasses.replace(p0, **{field: jnp.asarray(arr)})


def _outputs(name: str, inp: VmecInput, cfg, params) -> dict:
    """Host solve at ``params`` -> derived scalars (identical policy always)."""
    result = _held_solve(
        im.input_with_params(inp, params), cfg.resolution,
        ftol=cfg.ftol, max_iterations=cfg.max_iterations, mode="cli",
    )
    assert result.converged
    rt = im.runtime_from_params(params, cfg)
    wb, wp = im.mhd_energy(result.state, rt)
    return dict(wb=float(wb), wp=float(wp),
                aspect=float(im.aspect_ratio(result.state, rt)))


def _fd(name: str, inp: VmecInput, cfg, p0, field: str, idx, h: float) -> dict:
    """Central FD of every derived scalar, disk-cached per (case, dof, h)."""
    cache = _load_cache()
    out = {}
    for sign in (+1.0, -1.0):
        key = (name, field, None if idx is None else tuple(np.atleast_1d(idx)),
               float(sign * h), float(cfg.ftol), int(cfg.resolution.ns))
        if key not in cache:
            cache[key] = _outputs(name, inp, cfg, _perturb(p0, field, idx, sign * h))
            _store_cache(cache)
        out[sign] = cache[key]
    return {k: (out[+1.0][k] - out[-1.0][k]) / (2.0 * h) for k in out[+1.0]}


def _tnorm(tree) -> float:
    return float(np.sqrt(sum(float(jnp.vdot(a, a)) for a in jax.tree.leaves(tree))))


def _tree_dot(left, right) -> float:
    return float(sum(jnp.vdot(a, b) for a, b in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True)))


def _compiles_during(fn) -> list[str]:
    """Run ``fn`` under ``jax_log_compiles``; return the compile messages."""
    import logging

    compiles: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Compiling "):
                compiles.append(message.split(" with global shapes")[0])

    handler = _Handler()
    logger = logging.getLogger("jax")
    previous_level = logger.level
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        fn()
    finally:
        jax.config.update("jax_log_compiles", False)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    return compiles


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=list(CASES), ids=list(CASES))
def case(request):
    name = request.param
    inp = VmecInput.from_file(str(DATA_DIR / f"input.{name}"))
    cfg = im.make_config(inp, **CASES[name])
    p0 = im.params_from_input(inp)
    result = _held_solve(inp, cfg.resolution, ftol=cfg.ftol,
                          max_iterations=cfg.max_iterations, mode="cli")
    rt = im.runtime_from_params(p0, cfg)
    state = _beside_params(result.state)
    mask = im._dof_mask(state, rt, cfg)
    return name, inp, cfg, p0, state, rt, mask


@pytest.fixture(scope="module")
def solovev(request):
    name = "solovev"
    inp = VmecInput.from_file(str(DATA_DIR / f"input.{name}"))
    cfg = im.make_config(inp, **CASES[name])
    p0 = im.params_from_input(inp)
    result = _held_solve(inp, cfg.resolution, ftol=cfg.ftol,
                          max_iterations=cfg.max_iterations, mode="cli")
    rt = im.runtime_from_params(p0, cfg)
    state = _beside_params(result.state)
    mask = im._dof_mask(state, rt, cfg)
    return name, inp, cfg, p0, state, rt, mask


# ---------------------------------------------------------------------------
# 1. the differentiable parameter map reproduces the host setup exactly
# ---------------------------------------------------------------------------


def test_runtime_from_params_matches_run_setup(case):
    name, inp, cfg, p0, _, rt_p, _ = case
    rt_ref = solver.prepare_runtime(inp, cfg.resolution, ftol=cfg.ftol,
                                    max_iterations=cfg.max_iterations)
    for f in dataclasses.fields(type(rt_ref.setup)):
        a = getattr(rt_ref.setup, f.name)
        b = getattr(rt_p.setup, f.name)
        if isinstance(a, (bool, int)):
            assert a == b, f"{name}: setup.{f.name}"
            continue
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-13,
            err_msg=f"{name}: setup.{f.name}")
    np.testing.assert_allclose(np.asarray(rt_ref.rcon0), np.asarray(rt_p.rcon0),
                               rtol=0.0, atol=1e-15, err_msg=f"{name}: rcon0")
    np.testing.assert_allclose(np.asarray(rt_ref.zcon0), np.asarray(rt_p.zcon0),
                               rtol=0.0, atol=1e-15, err_msg=f"{name}: zcon0")


@pytest.mark.parametrize("source", [0, 5, 9])
def test_raw_residual_jvp_is_exactly_nearest_neighbor(solovev, source):
    """A one-surface tangent has no raw-force response beyond adjacent rows."""
    _, _, cfg, p0, state, _, mask = solovev
    P = im._dof_projector(cfg, mask)
    z_star = P(state)
    tangent = jax.tree.map(
        lambda active: jnp.zeros_like(active).at[source].set(active[source]),
        mask,
    )
    F = im.residual_fn(cfg, state, mask, formulation="raw")
    response = jax.jvp(lambda z: F(z, p0), (z_star,), (tangent,))[1]
    keep = jnp.abs(jnp.arange(cfg.resolution.ns) - source) <= 1
    local_max = 0.0
    for value in jax.tree.leaves(response):
        assert float(jnp.max(jnp.abs(jnp.where(keep[:, None], 0.0, value)))) == 0.0
        local_max = max(local_max, float(jnp.max(jnp.abs(value[keep]))))
    assert local_max > 0.0


def test_three_surface_raw_kernel_matches_global_nonlinear_rows(case):
    """The local nonlinear chain reproduces every row with a complete halo."""
    _, _, cfg, p0, state, rt, mask = case
    ns = cfg.resolution.ns
    P = im._dof_projector(cfg, mask)
    edge = im._edge_mask(cfg)
    z_star = P(state)
    key = jax.random.key(13)
    noise = jax.tree.map(
        lambda a: 1e-5 * a * jax.random.normal(
            key, a.shape, dtype=jnp.asarray(a).dtype
        ),
        mask,
    )
    z = jax.tree.map(jnp.add, z_star, noise)
    x = im._assemble(z, rt, state, P, edge)
    full = im.residual_fn(cfg, state, mask, formulation="raw")(z, p0)

    segments = ((0, (0, 1)), (max(0, ns // 2 - 1), (1,)), (ns - 3, (1, 2)))
    for start, rows in segments:
        window = jax.tree.map(lambda a: a[start:start + 3], x)
        local = im._raw_residual_segment(
            window, rt, jnp.asarray(start), axis_closure=(start == 0)
        )
        embedded = jax.tree.map(
            lambda a, whole: jnp.zeros_like(whole).at[start:start + 3].set(a),
            local, full,
        )
        projected = P(embedded)
        for name, actual, expected in zip(
            im._STATE_FIELDS, jax.tree.leaves(projected),
            jax.tree.leaves(full), strict=True
        ):
            np.testing.assert_allclose(
                np.asarray(actual)[start + np.asarray(rows)],
                np.asarray(expected)[start + np.asarray(rows)],
                rtol=2e-12, atol=2e-12,
                err_msg=f"{name}, segment {start}, local rows {rows}",
            )


# ---------------------------------------------------------------------------
# 2. the implicit residual vanishes at the converged fixed point
# ---------------------------------------------------------------------------


def test_residual_zero_at_fixed_point(case):
    name, inp, cfg, p0, x_star, rt, mask = case
    assert _mask_bit_ident(mask, im._fixed_boundary_dof_mask(cfg)), (
        f"{name}: analytic fixed-boundary support differs from the VJP oracle"
    )
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, jax.lax.stop_gradient(x_star), mask)
    r0 = _tnorm(F(P(x_star), p0))

    # reference scale: the residual at a small but macroscopic perturbation
    delta = jax.tree.map(lambda a: a * (1.0 + 1e-3), x_star)
    r1 = _tnorm(F(P(delta), p0))
    assert r1 > 0.0
    assert r0 < 1e-4 * r1, f"{name}: |F(x*)| = {r0:.3e} vs |F(x*+d)| = {r1:.3e}"


# ---------------------------------------------------------------------------
# 2b. the dof mask is a structural invariant -> memoized by structural key
# ---------------------------------------------------------------------------


def _mask_bit_ident(a, b) -> bool:
    return all(np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)))
               for f in im._STATE_FIELDS)


def test_residual_lane_reuses_one_executable_across_trial_boundaries(solovev):
    """Same-shape residuals from different frozen states share one program.

    residual_fn used to return a fresh per-call ``@jax.jit`` closure that
    baked ``frozen`` and the dof mask in as constants, so every trial
    boundary of an optimization campaign recompiled it — five compilations
    and more than half the wall time of a steady-state F7 campaign step in
    the committed baseline. The lane is keyed on the (held) config and leaf
    shapes only; new same-shape values must be cache hits.
    """
    import logging

    _name, _inp, cfg, p0, x_star, _rt, mask = solovev
    compiles: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if (message.startswith("Compiling ")
                    and "_preconditioned_residual_lane" in message):
                compiles.append(message)

    handler = _Handler()
    logger = logging.getLogger("jax")
    previous_level = logger.level
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        jax.clear_caches()
        z = im._dof_projector(cfg, mask)(x_star)
        base = jax.block_until_ready(
            im.residual_fn(cfg, x_star, mask)(z, p0))
        after_first = len(compiles)
        # Additive: a multiplicative bump is inert on the zero blocks.
        trial_frozen = jax.tree.map(lambda a: a + 1.0e-6, x_star)
        trial = jax.block_until_ready(
            im.residual_fn(cfg, trial_frozen, mask)(z, p0))
    finally:
        jax.config.update("jax_log_compiles", False)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    assert after_first == 1
    assert len(compiles) == 1, "a new frozen state recompiled the residual"
    for leaf in jax.tree.leaves(base) + jax.tree.leaves(trial):
        assert np.all(np.isfinite(leaf))
    # The frozen state genuinely flows as data, not as a baked-in constant.
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(base), jax.tree.leaves(trial)))


def test_repeated_same_shape_gradients_do_not_recompile(solovev):
    """A warm un-jitted ``jax.grad`` repeat reuses every executable.

    The host-eager backward used to hand ``solvax.gcrot`` a fresh closure
    over each call's linearization residuals, so every repeat recompiled the
    staged Krylov ``jit(while)`` — 5.4-6.5 s per repeat, most of the
    measured F11 warm-gradient stage — and each ``run`` re-staged an
    identity-keyed ``jit(pure_callback)``.  The adjoint solve is now one
    module-level executable keyed on the canonical config
    (``_adjoint_gcrot_core``) and the callback callable is memoized per
    config, so a same-shape repeat must compile nothing.
    """
    _name, inp, cfg, p0, _x_star, _rt, _mask = solovev

    def gradient():
        jax.block_until_ready(jax.grad(
            lambda p: im.run(inp, p, ftol=cfg.ftol,
                             max_iterations=cfg.max_iterations).wb)(p0))

    gradient()  # warm-up: the first evaluation may compile freely
    compiles = _compiles_during(gradient)
    assert compiles == [], f"warm gradient repeat recompiled: {compiles}"


def test_enforce_adjoint_stats_typed_error_policy(solovev):
    """The staged core's convergence certificate keeps the typed-error
    contract: concrete unaccepted stats raise :class:`AdjointSolveError`
    carrying the iteration/residual evidence (end-to-end with a starved
    Krylov budget on the two-device rig in ``test_gpu_ci.py``), accepted
    stats pass, and traced stats are a no-op — there the core has already
    NaN-poisoned the returned lambda."""
    _name, _inp, cfg, _p0, _x_star, _rt, _mask = solovev
    bad = im._AdjointStats(
        residual_norm=jnp.asarray(2.0e-3), iterations=jnp.asarray(7),
        converged=jnp.asarray(False), tolerance=jnp.asarray(1.0e-9))
    with pytest.raises(AdjointSolveError) as caught:
        im._enforce_adjoint_stats(cfg, bad)
    assert caught.value.iterations == 7
    assert caught.value.residual_norm == 2.0e-3
    assert caught.value.tolerance == 1.0e-9
    im._enforce_adjoint_stats(cfg, bad._replace(converged=jnp.asarray(True)))
    jax.jit(lambda stats: im._enforce_adjoint_stats(cfg, stats))(bad)


def test_block_adjoint_is_the_exact_transpose_of_the_block_tangent(solovev):
    """The reverse rule's multiplier is exact and is the transpose of the raw tangent.

    ``_adjoint_block_core`` solves ``(dF_raw/dz)^T mu = P gbar`` with the
    transposed block factors refined once: its residual, measured here with an
    independent raw pullback, is at round-off.  The pullback it feeds is the
    transpose of the raw block tangent (the Jacobian lane's uncorrected
    columns), so for random state cotangents and parameter directions the
    reverse and forward dot products agree, under jit.  A tangent certified in
    the preconditioned formulation differs from both by the anchor's residual,
    not by solver error.  Both sides linearize at the lane's own anchor (the
    refined state and structural mask of ``solve_implicit_with_aux``), not at
    the fixture's unrefined host state.
    """
    _name, _inp, cfg, p0, _host_state, _rt, _mask = solovev
    x_star, mask = im.solve_implicit_with_aux(p0, cfg)
    rng = np.random.default_rng(7)
    cotangent, direction = (
        jax.tree.map(lambda a: jnp.asarray(rng.standard_normal(np.shape(a))), tree)
        for tree in (x_star, p0))
    P = im._dof_projector(cfg, mask)
    z_star, b = P(x_star), P(cotangent)
    mu, stats = im._adjoint_block_core(p0, z_star, x_star, mask, b, cfg.adjoint_tol, cfg)
    raw = im.residual_fn(cfg, x_star, mask, formulation="raw")
    pullback = jax.vjp(lambda z: raw(z, p0), z_star)[1]
    defect = _tnorm(jax.tree.map(jnp.subtract, b, P(pullback(mu)[0]))) / _tnorm(b)
    gradient = jax.jit(lambda p: jax.vjp(
        lambda q: im.solve_implicit(q, cfg), p)[1](cotangent)[0])(p0)
    system = im._raw_block_system(p0, cfg, x_star, mask, im._active_state_fields(cfg), 4)
    rhs = jax.tree.map(jnp.negative, jax.jvp(lambda q: raw(z_star, q), (p0,), (direction,))[1])
    dz = im._raw_block_apply(system, rhs)  # the band, refined once on the full raw JVP
    dz = jax.tree.map(jnp.add, dz, im._raw_block_apply(system, jax.tree.map(
        jnp.subtract, rhs, jax.jvp(lambda z: raw(z, p0), (z_star,), (dz,))[1])))
    tangent = jax.jvp(
        lambda z, q: im._assemble(z, im.runtime_from_params(q, cfg), x_star, P, im._edge_mask(cfg)),
        (z_star, p0), (P(dz), direction))[1]
    assert bool(stats.converged) and defect <= 1e-10
    reverse = sum(float(jnp.vdot(g, t)) for g, t in
                  zip(jax.tree.leaves(gradient), jax.tree.leaves(direction)))
    forward = sum(float(jnp.vdot(c, s)) for c, s in
                  zip(jax.tree.leaves(cotangent), jax.tree.leaves(tangent)))
    assert abs(reverse - forward) <= 1e-10 * abs(forward)


def _cancelling_block_system(ns=5, bs=2):
    """A block-tridiagonal raw Jacobian whose diagonal blocks nearly cancel.

    Each diagonal block is ``[[1, 1], [1, 1 + 1e-9]]``, so ``J^T mu`` with
    ``mu = (1, -1)`` is 1e-9 against the 2 that the products add up from: the
    adjoint of an objective that is stationary at the equilibrium (``wb``).
    Plain arrays stand in for the spectral state.
    """
    eye = jnp.eye(bs)
    near = jnp.array([[1.0, 1.0], [1.0, 1.0 + 1.0e-9]])
    diagonal = jnp.tile(near, (ns, 1, 1))
    lower = jnp.zeros((ns, bs, bs)).at[1:].set(1.0e-12 * eye)
    upper = jnp.zeros((ns, bs, bs)).at[:-1].set(1.0e-12 * eye)
    ones = jnp.ones((ns, bs))
    identity = lambda tree: tree  # noqa: E731
    system = im._RawBlockSystem(
        im.block_thomas_factor(lower, diagonal, upper), identity, identity, identity,
        None, None, None, None, lower, diagonal, upper, ones, ones)

    def pullback(mu):
        return im.block_tridiag_matvec(
            jnp.zeros_like(upper).at[1:].set(jnp.swapaxes(upper[:-1], -1, -2)),
            jnp.swapaxes(diagonal, -1, -2),
            jnp.zeros_like(lower).at[:-1].set(jnp.swapaxes(lower[1:], -1, -2)), mu)

    return system, pullback, jnp.tile(jnp.array([1.0, -1.0]), (ns, 1))


def test_block_adjoint_acceptance_stops_at_the_roundoff_of_the_residual():
    """A block adjoint at round-off is accepted however small its rhs is.

    ``adjoint_tol = 1e-11`` once rejected the adjoint of ``wb`` (nfp2_QA, ns 31:
    residual 2.8e-15 against ``10 tol ||b|| = 2.8e-16``) and the GCROT fallback
    then stalled for 30,000 iterations.  The acceptance now has a floor at
    10 eps ``|| |J|^T |mu| ||``.  A multiplier that solves the wrong system
    still misses it.
    """
    system, exact, mu_true = _cancelling_block_system()
    b = exact(mu_true)

    def pullback(mu):  # the raw VJP carries round-off of the size of its terms
        return exact(mu) + 1.0e-16 * jnp.ones_like(mu)

    cfg = SimpleNamespace(adjoint_tol=1.0e-11)
    mu, residual, tolerance = im._block_adjoint(system, pullback, b, cfg, 1.0e-11)
    # the rhs is 1e-9 against products of 2: the old relative test could not pass
    assert float(residual) > im._ADJOINT_RESIDUAL_SLACK * 1.0e-11 * float(im._tree_norm(b))
    assert float(residual) <= float(tolerance)
    assert float(tolerance) < 1.0e-12 * float(im._tree_norm(mu))
    # a looser tolerance is unchanged: the floor only ever raises the bound
    _, _, loose = im._block_adjoint(system, pullback, b, cfg, 1.0e-2)
    assert float(loose) == pytest.approx(
        im._ADJOINT_RESIDUAL_SLACK * 1.0e-2 * float(im._tree_norm(b)))

    def wrong(mu):  # a pullback of a different system than the factored one
        return 1.01 * pullback(mu)

    _, bad_residual, bad_tolerance = im._block_adjoint(system, wrong, b, cfg, 1.0e-11)
    assert float(bad_residual) > float(bad_tolerance)


def test_adjoint_tolerance_change_reuses_every_executable(solovev):
    """The adjoint tolerance is a traced argument: a tolerance-only config
    compares equal, compiles nothing, and still sets the acceptance bound."""
    _name, inp, cfg, p0, x_star, _rt, mask = solovev
    other = im._canonical_config(dataclasses.replace(cfg, adjoint_tol=1e-6))
    assert other is not cfg and other == cfg and hash(other) == hash(cfg)
    P = im._dof_projector(cfg, mask)
    b = P(jax.tree.map(jnp.ones_like, x_star))
    mu, tight = im._adjoint_block_core(p0, P(x_star), x_star, mask, b, 1e-11, cfg)
    compiled = im._adjoint_block_core._cache_size()
    mu2, loose = im._adjoint_block_core(p0, P(x_star), x_star, mask, b, 1e-6, other)
    assert im._adjoint_block_core._cache_size() == compiled
    assert float(loose.tolerance) == pytest.approx(1e5 * float(tight.tolerance))
    np.testing.assert_array_equal(jax.tree.leaves(mu2)[0], jax.tree.leaves(mu)[0])


def test_block_adjoint_certificate_failure_falls_back_to_krylov(monkeypatch, solovev):
    """A missed block certificate falls back to the preconditioned GCROT adjoint."""
    _name, _inp, cfg, p0, x_star, _rt, _mask = solovev
    cotangent = jax.tree.map(jnp.ones_like, x_star)

    def gradient():
        return jax.vjp(lambda p: im.solve_implicit(p, cfg), p0)[1](cotangent)[0]

    exact = gradient()
    real_block, real_gcrot, calls = im._adjoint_block_core, im._adjoint_gcrot_core, []

    def failed(*args):
        mu, stats = real_block(*args)
        return mu, stats._replace(converged=jnp.asarray(False))

    def counted(*args):
        calls.append(1)
        return real_gcrot(*args)

    monkeypatch.setattr(im, "_adjoint_block_core", failed)
    monkeypatch.setattr(im, "_adjoint_gcrot_core", counted)
    fallback = gradient()
    assert calls == [1]
    difference = _tnorm(jax.tree.map(jnp.subtract, fallback, exact))
    assert difference <= 1e-8 * _tnorm(exact)


def test_adjoint_debug_stages_on_default_device(monkeypatch, capfd, solovev):
    """``VMEX_ADJOINT_DEBUG=1`` prints every reverse-pass stage line on the
    ordinary single-device lane: the staged adjoint core keeps the eager
    operator-application probe under the debug gate.  The two-device
    placement variant lives in ``test_gpu_ci.py``."""
    _name, inp, cfg, p0, _x_star, _rt, _mask = solovev
    monkeypatch.setenv("VMEX_ADJOINT_DEBUG", "1")
    gradient = jax.grad(
        lambda p: im.run(inp, p, ftol=cfg.ftol,
                         max_iterations=cfg.max_iterations).wb)(p0)
    assert np.all(np.isfinite(np.asarray(gradient.rbc)))
    err = capfd.readouterr().err
    for stage in (
        "backward entry",
        "adjoint rhs P(gbar)",
        "operator application (dF/dz)^T b",
        "recovered lambda",
        "implicit parameter contribution -lambda^T dF/dp",
        "direct parameter contribution",
    ):
        assert f"[vmex adjoint] {stage}" in err, stage


def test_content_token_distinguishes_each_supported_kind():
    """Every branch of the config content key: arrays by bytes (numpy and
    device arrays alike), sequences by element, devices and other
    identity-like objects by repr."""
    a = np.asarray([1.0, 2.0])
    assert im._content_token(a) == im._content_token(a.copy())
    assert im._content_token(a) != im._content_token(np.asarray([1.0, 3.0]))
    assert im._content_token(jnp.asarray(a)) == im._content_token(a)
    assert im._content_token((1, [2.0, "x"])) == ("tuple", (
        1, ("list", (2.0, "x"))))
    device = jax.devices()[0]
    assert im._content_token(device) == ("repr", repr(device))


def test_make_config_canonicalizes_equal_content(solovev):
    """Equal-content configs share one instance; distinct content does not.

    ``ImplicitConfig`` is ``eq=False``, so the residual lane's static
    argument, ``_LAST_SOLVE``, and the template-runtime cache all key on
    object identity. ``run``/``make_config`` mint a fresh config per
    objective evaluation; without canonicalization the F4 baseline
    recompiled the residual lane fourteen times per warm repeat of an
    identical evaluation. The registry is a small LRU: eviction only costs
    a later recompile, never correctness.
    """
    name, inp, _cfg, _p0, _x_star, _rt, _mask = solovev
    cfg_a = im.make_config(inp, **CASES[name])
    cfg_b = im.make_config(inp, **CASES[name])
    assert cfg_a is cfg_b
    # Boundary and profile values reach every lane as traced parameters: a
    # moved boundary (the next optimizer stage) shares the instance.
    moved = dataclasses.replace(inp, rbc=inp.rbc * 1.01, phiedge=2.0 * inp.phiedge)
    assert im.make_config(moved, **CASES[name]) is cfg_a
    cfg_c = im.make_config(inp, ftol=CASES[name]["ftol"] * 0.5,
                           max_iterations=CASES[name]["max_iterations"])
    assert cfg_c is not cfg_a
    # The registry stays bounded: churning distinct contents evicts the
    # oldest entries without breaking previously returned instances.
    for extra in range(im._CONFIG_CANON_MAX + 3):
        im.make_config(inp, ftol=1.0e-9 / (extra + 2),
                       max_iterations=CASES[name]["max_iterations"])
    assert len(im._CONFIG_CANON) <= im._CONFIG_CANON_MAX
    assert im.make_config(inp, **CASES[name]).ftol == cfg_a.ftol


def test_dof_mask_structural_invariance_and_cache(solovev):
    """The dof mask depends only on structure (resolution / lconm1 / ncurr),
    so ``_MASK_CACHE`` (keyed by ``_mask_cache_key``) reuses it across the
    fresh configs ``make_config``/``run`` mint: bit-identical under recompute
    (different seed, perturbed parameters) and one cache entry, no recompute,
    across two fresh configs of the same structure."""
    name, inp, cfg, p0, x_star, rt, mask = solovev

    # Configs of the same structure but different content share one
    # structural key while remaining distinct instances (equal content is
    # canonicalized to one instance -- see
    # test_make_config_canonicalizes_equal_content -- so different ftol is
    # what "fresh configs" means now).
    cfg_a = im.make_config(inp, ftol=CASES[name]["ftol"],
                           max_iterations=CASES[name]["max_iterations"])
    cfg_b = im.make_config(inp, ftol=CASES[name]["ftol"] * 0.5,
                           max_iterations=CASES[name]["max_iterations"])
    assert cfg_a is not cfg_b and cfg_a != cfg_b
    key = im._mask_cache_key(cfg)
    assert im._mask_cache_key(cfg_a) == key == im._mask_cache_key(cfg_b)
    assert hash(im._mask_cache_key(cfg_a)) == hash(key)

    # recompute with a different seed and with perturbed parameters
    mask_seed = im._dof_mask(x_star, rt, cfg, seed=7)
    p1 = _perturb(p0, "rbc", (int(inp.ntor), 1), 0.01)
    rt1 = im.runtime_from_params(p1, cfg)
    mask_pert = im._dof_mask(x_star, rt1, cfg, seed=0)
    assert _mask_bit_ident(mask, mask_seed), f"{name}: mask not seed-invariant"
    assert _mask_bit_ident(mask, mask_pert), f"{name}: mask not parameter-invariant"
    assert _mask_bit_ident(mask, im._fixed_boundary_dof_mask(cfg))

    # end-to-end: the module cache hits across two fresh configs (one entry).
    saved = dict(im._MASK_CACHE)
    try:
        im._MASK_CACHE.clear()
        _, m_a = im._host_solve_and_mask(cfg_a, p0)
        assert len(im._MASK_CACHE) == 1
        _, m_b = im._host_solve_and_mask(cfg_b, p0)  # fresh cfg -> cache HIT
        assert len(im._MASK_CACHE) == 1, "a second structural entry was minted"
        assert _mask_bit_ident(m_a, m_b)
        assert _mask_bit_ident(mask, m_a)
    finally:
        im._MASK_CACHE.clear()
        im._MASK_CACHE.update(saved)


# ---------------------------------------------------------------------------
# 3. solovev gradient table vs central FD (rtol <= 1e-6)
# ---------------------------------------------------------------------------


def test_solovev_gradients_vs_fd(solovev):
    name, inp, cfg, p0, _, _, _ = solovev
    ntor = int(inp.ntor)

    def outs(p):
        sol = im.run(inp, p, ftol=cfg.ftol, max_iterations=cfg.max_iterations)
        return jnp.stack([sol.wb, sol.wp, sol.aspect])

    jac = jax.jacrev(outs)(p0)  # one forward solve + one adjoint per output
    ad = {
        ("wb", "rbc"): float(np.asarray(jac.rbc)[0, ntor, 1]),
        ("aspect", "rbc"): float(np.asarray(jac.rbc)[2, ntor, 1]),
        ("wb", "phiedge"): float(np.asarray(jac.phiedge)[0]),
        ("wp", "pres_scale"): float(np.asarray(jac.pres_scale)[1]),
    }

    checks = [
        ("wb", "rbc", (ntor, 1), 3e-5),
        ("aspect", "rbc", (ntor, 1), 3e-5),
        ("wb", "phiedge", None, 1e-5),
        ("wp", "pres_scale", None, 1e-4),
    ]
    print(f"\n[{name}] gradient vs central FD (forward ftol = {cfg.ftol:g}):")
    for out, field, idx, h in checks:
        fd = _fd(name, inp, cfg, p0, field, idx, h)[out]
        a = ad[(out, field)]
        rel = abs(a / fd - 1.0)
        print(f"  d({out})/d({field}{'' if idx is None else idx}) "
              f"h={h:.0e}: AD={a:+.12e}  FD={fd:+.12e}  rel={rel:.2e}")
        assert rel <= 1e-6, f"{out}/{field}: rel error {rel:.3e}"


# ---------------------------------------------------------------------------
# 4. adjoint GMRES: preconditioned formulation converges, raw does not
# ---------------------------------------------------------------------------


def test_adjoint_gmres_preconditioner_value(solovev):
    name, inp, cfg, p0, x_star, rt, mask = solovev
    P = im._dof_projector(cfg, mask)
    gbar = jax.grad(lambda s: im.mhd_energy(s, rt)[0])(x_star)
    b = P(gbar)
    nb = _tnorm(b)
    assert nb > 0.0

    budgets = {}
    for formulation in ("preconditioned", "raw"):
        F = im.residual_fn(cfg, x_star, mask, formulation=formulation)
        _, vjp_z = jax.vjp(lambda z: F(z, p0), P(x_star))
        A = lambda v, vjp_z=vjp_z: vjp_z(v)[0]  # noqa: E731
        lam, _ = jax.scipy.sparse.linalg.gmres(
            A, b, tol=1e-13, atol=0.0, restart=30, maxiter=10,
            solve_method="incremental",
        )  # <= 300 matvecs
        residual = jax.tree.map(lambda u, v: u - v, A(lam), b)
        budgets[formulation] = _tnorm(residual) / nb

    print(f"\n[{name}] adjoint GMRES relative residual after <= 300 matvecs "
          f"(restart=30, maxiter=10):")
    for formulation, rel in budgets.items():
        print(f"  {formulation:15s}: {rel:.3e}")

    # preconditioned-residual formulation: converged well below 1e-10
    assert budgets["preconditioned"] < 1e-10
    # raw force without the 1D preconditioner: stuck orders of magnitude away
    assert budgets["raw"] > 1e-6
    assert budgets["raw"] / budgets["preconditioned"] > 1e4


def _assert_stability_gradients(
    case,
    *,
    include_profiles,
    metric_names=("DMerc",),
    direction_labels=None,
    h=1.0e-4,
):
    name, inp, cfg, p0, _, _, _ = case
    ntor = int(inp.ntor)
    zero = jax.tree.map(jnp.zeros_like, p0)
    directions = [
        ("RBC(0,1)", dataclasses.replace(
            zero, rbc=zero.rbc.at[ntor, 1].set(1.0))),
        ("ZBS(0,1)", dataclasses.replace(
            zero, zbs=zero.zbs.at[ntor, 1].set(1.0))),
    ]
    if bool(inp.lasym):
        directions += [
            ("RBS(1,1)", dataclasses.replace(
                zero, rbs=zero.rbs.at[ntor + 1, 1].set(1.0))),
            ("ZBC(1,1)", dataclasses.replace(
                zero, zbc=zero.zbc.at[ntor + 1, 1].set(1.0))),
        ]
    if include_profiles == "pressure":
        directions += [
            ("RBC(0,2)", dataclasses.replace(
                zero, rbc=zero.rbc.at[ntor, 2].set(1.0))),
            ("pres_scale", dataclasses.replace(
                zero, pres_scale=jnp.ones_like(zero.pres_scale))),
        ]
    elif include_profiles == "current":
        directions.append(("curtor/|curtor|", dataclasses.replace(
            zero, curtor=jnp.asarray(abs(float(inp.curtor))))))

    if direction_labels is not None:
        directions = [
            item for item in directions if item[0] in direction_labels
        ]
    metric_functions = {
        "DMerc": lambda state, runtime: jnp.sum(
            stab.d_merc_state(state, runtime)[2:-1]
        ),
        "jdotb": lambda state, runtime: jnp.sum(
            stab.jdotb_state(state, runtime)[2:-1]
        ),
        "D_R": lambda state, runtime: jnp.sum(
            stab.glasser_d_r_state(
                state, runtime, shear_epsilon=1.0e-8
            )[2:-1]
        ),
    }
    for metric_name in metric_names:
        metric = metric_functions[metric_name]

        def objective(params):
            solution = im.run(
                inp,
                params,
                ftol=cfg.ftol,
                max_iterations=cfg.max_iterations,
            )
            return metric(solution.state, solution.runtime)

        grad = jax.grad(objective)(p0)
        for label, tangent in directions:
            ad = _tree_dot(grad, tangent)
            fd, info = im.frozen_path_directional_fd(
                p0, cfg, metric, tangent, h=h
            )
            residual = max(info["newton_res"])
            scale = max(abs(ad), abs(fd), 1.0e-12)
            relative_error = abs(ad - fd) / scale
            print(
                f"\n[{name}] d(sum {metric_name}[2:-1])/d({label}): "
                f"AD={ad:+.10e} frozen-FD={fd:+.10e} "
                f"rel={relative_error:.2e} (Newton res {residual:.0e})"
            )
            assert residual < 1.0e-8
            # ~10x the worst channel these decks measure with the value and
            # the gradient both anchored at the frozen residual's root
            # (li383 DMerc/RBC(0,1): 1.7e-06).
            assert relative_error <= 2.0e-5, (
                f"{name} {metric_name}/{label}: adjoint vs frozen-path FD "
                f"rel {relative_error:.2e}")


@pytest.mark.parametrize("case", ["solovev"], indirect=True)
def test_dmerc_gradient_vs_frozen_path_fd(case):
    """Implicit DMerc shape/pressure derivatives on the axisymmetric case."""
    _assert_stability_gradients(case, include_profiles="pressure")


@pytest.mark.parametrize("case", ["solovev"], indirect=True)
def test_jdotb_and_glasser_gradients_vs_frozen_path_fd(case):
    """Implicit current and resistive-interchange shape/profile gradients."""
    _assert_stability_gradients(
        case,
        include_profiles="pressure",
        metric_names=("jdotb", "D_R"),
        direction_labels={"RBC(0,1)", "pres_scale"},
    )


@pytest.mark.full
@pytest.mark.parametrize("case", ["li383_low_res"], indirect=True)
def test_dmerc_3d_current_gradient_vs_frozen_path_fd(case):
    """Nightly: implicit 3-D DMerc shape/current derivatives."""
    _assert_stability_gradients(case, include_profiles="current")


@pytest.mark.full
@pytest.mark.parametrize("case", ["li383_low_res"], indirect=True)
def test_jdotb_and_glasser_3d_current_gradients_vs_frozen_path_fd(case):
    """Nightly: implicit 3-D current-diagnostic shape/current derivatives."""
    _assert_stability_gradients(
        case,
        include_profiles="current",
        metric_names=("jdotb", "D_R"),
        direction_labels={"RBC(0,1)", "curtor/|curtor|"},
    )


# ===========================================================================
# lasym (non-stellarator-symmetric) implicit-gradient lane
# ===========================================================================
#
# The traceable parameter map reproduces the readin.f ``delta``
# theta-normalization and the four internal-block families for lasym, so
# ``jax.grad`` through ``im.run`` differentiates rbs/zbc boundary dofs.
# The 2D lasym deck ``up_down_asymmetric_tokamak`` exhausts NITER at its
# native ns = 17; ns = 11 / ftol = 1e-12 converges and is used here.
# The m = 1 lasym constraint floors the *frozen* residual at ~1e-7, capping
# naive FD-vs-AD agreement of the full im.run gradient at ~1e-4, while the
# gradient itself is exact: the p -> boundary map FD-validates to <= 1e-6
# with no solver in the loop, and the analytic directional derivative equals
# the frozen-path FD to <= 5e-5 at a Newton-refined fixed point.

LASYM_CASE = dict(ns=11, ftol=1e-12, max_iterations=4000)


@pytest.fixture(scope="module")
def lasym():
    """Converged fixed-boundary 2D lasym case (up_down deck, ns = 11)."""
    inp0 = VmecInput.from_file(str(DATA_DIR / "input.up_down_asymmetric_tokamak"))
    inp = dataclasses.replace(
        inp0,
        ns_array=np.array([LASYM_CASE["ns"]]),
        ftol_array=np.array([LASYM_CASE["ftol"]]),
        niter_array=np.array([LASYM_CASE["max_iterations"]]),
    )
    assert bool(inp.lasym)
    cfg = im.make_config(inp, ftol=LASYM_CASE["ftol"],
                         max_iterations=LASYM_CASE["max_iterations"])
    p0 = im.params_from_input(inp)
    result = _held_solve(inp, cfg.resolution, ftol=cfg.ftol,
                          max_iterations=cfg.max_iterations, mode="cli")
    assert result.converged
    rt = im.runtime_from_params(p0, cfg)
    state = _beside_params(result.state)
    mask = im._dof_mask(state, rt, cfg)
    return "up_down_asymmetric_tokamak", inp, cfg, p0, state, rt, mask


def test_lasym_fixed_boundary_mask_matches_vjp_oracle(lasym):
    """Exact 2-D asymmetric support retains both parity families."""

    name, _inp, cfg, _p0, _state, _rt, mask = lasym
    assert _mask_bit_ident(mask, im._fixed_boundary_dof_mask(cfg)), name


def test_lasym_delta_rotation_traceable():
    """The traceable delta rotation reproduces ``setup._lasym_delta_rotation``
    to ~1e-12 and stays differentiable in the (0,1) coefficients."""
    from vmex.core import setup as setup_mod

    inp = VmecInput.from_file(str(DATA_DIR / "input.up_down_asymmetric_tokamak"))
    cfg = im.make_config(inp, ftol=1e-12, max_iterations=10)
    mpol, ntor = int(inp.mpol), int(inp.ntor)
    rbc = np.asarray(inp.rbc, dtype=float)
    rbs = np.asarray(inp.rbs, dtype=float)
    zbc = np.asarray(inp.zbc, dtype=float)
    zbs = np.asarray(inp.zbs, dtype=float)
    ref = setup_mod._lasym_delta_rotation(rbc, rbs, zbc, zbs, mpol=mpol, ntor=ntor)
    tr = im._lasym_delta_rotation_traceable(
        jnp.asarray(rbc), jnp.asarray(rbs), jnp.asarray(zbc), jnp.asarray(zbs),
        cfg, mpol=mpol, ntor=ntor)
    worst = 0.0
    for nm, a, b in zip(("rbc", "rbs", "zbc", "zbs"), tr, ref):
        err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        worst = max(worst, err)
        assert err <= 1e-12, f"delta rotation {nm}: {err:.2e}"
    print(f"\n[up_down] traceable delta rotation vs setup reference: "
          f"max abs err = {worst:.2e}")

    # delta is a smooth function of RBS(0,1)/ZBC(0,1) -> finite gradient
    def rot_scalar(rbs_a):
        out = im._lasym_delta_rotation_traceable(
            jnp.asarray(rbc), rbs_a, jnp.asarray(zbc), jnp.asarray(zbs),
            cfg, mpol=mpol, ntor=ntor)
        return jnp.sum(out[1])  # rotated rbs block
    g = jax.grad(rot_scalar)(jnp.asarray(rbs))
    assert np.all(np.isfinite(np.asarray(g)))


def test_lasym_delta_rotation_jacobian_at_zero_delta():
    """The rotation Jacobian is exact where ``delta == 0``.

    ``readin.f`` skips the rotation loop when ``delta`` vanishes, where
    ``cos(0)/sin(0)`` already make it the identity, so matching the value
    there says nothing about the derivative.  A deck with
    ``RBS(0, 1) == ZBC(0, 1)`` sits on that point and still carries a rank-one
    ``m*(partner)*d(delta)`` term along ``RBS(0, 1) - ZBC(0, 1)``.  Both
    shipped LASYM decks have ``delta != 0``, so this one is built on the spot.
    """
    from vmex.core import setup as setup_mod

    inp = VmecInput.from_file(str(DATA_DIR / "input.up_down_asymmetric_tokamak"))
    cfg = im.make_config(inp, ftol=1e-12, max_iterations=10)
    mpol, ntor = int(inp.mpol), int(inp.ntor)
    rbc = np.asarray(inp.rbc, dtype=float)
    zbc = np.asarray(inp.zbc, dtype=float)
    zbs = np.asarray(inp.zbs, dtype=float)
    rbs = np.asarray(inp.rbs, dtype=float).copy()
    rbs[ntor, 1] = zbc[ntor, 1]  # put the reference exactly on delta == 0
    denom0 = abs(rbc[ntor, 1]) + abs(zbs[ntor, 1])
    assert denom0 > 0.0
    assert float(np.arctan((rbs[ntor, 1] - zbc[ntor, 1]) / denom0)) == 0.0
    inp = dataclasses.replace(inp, rbs=rbs)
    cfg = dataclasses.replace(cfg, inp=inp)

    def traceable(rbs_a, zbc_a):
        out = im._lasym_delta_rotation_traceable(
            jnp.asarray(rbc), rbs_a, zbc_a, jnp.asarray(zbs),
            cfg, mpol=mpol, ntor=ntor)
        return jnp.concatenate([jnp.ravel(a) for a in out])

    def reference(rbs_a, zbc_a):
        out = setup_mod._lasym_delta_rotation(
            rbc, np.asarray(rbs_a), np.asarray(zbc_a), zbs, mpol=mpol, ntor=ntor)
        return np.concatenate([np.ravel(np.asarray(a)) for a in out])

    # Value agreement is necessary but not sufficient, so check it and then
    # the derivative along the antisymmetric channel.
    np.testing.assert_allclose(
        np.asarray(traceable(jnp.asarray(rbs), jnp.asarray(zbc))),
        reference(rbs, zbc), rtol=0.0, atol=1e-12)

    direction = np.zeros_like(rbs)
    direction[ntor, 1] = 1.0
    _, jvp = jax.jvp(traceable, (jnp.asarray(rbs), jnp.asarray(zbc)),
                     (jnp.asarray(direction), jnp.asarray(-direction)))
    h = 1e-6
    fd = (reference(rbs + h * direction, zbc - h * direction)
          - reference(rbs - h * direction, zbc + h * direction)) / (2.0 * h)
    scale = max(float(np.max(np.abs(fd))), 1e-30)
    err = float(np.max(np.abs(np.asarray(jvp) - fd))) / scale
    assert scale > 1e-3, f"the probe direction must move the rotation: {scale:.2e}"
    assert err <= 1e-7, f"delta-rotation Jacobian on RBS(0,1)-ZBC(0,1): {err:.2e}"


def test_lasym_runtime_from_params_matches_run_setup(lasym):
    """The lasym traceable map reproduces ``prepare_runtime`` at the base
    parameters (all four boundary families, rcon0/zcon0)."""
    name, inp, cfg, p0, _, rt_p, _ = lasym
    rt_ref = solver.prepare_runtime(inp, cfg.resolution, ftol=cfg.ftol,
                                    max_iterations=cfg.max_iterations)
    for f in dataclasses.fields(type(rt_ref.setup)):
        a = getattr(rt_ref.setup, f.name)
        b = getattr(rt_p.setup, f.name)
        if isinstance(a, (bool, int)):
            assert a == b, f"{name}: setup.{f.name}"
            continue
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-13,
            err_msg=f"{name}: setup.{f.name}")
    np.testing.assert_allclose(np.asarray(rt_ref.rcon0), np.asarray(rt_p.rcon0),
                               rtol=0.0, atol=1e-15, err_msg=f"{name}: rcon0")
    np.testing.assert_allclose(np.asarray(rt_ref.zcon0), np.asarray(rt_p.zcon0),
                               rtol=0.0, atol=1e-15, err_msg=f"{name}: zcon0")
    # the asymmetric edge families actually carry the RBS content of the deck
    assert float(np.max(np.abs(np.asarray(rt_p.setup.boundary_R_sin)))) > 0.0


def test_lasym_residual_zero_at_fixed_point(lasym):
    name, inp, cfg, p0, x_star, rt, mask = lasym
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, jax.lax.stop_gradient(x_star), mask)
    r0 = _tnorm(F(P(x_star), p0))
    delta = jax.tree.map(lambda a: a * (1.0 + 1e-3), x_star)
    r1 = _tnorm(F(P(delta), p0))
    assert r1 > 0.0
    assert r0 < 1e-4 * r1, f"{name}: |F(x*)| = {r0:.3e} vs |F(x*+d)| = {r1:.3e}"


def test_lasym_boundary_map_derivative_vs_fd(lasym):
    """The traceable ``p -> processed boundary`` map derivative FD-validates
    to <= 1e-6 for all four families (rbc/zbs/rbs/zbc), no solver in the
    loop — isolating the lasym readin.f map from any convergence floor."""
    name, inp, cfg, p0, _, _, _ = lasym
    ntor = int(inp.ntor)

    def bnd_scalar(p):
        s = im.runtime_from_params(p, cfg).setup
        wsum = lambda a, c: jnp.sum(a * jnp.arange(1, a.size + 1)) * c  # noqa: E731
        return (wsum(s.boundary_R_cos, 1.0) + wsum(s.boundary_R_sin, 1.3)
                + wsum(s.boundary_Z_cos, 0.7) + wsum(s.boundary_Z_sin, 1.9))

    g = jax.grad(bnd_scalar)(p0)
    print(f"\n[{name}] boundary-map derivative AD vs FD (no solver):")
    for field, idx in (("rbc", (ntor, 1)), ("zbs", (ntor, 2)),
                       ("rbs", (ntor, 1)), ("rbs", (ntor, 2)),
                       ("zbc", (ntor, 1)), ("zbc", (ntor, 2))):
        h = 1e-6
        fp = float(bnd_scalar(_perturb(p0, field, idx, h)))
        fm = float(bnd_scalar(_perturb(p0, field, idx, -h)))
        fd = (fp - fm) / (2.0 * h)
        ad = float(np.asarray(getattr(g, field))[idx])
        rel = abs(ad / fd - 1.0) if fd else abs(ad - fd)
        print(f"  d/d({field}{idx}): AD={ad:+.10e} FD={fd:+.10e} rel={rel:.2e}")
        assert rel <= 1e-6, f"{field}{idx}: boundary-map rel {rel:.2e}"


def test_lasym_wb_aspect_gradient_vs_fd(lasym):
    """``d(wb)/d`` and ``d(aspect)/d`` clean m = 2 rbs/zbc dofs vs naive
    central FD through the held host solve at ftol = 1e-12 (tolerances
    printed); the ns = 17, ftol = 1e-14 check above reaches 1e-10."""
    name, inp, cfg, p0, _, _, _ = lasym
    ntor = int(inp.ntor)

    def outs(p):
        sol = im.run(inp, p, ftol=cfg.ftol, max_iterations=cfg.max_iterations)
        return jnp.stack([sol.wb, sol.aspect])

    jac = jax.jacrev(outs)(p0)
    row = {"wb": 0, "aspect": 1}
    checks = [
        ("wb", "rbs", (ntor, 2), 3e-5, 2e-4),
        ("aspect", "rbs", (ntor, 2), 3e-5, 1e-3),
        ("wb", "zbc", (ntor, 2), 3e-5, 2e-4),
        ("aspect", "zbc", (ntor, 2), 3e-5, 5e-4),
    ]
    print(f"\n[{name}] lasym boundary gradient vs naive central FD "
          f"(forward ftol = {cfg.ftol:g}):")
    for out, field, idx, h, tol in checks:
        fd = _fd(name, inp, cfg, p0, field, idx, h)[out]
        ad = float(np.asarray(getattr(jac, field))[row[out], idx[0], idx[1]])
        rel = abs(ad / fd - 1.0)
        print(f"  d({out})/d({field}{idx}) h={h:.0e}: "
              f"AD={ad:+.10e} FD={fd:+.10e} rel={rel:.2e}")
        assert rel <= tol, f"{out}/{field}{idx}: rel {rel:.3e} > {tol:.0e}"


def test_lasym_repeated_same_shape_gradients_do_not_recompile(lasym):
    """Same-shape LASYM repeated evaluations do not recompile.

    The LASYM gradient runs the identical reverse lane as the symmetric one
    (the per-config staged ``_adjoint_gcrot_core`` plus the memoized host
    callback), so a warm value-and-gradient repeat of an asymmetric deck
    must be compile-free too — the acceptance gate for the measured
    per-repeat ``jit(while)`` GCROT recompile of the F11 profile.
    """
    _name, inp, cfg, p0, _x_star, _rt, _mask = lasym

    def value_and_gradient():
        jax.block_until_ready(jax.value_and_grad(
            lambda p: im.run(inp, p, ftol=cfg.ftol,
                             max_iterations=cfg.max_iterations).wb)(p0))

    value_and_gradient()  # warm-up: the first evaluation may compile freely
    compiles = _compiles_during(value_and_gradient)
    assert compiles == [], f"warm LASYM repeat recompiled: {compiles}"


@pytest.mark.full
def test_lasym_adjoint_vs_frozen_path_fd(lasym):
    """Lasym-adjoint correctness lock: the analytic directional derivative and
    the central frozen-path FD, BOTH anchored at the same Newton-refined
    fixed point (frozen residual ~1e-14), agree to solver accuracy —
    isolating the linearization ``dz = -(dF/dz)^{-1} dF/dp t``."""
    name, inp, _cfg, p0, x_star, _, mask = lasym
    ntor = int(inp.ntor)
    # Tight adjoint budget so the frozen-Newton refinement reaches ~1e-14 (the
    # fixture cfg's optimizer-grade 1e-11 would floor it near 1e-10 and leave
    # ~1e-4 FD noise); the fixed point and the resolution are unchanged.
    cfg = im.make_config(inp, ftol=_cfg.ftol, max_iterations=_cfg.max_iterations,
                         adjoint_tol=1e-14, adjoint_maxiter=800)
    im._template_runtime(cfg)  # warm the host template before any trace below
    P = im._dof_projector(cfg, mask)
    edge_mask = im._edge_mask(cfg)
    metric = lambda s, rt: im.mhd_energy(s, rt)[0]  # noqa: E731

    def _norm(t):
        return float(jnp.sqrt(sum(jnp.vdot(v, v).real
                                  for v in jax.tree.leaves(t))))

    def _newton(z, p, F, steps=40, tol=1e-14):
        r0 = max(_norm(F(z, p)), 1.0)
        for _ in range(steps):
            fz = F(z, p)
            if _norm(fz) <= tol * r0:
                break
            _, jvp = jax.linearize(lambda zz: F(zz, p), z)
            step, _ = im._adjoint_solve(jvp, fz, cfg)
            z = jax.tree.map(lambda a, b: a - b, z, step)
        return z

    # Newton-refine the fixed point, then re-freeze F there so the analytic
    # anchor and the FD base point coincide exactly.
    frozen0 = jax.lax.stop_gradient(x_star)
    z_ref = _newton(P(x_star), p0, im.residual_fn(cfg, frozen0, mask))
    rt0 = im.runtime_from_params(p0, cfg)
    frozen = jax.lax.stop_gradient(im._assemble(z_ref, rt0, frozen0, P, edge_mask))
    F = im.residual_fn(cfg, frozen, mask)
    z0 = P(frozen)
    base_res = _norm(F(z0, p0))
    assert base_res < 1e-11, f"refined base residual {base_res:.1e}"

    def Fz(dz):
        return jax.jvp(lambda zz: F(zz, p0), (z0,), (dz,))[1]

    def G(zz, prm):
        rt = im.runtime_from_params(prm, cfg)
        return metric(im._assemble(zz, rt, frozen, P, edge_mask), rt)

    def analytic_dir(tangent):
        b = jax.jvp(lambda prm: F(z0, prm), (p0,), (tangent,))[1]
        dz, _ = im._adjoint_solve(Fz, jax.tree.map(jnp.negative, b), cfg)
        return float(jax.jvp(G, (z0, p0), (P(dz), tangent))[1])

    def frozen_fd(tangent, h=1e-5):
        vals = []
        for sign in (+1.0, -1.0):
            p_h = jax.tree.map(lambda a, d, s=sign: a + s * h * d, p0, tangent)
            zz = _newton(z0, p_h, F)
            rt = im.runtime_from_params(p_h, cfg)
            vals.append(float(metric(im._assemble(zz, rt, frozen, P, edge_mask), rt)))
        return (vals[0] - vals[1]) / (2.0 * h)

    zero = jax.tree.map(jnp.zeros_like, p0)
    print(f"\n[{name}] lasym adjoint vs frozen-path FD at refined fixed point "
          f"(base |F| = {base_res:.1e}):")
    directions = (
        # The zbc direction has the largest O(h^2) truncation coefficient on
        # JAX 0.6.2.  h=5e-6 keeps that error below the adjoint tolerance while
        # the other directions retain the less cancellation-sensitive 1e-5.
        ("zbc", (ntor, 2), 5e-6),
        ("rbs", (ntor, 2), 1e-5),
        ("zbs", (ntor, 1), 1e-5),
    )
    for field, idx, h in directions:
        tangent = dataclasses.replace(
            zero, **{field: getattr(zero, field).at[idx].set(1.0)})
        an = analytic_dir(tangent)
        fd = frozen_fd(tangent, h=h)
        rel = abs(an / fd - 1.0) if fd else abs(an - fd)
        print(f"  d(wb)/d({field}{idx}), h={h:.0e}: analytic={an:+.9e} "
              f"frozen-FD={fd:+.9e} rel={rel:.2e}")
        assert rel <= 5e-5, f"{field}{idx}: adjoint vs frozen-path FD rel {rel:.2e}"


def test_plain_solve_hold_m1_keyword_holds_the_lasym_n0_entry(lasym):
    """``solve(..., hold_m1=True)`` is the implicit lane's host solve: the
    lasym ``(1, 0)`` constrained ``Z_cos`` entry stays on the guess; the
    default releases it as VMEC2000 does."""
    _, inp, cfg, _, x_held, rt, _ = lasym
    k = [i for i, (m, n) in enumerate(zip(rt.modes.m, rt.modes.n)) if (m, n) == (1, 0)][0]
    kwargs = dict(ftol=cfg.ftol, max_iterations=cfg.max_iterations, mode="cli")
    held = solver.solve(inp, cfg.resolution, hold_m1=True, **kwargs).state
    released = solver.solve(inp, cfg.resolution, **kwargs).state
    guess = np.asarray(solver._initial_state(rt.setup).Z_cos)[:, k]
    # the guess is built where the parameters live: 1e-17 round-off on a GPU against an exact CPU 0
    np.testing.assert_allclose(np.asarray(held.Z_cos)[:, k], guess, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(held.Z_cos), np.asarray(x_held.Z_cos))
    assert np.max(np.abs(np.asarray(released.Z_cos)[:, k] - guess)) > 1e-6
    inner = im._holding_m1(solver.solve)(inp, cfg.resolution, hold_m1=False, **kwargs).state
    np.testing.assert_array_equal(np.asarray(inner.Z_cos), np.asarray(released.Z_cos))


def test_solve_equilibrium_passes_hold_m1_to_the_solve(lasym):
    """``solve_equilibrium(..., hold_m1=True)`` reaches the solve: the lasym
    ``(1, 0)`` constrained entry stays on the guess."""
    from vmex.core.optimize import solve_equilibrium

    _, inp, cfg, _, x_held, _, _ = lasym
    eq = solve_equilibrium(inp, hold_m1=True)
    np.testing.assert_array_equal(np.asarray(eq.state.Z_cos), np.asarray(x_held.Z_cos))


@pytest.mark.full  # five ns = 17 solves, about a minute on a laptop
def test_lasym_2d_gradient_matches_resolved_central_differences():
    """The implicit lane holds the lasym ``n = 0`` m = 1 constrained entry at
    the ``profil3d.f`` guess, as its re-solves do, so ``d(wb)`` and the
    derivative of the physical ``Z_cos(1, 0)`` at mid radius equal central
    differences of ``solve_implicit`` re-solves (h = 1e-5).  Measured 1e-10
    and 1e-9; freezing the entry at the solved state misses by 3e-5 in
    ``wb`` and by 0.31 in the coefficient."""
    inp = dataclasses.replace(
        VmecInput.from_file(str(DATA_DIR / "input.up_down_asymmetric_tokamak")),
        ns_array=np.array([17]), ftol_array=np.array([1e-14]),
        niter_array=np.array([20000]))
    cfg = im.make_config(inp, ftol=1e-14, max_iterations=20000)
    p0 = im.params_from_input(inp)
    modes = im._template_runtime(cfg).modes
    k = [i for i, (m, n) in enumerate(zip(modes.m, modes.n)) if (m, n) == (1, 0)][0]

    def outputs(p):
        rt = im.runtime_from_params(p, cfg)
        state = im.solve_implicit(p, cfg)
        z_cos = solver._physical_coefficients(
            state, modes=rt.modes, lthreed=False, lasym=True, lconm1=True)[2]
        return jnp.stack([im.mhd_energy(state, rt)[0], z_cos[8, k]])

    jac = jax.jacrev(outputs)(p0)
    zero = jax.tree.map(jnp.zeros_like, p0)
    h = 1e-5
    for field in ("rbc", "rbs"):
        t = dataclasses.replace(zero, **{field: getattr(zero, field).at[0, 2].set(1.0)})
        ad = np.asarray(sum(jnp.tensordot(a, b, axes=b.ndim) for a, b in zip(
            jax.tree.leaves(jac), jax.tree.leaves(t))))
        fd = (np.asarray(outputs(jax.tree.map(lambda a, d: a + h * d, p0, t)))
              - np.asarray(outputs(jax.tree.map(lambda a, d: a - h * d, p0, t)))) / (2 * h)
        rel = np.abs(ad - fd) / np.abs(fd)
        print(f"d(wb, Z_cos(1,0))/d({field}(0,2)): AD={ad} FD={fd} rel={rel}")
        assert np.all(rel < 1e-7), (field, rel)


@pytest.mark.full  # three ns = 11 solves
def test_lasym_3d_gradient_matches_resolved_central_differences():
    """The same hold on a 3-D asymmetric deck: ``d(wb)`` and ``d(aspect)``
    along ``rbs(n=1, m=1)`` equal central differences of ``solve_implicit``
    re-solves (h = 1e-5).  Measured 2.4e-10 and 1.1e-10; releasing the
    ``n = 0`` entry gave 8.1e-6 and 2.8e-6."""
    inp = dataclasses.replace(
        VmecInput.from_file(str(DATA_DIR / "input.basic_non_stellsym_simsopt")),
        ns_array=np.array([11]), ftol_array=np.array([1e-14]),
        niter_array=np.array([20000]))
    cfg = im.make_config(inp, ftol=1e-14, max_iterations=20000)
    p0 = im.params_from_input(inp)

    def outputs(p):
        rt = im.runtime_from_params(p, cfg)
        state = im.solve_implicit(p, cfg)
        return jnp.stack([im.mhd_energy(state, rt)[0], im.aspect_ratio(state, rt)])

    zero = jax.tree.map(jnp.zeros_like, p0)
    t = dataclasses.replace(zero, rbs=zero.rbs.at[int(inp.ntor) + 1, 1].set(1.0))
    ad = np.asarray(sum(
        jnp.tensordot(a, b, axes=b.ndim)
        for a, b in zip(jax.tree.leaves(jax.jacrev(outputs)(p0)), jax.tree.leaves(t))))
    h = 1e-5
    fd = (np.asarray(outputs(jax.tree.map(lambda a, d: a + h * d, p0, t)))
          - np.asarray(outputs(jax.tree.map(lambda a, d: a - h * d, p0, t)))) / (2 * h)
    rel = np.abs(ad - fd) / np.abs(fd)
    print(f"d(wb, aspect)/d(rbs(1,1)): AD={ad} FD={fd} rel={rel}")
    assert np.all(rel < 1e-7), rel


# ===========================================================================
# 3D lasym (non-stellarator-symmetric AND toroidally varying, ntor > 0)
# ===========================================================================
#
# Same machinery as the 2D lane but with a genuinely toroidal boundary
# (``basic_non_stellsym_simsopt``: nfp = 1, mpol = 2, ntor = 2, converges
# fixed-boundary at ns = 11 / ftol = 1e-12).  ``wb``/``aspect`` match the
# frozen-path central FD on the n = 1 dofs to ~1e-6..1e-8 — the
# FD-validation that let the ``optimize`` ``ntor > 0`` guard be removed.

LASYM3D_CASE = dict(ns=11, ftol=1e-12, max_iterations=4000)


@pytest.fixture(scope="module")
def lasym_3d():
    """Converged fixed-boundary 3D lasym case (basic_non_stellsym_simsopt)."""
    inp0 = VmecInput.from_file(str(DATA_DIR / "input.basic_non_stellsym_simsopt"))
    inp = dataclasses.replace(
        inp0,
        ns_array=np.array([LASYM3D_CASE["ns"]]),
        ftol_array=np.array([LASYM3D_CASE["ftol"]]),
        niter_array=np.array([LASYM3D_CASE["max_iterations"]]),
    )
    assert bool(inp.lasym) and int(inp.ntor) > 0          # genuinely 3D lasym
    ntor = int(inp.ntor)
    # nonzero asymmetric families at a toroidal (n > 0) harmonic
    assert float(np.max(np.abs(np.asarray(inp.rbs)[ntor + 1:, :]))) > 0.0
    assert float(np.max(np.abs(np.asarray(inp.zbc)[ntor + 1:, :]))) > 0.0
    cfg = im.make_config(inp, ftol=LASYM3D_CASE["ftol"],
                         max_iterations=LASYM3D_CASE["max_iterations"])
    p0 = im.params_from_input(inp)
    result = _held_solve(inp, cfg.resolution, ftol=cfg.ftol,
                          max_iterations=cfg.max_iterations, mode="cli")
    assert result.converged
    rt = im.runtime_from_params(p0, cfg)
    state = _beside_params(result.state)
    mask = im._dof_mask(state, rt, cfg)
    return "basic_non_stellsym_simsopt", inp, cfg, p0, state, rt, mask


@pytest.mark.full
def test_lasym_3d_gradient_vs_frozen_path_fd(lasym_3d):
    """``jax.grad`` through ``im.run`` on a 3D lasym boundary vs frozen-path
    central FD: toroidal (n = 1) rbs/zbc dofs plus the symmetric rbc family
    as a regression guard; measured agreement ~1e-6..1e-8 (printed)."""
    name, inp, cfg, p0, _, _, mask = lasym_3d
    assert _mask_bit_ident(mask, im._fixed_boundary_dof_mask(cfg)), name
    ntor = int(inp.ntor)

    def outs(p):
        sol = im.run(inp, p, ftol=cfg.ftol, max_iterations=cfg.max_iterations)
        return jnp.stack([sol.wb, sol.aspect])

    jac = jax.jacrev(outs)(p0)
    row = {"wb": 0, "aspect": 1}
    metric = {"wb": lambda s, rt: im.mhd_energy(s, rt)[0], "aspect": im.aspect_ratio}
    zero = jax.tree.map(jnp.zeros_like, p0)

    # (metric, family, (n_row, m), FD step, rel tolerance).  n_row = ntor + 1
    # is the toroidal n = +1 harmonic.  rbs/zbc are the asymmetric families
    # (the point of this lane); rbc is the symmetric-path regression guard.
    checks = [
        ("wb", "rbs", (ntor + 1, 1), 3e-5, 5e-6),
        ("aspect", "rbs", (ntor + 1, 1), 3e-5, 5e-6),
        ("wb", "zbc", (ntor + 1, 1), 3e-5, 5e-6),
        ("wb", "rbc", (ntor + 1, 1), 3e-5, 5e-5),
    ]
    print(f"\n[{name}] 3D lasym adjoint vs frozen-path FD "
          f"(ntor={ntor}, forward ftol={cfg.ftol:g}):")
    for out, field, idx, h, tol in checks:
        tangent = dataclasses.replace(
            zero, **{field: getattr(zero, field).at[idx].set(1.0)})
        fd, info = im.frozen_path_directional_fd(p0, cfg, metric[out], tangent, h=h)
        ad = float(np.asarray(getattr(jac, field))[row[out], idx[0], idx[1]])
        res = max(info["newton_res"])
        rel = abs(ad / fd - 1.0) if fd else abs(ad - fd)
        print(f"  d({out})/d({field}[n={idx[0] - ntor:+d},m={idx[1]}]) h={h:.0e}: "
              f"AD={ad:+.9e}  frozen-FD={fd:+.9e}  rel={rel:.2e}  "
              f"(Newton res {res:.0e})")
        assert res < 1e-8, f"{field}{idx}: frozen solve not converged (res {res:.1e})"
        assert rel <= tol, (
            f"{out}/{field}[n={idx[0] - ntor},m={idx[1]}]: 3D lasym adjoint vs "
            f"frozen-path FD rel {rel:.2e} > {tol:.0e}")


@pytest.mark.full
def test_lasym_3d_state_is_anchored_at_the_frozen_root(lasym_3d):
    """The lane returns a root of the residual it differentiates.

    ``ftol`` gates the sum of SQUARES of the force, so the host solve stops
    at ``|F| ~ sqrt(ftol)`` — and on this deck the near-null lasym m=1
    direction turns that into a 1.8e-03 state displacement.  ``refine_tol``
    Newton-refines onto the root before any lane reads the state; the
    stability gradients below are only as good as this anchor.
    """
    _, inp, cfg, p0, _, _, _ = lasym_3d
    unanchored = im.make_config(inp, ftol=cfg.ftol, refine_tol=np.inf,
                                max_iterations=cfg.max_iterations)
    host, mask = im.solve_implicit_with_aux(p0, unanchored)
    anchored, _ = im.solve_implicit_with_aux(p0, cfg)
    P = im._dof_projector(cfg, mask)
    F = im.residual_fn(cfg, jax.lax.stop_gradient(host), mask)
    r_host, r_anchored = _tnorm(F(P(host), p0)), _tnorm(F(P(anchored), p0))
    moved = _tnorm(jax.tree.map(lambda a, b: a - b, anchored, host))
    print(f"\n[basic_non_stellsym_simsopt] frozen residual: host stop "
          f"{r_host:.2e} -> anchored {r_anchored:.2e} (state moved {moved:.2e}, "
          f"|x| = {_tnorm(host):.2e})")
    assert r_host > 1.0e-8, "the host stopping point already sits at the root"
    assert r_anchored <= cfg.refine_tol


def test_nearby_refinement_seed_is_guarded_and_conservative(monkeypatch):
    """A reused Newton displacement must improve F or replay the old path."""
    class Config:
        refine_tol = 0.1

    cfg = Config()
    state = jnp.asarray([10.0])
    params = jnp.asarray([0.0])
    monkeypatch.setattr(im, "_dof_projector", lambda *_: lambda value: value)
    monkeypatch.setattr(im, "residual_fn", lambda *_: lambda z, _params: z)
    monkeypatch.setattr(im, "_REFINE_MAX_STEPS", 1)
    monkeypatch.setattr(im, "_REFINE_BLOCK_MAX_STEPS", 0)  # the Krylov steps' guard
    # This test pins the warm-seed guard on one pass; restarts from the best
    # iterate are covered by test_refinement_restarts_from_its_best_iterate.
    monkeypatch.setattr(im, "_REFINE_RESTARTS", 0)

    calls = []

    def incomplete_step(_config, _params, _frozen, _dof_mask, z, fz):
        calls.append(float(fz[0]))
        # Both paths improve, but neither reaches the requested tolerance.
        delta = 1.0 if float(fz[0]) < 7.0 else 2.0
        z_new = z - delta
        return z_new, z_new, jnp.linalg.norm(z_new), jnp.asarray(0.0)

    monkeypatch.setattr(im, "_refine_step", incomplete_step)
    legacy = im._refined_state(cfg, params, state, state)
    warm = im._refined_state(
        cfg, params, state, state, initial_correction=jnp.asarray([-5.0]))
    np.testing.assert_array_equal(legacy, [8.0])
    np.testing.assert_array_equal(warm, legacy)
    assert calls == [10.0, 5.0, 10.0]

    calls.clear()
    exact = im._refined_state(
        cfg, params, state, state, initial_correction=jnp.asarray([-10.0]))
    np.testing.assert_array_equal(exact, [0.0])
    assert calls == []

    worse = im._refined_state(
        cfg, params, state, state, initial_correction=jnp.asarray([1.0]))
    np.testing.assert_array_equal(worse, legacy)
    assert calls == [10.0]


@pytest.mark.full
def test_lasym_3d_stability_gradients_vs_frozen_path_fd(lasym_3d):
    """LASYM Mercier/Glasser derivatives include the RBS/ZBC families."""
    _assert_stability_gradients(
        lasym_3d, include_profiles=False, metric_names=("DMerc", "D_R"),
        direction_labels={"RBS(1,1)", "ZBC(1,1)"},
        # VMEC2000's atan2 shift turns this deck by pi/2 (rbc + zbs = 0); the
        # central difference then converges as h^2 (measured DMerc/RBS(1,1)
        # vs the adjoint: 2.2e-4 at 1e-4, 2.2e-6 at 1e-5), so h = 1e-5.
        h=1.0e-5)


@pytest.mark.parametrize("rfix", [False, True])
def test_traced_tvolume_rescaling_matches_run_setup(rfix):
    inp = dataclasses.replace(VmecInput.from_file(str(DATA_DIR / "input.li383_low_res")),
                              tvolume=4.0, lvolume_rfix=rfix)
    cfg = im.make_config(inp, ns=7)
    rt_ref = solver.prepare_runtime(inp, cfg.resolution, ftol=cfg.ftol,
                                    max_iterations=cfg.max_iterations)
    rt_p = im.runtime_from_params(im.params_from_input(inp), cfg)
    for name in ("rcon0", "zcon0"):
        np.testing.assert_allclose(np.asarray(getattr(rt_ref, name)),
                                   np.asarray(getattr(rt_p, name)), rtol=0.0, atol=1e-13)


def test_cached_template_residual_does_not_depend_on_hold_m1(case):
    """The template is built outside ``_holding_m1`` (``hold_m1=False``); at the held
    fixed point the force it gives equals the one of a ``hold_m1`` runtime."""
    _, _, _, _, x_star, rt, _ = case
    assert rt.hold_m1 is False
    held = solver.evaluate_forces(x_star, dataclasses.replace(rt, hold_m1=True))[0]
    plain = solver.evaluate_forces(x_star, rt)[0]
    for a, b in zip(jax.tree.leaves(held), jax.tree.leaves(plain)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-12)


def test_nearby_re_solves_difference_to_the_adjoint():
    """Consecutive nearby solves anchor at the residual floor, not just under ``refine_tol``.

    Each solve seeds its Newton refinement with the previous one's
    correction. Accepted as soon as it met ``refine_tol``, that seed left the
    state where the previous trial put it, so a central difference of
    re-solves read the magnetic well's ``phiedge`` derivative 4.9e-5 off the
    adjoint at every step from 1e-3 to 1e-5. Refined to the floor, the
    difference converges to the adjoint as ``h**2`` (2e-6 at 1e-3).
    """
    from vmex import optimize as opt

    inp = VmecInput.from_file(str(DATA_DIR / "input.solovev"))
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
        ns_array=np.asarray([5]), ftol_array=np.asarray([1e-12]),
        niter_array=np.asarray([4000]))
    cfg = im.make_config(inp, ftol=1e-12, max_iterations=4000)
    p0 = im.params_from_input(inp)
    tangent = dataclasses.replace(
        jax.tree.map(jnp.zeros_like, p0), phiedge=p0.phiedge)

    def well(p):
        return opt.magnetic_well(im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg))

    adjoint = float(jax.grad(well)(p0).phiedge * p0.phiedge)
    h = 1e-4
    values = [float(well(jax.tree.map(lambda a, b: a + s * h * b, p0, tangent)))
              for s in (1.0, -1.0)]
    assert (values[0] - values[1]) / (2 * h) == pytest.approx(adjoint, rel=2e-6)


def test_frozen_path_fd_resolves_a_step_below_the_newton_floor():
    """The frozen-path difference moves the state even for a tiny step.

    ``pres_scale`` moves the magnetic axis (the Shafranov shift) only through
    the state. At ``h = 1e-5`` the perturbed residual (7e-12) already sits
    below the absolute Newton floor: a reference that skips the Newton step
    differences the unmoved state and reads zero. Taken, the step reproduces
    the adjoint.
    """
    inp = VmecInput.from_file(str(DATA_DIR / "input.solovev"))
    inp = dataclasses.replace(
        inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
        ns_array=np.asarray([5]), ftol_array=np.asarray([1e-12]),
        niter_array=np.asarray([2000]))
    cfg = im.make_config(inp, ftol=1e-12, max_iterations=2000)
    p0 = im.params_from_input(inp)
    tangent = dataclasses.replace(
        jax.tree.map(jnp.zeros_like, p0), pres_scale=jnp.asarray(1.0))

    def axis(state, rt):
        return state.R_cos[0].ravel()[0]

    adjoint = float(jax.grad(lambda p: axis(
        im.solve_implicit(p, cfg), im.runtime_from_params(p, cfg)))(p0).pres_scale)
    fd, info = im.frozen_path_directional_fd(p0, cfg, axis, tangent, h=1e-5)
    assert max(info["newton_res"]) < 1e-11
    assert fd == pytest.approx(adjoint, rel=1e-4)  # measured 6e-6
