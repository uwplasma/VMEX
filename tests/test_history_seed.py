"""Multisecant warm-start predictor of the implicit trial solves (``implicit._history_seed``)."""

from __future__ import annotations

import collections
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from vmex.core import implicit as im


def _pairs(points, A, z0):
    return collections.deque(((p, {"z": z0 + A @ p}) for p in points), maxlen=3)


def test_seed_is_exact_on_the_span_of_a_non_collinear_history():
    """For a linear response z = z0 + A p, a step inside the span of the history is reproduced exactly."""
    rng = np.random.default_rng(0)
    A, z0 = rng.standard_normal((5, 4)), rng.standard_normal(5)
    points = [rng.standard_normal(4) for _ in range(3)]  # not collinear
    target = points[-1] + 0.7 * (points[-1] - points[0]) - 1.3 * (points[-1] - points[1])
    seed = im._history_seed(_pairs(points, A, z0), target)
    np.testing.assert_allclose(seed["z"], z0 + A @ target, rtol=1e-12, atol=1e-12)


def test_step_outside_the_span_takes_its_least_squares_projection():
    """The part of the step the history does not span is dropped, not extrapolated."""
    rng = np.random.default_rng(1)
    A, z0 = rng.standard_normal((5, 4)), rng.standard_normal(5)
    points = [rng.standard_normal(4) for _ in range(3)]
    step = rng.standard_normal(4)
    basis = np.stack([points[-1] - p for p in points[:-1]], axis=1)
    projected = basis @ np.linalg.lstsq(basis, step, rcond=None)[0]
    assert np.linalg.norm(step - projected) > 0.1 * np.linalg.norm(step)  # a poorly spanned step
    seed = im._history_seed(_pairs(points, A, z0), points[-1] + step)
    np.testing.assert_allclose(seed["z"], z0 + A @ (points[-1] + projected), rtol=1e-12, atol=1e-12)


def test_no_seed_without_two_matching_pairs():
    rng = np.random.default_rng(2)
    A, z0 = rng.standard_normal((3, 2)), np.zeros(3)
    assert im._history_seed(None, np.zeros(2)) is None
    assert im._history_seed(_pairs([np.ones(2)], A, z0), np.zeros(2)) is None
    assert im._history_seed(_pairs([np.ones(2), np.zeros(2)], A, z0), np.zeros(3)) is None


@dataclasses.dataclass(frozen=True)
class _Result:
    converged: bool
    state: dict
    fsqr: float = 1e-13
    fsqz: float = 0.0
    fsql: float = 0.0
    iterations: int = 10
    fsq_history: np.ndarray = dataclasses.field(default_factory=lambda: np.full((10, 6), 1e-14))


class _Config(SimpleNamespace):  # weak-referenceable, like ImplicitConfig
    __hash__ = object.__hash__


def _fake_solver(monkeypatch, seeds, unconverged=()):
    """Trial solves of z(p) = 2 p that record their seed; ``unconverged`` p exhaust every rung."""

    def fake_solve(_inp, _resolution, *, initial_state, params_value, **_kwargs):
        seeds.append(None if initial_state is None else float(initial_state["z"][0]))
        return _Result(converged=params_value not in unconverged,
                       state={"z": np.array([2.0 * params_value])})

    monkeypatch.setattr(im, "input_with_params", lambda inp, params: float(params["p"][0]))
    monkeypatch.setattr(im, "solve", lambda inp, res, **kw: fake_solve(inp, res, params_value=inp, **kw))


def _config(seed_history=3, hot_restart=True, resolution=None):
    return _Config(inp=None, hot_restart=hot_restart, multigrid=False, resolution=resolution,
                   device=None, ftol=1e-12, max_iterations=10, mode=None, lconm1=True,
                   seed_history=seed_history)


def test_first_two_trials_are_identical_with_and_without_history(monkeypatch):
    """With fewer than two converged trials there is no predictor: seeds and states match the plain hot restart."""
    runs = {}
    for seed_history in (3, 0):
        seeds = []
        _fake_solver(monkeypatch, seeds)
        cfg = _config(seed_history)
        states = [im._host_solve(cfg, {"p": np.array([p])}).state["z"] for p in (0.0, 1.0)]
        runs[seed_history] = (seeds, states)
    assert runs[3][0] == runs[0][0] == [None, 0.0]
    np.testing.assert_array_equal(runs[3][1], runs[0][1])


def test_an_unconverged_trial_does_not_enter_the_history(monkeypatch):
    """A trial that exhausts its budget (e.g. a rejected optimizer step) is not used as predictor data."""
    seeds = []
    _fake_solver(monkeypatch, seeds, unconverged=(1.0,))
    cfg = _config()
    for p in (0.0, 1.0, 3.0):
        im._host_solve(cfg, {"p": np.array([p])})
    assert [float(v[0]) for v, _ in im._SEED_HISTORY[cfg]] == [0.0, 3.0]
    # p=1: hot seed, then cold; p=3: one converged pair only, so the plain hot restart from p=0.
    assert seeds == [None, 0.0, None, 0.0]


def test_a_changed_resolution_starts_its_own_history(monkeypatch):
    """Histories are kept per config, so a trial at another resolution never takes a predictor built on a different grid."""
    seeds = []
    _fake_solver(monkeypatch, seeds)
    coarse, fine = _config(resolution="coarse"), _config(resolution="fine")
    for p in (0.0, 1.0):
        im._host_solve(coarse, {"p": np.array([p])})
    im._host_solve(fine, {"p": np.array([3.0])})
    assert seeds == [None, 0.0, None]
    assert len(im._SEED_HISTORY[fine]) == 1


@pytest.mark.parametrize("seed_history, hot_restart, uses_history", [
    (3, True, True), (0, True, False), (3, False, False)])
def test_host_solve_seeds_the_third_trial_from_its_history(monkeypatch, seed_history, hot_restart,
                                                           uses_history):
    """After two converged trials the next one starts from the predictor, unless switched off."""
    seeds = []

    def fake_solve(_inp, _resolution, *, initial_state, params_value, **_kwargs):
        seeds.append(None if initial_state is None else float(initial_state["z"][0]))
        return _Result(converged=True, state={"z": np.array([2.0 * params_value])})

    monkeypatch.setattr(im, "input_with_params", lambda inp, params: float(params["p"][0]))
    monkeypatch.setattr(im, "solve", lambda inp, res, **kw: fake_solve(inp, res, params_value=inp, **kw))
    cfg = _Config(inp=None, hot_restart=hot_restart, multigrid=False, resolution=None, device=None,
                  ftol=1e-12, max_iterations=10, mode=None, lconm1=True, seed_history=seed_history)
    for p in (0.0, 1.0, 3.0):
        im._host_solve(cfg, {"p": np.array([p])})
    if uses_history:
        assert seeds == [None, 0.0, 6.0]  # secant through (0, 0) and (1, 2) predicts z(3) = 6
    elif hot_restart:
        assert seeds == [None, 0.0, 2.0]  # plain hot restart
    else:
        assert seeds == [None, None, None]


def test_history_is_dropped_when_the_parametrization_changes(monkeypatch):
    monkeypatch.setattr(im, "input_with_params", lambda inp, params: None)
    monkeypatch.setattr(im, "solve", lambda inp, res, **kw: _Result(True, {"z": np.zeros(1)}))
    cfg = _Config(inp=None, hot_restart=True, multigrid=False, resolution=None, device=None,
                  ftol=1e-12, max_iterations=10, mode=None, lconm1=True, seed_history=3)
    for p in (np.zeros(2), np.ones(2), np.zeros(3)):
        im._host_solve(cfg, {"p": p})
    assert [v.shape for v, _ in im._SEED_HISTORY[cfg]] == [(3,)]
