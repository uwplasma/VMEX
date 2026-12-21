"""Single-stage design on the three-term free boundary: an objective's exact gradient in the coil parameters.

The free boundary of a coil set with parameters ``x`` is the gauge-free root of
the three interface conditions
(:class:`~vmex.core.freeboundary_three_terms.InterfaceFit`): a stationary point
``b(x)`` of ``1/2 |r(b, x)|^2`` in every boundary coordinate.  By the implicit
function theorem an objective ``h(b, x)`` of its equilibrium has the gradient

    dh/dx = h_x - mu^T F_x,   H mu = h_b,   H = J^T J + S,   F_x = J^T r_x + M_x,

with ``J = dr/db``, ``S = sum_i r_i Hess_b r_i`` and
``M_x = sum_i r_i d^2 r_i / db dx``.  The rows do not vanish at a finite
resolution and ``J^T J`` is weak along the steps that slide the poloidal angle,
so ``S`` and ``M_x`` are kept: the Gauss-Newton gradient, without them, misses
by percents.  ``S`` is the one measured at the root
(:meth:`~vmex.core.freeboundary_three_terms.InterfaceFit.measure_curvature`).  The rows
are explicit in the equilibrium's interface data ``q(b)`` and the field, so
with ``Q = dq/db`` and ``rbar = r`` held fixed, ``M_x = Q^T d^2 (rbar . r) / dq dx``
exactly, and ``F_x^T mu`` takes one reverse pass.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from . import freeboundary_three_terms as tt
from .device import AUTO

#: A failed trial is worth ``PENALTY (1 + |x - x_last|^2)`` more than the highest value so far, where ``x_last`` is the
#: last trial that succeeded.
PENALTY = 1e3


class ThreeTermsDesign:
    """An objective's value and exact gradient at the three-term free boundary of the coil parameters ``x``.

    ``inp`` is the free-boundary deck; its boundary, or that of
    ``initial_boundary``, starts the first fit, and every later fit starts from
    ``start``, the last trial's root (set it to start the next fit elsewhere).
    ``field_from_parameters(x)`` is the external field, traceable in ``x``.
    ``objective(state, runtime, x)`` is a scalar, traceable in the
    fixed-boundary equilibrium of the root (its state and runtime, as
    :func:`vmex.core.optimize.make_problem` objectives take them) and in ``x``.

    Pass :meth:`value_and_grad` to :func:`scipy.optimize.minimize` with
    ``jac=True``.  ``last`` is the
    :class:`~vmex.core.freeboundary_three_terms.ThreeTermsResult` of the last
    trial that succeeded.  A trial fails when its fit fails or runs out of
    steps, where the implicit gradient does not hold, or when its value or
    gradient is not finite.  It then warns and returns a smooth penalty with
    its gradient, higher than every value so far (:data:`PENALTY`), and is not
    cached; before any trial has succeeded it raises.
    """

    def __init__(self, inp, field_from_parameters, objective, config: tt.ThreeTermsConfig | None = None, *,
                 initial_boundary=None, device: Any = AUTO, verbose: bool = False):
        from .._compat import require_x64

        require_x64()
        config = tt.ThreeTermsConfig() if config is None else config
        self.fit = tt.InterfaceFit(inp, field_from_parameters, config, initial_boundary=initial_boundary, device=device)
        self.verbose, self.last, self.start = bool(verbose), None, self.fit.x0.copy()
        self._cache, self._x_last, self._highest = None, None, -np.inf
        self._curvature: Any = 0.0  # the last root's S, where the next fit begins
        rows, state_runtime = self.fit.rows, self.fit.state_runtime

        def pullback(q, Q, x, r, mu):  # F_x^T mu = r_x^T (J mu) + M_x^T mu, in one reverse pass
            dq = Q @ mu
            J_mu = jax.jvp(lambda z: rows(z, x), (q,), (dq,))[1]
            return jax.grad(lambda y: jnp.vdot(J_mu, rows(q, y))
                            + jax.jvp(lambda z: jnp.vdot(r, rows(z, y)), (q,), (dq,))[1])(x)

        self._objective = jax.jit(jax.value_and_grad(lambda b, x: objective(*state_runtime(b), x), argnums=(0, 1)))
        self._pullback = jax.jit(pullback)

    def value_and_grad(self, x) -> tuple[float, np.ndarray]:
        """The objective and its exact gradient at the free boundary of ``x`` (module docstring)."""
        from .errors import VmecConvergenceError, VmecError

        x = np.asarray(x, dtype=float)
        if self._cache is not None and self._cache[0] == x.tobytes():
            return self._cache[1], self._cache[2].copy()
        xj = jnp.asarray(x)
        try:
            fit = self.fit.root(self.start, xj, self._curvature, verbose=self.verbose)
            if not fit.converged:
                raise VmecConvergenceError(f"the three-term fit {fit.stop}")
            result, root = self.fit.result(fit, xj), fit.point
            value, (h_b, h_x) = self._objective(jnp.asarray(root.b), xj)
            mu = np.linalg.solve(root.J.T @ root.J + fit.S, np.asarray(h_b))
            pulled = self._pullback(root.q, root.Q, xj, root.r, jnp.asarray(mu))
            value, gradient = float(value), np.asarray(h_x) - np.asarray(pulled)
            if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
                raise ValueError("the objective or its coil gradient is not finite")
        except (VmecError, ValueError, ArithmeticError, RuntimeError) as error:  # RuntimeError: a failed JAX callback
            if self.last is None:  # no root to rise from: the penalty would be flat, and end a minimizer at once
                raise
            warnings.warn(f"the coil trial failed and gets the penalty: {error}", RuntimeWarning, stacklevel=2)
            d = x - self._x_last
            return self._highest + PENALTY * (1.0 + float(d @ d)), 2.0 * PENALTY * d
        self.start, self._x_last, self.last, self._curvature = root.b.copy(), x.copy(), result, fit.S
        self._cache, self._highest = (x.tobytes(), value, gradient), max(self._highest, value)
        return value, gradient.copy()
