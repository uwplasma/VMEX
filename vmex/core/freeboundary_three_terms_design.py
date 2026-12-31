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
from types import SimpleNamespace
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from . import freeboundary_three_terms as tt
from .device import AUTO

#: A failed trial is worth ``PENALTY (1 + |x - x_best|^2)`` more than the highest value so far, where ``x_best`` is the
#: best trial that succeeded.
PENALTY = 1e3


class ThreeTermsDesign:
    """An objective's value and exact gradient at the three-term free boundary of the coil parameters ``x``.

    ``inp`` is the free-boundary deck; its boundary, or that of
    ``initial_boundary``, starts the first fit, and every later fit starts from
    ``start``, the last trial's root.  Set it to start the next fit elsewhere:
    nothing of the last root, its curvature or its value, is then used.
    ``field_from_parameters(x)`` is the external field, traceable in ``x``.
    ``objective(state, runtime, x)`` is a scalar, traceable in the
    fixed-boundary equilibrium of the root (its state and runtime, as
    :func:`vmex.core.optimize.make_problem` objectives take them) and in ``x``.

    Pass :meth:`value_and_grad` to :func:`scipy.optimize.minimize` with
    ``jac=True``.  ``best`` is the trial with the lowest value that succeeded:
    its coil parameters ``x``, its ``value`` and its
    :class:`~vmex.core.freeboundary_three_terms.ThreeTermsResult` ``result``.
    A trial fails when its fit fails or runs out of steps, where the implicit
    gradient does not hold, when its equilibrium has no certified derivative
    or its Hessian is singular, or when its value or gradient is not finite.
    It then warns and returns a smooth penalty with its gradient, higher than
    every value so far (:data:`PENALTY`), and is not cached; before any trial
    has succeeded it raises.  Any other error, such as the GPU running out of
    memory, is raised.
    """

    def __init__(self, inp, field_from_parameters, objective, config: tt.ThreeTermsConfig | None = None, *,
                 initial_boundary=None, device: Any = AUTO, verbose: bool = False):
        from .._compat import require_x64

        require_x64()
        config = tt.ThreeTermsConfig() if config is None else config
        self.fit = tt.InterfaceFit(inp, field_from_parameters, config, initial_boundary=initial_boundary, device=device)
        self.verbose, self.best, self.start = bool(verbose), None, self.fit.x0.copy()
        self._last, self._highest = None, -np.inf  # the last trial that succeeded, and the highest value
        rows, state_runtime_status = self.fit.rows, self.fit.state_runtime_status

        def pullback(q, Q, x, r, mu):  # F_x^T mu = r_x^T (J mu) + M_x^T mu, in one reverse pass
            dq = Q @ mu
            J_mu = jax.jvp(lambda z: rows(z, x), (q,), (dq,))[1]
            return jax.grad(lambda y: jnp.vdot(J_mu, rows(q, y))
                            + jax.jvp(lambda z: jnp.vdot(r, rows(z, y)), (q,), (dq,))[1])(x)

        def value(b, x):  # the objective, and its equilibrium's status: 0 when its derivative is certified
            state, runtime, status = state_runtime_status(b)
            return objective(state, runtime, x), status

        self._objective = jax.jit(jax.value_and_grad(value, argnums=(0, 1), has_aux=True))
        self._pullback = jax.jit(pullback)

    def value_and_grad(self, x) -> tuple[float, np.ndarray]:
        """The objective and its exact gradient at the free boundary of ``x`` (module docstring)."""
        from .errors import VmecConvergenceError, VmecError, VmecNumericalError

        x = np.asarray(x, dtype=float)
        last = self._last if self._last is not None and np.array_equal(self.start, self._last.b) else None
        if last is not None and np.array_equal(x, last.x):
            return last.value, last.gradient.copy()
        xj = jnp.asarray(x)
        try:
            fit = self.fit.root(self.start, xj, 0.0 if last is None else last.S, verbose=self.verbose)
            if not fit.converged:
                raise VmecConvergenceError(f"the three-term fit {fit.stop}")
            result, root = self.fit.result(fit, xj), fit.point
            (value, status), (h_b, h_x) = self._objective(jnp.asarray(root.b), xj)
            if int(status):
                raise VmecConvergenceError("the root's equilibrium has no certified derivative")
            mu = np.linalg.solve(root.J.T @ root.J + fit.S, np.asarray(h_b))
            pulled = self._pullback(root.q, root.Q, xj, root.r, jnp.asarray(mu))
            value, gradient = float(value), np.asarray(h_x) - np.asarray(pulled)
            if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
                raise VmecNumericalError("the objective or its coil gradient is not finite")
        except (VmecError, np.linalg.LinAlgError) as error:  # the trial failed; any other error is raised
            if self.best is None:  # no root to rise from: the penalty would be flat, and end a minimizer at once
                raise
            warnings.warn(f"the coil trial failed and gets the penalty: {error}", RuntimeWarning, stacklevel=2)
            d = x - self.best.x
            return self._highest + PENALTY * (1.0 + float(d @ d)), 2.0 * PENALTY * d
        self.start = root.b.copy()
        if self.best is None or value < self.best.value:
            self.best = SimpleNamespace(x=x.copy(), value=value, result=result)
        self._last = SimpleNamespace(x=x.copy(), b=root.b, S=fit.S, value=value, gradient=gradient)
        self._highest = max(self._highest, value)
        return value, gradient.copy()
