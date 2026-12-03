"""2D block preconditioner: Newton steps on the radially block-tridiagonal Hessian.

VMEC2000 counterpart
--------------------
``Sources/Hessian/precon2d.f`` (``ictrl_prec2d``).  ``compute_blocks`` builds
the Hessian ``H = d gc / d xc`` of the raw force, block-tridiagonal in radius,
from finite-difference jogs of every ``(mode, type)`` column on every third
surface (``sweep3_blocks``), and ``blk3d_factor`` (BCYCLIC: Hirshman et al.,
J. Comput. Phys. 229, 6392, 2010) factors it.  ``block_precond`` then replaces
the force by ``gc <- -H^{-1} gc`` and ``gmres_mod.f`` iterates GMRES(20) on
that preconditioned map.  ``evolve.f`` computes the blocks once, when
``fsqr + fsqz + fsql < prec2d_threshold`` first holds on the finest grid
(``iter2 >= 10``), and keeps them for the rest of the run.

JAX approach
------------
The force is traceable, so the jogs are exact ``jax.jvp`` products.
:func:`block_hessian_factors` recovers the three bands from ``3 m`` probes
(``m`` unknowns per surface) with the same three-surface colouring and
factors them with :func:`solvax.block_thomas_factor`.  :func:`newton_direction`
solves ``H delta = -F`` by GMRES on the exact Jacobian-vector product (Saad &
Schultz, SIAM J. Sci. Stat. Comput. 7, 856, 1986), right-preconditioned by
those factors, so each Newton solve takes a few iterations however poorly
conditioned ``H`` is.  The radial and lambda preconditioners of the 1D path
are linear with a frozen cache and cancel from the Newton step.

The functions are VMEC-agnostic and tested against dense references in
``tests/test_preconditioner_2d.py``.  Wiring lives in :mod:`vmex.core.solver`
(``_newton_step``), which keeps the factors in the loop carry.  ``NONE`` and
``DEFAULT`` retain VMEC2000's ordinary 1D radial/lambda preconditioner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.flatten_util import ravel_pytree

from solvax import block_thomas_factor, block_thomas_solve, gmres

__all__ = ["Prec2DConfig", "block_hessian_factors", "flat_operator", "newton_direction"]

Array = Any
PyTree = Any


@dataclass(frozen=True)
class Prec2DConfig:
    """Static configuration of the 2D block preconditioner (hashable meta).

    Attributes
    ----------
    threshold:
        Activate the Newton step once ``fsqr + fsqz + fsql < threshold`` on the
        finest grid (VMEC2000 ``prec2d_threshold`` / ``evolve.f``).  The default
        input value ``1e-30`` means "never" — the caller supplies a finite
        threshold to switch it on.
    start_iteration:
        Earliest iteration at which the Newton step may activate (VMEC2000
        skips the first 10 iterations: ``IF (iter2 < 10) ictrl_prec2d = 0``).
    step:
        Damping applied to the (full) Newton step, ``state += step * delta``.
        ``1.0`` is the undamped Newton update; VMEC2000 instead folds the step
        into its second-order Richardson stepper with ``time_step = 0.5``.
    gmres_restart:
        Arnoldi cycle size ``m`` of the inner GMRES (clamped to the problem
        size for tiny cases).  With the block-Hessian preconditioner each
        Newton solve takes one to four iterations on ``belt20`` and
        ``atf14_10X8``; 20 is the cycle of VMEC2000's ``gmres_mod.f``.
    gmres_max_restarts:
        Maximum number of GMRES restart cycles (outer iterations).
    gmres_rtol, gmres_atol:
        Inner GMRES tolerances on ``||b - J delta||``.  A loose ``rtol`` gives
        an *inexact* Newton step (cheaper, still super-linear far from the
        asymptotic regime); tighten for a near-exact step.
    finest:
        Whether this runtime is the finest multigrid stage (VMEC2000
        ``ns == ns_maxval``).  Single-grid solves are always finest; only the
        last multigrid stage sets this ``True``.
    """

    threshold: float
    start_iteration: int = 10
    step: float = 1.0
    gmres_restart: int = 20
    gmres_max_restarts: int = 3
    gmres_rtol: float = 1.0e-2
    gmres_atol: float = 0.0
    finest: bool = True


def flat_operator(
    force_map: Callable[[PyTree], PyTree], x0: PyTree
) -> tuple[Callable[[Array], Array], Callable[[Array], PyTree], int]:
    """Flat matrix-free Jacobian operator of ``force_map`` linearized at ``x0``.

    Returns ``(matvec, unravel, n)`` where ``matvec(v_flat) = J @ v_flat`` with
    ``J = d force_map / d x`` evaluated at ``x0`` (one ``jax.jvp`` — an exact
    Hessian-vector product, no finite differences), ``unravel`` reconstructs the
    pytree from a flat vector, and ``n`` is the flattened dimension.  The output
    pytree of ``force_map`` must share the structure of ``x0`` (a square
    Jacobian), as it does for the VMEC force map (state channels -> force
    channels).
    """
    x0_flat, unravel = ravel_pytree(x0)
    n = int(x0_flat.shape[0])

    def matvec(v_flat: Array) -> Array:
        _, jv = jax.jvp(force_map, (x0,), (unravel(v_flat),))
        return ravel_pytree(jv)[0]

    return matvec, unravel, n


def block_hessian_factors(
    jvp: Callable[[Array], Array], shape: tuple[int, int], lambda_columns: np.ndarray, batch: int = 32
):
    """Block-Thomas factors of a radially block-tridiagonal Jacobian.

    ``jvp`` maps an ``(n_blocks, m)`` array to one of the same shape and
    couples block ``k`` only to ``k - 1, k, k + 1``.  A probe holding unit
    column ``c`` in every block ``k = r (mod 3)`` answers without overlap, so
    ``3 m`` products give all three bands, as in ``precon2d.f``
    ``sweep3_blocks``.  The diagonal follows ``compute_blocks`` there: a zero
    entry takes the block's ``R(m=0, n=0)`` entry (``diag_val``), the
    ``lambda_columns`` entries are scaled by 1.0001 (its Levenberg-like
    offset), and every entry gains ``1e-12`` of ``diag_val`` so the exact
    angle-relabelling null space of 3-D decks cannot zero a Schur pivot.
    Column 0 must be ``R(m=0, n=0)``.
    """
    n_blocks, m = shape
    seeds = np.zeros((3, m, n_blocks, m))
    for r in range(3):
        seeds[r, :, r::3, :] = np.eye(m)[:, None, :]
    image = lax.map(jvp, jnp.asarray(seeds.reshape(3 * m, n_blocks, m)), batch_size=batch).reshape(3, m, n_blocks, m)
    k = np.arange(n_blocks)
    lower, diag, upper = (jnp.swapaxes(image[(k + s) % 3, :, k, :], 1, 2) for s in (-1, 0, 1))
    entries = jnp.diagonal(diag, axis1=1, axis2=2)
    anchor = entries[:, :1]
    anchor = jnp.where(anchor == 0, jnp.max(jnp.abs(entries)), anchor)
    shift = jnp.where(entries == 0, anchor, 1e-4 * lambda_columns * entries) + 1e-12 * jnp.abs(anchor)
    return block_thomas_factor(lower, diag + shift[..., None] * jnp.eye(m), upper)


def newton_direction(
    force_map: Callable[[PyTree], PyTree],
    x0: PyTree,
    rhs: PyTree,
    cfg: Prec2DConfig,
    *,
    guess: PyTree | None = None,
    factors: Any = None,
):
    """Matrix-free Newton direction: solve ``J delta = rhs`` for ``delta``.

    ``J = d force_map / d x`` at ``x0`` (exact HVP via :func:`flat_operator`),
    solved with restarted flexible GMRES (:func:`solvax.gmres`).  For the VMEC
    Newton step pass ``force_map = g`` (the 1D-preconditioned force),
    ``x0 = state`` and ``rhs = -g(state)`` so that ``delta = -J^{-1} g`` is the
    descent-consistent Newton update used in place of the raw force.

    Parameters
    ----------
    force_map, x0:
        As in :func:`flat_operator`.
    rhs:
        Right-hand side pytree, same structure as ``x0``.
    cfg:
        :class:`Prec2DConfig` supplying the GMRES parameters.
    guess:
        Optional initial-guess pytree for ``delta`` (defaults to zeros).
    factors:
        Optional :func:`block_hessian_factors` of an approximate ``J`` for
        an ``(n_blocks, m)`` array ``x0``, applied as a right preconditioner.

    Returns
    -------
    ``(delta, solution)``: the Newton-direction pytree and the raw
    :class:`solvax.krylov.KrylovSolution` (``residual_norm``, ``iterations``,
    ``converged``) for diagnostics.
    """
    matvec, unravel, n = flat_operator(force_map, x0)
    b_flat = ravel_pytree(rhs)[0]
    x0_flat = None if guess is None else ravel_pytree(guess)[0]
    restart = min(int(cfg.gmres_restart), max(n, 1))
    precond = None if factors is None else (lambda v: block_thomas_solve(factors, v.reshape(jnp.shape(x0))).ravel())
    solution = gmres(
        matvec,
        b_flat,
        x0=x0_flat,
        precond=precond,
        restart=restart,
        rtol=float(cfg.gmres_rtol),
        atol=float(cfg.gmres_atol),
        max_restarts=int(cfg.gmres_max_restarts),
    )
    return unravel(solution.x), solution
