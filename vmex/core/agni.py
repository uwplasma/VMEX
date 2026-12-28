"""Global ideal-MHD stability with AGNI: the equilibrium adapter and ``vmex --stability``.

`AGNI <https://github.com/rahulgaur104/AGNI>`_ (``pip install "vmex[stability]"``,
Python 3.12 or newer) solves the ideal-MHD energy principle at finite toroidal
mode number with a conducting wall at the plasma boundary.

:func:`make_agni_map` returns a pure, traceable map from a converged
``(SpectralState, SolverRuntime)`` pair to an ``agnimhd.EquilibriumData`` on a
fixed AGNI node set.  The map is differentiable in the state and in the live
runtime arrays (boundary, flux, pressure), so it can be handed to
``agnimhd.growth_rate(..., equilibrium_map=...)`` for gradients of the
finite-n squared growth rate.  It performs no equilibrium solve and no file I/O.

Check eigenpair convergence separately from the equilibrium solve.  In
AGNI 0.3.1 the restricted optimize path holds the physical trial
vector fixed while differentiating the Rayleigh quotient.  At a finite
Lanczos budget, rerunning the solver under perturbations also moves the
trial vector.  Check the projected residual, spectral separation and mode
overlap before comparing derivatives.  An unresolved cluster does not
identify a differentiable individual mode.

Conventions (SI throughout)
---------------------------
AGNI's ``EquilibriumData`` is defined in PEST coordinates ``(rho, v, phi)`` with
``rho = sqrt(s)``, ``phi`` the geometric toroidal angle on one field period
``[0, 2*pi/nfp)`` and ``v`` the straight-field-line poloidal angle.  The change of
chart from VMEC's ``(s, u, zeta)`` is made in one place, the PEST root and the
matrix ``T = d(rho, u, zeta)/d(rho, v, phi)`` in :func:`make_agni_map`.  VMEX has
``signgs = -1`` (left-handed ``(s, u, zeta)``) and the lambda convention
``theta* = u + lambda``; the AGNI chart is therefore ``v = sigma * (u + lambda)``
with ``sigma = signgs``, so that ``(rho, v, phi)`` is right-handed in the sense of
the stored ``sqrtg`` sign convention (a single global sign, checked by
``EquilibriumData.validate``).
Consequently

- ``Psi = sigma * 2*pi * psi_edge = phiedge`` is the signed toroidal flux, and
  ``psi_r = rho * Psi / pi``, ``psi_rr = Psi / pi``;
- ``iota = sigma * chi'(s) / phi'(s)``;
- ``B = (psi_r / sqrtg) (iota e_v + e_phi)`` with ``e_a = dX/da`` at fixed PEST
  coordinates;
- ``sqrtg`` and its three partials are the determinant of the AGNI-chart
  Jacobian and its derivatives.  Every derivative is an explicit contraction of
  the spline/Fourier tables over all nodes at once (no nested autodiff), and the
  PEST root ``u + lambda(rho, u, nfp*phi) = sigma * v`` is differentiated by the
  implicit function theorem: ``sqrtg = sigma*nfp*det(dX/dx)/(1 + lambda_u)``.  The
  root is a vectorized Newton whose last step starts from a stop-gradient
  iterate, so reverse mode sees only the implicit derivative and the map jits
  to a value-and-gradient in seconds;
- ``J = curl B / mu0`` comes from the high-order lift's strong-force kernel
  (:mod:`vmex.core.strong_force`), or with ``force_balance=True`` from
  ``J x B = grad p`` and ``div J = 0`` on each surface; ``J^phi = J . grad(phi)``;
- the instability drive is delivered as the Cartesian vectors
  ``J x grad(rho)`` and ``(B . grad) grad(rho)``;
- ``a = sqrt(<A> / pi)`` with ``<A>`` the toroidal average of the enclosed
  cross-sectional area, ``A(phi) = int |e_rho x e_u| drho du`` at fixed ``phi``
  (full-cross-section quadrature, not the boundary Aminor of the wout).

Only the identity ``APHI`` map, ``lasym = False`` and ``lflip = False`` are
supported; anything else raises at construction.

:func:`run_stability` is the ``vmex --stability`` driver: it maps a WOUT to AGNI,
finds the most unstable mode of each toroidal mode family by a dense
eigensolve, prints a table and writes ``<case>_finite_n.png``; before that it
runs the infinite-n ballooning check of :mod:`vmex.core.ballooning_run`.
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import strong_force as sf

Array = Any

__all__ = ["make_agni_map", "run_stability"]


def _check_supported(runtime: Any, inp: Any | None) -> None:
    """Reject decks outside the validated envelope (host-side, concrete runtime)."""
    setup = runtime.setup
    if bool(setup.lasym):
        raise NotImplementedError("the AGNI adapter has not been validated for lasym=True")
    if bool(setup.lflip):
        raise NotImplementedError("the AGNI adapter does not support lflip=True decks")
    if inp is not None:
        aphi = np.asarray(inp.aphi, dtype=float).ravel()
        if aphi.size == 0 or aphi[0] != 1.0 or np.any(aphi[1:]):
            raise NotImplementedError("the AGNI adapter supports only the identity APHI map [1, 0, ...]")
    # The runtime keeps no APHI, but under the identity map the toroidal-flux
    # derivative is the constant psi_edge on both meshes.
    psi_edge = float(np.asarray(setup.psi_edge))
    phipf = np.asarray(setup.phipf, dtype=float)
    phips = np.asarray(setup.phips, dtype=float)[1:]
    scale = max(abs(psi_edge), np.finfo(float).tiny)
    if max(np.abs(phipf - psi_edge).max(), np.abs(phips - psi_edge).max()) > 1e-12 * scale:
        raise NotImplementedError("the AGNI adapter supports only the identity APHI map [1, 0, ...]")


@functools.lru_cache(maxsize=16)
def _spline_matrices(basis: Any, s: tuple[float, ...]) -> np.ndarray:
    """``d^d B_b/ds^d`` at the static points ``s`` for ``d = 0, 1, 2``, by de Boor's local recursion.

    This is the evaluator the high-order lift itself differentiates; the global
    ``basis_matrix`` recursion loses about ``1e-14`` at the right endpoint.
    """
    def row(x):
        return basis.evaluate(jnp.eye(basis.size), x, axis=-1)

    with jax.ensure_compile_time_eval():
        points = jnp.asarray(s)
        return np.stack([np.asarray(jax.vmap(f)(points)) for f in (row, jax.jacfwd(row), jax.jacfwd(jax.jacfwd(row)))])


@functools.lru_cache(maxsize=16)
def _profile_fit(basis: Any, s: tuple[float, ...]) -> np.ndarray:
    """Matrix from half-mesh profile samples at ``s`` to the spline coefficients the lift uses."""
    unit = np.eye(len(s))
    with jax.ensure_compile_time_eval():
        return np.stack([sf._constrained_spline_fit(basis, unit[j], np.asarray(s)) for j in range(len(s))], axis=1)


def _radial(hs: Any, rho: np.ndarray) -> tuple[Array, Array]:
    """Radial amplitudes and spline derivatives at the static radii ``rho``.

    ``A[t, f, a, i, k] = d^a/drho^a [rho^m q(rho^2)]`` for the cos/sin tables ``t``
    and the families ``f = (R, Z, lambda)``; ``Q[d, i, b] = d^d B_b(rho^2)/drho^d``.
    """
    s = rho ** 2
    b0, b1, b2 = _spline_matrices(hs.radial_basis, tuple(s))
    Q = jnp.asarray(np.stack([b0, 2.0 * rho[:, None] * b1, 2.0 * b1 + 4.0 * s[:, None] * b2]))
    m = np.asarray(hs.m, dtype=float)
    power = [rho[:, None] ** m, m * rho[:, None] ** np.maximum(m - 1.0, 0.0),
             m * (m - 1.0) * rho[:, None] ** np.maximum(m - 2.0, 0.0)]
    tables = jnp.stack([jnp.stack([hs.R_cos, hs.Z_cos, hs.L_cos]), jnp.stack([hs.R_sin, hs.Z_sin, hs.L_sin])])
    q = jnp.einsum("tfkb,dib->dtfik", tables, Q)
    amplitude = [power[0] * q[0], power[1] * q[0] + power[0] * q[1],
                 power[2] * q[0] + 2.0 * power[1] * q[1] + power[0] * q[2]]
    return jnp.stack(amplitude, axis=2), Q


def _jets(hs: Any, A: Array, u: Array, z: Array, orders: list[tuple[int, int, int]]) -> list[Array]:
    """Spectral derivatives ``d^a_rho d^b_u d^c_zeta`` of the families in ``A`` at ``(rho_i, u_im, z_im)``."""
    m, n = np.asarray(hs.m, dtype=float), np.asarray(hs.n, dtype=float)
    theta = m * u[..., None] - n * z[..., None]
    c, s = jnp.cos(theta), jnp.sin(theta)
    trig = ((c, s), (-s, c), (-c, -s))  # derivatives of (cos, sin) by order
    out = []
    for a, b, k in orders:
        factor = m ** b * (-n) ** k
        cos_part, sin_part = trig[b + k]
        out.append(jnp.einsum("fik,imk->fim", A[0, :, a] * factor, cos_part)
                   + jnp.einsum("fik,imk->fim", A[1, :, a] * factor, sin_part))
    return out


def _unit(*axes: int) -> tuple[int, int, int]:
    index = [0, 0, 0]
    for axis in axes:
        index[axis] += 1
    return tuple(index)


def _frame(hs: Any, A: Array, u: Array, z: Array) -> tuple[Array, ...]:
    """Position ``X``, ``E = dX/d(rho, u, zeta)``, ``H = d^2X`` and the lambda jet at the native points.

    Everything is flattened to ``N = u.size`` points; ``H[n, a, j, k] = d^2 X_a/dx_j dx_k``.
    """
    orders = [(0, 0, 0)] + [_unit(j) for j in range(3)] + [_unit(j, k) for j in range(3) for k in range(3)]
    jets = dict(zip(orders, _jets(hs, A, u, z, orders)))
    val = jets[orders[0]].reshape(3, -1)
    d1 = jnp.stack([jets[_unit(j)].reshape(3, -1) for j in range(3)], axis=-1)
    d2 = jnp.stack([jnp.stack([jets[_unit(j, k)].reshape(3, -1) for k in range(3)], -1) for j in range(3)], -2)
    phi = z.reshape(-1) / float(hs.nfp)
    cs, dcs = jnp.stack([jnp.cos(phi), jnp.sin(phi)], -1), jnp.stack([-jnp.sin(phi), jnp.cos(phi)], -1) / hs.nfp
    zeta = np.eye(3)[2]  # only zeta moves the toroidal angle
    w1 = dcs[:, :, None] * zeta
    w2 = -cs[:, :, None, None] / float(hs.nfp) ** 2 * zeta[:, None] * zeta
    R, R1, R2 = val[0], d1[0], d2[0]
    xy1 = R1[:, None, :] * cs[:, :, None] + R[:, None, None] * w1
    xy2 = (R2[:, None] * cs[:, :, None, None] + R1[:, None, :, None] * w1[:, :, None, :]
           + R1[:, None, None, :] * w1[:, :, :, None] + R[:, None, None, None] * w2)
    X = jnp.concatenate([R[:, None] * cs, val[1][:, None]], axis=-1)
    E = jnp.concatenate([xy1, d1[1][:, None, :]], axis=1)
    H = jnp.concatenate([xy2, d2[1][:, None]], axis=1)
    return X, E, H, val[2], d1[2], d2[2]


def _columns(E: Array) -> tuple[Array, Array]:
    """Return ``det(E)`` and ``E^-1`` (rows are the dual vectors) from the columns of ``E``."""
    e0, e1, e2 = E[..., 0], E[..., 1], E[..., 2]
    dual = jnp.stack([jnp.cross(e1, e2), jnp.cross(e2, e0), jnp.cross(e0, e1)], axis=1)
    det = jnp.sum(e0 * dual[:, 0], axis=-1)
    return det, dual / det[:, None, None]


def _bracketed_root(f: Callable[[Array], tuple[Array, Array]], target: Array, bound: Array,
                    iterations: int) -> Array:
    """Root of ``g(u) = u + lambda(u) - target`` with ``|lambda| <= bound``, by Newton kept inside a bracket.

    ``f(u)`` returns ``(g, dg/du)``.  The root lies in ``[target - bound, target + bound]``, where ``g``
    changes sign; each step narrows that bracket by the sign of ``g`` and takes the Newton point when it
    falls inside, the midpoint otherwise.  Plain Newton from ``u = target`` diverges once ``|lambda_u|``
    nears 1, which happens on the outer surfaces of finite-beta equilibria with low edge iota.
    """
    def step(_, carry):
        u, lo, hi = carry
        g, slope = f(u)
        # A point with g = 0 narrows neither side, so an exact root (and a stationary step) stays in place.
        lo, hi = jnp.where(g < 0.0, u, lo), jnp.where(g > 0.0, u, hi)
        newton = u - g / slope
        inside = (slope > 0.0) & (newton >= lo) & (newton <= hi)
        return jnp.where(inside, newton, 0.5 * (lo + hi)), lo, hi

    lo, hi = target - bound, target + bound
    return jax.lax.fori_loop(0, iterations, step, (target + 0.0 * bound, lo, hi))[0]


def _pest_root(g: Callable[[Array, Array], tuple[Array, Array]], table: Array, target: Array,
               bound: Callable[[Array], Array], iterations: int) -> Array:
    """Root ``u(table)`` of ``g(table, u) = 0`` and its derivatives by two live Newton steps.

    ``g(table, u)`` returns ``(g, dg/du)`` and ``bound(table)`` the bracket half-width around ``target``.
    The bracketed iteration runs on detached coefficients and gives the seed ``u0``; two Newton steps
    ``N(u) = u - g / g_u`` on the live coefficients follow.  At an exact regular root (``g = 0``,
    ``g_u != 0``) ``N_u = 0``, so ``N(N(u0))`` differentiates to the implicit first and second derivatives
    exactly.  Off the root they are approximate: near a fold (``g_u = 0.05``) a seed 2.4e-2 off the root
    leaves the value 1e-7 off and the first derivative 8e-5 off.  Third and higher derivatives are not
    the implicit ones.
    """
    frozen = jax.lax.stop_gradient(table)
    u = jax.lax.stop_gradient(_bracketed_root(lambda u: g(frozen, u), target, bound(frozen), iterations))
    for _ in range(2):
        u = u - jnp.divide(*g(table, u))
    return u


#: Smallest certified 1 + lambda_u accepted on a surface: below it the chart folds or the PEST Jacobian
#: divides by a near-zero denominator.
CHART_FLOOR = 1e-2
#: Largest PEST-root residual accepted on AGNI's nodes.
ROOT_TOLERANCE = 1e-9


def _chart_margin(lam_cos: Array, lam_sin: Array, m: np.ndarray, n: np.ndarray, oversample: int = 8) -> Array:
    """Certified lower bound of ``D = 1 + d lambda/du`` on each surface, ``(n_surfaces,)``.

    ``lambda = sum c cos(m u - n z) + s sin(m u - n z)``.  ``D`` is sampled on a uniform ``(u, z)`` grid of
    ``oversample * (max m + 1)`` by ``oversample * (max |n| + 1)`` points.  At the minimum of the periodic
    ``D`` its gradient vanishes, and the nearest node is at most half a spacing ``(du, dz)`` away, so by
    Taylor's theorem ``min D >= min over nodes - 0.5 sum hypot(c, s) |m| (|m| du + |n| dz)^2``, the last term
    bounding the Hessian along that offset.  A positive bound is sufficient for ``u + lambda`` to be a
    monotone, invertible chart of ``u``, not necessary: a fold (``D < 0`` somewhere) gives a finite but
    wrong map, and a bound near zero flags a near-flat denominator in the PEST Jacobian.
    """
    m, n = np.asarray(m, dtype=float), np.asarray(n, dtype=float)
    n_u, n_z = oversample * (int(m.max()) + 1), oversample * (int(np.abs(n).max()) + 1)
    u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    z = np.linspace(0.0, 2.0 * np.pi, n_z, endpoint=False)
    theta = m * u[:, None, None] - n * z[None, :, None]
    lam_u = jnp.einsum("ik,uzk->iuz", lam_cos * m, -np.sin(theta)) + jnp.einsum("ik,uzk->iuz", lam_sin * m, np.cos(theta))
    curvature = np.abs(m) * (np.pi * np.abs(m) / n_u + np.pi * np.abs(n) / n_z) ** 2
    return 1.0 + jnp.min(lam_u, axis=(1, 2)) - 0.5 * jnp.hypot(lam_cos, lam_sin) @ curvature


def _minor_radius(hs: Any, quadrature: tuple[int, int, int]) -> Array:
    """Zeta-averaged enclosed cross-section area, as an effective radius ``sqrt(<A>/pi)``."""
    n_rho, n_u, n_z = quadrature
    x, w = np.polynomial.legendre.leggauss(n_rho)
    rho, w = 0.5 * (x + 1.0), 0.5 * w
    u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    z = np.linspace(0.0, 2.0 * np.pi, n_z, endpoint=False)  # nfp*phi, one period
    _, U, Z = np.meshgrid(rho, u, z, indexing="ij")
    E = _frame(hs, _radial(hs, rho)[0], jnp.asarray(U.reshape(n_rho, -1)), jnp.asarray(Z.reshape(n_rho, -1)))[1]
    dA = jnp.linalg.norm(jnp.cross(E[..., 0], E[..., 1]), axis=-1).reshape(n_rho, n_u, n_z)
    area = jnp.einsum("i,ijk->k", jnp.asarray(w), dA) * (2.0 * np.pi / n_u)
    return jnp.sqrt(jnp.mean(area) / np.pi)


def _current_harmonics(iota, m, k, represented, c, sqrtg_hat, curl_hat):
    """Use the equilibrium current on every shell for a resonant harmonic."""
    den = m * iota + k
    # Allow roundoff in both flux derivatives, their ratio and the product
    # with m. For k = 0 there is no cancellation, so keep exact contact.
    eps = 4 * jnp.finfo(den.dtype).eps * jnp.abs(k)
    resonant = (den.min(axis=0) <= eps) & (den.max(axis=0) >= -eps)
    solve = represented & ~resonant
    # Mask before dividing so a zero on an interior shell cannot poison the VJP.
    factor = -c * m / jnp.where(solve, den, 1.0)
    return jnp.where(resonant, curl_hat, jnp.where(solve, factor * sqrtg_hat, 0.0))


def make_agni_map(
    runtime: Any,
    nodes: dict,
    *,
    radius_quadrature: tuple[int, int, int] = (24, 48, 8),
    newton_iterations: int = 30,
    inp: Any | None = None,
    force_balance: bool = False,
    density: Callable[[np.ndarray], Any] | None = None,
) -> Callable[..., Any]:
    """Build ``map(pair) -> agnimhd.EquilibriumData`` on a fixed AGNI node set.

    Parameters
    ----------
    runtime
        Concrete ``SolverRuntime`` fixing the radial grid, mode table and
        boundary-condition rules; only static data (the lift projectors, the
        node tensor, the radius quadrature) is closed over.  The live arrays
        always come from the ``pair`` passed to the map.
    nodes
        ``agnimhd.Basis.nodes_and_diffmat(nfp, family)[0]``: 1-D ``rho``,
        ``theta`` (PEST ``v``) and ``zeta`` (geometric ``phi``) node arrays;
        the tensor is built rho-major, ``n = (i*n_theta + j)*n_zeta + k``.
    radius_quadrature
        ``(n_rho, n_u, n_zeta)`` Gauss/trapezoid points for the cross-section
        area that defines ``a``.
    newton_iterations
        Fixed trip count of the bracketed Newton iteration for the PEST root.
    inp
        Optional ``VmecInput`` used to check ``APHI`` explicitly; without it the
        identity map is inferred from the runtime flux profiles.
    force_balance
        Replace ``curl B / mu0`` by the current that satisfies force balance on
        each surface (see ``_force_balance_current``); needs uniform ``theta``
        and ``zeta`` nodes. Harmonics for which ``m iota + k`` touches or
        crosses zero on the sampled radial range retain the equilibrium
        current on all shells. Changing this set can change the current
        discontinuously. Derivatives apply only within a fixed set.
    density
        Optional mass-density weight of AGNI's kinetic energy as a function of
        the normalized toroidal flux ``s``, for example ``n_e(s) / n_e(0)``.
        It is evaluated once on the radial nodes and must be finite and
        positive there. It weights the kinetic energy only, so it changes the
        size of an unstable growth rate but not the marginal point, where the
        potential energy changes sign. ``None`` keeps a uniform density.

    Returns
    -------
    ``map(pair, extras=False)``; ``pair = (state, runtime)``.  With
    ``extras=True`` it returns ``(eq, extras)`` where ``extras`` holds the
    per-node PEST-root residual, ``B``, ``J``, ``e`` (the Jacobian columns
    ``e_rho, e_v, e_phi``, shape ``(n, 3, 3)``), ``B . grad(phi)``, the
    Cartesian node positions ``X`` and the ``(n, 3)`` PEST node coordinates.

    Raises
    ------
    NotImplementedError
        For ``lasym``, ``lflip`` or a non-identity ``APHI``.
    """
    from agnimhd import EquilibriumData  # optional dependency, imported lazily

    _check_supported(runtime, inp)
    nfp = int(runtime.resolution.nfp)
    rho_n, v_n, phi_n = (np.asarray(nodes[k], dtype=float) for k in ("rho", "theta", "zeta"))
    if phi_n.min() < 0.0 or phi_n.max() >= 2.0 * np.pi / nfp:
        raise ValueError("nodes['zeta'] must be the geometric angle on one field period [0, 2*pi/nfp)")
    shape = (rho_n.size, v_n.size, phi_n.size)
    weight = None
    if density is not None:
        radial = np.broadcast_to(np.asarray(density(rho_n ** 2), dtype=float), rho_n.shape)
        if not np.all(np.isfinite(radial) & (radial > 0.0)):
            raise ValueError("density must be finite and positive on every radial node")
        weight = jnp.asarray(np.repeat(radial, v_n.size * phi_n.size))
    R, V, P = np.meshgrid(rho_n, v_n, phi_n, indexing="ij")
    points = jnp.asarray(np.stack([R.ravel(), V.ravel(), P.ravel()], axis=1))
    lift = sf.traced_lift(runtime)
    sigma = float(runtime.setup.signgs)
    cells = points.shape[0] // rho_n.size
    v2, z2 = (jnp.asarray(points[:, k]).reshape(rho_n.size, cells) for k in (1, 2))
    z2 = nfp * z2  # native toroidal angle zeta = nfp*phi
    e_rho = jnp.asarray(np.eye(3)[0])
    rho = points[:, 0]
    dot = lambda a, b: jnp.sum(a * b, axis=-1)  # noqa: E731

    def fields(hs: Any, icurv: Array) -> dict[str, Array]:
        A, Q = _radial(hs, rho_n)
        lam_table = A[:, 2:3]

        def residual(table, u):
            lam, lam_u = _jets(hs, table, u, z2, [(0, 0, 0), (0, 1, 0)])
            return u + lam[0] - sigma * v2, 1.0 + lam_u[0]

        # PEST root u + lambda(rho, u, nfp*phi) = sigma*v, with the implicit-function derivative.
        u = _pest_root(residual, lam_table, sigma * v2,
                       lambda t: jnp.sum(jnp.abs(t[:, 0, 0]), axis=(0, 2))[:, None],  # |lambda| <= sum |lambda_mn|
                       int(newton_iterations))
        chart = jnp.min(_chart_margin(A[0, 2, 0], A[1, 2, 0], hs.m, hs.n))
        X, E, H, lam, lam1, lam2 = _frame(hs, A, u, z2)
        sg, Einv = _columns(E)
        D = 1.0 + lam1[:, 1]
        # PEST chart x = (rho, u(rho, v, phi), nfp*phi) and e = E T.
        one, zero = jnp.ones_like(D), jnp.zeros_like(D)
        T = jnp.stack([jnp.stack([one, zero, zero], -1),
                       jnp.stack([-lam1[:, 0] / D, sigma / D, -nfp * lam1[:, 2] / D], -1),
                       jnp.stack([zero, zero, nfp * one], -1)], axis=1)
        e = E @ T
        g = jnp.einsum("nai,naj->nij", e, e)
        # d det(E) by Jacobi's formula; sqrtg = sigma*nfp*det(E)/(1 + lambda_u).
        d_sg = sg[:, None] * jnp.einsum("nia,naik->nk", Einv, H)
        d_q = d_sg / D[:, None] - (sg / D ** 2)[:, None] * lam2[:, 1, :]
        d_sqrtg = sigma * nfp * jnp.einsum("nk,nkj->nj", d_q, T)
        # Profiles of rho and their rho-derivatives, broadcast to the nodes.
        phip, chip, pres = (jnp.repeat(x, cells, axis=-1) for x in jnp.einsum(
            "pb,dib->pdi", jnp.stack([hs.phipf, hs.chipf, hs.pressure]), Q[:2]))
        # Contravariant field B^j = F b_j, F = 2 rho/sqrtg_native, and its native derivatives.
        F = 2.0 * rho / sg
        b = jnp.stack([zero, chip[0] / nfp - phip[0] * lam1[:, 2], phip[0] * D], -1)
        db = jnp.stack([jnp.zeros_like(d_sg),
                        e_rho * (chip[1] / nfp - phip[1] * lam1[:, 2])[:, None] - phip[0][:, None] * lam2[:, 2, :],
                        e_rho * (phip[1] * D)[:, None] + phip[0][:, None] * lam2[:, 1, :]], axis=1)
        dF = (2.0 * e_rho - F[:, None] * d_sg) / sg[:, None]
        B_sup = F[:, None] * b
        dB_sup = dF[:, None, :] * b[:, :, None] + F[:, None, None] * db
        B = jnp.einsum("naj,nj->na", E, B_sup)
        dB = jnp.einsum("najk,nj->nak", H, B_sup) + jnp.einsum("naj,njk->nak", E, dB_sup)
        dB_cov = jnp.einsum("naik,na->nik", H, B) + jnp.einsum("nai,nak->nik", E, dB)
        curl = jnp.stack([dB_cov[:, 2, 1] - dB_cov[:, 1, 2], dB_cov[:, 0, 2] - dB_cov[:, 2, 0],
                          dB_cov[:, 1, 0] - dB_cov[:, 0, 1]], axis=-1)
        J = jnp.einsum("naj,nj->na", E, curl) / (sf.MU0 * sg)[:, None]
        gr = Einv[:, 0]  # grad(rho), the first dual vector
        grad_phi = jnp.stack([-X[:, 1], X[:, 0], jnp.zeros_like(D)], -1) / (X[:, 0] ** 2 + X[:, 1] ** 2)[:, None]
        if force_balance:
            F00 = None
            if prescribed_current:  # dI/drho = 2 pi <sqrtg J^phi> from the deck's I(s), not from curl B
                fit = jnp.asarray(_profile_fit(hs.radial_basis, s_half))
                F00 = sigma * jnp.einsum("ib,bj,j->i", Q[1], fit, icurv[1:]) / sf.MU0
            J = _force_balance_current(J, e, dot(B, grad_phi), grad_phi, sigma * chip[0] / phip[0], pres[1], F00)
        # (B . grad) grad(rho) = -(E^-1 (B^k d_k E) E^-1)[0]
        bgg = -jnp.einsum("nb,nbc,nca->na", gr, jnp.einsum("nbck,nk->nbc", H, B_sup), Einv)
        return dict(
            g_rr=g[:, 0, 0], g_rv=g[:, 0, 1], g_rp=g[:, 0, 2], g_vv=g[:, 1, 1], g_vp=g[:, 1, 2], g_pp=g[:, 2, 2],
            g_sup_rr=dot(gr, gr), sqrtg=dot(e[..., 0], jnp.cross(e[..., 1], e[..., 2])),
            sqrtg_r=d_sqrtg[:, 0], sqrtg_v=d_sqrtg[:, 1], sqrtg_p=d_sqrtg[:, 2],
            J_sup_zeta=dot(J, grad_phi), abs_J=jnp.linalg.norm(J, axis=-1),
            iota=sigma * chip[0] / phip[0], p=pres[0], p_r=pres[1],
            J_cross_grad_rho=jnp.cross(J, gr), B_dot_grad_grad_rho=bgg,
            _B=B, _J=J, _Bphi=dot(B, grad_phi),
            _root=u.reshape(-1) + lam - sigma * points[:, 1], _e=e, _X=X, _chart=chart,
        )

    prescribed_current = int(np.asarray(runtime.setup.ncurr)) == 1
    s_half = tuple(np.asarray(runtime.setup.s_half, dtype=float)[1:])
    m_eq, n_eq = int(np.max(runtime.modes.m)), int(np.max(np.abs(runtime.modes.n)))
    m_fft = np.fft.fftfreq(shape[1], 1.0 / shape[1])[None, :, None]
    k_fft = nfp * np.fft.fftfreq(shape[2], 1.0 / shape[2])[None, None, :]
    represented = (np.abs(m_fft) <= m_eq) & (np.abs(k_fft) <= n_eq * nfp) & (m_fft != 0)

    def _force_balance_current(J, e, B_phi, grad_phi, iota, p_r, F00):
        """``J`` with ``J^rho = 0``, ``J x B = grad p`` and ``div J = 0`` on each surface.

        With ``F = sqrtg J^phi`` and ``sqrtg J^v = iota F + sqrtg p_r/psi_r``, ``div J = 0`` reads
        ``(iota d_v + d_phi) F = -(p_r/psi_r) d_v sqrtg``, solved per Fourier mode of the
        equilibrium's range (Pfirsch-Schlueter current). The surface average of ``F``, the net
        current profile, is ``F00`` (from the deck's current profile) or else the average of ``curl B``.
        """
        sqrtg = dot(e[..., 0], jnp.cross(e[..., 1], e[..., 2]))
        S, F_curl = sqrtg.reshape(shape), (sqrtg * dot(J, grad_phi)).reshape(shape)
        c = (p_r / (B_phi * sqrtg)).reshape(shape)[:, :1, :1]  # p_r / psi_r
        io = iota.reshape(shape)[:, :1, :1]
        F_curl_hat = jnp.fft.fft2(F_curl, axes=(1, 2))
        F_hat = _current_harmonics(io, m_fft, k_fft, represented, c, jnp.fft.fft2(S, axes=(1, 2)), F_curl_hat)
        F_hat = F_hat.at[:, 0, 0].set(F00 * S[0].size if F00 is not None else F_curl_hat[:, 0, 0])
        F = jnp.real(jnp.fft.ifft2(F_hat, axes=(1, 2))).reshape(-1)
        io, c = (jnp.broadcast_to(x, shape).reshape(-1) for x in (io, c))
        return ((io * F / sqrtg + c)[:, None] * e[..., 1] + (F / sqrtg)[:, None] * e[..., 2])

    @functools.partial(jax.jit, static_argnames="extras")
    def agni_map(pair: tuple[Any, Any], extras: bool = False):
        state, live = pair
        hs = lift(state, live)
        fields_ = fields(hs, live.setup.icurv)
        Psi = sigma * 2.0 * jnp.pi * live.setup.psi_edge
        root = jnp.max(jnp.abs(jax.lax.stop_gradient(fields_["_root"])))
        chart = jax.lax.stop_gradient(fields_["_chart"])
        valid = (root <= ROOT_TOLERANCE) & (chart > CHART_FLOOR)
        # Fail closed: without a converged root on a certified chart every field is multiplied by NaN, so the
        # value and every derivative of a growth rate computed from it (also inside a traced optimization)
        # are NaN rather than finite and wrong.  When valid the factor is exactly 1.
        guard = jnp.where(valid, 1.0, jnp.nan)
        public = {k: v * guard for k, v in fields_.items() if not k.startswith("_")}
        eq = EquilibriumData(
            n_rho=shape[0], n_theta=shape[1], n_zeta=shape[2],
            a=_minor_radius(hs, radius_quadrature) * guard, NFP=nfp,
            psi_r=rho * Psi / jnp.pi * guard, psi_rr=jnp.full_like(rho, 1.0) * Psi / jnp.pi * guard,
            density=None if weight is None else weight * guard, validate=False, **public,
        )
        if not extras:
            return eq
        return eq, {"root_residual": fields_["_root"], "chart_margin": chart, "valid": valid,
                    "B": fields_["_B"] * guard, "J": fields_["_J"] * guard, "e": fields_["_e"] * guard,
                    "B_dot_grad_phi": fields_["_Bphi"] * guard, "X": fields_["_X"] * guard, "points": points}

    return agni_map


# ---------------------------------------------------------------------------
# vmex --stability
# ---------------------------------------------------------------------------

#: Default ``(n_rho, mpol, ntor)`` of the displacement: radial Lobatto shells and
#: the Fourier bandwidth.  ``ntor`` is 0 for an axisymmetric equilibrium.
DEFAULT_RESOLUTION = {"stellarator": (10, 5, 4), "tokamak": (32, 12, 0)}
_AUTOMORPHISM = {"eps": 0.02, "x_0": 0.6, "m_1": 2.5, "m_2": 3.0}  # inner cutoff rho = eps
_NOISE_FLOOR = 1e-9  # |gamma^2| below this is round-off, not a growth rate


def _basis(resolution: tuple[int, int, int]):
    """Lobatto shells restricted to the represented Fourier space; angular nodes oversample the bandwidth.

    ``n_zeta`` is a multiple of 4 so that the planes 0, 1/4 and 1/2 of a period are nodes.
    """
    import agnimhd as ag

    n_rho, mpol, ntor = resolution
    n_zeta = 4 * -(-(2 * ntor + 14) // 4) if ntor else 1
    return ag.Basis(n_rho, 2 * mpol + 16, n_zeta, radial="lobatto", automorphism=_AUTOMORPHISM,
                    mpol=mpol, ntor=ntor or None, restrict=True)


def _top_mode(eq, basis, family: int, axisym: bool, emit):
    """``(gamma2, v, residual, op)`` of the most unstable mode of one family, by a dense eigensolve.

    The matrix is the whitened operator on the represented space, ``H = U^H A U``, built
    in column blocks from the matrix-free ``A``; when agnimhd provides ``represented_shells``, ``U`` is applied
    one radial shell at a time and never formed, so the ``r x r`` matrix ``H`` is the only
    large array.  A dense ``eigh`` needs no shift, so it cannot lock onto a mode other
    than the lowest.  The residual ``||H y + gamma2 y||`` of the unit eigenvector is on
    the scale of ``gamma2``.
    """
    import agnimhd as ag
    import agnimhd.assemble as asm
    import scipy.linalg

    t0 = time.perf_counter()
    config = ag.AssemblyConfig(axisym=True, n_mode_axisym=family) if axisym else ag.AssemblyConfig()
    _, diffmat = basis.nodes_and_diffmat(eq.NFP, 0 if axisym else family)
    op, dtype = asm.matfree_operator(eq, diffmat, config), asm.operator_dtype(config, diffmat)
    if hasattr(asm, "represented_shells"):
        shells = asm.represented_shells(op, diffmat)
        expand, reduce, r = shells.expand_vector, shells.reduce_vector, shells.r
    else:  # no represented_shells: U written out
        U = jax.jit(lambda: asm.represented_basis(op, diffmat))()
        expand, reduce, r = (lambda y: U @ y), (lambda x: U.conj().T @ x), U.shape[1]
    name = f"n = {family}" if axisym else f"family {family}"
    emit(f"   {name}: operator {r} x {r} {'complex' if np.dtype(dtype).kind == 'c' else 'real'}")
    columns = jax.jit(jax.vmap(lambda j: reduce(op["Ax"](expand(jnp.zeros(r, dtype).at[j].set(1))))))
    H = np.empty((r, r), dtype=dtype)
    for j in range(0, r, 32):
        H[:, j:j + 32] = np.asarray(columns(jnp.arange(j, min(j + 32, r)))).T
    if not np.isfinite(H).all():
        raise FloatingPointError(
            f"{name}: AGNI's operator has {H.size - np.count_nonzero(np.isfinite(H))} non-finite entries, so it "
            "has no eigenvalues; the equilibrium mapped to AGNI's nodes is not finite")
    lam, y = scipy.linalg.eigh(H, subset_by_index=[0, 0], overwrite_a=True, check_finite=False)
    gamma2, y = -float(lam[0]), y[:, 0]
    residual = float(np.linalg.norm(np.asarray(reduce(op["Ax"](expand(y)))) + gamma2 * y))
    emit(f"   {name}: gamma^2 = {gamma2:+.4e} ({time.perf_counter() - t0:.1f} s)")
    return gamma2, expand(y), residual, op


def _checked(agni_map: Callable[..., Any], pair: tuple[Any, Any]):
    """``(eq, extras)`` of the map, or ``FloatingPointError`` when its PEST chart is not established."""
    eq, extras = jax.jit(lambda p: agni_map(p, extras=True))(pair)
    root, chart = float(jnp.max(jnp.abs(extras["root_residual"]))), float(extras["chart_margin"])
    if not root <= ROOT_TOLERANCE:
        raise FloatingPointError(f"the straight-field-line angle did not converge to {ROOT_TOLERANCE:g} on "
                                 f"AGNI's nodes (PEST-root residual {root:.1e})")
    if not chart > CHART_FLOOR:
        raise FloatingPointError(f"unable to certify the straight-field-line chart: the certified lower bound of "
                                 f"1 + d(lambda)/du is {chart:.2e}, below {CHART_FLOOR:g}")
    return eq, extras


def require_agnimhd() -> None:
    """Raise ImportError with the fix when agnimhd is missing (it needs Python 3.12) or below its floor."""
    from .._compat import require_optional

    require_optional("agnimhd", "vmex --stability")


def _equilibrium(wout_path, reconverge: bool, emit):
    """``(inp, state, runtime)`` of a WOUT, optionally re-converged at its own ``ns`` before the analysis."""
    import dataclasses

    from .input import VmecInput
    from .multigrid import solve_multigrid
    from .restart import state_from_wout
    from .solver import prepare_runtime, resolution_from_input
    from .wout import read_wout

    wout, inp = read_wout(wout_path), VmecInput.from_wout(wout_path)
    runtime = prepare_runtime(inp, resolution_from_input(inp, ns=int(wout.ns)))
    if not reconverge:
        return inp, state_from_wout(wout, inp=inp), runtime
    t0, before = time.perf_counter(), float(wout.fsqr) + float(wout.fsqz) + float(wout.fsql)
    result = solve_multigrid(dataclasses.replace(inp, niter_array=np.asarray([5000])), restart_from=wout,
                             verbose=False, raise_on_max_iterations=False)
    after = float(result.fsqr) + float(result.fsqz) + float(result.fsql)
    emit(f" Re-converged the WOUT at ns = {int(wout.ns)}: {int(result.iterations)} iterations, "
         f"fsqr + fsqz + fsql {before:.1e} -> {after:.1e} ({time.perf_counter() - t0:.1f} s)")
    return inp, result.state, runtime


def run_stability(wout_path, outdir, *, families=None, resolution=None, reconverge=True, ballooning="profile",
                  emit=print) -> list[dict]:
    """Solve the toroidal mode families of a WOUT with AGNI; print a table and write ``<case>_finite_n.png``.

    A stellarator with ``NFP`` field periods has ``NFP`` families, ``n = q + NFP k``;
    family ``NFP - q`` is the complex conjugate of family ``q``, with the same
    ``gamma^2``, so the distinct families are ``q = 0 ... NFP // 2``.  ``families``
    may name any ``q < NFP``; it is mapped to its distinct partner.  For an
    axisymmetric equilibrium a family is one toroidal mode number ``n``
    (default 1, 2, 3).  ``resolution`` is ``(n_rho, mpol, ntor)`` of the
    displacement (``DEFAULT_RESOLUTION``).  ``reconverge`` re-solves the WOUT at
    its own ``ns`` first; skip it for a WOUT this process has just solved.
    ``ballooning`` runs the infinite-n check of :mod:`vmex.core.ballooning_run`
    first: ``"profile"`` (default) writes ``<case>_ballooning.png`` and
    ``.npz``, ``"scan"`` adds the ``(alpha, theta_k)`` scan, ``"off"`` skips it.
    Returns one record per distinct family.

    Raises ImportError if Python is older than 3.12 or agnimhd is missing,
    after the ballooning check, which does not need AGNI.
    """
    t0 = time.perf_counter()
    if ballooning not in ("off", "profile", "scan"):
        raise ValueError(f"ballooning must be 'off', 'profile' or 'scan', got {ballooning!r}")
    if ballooning == "off":
        require_agnimhd()
    inp, state, runtime = _equilibrium(wout_path, reconverge, emit)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    stem = Path(outdir) / f"{Path(wout_path).stem.removeprefix('wout_')}"
    if ballooning != "off":
        from .ballooning_run import run_ballooning

        run_ballooning(state, runtime, f"{stem}_ballooning", scan=ballooning == "scan", emit=emit)
    require_agnimhd()
    from agnimhd.plotting import mode_displacement

    nfp, axisym = int(inp.nfp), int(inp.ntor) == 0
    resolution = tuple(resolution or DEFAULT_RESOLUTION["tokamak" if axisym else "stellarator"])
    if axisym:
        resolution, families = (*resolution[:2], 0), sorted(set(families or (1, 2, 3)))
        if min(families) < 1:
            raise ValueError("families of an axisymmetric equilibrium are toroidal mode numbers n >= 1")
    else:
        families = sorted({min(q, nfp - q) for q in (families if families is not None else range(nfp))})
        if any(not 0 <= q <= nfp // 2 for q in families):
            raise ValueError(f"families are 0 ... {nfp - 1}")
    basis = _basis(resolution)
    nodes, _ = basis.nodes_and_diffmat(nfp, 0)
    shape = (basis.n_rho, basis.n_theta, basis.n_zeta)
    size = 3 * resolution[0] * (2 * resolution[1] + 1) * (2 * resolution[2] + 1)
    gigabytes = 1.0 + 16 * size ** 2 / 1e9 + 3.4e-4 * np.prod(shape)  # measured: the complex H and the matvec batches
    seconds = len(families) * 2.5 * (size / 2600) ** 3  # measured on a 10-core laptop
    emit(f" AGNI finite-n ideal-MHD stability, conducting wall at the boundary: {Path(wout_path).name}")
    emit(f"   resolution: {resolution[0]} radial shells over {_AUTOMORPHISM['eps']} <= rho <= 1, "
         f"bandwidth (mpol, ntor) = {resolution[1:]}, nodes {shape}; about {gigabytes:.1f} GB, {seconds:.0f} s")
    if gigabytes > 16 or seconds > 300:
        emit("   WARNING: this resolution is far above a laptop budget (2 minutes, 16 GB)")
    agni_map = make_agni_map(runtime, nodes, inp=inp, force_balance=True)
    eq, extras = _checked(agni_map, (state, runtime))
    emit(f"   mapped to AGNI nodes, a = {float(eq.a):.4g} m ({time.perf_counter() - t0:.1f} s)")
    rows, fine = [], None
    for q in families:
        gamma2, v, residual, op = _top_mode(eq, basis, q, axisym, emit)
        xi = mode_displacement(eq, op, v)[..., 0]
        peak = float(np.asarray(nodes["rho"])[np.argmax(np.abs(xi).max(axis=(1, 2)))])
        if gamma2 <= _NOISE_FLOOR:
            result = "no instability in the represented space"
        elif peak <= float(nodes["rho"][1]):
            result = "not resolved near the axis"
        else:
            result = "unstable"
        if result == "unstable" and axisym:  # a continuum mode falls as 1/n_rho^2; a discrete one stays
            if fine is None:
                fine = _basis((3 * resolution[0] // 2, *resolution[1:]))
                fine_map = make_agni_map(runtime, fine.nodes_and_diffmat(nfp, 0)[0], inp=inp, force_balance=True)
                fine = (fine, _checked(fine_map, (state, runtime))[0])
            emit(f"   n = {q}: checking at {fine[0].n_rho} radial shells, where a continuum mode falls to 0.44")
            if _top_mode(fine[1], fine[0], q, axisym, emit)[0] < 0.6 * gamma2:
                result = "not converged in radial resolution (continuum)"
        label = (f"n = {q}" if axisym else f"family {q}" if 2 * q in (0, nfp)
                 else f"families {q} and {nfp - q}")
        modes = "" if axisym else f" (n = {'±' if 0 < 2 * q < nfp else ''}{q} + {nfp}k)"
        rows.append(dict(family=q, label=label + modes, gamma2=gamma2, residual=residual, rho_peak=peak,
                         result=result, xi_rho=xi))
    emit(f" {'family':<36} {'gamma^2':>11}  {'residual':>8}  {'rho_peak':>8}  result")
    for row in rows:
        emit(f" {row['label']:<36} {row['gamma2']:>+11.4e}  {row['residual']:>8.1e}  {row['rho_peak']:>8.2f}  "
             f"{row['result']}")
    if any(row["result"] == "not resolved near the axis" for row in rows):
        emit("   A mode on the innermost shell is not resolved: rerun with more radial shells "
             "(--stability-resolution) and a WOUT solved at higher ns.")
    if any(row["result"].startswith("no instability") for row in rows):
        emit(_larger_space_hint(resolution, axisym))
    emit("   gamma^2 = (growth rate * a / v_A)^2, v_A from B = |Psi| / (pi a^2) and unit mass density. It depends "
         "on the resolution above and on the equilibrium's ns, mpol and ntor.")
    figure = _plot_families(rows, np.asarray(extras["X"]).reshape(*shape, 3), nfp, axisym,
                            Path(f"{stem}_finite_n.png"))
    emit(f" Wrote finite-n stability figure: {figure} ({time.perf_counter() - t0:.1f} s in all)")
    return [{k: v for k, v in row.items() if k != "xi_rho"} for row in rows]


def _larger_space_hint(resolution, axisym: bool) -> str:
    """What to do after "no instability"; the example only where it is larger in shells and bandwidth."""
    example = (16, 8, 4)
    larger = not axisym and resolution[0] < example[0] and resolution[1] < example[1] and resolution[2] <= example[2]
    return ("   No instability found is not a proof of stability. A larger basis may hold one.\n"
            "   Repeat with more shells and a larger bandwidth"
            + (f", for example --stability-resolution {' '.join(map(str, example))}." if larger else " than this one."))


def _plot_families(rows, X, nfp: int, axisym: bool, path: Path) -> Path:
    """One row per family: ``xi^rho`` at three toroidal planes of a field period, contoured in ``(R, Z)``.

    The overall amplitude and phase of an eigenvector are arbitrary, so each row
    is one real phase (AGNI's choice for complex modes) normalized to its maximum.
    A stellarator row shows the node planes ``phi = 0, 1/4, 1/2`` of a period;
    an axisymmetric mode ``xi(rho, v) exp(i n phi)`` is shown at ``phi = 0``,
    a quarter and half a toroidal wavelength.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    R, Z = np.hypot(X[..., 0], X[..., 1]), X[..., 2]
    close = lambda a: np.concatenate([a, a[:, :1]], axis=1)  # noqa: E731  (periodic in v)
    fig = plt.figure(figsize=(10, 3.3 * len(rows)), layout="constrained")
    for row, sub in zip(rows, np.asarray(fig.subfigures(len(rows), 1, squeeze=False)).ravel()):
        xi, n = row["xi_rho"], row["family"]
        rot = np.exp(1j * np.arctan2(np.mean(xi.real), np.mean(xi.imag)))  # AGNI's phase choice
        if axisym:
            planes = [(0, np.imag(xi[:, :, 0] * rot * np.exp(1j * n * p))) for p in (0, np.pi / (2 * n), np.pi / n)]
            labels = ["phi = 0", f"phi = pi/{2 * n}", "phi = pi" if n == 1 else f"phi = pi/{n}"]
        else:
            field = np.imag(xi * rot) if np.iscomplexobj(xi) else xi
            planes = [(k, field[:, :, k]) for k in (0, xi.shape[2] // 4, xi.shape[2] // 2)]
            labels = ["phi = 0", f"phi = pi/{2 * nfp}", f"phi = pi/{nfp}"]
        scale = max(np.abs(f).max() for _, f in planes) or 1.0
        width = max(max(np.ptp(R[-1, :, k]), np.ptp(Z[-1, :, k])) for k, _ in planes) / 2 * 1.05
        for ax, (k, f), label in zip(sub.subplots(1, 3), planes, labels):
            ax.contourf(close(R[:, :, k]), close(Z[:, :, k]), close(f / scale), levels=np.linspace(-1, 1, 41),
                        cmap="RdBu_r")
            ax.plot(close(R[-1:, :, k])[0], close(Z[-1:, :, k])[0], "k", lw=0.8)
            centre = (np.mean(R[-1, :, k]), np.mean(Z[-1, :, k]))
            ax.set(aspect="equal", xlabel="R [m]", ylabel="Z [m]", title=label,
                   xlim=(centre[0] - width, centre[0] + width), ylim=(centre[1] - width, centre[1] + width))
        sub.suptitle(f"{row['label']}: gamma^2 = {row['gamma2']:+.3e}, {row['result']}")
    fig.suptitle("xi^rho of the most unstable mode of each toroidal family, normalized per row", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
