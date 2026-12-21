"""Free-boundary equilibria from the three plasma-vacuum interface conditions, with no labelling gauge.

At a free boundary three conditions hold together (Conlin et al. 2024,
arXiv:2412.05680, Section 3, Eqs. 2-4):

1. ``B_out . n = 0``,
2. ``|B_out|^2 = |B_in|^2 + 2 mu0 p``,
3. ``n x (B_out - B_in) = mu0 K``,

with ``B_out`` the coil field plus the plasma's own field from virtual casing
(:class:`~vmex.core.virtual_casing.PlasmaVacuumInterface`).  NESTOR satisfies
the first two and may leave a sheet current ``K``.
:func:`solve_free_boundary_three_terms` minimizes all three with ``K = 0``, as
in Eq. 8 of the paper: every trial boundary is a fixed-boundary equilibrium,
and the boundary coefficients are fitted by least squares with exact implicit
Jacobians.  The edge pressure must vanish, since a nonzero edge pressure needs
a sheet current.

The conditions fix the boundary's shape but hardly its poloidal angle: about
half of the boundary's Fourier coordinates slide points along the surface and
change the rows only through the finite Fourier resolution, so a fit in every
mode crawls along them.  The fit therefore runs first in the normal subspace of
the boundary, ``b = b_ref + T d``, where ``T`` spans the coordinate changes that
move the surface along its normal (:func:`normal_basis`), with ``b_ref`` moved
to each fit and the fit repeated.  It then goes on in every mode from there to
a stationary point of the rows in every coordinate: the gauge-free root, set by
the coils and the deck and not by a choice of poloidal angle.  No rows hold the
angle, so none bias the interface conditions.  Along the relabelling directions
the cost is nearly flat, and a straight step in the coefficients along a
relabelling leaves the surface's relabellings at second order, a shape change
costed at the stiff normal scale; least squares then only creeps.  So the
least squares stops at ``ftol`` and the fit ends with trust-region Newton steps
on the cost's full Hessian (:meth:`InterfaceFit.hessian`), each applied with
its relabelling part exact (:meth:`InterfaceFit.retract`).  The Hessian's
second-order part is kept while it predicts the steps' decrease and measured
afresh otherwise, when a step is refused and before the steps stop, once no
step in a shrinking trust region lowers the cost.  The root is then at the
rows' noise floor, which the equilibrium solves' own tolerance sets.

The rows come in two parts (:class:`InterfaceFit`): the equilibrium's data on
the interface, differentiated by :func:`vmex.core.optimize.make_problem`, and
explicit rows from that data and the external field.  The field is an argument
of the second part, so a new coil set needs no new compilation; the coil
derivative of the root is :mod:`vmex.core.freeboundary_three_terms_design`'s.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from . import virtual_casing as vc
from .device import AUTO
from .input import VmecInput

#: The interior is solved this many modes above the boundary, in ``mpol`` and ``ntor`` alike.
INTERIOR_EXTRA = 2
#: Accuracy target, in digits, of the virtual-casing plan's singular patch.
VC_DIGITS = 4
#: A boundary direction is in the normal subspace when its RMS normal displacement is at least this share of its
#: RMS displacement; the directions below it relabel the same surface.
NORMAL_SHARE = 0.1
#: Fits in the normal subspace, each about the last one's boundary, at most; they stop once one lowers the cost by
#: less than ``GAUGE_GAIN`` of it.
GAUGE_FITS, GAUGE_GAIN = 3, 0.01
#: Trust-region Newton steps after the fit in every mode, at most, and the first radius (ESS-scaled coordinates).  A
#: trial whose actual decrease is below ``NEWTON_ACCEPT`` of the predicted one shrinks the radius fourfold; when
#: ``NEWTON_REFUSALS`` trials in a row are refused, or the full Newton step would lower the cost by less than
#: ``NEWTON_NOISE`` of it, the root is at the rows' noise floor and converged.
NEWTON_STEPS, NEWTON_RADIUS, NEWTON_ACCEPT, NEWTON_REFUSALS, NEWTON_NOISE = 40, 1e-3, 0.1, 8, 1e-11
#: The Hessian's second-order part is kept for the next step while a step's actual decrease matches the predicted one
#: to this fraction, and measured afresh otherwise.
NEWTON_MODEL = 0.5
#: Central-difference step of the curvature probes, relative to each boundary coordinate's ESS scale.
PROBE_STEP = 1e-4
#: Every row of a trial whose equilibrium fails, so that the least squares rejects the trial.
FAILED_ROW = 1.0
#: Boundary directions pushed through the rows at once by the Jacobians, which bounds their memory.
COLUMN_BATCH = 16


@dataclass(frozen=True)
class ThreeTermsConfig:
    """Configuration of the three-term free boundary.

    ``grid`` is the number of interface points per direction over one field
    period; the virtual-casing quadrature is ``(4 nfp grid, 2 grid)``.  The
    least-squares fits, in the normal subspace and in every mode, stop at a
    relative cost change of ``ftol`` or after ``max_nfev`` evaluations; the
    Newton steps finish the root.  Set ``timing=True`` to time each stage
    of the root, including compilation and device synchronization.
    """

    grid: int = 48
    ftol: float = 1e-4
    max_nfev: int = 60
    timing: bool = False

    @classmethod
    def from_input(cls, inp: Any) -> "ThreeTermsConfig | None":
        """The solve a deck requests (``LTHREE_TERMS``), else ``None``."""
        return cls() if bool(getattr(inp, "lthree_terms", False)) else None

    def __post_init__(self) -> None:
        if int(self.grid) < 4:
            raise ValueError("grid must be at least 4")
        if int(self.max_nfev) < 1:
            raise ValueError("max_nfev must be a positive evaluation count")
        if not float(self.ftol) > 0.0:
            raise ValueError("ftol must be positive")


def resolve_three_terms(requested: Any, inp: Any) -> "ThreeTermsConfig | None":
    """An explicit configuration wins (``True``: the defaults); ``None`` follows the deck; ``False`` disables it."""
    if requested is None:
        return ThreeTermsConfig.from_input(inp)
    if requested is True:
        return ThreeTermsConfig()
    return None if requested is False else requested


@dataclass(frozen=True)
class ThreeTermsResult:
    """A three-term solve.

    ``residuals`` is the :class:`~vmex.core.virtual_casing.InterfaceReport` of
    the solution.  ``converged`` says the Newton steps reached the rows'
    noise floor (:data:`NEWTON_REFUSALS`); a stationary point need not be the
    free boundary, so check ``residuals`` too.  ``input`` is the free boundary as a fixed-boundary deck at the
    interior's resolution and ``equilibrium`` its equilibrium; ``cost``,
    ``nfev`` and ``njev`` describe the fits.  With timing or verbose output,
    ``stage_counts`` and ``stage_seconds`` cover the root only.  Equilibria
    count host solves for this configuration, including probes and excluding cache hits.
    The initial cost is separate from ``nfev``.  The ``fresh_S`` timer covers
    the curvature product alone.  The pullback and probes are timed separately.
    Both ``total`` and ``equilibria`` overlap the stage times.  The latter
    measures host solver time within stages that also evaluate virtual casing.
    """

    residuals: vc.InterfaceReport
    converged: bool
    message: str
    cost: float
    nfev: int
    njev: int
    input: Any = field(repr=False, default=None)
    equilibrium: Any = field(repr=False, default=None)
    stage_counts: dict[str, int] = field(default_factory=dict, compare=False)
    stage_seconds: dict[str, float] = field(default_factory=dict, compare=False)


def solve_free_boundary_three_terms(
    inp: VmecInput,
    config: ThreeTermsConfig | None = None,
    *,
    external_field: Any = None,
    mgrid_path=None,
    initial_boundary: VmecInput | None = None,
    device: Any = AUTO,
    verbose: bool = False,
) -> ThreeTermsResult:
    """Free-boundary equilibrium of ``inp`` from the three interface conditions.

    ``inp`` is a free-boundary deck; its boundary, or that of
    ``initial_boundary``, starts the fit (:class:`InterfaceFit`).
    ``external_field`` is anything
    :func:`~vmex.core.virtual_casing.external_B_cartesian` accepts (an
    :class:`~vmex.core.mgrid.MgridField`, an ESSOS Biot-Savart field, a
    ``xyz -> B`` callable); without it the deck's mgrid is read.  ``device``
    places the implicit Jacobians; ``verbose`` prints the fits' steps.
    """
    from .._compat import require_x64
    from .freeboundary import _resolve_mgrid
    from .mgrid import MgridField

    require_x64()
    config = ThreeTermsConfig() if config is None else config
    if external_field is None:  # tricubic: virtual casing samples the field between the mgrid planes
        external_field = MgridField.from_input(inp, _resolve_mgrid(inp, mgrid_path), order=3)
    fit = InterfaceFit(inp, lambda _: external_field, config, initial_boundary=initial_boundary, device=device)
    x = jnp.zeros(0)
    return fit.result(fit.root(fit.x0, x, verbose=verbose), x)


class InterfaceFit:
    """The three-term rows of a deck's trial boundaries in the external field ``field_from_parameters(x)``.

    A boundary ``b`` holds the coordinates of ``inp``'s modes (``m <= mpol - 1``,
    ``|n| <= ntor``, and ``RBC(0,0)``) in :func:`~vmex.core.optimize.pack_boundary`
    order.  Each trial is a fixed-boundary equilibrium solved :data:`INTERIOR_EXTRA`
    modes finer that holds the deck's toroidal flux, pressure and current or
    iota, restarted from the last solve.  The rows are the three conditions on a
    ``grid x grid`` interface over one field period, relative to ``|B_in|`` and
    weighted by the square root of the area, then the plasma's net poloidal
    current against the coils' around the magnetic axis, which closes the one
    direction the normal condition leaves open.

    ``x0`` is the start's boundary, ``scales`` the boundary's ESS scales,
    ``problem`` the implicit :class:`~vmex.core.problem.VmecProblem` of the
    interface data, ``rows(q, x)`` the rows from that data ``q`` and
    ``row_jacobian(q, Q, x)`` their Jacobian from the data's Jacobian ``Q``
    (both compiled, with ``x`` an argument), and ``state_runtime(b)`` the
    traceable equilibrium of a boundary.
    """

    def __init__(self, inp: VmecInput, field_from_parameters, config: ThreeTermsConfig, *,
                 initial_boundary: VmecInput | None = None, device: Any = AUTO):
        from .errors import VmecConvergenceError
        from .freeboundary import _vacuum_scalars
        from .optimize import make_problem, solve_equilibrium

        if bool(inp.lasym):
            raise NotImplementedError("the three-term free boundary supports lasym = False only")
        error = _edge_pressure_error(inp)
        if error:
            raise ValueError(error)
        start = inp
        if initial_boundary is not None:
            if (int(initial_boundary.mpol), int(initial_boundary.ntor)) != (int(inp.mpol), int(inp.ntor)):
                initial_boundary = initial_boundary.change_resolution(mpol=int(inp.mpol), ntor=int(inp.ntor))
            start = replace(inp, rbc=initial_boundary.rbc, zbs=initial_boundary.zbs,
                            raxis_c=initial_boundary.raxis_c, zaxis_s=initial_boundary.zaxis_s)
        deck = replace(interior_input(start), lfreeb=False, mgrid_file="NONE")
        first = solve_equilibrium(deck)  # the start's equilibrium on the deck's ladder; the trials restart from it
        if not bool(first.result.converged):
            raise VmecConvergenceError("the initial boundary has no converged fixed-boundary equilibrium")
        last = lambda a: np.atleast_1d(np.asarray(a))[-1:]  # noqa: E731
        deck = replace(deck, ns_array=last(deck.ns_array), ftol_array=last(deck.ftol_array),
                       niter_array=last(deck.niter_array))
        grid, nfp, n = int(config.grid), int(deck.nfp), int(config.grid) ** 2
        surface = vc.surface_field_data_from_state(deck, first.state, runtime=first.runtime, nphi=grid, ntheta=grid)
        precision = vc.plan_vc_precision(surface, digits=VC_DIGITS, quad_nt=4 * nfp * grid, quad_np=2 * grid)
        phi, axis = jnp.asarray(surface.phi), _axis_loop(first.wout)

        def data(state, runtime):  # the equilibrium's interface data, which the field does not enter
            s = vc.surface_field_data_from_state(deck, state, runtime=runtime, nphi=grid, ntheta=grid)
            i = vc.PlasmaVacuumInterface.from_surface_data(s, digits=VC_DIGITS, precision=precision)
            G = jnp.abs(_vacuum_scalars(state, runtime)[1])
            return jnp.concatenate([i.gamma.ravel(), i.normal.ravel(), i.B_plasma.ravel(), i.B_in.ravel(),
                                    i.weights.ravel(), G[None]])

        def interface(q):
            gamma, normal, B_plasma, B_in = (q[3 * n * k:3 * n * (k + 1)].reshape(3, grid, grid) for k in range(4))
            return vc.PlasmaVacuumInterface(
                gamma=gamma, normal=normal, weights=q[12 * n:13 * n].reshape(grid, grid), phi_grid=phi,
                Bn_plasma=jnp.sum(B_plasma * normal, axis=0), B_plasma=B_plasma, Bin_mag2=jnp.sum(B_in**2, axis=0),
                p_edge=0.0, nfp=nfp, B_in=B_in)

        def rows(q, x):
            external_field, surface = field_from_parameters(x), interface(q)
            G_coil = jnp.abs(_net_current(external_field, *axis))
            return jnp.concatenate([(jnp.sqrt(surface.weights)[None] * surface.residual_rows(external_field)).ravel(),
                                    ((q[-1] - G_coil) / G_coil)[None]])

        def jacobian(q, Q, x):
            return jax.lax.map(lambda dq: jax.jvp(lambda z: rows(z, x), (q,), (dq,))[1], Q.T,
                               batch_size=COLUMN_BATCH).T

        self.config, self.deck, self.max_mode = config, deck, (int(inp.mpol) - 1, int(inp.ntor))
        self.field_from_parameters, self.interface = field_from_parameters, interface
        self.problem = make_problem(deck, objective_terms=[(data, 0.0, 1.0)], max_mode=self.max_mode,
                                    vary_major_radius=True, solve_kwargs=dict(hot_restart_m0="shift"),
                                    restart_from=first, device=device)
        self.x0, self.scales = self.problem.x0.copy(), self.problem.scales.copy()
        self.rows, self.row_jacobian, self._size = jax.jit(rows), jax.jit(jacobian), 5 * n + 1
        self.state_runtime = self.problem.metadata["jax_state_runtime"]
        data_of = self.problem.metadata["jax_residual_from_state"]
        grad_q = jax.grad(lambda q, x, rbar: jnp.vdot(rbar, rows(q, x)))

        def curvature(q, Q, x, rbar):  # Q^T Hess_q (rbar . rows) Q
            return Q.T @ jax.lax.map(lambda dq: jax.jvp(lambda z: grad_q(z, x, rbar), (q,), (dq,))[1], Q.T,
                                     batch_size=COLUMN_BATCH).T

        self._grad_q, self._curvature = jax.jit(grad_q), jax.jit(curvature)
        self._probe = jax.jit(jax.grad(lambda b, c: jnp.vdot(c, data_of(*self.state_runtime(b)))))
        u = 2.0 * np.pi * np.arange(8 * int(deck.mpol) + 8) / (8 * int(deck.mpol) + 8)
        v = 2.0 * np.pi * np.arange(8 * int(deck.ntor) + 8) / ((8 * int(deck.ntor) + 8) * nfp)
        v, u = (jnp.asarray(a.ravel()) for a in np.meshgrid(v, u, indexing="ij"))  # toroidal, poloidal labels

        def points(b, shift):  # (R, Z) of the boundary b at the grid's labels (u + shift, v)
            from .optimize import boundary_arrays_from_x

            rc, zs = boundary_arrays_from_x(deck, b, self.max_mode, vary_major_radius=True)[:2]
            m, k = jnp.arange(rc.shape[1]), (jnp.arange(rc.shape[0]) - (rc.shape[0] - 1) // 2) * nfp
            angle = m * (u + shift)[:, None, None] - k[:, None] * v[:, None, None]
            return jnp.stack([jnp.sum(rc * jnp.cos(angle), axis=(1, 2)), jnp.sum(zs * jnp.sin(angle), axis=(1, 2))])

        self._points = jax.jit(points)
        self._displacement = np.asarray(jax.jacfwd(points)(jnp.asarray(self.x0), 0.0))  # (2, points, b.size)

    _counts = None

    def _stage(self, name, fn, *args):
        if self._counts is None:
            return fn(*args)
        start = perf_counter()
        value = fn(*args)
        jax.block_until_ready(value)
        self._seconds[name] = self._seconds.get(name, 0.0) + (perf_counter() - start)
        self._counts[name] = self._counts.get(name, 0) + 1
        return value

    def data(self, b):
        """The interface data at the boundary ``b``, or ``None`` where its equilibrium fails."""
        failed = int(self.problem.metadata["holder"]["failed_trials"])
        q = self._stage("data", self.problem.residual, np.asarray(b, dtype=float))
        return None if int(self.problem.metadata["holder"]["failed_trials"]) > failed else jnp.asarray(q)

    def residuals(self, b, x) -> np.ndarray:
        """The rows at the boundary ``b`` in the field of ``x``; :data:`FAILED_ROW` everywhere if the trial fails."""
        q = self.data(b)
        return np.full(self._size, FAILED_ROW) if q is None else np.asarray(self._stage("rows", self.rows, q, x))

    def jacobian(self, b, x) -> np.ndarray:
        """The rows' exact Jacobian in ``b`` at a boundary whose equilibrium converged."""
        b = np.asarray(b, dtype=float)
        q, Q = self.data(b), self._stage("data_jacobian", self.problem.residual_jac, b)
        return np.asarray(self._stage("jacobians", self.row_jacobian, q, jnp.asarray(Q), x))

    def hessian(self, b, x, S=None) -> dict:
        """The rows and the full Hessian ``H = J^T J + S`` of ``1/2 |r|^2`` in ``b``, at a converged boundary.

        With ``r = rows(q(b), x)``, ``Q = dq/db`` and ``rbar = r`` held fixed,
        ``S = sum_i r_i Hess_b r_i = Q^T Hess_q (rbar . rows) Q + sum_k c_k Hess_b q_k``,
        ``c = grad_q (rbar . rows)``.  The first part is exact; the second, the
        curvature of the interface data, is a central difference of one reverse
        pass of ``c . q`` per coordinate at the equilibria of ``b +- h e_k``
        (``h`` is :data:`PROBE_STEP` of the coordinate's ESS scale).  The two
        parts are large along the relabellings and nearly cancel there, so an
        ``S`` measured at a nearby boundary is taken whole when given.  Returns
        ``b``, ``q``, ``Q``, ``rbar``, ``J``, ``gradient`` (``J^T r``), ``S`` and ``H``.
        """
        b = np.asarray(b, dtype=float)
        q, Q = self.data(b), jnp.asarray(self._stage("data_jacobian", self.problem.residual_jac, b))
        rbar = self._stage("rows", self.rows, q, x)
        J = np.asarray(self._stage("jacobians", self.row_jacobian, q, Q, x))
        if S is None:
            S = np.array(self._stage("fresh_S", self._curvature, q, Q, x, rbar))  # writable: the probes add
            c = self._stage("pullback", self._grad_q, q, x, rbar)
            for k, h in enumerate(PROBE_STEP * self.scales):
                step = np.zeros_like(b)
                step[k] = h
                plus = self._stage("probes", self._probe, jnp.asarray(b + step), c)
                minus = self._stage("probes", self._probe, jnp.asarray(b - step), c)
                S[:, k] += (np.asarray(plus) - np.asarray(minus)) / (2.0 * h)
            S = 0.5 * (S + S.T)
        elif self._counts is not None:
            self._counts["kept_S"] += 1
        return dict(b=b, q=q, Q=Q, rbar=rbar, J=J, gradient=J.T @ np.asarray(rbar), S=S, H=J.T @ J + S)

    def retract(self, b, p) -> np.ndarray:
        """The boundary ``b`` moved by the coordinate step ``p``, its relabelling part applied exactly.

        On a grid of one field period the step's displacement splits into
        ``f X_theta``, its part along the poloidal tangent, and the rest.  The
        tangent part is applied as the relabelling ``theta -> theta + f``, the
        rest is added at the old labels, and the result is fitted on the
        coordinates.  For ``f = 0`` this is ``b + p``; otherwise it differs at
        second order, by the straight step's departure from the relabellings.
        """
        b, p = np.asarray(b, dtype=float), np.asarray(p, dtype=float)
        position, tangent = jax.jvp(lambda shift: self._points(b, shift), (0.0,), (1.0,))
        (R0, Z0), (R_t, Z_t) = np.asarray(position), np.asarray(tangent)
        dR, dZ = self._displacement @ p
        f = (dR * R_t + dZ * Z_t) / (R_t**2 + Z_t**2)
        R1, Z1 = np.asarray(self._points(b, jnp.asarray(f)))
        target = np.r_[R1 + dR - f * R_t - R0, Z1 + dZ - f * Z_t - Z0]
        return b + np.linalg.lstsq(self._displacement.reshape(-1, b.size), target, rcond=None)[0]

    def root(self, b, x, *, verbose: bool = False):
        """The gauge-free root from the boundary ``b`` in the field of ``x``.

        Fits in the normal subspace (at most :data:`GAUGE_FITS`, each about the
        last one's boundary), then in every mode, then Newton steps (module
        docstring).  Returns SciPy's result of the fit in every mode with ``x``,
        ``cost``, ``nfev`` and ``njev`` those of the root, ``converged`` and
        ``hessian`` (:meth:`hessian` at the root).
        """
        if not (self.config.timing or verbose):
            return self._root(b, x, verbose)
        from .implicit import _SOLVE_STATS

        run = copy(self)  # isolate each root's measurements from later fits
        run._counts = dict(kept_S=0, residuals=0)
        run._seconds = {}
        cfg = self.problem.metadata["config"]
        before = _SOLVE_STATS.get(cfg, {}).copy()
        start = perf_counter()
        fit = run._root(b, x, verbose)
        run._seconds["total"] = perf_counter() - start
        after = _SOLVE_STATS.get(cfg, {})
        run._counts["equilibria"] = after.get("solves", 0) - before.get("solves", 0)
        run._seconds["equilibria"] = after.get("solve_seconds", 0.0) - before.get("solve_seconds", 0.0)
        fit.stage_counts, fit.stage_seconds = run._counts, run._seconds
        if verbose:
            print("[three_terms] counts", fit.stage_counts)
            print("[three_terms] seconds", " ".join(f"{k}={v:.4g}" for k, v in fit.stage_seconds.items()))
        return fit

    def _root(self, b, x, verbose):
        import scipy.optimize

        def fun(z):
            if self._counts is not None:
                self._counts["residuals"] += 1
            return self.residuals(z, x)

        def jac(z):
            return self.jacobian(z, x)

        options = dict(max_nfev=int(self.config.max_nfev), verbose=2 if verbose else 0)
        b, nfev, njev = np.asarray(b, dtype=float), 0, 0
        cost = 0.5 * float(np.sum(self.residuals(b, x) ** 2))
        for _ in range(GAUGE_FITS):
            T = normal_basis(self.deck, b, self.max_mode, self.scales)
            fit = scipy.optimize.least_squares(lambda d, b=b, T=T: fun(b + T @ d), np.zeros(T.shape[1]),
                                               jac=lambda d, b=b, T=T: jac(b + T @ d) @ T,
                                               ftol=float(self.config.ftol), **options)
            b, nfev, njev = b + T @ fit.x, nfev + fit.nfev, njev + int(fit.njev or 0)
            gained, cost = cost - fit.cost, fit.cost
            if gained < GAUGE_GAIN * (cost + gained):
                break
        fit = scipy.optimize.least_squares(fun, b, jac=jac, x_scale=self.scales, ftol=float(self.config.ftol),
                                           **options)
        b, cost, nfev, njev, converged = fit.x, fit.cost, nfev + fit.nfev, njev + int(fit.njev or 0), False
        radius, hessian, fresh, njev = NEWTON_RADIUS, self.hessian(b, x), True, njev + 1
        for newton in range(NEWTON_STEPS):
            curvature, U = np.linalg.eigh(self.scales[:, None] * hessian["H"] * self.scales[None, :])
            gradient = U.T @ (self.scales * hessian["gradient"])
            stop = 0.5 * np.sum(gradient**2 / np.maximum(np.abs(curvature), 1e-300)) <= NEWTON_NOISE * cost
            for _ in range(0 if stop else NEWTON_REFUSALS):
                c, predicted = _trust_region_step(curvature, gradient, radius)
                moved = self.retract(b, self.scales * (U @ c))
                trial, nfev = 0.5 * float(np.sum(fun(moved) ** 2)), nfev + 1
                ratio = (cost - trial) / predicted if predicted > 0.0 else -1.0
                if ratio > NEWTON_ACCEPT or not fresh:
                    break
                radius = 0.25 * min(radius, float(np.linalg.norm(c)))
            else:  # no step in a shrinking trust region lowers the cost: the noise floor
                stop = True
            if stop or ratio <= NEWTON_ACCEPT:
                if fresh:
                    converged = True
                    break
                # judged with a kept S: measure it at this boundary and look again
                hessian, fresh, njev = self.hessian(b, x), True, njev + 1
                if verbose:
                    print(f"[three_terms] Newton step {newton + 1}: S measured afresh")
                continue
            if ratio > 0.75 and np.linalg.norm(c) > 0.99 * radius:
                radius = 2.0 * radius
            b, cost, keep = moved, trial, abs(ratio - 1.0) <= NEWTON_MODEL
            hessian, fresh, njev = self.hessian(b, x, hessian["S"] if keep else None), not keep, njev + 1
            if verbose:
                print(f"[three_terms] Newton step {newton + 1}: cost {cost:.6e}, predicted {predicted:.2e}, "
                      f"ratio {ratio:.2f}, step {np.linalg.norm(c):.2e}, radius {radius:.2e}")
        if not fresh:  # out of steps: the returned Hessian is measured at the root
            hessian, njev = self.hessian(b, x), njev + 1
        fit.x, fit.cost, fit.nfev, fit.njev, fit.converged, fit.hessian = b, cost, nfev, njev, converged, hessian
        return fit

    def result(self, fit, x) -> ThreeTermsResult:
        """The :class:`ThreeTermsResult` of a :meth:`root` fit in the field of ``x``."""
        from .errors import VmecConvergenceError

        b = np.asarray(fit.x, dtype=float)
        q = self.data(b)
        eq = None if q is None else self.problem.equilibrium_from_x(b)
        if eq is None or not bool(eq.result.converged):
            raise VmecConvergenceError("the fitted boundary has no converged fixed-boundary equilibrium "
                                       f"({fit.message})")
        residuals = self.interface(q).report(self.field_from_parameters(x))
        stop = "converged" if fit.converged else f"not converged in {NEWTON_STEPS} Newton steps"
        message = (f"{fit.message} The root {stop}. Interface residuals: B.n {residuals.normal:.2e}, "
                   f"pressure {residuals.pressure:.2e}, sheet current {residuals.sheet_current:.2e}.")
        return ThreeTermsResult(residuals=residuals, converged=bool(fit.converged), message=message,
                                cost=float(fit.cost), nfev=int(fit.nfev), njev=int(fit.njev),
                                input=self.problem.input_from_x(b), equilibrium=eq,
                                stage_counts=getattr(fit, "stage_counts", {}),
                                stage_seconds=getattr(fit, "stage_seconds", {}))


def _trust_region_step(curvature, gradient, radius):
    """``(c, predicted)``: the minimizer ``c`` of ``gradient . c + c . diag(curvature) . c / 2`` with
    ``|c| <= radius``, in the Hessian's eigenbasis, and the decrease it predicts (Moré and Sorensen 1983: the shift
    ``mu`` of ``c = -gradient / (curvature + mu)`` found by bisection)."""
    def step(shift):
        return -gradient / (curvature + shift)

    if curvature.min() > 0.0 and np.linalg.norm(step(0.0)) <= radius:
        shift = 0.0
    else:
        low = max(0.0, -float(curvature.min())) * (1.0 + 1e-12) + 1e-300
        high = low + float(np.linalg.norm(gradient)) / radius
        for _ in range(200):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if np.linalg.norm(step(middle)) > radius else (low, middle)
        shift = high
    c = step(shift)
    return c, -float(gradient @ c + 0.5 * c @ (curvature * c))


def normal_basis(inp: VmecInput, b, max_mode, scales) -> np.ndarray:
    """The normal subspace at the boundary ``b``: a basis ``T`` of boundary coordinate changes, ``(b.size, k)``.

    A change ``u`` of the coordinates moves the surface; the RMS of the move's
    normal part over its RMS size, area weighted over one field period, is its
    normal share ``sqrt(u A u / u B u)`` (:func:`_displacement_metrics`).  ``T``
    spans the generalized eigenvectors of ``A u = s^2 B u`` with
    ``s >= NORMAL_SHARE``: every change of the surface's shape, without the
    relabellings of the same surface.  Its columns are orthonormal in the
    coordinates divided by ``scales``, then multiplied by them.
    """
    A, B = _displacement_metrics(inp, b, max_mode)
    L_inv = np.linalg.inv(np.linalg.cholesky(B))
    share2, V = np.linalg.eigh(L_inv @ A @ L_inv.T)
    kept = V[:, share2 >= NORMAL_SHARE**2]
    if kept.shape[1] == 0:
        raise ValueError("the boundary has no direction of normal share NORMAL_SHARE")
    Q = np.linalg.qr((L_inv.T @ kept) / scales[:, None])[0]
    return scales[:, None] * Q


def _displacement_metrics(inp: VmecInput, b, max_mode):
    """``(A, B)``: the quadratic forms of a change of the boundary coordinates ``b`` in the surface's normal and total
    displacement, area weighted over one field period on a ``(4 ntor + 4) x (4 mpol + 4)`` grid."""
    from .optimize import boundary_arrays_from_x

    mpol, ntor, nfp = int(inp.mpol), int(inp.ntor), int(inp.nfp)
    theta = 2.0 * np.pi * np.arange(4 * mpol + 4) / (4 * mpol + 4)
    phi = 2.0 * np.pi * np.arange(4 * ntor + 4) / ((4 * ntor + 4) * nfp)
    m, n = np.arange(mpol), np.arange(-ntor, ntor + 1) * nfp
    angle = m * theta[:, None, None] - n[:, None] * phi[:, None, None, None]  # (phi, theta, n, m)
    cos, sin = np.cos(angle), np.sin(angle)

    def surface(z):  # R, Z and their theta and phi derivatives (VMEC's cos(m theta - n nfp phi))
        rc, zs = boundary_arrays_from_x(inp, z, max_mode, vary_major_radius=True)[:2]
        R, Z = jnp.sum(rc * cos, axis=(-2, -1)), jnp.sum(zs * sin, axis=(-2, -1))
        dR, dZ = -rc * sin, zs * cos
        return (R, Z, jnp.sum(m * dR, axis=(-2, -1)), jnp.sum(m * dZ, axis=(-2, -1)),
                jnp.sum(-n[:, None] * dR, axis=(-2, -1)), jnp.sum(-n[:, None] * dZ, axis=(-2, -1)))

    b = jnp.asarray(b, dtype=float)
    R, Z, R_t, Z_t, R_p, Z_p = (np.asarray(a).ravel() for a in surface(b))
    D_R, D_Z = (np.asarray(jax.jacfwd(lambda z, i=i: surface(z)[i])(b)).reshape(-1, b.size) for i in (0, 1))
    # The normal e_theta x e_phi in (R, phi, Z) is (-R Z_t, Z_t R_p - R_t Z_p, R R_t); dA is its length.
    area = np.sqrt((R * Z_t) ** 2 + (Z_t * R_p - R_t * Z_p) ** 2 + (R * R_t) ** 2)
    D_n = (-(R * Z_t)[:, None] * D_R + (R * R_t)[:, None] * D_Z) / area[:, None]
    return D_n.T @ (area[:, None] * D_n), D_R.T @ (area[:, None] * D_R) + D_Z.T @ (area[:, None] * D_Z)


def _on_ladder(inp: VmecInput, config: ThreeTermsConfig, *, ns_array, ftol_array, niter_array, mgrid_path,
               external_field, verbose, device):
    """``three_terms=`` of :func:`~vmex.core.multigrid.solve_free_boundary_multigrid`: the fit on the solver's
    ladder, returned as the fitted boundary's :class:`~vmex.core.solver.SolveResult` with ``three_terms`` set."""
    ladder = replace(inp, ns_array=np.asarray(inp.ns_array if ns_array is None else ns_array),
                     ftol_array=np.asarray(inp.ftol_array if ftol_array is None else ftol_array),
                     niter_array=np.asarray(inp.niter_array if niter_array is None else niter_array))
    fit = solve_free_boundary_three_terms(ladder, config, external_field=external_field, mgrid_path=mgrid_path,
                                          device=device, verbose=verbose)
    result = fit.equilibrium.result
    return replace(result, converged=bool(result.converged) and fit.converged, three_terms=fit)


def interior_input(inp: VmecInput) -> VmecInput:
    """``inp`` with ``mpol`` and ``ntor`` raised by :data:`INTERIOR_EXTRA`, its boundary padded with zeros.  An
    explicit real-space grid below the interior's own (``ntheta < 2 mpol + 6``, ``nzeta < 2 ntor + 4``) is raised to
    it; 0 (automatic) stays 0."""
    mpol, ntor = int(inp.mpol) + INTERIOR_EXTRA, int(inp.ntor) + INTERIOR_EXTRA
    ntheta, nzeta = int(inp.ntheta), int(inp.nzeta)
    return inp.change_resolution(mpol=mpol, ntor=ntor, ntheta=max(ntheta, 2 * mpol + 6) if ntheta > 0 else 0,
                                 nzeta=max(nzeta, 2 * ntor + 4) if nzeta > 0 else 0)


def _edge_pressure_error(inp: VmecInput) -> str | None:
    """Why ``inp`` is outside the three-term problem (a nonzero edge pressure), or ``None``."""
    from .profiles import pressure

    p = np.asarray(pressure(inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, np.linspace(0.0, 1.0, 101),
                            pres_scale=inp.pres_scale, bloat=inp.bloat, spres_ped=inp.spres_ped))
    if abs(p[-1]) > 1e-8 * np.max(np.abs(p)):
        return f"edge pressure is {p[-1]:g} Pa: without a sheet current the boundary pressure must vanish"
    return None


def _axis_loop(wout):
    """Points ``(3, n)``, exact tangent ``d/dphi`` and spacing of the magnetic axis of ``wout``: a closed curve
    inside the coils."""
    phi = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    n = np.arange(np.asarray(wout.raxis_cc).size) * int(wout.nfp)
    rc, zs = np.asarray(wout.raxis_cc, dtype=float), np.asarray(wout.zaxis_cs, dtype=float)
    R, dR = np.cos(np.outer(phi, n)) @ rc, -np.sin(np.outer(phi, n)) @ (n * rc)
    Z, dZ = -np.sin(np.outer(phi, n)) @ zs, -np.cos(np.outer(phi, n)) @ (n * zs)
    points = np.stack([R * np.cos(phi), R * np.sin(phi), Z])
    tangent = np.stack([dR * np.cos(phi) - R * np.sin(phi), dR * np.sin(phi) + R * np.cos(phi), dZ])
    return jnp.asarray(points), jnp.asarray(tangent), float(phi[1] - phi[0])


def _net_current(field, points, tangent, dphi):
    """``G = (1/2 pi)`` times the circulation of ``field`` along a closed curve (:func:`_axis_loop`)."""
    B = vc.external_B_cartesian(field, points[:, :, None])[:, :, 0]
    return jnp.sum(B * tangent) * dphi / (2.0 * jnp.pi)
